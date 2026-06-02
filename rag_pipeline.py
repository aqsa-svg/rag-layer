"""
rag_pipeline.py  –  Production RAG Pipeline  (LlamaIndex-free)
===============================================================
Direct API calls only — no framework version conflicts.

Flow:
  PDF ingest  →  chunk  →  Gemini embedding-001  →  ChromaDB
  Query  →  Dense (ChromaDB)  +  Sparse (BM25)
         →  Reciprocal Rank Fusion
         →  FlashRank CrossEncoder rerank
         →  Gemini 2.5 Flash response
"""

import logging
import os
import pickle
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nest_asyncio
from dotenv import load_dotenv

import chromadb
import google.generativeai as genai
from fastembed import TextEmbedding
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from tqdm import tqdm
from flashrank import Ranker, RerankRequest

# ── apply before any async usage (keeps Streamlit happy) ─────────────────────
nest_asyncio.apply()

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  Text utilities
# ─────────────────────────────────────────────────────────────────────────────

def _split_text(text: str, chunk_size: int = 512, overlap: int = 50) -> List[str]:
    """
    Split text into overlapping chunks.
    chunk_size / overlap are measured in approximate tokens (1 token ≈ 4 chars).
    """
    char_size = chunk_size * 4
    char_overlap = overlap * 4
    chunks: List[str] = []
    start = 0
    while start < len(text):
        chunk = text[start : start + char_size].strip()
        if chunk:
            chunks.append(chunk)
        start += char_size - char_overlap
    return chunks


def _load_pdf(path: Path) -> str:
    """Extract all text from a PDF file."""
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            pages.append(extracted)
    return "\n".join(pages)


# ─────────────────────────────────────────────────────────────────────────────
#  RAG Pipeline
# ─────────────────────────────────────────────────────────────────────────────

class RAGPipeline:
    """
    End-to-end RAG pipeline with no framework dependencies.

    Build once:   pipeline.build_index()   – ingest PDFs, embed, persist
    Load later:   pipeline.load_index()    – reuse existing ChromaDB
    Query:        pipeline.query(question) – returns answer + source contexts
    """

    def __init__(
        self,
        data_dir: str = "./data",
        chroma_dir: str = "./chroma_db",
        collection_name: str = "rag_papers",
        cache_path: str = "./nodes_cache.pkl",
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        retriever_top_k: int = 10,
        reranker_top_n: int = 5,
    ) -> None:
        self.data_dir = Path(data_dir).resolve()
        self.chroma_dir = str(Path(chroma_dir).resolve())
        self.collection_name = collection_name
        self.cache_path = Path(cache_path).resolve()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.retriever_top_k = retriever_top_k
        self.reranker_top_n = reranker_top_n

        # Validated at startup
        self.api_key = os.getenv("GOOGLE_API_KEY", "")
        if not self.api_key:
            raise EnvironmentError("GOOGLE_API_KEY not found in .env file.")
        genai.configure(api_key=self.api_key)

        # Gemini generative model
        self._llm = genai.GenerativeModel("models/gemini-2.5-flash")

        # ChromaDB
        self._chroma = chromadb.PersistentClient(path=self.chroma_dir)
        self._collection = self._chroma.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"ChromaDB ready (collection='{self.collection_name}', "
            f"docs={self._collection.count()})"
        )

        # Local ONNX embedding model — no API calls, no quota limits
        logger.info("Loading FastEmbed model (BAAI/bge-small-en-v1.5)…")
        self._embedder = TextEmbedding("BAAI/bge-small-en-v1.5")
        logger.info("FastEmbed loaded.")

        # FlashRank reranker (ONNX — no PyTorch)
        logger.info("Loading FlashRank reranker…")
        self._reranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")
        logger.info("FlashRank loaded.")

        # BM25 index — populated by build_index / load_index
        self._bm25: Optional[BM25Okapi] = None
        self._chunks: List[str] = []         # raw text for BM25 & context display
        self._chunk_ids: List[str] = []      # matches ChromaDB IDs
        self._ready = False

    # ── embedding helper ──────────────────────────────────────────────────────

    def _embed(self, texts: List[str], task: str = "") -> List[List[float]]:
        """
        Embed texts locally with FastEmbed (ONNX).
        No API calls, no quota limits, runs entirely on-device.
        The `task` argument is kept for API compatibility but ignored.
        """
        return [emb.tolist() for emb in self._embedder.embed(texts)]

    # ── ingestion ─────────────────────────────────────────────────────────────

    def build_index(self) -> None:
        """
        Load PDFs → chunk → embed → store in ChromaDB + build BM25.
        Skips re-ingestion if the collection already contains documents.
        """
        if self._collection.count() > 0:
            logger.info(
                f"Collection already has {self._collection.count()} chunks. "
                "Loading existing index."
            )
            self.load_index()
            return

        # Validate data directory
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory '{self.data_dir}' not found.")
        pdfs = sorted(self.data_dir.glob("*.pdf"))
        if not pdfs:
            raise FileNotFoundError(f"No PDF files found in '{self.data_dir}'.")
        logger.info(f"Found {len(pdfs)} PDFs: {[p.name for p in pdfs]}")

        # Load and chunk all PDFs
        all_chunks: List[str] = []
        all_meta: List[Dict[str, str]] = []

        for pdf in pdfs:
            logger.info(f"Reading {pdf.name}…")
            try:
                text = _load_pdf(pdf)
            except Exception as exc:
                logger.error(f"Failed to read {pdf.name}: {exc}")
                continue
            chunks = _split_text(text, self.chunk_size, self.chunk_overlap)
            for chunk in chunks:
                all_chunks.append(chunk)
                all_meta.append({"source": pdf.name})

        logger.info(f"Total chunks: {len(all_chunks)}")

        # Generate unique IDs
        ids = [str(uuid.uuid4()) for _ in all_chunks]

        # Embed all chunks (progress bar shown via tqdm inside _embed loop)
        logger.info("Embedding chunks with Gemini embedding-001…")
        embeddings = self._embed(
            tqdm(all_chunks, desc="Embedding", unit="chunk"),  # type: ignore
            task="retrieval_document",
        )

        # Store in ChromaDB in batches of 100
        batch = 100
        for i in range(0, len(all_chunks), batch):
            self._collection.add(
                ids=ids[i : i + batch],
                embeddings=embeddings[i : i + batch],
                documents=all_chunks[i : i + batch],
                metadatas=all_meta[i : i + batch],
            )
        logger.info("All chunks stored in ChromaDB.")

        # Cache for BM25 reconstruction on next load
        self._chunks = all_chunks
        self._chunk_ids = ids
        with open(self.cache_path, "wb") as fh:
            pickle.dump({"chunks": all_chunks, "ids": ids}, fh)
        logger.info(f"Cache saved → '{self.cache_path}'")

        self._build_bm25()
        self._ready = True

    def load_index(self) -> None:
        """Load existing ChromaDB collection and rebuild BM25 from cache."""
        if self.cache_path.exists():
            with open(self.cache_path, "rb") as fh:
                data = pickle.load(fh)
            self._chunks = data["chunks"]
            self._chunk_ids = data["ids"]
            logger.info(f"Loaded {len(self._chunks)} chunks from cache.")
            self._build_bm25()
        else:
            logger.warning("Cache not found — BM25 disabled; using dense-only retrieval.")

        self._ready = True

    def _build_bm25(self) -> None:
        """Build BM25 index from the stored chunks."""
        tokenised = [c.lower().split() for c in self._chunks]
        self._bm25 = BM25Okapi(tokenised)
        logger.info(f"BM25 index built over {len(self._chunks)} chunks.")

    # ── retrieval helpers ─────────────────────────────────────────────────────

    def _dense_retrieve(self, question: str) -> List[Tuple[str, str, float]]:
        """
        Retrieve top-K chunks from ChromaDB by cosine similarity.
        Returns list of (id, text, score).
        """
        q_emb = self._embed([question], task="retrieval_query")[0]
        results = self._collection.query(
            query_embeddings=[q_emb],
            n_results=min(self.retriever_top_k, self._collection.count()),
            include=["documents", "distances"],
        )
        output = []
        for doc_id, doc, dist in zip(
            results["ids"][0],
            results["documents"][0],
            results["distances"][0],
        ):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score 0-1
            score = 1.0 - dist / 2.0
            output.append((doc_id, doc, score))
        return output

    def _bm25_retrieve(self, question: str) -> List[Tuple[str, str, float]]:
        """
        Retrieve top-K chunks using BM25.
        Returns list of (id, text, score).
        """
        if self._bm25 is None:
            return []
        tokens = question.lower().split()
        scores = self._bm25.get_scores(tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        top_indices = top_indices[: self.retriever_top_k]
        return [
            (self._chunk_ids[i], self._chunks[i], float(scores[i]))
            for i in top_indices
        ]

    @staticmethod
    def _reciprocal_rank_fusion(
        *rankings: List[Tuple[str, str, float]], k: int = 60
    ) -> List[Tuple[str, str]]:
        """
        Merge multiple ranked lists with Reciprocal Rank Fusion.
        Returns list of (id, text) sorted by fused score.
        """
        rrf_scores: Dict[str, float] = {}
        id_to_text: Dict[str, str] = {}

        for ranking in rankings:
            for rank, (doc_id, text, _) in enumerate(ranking):
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
                id_to_text[doc_id] = text

        merged = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return [(doc_id, id_to_text[doc_id]) for doc_id, _ in merged]

    def _rerank(
        self, question: str, candidates: List[Tuple[str, str]]
    ) -> List[Tuple[str, float]]:
        """
        Rerank candidates with FlashRank CrossEncoder.
        Returns list of (text, score) sorted by relevance.
        """
        passages = [{"id": i, "text": text} for i, (_, text) in enumerate(candidates)]
        request = RerankRequest(query=question, passages=passages)
        results = self._reranker.rerank(request)

        id_to_text = {i: text for i, (_, text) in enumerate(candidates)}
        return [
            (id_to_text[r["id"]], float(r["score"]))
            for r in results[: self.reranker_top_n]
        ]

    # ── generation ────────────────────────────────────────────────────────────

    def _generate(self, question: str, contexts: List[str]) -> str:
        """Generate an answer using Gemini, grounded in the retrieved contexts."""
        context_block = "\n\n---\n\n".join(
            f"[Source {i+1}]\n{ctx}" for i, ctx in enumerate(contexts)
        )
        prompt = f"""You are a research assistant. Answer the question using ONLY the provided context.
If the context does not contain enough information, say so clearly.

Context:
{context_block}

Question: {question}

Answer:"""
        try:
            response = self._llm.generate_content(prompt)
            return response.text.strip()
        except Exception as exc:
            logger.error(f"Generation failed: {exc}")
            return f"Generation error: {exc}"

    # ── public API ────────────────────────────────────────────────────────────

    def query(self, question: str) -> Dict[str, Any]:
        """
        Run a question through the full pipeline.

        Returns:
            {
                "question":  str,
                "answer":    str,
                "contexts":  List[str],   – reranked top-N passages
                "scores":    List[float], – FlashRank scores
            }
        """
        if not self._ready:
            raise RuntimeError("Call build_index() or load_index() first.")
        if not question.strip():
            raise ValueError("Question must not be empty.")

        logger.info(f"Query: {question!r}")

        # 1. Hybrid retrieval
        dense = self._dense_retrieve(question)
        sparse = self._bm25_retrieve(question)
        merged = self._reciprocal_rank_fusion(dense, sparse)

        # 2. Rerank
        reranked = self._rerank(question, merged)

        contexts = [text for text, _ in reranked]
        scores = [score for _, score in reranked]

        # 3. Generate
        answer = self._generate(question, contexts)

        logger.info(f"Done — {len(contexts)} sources, answer length {len(answer)} chars.")
        return {
            "question": question,
            "answer": answer,
            "contexts": contexts,
            "scores": scores,
        }

    def is_ready(self) -> bool:
        return self._ready


# ─────────────────────────────────────────────────────────────────────────────
#  CLI entry-point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    pipeline = RAGPipeline()
    pipeline.build_index()

    print("\n" + "=" * 60)
    print("  RAG Pipeline ready. Type 'exit' to quit.")
    print("=" * 60 + "\n")

    while True:
        try:
            question = input("Question: ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if question.lower() in {"exit", "quit", "q", ""}:
            break
        result = pipeline.query(question)
        print(f"\nAnswer:\n{result['answer']}\n")
        for i, (ctx, score) in enumerate(
            zip(result["contexts"], result["scores"]), 1
        ):
            print(f"  [{i}] score={score:.4f}  {ctx[:200].replace(chr(10),' ')}…")
        print()


if __name__ == "__main__":
    main()
