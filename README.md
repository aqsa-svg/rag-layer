# Production RAG Pipeline with Evaluation Layer

A fully production-ready Retrieval-Augmented Generation system built on **LlamaIndex 0.10**, **Gemini 1.5 Flash**, **ChromaDB**, hybrid BM25 + dense retrieval, CrossEncoder reranking, and a **RAGAS 0.1.9** evaluation layer — with a **Streamlit** chat UI.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        INGESTION                            │
│                                                             │
│  7 × PDF  ──►  SentenceSplitter  ──►  GeminiEmbedding      │
│  (./data)       512 tok / 50 overlap    embedding-001       │
│                         │                     │             │
│                   nodes_cache.pkl        ChromaDB           │
│                   (for BM25)             (cosine)           │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                        QUERY                                │
│                                                             │
│  Question                                                   │
│     │                                                       │
│     ├──► Dense Retriever  (ChromaDB, top-10)               │
│     └──► BM25 Retriever   (rank-bm25,  top-10)             │
│                    │                                        │
│          Reciprocal Rank Fusion                             │
│                    │                                        │
│       CrossEncoder Reranker                                 │
│       ms-marco-MiniLM-L-6-v2  (top-10 → top-5)            │
│                    │                                        │
│       Gemini 1.5 Flash  (compact synthesis)                 │
│                    │                                        │
│                 Answer + Sources                            │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                      EVALUATION                             │
│                                                             │
│  test_questions.json  ──►  RAGPipeline.query() × 20        │
│                                    │                        │
│                             RAGAS 0.1.9                     │
│                    ┌───────────────┴──────────────┐        │
│              faithfulness   answer_relevancy       │        │
│           context_precision  context_recall        │        │
│                    └──────────────────────────────►│        │
│                 eval_results/results_<ts>.csv       │        │
│                 eval_results/summary_<ts>.json      │        │
└─────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
rag_layer/
├── data/                        ← place your 7 PDFs here
│   ├── attention_transformer.pdf
│   ├── rag_original.pdf
│   ├── ragas_eval.pdf
│   ├── sentence_bert.pdf
│   ├── lost_in_middle.pdf
│   ├── hyde_paper.pdf
│   └── self_rag.pdf
│
├── chroma_db/                   ← auto-created on first run
├── eval_results/                ← auto-created on first eval run
│
├── .env                         ← GOOGLE_API_KEY=your_key_here
├── requirements.txt
├── rag_pipeline.py              ← core pipeline (ingest + query)
├── evaluate.py                  ← RAGAS evaluation runner
├── app.py                       ← Streamlit chat UI
├── test_questions.json          ← 20 Q&A pairs for evaluation
└── nodes_cache.pkl              ← auto-created after first ingest
```

---

## Stack

| Component | Library | Version |
|---|---|---|
| Orchestration | LlamaIndex | 0.10.40 |
| LLM | Gemini 1.5 Flash | via `llama-index-llms-gemini` |
| Embeddings | Gemini embedding-001 | via `llama-index-embeddings-gemini` |
| Vector store | ChromaDB | 0.4.24 |
| Sparse retrieval | BM25 (rank-bm25) | via `llama-index-retrievers-bm25` |
| Reranking | CrossEncoder ms-marco-MiniLM-L-6-v2 | sentence-transformers 2.7.0 |
| Evaluation | RAGAS | 0.1.9 |
| UI | Streamlit | 1.35.0 |

---

## Quick Start

### 1. Clone / set up the project

```bash
cd rag_layer
```

### 2. Create and activate a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt

# Extra package required for RAGAS × Gemini integration
pip install langchain-google-genai==1.0.6
```

### 4. Configure your API key

Create a `.env` file in the project root (one already exists if you followed setup):

```
GOOGLE_API_KEY=your_google_api_key_here
```

Get a free key at [https://aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey).

### 5. Confirm your PDFs are in `./data/`

```
data/
├── attention_transformer.pdf
├── rag_original.pdf
├── ragas_eval.pdf
├── sentence_bert.pdf
├── lost_in_middle.pdf
├── hyde_paper.pdf
└── self_rag.pdf
```

---

## Usage

### Option A — Streamlit UI (recommended)

```bash
streamlit run app.py
```

1. Open `http://localhost:8501` in your browser.
2. Click **Initialise pipeline** in the sidebar.
3. Wait ~2-3 minutes on the first run while all 7 PDFs are embedded and stored in ChromaDB.
4. Ask questions — subsequent runs load in seconds.

### Option B — Command-line Q&A

```bash
python rag_pipeline.py
```

Builds (or loads) the index, then enters an interactive Q&A loop.

### Option C — Run evaluation

```bash
python evaluate.py
```

Runs all 20 test questions through the pipeline and scores them with RAGAS. Results are saved to `eval_results/`.

```bash
# Custom paths
python evaluate.py --questions test_questions.json --chroma-dir ./chroma_db
```

---

## How It Works

### Ingestion (first run only)

1. `SimpleDirectoryReader` loads all PDFs from `./data/`.
2. `SentenceSplitter` chunks every page into 512-token overlapping segments (50 token overlap).
3. `GeminiEmbedding` (embedding-001) embeds each chunk.
4. Embeddings are stored in a persistent **ChromaDB** collection with cosine similarity.
5. Raw text nodes are pickled to `nodes_cache.pkl` for BM25 reconstruction.

### Retrieval (every query)

| Stage | Method | Output |
|---|---|---|
| Dense retrieval | ChromaDB cosine similarity | top-10 chunks |
| Sparse retrieval | BM25 (rank-bm25) | top-10 chunks |
| Fusion | Reciprocal Rank Fusion | merged ranked list |
| Reranking | CrossEncoder ms-marco-MiniLM-L-6-v2 | top-5 chunks |
| Generation | Gemini 1.5 Flash (compact synthesis) | final answer |

**Why hybrid?** Dense retrieval excels at semantic matching; BM25 excels at exact keyword matching. Combining them with Reciprocal Rank Fusion improves recall without sacrificing precision. The CrossEncoder then re-scores every candidate jointly with the query, far outperforming bi-encoder similarity alone.

### Evaluation metrics

| Metric | Description | Ground truth needed? |
|---|---|---|
| `faithfulness` | Fraction of answer claims supported by retrieved context | No |
| `answer_relevancy` | Semantic similarity between question and answer | No |
| `context_precision` | Relevant chunks ranked above irrelevant ones | Yes |
| `context_recall` | Retrieved context covers the ground-truth answer | Yes |

Scores range from 0.0 (worst) to 1.0 (best). A well-tuned pipeline should achieve:

- Faithfulness ≥ 0.85
- Answer relevancy ≥ 0.80
- Context precision ≥ 0.75
- Context recall ≥ 0.70

---

## Configuration Reference

All key parameters can be changed in `rag_pipeline.py` (defaults shown):

```python
RAGPipeline(
    data_dir         = "./data",
    chroma_dir       = "./chroma_db",
    collection_name  = "rag_papers",
    nodes_cache_path = "./nodes_cache.pkl",
    chunk_size       = 512,    # tokens per chunk
    chunk_overlap    = 50,     # token overlap between chunks
    retriever_top_k  = 10,     # candidates per retriever before fusion
    reranker_top_n   = 5,      # chunks passed to LLM after reranking
)
```

Or tune them interactively in the Streamlit sidebar without editing code.

---

## Re-indexing

If you add new PDFs or want to change chunking parameters, delete the existing index and cache, then re-run:

```bash
# Windows
rmdir /s /q chroma_db
del nodes_cache.pkl

# macOS / Linux
rm -rf chroma_db nodes_cache.pkl

# Then re-run
python rag_pipeline.py
# or
streamlit run app.py  # and click Initialise pipeline
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `GOOGLE_API_KEY not found` | Add `GOOGLE_API_KEY=...` to `.env` in the project root |
| `ModuleNotFoundError: langchain_google_genai` | Run `pip install langchain-google-genai==1.0.6` |
| `No PDF files found in './data'` | Make sure all 7 PDFs are in the `./data/` folder |
| ChromaDB `Collection already exists` error | Delete `./chroma_db/` and re-ingest |
| Streamlit event loop error | Already handled — `nest_asyncio.apply()` is called at import |
| Slow first run (2-3 min) | Normal — Gemini API is embedding ~1,500-2,000 chunks |
| RAGAS evaluation takes 10+ min | Expected — each metric makes multiple LLM calls per question |

---

## File Descriptions

| File | Purpose |
|---|---|
| `rag_pipeline.py` | Core pipeline: ingestion, hybrid retrieval, reranking, generation |
| `evaluate.py` | RAGAS evaluation runner; saves CSV + JSON results |
| `app.py` | Streamlit chat UI with sidebar configuration and source viewer |
| `test_questions.json` | 20 curated Q&A pairs covering all 7 indexed papers |
| `requirements.txt` | All Python dependencies with pinned versions |
| `.env` | API key storage (never commit this file) |
