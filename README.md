# Production RAG Pipeline with Evaluation Layer

**Ask questions about seven RAG research papers and get answers with the source passages attached — plus a scoring harness that measures whether those answers were actually grounded.**

<!-- SCREENSHOT: Streamlit chat with an answer and its expanded source passages.
     Replace with: ![RAG pipeline UI](docs/screenshot-chat.png) -->
> 📸 *Screenshot placeholder — Streamlit chat showing an answer with its retrieved source passages expanded.*

> **No hosted demo.** This runs locally: it needs a `GOOGLE_API_KEY` and builds a local ChromaDB index on first run. Setup is four commands, verified below.

---

## The problem

Most RAG demos stop at "it returns an answer." That's the easy half. The hard questions are: did the retriever find the right passages, is the answer actually supported by them, and — when you change the chunk size or swap the reranker — did anything get *better* or just different?

You can't answer that by reading output. It needs a measurement loop. So this repo is two halves: a retrieval pipeline, and a RAGAS harness that scores it against 20 questions with written ground-truth answers.

## What it does

- **Hybrid retrieval** — dense vector search and BM25 run in parallel over the same 219 chunks, then merge by Reciprocal Rank Fusion.
- **Cross-encoder reranking** — the merged candidates are re-scored jointly against the query and cut to the top 5.
- **Grounded generation** — Gemini answers from those 5 passages, and the UI shows them so you can check the answer against its sources.
- **A real evaluation layer** — 20 questions with ground truth, scored on RAGAS faithfulness, answer relevancy, context precision, and context recall.
- **Zero-cost embedding** — embeddings run locally on ONNX, so reindexing while tuning costs nothing and hits no quota.

## Design decisions and tradeoffs

**No framework. Direct API calls.** This started on LlamaIndex and moved off it. `requirements.txt` line 1 now reads `# no LlamaIndex – direct API calls only`. The cost is ~424 lines of pipeline code I own instead of a few dozen lines of framework config, and no plugin ecosystem. The gain is that the fusion step, the rerank cut, and the prompt are all in one file I can read top to bottom — when retrieval returns something odd there is no abstraction layer to bisect. For a pipeline whose entire purpose is measuring its own behaviour, that visibility was worth more than the convenience.

**Embeddings run locally on ONNX, not through an API.** FastEmbed with `BAAI/bge-small-en-v1.5` instead of a hosted embedding model. `bge-small` is genuinely weaker than a large hosted embedder, and I accepted that deliberately: reindexing 219 chunks is free and quota-free, and reindexing is the operation you perform constantly while tuning chunk size and overlap. A hosted embedder would have made every experiment cost money and eventually hit a rate limit. Retrieval quality per-query is slightly lower; iteration speed is unbounded.

**FlashRank instead of sentence-transformers.** Both give a cross-encoder. FlashRank ships ONNX and needs no PyTorch — `requirements.txt` notes "no PyTorch DLLs," which is a Windows-install-pain decision, not a modelling one. Fewer model choices, dramatically simpler install.

**Reciprocal Rank Fusion, not score normalization.** ChromaDB cosine distances and BM25 Okapi scores are on incomparable scales, so blending them numerically needs calibration that drifts whenever the corpus changes. RRF (`k = 60`) only consumes rank order, so there is nothing to calibrate. The tradeoff is real: RRF discards magnitude, so a passage that dense retrieval scored 0.95 and one it scored 0.55 contribute identically if they ranked adjacently.

**RAGAS rewired to Gemini.** RAGAS defaults to OpenAI for its judge model. `configure_ragas_for_gemini()` swaps the LLM and the embedding model on all four metrics, so evaluation runs on the same key as the pipeline. The tradeoff is that judge quality is now Gemini Flash rather than a GPT-4-class model — cheaper and single-vendor, but a weaker grader, so treat the scores as a regression signal over time rather than an absolute grade.

**Code owns the failure, not the caller.** `RAGPipeline.__init__` raises immediately if `GOOGLE_API_KEY` is absent rather than failing later mid-query. Verified: it exits with `GOOGLE_API_KEY not found in .env file.`

## Results

Measured on this repo at current HEAD, Python 3.11.0 in a clean venv.

| Measured | Value | Reproduce |
|---|---|---|
| Corpus | 7 papers, **112 pages**, 396,496 chars | see corpus table below |
| Index | **219 chunks** at 512 chars / 50 overlap | `_split_text` over `data/*.pdf` |
| Eval set | **20 questions** with written ground truth | `test_questions.json` |
| Retrieval fan-out | dense top-10 + BM25 top-10 → RRF → rerank top-5 | `rag_pipeline.py` |
| Clean install | succeeds on **Python 3.11** | `pip install -r requirements.txt` |
| Clean install on Python 3.14 | **fails** — no `numpy==1.26.4` wheel | see Known limitations |
| Import + no-key behaviour | raises `GOOGLE_API_KEY not found in .env file.` | `python -c "import rag_pipeline"` |

Corpus, measured per paper:

| Paper | Pages | Chars | Chunks |
|---|---:|---:|---:|
| attention_transformer | 15 | 39,486 | 22 |
| hyde_paper | 11 | 41,144 | 23 |
| lost_in_middle | 18 | 65,275 | 36 |
| rag_original | 19 | 69,131 | 38 |
| ragas_eval | 8 | 31,941 | 18 |
| self_rag | 30 | 105,401 | 58 |
| sentence_bert | 11 | 44,118 | 24 |
| **Total** | **112** | **396,496** | **219** |

Resolved dependency versions in that clean install: `chromadb 1.5.9` · `ragas 0.1.9` · `fastembed 0.3.6` · `FlashRank 0.2.9` · `rank-bm25 0.2.2` · `streamlit 1.35.0` · `numpy 1.26.4` · `google-generativeai 0.5.4`.

**Not measured — needs a `GOOGLE_API_KEY`, and blank beats estimated:**

- **[TODO] The four RAGAS scores.** This is the headline number of the whole repo and it is currently unpublished. *To measure:* `python evaluate.py`, which runs all 20 questions and writes `eval_results/summary_<timestamp>.json`. Commit that file and paste the four means here. Until then this README describes a harness whose output nobody has seen.
- **[TODO] Ablation table.** The design argument above (hybrid + RRF + rerank beats dense alone) is currently an assertion. *To measure:* run `evaluate.py` four times — dense only, BM25 only, hybrid without rerank, full pipeline — and report context precision and recall for each. That table is the single most convincing thing this repo could contain.
- **[TODO] First-run index build time** and **p95 query latency**.

## Architecture

```
  data/*.pdf   7 papers, 112 pages
       |
       v
  pypdf _load_pdf  ->  _split_text(chunk=512, overlap=50)  ->  219 chunks
       |
       +--------------------------+--------------------------+
       |                                                     |
       v                                                     v
  FastEmbed ONNX                                    BM25Okapi (rank-bm25)
  BAAI/bge-small-en-v1.5                            over the same 219 chunks
  local, no API calls                               cached: nodes_cache.pkl
       |                                                     |
       v                                                     |
  ChromaDB (persistent, hnsw:space=cosine)                   |
       |                                                     |
       |  QUERY                                              |
       v                                                     v
  dense retrieve top-10                            sparse retrieve top-10
       |                                                     |
       +----------------------+------------------------------+
                              v
              Reciprocal Rank Fusion   (k = 60, rank-only,
              no score calibration needed)
                              |
                              v
              FlashRank cross-encoder rerank
              ms-marco-MiniLM-L-12-v2 (ONNX, no PyTorch)
                              |
                              v
                        top-5 passages
                              |
                              v
              models/gemini-2.5-flash  ->  answer
                              |
                              v
              Streamlit UI: answer + the 5 source passages

  EVALUATION (separate path, same pipeline)
  test_questions.json (20 Q + ground truth)
       -> pipeline.query() for each
       -> RAGAS 0.1.9, judge rewired to Gemini via
          configure_ragas_for_gemini()
       -> faithfulness | answer_relevancy |
          context_precision | context_recall
       -> eval_results/summary_<timestamp>.json
```

## Stack

| Layer | Choice | Note |
|---|---|---|
| LLM | `models/gemini-2.5-flash` | via `google-generativeai` directly |
| Embeddings | FastEmbed `BAAI/bge-small-en-v1.5` | ONNX, local, no API calls |
| Vector store | ChromaDB, cosine | persistent client on disk |
| Sparse retrieval | `rank_bm25.BM25Okapi` | over identical chunks |
| Fusion | Reciprocal Rank Fusion, k=60 | rank-only, no calibration |
| Reranking | FlashRank `ms-marco-MiniLM-L-12-v2` | ONNX, no PyTorch |
| PDF parsing | pypdf | |
| Evaluation | RAGAS 0.1.9 | judge rewired to Gemini |
| UI | Streamlit | |
| Orchestration | **none — direct API calls** | deliberate; see Design decisions |

## Running locally

**Use Python 3.11.** Verified from a clean venv:

```bash
git clone https://github.com/aqsa-svg/rag-layer.git
cd rag-layer

py -3.11 -m venv .venv          # 3.13+ will fail; see Known limitations
.venv/Scripts/activate          # Windows;  source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt

echo "GOOGLE_API_KEY=your_key_here" > .env
```

Then:

```bash
streamlit run app.py     # chat UI; builds the index on first run (~2-3 min)
python evaluate.py       # scores all 20 questions -> eval_results/
```

A free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey) is enough — embeddings and reranking are local, so the key is only spent on generation and on the RAGAS judge.

## Known limitations

- **The evaluation scores are not published.** The harness exists, runs, and writes results, but no `eval_results/` file is committed, so every quality claim in this README is currently unverified. See the first `[TODO]` above.
- **`numpy` is pinned to `1.26.4`, which has no wheel for Python 3.13+.** On Python 3.14 `pip install -r requirements.txt` fails with `No matching distribution found for numpy==1.26.4`. Python 3.11 is the tested path. Unpinning numpy is the fix, but it needs a re-test against `chromadb` and `datasets`.
- **`bge-small-en-v1.5` is a small embedding model.** Chosen for free local reindexing, not for peak retrieval quality. A hosted embedder would likely score higher on context recall.
- **The RAGAS judge is Gemini Flash, not a GPT-4-class grader.** Scores are useful as a relative signal across runs, weaker as an absolute measure of quality.
- **RRF discards score magnitude.** Two passages ranked adjacently contribute equally regardless of how far apart their retrieval scores were.
- **Corpus is 7 fixed papers.** There is no upload path; adding documents means dropping PDFs into `data/` and rebuilding the index.
- **3.4 MB of duplicate PDFs sit at the repo root.** `build_index` globs `./data/*.pdf` only, so `hyde_paper.pdf`, `rag_original.pdf`, `ragas_eval.pdf`, `self_rag.pdf`, and `sentence_bert.pdf` at the top level are byte-identical dead copies. Harmless, but they inflate the clone.
- **Single-user, local-only.** No auth, no concurrency handling, no deployment target.

## Project layout

```
rag_pipeline.py       RAGPipeline: chunk, embed, index, hybrid retrieve, RRF, rerank, generate
app.py                Streamlit chat UI
evaluate.py           RAGAS harness over test_questions.json
test_questions.json   20 questions + ground-truth answers
data/*.pdf            the 7-paper corpus (the only directory build_index reads)
nodes_cache.pkl       pickled chunks + ids, for BM25 reconstruction
```

---

*The retrieval pipeline is the part that's fun to build. The evaluation harness is the part that tells you whether any of it worked — which is why the `[TODO]` above is the most important line in this file.*
