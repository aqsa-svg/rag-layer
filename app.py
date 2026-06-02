"""
app.py  –  Streamlit UI for the Production RAG Pipeline
=========================================================
Launches a chat-style interface that queries the RAG pipeline and displays
the generated answer alongside the reranked source passages.

Run:  streamlit run app.py
"""

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st
from dotenv import load_dotenv

from pathlib import Path as _Path
from rag_pipeline import RAGPipeline

# Absolute path to this file's directory — works regardless of where
# `streamlit run` is invoked from
_HERE = _Path(__file__).parent.resolve()

# ── env + logging ─────────────────────────────────────────────────────────────
load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── page config (must be the FIRST Streamlit call) ────────────────────────────
st.set_page_config(
    page_title="Research RAG",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─────────────────────────────────────────────────────────────────────────────
#  Custom CSS  – tighten spacing, style source cards, add accent colours
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    """
    <style>
    /* ── global ── */
    .main .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

    /* ── chat bubbles ── */
    .user-bubble {
        background: #1e3a5f;
        color: #e8f0fe;
        padding: 0.75rem 1rem;
        border-radius: 12px 12px 2px 12px;
        margin: 0.4rem 0;
        max-width: 80%;
        margin-left: auto;
        font-size: 0.95rem;
    }
    .assistant-bubble {
        background: #1a1a2e;
        border-left: 3px solid #4f8ef7;
        color: #dce3f0;
        padding: 0.75rem 1rem;
        border-radius: 2px 12px 12px 12px;
        margin: 0.4rem 0;
        max-width: 90%;
        font-size: 0.95rem;
        line-height: 1.55;
    }

    /* ── source card ── */
    .source-card {
        background: #0f1923;
        border: 1px solid #2a3a4a;
        border-radius: 8px;
        padding: 0.65rem 0.9rem;
        margin-bottom: 0.5rem;
        font-size: 0.82rem;
        color: #9fb4cc;
        line-height: 1.5;
    }
    .source-score {
        font-weight: 700;
        color: #4f8ef7;
        font-size: 0.78rem;
        margin-bottom: 0.3rem;
    }

    /* ── metric boxes ── */
    .metric-box {
        background: #0f1923;
        border: 1px solid #2a3a4a;
        border-radius: 8px;
        padding: 0.6rem 0.8rem;
        text-align: center;
        margin-bottom: 0.4rem;
    }
    .metric-label { font-size: 0.72rem; color: #6b7f95; }
    .metric-value { font-size: 1.3rem; font-weight: 700; color: #4f8ef7; }

    /* ── status badge ── */
    .status-ok  { color: #4caf77; font-weight: 600; }
    .status-err { color: #e05252; font-weight: 600; }

    /* ── hide default Streamlit footer ── */
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
#  Session state helpers
# ─────────────────────────────────────────────────────────────────────────────

def _init_session() -> None:
    """Initialise all session-state keys on the very first run."""
    defaults = {
        "pipeline": None,          # RAGPipeline instance
        "pipeline_ready": False,   # True once build/load succeeds
        "chat_history": [],        # list of {"role": "user"|"assistant", "content": ..., "sources": ...}
        "init_error": "",          # last initialisation error message
        "query_count": 0,          # total queries this session
        "total_latency": 0.0,      # cumulative query latency (seconds)
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ─────────────────────────────────────────────────────────────────────────────
#  Pipeline initialisation  (cached per session)
# ─────────────────────────────────────────────────────────────────────────────

def init_pipeline(
    data_dir: str,
    chroma_dir: str,
    collection_name: str,
    chunk_size: int,
    chunk_overlap: int,
    retriever_top_k: int,
    reranker_top_n: int,
) -> None:
    """Build or load the RAG pipeline and store it in session state."""
    st.session_state.init_error = ""
    try:
        with st.spinner("Initialising pipeline… (first run embeds all PDFs, ~2-3 min)"):
            pipeline = RAGPipeline(
                data_dir=data_dir,
                chroma_dir=chroma_dir,
                collection_name=collection_name,
                cache_path="./nodes_cache.pkl",
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                retriever_top_k=retriever_top_k,
                reranker_top_n=reranker_top_n,
            )
            pipeline.build_index()   # no-op if already indexed

        st.session_state.pipeline = pipeline
        st.session_state.pipeline_ready = True
        logger.info("Pipeline initialised from UI.")

    except Exception as exc:
        st.session_state.init_error = str(exc)
        st.session_state.pipeline_ready = False
        logger.error(f"Pipeline init failed: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
#  Sidebar
# ─────────────────────────────────────────────────────────────────────────────

def render_sidebar() -> None:
    with st.sidebar:
        st.title("📚 RAG Pipeline")
        st.caption("Gemini 1.5 Flash · ChromaDB · BM25 · CrossEncoder")
        st.divider()

        # ── pipeline status ───────────────────────────────────────────────────
        if st.session_state.pipeline_ready:
            st.markdown('<p class="status-ok">● Pipeline ready</p>', unsafe_allow_html=True)
        elif st.session_state.init_error:
            st.markdown('<p class="status-err">● Init failed</p>', unsafe_allow_html=True)
            st.error(st.session_state.init_error)
        else:
            st.markdown("○ Not initialised", unsafe_allow_html=True)

        st.divider()

        # ── configuration ─────────────────────────────────────────────────────
        st.subheader("Configuration")

        data_dir = st.text_input("PDF folder", value=str(_HERE / "data"))
        chroma_dir = st.text_input("ChromaDB path", value=str(_HERE / "chroma_db"))
        collection_name = st.text_input("Collection name", value="rag_papers")

        with st.expander("Advanced chunking / retrieval"):
            chunk_size = st.slider("Chunk size (tokens)", 128, 1024, 512, step=64)
            chunk_overlap = st.slider("Chunk overlap", 0, 200, 50, step=10)
            retriever_top_k = st.slider(
                "Candidates per retriever", 5, 20, 10,
                help="Number of chunks retrieved by each of BM25 and Dense before reranking.",
            )
            reranker_top_n = st.slider(
                "Final chunks (after rerank)", 1, 10, 5,
                help="How many CrossEncoder-reranked chunks are passed to the LLM.",
            )

        # ── init / reinit button ──────────────────────────────────────────────
        btn_label = (
            "Reinitialise pipeline"
            if st.session_state.pipeline_ready
            else "Initialise pipeline"
        )
        if st.button(btn_label, use_container_width=True, type="primary"):
            api_key = os.getenv("GOOGLE_API_KEY", "")
            if not api_key:
                st.error("GOOGLE_API_KEY not found in .env file.")
            else:
                init_pipeline(
                    data_dir=data_dir,
                    chroma_dir=chroma_dir,
                    collection_name=collection_name,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    retriever_top_k=retriever_top_k,
                    reranker_top_n=reranker_top_n,
                )
                st.rerun()

        st.divider()

        # ── session stats ─────────────────────────────────────────────────────
        st.subheader("Session stats")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Queries", st.session_state.query_count)
        with col2:
            avg_lat = (
                st.session_state.total_latency / st.session_state.query_count
                if st.session_state.query_count > 0
                else 0.0
            )
            st.metric("Avg latency", f"{avg_lat:.1f}s")

        # ── clear chat ────────────────────────────────────────────────────────
        st.divider()
        if st.button("Clear chat history", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.query_count = 0
            st.session_state.total_latency = 0.0
            st.rerun()

        # ── PDF list ──────────────────────────────────────────────────────────
        st.divider()
        st.subheader("Indexed PDFs")
        data_path = Path(data_dir)
        if data_path.exists():
            pdfs = sorted(data_path.glob("*.pdf"))
            if pdfs:
                for pdf in pdfs:
                    st.caption(f"📄 {pdf.name}")
            else:
                st.caption("No PDFs found in folder.")
        else:
            st.caption("Folder not found.")


# ─────────────────────────────────────────────────────────────────────────────
#  Source context cards
# ─────────────────────────────────────────────────────────────────────────────

def render_source_cards(contexts: List[str], scores: List[float]) -> None:
    """Render each retrieved passage as a styled card inside an expander."""
    if not contexts:
        return

    label = f"View {len(contexts)} source passage(s)"
    with st.expander(label, expanded=False):
        for i, (ctx, score) in enumerate(zip(contexts, scores), start=1):
            # Truncate very long passages for display
            display_text = ctx[:600] + ("…" if len(ctx) > 600 else "")
            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-score">#{i} &nbsp;·&nbsp; CrossEncoder score: {score:.4f}</div>
                    {display_text}
                </div>
                """,
                unsafe_allow_html=True,
            )


# ─────────────────────────────────────────────────────────────────────────────
#  Chat history renderer
# ─────────────────────────────────────────────────────────────────────────────

def render_chat_history() -> None:
    """Replay the full chat history from session state."""
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="user-bubble">{msg["content"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="assistant-bubble">{msg["content"]}</div>',
                unsafe_allow_html=True,
            )
            # Render source cards for assistant messages
            if msg.get("sources"):
                render_source_cards(
                    msg["sources"]["contexts"],
                    msg["sources"]["scores"],
                )


# ─────────────────────────────────────────────────────────────────────────────
#  Main page
# ─────────────────────────────────────────────────────────────────────────────

def render_main() -> None:
    st.title("Research Paper Q&A")
    st.caption(
        "Ask anything about the indexed papers: Attention/Transformers, RAG, RAGAS, "
        "Sentence-BERT, Lost-in-the-Middle, HyDE, Self-RAG."
    )

    # ── quick-start banner (shown until pipeline is ready) ────────────────────
    if not st.session_state.pipeline_ready:
        st.info(
            "**Get started:** open the sidebar, confirm the paths, "
            "then click **Initialise pipeline**. "
            "The first run will embed all 7 PDFs into ChromaDB (~2-3 min). "
            "Subsequent runs load instantly.",
            icon="ℹ️",
        )
        st.stop()   # don't render the chat input yet

    # ── chat history ──────────────────────────────────────────────────────────
    chat_container = st.container()
    with chat_container:
        render_chat_history()

    # ── example questions ─────────────────────────────────────────────────────
    if not st.session_state.chat_history:
        st.markdown("**Try one of these:**")
        example_questions = [
            "What is the main contribution of the Attention is All You Need paper?",
            "How does RAG differ from standard retrieval-augmented generation?",
            "What metrics does RAGAS use to evaluate RAG systems?",
            "Explain the lost-in-the-middle problem in long-context LLMs.",
            "How does HyDE improve retrieval quality?",
        ]
        cols = st.columns(len(example_questions))
        for col, q in zip(cols, example_questions):
            with col:
                if st.button(q[:45] + "…", use_container_width=True, key=f"ex_{q[:20]}"):
                    _run_query(q)
                    st.rerun()

    # ── query input ───────────────────────────────────────────────────────────
    st.divider()
    with st.form(key="chat_form", clear_on_submit=True):
        cols = st.columns([9, 1])
        with cols[0]:
            user_input = st.text_input(
                "Your question",
                placeholder="Ask a question about the research papers…",
                label_visibility="collapsed",
            )
        with cols[1]:
            submitted = st.form_submit_button("Send", use_container_width=True, type="primary")

    if submitted and user_input.strip():
        _run_query(user_input.strip())
        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
#  Query execution
# ─────────────────────────────────────────────────────────────────────────────

def _run_query(question: str) -> None:
    """
    Send a question through the pipeline, update session state with the result,
    and append both turns to chat_history.
    """
    pipeline: RAGPipeline = st.session_state.pipeline

    # Append user turn immediately
    st.session_state.chat_history.append(
        {"role": "user", "content": question, "sources": None}
    )

    with st.spinner("Thinking…"):
        try:
            t0 = time.perf_counter()
            result: Dict[str, Any] = pipeline.query(question)
            latency = time.perf_counter() - t0

            # Update stats
            st.session_state.query_count += 1
            st.session_state.total_latency += latency

            # Build assistant message
            answer_text = result["answer"]
            footer = f"\n\n<sub>⏱ {latency:.1f}s · {len(result['contexts'])} source(s)</sub>"

            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": answer_text + footer,
                    "sources": {
                        "contexts": result["contexts"],
                        "scores": result["scores"],
                    },
                }
            )
            logger.info(f"Query answered in {latency:.2f}s.")

        except Exception as exc:
            error_msg = f"**Error:** {exc}"
            st.session_state.chat_history.append(
                {"role": "assistant", "content": error_msg, "sources": None}
            )
            logger.error(f"Query error: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
#  App entry-point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    _init_session()
    render_sidebar()
    render_main()


if __name__ == "__main__":
    main()
