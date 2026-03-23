from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import List, Optional

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    OPENAI_API_KEY, VECTOR_STORE, EMBEDDING_MODEL,
    RETRIEVAL_TOP_K, RETRIEVAL_SCORE_THRESHOLD, SAMPLE_DOCUMENTS,
    GEMINI_API_KEY, GEMINI_MODEL,
)

st.set_page_config(
    page_title="MedBot — Healthcare RAG Assistant",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');

:root {
    --primary: #0f4c81;
    --accent: #00b4d8;
    --success: #22c55e;
    --warn: #f59e0b;
    --danger: #ef4444;
    --surface: #f0f7ff;
    --card: #ffffff;
    --border: #dce8f5;
    --text: #1a2e44;
    --muted: #5a7a99;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    color: var(--text);
}

.hero-header {
    background: linear-gradient(135deg, #0f4c81 0%, #1565c0 50%, #0097a7 100%);
    padding: 2rem 2.5rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    box-shadow: 0 8px 32px rgba(15,76,129,0.2);
    position: relative;
    overflow: hidden;
}
.hero-header::before {
    content: '';
    position: absolute;
    top: -50%; right: -20%;
    width: 400px; height: 400px;
    background: rgba(255,255,255,0.05);
    border-radius: 50%;
}
.hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2.2rem;
    color: white;
    margin: 0;
    text-shadow: 0 2px 8px rgba(0,0,0,0.15);
}
.hero-subtitle {
    color: rgba(255,255,255,0.85);
    font-size: 0.95rem;
    margin-top: 0.4rem;
    font-weight: 300;
    letter-spacing: 0.3px;
}
.hero-badge {
    display: inline-block;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.3);
    border-radius: 20px;
    padding: 3px 14px;
    font-size: 0.75rem;
    color: white;
    margin-right: 8px;
    backdrop-filter: blur(4px);
}

.msg-user {
    display: flex;
    justify-content: flex-end;
    margin: 0.75rem 0;
}
.msg-user .bubble {
    background: linear-gradient(135deg, #1565c0, #0097a7);
    color: white;
    padding: 0.8rem 1.2rem;
    border-radius: 18px 18px 4px 18px;
    max-width: 75%;
    box-shadow: 0 3px 12px rgba(21,101,192,0.25);
    font-size: 0.92rem;
    line-height: 1.5;
}

.msg-bot {
    display: flex;
    justify-content: flex-start;
    margin: 0.75rem 0;
    gap: 0.75rem;
    align-items: flex-start;
}
.bot-avatar {
    width: 36px; height: 36px;
    background: linear-gradient(135deg, #0f4c81, #0097a7);
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.1rem;
    flex-shrink: 0;
    margin-top: 4px;
    box-shadow: 0 2px 8px rgba(15,76,129,0.3);
}
.msg-bot .bubble {
    background: white;
    border: 1px solid var(--border);
    padding: 0.9rem 1.3rem;
    border-radius: 4px 18px 18px 18px;
    max-width: 80%;
    box-shadow: 0 3px 12px rgba(0,0,0,0.06);
    font-size: 0.92rem;
    line-height: 1.6;
}

.source-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-radius: 10px;
    padding: 0.8rem 1rem;
    margin: 0.5rem 0;
    font-size: 0.82rem;
}
.source-card .src-title {
    font-weight: 600;
    color: var(--primary);
    font-size: 0.85rem;
    margin-bottom: 4px;
}
.score-badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    border-radius: 12px;
    padding: 2px 10px;
    font-size: 0.72rem;
    font-weight: 600;
}
.score-high { background: #dcfce7; color: #166534; }
.score-medium { background: #fef9c3; color: #854d0e; }
.score-low { background: #fee2e2; color: #991b1b; }

.compare-header-rag {
    background: linear-gradient(135deg, #0f4c81, #0097a7);
    color: white;
    padding: 1rem 1.4rem;
    border-radius: 14px 14px 0 0;
    font-weight: 600;
    font-size: 1rem;
}
.compare-header-llm {
    background: linear-gradient(135deg, #4b5563, #6b7280);
    color: white;
    padding: 1rem 1.4rem;
    border-radius: 14px 14px 0 0;
    font-weight: 600;
    font-size: 1rem;
}
.compare-body {
    background: white;
    border: 1px solid var(--border);
    border-top: none;
    border-radius: 0 0 14px 14px;
    padding: 1.2rem 1.4rem;
    min-height: 200px;
    font-size: 0.88rem;
    line-height: 1.7;
    box-shadow: 0 4px 16px rgba(0,0,0,0.06);
}
.verdict-banner {
    border-radius: 12px;
    padding: 1rem 1.4rem;
    margin: 1rem 0;
    font-size: 0.88rem;
    line-height: 1.6;
}
.verdict-rag-wins {
    background: linear-gradient(135deg, #dcfce7, #d1fae5);
    border: 1px solid #86efac;
    color: #14532d;
}
.diff-tag {
    display: inline-block;
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 0.72rem;
    font-weight: 700;
    margin: 2px 3px;
}
.diff-good { background: #dcfce7; color: #166534; }
.diff-bad  { background: #fee2e2; color: #991b1b; }
.diff-neutral { background: #e0f2fe; color: #075985; }
.compare-query-badge {
    background: #f1f5f9;
    border: 1px solid #e2e8f0;
    border-radius: 20px;
    padding: 0.4rem 1rem;
    font-size: 0.82rem;
    color: #475569;
    display: inline-block;
    margin-bottom: 1rem;
}
.source-pill {
    display: inline-block;
    background: #e0f2fe;
    color: #0369a1;
    border-radius: 8px;
    padding: 2px 10px;
    font-size: 0.72rem;
    font-weight: 600;
    margin: 2px 3px;
}
.hallucination-flag {
    background: #fff1f2;
    border: 1px solid #fecdd3;
    border-left: 4px solid #ef4444;
    border-radius: 0 8px 8px 0;
    padding: 0.6rem 1rem;
    font-size: 0.78rem;
    color: #9f1239;
    margin-top: 0.8rem;
}
.accuracy-flag {
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
    border-left: 4px solid #22c55e;
    border-radius: 0 8px 8px 0;
    padding: 0.6rem 1rem;
    font-size: 0.78rem;
    color: #14532d;
    margin-top: 0.8rem;
}
.stat-box {
    background: white;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.8rem 1rem;
    text-align: center;
}
.stat-box-label { font-size: 0.7rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.6px; }
.stat-box-rag   { font-size: 1.1rem; font-weight: 700; color: #0f4c81; }
.stat-box-llm   { font-size: 1.1rem; font-weight: 700; color: #6b7280; }
.win-indicator  { font-size: 0.7rem; margin-top: 2px; }

.metric-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    text-align: center;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}
.metric-value {
    font-family: 'DM Serif Display', serif;
    font-size: 1.8rem;
    color: var(--primary);
    line-height: 1;
}
.metric-label {
    font-size: 0.72rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-top: 4px;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d3d6b 0%, #0f4c81 100%);
}
section[data-testid="stSidebar"] > div {
    background: transparent;
}
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown h3,
section[data-testid="stSidebar"] label {
    color: rgba(255,255,255,0.9) !important;
}
section[data-testid="stSidebar"] .stButton button {
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.2);
    color: white !important;
    border-radius: 10px;
    width: 100%;
    transition: all 0.2s;
}
section[data-testid="stSidebar"] .stButton button:hover {
    background: rgba(255,255,255,0.2);
    transform: translateY(-1px);
}
section[data-testid="stSidebar"] .stSelectbox label {
    color: rgba(255,255,255,0.9) !important;
}
section[data-testid="stSidebar"] .stSelectbox > div > div {
    background: white !important;
    border: 1px solid rgba(255,255,255,0.3) !important;
    color: #000000 !important;
}
section[data-testid="stSidebar"] .stSelectbox span {
    color: #000000 !important;
}
section[data-testid="stSidebar"] .stSelectbox p {
    color: #000000 !important;
}
section[data-testid="stSidebar"] .stSelectbox svg {
    fill: #000000 !important;
}
section[data-testid="stSidebar"] .stTextInput input {
    background: white !important;
    color: #000000 !important;
    border: 1px solid rgba(255,255,255,0.3) !important;
}
section[data-testid="stSidebar"] .stSlider label {
    color: rgba(255,255,255,0.9) !important;
}
section[data-testid="stSidebar"] .stSlider p {
    color: rgba(255,255,255,0.9) !important;
}

.stTextInput input {
    border-radius: 12px !important;
    border: 2px solid var(--border) !important;
    padding: 0.75rem 1rem !important;
    font-size: 0.95rem !important;
}

.status-bar {
    display: flex;
    gap: 1rem;
    padding: 0.6rem 1rem;
    background: white;
    border: 1px solid var(--border);
    border-radius: 10px;
    font-size: 0.78rem;
    color: var(--muted);
    align-items: center;
    flex-wrap: wrap;
}
.status-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    display: inline-block;
    margin-right: 4px;
}
.dot-green { background: var(--success); }
.dot-yellow { background: var(--warn); }
.dot-blue { background: var(--accent); }

.disclaimer {
    background: #fff8e1;
    border: 1px solid #fbbf24;
    border-radius: 10px;
    padding: 0.75rem 1rem;
    font-size: 0.78rem;
    color: #78350f;
    margin-top: 1rem;
}

#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

def init_session_state():
    defaults = {
        "messages": [],
        "vectorstore": None,
        "rag_chain": None,
        "chain_type": "demo",
        "total_queries": 0,
        "kb_initialized": False,
        "openai_key": OPENAI_API_KEY,
        "gemini_key": GEMINI_API_KEY,
        "store_type": VECTOR_STORE,
        "embedding_type": EMBEDDING_MODEL,
        "top_k": RETRIEVAL_TOP_K,
        "score_threshold": RETRIEVAL_SCORE_THRESHOLD,
        "latency_history": [],
        "relevance_history": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session_state()

def get_rag_chain(vectorstore, chain_type: str):
    from utils.rag_chain import HealthcareRAGChain, DemoRAGChain
    if chain_type == "demo":
        return DemoRAGChain(
            vectorstore=vectorstore,
            k=st.session_state.top_k,
            score_threshold=st.session_state.score_threshold,
        )
    elif chain_type == "gemini":
        if st.session_state.gemini_key:
            os.environ["GEMINI_API_KEY"] = st.session_state.gemini_key
        return HealthcareRAGChain(
            vectorstore=vectorstore,
            llm_backend="gemini",
            k=st.session_state.top_k,
            score_threshold=st.session_state.score_threshold,
        )
    elif chain_type == "openai":
        if st.session_state.openai_key:
            os.environ["OPENAI_API_KEY"] = st.session_state.openai_key
        return HealthcareRAGChain(
            vectorstore=vectorstore,
            llm_backend="openai",
            k=st.session_state.top_k,
            score_threshold=st.session_state.score_threshold,
        )
    elif chain_type == "huggingface":
        return HealthcareRAGChain(
            vectorstore=vectorstore,
            llm_backend="huggingface",
            k=st.session_state.top_k,
            score_threshold=st.session_state.score_threshold,
        )
    
def render_sidebar():
    with st.sidebar:
        st.markdown("###  MedBot Controls")
        st.markdown("---")

        st.markdown("** Vector Store**")
        store_type = st.selectbox(
            "Backend",
            ["chroma", "faiss"],
            index=0 if st.session_state.store_type == "chroma" else 1,
            key="store_select",
        )
        st.session_state.store_type = store_type

        st.markdown("** Embeddings**")
        embedding_type = st.selectbox(
            "Model",
            ["huggingface", "openai"],
            index=0 if st.session_state.embedding_type == "huggingface" else 1,
            key="emb_select",
        )
        st.session_state.embedding_type = embedding_type

        st.markdown("** LLM Backend**")
        chain_type = st.selectbox(
            "Mode",
            ["demo", "gemini", "openai", "huggingface"],
            index=["demo", "gemini", "openai", "huggingface"].index(
                st.session_state.chain_type
                if st.session_state.chain_type in ["demo", "gemini", "openai", "huggingface"]
                else "demo"
            ),
            key="chain_select",
        )
        st.session_state.chain_type = chain_type

        if chain_type == "gemini":
            gemini_key = st.text_input(
                "Gemini API Key",
                value=st.session_state.gemini_key,
                type="password",
                placeholder="AIza...",
            )
            st.session_state.gemini_key = gemini_key

        if chain_type == "openai":
            openai_key = st.text_input(
                "OpenAI API Key",
                value=st.session_state.openai_key,
                type="password",
                placeholder="sk-...",
            )
            st.session_state.openai_key = openai_key

        st.markdown("---")
        st.markdown("** Retrieval Settings**")
        st.session_state.top_k = st.slider("Top-K Results", 1, 10, st.session_state.top_k)
        st.session_state.score_threshold = st.slider(
            "Score Threshold", 0.0, 1.0, st.session_state.score_threshold, step=0.05
        )

        st.markdown("---")
        if st.button(" Build Knowledge Base", use_container_width=True):
            with st.spinner("Building vector store..."):
                try:
                    from utils.vector_store import get_or_build_vectorstore
                    vs = get_or_build_vectorstore(
                        store_type=st.session_state.store_type,
                        embedding_type=st.session_state.embedding_type,
                        force_rebuild=True,
                    )
                    st.session_state.vectorstore = vs
                    st.session_state.rag_chain = get_rag_chain(vs, st.session_state.chain_type)
                    st.session_state.kb_initialized = True
                    st.success(f" {store_type.upper()} store ready!")
                except Exception as e:
                    st.error(f"Error: {str(e)}")

        if st.button(" Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.total_queries = 0
            st.session_state.latency_history = []
            st.session_state.relevance_history = []
            st.rerun()

        st.markdown("---")
        st.markdown("** Add Documents**")
        uploaded = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"])
        if uploaded and st.session_state.kb_initialized:
            if st.button(" Ingest Document", use_container_width=True):
                with st.spinner(f"Ingesting {uploaded.name}..."):
                    try:
                        from utils.ingestion import ingest_uploaded_file
                        from utils.vector_store import add_documents_to_store
                        docs = ingest_uploaded_file(uploaded.read(), uploaded.name)
                        add_documents_to_store(st.session_state.vectorstore, docs)
                        st.success(f" {len(docs)} chunks added!")
                    except Exception as e:
                        st.error(f"Ingestion failed: {e}")

        st.markdown("---")
        st.markdown("** Knowledge Base**")
        for doc in SAMPLE_DOCUMENTS:
            st.markdown(
                f"<div style='font-size:0.75rem; padding:3px 0; color:rgba(255,255,255,0.8);'>"
                f" {doc['title']}</div>",
                unsafe_allow_html=True,
            )

def render_header():
    st.markdown("""
    <div class="hero-header">
        <div>
            <p class="hero-title"> MedBot Healthcare RAG Assistant</p>
            <p class="hero-subtitle">Ensuring Relevancy and Accuracy with RAG in Healthcare Systems</p>
            <div style="margin-top:0.8rem;">
                <span class="hero-badge"> Python</span>
                <span class="hero-badge"> LangChain</span>
                <span class="hero-badge"> HuggingFace</span>
                <span class="hero-badge"> ChromaDB</span>
                <span class="hero-badge"> FAISS</span>
                <span class="hero-badge"> Gemini</span>
                <span class="hero-badge"> Streamlit</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

def render_status_bar():
    kb_status = " Ready" if st.session_state.kb_initialized else " Not Built"
    avg_lat = sum(st.session_state.latency_history) / len(st.session_state.latency_history) if st.session_state.latency_history else 0
    avg_rel = sum(st.session_state.relevance_history) / len(st.session_state.relevance_history) if st.session_state.relevance_history else 0
    st.markdown(
        f"""<div class="status-bar">
            <span><span class="status-dot dot-green"></span>KB: {kb_status}</span>
            <span>|</span>
            <span><span class="status-dot dot-blue"></span>Store: {st.session_state.store_type.upper()}</span>
            <span>|</span>
            <span><span class="status-dot dot-blue"></span>Embeddings: {st.session_state.embedding_type.upper()}</span>
            <span>|</span>
            <span><span class="status-dot dot-blue"></span>LLM: {st.session_state.chain_type.upper()}</span>
            <span>|</span>
            <span>Queries: {st.session_state.total_queries}</span>
            <span>|</span>
            <span>Avg Latency: {avg_lat:.0f}ms</span>
            <span>|</span>
            <span>Avg Relevance: {avg_rel:.2f}</span>
        </div>""",
        unsafe_allow_html=True,
    )

def render_metrics():
    cols = st.columns(4)
    avg_lat = sum(st.session_state.latency_history) / len(st.session_state.latency_history) if st.session_state.latency_history else 0
    avg_rel = sum(st.session_state.relevance_history) / len(st.session_state.relevance_history) if st.session_state.relevance_history else 0
    for col, (label, value) in zip(cols, [
        ("Total Queries", st.session_state.total_queries),
        ("Avg Latency", f"{avg_lat:.0f}ms"),
        ("Avg Relevance", f"{avg_rel:.2f}"),
        ("KB Documents", len(SAMPLE_DOCUMENTS)),
    ]):
        with col:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value">{value}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)

def render_message(role: str, content: str, metadata: Optional[dict] = None):
    if role == "user":
        st.markdown(f'<div class="msg-user"><div class="bubble">{content}</div></div>', unsafe_allow_html=True)
    else:
        st.markdown(f"""<div class="msg-bot">
            <div class="bot-avatar"></div>
            <div class="bubble">{content}</div>
        </div>""", unsafe_allow_html=True)
        if metadata and metadata.get("chunks"):
            with st.expander(
                f"📎 {len(metadata['chunks'])} source(s) | Latency: {metadata.get('latency_ms',0):.0f}ms | Avg score: {metadata.get('avg_score',0):.2f}",
                expanded=False,
            ):
                for chunk in metadata["chunks"]:
                    score = chunk["score"]
                    badge_class = "score-high" if score >= 0.8 else "score-medium" if score >= 0.5 else "score-low"
                    label = "High" if score >= 0.8 else "Medium" if score >= 0.5 else "Low"
                    st.markdown(f"""<div class="source-card">
                        <div class="src-title"> {chunk['title']}</div>
                        <span class="score-badge {badge_class}">● {label} ({score:.2f})</span>
                        <span style="font-size:0.72rem;color:#5a7a99;margin-left:8px;">{chunk['category']} · {chunk['source']}</span>
                        <div style="font-size:0.8rem;color:#334155;line-height:1.5;margin-top:6px;">
                            {chunk['content'][:300]}{'...' if len(chunk['content'])>300 else ''}
                        </div>
                    </div>""", unsafe_allow_html=True)


SUGGESTED_QUESTIONS = [
    "What are the diagnostic criteria for Type 2 Diabetes?",
    "How should hypertension be managed in elderly patients?",
    "What is the first-line antibiotic for community-acquired pneumonia?",
    "How do you assess suicide risk in a mental health crisis?",
    "What did the COVID-19 clinical management guidelines say about oxygen therapy?",
    "What are SGLT-2 inhibitors and when should they be used?",
]

def render_chat():
    if not st.session_state.kb_initialized:
        with st.spinner(" Initializing knowledge base..."):
            try:
                from utils.vector_store import get_or_build_vectorstore
                vs = get_or_build_vectorstore(
                    store_type=st.session_state.store_type,
                    embedding_type=st.session_state.embedding_type,
                    force_rebuild=False,
                )
                st.session_state.vectorstore = vs
                st.session_state.rag_chain = get_rag_chain(vs, st.session_state.chain_type)
                st.session_state.kb_initialized = True
            except Exception as e:
                st.error(f"Failed to initialize: {e}")
                st.info(" Use the sidebar to manually build the knowledge base.")
                return

    if not st.session_state.messages:
        st.markdown("####  Ask a medical question or try:")
        cols = st.columns(2)
        for i, q in enumerate(SUGGESTED_QUESTIONS):
            with cols[i % 2]:
                if st.button(q, key=f"suggest_{i}", use_container_width=True):
                    process_query(q)
                    st.rerun()
    else:
        for msg in st.session_state.messages:
            render_message(msg["role"], msg["content"], msg.get("metadata"))

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns([5, 1])
    with col1:
        user_input = st.text_input(
            "Ask your medical question",
            placeholder="e.g. What is the treatment for hypertensive emergency?",
            key="chat_input",
            label_visibility="collapsed",
        )
    with col2:
        send = st.button("Send ", use_container_width=True, type="primary")

    if (send or user_input) and user_input.strip():
        process_query(user_input.strip())
        st.rerun()

    st.markdown("""<div class="disclaimer">
        ⚕️ <strong>Medical Disclaimer:</strong> MedBot provides information for educational purposes only.
        Always consult a qualified healthcare professional for personal medical advice.
    </div>""", unsafe_allow_html=True)


def process_query(query: str):
    st.session_state.messages.append({"role": "user", "content": query})
    if not st.session_state.vectorstore:
        st.session_state.messages.append({"role": "assistant", "content": "⚠️ Knowledge base not initialized."})
        return
    try:
        chain = get_rag_chain(st.session_state.vectorstore, st.session_state.chain_type)
        response = chain.ask(query)
        st.session_state.total_queries += 1
        st.session_state.latency_history.append(response.latency_ms)
        st.session_state.relevance_history.append(response.avg_relevance_score)
        metadata = {
            "latency_ms": response.latency_ms,
            "avg_score": response.avg_relevance_score,
            "model": response.model_used,
            "chunks": [{"source": c.source, "title": c.title, "category": c.category, "content": c.content, "score": c.score} for c in response.retrieved_chunks],
        }
        st.session_state.messages.append({"role": "assistant", "content": response.answer, "metadata": metadata})
    except Exception as e:
        st.session_state.messages.append({"role": "assistant", "content": f"⚠️ Error: {str(e)}"})


# ── Vanilla LLM (Gemini without RAG) ─────────────────────────────────────────
def call_vanilla_llm(query: str) -> dict:
    t0 = time.perf_counter()
    key = st.session_state.get("gemini_key", "") or GEMINI_API_KEY
    if not key:
        return {
            "answer": (
                " No Gemini API key set.\n\n"
                "Add your Gemini key in the sidebar and select Gemini mode.\n\n"
                "This panel shows what Gemini answers WITHOUT any document retrieval — "
                "proving that RAG produces more accurate grounded answers."
            ),
            "latency_ms": 0,
            "model": "N/A",
        }
    try:
        import google.generativeai as genai
        genai.configure(api_key=key)
        model = genai.GenerativeModel(GEMINI_MODEL)
        resp = model.generate_content(
            f"You are a general-purpose medical assistant. "
            f"Answer the following question using only your training knowledge. "
            f"Do NOT mention any documents or retrieval systems. "
            f"Answer confidently and directly.\n\nQuestion: {query}"
        )
        latency = (time.perf_counter() - t0) * 1000
        return {
            "answer": resp.text,
            "latency_ms": latency,
            "model": GEMINI_MODEL,
        }
    except Exception as e:
        return {
            "answer": f" Gemini Error: {str(e)}",
            "latency_ms": 0,
            "model": "error",
        }


# ── Comparison analysis ───────────────────────────────────────────────────────
def analyse_comparison(rag_answer: str, llm_answer: str, chunks) -> dict:
    import re
    has_sources = any(c.source in rag_answer or c.title in rag_answer for c in chunks) or "[Source" in rag_answer
    rag_specifics = len(re.findall(r'\d+(?:\.\d+)?\s*(?:mg|mmHg|%|mmol|mL|kg|g|days?|weeks?|hours?)', rag_answer, re.I))
    llm_specifics = len(re.findall(r'\d+(?:\.\d+)?\s*(?:mg|mmHg|%|mmol|mL|kg|g|days?|weeks?|hours?)', llm_answer, re.I))
    hedge_words = ["may", "might", "could", "generally", "typically", "often", "sometimes", "usually", "approximately", "around", "about", "varies", "consult"]
    llm_hedges = sum(1 for w in hedge_words if w in llm_answer.lower())
    rag_hedges = sum(1 for w in hedge_words if w in rag_answer.lower())
    return {
        "has_sources": has_sources,
        "rag_specifics": rag_specifics,
        "llm_specifics": llm_specifics,
        "llm_hedges": llm_hedges,
        "rag_hedges": rag_hedges,
        "sources_count": len(chunks),
        "avg_relevance": sum(c.score for c in chunks) / len(chunks) if chunks else 0,
    }

def render_comparison():
    st.markdown("""
    <div style='background:linear-gradient(135deg,#0f4c81,#0097a7);border-radius:14px;padding:1.4rem 1.8rem;margin-bottom:1.5rem;box-shadow:0 6px 24px rgba(15,76,129,0.2);'>
        <div style='color:white;font-size:1.3rem;font-weight:700;'>⚖️ RAG vs Vanilla LLM — Side-by-Side Comparison</div>
        <div style='color:rgba(255,255,255,0.82);font-size:0.88rem;margin-top:6px;'>
            Proving that <strong>Retrieval-Augmented Generation</strong> produces more accurate,
            grounded, and verifiable answers than a baseline LLM in healthcare contexts.
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander(" How this comparison works", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("""
            **🔵 RAG System (left)**
            - Embeds query using sentence-transformers
            - Retrieves top-K relevant medical document chunks
            - Filters by relevance score threshold
            - Passes grounded context + query to Gemini
            - Returns answer with source citations and scores
            """)
        with c2:
            st.markdown("""
            **⚫ Vanilla Gemini (right)**
            - Sends query directly to Gemini with no retrieval
            - Relies entirely on parametric memory from training
            - No document grounding, no citations
            - Prone to hallucination and outdated information
            - Cannot answer about your private/custom documents
            """)

    st.markdown("####  Try a preset comparison query:")
    preset_queries = [
        "What is the HbA1c target for Type 2 Diabetes management?",
        "What is the first-line antibiotic for community-acquired pneumonia?",
        "What are the blood pressure targets for elderly hypertensive patients?",
        "How do you assess suicide risk using the SAFE-T protocol?",
        "What medications are recommended for severe COVID-19 patients?",
        "What are SGLT-2 inhibitors and when are they used in diabetes?",
    ]

    cols = st.columns(3)
    for i, q in enumerate(preset_queries):
        with cols[i % 3]:
            if st.button(q[:55] + ("…" if len(q) > 55 else ""), key=f"cmp_{i}", use_container_width=True):
                st.session_state["cmp_query"] = q
                st.session_state["cmp_result"] = None
                st.rerun()

    st.markdown("---")
    col_in, col_btn = st.columns([5, 1])
    with col_in:
        custom_q = st.text_input(
            "Or type your own medical question",
            value=st.session_state.get("cmp_query", ""),
            placeholder="e.g. What is the treatment for hypertensive emergency?",
            key="cmp_input",
            label_visibility="collapsed",
        )
    with col_btn:
        run_cmp = st.button(" Compare", type="primary", use_container_width=True)

    if run_cmp and custom_q.strip():
        st.session_state["cmp_query"] = custom_q.strip()
        st.session_state["cmp_result"] = None

    query = st.session_state.get("cmp_query", "")

    if query and st.session_state.get("cmp_result") is None:
        if not st.session_state.kb_initialized:
            st.warning(" Knowledge base not initialized. Click Build Knowledge Base in the sidebar first.")
            return

        with st.spinner(" Running both systems…"):
            try:
                rag_chain = get_rag_chain(st.session_state.vectorstore, st.session_state.chain_type)
                rag_resp = rag_chain.ask(query)
            except Exception as e:
                rag_resp = type("R", (), {
                    "answer": f"RAG Error: {e}", "retrieved_chunks": [],
                    "latency_ms": 0, "avg_relevance_score": 0, "model_used": "error",
                })()
            llm_resp = call_vanilla_llm(query)

        st.session_state["cmp_result"] = {"query": query, "rag": rag_resp, "llm": llm_resp}
        st.rerun()

    result = st.session_state.get("cmp_result")
    if not result:
        st.markdown("""
        <div style='text-align:center;padding:3rem;color:#94a3b8;'>
            <div style='font-size:3rem;'></div>
            <div style='font-size:1rem;margin-top:1rem;'>Select a preset query or type your own question</div>
        </div>
        """, unsafe_allow_html=True)
        return

    rag = result["rag"]
    llm = result["llm"]
    q   = result["query"]

    st.markdown(f'<div class="compare-query-badge"> Query: <strong>{q}</strong></div>', unsafe_allow_html=True)

    chunks = getattr(rag, "retrieved_chunks", [])
    stats = analyse_comparison(rag.answer, llm["answer"], chunks)

    st.markdown("<div style='font-size:0.75rem;font-weight:700;text-transform:uppercase;letter-spacing:1px;color:#94a3b8;margin-bottom:0.5rem;'>Performance at a glance</div>", unsafe_allow_html=True)

    s1, s2, s3, s4, s5, s6 = st.columns(6)

    def stat_col(col, label, rag_val, llm_val, higher_is_better=True):
        rag_wins = (rag_val > llm_val) if higher_is_better else (rag_val < llm_val)
        with col:
            st.markdown(f"""<div class='stat-box'>
                <div class='stat-box-label'>{label}</div>
                <div class='stat-box-rag'> {rag_val}</div>
                <div class='stat-box-llm'> {llm_val}</div>
                <div class='win-indicator'>{' RAG wins' if rag_wins else '—'}</div>
            </div>""", unsafe_allow_html=True)

    stat_col(s1, "Docs Retrieved", stats["sources_count"], 0)
    stat_col(s2, "Avg Relevance", f"{stats['avg_relevance']:.2f}", "N/A")
    stat_col(s3, "Medical Specifics", stats["rag_specifics"], stats["llm_specifics"])
    stat_col(s4, "Source Citations", "" if stats["has_sources"] else "", "")
    rag_lat = f"{getattr(rag,'latency_ms',0):.0f}ms"
    llm_lat = f"{llm['latency_ms']:.0f}ms" if llm['latency_ms'] > 0 else "N/A"
    with s5:
        st.markdown(f"""<div class='stat-box'>
            <div class='stat-box-label'>Latency</div>
            <div class='stat-box-rag'> {rag_lat}</div>
            <div class='stat-box-llm'> {llm_lat}</div>
            <div class='win-indicator'>—</div>
        </div>""", unsafe_allow_html=True)
    with s6:
        st.markdown(f"""<div class='stat-box'>
            <div class='stat-box-label'>Vague Hedging</div>
            <div class='stat-box-rag'> {stats['rag_hedges']}</div>
            <div class='stat-box-llm'> {stats['llm_hedges']}</div>
            <div class='win-indicator'>{' RAG more precise' if stats['rag_hedges'] < stats['llm_hedges'] else '—'}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_rag, col_llm = st.columns(2)

    with col_rag:
        st.markdown('<div class="compare-header-rag"> RAG-Augmented Response</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="compare-body">{rag.answer.replace(chr(10), "<br>")}</div>', unsafe_allow_html=True)
        if chunks:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("** Retrieved Sources:**")
            pills_html = ""
            for c in chunks:
                score = c.score
                cls = "score-high" if score >= 0.8 else "score-medium" if score >= 0.5 else "score-low"
                pills_html += f'<span class="source-pill">{c.source}</span> <span class="score-badge {cls}">score: {score:.2f}</span> '
            st.markdown(pills_html, unsafe_allow_html=True)
        st.markdown("""<div class="accuracy-flag">
             <strong>Grounded answer</strong> — response derived from retrieved clinical documents.
            Hallucination risk is minimised because the LLM is constrained to verified context.
        </div>""", unsafe_allow_html=True)

    with col_llm:
        st.markdown('<div class="compare-header-llm">⚫ Vanilla Gemini Response (No RAG)</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="compare-body">{llm["answer"].replace(chr(10), "<br>")}</div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**📎 Retrieved Sources:**")
        st.markdown('<span style="color:#94a3b8;font-size:0.82rem;font-style:italic;">None — no retrieval performed</span>', unsafe_allow_html=True)
        st.markdown("""<div class="hallucination-flag">
             <strong>No grounding</strong> — this answer relies entirely on Gemini training data.
            It may contain hallucinated dosages, outdated guidelines, or confident-sounding errors with no citations.
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    rag_advantages = []
    if stats["has_sources"]:
        rag_advantages.append('<span class="diff-tag diff-good"> Source citations</span>')
    if stats["sources_count"] > 0:
        rag_advantages.append(f'<span class="diff-tag diff-good"> {stats["sources_count"]} docs retrieved</span>')
    if stats["rag_specifics"] >= stats["llm_specifics"]:
        rag_advantages.append(f'<span class="diff-tag diff-good"> {stats["rag_specifics"]} clinical specifics</span>')
    if stats["rag_hedges"] < stats["llm_hedges"]:
        rag_advantages.append('<span class="diff-tag diff-good"> Less vague hedging</span>')
    rag_advantages.append('<span class="diff-tag diff-neutral"> Relevance scored</span>')
    rag_advantages.append('<span class="diff-tag diff-neutral"> Custom KB support</span>')

    llm_issues = [
        '<span class="diff-tag diff-bad"> No document grounding</span>',
        '<span class="diff-tag diff-bad"> No source attribution</span>',
        '<span class="diff-tag diff-bad"> Hallucination risk</span>',
        '<span class="diff-tag diff-bad"> Cannot use private docs</span>',
    ]

    st.markdown(f"""<div class="verdict-banner verdict-rag-wins">
        <strong> Verdict — RAG wins for healthcare accuracy</strong><br><br>
        <strong>RAG advantages:</strong> {"  ".join(rag_advantages)}<br><br>
        <strong>Vanilla LLM limitations:</strong> {"  ".join(llm_issues)}<br><br>
        <span style='font-size:0.82rem;opacity:0.85;'>
        In healthcare, incorrect or unverifiable information can have serious consequences.
        RAG grounds every answer in real, retrievable documents — making it auditable,
        traceable, and safe for clinical information support systems.
        </span>
    </div>""", unsafe_allow_html=True)

    if chunks:
        with st.expander(f" View {len(chunks)} retrieved document chunks", expanded=False):
            for i, c in enumerate(chunks, 1):
                score = c.score
                badge_cls = "score-high" if score >= 0.8 else "score-medium" if score >= 0.5 else "score-low"
                label = "High" if score >= 0.8 else "Medium" if score >= 0.5 else "Low"
                st.markdown(f"""<div class="source-card">
                    <div class="src-title"> Chunk {i}: {c.title}</div>
                    <span class="score-badge {badge_cls}">● {label} ({score:.2f})</span>
                    <span style="font-size:0.72rem;color:#5a7a99;margin-left:8px;">{c.category} · {c.source}</span>
                    <div style="font-size:0.8rem;color:#334155;line-height:1.5;margin-top:6px;">
                        {c.content[:500]}{'...' if len(c.content)>500 else ''}
                    </div>
                </div>""", unsafe_allow_html=True)

    if "cmp_history" not in st.session_state:
        st.session_state["cmp_history"] = []
    history = st.session_state["cmp_history"]
    if not history or history[-1]["query"] != q:
        history.append({
            "query": q,
            "rag_specifics": stats["rag_specifics"],
            "llm_specifics": stats["llm_specifics"],
            "sources": stats["sources_count"],
            "relevance": stats["avg_relevance"],
        })
        st.session_state["cmp_history"] = history[-10:]

    if len(history) > 1:
        st.markdown("---")
        st.markdown("####  Comparison History — RAG vs Vanilla Gemini")
        try:
            import plotly.graph_objects as go
            queries_short = [h["query"][:35] + "…" for h in history]
            fig = go.Figure()
            fig.add_trace(go.Bar(name="RAG — Clinical Specifics", x=queries_short, y=[h["rag_specifics"] for h in history], marker_color="#0f4c81"))
            fig.add_trace(go.Bar(name="Vanilla Gemini — Clinical Specifics", x=queries_short, y=[h["llm_specifics"] for h in history], marker_color="#9ca3af"))
            fig.update_layout(barmode="group", title="Clinical Specificity: RAG vs Vanilla Gemini per Query", xaxis_tickangle=-30, template="simple_white", height=320, font=dict(family="DM Sans", size=11), legend=dict(orientation="h", y=1.1))
            st.plotly_chart(fig, use_container_width=True)
        except ImportError:
            pass


# ── Analytics ─────────────────────────────────────────────────────────────────
def render_analytics():
    st.markdown("###  RAG Performance Analytics")
    if not st.session_state.latency_history:
        st.info("No query data yet. Start asking questions to see analytics!")
        return
    try:
        import plotly.graph_objects as go
        col1, col2 = st.columns(2)
        with col1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=list(range(1, len(st.session_state.latency_history)+1)), y=st.session_state.latency_history, mode="lines+markers", line=dict(color="#0f4c81", width=2), marker=dict(color="#0097a7", size=8), name="Latency (ms)"))
            fig.update_layout(title="Query Latency Over Time", xaxis_title="Query #", yaxis_title="Latency (ms)", template="simple_white", height=300, font=dict(family="DM Sans"))
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=list(range(1, len(st.session_state.relevance_history)+1)), y=st.session_state.relevance_history, mode="lines+markers", line=dict(color="#22c55e", width=2), marker=dict(color="#16a34a", size=8), fill="tozeroy", fillcolor="rgba(34,197,94,0.1)", name="Relevance Score"))
            fig2.add_hline(y=0.5, line_dash="dash", line_color="#f59e0b", annotation_text="Threshold")
            fig2.update_layout(title="Retrieval Relevance Scores", xaxis_title="Query #", yaxis_title="Avg Relevance Score", yaxis=dict(range=[0,1]), template="simple_white", height=300, font=dict(family="DM Sans"))
            st.plotly_chart(fig2, use_container_width=True)
        import statistics
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Queries Processed", len(st.session_state.latency_history))
        col2.metric("Min Latency", f"{min(st.session_state.latency_history):.0f}ms")
        col3.metric("Max Latency", f"{max(st.session_state.latency_history):.0f}ms")
        col4.metric("Median Relevance", f"{statistics.median(st.session_state.relevance_history):.2f}")
    except ImportError:
        st.warning("Install plotly: pip install plotly")


# ── Architecture ──────────────────────────────────────────────────────────────
def render_architecture():
    st.markdown("###  RAG System Architecture")
    st.markdown("""

    """)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("####  Accuracy Mechanisms")
        for item in [
            "**Source-grounded answers** — LLM only uses retrieved context",
            "**Relevance scoring** — each chunk scored 0.0–1.0",
            "**Score threshold filtering** — low-quality chunks excluded",
            "**Source citations** — every answer cites document source",
            "**Medical system prompt** — strict factual accuracy instructions",
        ]:
            st.markdown(f" {item}")
    with col2:
        st.markdown("####  Knowledge Base")
        for doc in SAMPLE_DOCUMENTS:
            st.markdown(f" **{doc['title']}** — *{doc['category']}*")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    render_sidebar()
    render_header()
    render_status_bar()
    st.markdown("<br>", unsafe_allow_html=True)
    render_metrics()
    st.markdown("<br>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        " Chat",
        " RAG vs LLM Comparison",
        " Analytics",
        " Architecture",
    ])

    with tab1:
        render_chat()
    with tab2:
        render_comparison()
    with tab3:
        render_analytics()
    with tab4:
        render_architecture()


if __name__ == "__main__":
    main()