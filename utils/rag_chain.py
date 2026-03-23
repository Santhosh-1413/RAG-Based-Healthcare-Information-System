"""
utils/rag_chain.py — LangChain RAG pipeline with Gemini, OpenAI and HuggingFace support
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import List, Optional

from langchain.schema import Document

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    OPENAI_API_KEY, OPENAI_MODEL, SYSTEM_PROMPT,
    RETRIEVAL_TOP_K, RETRIEVAL_SCORE_THRESHOLD,
    GEMINI_API_KEY, GEMINI_MODEL,
)
from utils.vector_store import similarity_search_with_scores


@dataclass
class RetrievedChunk:
    document: Document
    score: float

    @property
    def source(self) -> str:
        return self.document.metadata.get("source", "Unknown")

    @property
    def title(self) -> str:
        return self.document.metadata.get("title", "Untitled")

    @property
    def category(self) -> str:
        return self.document.metadata.get("category", "General")

    @property
    def content(self) -> str:
        return self.document.page_content

    @property
    def relevance_label(self) -> str:
        if self.score >= 0.8:
            return "High"
        elif self.score >= 0.5:
            return "Medium"
        return "Low"


@dataclass
class RAGResponse:
    answer: str
    retrieved_chunks: List[RetrievedChunk]
    query: str
    latency_ms: float
    model_used: str
    avg_relevance_score: float = 0.0
    sources: List[str] = field(default_factory=list)

    def __post_init__(self):
        if self.retrieved_chunks:
            self.avg_relevance_score = sum(c.score for c in self.retrieved_chunks) / len(self.retrieved_chunks)
            self.sources = list({c.source for c in self.retrieved_chunks})


class HealthcareRAGChain:
    def __init__(
        self,
        vectorstore,
        llm_backend: str = "gemini",
        k: int = RETRIEVAL_TOP_K,
        score_threshold: float = RETRIEVAL_SCORE_THRESHOLD,
    ):
        self.vectorstore = vectorstore
        self.llm_backend = llm_backend
        self.k = k
        self.score_threshold = score_threshold
        self._llm = None
        self._gemini_client = None
        if llm_backend == "gemini":
            self._init_gemini()
        elif llm_backend == "openai":
            self._llm = self._init_openai()
        elif llm_backend == "huggingface":
            self._llm = self._init_huggingface()

    def _init_gemini(self):
        try:
            from google import genai
        except ImportError:
            raise ImportError("google-genai is required. Run: pip install google-genai")
        key = GEMINI_API_KEY
        if not key:
            raise ValueError("GEMINI_API_KEY is not set in .env file.")
        self._gemini_client = genai.Client(api_key=key)

    def _init_openai(self):
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            raise ImportError("langchain-openai is required.")
        if not OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is not set.")
        return ChatOpenAI(
            model=OPENAI_MODEL,
            temperature=0.2,
            openai_api_key=OPENAI_API_KEY,
            streaming=False,
        )

    def _init_huggingface(self):
        try:
            from langchain_community.llms import HuggingFacePipeline
            from transformers import pipeline as hf_pipeline
        except ImportError:
            raise ImportError("transformers and langchain-community are required.")
        pipe = hf_pipeline(
            "text-generation",
            model="google/flan-t5-base",
            max_new_tokens=512,
            temperature=0.2,
        )
        return HuggingFacePipeline(pipeline=pipe)

    def retrieve(self, query: str) -> List[RetrievedChunk]:
        raw = similarity_search_with_scores(self.vectorstore, query, k=self.k)
        chunks = [RetrievedChunk(doc, score) for doc, score in raw]
        filtered = [c for c in chunks if c.score >= self.score_threshold]
        return filtered if filtered else chunks[:1]

    @staticmethod
    def _build_context(chunks: List[RetrievedChunk]) -> str:
        parts = []
        for i, chunk in enumerate(chunks, start=1):
            parts.append(
                f"--- Document {i} ---\n"
                f"Source: {chunk.source}\n"
                f"Category: {chunk.category}\n"
                f"Relevance: {chunk.relevance_label} ({chunk.score:.2f})\n\n"
                f"{chunk.content}"
            )
        return "\n\n".join(parts)

    def _build_prompt(self, query: str, chunks: List[RetrievedChunk]) -> str:
        context = self._build_context(chunks)
        system = SYSTEM_PROMPT.format(context=context)
        return f"{system}\n\nUSER QUESTION: {query}\n\nASSISTANT ANSWER:"

    def ask(self, query: str) -> RAGResponse:
        t0 = time.perf_counter()
        chunks = self.retrieve(query)
        prompt = self._build_prompt(query, chunks)

        try:
            if self.llm_backend == "gemini":
                from google import genai as google_genai
                response = self._gemini_client.models.generate_content(
                    model="gemini-2.0-flash",
                    contents=prompt,
                )
                answer = response.text

            elif self.llm_backend == "openai":
                from langchain.schema import HumanMessage, SystemMessage
                context = self._build_context(chunks)
                system_msg = SystemMessage(content=SYSTEM_PROMPT.format(context=context))
                human_msg = HumanMessage(content=query)
                response = self._llm.invoke([system_msg, human_msg])
                answer = response.content if hasattr(response, "content") else str(response)

            else:
                response = self._llm.invoke(prompt)
                answer = str(response)

        except Exception as e:
            answer = f" LLM Error: {str(e)}\n\nHere are the most relevant documents I found:\n\n"
            for chunk in chunks:
                answer += f"**{chunk.title}** ({chunk.source})\n{chunk.content[:400]}...\n\n"

        latency = (time.perf_counter() - t0) * 1000
        return RAGResponse(
            answer=answer,
            retrieved_chunks=chunks,
            query=query,
            latency_ms=latency,
            model_used=f"{self.llm_backend}:gemini-2.0-flash-lite" if self.llm_backend == "gemini" else f"{self.llm_backend}:{OPENAI_MODEL}",
        )


class DemoRAGChain(HealthcareRAGChain):
    def __init__(self, vectorstore, k: int = RETRIEVAL_TOP_K, score_threshold: float = RETRIEVAL_SCORE_THRESHOLD):
        self.vectorstore = vectorstore
        self.llm_backend = "demo"
        self.k = k
        self.score_threshold = score_threshold
        self._llm = None
        self._gemini_client = None

    def ask(self, query: str) -> RAGResponse:
        t0 = time.perf_counter()
        chunks = self.retrieve(query)

        lines = [
            f"## 🩺 Healthcare RAG Response\n",
            f"**Query:** {query}\n",
            f"**Retrieved {len(chunks)} relevant document(s) from the knowledge base.**\n",
            "---",
        ]
        for i, chunk in enumerate(chunks, 1):
            lines.append(
                f"\n### 📄 Source {i}: {chunk.title}\n"
                f"*Category: {chunk.category} | Relevance: {chunk.relevance_label} ({chunk.score:.2f})*\n\n"
                f"{chunk.content}\n"
            )
        lines.append("\n---")
        lines.append(
            " **Demo Mode Active** — Switch to Gemini mode in the sidebar for full AI-synthesised answers. "
            "The documents above are retrieved in real-time using semantic search."
        )

        latency = (time.perf_counter() - t0) * 1000
        return RAGResponse(
            answer="\n".join(lines),
            retrieved_chunks=chunks,
            query=query,
            latency_ms=latency,
            model_used="demo",
        )