"""
utils/vector_store.py — ChromaDB & FAISS vector store manager
"""
import os
import json
import pickle
from pathlib import Path
from typing import List, Optional, Tuple

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    CHROMA_PERSIST_DIR, FAISS_INDEX_PATH,
    CHUNK_SIZE, CHUNK_OVERLAP, RETRIEVAL_TOP_K,
    VECTOR_STORE, SAMPLE_DOCUMENTS,
)
from utils.embeddings import get_embeddings


def _make_documents_from_raw(raw_docs: List[dict]) -> List[Document]:
    """Convert raw dict records into LangChain Document objects & split them."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " "],
    )
    documents: List[Document] = []
    for item in raw_docs:
        text = item["content"].strip()
        chunks = splitter.split_text(text)
        for i, chunk in enumerate(chunks):
            documents.append(Document(
                page_content=chunk,
                metadata={
                    "source": item.get("source", "unknown"),
                    "title": item.get("title", ""),
                    "category": item.get("category", "General"),
                    "chunk_index": i,
                }
            ))
    return documents



def build_chroma_store(documents: Optional[List[Document]] = None, embedding_type: str = "huggingface"):
    """Build or load a ChromaDB vector store."""
    try:
        from langchain_community.vectorstores import Chroma
    except ImportError:
        raise ImportError("langchain-community is required. Run: pip install langchain-community chromadb")

    embeddings = get_embeddings(embedding_type)
    Path(CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)

    if documents is None:
        documents = _make_documents_from_raw(SAMPLE_DOCUMENTS)

    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=CHROMA_PERSIST_DIR,
        collection_name="healthcare_rag",
    )
    return vectorstore

def load_chroma_store(embedding_type: str = "huggingface"):
    """Load an existing ChromaDB store."""
    try:
        from langchain_community.vectorstores import Chroma
    except ImportError:
        raise ImportError("langchain-community is required.")

    embeddings = get_embeddings(embedding_type)
    return Chroma(
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=embeddings,
        collection_name="healthcare_rag",
    )

def build_faiss_store(documents: Optional[List[Document]] = None, embedding_type: str = "huggingface"):
    """Build or load a FAISS vector store."""
    try:
        from langchain_community.vectorstores import FAISS
    except ImportError:
        raise ImportError("langchain-community and faiss-cpu are required.")

    embeddings = get_embeddings(embedding_type)
    Path(FAISS_INDEX_PATH).parent.mkdir(parents=True, exist_ok=True)

    if documents is None:
        documents = _make_documents_from_raw(SAMPLE_DOCUMENTS)

    vectorstore = FAISS.from_documents(documents, embeddings)
    vectorstore.save_local(FAISS_INDEX_PATH)
    return vectorstore


def load_faiss_store(embedding_type: str = "huggingface"):
    """Load an existing FAISS store."""
    try:
        from langchain_community.vectorstores import FAISS
    except ImportError:
        raise ImportError("langchain-community and faiss-cpu are required.")

    embeddings = get_embeddings(embedding_type)
    return FAISS.load_local(
        FAISS_INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True,
    )




def get_or_build_vectorstore(store_type: Optional[str] = None, embedding_type: str = "huggingface",
                              documents: Optional[List[Document]] = None, force_rebuild: bool = False):
    store = store_type or VECTOR_STORE

    if store == "chroma":
        chroma_exists = Path(CHROMA_PERSIST_DIR).exists() and any(
            Path(CHROMA_PERSIST_DIR).iterdir()
        ) if Path(CHROMA_PERSIST_DIR).exists() else False

        if chroma_exists and not force_rebuild:
            return load_chroma_store(embedding_type)
        return build_chroma_store(documents, embedding_type)

    elif store == "faiss":
        faiss_exists = Path(f"{FAISS_INDEX_PATH}.faiss").exists()
        if faiss_exists and not force_rebuild:
            return load_faiss_store(embedding_type)
        return build_faiss_store(documents, embedding_type)

    else:
        raise ValueError(f"Unknown vector store: '{store}'. Use 'chroma' or 'faiss'.")


def add_documents_to_store(vectorstore, new_documents: List[Document]):
    """Add new documents to an existing vector store."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    split_docs = splitter.split_documents(new_documents)
    vectorstore.add_documents(split_docs)
    return vectorstore


def similarity_search_with_scores(
    vectorstore, query: str, k: int = RETRIEVAL_TOP_K
) -> List[Tuple[Document, float]]:
    """Retrieve documents with relevance scores."""
    try:
        results = vectorstore.similarity_search_with_relevance_scores(query, k=k)
    except Exception:
        docs = vectorstore.similarity_search(query, k=k)
        results = [(doc, 0.75) for doc in docs]
    return results