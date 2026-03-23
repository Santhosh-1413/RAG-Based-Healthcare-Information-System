from __future__ import annotations

import os
import io
from pathlib import Path
from typing import List, Optional

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CHUNK_SIZE, CHUNK_OVERLAP, DATA_DIR


def load_pdf(file_path: str) -> List[Document]:
    """Load a PDF file and return a list of Documents."""
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ImportError("pypdf is required: pip install pypdf")

    reader = PdfReader(file_path)
    documents = []
    source_name = Path(file_path).name

    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            documents.append(Document(
                page_content=text,
                metadata={
                    "source": source_name,
                    "page": i + 1,
                    "title": source_name.replace(".pdf", "").replace("_", " "),
                    "category": "Uploaded Document",
                }
            ))
    return documents


def load_pdf_bytes(file_bytes: bytes, filename: str) -> List[Document]:
    """Load a PDF from bytes (e.g., Streamlit uploaded file)."""
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ImportError("pypdf is required: pip install pypdf")

    reader = PdfReader(io.BytesIO(file_bytes))
    documents = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            documents.append(Document(
                page_content=text,
                metadata={
                    "source": filename,
                    "page": i + 1,
                    "title": filename.replace(".pdf", "").replace("_", " "),
                    "category": "Uploaded Document",
                }
            ))
    return documents


def load_text_file(file_path: str) -> List[Document]:
    """Load a plain text file."""
    source_name = Path(file_path).name
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()
    return [Document(
        page_content=content,
        metadata={
            "source": source_name,
            "title": source_name,
            "category": "Uploaded Document",
        }
    )]


def split_documents(documents: List[Document]) -> List[Document]:
    """Split documents into chunks for indexing."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def ingest_file(file_path: str) -> List[Document]:
    """Auto-detect file type and ingest."""
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        docs = load_pdf(file_path)
    elif ext in (".txt", ".md"):
        docs = load_text_file(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Use .pdf or .txt")
    return split_documents(docs)


def ingest_uploaded_file(file_bytes: bytes, filename: str) -> List[Document]:
    """Ingest from Streamlit uploaded file bytes."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        docs = load_pdf_bytes(file_bytes, filename)
    elif ext in (".txt", ".md"):
        content = file_bytes.decode("utf-8", errors="ignore")
        docs = [Document(
            page_content=content,
            metadata={
                "source": filename,
                "title": filename,
                "category": "Uploaded Document",
            }
        )]
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    return split_documents(docs)