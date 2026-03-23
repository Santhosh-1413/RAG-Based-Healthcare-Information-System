import os
import sys
from typing import Optional

# Attempt imports — optional depending on selected backend
try:
    from langchain_openai import OpenAIEmbeddings
    _HAS_OPENAI = True
except ImportError:
    _HAS_OPENAI = False

try:
    from langchain_community.embeddings import HuggingFaceEmbeddings
    _HAS_HF = True
except ImportError:
    _HAS_HF = False

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OPENAI_API_KEY, HF_EMBEDDING_MODEL, EMBEDDING_MODEL


def get_embeddings(model_type: Optional[str] = None):
    backend = model_type or EMBEDDING_MODEL

    if backend == "openai":
        if not _HAS_OPENAI:
            raise ImportError("langchain-openai is not installed. Run: pip install langchain-openai")
        if not OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is not set. Please add it to your .env file.")
        return OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=OPENAI_API_KEY,
        )

    elif backend == "huggingface":
        if not _HAS_HF:
            raise ImportError("langchain-community is not installed. Run: pip install langchain-community")
        return HuggingFaceEmbeddings(
            model_name=HF_EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    else:
        raise ValueError(f"Unknown embedding backend: '{backend}'. Choose 'openai' or 'huggingface'.")