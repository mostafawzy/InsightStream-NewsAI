from functools import lru_cache
from typing import Optional

from langchain_huggingface import HuggingFaceEmbeddings

from services.config import get_config


@lru_cache(maxsize=2)
def get_embeddings(model_name: Optional[str] = None) -> HuggingFaceEmbeddings:
    """Load and cache the Hugging Face embedding model with L2-normalized outputs."""
    resolved_model = model_name or get_config().embedding_model
    return HuggingFaceEmbeddings(
        model_name=resolved_model,
        encode_kwargs={"normalize_embeddings": True},
    )
