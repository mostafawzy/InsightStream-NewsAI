import os
from dataclasses import dataclass


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class AppConfig:
    """Centralized runtime configuration with environment overrides."""

    llm_model: str = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    # all-MiniLM-L6-v2 has a 256-token max sequence length; stay below it
    # to avoid silent truncation during embedding.
    chunk_size: int = _int_env("CHUNK_SIZE", 220)
    chunk_overlap: int = _int_env("CHUNK_OVERLAP", 40)
    retrieval_mode: str = os.getenv("RETRIEVAL_MODE", "hybrid").lower()
    rrf_k: int = _int_env("RRF_K", 60)
    index_dir: str = os.getenv("INDEX_DIR", "faiss_index")
    max_urls: int = 3
    max_chat_history: int = 6


def get_config() -> AppConfig:
    return AppConfig()
