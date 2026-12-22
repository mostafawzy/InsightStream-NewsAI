"""Request and response schemas for the InsightStream FastAPI service."""

from dataclasses import dataclass, field
from typing import Literal, Optional


@dataclass
class IngestRequest:
    urls: list[str]
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None


@dataclass
class IngestResponse:
    article_count: int
    chunk_count: int
    sources: list[str]


@dataclass
class QueryRequest:
    question: str
    top_k: int = 4
    retrieval_mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    agentic: bool = True
    max_retries: int = 1
    chat_history: list[dict] = field(default_factory=list)


@dataclass
class HealthResponse:
    status: str
    model: str
    embedding_model: str
    retrieval_mode: str
