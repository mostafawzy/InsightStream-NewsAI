"""FastAPI REST API exposing InsightStream ingestion, hybrid QA, and LangGraph agent."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from services.agent import run_agentic_qa
from services.config import get_config
from services.embeddings import get_embeddings
from services.ingestion import IngestionError, build_vectorstore
from services.qa import answer_question
from services.validation import ValidationError

CONFIG = get_config()

app = FastAPI(
    title="InsightStream NewsAI API",
    description=(
        "Hybrid RAG (BM25 + FAISS via RRF) and stateful LangGraph "
        "CRAG/Self-RAG news analysis service."
    ),
    version="0.3.0",
)


class IngestPayload(BaseModel):
    urls: list[str] = Field(..., min_length=1, max_length=3)
    chunk_size: int | None = Field(default=None, ge=64, le=512)
    chunk_overlap: int | None = Field(default=None, ge=0, le=128)


class QueryPayload(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=10)
    retrieval_mode: str = Field(default="hybrid", pattern="^(hybrid|dense|bm25)$")
    agentic: bool = Field(default=True)
    max_retries: int = Field(default=1, ge=0, le=3)
    chat_history: list[dict] = Field(default_factory=list)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model": CONFIG.llm_model,
        "embedding_model": CONFIG.embedding_model,
        "retrieval_mode": CONFIG.retrieval_mode,
    }


@app.post("/v1/ingest")
def ingest(payload: IngestPayload) -> dict:
    try:
        embeddings = get_embeddings(CONFIG.embedding_model)
        return build_vectorstore(
            urls=payload.urls,
            embeddings=embeddings,
            save_path=CONFIG.index_dir,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
        )
    except (ValidationError, IngestionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v1/query")
def query(payload: QueryPayload) -> dict:
    try:
        embeddings = get_embeddings(CONFIG.embedding_model)
        if payload.agentic:
            return run_agentic_qa(
                question=payload.question,
                embeddings=embeddings,
                index_path=CONFIG.index_dir,
                top_k=payload.top_k,
                retrieval_mode=payload.retrieval_mode,
                chat_history=payload.chat_history,
                max_retries=payload.max_retries,
            )
        return answer_question(
            question=payload.question,
            embeddings=embeddings,
            index_path=CONFIG.index_dir,
            top_k=payload.top_k,
            retrieval_mode=payload.retrieval_mode,
            chat_history=payload.chat_history,
        )
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
