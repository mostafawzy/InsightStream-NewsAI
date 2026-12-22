import pytest

from services.qa import (
    answer_question,
    extract_sources,
    format_chat_history,
    format_context,
)
from services.retrieval import ChunkRecord, RetrievedChunk, save_chunks
from services.validation import ValidationError


def test_format_context_numbers_excerpts():
    chunks = [
        RetrievedChunk("c1", "First excerpt.", "https://example.com/1", 0.5, 1, "hybrid"),
        RetrievedChunk("c2", "Second excerpt.", "https://example.com/2", 0.4, 2, "hybrid"),
    ]
    formatted = format_context(chunks)
    assert "[1] Source: https://example.com/1" in formatted
    assert "[2] Source: https://example.com/2" in formatted
    assert "First excerpt." in formatted


def test_extract_sources_preserves_order_and_deduplicates():
    chunks = [
        RetrievedChunk("c1", "a", "https://example.com/1", 0.9, 1, "hybrid"),
        RetrievedChunk("c2", "b", "https://example.com/2", 0.8, 2, "hybrid"),
        RetrievedChunk("c3", "c", "https://example.com/1", 0.7, 3, "hybrid"),
    ]
    assert extract_sources(chunks) == [
        "https://example.com/1",
        "https://example.com/2",
    ]


def test_format_chat_history_bounds_turns():
    history = [{"question": f"Q{i}", "answer": f"A{i}"} for i in range(10)]
    text = format_chat_history(history, max_turns=2)
    assert "Q8" in text and "A9" in text
    assert "Q0" not in text


def test_answer_question_accepts_top_k_and_returns_citations(tmp_path):
    save_chunks(
        [
            ChunkRecord(
                chunk_id="c1",
                text="Solar power capacity grew by 30 percent last year.",
                source="https://example.com/solar",
                chunk_index=0,
                word_count=8,
            )
        ],
        str(tmp_path),
    )

    captured = {}

    def fake_llm(question, context, history_text, model_name):
        captured["question"] = question
        captured["context"] = context
        captured["history"] = history_text
        return "Solar power capacity grew by 30% last year [1]."

    result = answer_question(
        question="How fast did solar grow?",
        embeddings=None,
        index_path=str(tmp_path),
        top_k=3,
        retrieval_mode="bm25",
        chat_history=[{"question": "Topic?", "answer": "Energy"}],
        llm_callable=fake_llm,
    )

    assert "[1]" in result["answer"]
    assert result["sources"] == ["https://example.com/solar"]
    assert len(result["retrieved_chunks"]) == 1
    assert result["retrieval_mode"] == "bm25"
    assert isinstance(result["latency_ms"], float)
    assert "Topic?" in captured["history"]


def test_answer_question_requires_api_key_without_callable(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValidationError):
        answer_question("Hello?", None, str(tmp_path))


def test_answer_question_rejects_missing_index(tmp_path):
    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        answer_question("Hello?", None, str(missing), llm_callable=lambda **_: "ok")
