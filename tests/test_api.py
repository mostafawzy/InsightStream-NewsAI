from api.schemas import HealthResponse, IngestRequest, QueryRequest


def test_api_schemas_defaults():
    req = QueryRequest(question="Summarize the news")
    assert req.top_k == 4
    assert req.retrieval_mode == "hybrid"
    assert req.agentic is True
    assert req.max_retries == 1
    assert req.chat_history == []

    ingest = IngestRequest(urls=["https://example.com/article"])
    assert ingest.urls == ["https://example.com/article"]

    health = HealthResponse(
        status="ok",
        model="llama-3.3-70b-versatile",
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        retrieval_mode="hybrid",
    )
    assert health.status == "ok"
