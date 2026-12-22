from services.agent import (
    classify_intent,
    create_agent_nodes,
    run_agentic_qa,
    score_evidence,
    verify_citations,
)
from services.retrieval import RetrievedChunk


def _chunk(cid: str, text: str, source: str = "https://example.com/news") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        text=text,
        source=source,
        score=0.8,
        rank=1,
        retrieval_method="hybrid",
    )


def test_classify_intent_categories():
    assert classify_intent("Compare perspectives across both articles") == "comparison"
    assert classify_intent("Summarize the key points in 3 bullets") == "summary"
    assert (
        classify_intent(
            "What did it announce?",
            chat_history=[{"question": "What happened with Intel?", "answer": "Expansion"}],
        )
        == "followup"
    )
    assert classify_intent("How much battery storage was deployed?") == "factual"


def test_score_evidence_reflects_overlap():
    chunks = [_chunk("1", "European semiconductor fabrication plants raised 12 billion dollars.")]
    assert score_evidence("semiconductor fabrication", chunks) == 1.0
    assert score_evidence("quantum banking cryptography", chunks) == 0.0
    assert score_evidence("semiconductor", []) == 0.0


def test_verify_citations_passes_grounded_and_refusal():
    chunks = [_chunk("1", "Solar capacity grew 30 percent in Texas last year.")]
    ok, issues = verify_citations("Solar capacity grew 30 percent in Texas [1].", chunks)
    assert ok and issues == []

    refusal_ok, refusal_issues = verify_citations(
        "I do not have enough information in the provided articles to answer that.", chunks
    )
    assert refusal_ok and refusal_issues == []


def test_verify_citations_flags_missing_and_out_of_range():
    chunks = [_chunk("1", "Solar capacity grew 30 percent.")]
    ok_missing, issues_missing = verify_citations("Solar capacity grew 30 percent.", chunks)
    assert not ok_missing
    assert any("missing inline citation" in msg.lower() for msg in issues_missing)

    ok_bad_idx, issues_bad_idx = verify_citations("Solar capacity grew 30 percent [9].", chunks)
    assert not ok_bad_idx
    assert any("out-of-range" in msg.lower() for msg in issues_bad_idx)


def test_route_after_grade_respects_max_retries():
    nodes = create_agent_nodes(embeddings=None, llm_callable=lambda *_: "", retriever_callable=lambda **_: [])
    route = nodes["route_after_grade"]

    assert route({"evidence_sufficient": True, "rewrite_count": 0, "max_retries": 1}) == "synthesize_answer"
    assert route({"evidence_sufficient": False, "rewrite_count": 0, "max_retries": 1}) == "rewrite_query"
    assert route({"evidence_sufficient": False, "rewrite_count": 1, "max_retries": 1}) == "synthesize_answer"


def test_agentic_workflow_rewrites_query_and_repairs_citations(tmp_path):
    retrieve_calls = []
    llm_calls = []

    def fake_retrieve(query, embeddings, index_dir, top_k, mode, rrf_k):
        retrieve_calls.append(query)
        if len(retrieve_calls) == 1:
            return [_chunk("c0", "Unrelated weather update about afternoon clouds.")]
        return [
            _chunk(
                "c1",
                "Utility operators deployed 4.5 gigawatt-hours of battery storage in Texas.",
                "https://example.com/energy",
            )
        ]

    def fake_llm(system_prompt, user_prompt, model_name):
        llm_calls.append(system_prompt)
        if "rewrite" in system_prompt.lower():
            return "utility battery storage Texas deployment"
        # First synthesis omits citation -> triggers verify_grounding self-correction
        if "Fix these grounding issues" not in user_prompt:
            return "Utilities deployed 4.5 gigawatt-hours of battery storage in Texas."
        return "Utilities deployed 4.5 gigawatt-hours of battery storage in Texas [1]."

    result = run_agentic_qa(
        question="How much battery storage was deployed in Texas?",
        embeddings=None,
        index_path=str(tmp_path),
        top_k=3,
        retrieval_mode="hybrid",
        max_retries=1,
        llm_callable=fake_llm,
        retriever_callable=fake_retrieve,
    )

    assert len(retrieve_calls) == 2
    assert result["rewrite_count"] == 1
    assert result["verify_count"] == 2
    assert result["grounded"] is True
    assert "[1]" in result["answer"]
    assert result["sources"] == ["https://example.com/energy"]
    assert [e["node"] for e in result["trace"]] == [
        "plan_query",
        "retrieve",
        "grade_evidence",
        "rewrite_query",
        "retrieve",
        "grade_evidence",
        "synthesize_answer",
        "verify_grounding",
        "synthesize_answer",
        "verify_grounding",
    ]
