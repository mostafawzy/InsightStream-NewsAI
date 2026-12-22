"""Stateful LangGraph agentic RAG workflow (CRAG + Self-RAG pattern).

Graph flow:
    plan_query -> retrieve -> grade_evidence
        |-- insufficient & retries left -> rewrite_query -> retrieve
        |-- sufficient or max retries   -> synthesize_answer -> verify_grounding
                                                |-- ungrounded & retries left -> synthesize_answer
                                                |-- grounded or max retries   -> END
"""

from __future__ import annotations

import os
import re
import time
from typing import Callable, Literal, Optional, Sequence, TypedDict

from services.config import get_config
from services.qa import (
    SYSTEM_PROMPT,
    extract_sources,
    format_chat_history,
    format_context,
)
from services.retrieval import RetrievedChunk, retrieve_chunks, tokenize
from services.validation import require_groq_api_key

CITATION_RE = re.compile(r"\[(\d+)\]")
COMPARISON_HINTS = ("compare", "contrast", "difference", "differ", "versus", "vs", "both", "agree", "disagree", "bias", "perspective")
SUMMARY_HINTS = ("summarize", "summary", "overview", "tldr", "tl;dr", "bullet", "key points")
STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "what", "when", "where", "which", "who", "how", "why", "does", "did", "can",
    "will", "would", "could", "should", "into", "about", "over", "than", "then",
    "have", "has", "had", "been", "being", "their", "there", "they", "them", "its",
    "not", "but", "you", "your", "our", "all", "any", "also", "more", "most",
}


class TraceEvent(TypedDict):
    step: int
    node: str
    status: str
    detail: str
    latency_ms: float


class AgentState(TypedDict, total=False):
    question: str
    active_query: str
    intent: str
    chat_history: list[dict]
    index_dir: str
    retrieval_mode: str
    top_k: int
    max_retries: int
    retrieved_chunks: list[RetrievedChunk]
    evidence_score: float
    evidence_sufficient: bool
    rewrite_count: int
    verify_count: int
    grounded: bool
    grounding_issues: list[str]
    answer: str
    sources: list[str]
    trace: list[TraceEvent]
    error: Optional[str]


def _append_trace(
    state: AgentState,
    node: str,
    status: str,
    detail: str,
    started: float,
) -> list[TraceEvent]:
    history = list(state.get("trace") or [])
    history.append(
        {
            "step": len(history) + 1,
            "node": node,
            "status": status,
            "detail": detail,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }
    )
    return history


def _content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if len(t) > 2 and t not in STOPWORDS}


def classify_intent(question: str, chat_history: Optional[Sequence[dict]] = None) -> str:
    """Classify query intent to steer retrieval and synthesis instructions."""
    q_lower = (question or "").strip().lower()
    if any(hint in q_lower for hint in COMPARISON_HINTS):
        return "comparison"
    if any(hint in q_lower for hint in SUMMARY_HINTS):
        return "summary"
    if chat_history and len(q_lower.split()) <= 7 and any(
        pronoun in q_lower.split() for pronoun in ("it", "they", "them", "that", "those", "this", "he", "she")
    ):
        return "followup"
    return "factual"


def score_evidence(query: str, chunks: Sequence[RetrievedChunk]) -> float:
    """
    Estimate retrieval relevance in [0.0, 1.0] using content-term coverage
    across the retrieved excerpts.
    """
    if not chunks:
        return 0.0
    q_terms = _content_tokens(query)
    if not q_terms:
        return 1.0
    corpus_terms = _content_tokens(" ".join(c.text for c in chunks))
    overlap = q_terms.intersection(corpus_terms)
    return round(len(overlap) / len(q_terms), 4)


def verify_citations(answer: str, chunks: Sequence[RetrievedChunk]) -> tuple[bool, list[str]]:
    """
    Check structural and lexical grounding of an answer against retrieved chunks.
    Flags missing citations, out-of-range citation indices, and empty answers.
    """
    issues: list[str] = []
    cleaned = (answer or "").strip()
    if not cleaned:
        return False, ["Answer is empty."]

    # Explicit refusal is a valid grounded response when evidence is missing.
    refusal_markers = (
        "do not have enough information",
        "don't have enough information",
        "not enough information",
        "could not find any relevant",
        "not mentioned in the provided",
    )
    if any(m in cleaned.lower() for m in refusal_markers):
        return True, []

    cited = [int(m) for m in CITATION_RE.findall(cleaned)]
    if not chunks:
        return False, ["Answer makes claims without any retrieved chunks."]

    if not cited:
        issues.append("Answer is missing inline citation markers (e.g. [1]).")
    else:
        max_idx = len(chunks)
        invalid = sorted({idx for idx in cited if idx < 1 or idx > max_idx})
        if invalid:
            issues.append(
                f"Answer cites out-of-range source index(es): {invalid} (valid: 1..{max_idx})."
            )

    answer_terms = _content_tokens(cleaned)
    evidence_terms = _content_tokens(" ".join(c.text for c in chunks))
    if answer_terms:
        support_ratio = len(answer_terms.intersection(evidence_terms)) / len(answer_terms)
        if support_ratio < 0.25:
            issues.append(
                f"Low lexical support ratio against cited excerpts ({support_ratio:.2f})."
            )

    return len(issues) == 0, issues


def _default_llm_call(system_prompt: str, user_prompt: str, model_name: str) -> str:
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_groq import ChatGroq

    prompt = ChatPromptTemplate.from_messages(
        [("system", system_prompt), ("human", "{user_prompt}")]
    )
    llm = ChatGroq(temperature=0, model_name=model_name)
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"user_prompt": user_prompt})


def _intent_instruction(intent: str) -> str:
    if intent == "comparison":
        return (
            "Structure your answer to explicitly compare agreements, disagreements, "
            "and framing differences across the numbered sources."
        )
    if intent == "summary":
        return "Provide a concise, bulleted summary covering the key verified facts."
    if intent == "followup":
        return "Resolve references using the conversation history while citing only the excerpts."
    return "Provide a direct, factual answer grounded in the excerpts."


def create_agent_nodes(
    embeddings,
    llm_callable: Optional[Callable[[str, str, str], str]] = None,
    retriever_callable: Optional[Callable[..., list[RetrievedChunk]]] = None,
    evidence_threshold: float = 0.35,
):
    """Build node functions and conditional routers for the LangGraph StateGraph."""
    cfg = get_config()
    call_llm = llm_callable or _default_llm_call
    call_retrieve = retriever_callable or retrieve_chunks

    def plan_query(state: AgentState) -> dict:
        t0 = time.perf_counter()
        question = state["question"].strip()
        history = state.get("chat_history") or []
        intent = classify_intent(question, history)
        active_query = question
        if intent == "followup" and history:
            last_q = str(history[-1].get("question", "")).strip()
            if last_q:
                active_query = f"{last_q} {question}"
        detail = f"intent={intent}, query='{active_query[:80]}'"
        return {
            "intent": intent,
            "active_query": active_query,
            "rewrite_count": int(state.get("rewrite_count", 0)),
            "verify_count": int(state.get("verify_count", 0)),
            "trace": _append_trace(state, "plan_query", "ok", detail, t0),
        }

    def retrieve(state: AgentState) -> dict:
        t0 = time.perf_counter()
        mode = (state.get("retrieval_mode") or cfg.retrieval_mode).lower()
        top_k = int(state.get("top_k") or 4)
        chunks = call_retrieve(
            query=state.get("active_query") or state["question"],
            embeddings=embeddings,
            index_dir=state["index_dir"],
            top_k=top_k,
            mode=mode,
            rrf_k=cfg.rrf_k,
        )
        detail = f"mode={mode}, retrieved={len(chunks)} chunk(s)"
        return {
            "retrieved_chunks": chunks,
            "sources": extract_sources(chunks),
            "trace": _append_trace(state, "retrieve", "ok", detail, t0),
        }

    def grade_evidence(state: AgentState) -> dict:
        t0 = time.perf_counter()
        chunks = state.get("retrieved_chunks") or []
        query = state.get("active_query") or state["question"]
        score = score_evidence(query, chunks)
        sufficient = bool(chunks) and score >= evidence_threshold
        status = "sufficient" if sufficient else "insufficient"
        detail = f"score={score:.2f} (threshold={evidence_threshold:.2f})"
        return {
            "evidence_score": score,
            "evidence_sufficient": sufficient,
            "trace": _append_trace(state, "grade_evidence", status, detail, t0),
        }

    def rewrite_query(state: AgentState) -> dict:
        t0 = time.perf_counter()
        current_query = state.get("active_query") or state["question"]
        rewrite_count = int(state.get("rewrite_count", 0)) + 1
        rewritten = call_llm(
            "Rewrite the user's news question into a concise keyword-rich search query. Return ONLY the rewritten query.",
            f"Original question: {state['question']}\nPrevious query: {current_query}",
            cfg.llm_model,
        ).strip()
        if not rewritten:
            rewritten = " ".join(sorted(_content_tokens(state["question"])))
        detail = f"attempt={rewrite_count}, rewritten='{rewritten[:80]}'"
        return {
            "active_query": rewritten,
            "rewrite_count": rewrite_count,
            "trace": _append_trace(state, "rewrite_query", "retry", detail, t0),
        }

    def synthesize_answer(state: AgentState) -> dict:
        t0 = time.perf_counter()
        chunks = state.get("retrieved_chunks") or []
        intent = state.get("intent") or "factual"
        issues = state.get("grounding_issues") or []
        correction_note = ""
        if issues:
            correction_note = (
                "\n\nFix these grounding issues from the previous draft:\n- "
                + "\n- ".join(issues)
            )
        context = format_context(chunks)
        history_text = format_chat_history(
            state.get("chat_history"), max_turns=cfg.max_chat_history
        )
        user_prompt = (
            f"Task instruction: {_intent_instruction(intent)}{correction_note}\n\n"
            f"Conversation history:\n{history_text}\n\n"
            f"Article excerpts:\n{context}\n\n"
            f"Question: {state['question']}"
        )
        answer = call_llm(SYSTEM_PROMPT, user_prompt, cfg.llm_model).strip()
        detail = f"intent={intent}, chars={len(answer)}"
        return {
            "answer": answer,
            "sources": extract_sources(chunks),
            "trace": _append_trace(state, "synthesize_answer", "ok", detail, t0),
        }

    def verify_grounding(state: AgentState) -> dict:
        t0 = time.perf_counter()
        chunks = state.get("retrieved_chunks") or []
        answer = state.get("answer") or ""
        verify_count = int(state.get("verify_count", 0)) + 1
        grounded, issues = verify_citations(answer, chunks)
        status = "grounded" if grounded else "flagged"
        detail = "citations verified" if grounded else "; ".join(issues)
        return {
            "grounded": grounded,
            "grounding_issues": issues,
            "verify_count": verify_count,
            "trace": _append_trace(state, "verify_grounding", status, detail, t0),
        }

    def route_after_grade(state: AgentState) -> Literal["rewrite_query", "synthesize_answer"]:
        max_retries = int(state.get("max_retries", 1))
        if state.get("evidence_sufficient"):
            return "synthesize_answer"
        if int(state.get("rewrite_count", 0)) < max_retries:
            return "rewrite_query"
        return "synthesize_answer"

    def route_after_verify(state: AgentState) -> Literal["synthesize_answer", "end"]:
        max_retries = int(state.get("max_retries", 1))
        if state.get("grounded"):
            return "end"
        if int(state.get("verify_count", 0)) <= max_retries:
            return "synthesize_answer"
        return "end"

    return {
        "plan_query": plan_query,
        "retrieve": retrieve,
        "grade_evidence": grade_evidence,
        "rewrite_query": rewrite_query,
        "synthesize_answer": synthesize_answer,
        "verify_grounding": verify_grounding,
        "route_after_grade": route_after_grade,
        "route_after_verify": route_after_verify,
    }


def build_research_graph(
    embeddings,
    llm_callable: Optional[Callable[[str, str, str], str]] = None,
    retriever_callable: Optional[Callable[..., list[RetrievedChunk]]] = None,
    evidence_threshold: float = 0.35,
):
    """Compile the LangGraph StateGraph for the agentic research workflow."""
    from langgraph.graph import END, START, StateGraph

    nodes = create_agent_nodes(
        embeddings=embeddings,
        llm_callable=llm_callable,
        retriever_callable=retriever_callable,
        evidence_threshold=evidence_threshold,
    )

    graph = StateGraph(AgentState)
    graph.add_node("plan_query", nodes["plan_query"])
    graph.add_node("retrieve", nodes["retrieve"])
    graph.add_node("grade_evidence", nodes["grade_evidence"])
    graph.add_node("rewrite_query", nodes["rewrite_query"])
    graph.add_node("synthesize_answer", nodes["synthesize_answer"])
    graph.add_node("verify_grounding", nodes["verify_grounding"])

    graph.add_edge(START, "plan_query")
    graph.add_edge("plan_query", "retrieve")
    graph.add_edge("retrieve", "grade_evidence")
    graph.add_conditional_edges(
        "grade_evidence",
        nodes["route_after_grade"],
        {
            "rewrite_query": "rewrite_query",
            "synthesize_answer": "synthesize_answer",
        },
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("synthesize_answer", "verify_grounding")
    graph.add_conditional_edges(
        "verify_grounding",
        nodes["route_after_verify"],
        {
            "synthesize_answer": "synthesize_answer",
            "end": END,
        },
    )

    return graph.compile()


def _run_fallback_state_machine(nodes: dict, initial_state: AgentState) -> AgentState:
    """Execute the exact same node/router transitions without langgraph installed."""
    state: AgentState = dict(initial_state)
    state.update(nodes["plan_query"](state))

    while True:
        state.update(nodes["retrieve"](state))
        state.update(nodes["grade_evidence"](state))
        if nodes["route_after_grade"](state) == "rewrite_query":
            state.update(nodes["rewrite_query"](state))
            continue
        break

    while True:
        state.update(nodes["synthesize_answer"](state))
        state.update(nodes["verify_grounding"](state))
        if nodes["route_after_verify"](state) == "synthesize_answer":
            continue
        break

    return state


def run_agentic_qa(
    question: str,
    embeddings,
    index_path: str,
    top_k: int = 4,
    retrieval_mode: Optional[str] = None,
    chat_history: Optional[Sequence[dict]] = None,
    max_retries: int = 1,
    evidence_threshold: float = 0.35,
    llm_callable: Optional[Callable[[str, str, str], str]] = None,
    retriever_callable: Optional[Callable[..., list[RetrievedChunk]]] = None,
) -> dict:
    """
    Run the stateful CRAG + Self-RAG agentic workflow and return a structured result
    including answer, citations, grounding status, and execution trace.
    """
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise ValueError("Question cannot be empty.")

    if retriever_callable is None and not os.path.exists(index_path):
        raise FileNotFoundError(
            "No indexed articles found. Please analyze at least one article first."
        )

    cfg = get_config()
    if llm_callable is None:
        require_groq_api_key()

    mode = (retrieval_mode or cfg.retrieval_mode).lower()
    initial_state: AgentState = {
        "question": cleaned_question,
        "chat_history": list(chat_history or []),
        "index_dir": index_path,
        "retrieval_mode": mode,
        "top_k": max(1, min(int(top_k), 10)),
        "max_retries": max(0, min(int(max_retries), 3)),
        "rewrite_count": 0,
        "verify_count": 0,
        "grounding_issues": [],
        "trace": [],
    }

    started = time.perf_counter()
    try:
        graph = build_research_graph(
            embeddings=embeddings,
            llm_callable=llm_callable,
            retriever_callable=retriever_callable,
            evidence_threshold=evidence_threshold,
        )
        final_state = graph.invoke(initial_state)
        engine = "langgraph"
    except ImportError:
        nodes = create_agent_nodes(
            embeddings=embeddings,
            llm_callable=llm_callable,
            retriever_callable=retriever_callable,
            evidence_threshold=evidence_threshold,
        )
        final_state = _run_fallback_state_machine(nodes, initial_state)
        engine = "state-machine-fallback"

    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    chunks = final_state.get("retrieved_chunks") or []
    return {
        "answer": (final_state.get("answer") or "").strip(),
        "sources": final_state.get("sources") or extract_sources(chunks),
        "retrieved_chunks": [
            {
                "citation": idx,
                "chunk_id": c.chunk_id,
                "source": c.source,
                "score": c.score,
                "rank": c.rank,
                "retrieval_method": c.retrieval_method,
                "text": c.text,
            }
            for idx, c in enumerate(chunks, start=1)
        ],
        "latency_ms": elapsed_ms,
        "retrieval_mode": mode,
        "model": cfg.llm_model,
        "agent_engine": engine,
        "intent": final_state.get("intent", "factual"),
        "evidence_score": final_state.get("evidence_score", 0.0),
        "grounded": bool(final_state.get("grounded", False)),
        "grounding_issues": list(final_state.get("grounding_issues") or []),
        "rewrite_count": int(final_state.get("rewrite_count", 0)),
        "verify_count": int(final_state.get("verify_count", 0)),
        "trace": list(final_state.get("trace") or []),
    }
