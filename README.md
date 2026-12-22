# InsightStream – Agentic AI News Analyst

InsightStream is a **production-oriented Agentic RAG news intelligence platform** combining **Hybrid Retrieval (BM25 + FAISS via RRF)**, a **stateful LangGraph CRAG + Self-RAG workflow**, a **decoupled FastAPI backend**, a **Streamlit UI with live execution traces**, **automated retrieval evaluation**, and **CI-tested unit coverage**.

---

## Agentic Architecture (LangGraph CRAG + Self-RAG)

Every query in Agentic mode runs through a stateful graph that plans intent, retrieves hybrid evidence, grades relevance, rewrites weak queries, synthesizes cited answers, and verifies grounding before returning:

```mermaid
flowchart TD
    S([START]) --> P[plan_query<br/>Intent & Follow-up Resolution]
    P --> R[retrieve<br/>Hybrid BM25 + FAISS RRF]
    R --> G{grade_evidence<br/>Coverage Score >= Threshold?}
    G -->|No & retries left| RW[rewrite_query<br/>Keyword Expansion]
    RW --> R
    G -->|Yes or max retries| SY[synthesize_answer<br/>Grounded Prompt + Citations]
    SY --> V{verify_grounding<br/>Valid Citations & Support?}
    V -->|Flagged & retries left| SY
    V -->|Grounded or max retries| E([END + Execution Trace])
```

---

## Why This Architecture Matters (Engineering Highlights)

* **Stateful Agentic Control Flow (`services/agent.py`):** Implements Corrective RAG (query rewriting on weak retrieval) and Self-RAG (citation verification + self-correction retry loop) using **LangGraph `StateGraph`**, emitting a structured per-node execution trace (`step`, `node`, `status`, `detail`, `latency_ms`).
* **Hybrid Retrieval with RRF (`services/retrieval.py`):** Fuses pure-Python **BM25Okapi** lexical search with L2-normalized **FAISS** dense vectors via **Reciprocal Rank Fusion (`1 / (k + rank)`)**, with content-hash deduplication and `chunks.json` persistence.
* **Token-Safe Chunking (`services/ingestion.py`):** Uses the embedding model's tokenizer (`chunk_size=220`, `chunk_overlap=40`) to stay inside `all-MiniLM-L6-v2`'s 256-token sequence limit without silent truncation.
* **Decoupled Serving (`api/` + `ui/`):** Core retrieval and agent services are independent of both **Streamlit** (interactive UI + trace viewer + Markdown report export) and **FastAPI** (REST API for programmatic integration).
* **Security by Default (`services/validation.py`):** Blocks non-HTTP(S) schemes and private/loopback/link-local IPs (SSRF guard), defends against prompt injection in scraped articles, renders LLM output without `unsafe_allow_html`, and validates `GROQ_API_KEY` up front.
* **Observability, Evals & CI:** Offline IR benchmark (`Hit@k`, `Recall@k`, `MRR`, latency), **38 passing unit tests** (`pytest`), `Dockerfile`, and GitHub Actions CI.

---

## FastAPI Endpoints

Start the optional REST API server (`uv sync --extra api`):

```bash
uv run uvicorn api.main:app --reload --port 8000
```

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service status, active LLM, embedding model, and retrieval mode |
| `POST` | `/v1/ingest` | Validate URLs, chunk articles, and build FAISS + BM25 index |
| `POST` | `/v1/query` | Run Agentic LangGraph (`agentic: true`) or standard hybrid RAG with citations & trace |

---

## Project Structure

```text
InsightStream-NewsAI/
├── .github/workflows/ci.yml   # GitHub Actions: syntax check, pytest, eval sanity run
├── api/
│   ├── main.py                # FastAPI endpoints (/health, /v1/ingest, /v1/query)
│   └── schemas.py             # Request/response schemas
├── eval/
│   ├── dataset.json           # Labeled sample news corpus & queries
│   ├── evaluate.py            # Hit@k, Recall@k, MRR, and latency CLI
│   └── README.md
├── services/
│   ├── agent.py               # LangGraph CRAG + Self-RAG workflow & trace logger
│   ├── config.py              # Centralized config & env overrides
│   ├── embeddings.py          # Cached, L2-normalized HuggingFace embeddings
│   ├── ingestion.py           # URL ingestion, chunking, FAISS + chunks.json export
│   ├── qa.py                  # LCEL grounded QA chain & prompt builder
│   ├── retrieval.py           # BM25Okapi, FAISS dense search, RRF fusion, dedup
│   └── validation.py          # URL/SSRF validation & env checks
├── tests/
│   ├── test_agent.py          # Intent routing, grading, citation repair, full trace
│   ├── test_api.py            # API schema defaults
│   ├── test_eval.py           # Metric calculations & dataset checks
│   ├── test_qa.py             # Context formatting, citations, history, top_k
│   ├── test_retrieval.py      # BM25, RRF, dedup, JSON roundtrip
│   └── test_validation.py     # URL/SSRF & API key checks
├── ui/
│   ├── components.py          # Sidebar, safe answer, agent trace viewer, .md export
│   └── layout.py              # Streamlit page styling
├── .env.example
├── .dockerignore
├── Dockerfile
├── main.py                    # Streamlit entrypoint
├── pyproject.toml
└── uv.lock
```

---

## Setup & Run

```bash
git clone https://github.com/mostafawzy/InsightStream-NewsAI.git
cd InsightStream-NewsAI

# Install core dependencies (add --extra api for FastAPI)
uv sync

# Configure environment variables
cp .env.example .env   # Set GROQ_API_KEY

# Launch Streamlit UI
uv run streamlit run main.py
```

Run with Docker:

```bash
docker build -t insightstream-newsai .
docker run -p 8501:8501 --env-file .env insightstream-newsai
```

---

## Testing & Evaluation

```bash
# Run all 38 unit tests
PYTHONPATH=. pytest -v

# Run lexical retrieval baseline (offline, no API key needed)
python eval/evaluate.py --k 3

# Compare bm25 vs dense vs hybrid (requires ML deps installed)
python eval/evaluate.py --k 3 --with-dense
```

---

## Roadmap & Future Production Enhancements

* **Multi-user session isolation:** Replace single local `faiss_index/` with per-session namespaces or Qdrant/pgvector.
* **Second-stage reranking:** Add an optional cross-encoder reranker (e.g., `BAAI/bge-reranker-base`) after RRF fusion.
* **End-to-end LLM evals:** Extend `eval/` with larger real-world corpora and automated faithfulness scoring (RAGAS / DeepEval).

---

## Author

**Mostafa Mohamed Fawzy**  
AI Engineer – Generative AI & NLP

GitHub: [https://github.com/mostafawzy](https://github.com/mostafawzy)  
LinkedIn: [https://linkedin.com/in/mostafamfawzy](https://linkedin.com/in/mostafamfawzy)
