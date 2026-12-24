<div align="center">

# InsightStream – Agentic AI News Analyst

**Hybrid RAG (BM25 + FAISS via RRF) · Stateful LangGraph CRAG & Self-RAG · Decoupled FastAPI & Streamlit · CI-Tested**

[![CI](https://github.com/mostafawzy/InsightStream-NewsAI/actions/workflows/ci.yml/badge.svg)](https://github.com/mostafawzy/InsightStream-NewsAI/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Tests-38%20passing-2ea44f)](./tests)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)](./Dockerfile)

</div>

---

## Overview

**InsightStream** is a production-oriented **Agentic Retrieval-Augmented Generation (RAG)** news analysis platform. Instead of relying on a single-shot LLM wrapper, it ingests articles safely, builds a **hybrid lexical + dense index**, orchestrates queries through a **stateful LangGraph CRAG + Self-RAG workflow**, verifies inline citations before answering, and exposes a **per-node execution trace** for full auditability.

It is designed as a decoupled reference architecture: core retrieval and agent services power both an interactive **Streamlit UI** and a **FastAPI REST backend**.

---

## High-Level System Architecture

```mermaid
flowchart LR
    subgraph Clients["Client Layer"]
        UI["Streamlit UI<br/>(Trace Viewer · .md Export)"]
        API["FastAPI REST API<br/>(/health · /v1/ingest · /v1/query)"]
    end

    subgraph Guard["Security & Config Layer"]
        VAL["URL / SSRF Guard<br/>& Env Validation"]
        CFG["AppConfig<br/>(Env Overrides)"]
    end

    subgraph Ingest["Ingestion & Indexing"]
        LOAD["UnstructuredURLLoader"]
        CHUNK["Token-Safe Chunker<br/>(220 tok / 40 overlap)"]
        EMB["all-MiniLM-L6-v2<br/>(L2-Normalized, Cached)"]
    end

    subgraph Store["Hybrid Index Store"]
        FAISS[("FAISS<br/>Dense Vectors")]
        BM25[("chunks.json<br/>BM25Okapi Corpus")]
    end

    subgraph Core["Agentic RAG Core"]
        AGENT["LangGraph StateGraph<br/>(CRAG + Self-RAG)"]
        RRF["Hybrid Retriever<br/>(RRF Fusion)"]
        LLM["Groq LLaMA 3.3 70B"]
    end

    UI --> VAL
    API --> VAL
    VAL --> LOAD --> CHUNK
    CHUNK --> EMB --> FAISS
    CHUNK --> BM25

    UI --> AGENT
    API --> AGENT
    AGENT <--> RRF
    FAISS --> RRF
    BM25 --> RRF
    AGENT <--> LLM
    CFG -.-> Ingest
    CFG -.-> Core
```

---

## Agentic Workflow (LangGraph CRAG + Self-RAG)

Every query in Agentic mode runs through a stateful graph with **bounded self-correction loops**:

```mermaid
stateDiagram-v2
    [*] --> plan_query
    plan_query --> retrieve: Classify intent (factual / summary / comparison / followup)
    retrieve --> grade_evidence: Hybrid BM25 + FAISS (RRF)

    grade_evidence --> rewrite_query: Score < threshold & retries left (CRAG)
    rewrite_query --> retrieve: Keyword-expanded query
    grade_evidence --> synthesize_answer: Sufficient or max retries

    synthesize_answer --> verify_grounding: Grounded prompt + inline [1][2] citations
    verify_grounding --> synthesize_answer: Missing/invalid citation & retries left (Self-RAG)
    verify_grounding --> [*]: Grounded or max retries + full trace
```

| Node | Responsibility | Output Added to State |
|---|---|---|
| `plan_query` | Classifies intent & resolves follow-up pronouns from chat history | `intent`, `active_query` |
| `retrieve` | Executes `hybrid` (BM25 + FAISS RRF), `dense`, or `bm25` retrieval | `retrieved_chunks`, `sources` |
| `grade_evidence` | Scores query content-term coverage against retrieved excerpts | `evidence_score`, `evidence_sufficient` |
| `rewrite_query` | Rewrites weak queries for keyword recovery before re-retrieving | `active_query`, `rewrite_count` |
| `synthesize_answer` | Generates concise, strictly grounded answers with inline `[1]`/`[2]` citations | `answer`, `sources` |
| `verify_grounding` | Validates citation indices, lexical support ratio, and refusal compliance | `grounded`, `grounding_issues` |

---

## Hybrid Retrieval Pipeline (Reciprocal Rank Fusion)

```mermaid
flowchart LR
    Q["User Query"] --> D["Dense Search<br/>FAISS + Normalized MiniLM"]
    Q --> L["Lexical Search<br/>Pure-Python BM25Okapi"]
    D -->|"Top 2k candidates"| RRF["Reciprocal Rank Fusion<br/>score(d) = Σ 1 / (k + rankᵢ(d))"]
    L -->|"Top 2k candidates"| RRF
    RRF --> DEDUP["Content-Hash<br/>Deduplication"]
    DEDUP --> TOPK["Top-k Ranked Chunks<br/>+ Citation IDs"]
```

* **Why `chunk_size=220` / `chunk_overlap=40`?**  
  `sentence-transformers/all-MiniLM-L6-v2` has a **256-token max sequence length**. Larger chunks (e.g., 512 tokens) silently truncate the second half of the text during embedding. Token-aware chunking capped at 220 tokens prevents silent information loss.
* **Why RRF?**  
  Dense vectors capture paraphrases and semantics; BM25 captures exact names, numbers, and acronyms. RRF merges rankings without needing fragile raw score normalization across incompatible scales.

---

## End-to-End Request Sequence

```mermaid
sequenceDiagram
    actor User
    participant Client as Streamlit / FastAPI
    participant Agent as LangGraph Agent
    participant Ret as Hybrid Retriever (BM25 + FAISS)
    participant LLM as Groq LLaMA 3.3 70B

    User->>Client: Ask question (+ chat history)
    Client->>Agent: run_agentic_qa(question, top_k, mode, max_retries)
    Agent->>Agent: plan_query (intent classification)
    Agent->>Ret: retrieve(active_query, mode="hybrid")
    Ret-->>Agent: Top-k deduplicated chunks
    Agent->>Agent: grade_evidence (coverage score)
    opt Evidence insufficient & retries left
        Agent->>LLM: rewrite_query
        LLM-->>Agent: Expanded search query
        Agent->>Ret: retrieve(rewritten_query)
        Ret-->>Agent: Updated chunks
    end
    Agent->>LLM: synthesize_answer (grounded prompt + numbered excerpts)
    LLM-->>Agent: Draft answer with [1][2] citations
    Agent->>Agent: verify_grounding (indices + lexical support)
    opt Ungrounded & retries left
        Agent->>LLM: synthesize_answer (with grounding feedback)
        LLM-->>Agent: Repaired answer
    end
    Agent-->>Client: answer, sources, retrieved_chunks, latency_ms, trace[]
    Client-->>User: Answer + Citations + Evidence Inspector + Trace
```

---

## Key Features & Engineering Highlights

| Area | What's Built |
|---|---|
| **Agentic Orchestration** | Stateful LangGraph `StateGraph` implementing CRAG (query rewrite) + Self-RAG (citation repair) with bounded retries and structured trace logging (`services/agent.py`). |
| **Hybrid Retrieval** | Pure-Python `BM25Okapi` + L2-normalized `FAISS` dense search fused with RRF, deduplication, and `chunks.json` persistence (`services/retrieval.py`). |
| **Grounded Generation** | LCEL prompt pipeline with strict evidence-only rules, inline `[1]`/`[2]` citations, insufficient-evidence refusal, and prompt-injection defense (`services/qa.py`). |
| **Decoupled Serving** | Independent core services powering both **Streamlit UI** (`main.py`, `ui/`) and **FastAPI REST API** (`api/main.py`, `api/schemas.py`). |
| **Security & Hygiene** | SSRF URL guard (blocks non-HTTP(S), localhost, private/link-local IPs), no `unsafe_allow_html` on LLM output, startup `GROQ_API_KEY` check (`services/validation.py`). |
| **Observability & Export** | Per-node execution trace (`step`, `node`, `status`, `detail`, `latency_ms`), inspectable raw evidence chunks, and one-click `.md` report export. |
| **Quality & DevOps** | Offline IR evaluation CLI (`eval/`), **38 passing `pytest` unit tests** (`tests/`), `Dockerfile`, and GitHub Actions CI (`.github/workflows/ci.yml`). |

---

## FastAPI REST Endpoints

Install the optional API dependencies (`uv sync --extra api`) and start the server:

```bash
uv run uvicorn api.main:app --reload --port 8000
```

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Returns service status, active LLM, embedding model, and default retrieval mode |
| `POST` | `/v1/ingest` | Validates URLs, chunks articles safely, and persists FAISS + BM25 index |
| `POST` | `/v1/query` | Runs Agentic LangGraph (`agentic: true`) or standard hybrid RAG with citations & trace |

---

## Evaluation & Test Verification

```bash
# Run all 38 unit tests
PYTHONPATH=. pytest -v

# Run offline lexical retrieval sanity check (no API key required)
python eval/evaluate.py --k 3

# Compare BM25 vs Dense vs Hybrid RRF (requires ML dependencies installed)
python eval/evaluate.py --k 3 --with-dense
```

**Verified local sanity check** (sample 8-chunk corpus in `eval/dataset.json`, `k=3`, offline BM25 baseline):

```text
Queries: 8 | Corpus chunks: 8 | k=3
Mode       Hit@k    Recall@k   MRR      Latency (ms)
----------------------------------------------------
bm25       1.0000   1.0000     1.0000   0.037
```

> *Note:* The bundled `eval/dataset.json` is a small sanity fixture for CI regression checks. Expand it with 30–50 real scraped news articles and run `--with-dense` to benchmark `bm25` vs `dense` vs `hybrid` under realistic noise and paraphrases.

**Unit test suite breakdown (`38 passed`):**
- `tests/test_agent.py` — intent routing, evidence grading, citation verification, rewrite & self-correction loops
- `tests/test_retrieval.py` — BM25 ranking, RRF consensus boosting, deduplication, JSON round-trip
- `tests/test_qa.py` — numbered context formatting, source extraction, bounded chat history, `top_k` regression
- `tests/test_validation.py` — HTTP(S) validation, SSRF private-IP blocking, URL limits, API key check
- `tests/test_eval.py` — `Hit@k`, `Recall@k`, `MRR` calculations & dataset loading
- `tests/test_api.py` — REST request/response schema defaults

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
├── tests/                     # 38 unit tests across agent, retrieval, QA, API, eval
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

## Quickstart

### Local (with `uv`)

```bash
git clone https://github.com/mostafawzy/InsightStream-NewsAI.git
cd InsightStream-NewsAI

# Install core dependencies (add --extra api for FastAPI)
uv sync

# Configure environment variables
cp .env.example .env   # Add your GROQ_API_KEY

# Launch Streamlit UI
uv run streamlit run main.py
```

### Docker

```bash
docker build -t insightstream-newsai .
docker run -p 8501:8501 --env-file .env insightstream-newsai
```

---

## Roadmap

- [ ] **Automated Multi-Source Discovery:** Topic search via RSS feeds / News APIs + PDF/text paste fallback
- [ ] **Multi-Agent Patterns:** `Debate + Judge` (pro/con cited analysis) and `Parallel Fan-Out (Map-Reduce)` across sources
- [ ] **Second-Stage Reranking:** Optional cross-encoder (`BAAI/bge-reranker-base`) after RRF fusion
- [ ] **Production Vector Store:** Qdrant / pgvector with multi-user session isolation (removing local pickle index)
- [ ] **MCP Server Wrapper:** Expose ingestion, hybrid search, and agentic QA tools via Model Context Protocol
- [ ] **Live Demo & Real-World Benchmark:** Deployed demo URL, UI trace screenshot/GIF, and extended RAGAS/DeepEval table

---

## Author

**Mostafa Mohamed Fawzy**  
AI Engineer – Generative AI & NLP

[![GitHub](https://img.shields.io/badge/GitHub-mostafawzy-181717?logo=github)](https://github.com/mostafawzy)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-mostafamfawzy-0A66C2?logo=linkedin)](https://linkedin.com/in/mostafamfawzy)
