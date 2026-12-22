# InsightStream – AI News Analyst

InsightStream is a **Retrieval-Augmented Generation (RAG)** news analysis application that ingests online news articles, builds a hybrid lexical + dense vector index, and answers multi-turn questions with **verifiable inline citations** and **inspectable evidence chunks**.

---

## Architecture

```mermaid
flowchart LR
    U[User Article URLs] --> V[URL Validation & SSRF Guard]
    V --> I[Unstructured Loader & Token-Safe Chunker]
    I --> F[(FAISS Dense Index)]
    I --> B[(chunks.json / BM25)]

    Q[User Question + History] --> R{Retrieval Mode}
    R -->|dense| F
    R -->|bm25| B
    R -->|hybrid| RRF[Reciprocal Rank Fusion]
    F --> RRF
    B --> RRF

    RRF --> P[LCEL Grounded Prompt + Inline Citations]
    P --> G[Groq LLaMA 3.3 70B]
    G --> UI[Streamlit UI + Evidence Inspector + Latency]
```

---

## Key Features

* **Hybrid Retrieval (BM25 + FAISS via RRF):** Combines pure-Python BM25Okapi keyword matching with normalized `all-MiniLM-L6-v2` dense embeddings using Reciprocal Rank Fusion. Switchable between `hybrid`, `dense`, and `bm25` in the UI.
* **Token-Safe Chunking:** Uses the embedding model's tokenizer with a default `chunk_size=220` / `chunk_overlap=40` so chunks fit cleanly within `all-MiniLM-L6-v2`'s 256-token sequence limit without silent truncation.
* **Grounded LCEL QA & Citations:** Uses a `ChatPromptTemplate | ChatGroq | StrOutputParser` chain with strict grounding rules, inline `[1]`/`[2]` citations, refusal when evidence is missing, and prompt-injection resistance.
* **Multi-Turn Follow-Ups:** Keeps bounded conversation history per session with a one-click reset.
* **Inspectable Evidence & Latency:** Displays retrieval strategy, latency (ms), unique source URLs, and raw retrieved chunk text + score.
* **Security & Validation:** Rejects non-HTTP(S) schemes and private/loopback/link-local IPs (SSRF guard), renders LLM output safely without `unsafe_allow_html`, and validates `GROQ_API_KEY` before querying.
* **Evaluation & Tests:** Includes an offline retrieval benchmark (`eval/evaluate.py`), 31 unit tests (`pytest`), and a GitHub Actions CI workflow.

---

## Project Structure

```text
InsightStream-NewsAI/
├── .github/workflows/ci.yml   # GitHub Actions: syntax check, pytest, eval sanity run
├── eval/
│   ├── dataset.json           # Labeled sample news corpus & queries
│   ├── evaluate.py            # Hit@k, Recall@k, MRR, and latency CLI
│   └── README.md
├── services/
│   ├── config.py              # Centralized config & env overrides
│   ├── embeddings.py          # Cached, L2-normalized HuggingFace embeddings
│   ├── ingestion.py           # URL ingestion, chunking, FAISS + chunks.json export
│   ├── qa.py                  # LCEL RAG pipeline with citations & history
│   ├── retrieval.py           # BM25Okapi, FAISS dense search, RRF fusion, dedup
│   └── validation.py          # URL/SSRF validation & env checks
├── tests/
│   ├── test_eval.py
│   ├── test_qa.py
│   ├── test_retrieval.py
│   └── test_validation.py
├── ui/
│   ├── components.py          # Header, sidebar, safe answer + evidence viewer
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

### 1. Clone the repository

```bash
git clone https://github.com/mostafawzy/InsightStream-NewsAI.git
cd InsightStream-NewsAI
```

### 2. Install dependencies (with `uv`)

```bash
uv sync
```

### 3. Configure environment variables

```bash
cp .env.example .env
# Edit .env and set GROQ_API_KEY
```

### 4. Run the app

```bash
uv run streamlit run main.py
```

Or with Docker:

```bash
docker build -t insightstream-newsai .
docker run -p 8501:8501 --env-file .env insightstream-newsai
```

---

## Testing & Evaluation

Run the unit test suite:

```bash
PYTHONPATH=. pytest -v
```

Run the retrieval evaluation harness (lexical baseline runs offline with no API key):

```bash
python eval/evaluate.py --k 3
```

Run the full comparison (`bm25` vs `dense` vs `hybrid` when ML dependencies are installed):

```bash
python eval/evaluate.py --k 3 --with-dense
```

---

## Limitations & Next Steps

* **Session Isolation:** Currently writes to a single local `faiss_index/` directory; adding per-session namespaces or a managed vector DB (Qdrant/pgvector) would enable multi-user hosting.
* **Cross-Encoder Reranking:** Adding an optional second-stage reranker (e.g., `BAAI/bge-reranker-base`) after RRF fusion can further improve precision.
* **End-to-End LLM Evals:** Extend `eval/` with larger real-world article datasets and automated faithfulness/groundedness scoring (e.g., RAGAS / DeepEval).

---

## Author

**Mostafa Mohamed Fawzy**  
AI Engineer – Generative AI & NLP

GitHub: [https://github.com/mostafawzy](https://github.com/mostafawzy)  
LinkedIn: [https://linkedin.com/in/mostafamfawzy](https://linkedin.com/in/mostafamfawzy)
