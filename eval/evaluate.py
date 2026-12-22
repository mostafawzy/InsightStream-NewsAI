"""Offline retrieval evaluation harness for InsightStream NewsAI.

Computes Hit@k, Recall@k, MRR, and mean retrieval latency.
Runs BM25 out of the box with no API key required; pass --with-dense
to also benchmark FAISS dense retrieval and Hybrid (RRF) fusion.
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Sequence

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from services.retrieval import (  # noqa: E402
    BM25Retriever,
    ChunkRecord,
    retrieve_chunks,
    save_chunks,
)


def compute_metrics(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
) -> dict[str, float]:
    """Compute Hit@k, Recall@k, and Reciprocal Rank (MRR@k) for a single query."""
    rel_set = set(relevant_ids)
    top_ids = list(retrieved_ids)[:k]
    if not rel_set:
        return {"hit": 0.0, "recall": 0.0, "rr": 0.0}

    hits = [idx for idx, cid in enumerate(top_ids, start=1) if cid in rel_set]
    hit = 1.0 if hits else 0.0
    matched = len(rel_set.intersection(top_ids))
    recall = matched / len(rel_set)
    rr = 1.0 / hits[0] if hits else 0.0
    return {"hit": hit, "recall": recall, "rr": rr}


def load_dataset(path: str) -> tuple[list[ChunkRecord], list[dict]]:
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    corpus = [
        ChunkRecord(
            chunk_id=item["chunk_id"],
            text=item["text"],
            source=item["source"],
            chunk_index=idx,
            word_count=len(item["text"].split()),
        )
        for idx, item in enumerate(payload["corpus"])
    ]
    return corpus, payload["queries"]


def evaluate_bm25(corpus: list[ChunkRecord], queries: list[dict], k: int) -> dict:
    retriever = BM25Retriever(corpus)
    hits, recalls, rrs, latencies = [], [], [], []
    for item in queries:
        t0 = time.perf_counter()
        results = retriever.retrieve(item["query"], top_k=k)
        latencies.append((time.perf_counter() - t0) * 1000)
        m = compute_metrics([r.chunk_id for r in results], item["relevant_ids"], k)
        hits.append(m["hit"])
        recalls.append(m["recall"])
        rrs.append(m["rr"])
    n = max(1, len(queries))
    return {
        "mode": "bm25",
        "k": k,
        "hit_at_k": round(sum(hits) / n, 4),
        "recall_at_k": round(sum(recalls) / n, 4),
        "mrr": round(sum(rrs) / n, 4),
        "avg_latency_ms": round(sum(latencies) / n, 3),
    }


def evaluate_with_index(
    mode: str,
    corpus: list[ChunkRecord],
    queries: list[dict],
    k: int,
    embeddings,
    index_dir: str,
) -> dict:
    hits, recalls, rrs, latencies = [], [], [], []
    for item in queries:
        t0 = time.perf_counter()
        results = retrieve_chunks(
            query=item["query"],
            embeddings=embeddings,
            index_dir=index_dir,
            top_k=k,
            mode=mode,
            chunks=corpus,
        )
        latencies.append((time.perf_counter() - t0) * 1000)
        m = compute_metrics([r.chunk_id for r in results], item["relevant_ids"], k)
        hits.append(m["hit"])
        recalls.append(m["recall"])
        rrs.append(m["rr"])
    n = max(1, len(queries))
    return {
        "mode": mode,
        "k": k,
        "hit_at_k": round(sum(hits) / n, 4),
        "recall_at_k": round(sum(recalls) / n, 4),
        "mrr": round(sum(rrs) / n, 4),
        "avg_latency_ms": round(sum(latencies) / n, 3),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark InsightStream retrieval.")
    parser.add_argument(
        "--dataset",
        default=os.path.join("eval", "dataset.json"),
        help="Path to evaluation dataset JSON.",
    )
    parser.add_argument("--k", type=int, default=3, help="Cutoff k for Hit@k / Recall@k.")
    parser.add_argument(
        "--with-dense",
        action="store_true",
        help="Also benchmark dense (FAISS) and hybrid (BM25 + FAISS RRF).",
    )
    args = parser.parse_args()

    corpus, queries = load_dataset(args.dataset)
    rows = [evaluate_bm25(corpus, queries, args.k)]

    if args.with_dense:
        from langchain_community.vectorstores import FAISS
        from langchain_core.documents import Document

        from services.embeddings import get_embeddings

        embeddings = get_embeddings()
        docs = [
            Document(
                page_content=c.text,
                metadata={"source": c.source, "chunk_id": c.chunk_id},
            )
            for c in corpus
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            FAISS.from_documents(docs, embeddings).save_local(tmpdir)
            save_chunks(corpus, tmpdir)
            for mode in ("dense", "hybrid"):
                rows.append(
                    evaluate_with_index(mode, corpus, queries, args.k, embeddings, tmpdir)
                )

    print(f"Queries: {len(queries)} | Corpus chunks: {len(corpus)} | k={args.k}")
    print(f"{'Mode':<10} {'Hit@k':<8} {'Recall@k':<10} {'MRR':<8} {'Latency (ms)'}")
    print("-" * 52)
    for row in rows:
        print(
            f"{row['mode']:<10} {row['hit_at_k']:<8.4f} {row['recall_at_k']:<10.4f} "
            f"{row['mrr']:<8.4f} {row['avg_latency_ms']:.3f}"
        )


if __name__ == "__main__":
    main()
