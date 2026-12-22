from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
import re
from typing import Iterable, Optional, Sequence

CHUNKS_FILENAME = "chunks.json"
TOKEN_RE = re.compile(r"[a-z0-9]+")
VALID_MODES = {"hybrid", "dense", "bm25"}


@dataclass(frozen=True)
class ChunkRecord:
    """Serializable document chunk stored alongside the FAISS index."""

    chunk_id: str
    text: str
    source: str
    chunk_index: int = 0
    word_count: int = 0


@dataclass(frozen=True)
class RetrievedChunk:
    """Ranked chunk returned by a retriever for grounding and citations."""

    chunk_id: str
    text: str
    source: str
    score: float
    rank: int
    retrieval_method: str


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer suitable for BM25 news retrieval."""
    return TOKEN_RE.findall((text or "").lower())


def content_hash(text: str) -> str:
    return hashlib.sha1((text or "").strip().encode("utf-8")).hexdigest()[:16]


def save_chunks(chunks: Sequence[ChunkRecord], index_dir: str) -> str:
    """Persist chunk records as UTF-8 JSON for BM25 retrieval across restarts."""
    os.makedirs(index_dir, exist_ok=True)
    path = os.path.join(index_dir, CHUNKS_FILENAME)
    payload = [asdict(chunk) for chunk in chunks]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    return path


def load_chunks(index_dir: str) -> list[ChunkRecord]:
    """Load persisted ChunkRecord entries from the index directory."""
    path = os.path.join(index_dir, CHUNKS_FILENAME)
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return [ChunkRecord(**item) for item in raw]


class BM25Retriever:
    """Lightweight pure-Python BM25Okapi lexical retriever."""

    def __init__(
        self,
        chunks: Sequence[ChunkRecord],
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self._doc_tokens: list[list[str]] = [tokenize(c.text) for c in self.chunks]
        self._doc_lens: list[int] = [len(t) for t in self._doc_tokens]
        self._avgdl: float = (
            sum(self._doc_lens) / len(self._doc_lens) if self._doc_lens else 0.0
        )
        self._tf: list[Counter[str]] = [Counter(t) for t in self._doc_tokens]

        df: Counter[str] = Counter()
        for tf_counter in self._tf:
            for term in tf_counter:
                df[term] += 1

        n_docs = len(self.chunks)
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score(self, query: str) -> list[float]:
        if not self.chunks:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return [0.0] * len(self.chunks)

        scores = [0.0] * len(self.chunks)
        avgdl = self._avgdl or 1.0
        for idx, tf_counter in enumerate(self._tf):
            dl = self._doc_lens[idx]
            denom_norm = self.k1 * (1.0 - self.b + self.b * dl / avgdl)
            doc_score = 0.0
            for term in q_tokens:
                freq = tf_counter.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                doc_score += idf * (freq * (self.k1 + 1.0)) / (freq + denom_norm)
            scores[idx] = doc_score
        return scores

    def retrieve(self, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        scores = self.score(query)
        ranked_indices = sorted(
            range(len(self.chunks)),
            key=lambda i: scores[i],
            reverse=True,
        )
        results: list[RetrievedChunk] = []
        for rank_idx, doc_idx in enumerate(ranked_indices[: max(0, top_k)], start=1):
            chunk = self.chunks[doc_idx]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    source=chunk.source,
                    score=float(scores[doc_idx]),
                    rank=rank_idx,
                    retrieval_method="bm25",
                )
            )
        return results


def deduplicate_chunks(chunks: Iterable[RetrievedChunk]) -> list[RetrievedChunk]:
    """Remove duplicate chunks by chunk_id or exact text hash while preserving order."""
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    unique: list[RetrievedChunk] = []
    for chunk in chunks:
        h = content_hash(chunk.text)
        if chunk.chunk_id in seen_ids or h in seen_hashes:
            continue
        seen_ids.add(chunk.chunk_id)
        seen_hashes.add(h)
        unique.append(chunk)
    return unique


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[RetrievedChunk]],
    k: int = 60,
    top_k: int = 4,
    method_label: str = "hybrid",
) -> list[RetrievedChunk]:
    """
    Fuse multiple ranked lists using Reciprocal Rank Fusion (RRF):
        score(d) = sum(1 / (k + rank_i(d)))
    """
    if k <= 0:
        raise ValueError("RRF constant k must be positive.")

    fused_scores: dict[str, float] = {}
    representative: dict[str, RetrievedChunk] = {}

    for ranking in rankings:
        for position, item in enumerate(ranking, start=1):
            key = item.chunk_id or content_hash(item.text)
            fused_scores[key] = fused_scores.get(key, 0.0) + 1.0 / (k + position)
            if key not in representative:
                representative[key] = item

    ordered_keys = sorted(
        fused_scores.keys(),
        key=lambda key: fused_scores[key],
        reverse=True,
    )

    fused: list[RetrievedChunk] = []
    for rank, key in enumerate(ordered_keys, start=1):
        base = representative[key]
        fused.append(
            RetrievedChunk(
                chunk_id=base.chunk_id,
                text=base.text,
                source=base.source,
                score=round(fused_scores[key], 6),
                rank=rank,
                retrieval_method=method_label,
            )
        )

    return deduplicate_chunks(fused)[: max(0, top_k)]


def _dense_retrieve(
    query: str,
    embeddings,
    index_dir: str,
    top_k: int,
) -> list[RetrievedChunk]:
    from langchain_community.vectorstores import FAISS

    vectorstore = FAISS.load_local(
        index_dir,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    docs_and_scores = vectorstore.similarity_search_with_score(query, k=top_k)
    results: list[RetrievedChunk] = []
    for rank, (doc, distance) in enumerate(docs_and_scores, start=1):
        source = str(doc.metadata.get("source", "unknown"))
        chunk_id = str(doc.metadata.get("chunk_id") or content_hash(doc.page_content))
        # Convert L2 distance on normalized vectors into a bounded similarity score.
        similarity = 1.0 / (1.0 + max(0.0, float(distance)))
        results.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                text=doc.page_content,
                source=source,
                score=round(similarity, 6),
                rank=rank,
                retrieval_method="dense",
            )
        )
    return results


def retrieve_chunks(
    query: str,
    embeddings,
    index_dir: str,
    top_k: int = 4,
    mode: str = "hybrid",
    rrf_k: int = 60,
    chunks: Optional[Sequence[ChunkRecord]] = None,
) -> list[RetrievedChunk]:
    """Retrieve top_k relevant chunks using hybrid (BM25 + FAISS RRF), dense, or bm25."""
    normalized_mode = (mode or "hybrid").lower()
    if normalized_mode not in VALID_MODES:
        raise ValueError(
            f"Invalid retrieval mode '{mode}'. Choose one of {sorted(VALID_MODES)}."
        )

    safe_top_k = max(1, min(int(top_k), 10))
    candidate_k = max(safe_top_k * 2, 8)

    if normalized_mode == "dense":
        return deduplicate_chunks(
            _dense_retrieve(query, embeddings, index_dir, safe_top_k)
        )[:safe_top_k]

    stored_chunks = list(chunks) if chunks is not None else load_chunks(index_dir)
    if normalized_mode == "bm25":
        if not stored_chunks:
            raise FileNotFoundError(
                "No chunk metadata found for BM25 retrieval. Re-run article analysis."
            )
        bm25 = BM25Retriever(stored_chunks)
        return deduplicate_chunks(bm25.retrieve(query, top_k=safe_top_k))[:safe_top_k]

    dense_results = _dense_retrieve(query, embeddings, index_dir, candidate_k)
    if not stored_chunks:
        return deduplicate_chunks(dense_results)[:safe_top_k]

    bm25_results = BM25Retriever(stored_chunks).retrieve(query, top_k=candidate_k)
    return reciprocal_rank_fusion(
        rankings=[dense_results, bm25_results],
        k=rrf_k,
        top_k=safe_top_k,
        method_label="hybrid",
    )
