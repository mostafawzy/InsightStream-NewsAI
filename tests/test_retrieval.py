import pytest

from services.retrieval import (
    BM25Retriever,
    ChunkRecord,
    RetrievedChunk,
    deduplicate_chunks,
    load_chunks,
    reciprocal_rank_fusion,
    retrieve_chunks,
    save_chunks,
)


def _sample_corpus():
    return [
        ChunkRecord(
            chunk_id="c1",
            text="European semiconductor fabrication plants receive 12 billion dollars.",
            source="https://example.com/chips",
            chunk_index=0,
            word_count=8,
        ),
        ChunkRecord(
            chunk_id="c2",
            text="Grid-scale battery storage reduces evening natural gas usage.",
            source="https://example.com/energy",
            chunk_index=0,
            word_count=8,
        ),
        ChunkRecord(
            chunk_id="c3",
            text="Lawmakers propose AI transparency and safety evaluation rules.",
            source="https://example.com/ai",
            chunk_index=0,
            word_count=8,
        ),
    ]


def test_bm25_ranks_matching_document_first():
    retriever = BM25Retriever(_sample_corpus())
    results = retriever.retrieve("semiconductor fabrication", top_k=2)
    assert len(results) == 2
    assert results[0].chunk_id == "c1"
    assert results[0].score > results[1].score
    assert results[0].retrieval_method == "bm25"


def test_bm25_handles_empty_corpus_and_empty_query():
    assert BM25Retriever([]).retrieve("chips", top_k=3) == []
    retriever = BM25Retriever(_sample_corpus())
    assert len(retriever.score("")) == 3
    assert all(s == 0.0 for s in retriever.score(""))


def test_rrf_fuses_and_boosts_consensus_item():
    r1 = [
        RetrievedChunk("a", "alpha", "https://example.com/a", 0.9, 1, "dense"),
        RetrievedChunk("b", "beta", "https://example.com/b", 0.8, 2, "dense"),
    ]
    r2 = [
        RetrievedChunk("b", "beta", "https://example.com/b", 5.0, 1, "bm25"),
        RetrievedChunk("c", "gamma", "https://example.com/c", 3.0, 2, "bm25"),
    ]
    fused = reciprocal_rank_fusion([r1, r2], k=60, top_k=3)
    assert [c.chunk_id for c in fused] == ["b", "a", "c"]
    assert fused[0].retrieval_method == "hybrid"


def test_rrf_rejects_non_positive_k():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], k=0)


def test_deduplicate_chunks_removes_duplicate_text():
    items = [
        RetrievedChunk("1", "same text here", "https://example.com/1", 1.0, 1, "bm25"),
        RetrievedChunk("2", "same text here", "https://example.com/2", 0.9, 2, "dense"),
        RetrievedChunk("3", "different text", "https://example.com/3", 0.8, 3, "bm25"),
    ]
    unique = deduplicate_chunks(items)
    assert [c.chunk_id for c in unique] == ["1", "3"]


def test_chunks_json_roundtrip(tmp_path):
    corpus = _sample_corpus()
    save_chunks(corpus, str(tmp_path))
    loaded = load_chunks(str(tmp_path))
    assert loaded == corpus


def test_retrieve_chunks_bm25_mode_uses_persisted_chunks(tmp_path):
    corpus = _sample_corpus()
    save_chunks(corpus, str(tmp_path))
    results = retrieve_chunks(
        query="battery storage",
        embeddings=None,
        index_dir=str(tmp_path),
        top_k=2,
        mode="bm25",
    )
    assert results[0].chunk_id == "c2"


def test_retrieve_chunks_rejects_unknown_mode(tmp_path):
    with pytest.raises(ValueError):
        retrieve_chunks("test", None, str(tmp_path), mode="invalid")
