from eval.evaluate import compute_metrics, evaluate_bm25, load_dataset


def test_compute_metrics_hit_recall_mrr():
    metrics = compute_metrics(["x", "b", "a"], ["a", "b"], k=3)
    assert metrics["hit"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["rr"] == 0.5


def test_compute_metrics_no_hit():
    metrics = compute_metrics(["x", "y"], ["z"], k=2)
    assert metrics == {"hit": 0.0, "recall": 0.0, "rr": 0.0}


def test_sample_dataset_loads_and_evaluates():
    corpus, queries = load_dataset("eval/dataset.json")
    assert len(corpus) >= 5
    assert len(queries) >= 5
    summary = evaluate_bm25(corpus, queries, k=3)
    assert summary["hit_at_k"] >= 0.8
    assert summary["mrr"] > 0.0
