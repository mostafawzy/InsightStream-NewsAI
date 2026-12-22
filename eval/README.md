# Retrieval Evaluation

This directory contains a lightweight evaluation harness for comparing retrieval strategies (`bm25`, `dense`, and `hybrid` with Reciprocal Rank Fusion).

## Files

- `dataset.json`: Sample multi-source news corpus with labeled `(query, relevant_ids)` pairs.
- `evaluate.py`: CLI script reporting `Hit@k`, `Recall@k`, `MRR`, and average query latency.

## Usage

Run the zero-dependency lexical baseline:

```bash
python eval/evaluate.py --k 3
```

Run the full comparison (`bm25` vs `dense` vs `hybrid`):

```bash
python eval/evaluate.py --k 3 --with-dense
```

To benchmark your own articles, add passages to `corpus` and matching `(query, relevant_ids)` entries to `queries` in `dataset.json`.
