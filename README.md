# Retrieval Diff

Can you ship a new search index if overall recall improves but billing questions stop finding the right document?

Retrieval Diff compares two ranked result sets on the same labeled queries. Use it when changing embeddings, chunking or reranking in a RAG pipeline. It checks average quality and counts queries that lose their last relevant result. The latter can block a release even when every average improves.

## Try it locally

Python 3.11+ with the standard library is enough. Run from the repository root.

```bash
python -m unittest -v
python retrieval_diff.py labels.jsonl baseline.jsonl baseline.jsonl
python retrieval_diff.py labels.jsonl baseline.jsonl candidate.jsonl
```

The self-comparison passes. The last command intentionally exits 1. On the included synthetic support queries the candidate fixes login and delivery but loses billing.

```text
Top 5 | 3 queries | lost hits: 1
recall 0.3333 -> 0.6667 (+0.3333)
mrr    0.3333 -> 0.6667 (+0.3333)
ndcg   0.3333 -> 0.6667 (+0.3333)
FAIL lost_hits
```

For an installed CLI, run `python -m pip install .` inside a virtual environment. The build uses setuptools. There are no runtime dependencies.

```bash
retrieval-diff labels.jsonl baseline.jsonl candidate.jsonl -k 3 --max-drop 0.02 --max-lost 1 --json > report.json
```

This example permits one lost query and up to two percentage points of decline in each mean. Choose budgets before evaluating a release. The JSON report includes the thresholds, failures, aggregate scores and per-query results. Filter its queries by `lost_hit` to investigate.

## Bring your own runs

Export one UTF-8 JSON object per line. Each file must contain the same nonempty set of query IDs in any order. Blank lines are ignored.

| File | One example row |
| --- | --- |
| Labels | `{"query_id":"q1","relevant":["d1","d2"]}` |
| Baseline | `{"query_id":"q1","ranked":["d3","d1"]}` |
| Candidate | `{"query_id":"q1","ranked":[]}` |

Use unique, printable, case-sensitive string IDs without surrounding whitespace. Provide exactly the two fields shown. Document IDs must be unique within each row. List at least one relevant ID per query. Use an empty ranked list for no results. A missing row is an input error. Map chunks to stable document IDs and deduplicate in rank order before comparing different chunking strategies.

## Release policy

Each query has equal weight. Only the first k results count (default 5).

- Recall@k divides retrieved relevant documents by all labeled relevant documents.
- MRR@k averages reciprocal first relevant ranks. A miss contributes zero.
- Binary nDCG@k discounts each relevant hit at rank r by 1/log2(r+1), then divides the sum by the ideal sum at the same cutoff.
- Lost hits count queries with positive baseline recall and zero candidate recall. Improvements elsewhere do not offset this count.

Exit 0 means all checks passed. Exit 1 signals a regression. Exit 2 signals invalid arguments or input. Both budgets default to zero. A drop equal to the budget passes, with a floating-point tolerance of 1e-12. The text view rounds to four decimals after evaluation.

For CI, replace the example filenames with paired exports from your pipeline and run the CLI as a required step. The included workflow tests the tool and its installation using synthetic fixtures.

## Boundaries

The tool runs offline and reads the three files into memory. Use trusted, size-bounded exports. Use opaque IDs because JSON reports include query IDs. Keep private evaluation files and reports out of public repositories. Unjudged documents count as irrelevant, so incomplete labels can penalize useful results. This measures retrieval only. Answer correctness, latency and statistical significance need separate evaluation.
