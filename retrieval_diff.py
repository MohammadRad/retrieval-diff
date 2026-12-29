"""Offline regression checks for ranked document IDs."""
import argparse
import json
import math
import sys
from pathlib import Path
from statistics import fmean

METRICS = ("recall", "mrr", "ndcg")


def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def identifier(value):
    return isinstance(value, str) and value.isprintable() and value.strip() == value and bool(value)


def read_rows(path, field):
    rows = {}
    with path.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=unique_fields)
                if not isinstance(row, dict) or set(row) != {"query_id", field}:
                    raise ValueError
                key, docs = row["query_id"], row[field]
                if not identifier(key) or key in rows or not isinstance(docs, list):
                    raise ValueError
                if not all(map(identifier, docs)) or len(set(docs)) != len(docs):
                    raise ValueError
                if field == "relevant" and not docs:
                    raise ValueError
                rows[key] = docs
            except (ValueError, RecursionError):
                raise ValueError(f"{path}:{line_no}: invalid or duplicate {field} record") from None
    if not rows:
        raise ValueError(f"{path}: empty input")
    return rows


def score(relevant, ranked, k):
    truth = set(relevant)
    ranks = [i for i, doc in enumerate(ranked[:k], 1) if doc in truth]
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(truth)) + 1))
    return {
        "recall": len(ranks) / len(truth),
        "mrr": 1 / ranks[0] if ranks else 0.0,
        "ndcg": sum(1 / math.log2(i + 1) for i in ranks) / ideal,
    }


def compare(labels, baseline, candidate, k, tolerance, max_lost):
    if labels.keys() != baseline.keys() or labels.keys() != candidate.keys():
        raise ValueError("query IDs must match across all three files")
    details = []
    lost = 0
    for key in sorted(labels):
        old = score(labels[key], baseline[key], k)
        new = score(labels[key], candidate[key], k)
        missed = old["recall"] > 0 and new["recall"] == 0
        lost += missed
        details.append(dict(query_id=key, baseline=old, candidate=new, lost_hit=missed))
    summary = {}
    failures = []
    for metric in METRICS:
        old, new = (fmean(row[side][metric] for row in details)
                    for side in ("baseline", "candidate"))
        delta = new - old
        summary[metric] = dict(baseline=old, candidate=new, delta=delta)
        if delta < -tolerance - 1e-12:
            failures.append(metric)
    if lost > max_lost:
        failures.append("lost_hits")
    return dict(k=k, count=len(details), metrics=summary, lost_hits=lost,
                max_drop=tolerance, max_lost=max_lost, failures=failures, queries=details)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("labels", "baseline", "candidate"):
        parser.add_argument(name, type=Path)
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--max-drop", type=float, default=0.0, help="absolute mean drop per metric")
    parser.add_argument("--max-lost", type=int, default=0, help="queries losing all top-k hits")
    parser.add_argument("--json", action="store_true", help="include per-query scores and IDs")
    args = parser.parse_args(argv)
    if args.k < 1 or args.max_lost < 0 or not 0 <= args.max_drop <= 1:
        parser.error("require positive k, nonnegative max-lost and max-drop in [0,1]")
    try:
        report = compare(read_rows(args.labels, "relevant"), read_rows(args.baseline, "ranked"),
                         read_rows(args.candidate, "ranked"), args.k, args.max_drop, args.max_lost)
    except (OSError, ValueError) as error:
        print(f"Input error: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(f"Top {args.k} | {report['count']} queries | lost hits: {report['lost_hits']}")
        for name, row in report["metrics"].items():
            print(f"{name:6} {row['baseline']:.4f} -> {row['candidate']:.4f} ({row['delta']:+.4f})")
        print("FAIL " + ", ".join(report["failures"]) if report["failures"] else "PASS")
    return int(bool(report["failures"]))


if __name__ == "__main__":
    sys.exit(main())
