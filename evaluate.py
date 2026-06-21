#!/usr/bin/env python3
"""
Offline evaluation script.

Compares output.csv (predictions) against sample_claims.csv (ground truth)
using the field-weighted metric in evaluation/metrics.py.

Usage:
    python evaluate.py
    python evaluate.py --pred claims/output.csv --gold claims/sample_claims.csv
    python evaluate.py --verbose
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from evaluation.metrics import evaluate, print_report, FIELD_WEIGHTS


def load_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate pipeline output against labeled sample.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--pred", type=Path, default=ROOT / "claims" / "output.csv")
    p.add_argument("--gold", type=Path, default=ROOT / "claims" / "sample_claims.csv")
    p.add_argument("--json-out", type=Path, default=None, help="Write JSON report to this path")
    p.add_argument("--verbose", "-v", action="store_true", help="Print all row scores")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if not args.pred.exists():
        print(f"ERROR: prediction file not found: {args.pred}", file=sys.stderr)
        return 1
    if not args.gold.exists():
        print(f"ERROR: ground truth file not found: {args.gold}", file=sys.stderr)
        return 1

    preds = load_csv(args.pred)
    gold  = load_csv(args.gold)
    print(f"Loaded {len(preds)} predictions, {len(gold)} ground-truth rows.")

    result = evaluate(preds, gold)
    print_report(result)

    if args.verbose:
        print("\nAll row scores:")
        for rs in sorted(result.row_scores, key=lambda r: -r.weighted_score):
            misses = {f: f"{rs.field_scores[f]:.2f}" for f in rs.field_scores if rs.field_scores[f] < 1.0}
            print(f"  [{rs.user_id}] {rs.weighted_score:.4f}  {misses}")

    if args.json_out:
        report_data = {
            "mean_score": result.mean_score,
            "field_means": result.field_means,
            "total_rows": result.total_rows,
            "row_scores": [
                {
                    "user_id": r.user_id,
                    "score": r.weighted_score,
                    "field_scores": r.field_scores,
                }
                for r in result.row_scores
            ],
        }
        args.json_out.write_text(json.dumps(report_data, indent=2))
        print(f"JSON report written to: {args.json_out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
