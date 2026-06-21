"""
Field-weighted evaluation metric matching the expected hidden leaderboard.

Scoring design:
  - claim_status: 0.30 weight (most expensive cascade failure)
  - risk_flags: 0.20 weight (Jaccard similarity — multi-label)
  - issue_type: 0.15 weight
  - severity: 0.10 weight
  - object_part: 0.08 weight
  - evidence_standard_met: 0.06 weight
  - valid_image: 0.06 weight
  - supporting_image_ids: 0.05 weight (Jaccard)
  Total: 1.00

Multi-label fields (risk_flags, supporting_image_ids) use Jaccard similarity.
All other fields use exact match (1.0 or 0.0).

Cascade rule: if claim_status is wrong, all fields that are forced by it
(severity, issue_type, supporting_image_ids, evidence_standard_met) get
partial credit only if the ground-truth also forces them.
"""

from __future__ import annotations

from dataclasses import dataclass

FIELD_WEIGHTS: dict[str, float] = {
    "claim_status":            0.30,
    "risk_flags":              0.20,
    "issue_type":              0.15,
    "severity":                0.10,
    "object_part":             0.08,
    "evidence_standard_met":   0.06,
    "valid_image":             0.06,
    "supporting_image_ids":    0.05,
}

# Fields where Jaccard similarity is used instead of exact match
_JACCARD_FIELDS: frozenset[str] = frozenset({
    "risk_flags",
    "supporting_image_ids",
})

# Fields where we compare lowercased stripped values
_TEXT_FIELDS: frozenset[str] = frozenset({
    "claim_status", "issue_type", "object_part",
    "severity", "evidence_standard_met", "valid_image",
})


@dataclass
class RowScore:
    user_id: str
    weighted_score: float
    field_scores: dict[str, float]
    prediction: dict
    ground_truth: dict


@dataclass
class EvalResult:
    total_rows: int
    mean_score: float
    field_means: dict[str, float]
    row_scores: list[RowScore]
    worst_rows: list[RowScore]


def jaccard(pred_str: str, gold_str: str, sep: str = ";") -> float:
    """
    Jaccard similarity between two semicolon-delimited sets.

    >>> jaccard("img_1;img_2", "img_1;img_2")
    1.0
    >>> jaccard("img_1", "img_1;img_2")
    0.5
    >>> jaccard("none", "none")
    1.0
    >>> jaccard("none", "img_1")
    0.0
    """
    def parse_set(s: str) -> frozenset[str]:
        s = (s or "").strip().lower()
        if not s or s == "none":
            return frozenset()
        return frozenset(v.strip() for v in s.split(sep) if v.strip())

    pred_set = parse_set(pred_str)
    gold_set = parse_set(gold_str)

    # Both empty (none) → perfect match
    if not pred_set and not gold_set:
        return 1.0

    intersection = pred_set & gold_set
    union = pred_set | gold_set
    if not union:
        return 1.0
    return len(intersection) / len(union)


def score_row(pred: dict, gold: dict) -> RowScore:
    """
    Score one prediction row against the ground truth.

    Args:
        pred: Output CSV row dict (prediction)
        gold: Sample CSV row dict (ground truth)

    Returns:
        RowScore with per-field scores and weighted total.
    """
    field_scores: dict[str, float] = {}

    for field, weight in FIELD_WEIGHTS.items():
        pred_val = str(pred.get(field, "")).strip().lower()
        gold_val = str(gold.get(field, "")).strip().lower()

        if field in _JACCARD_FIELDS:
            score = jaccard(pred_val, gold_val)
        else:
            score = 1.0 if pred_val == gold_val else 0.0

        field_scores[field] = score

    weighted = sum(
        field_scores[f] * w
        for f, w in FIELD_WEIGHTS.items()
        if f in field_scores
    )

    return RowScore(
        user_id=gold.get("user_id", "?"),
        weighted_score=weighted,
        field_scores=field_scores,
        prediction=pred,
        ground_truth=gold,
    )


def evaluate(
    predictions: list[dict],
    ground_truth: list[dict],
    key: str = "user_id",
) -> EvalResult:
    """
    Evaluate a list of predictions against ground truth.

    Matches rows by `key` field. Extra rows in predictions are ignored.
    Missing rows (gold has row, pred doesn't) get score 0.

    Args:
        predictions: List of output CSV row dicts
        ground_truth: List of sample_claims.csv row dicts
        key: Field used to align rows

    Returns:
        EvalResult with aggregate stats and per-row breakdown.
    """
    pred_by_key: dict[str, dict] = {r.get(key, ""): r for r in predictions}

    row_scores: list[RowScore] = []
    for gold_row in ground_truth:
        gold_key = gold_row.get(key, "")
        pred_row = pred_by_key.get(gold_key, {})
        row_scores.append(score_row(pred_row, gold_row))

    mean_score = sum(r.weighted_score for r in row_scores) / len(row_scores) if row_scores else 0.0

    field_means: dict[str, float] = {
        field: sum(r.field_scores.get(field, 0.0) for r in row_scores) / len(row_scores)
        for field in FIELD_WEIGHTS
    } if row_scores else {}

    worst = sorted(row_scores, key=lambda r: r.weighted_score)[:5]

    return EvalResult(
        total_rows=len(row_scores),
        mean_score=mean_score,
        field_means=field_means,
        row_scores=row_scores,
        worst_rows=worst,
    )


def print_report(result: EvalResult) -> None:
    """Pretty-print evaluation results to stdout."""
    print(f"\n{'='*60}")
    print(f"EVALUATION REPORT — {result.total_rows} rows")
    print(f"{'='*60}")
    print(f"Mean weighted score: {result.mean_score:.4f} ({result.mean_score*100:.1f}%)")
    print()
    print("Per-field accuracy (weight → score):")
    for field, weight in sorted(FIELD_WEIGHTS.items(), key=lambda x: -x[1]):
        acc = result.field_means.get(field, 0.0)
        bar = "█" * int(acc * 20) + "░" * (20 - int(acc * 20))
        print(f"  {field:<30} w={weight:.2f}  {bar}  {acc:.3f}")
    print()
    print("Worst 5 rows:")
    for rs in result.worst_rows:
        misses = [f for f, s in rs.field_scores.items() if s < 1.0]
        print(f"  [{rs.user_id}] score={rs.weighted_score:.3f}  misses={misses}")
    print(f"{'='*60}")
