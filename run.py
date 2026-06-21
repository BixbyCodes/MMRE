#!/usr/bin/env python3
"""
Multi-Modal Evidence Review — main pipeline entry point.

Processes each claim row through:
  Stage 0 — injection detection (free, regex)
  Stage 1 — user history lookup (free, dict)
  Stage 2 — per-image vision analysis (API, parallel within row)
  Stage 3 — claim synthesis + verdict (API, one call)
  Stage 4 — deterministic post-processing (free, rules)

Usage:
    python run.py
    python run.py --input claims/claims.csv --output claims/output.csv
    python run.py --dry-run --verbose
    python run.py --resume
    python run.py --model claude-opus-4-8 --verbose
"""

from __future__ import annotations

import argparse
import csv
import logging
import logging.handlers
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).parent

# Pipeline imports — all modules must exist before running
from pipeline.config import (
    Config, OUTPUT_COLUMNS,
    DATASET_DIR, SAMPLE_CLAIMS_PATH, TEST_CLAIMS_PATH,
    USER_HISTORY_PATH, IMAGES_DIR,
    _FALLBACK_SAMPLE, _FALLBACK_CLAIMS,
)
from pipeline.cost_tracker import CostTracker
from pipeline.user_history import UserHistoryStore
from pipeline.injection_detector import InjectionDetector
from pipeline.combined_stage import CombinedAnalyzer

from pipeline.post_processor import PostProcessor


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def setup_logging(log_dir: Path, verbose: bool) -> logging.Logger:
    log_dir.mkdir(exist_ok=True)

    logger = logging.getLogger("mmre")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)-8s] %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.handlers.RotatingFileHandler(
        log_dir / "run.log",
        maxBytes=10 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    return logger


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def load_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_processed_keys(output_path: Path) -> set[tuple[str, str]]:
    """Keys = (user_id, image_paths) already written to output. For --resume."""
    if not output_path.exists():
        return set()
    try:
        with open(output_path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                return set()
            return {(r["user_id"], r["image_paths"]) for r in reader}
    except Exception:
        return set()


def fallback_row(row: dict, error_msg: str) -> dict:
    """
    Safe output row emitted when the pipeline raises an unhandled exception.
    Keeps output.csv complete so downstream evaluation doesn't lose the row.
    """
    return {
        "user_id": row.get("user_id", ""),
        "image_paths": row.get("image_paths", ""),
        "user_claim": row.get("user_claim", ""),
        "claim_object": row.get("claim_object", ""),
        "evidence_standard_met": "false",
        "evidence_standard_met_reason": "Automated processing failed — manual review required.",
        "risk_flags": "manual_review_required",
        "issue_type": "unknown",
        "object_part": "unknown",
        "claim_status": "not_enough_information",
        "claim_status_justification": (
            f"Pipeline error: {error_msg[:200]}"
        ),
        "supporting_image_ids": "none",
        "valid_image": "false",
        "severity": "unknown",
    }


# ---------------------------------------------------------------------------
# Core per-row processor
# ---------------------------------------------------------------------------


def process_row(
    row: dict,
    config: Config,
    history: UserHistoryStore,
    detector: InjectionDetector,
    analyzer: CombinedAnalyzer,
    processor: PostProcessor,
    tracker: CostTracker,
    logger: logging.Logger,
) -> dict:
    """
    Full pipeline for one claim row.

    Returns a dict with all OUTPUT_COLUMNS populated.
    Raises on unrecoverable error; caller provides per-row isolation.
    """
    user_id = row["user_id"]
    image_paths_raw = [p.strip() for p in row["image_paths"].split(";")]
    conversation = row["user_claim"]
    claim_object = row["claim_object"]

    t0 = time.monotonic()
    logger.debug(
        "[%s] Processing — object=%s  images=%d",
        user_id, claim_object, len(image_paths_raw),
    )

    # ------------------------------------------------------------------
    # Stage 0: Free — injection detection + user history lookup
    # ------------------------------------------------------------------
    injection = detector.detect(conversation)
    if injection.flags:
        logger.info(
            "[%s] Injection flags: %s  patterns=%s",
            user_id, injection.flags, injection.matched_patterns,
        )

    history_flags = history.get_flags(user_id)
    history_context_note = history.get_context_note(user_id)
    if history_flags:
        logger.info("[%s] History flags: %s", user_id, history_flags)

    # ------------------------------------------------------------------
    # Stage 1+2: Combined image analysis + synthesis (single API call)
    # ------------------------------------------------------------------
    image_analyses, synthesis = analyzer.analyze_and_synthesize(
        image_paths_raw=image_paths_raw,
        images_root=config.images_root,
        claim_object=claim_object,
        conversation=conversation,
        injection=injection,
        history_flags=history_flags,
        history_context_note=history_context_note,
        tracker=tracker,
        logger=logger,
    )

    for ia in image_analyses:
        logger.debug(
            "[%s] %s — correct_object=%s  part_visible=%s  damage=%s  "
            "damage_type=%s  confidence=%.2f  flags=%s",
            user_id, ia.image_id,
            ia.correct_object, ia.claimed_part_visible,
            ia.damage_visible, ia.damage_type_observed,
            ia.analysis_confidence, ia.quality_flags,
        )
        if ia.text_in_image:
            logger.warning(
                "[%s] %s — TEXT IN IMAGE detected: %r",
                user_id, ia.image_id, ia.text_content[:120],
            )

    logger.debug(
        "[%s] Synthesis — status=%s  issue=%s  part=%s  severity=%s  mismatch=%s",
        user_id,
        synthesis.claim_status,
        synthesis.issue_type,
        synthesis.object_part,
        synthesis.severity,
        synthesis.claim_mismatch_detected,
    )

    # ------------------------------------------------------------------
    # Stage 3: Deterministic post-processing — enforce proven rules
    # ------------------------------------------------------------------
    output = processor.process(
        row=row,
        synthesis=synthesis,
        image_analyses=image_analyses,
        injection=injection,
        history_flags=history_flags,
    )

    elapsed = time.monotonic() - t0
    logger.info(
        "[%s] ✓ %.1fs — status=%-25s  severity=%-8s  flags=%s  cost=$%.4f",
        user_id,
        elapsed,
        output["claim_status"],
        output["severity"],
        output["risk_flags"],
        tracker.row_cost(),
    )

    return output


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Multi-Modal Evidence Review pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Prefer dataset/ layout (spec); fall back to claims/ layout (dev)
    default_input  = TEST_CLAIMS_PATH  if TEST_CLAIMS_PATH.exists()  else _FALLBACK_CLAIMS
    default_sample = SAMPLE_CLAIMS_PATH if SAMPLE_CLAIMS_PATH.exists() else _FALLBACK_SAMPLE
    default_output = (DATASET_DIR / "output.csv") if DATASET_DIR.exists() else (ROOT / "claims" / "output.csv")
    default_images = DATASET_DIR if DATASET_DIR.exists() else ROOT

    p.add_argument(
        "--input", type=Path,
        default=default_input,
        help="Input claims CSV (columns: user_id, image_paths, user_claim, claim_object)",
    )
    p.add_argument(
        "--output", type=Path,
        default=default_output,
        help="Output CSV path",
    )
    p.add_argument(
        "--sample", type=Path,
        default=default_sample,
        help="Labeled sample CSV — used for user history reconstruction and few-shot prompting",
    )
    p.add_argument(
        "--user-history", type=Path,
        default=USER_HISTORY_PATH,
        help="user_history.csv path (optional — falls back to sample reconstruction)",
    )
    p.add_argument(
        "--images-root", type=Path,
        default=default_images,
        help="Root directory for resolving relative image paths in the CSV",
    )
    import os as _os
    _default_model = "gpt-4o-mini" if _os.environ.get("GITHUB_TOKEN") else "gemini-2.5-flash"
    p.add_argument(
        "--model",
        default=_default_model,
        help="Model ID — auto-selected: gpt-4o-mini (GitHub Token) or gemini-2.5-flash (Google)",
    )
    p.add_argument(
        "--max-concurrent-images", type=int, default=3,
        help="Max parallel image analysis calls per claim row",
    )
    p.add_argument(
        "--no-cache", action="store_true",
        help="Disable image analysis cache",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="Parse inputs and log plan — no API calls made",
    )
    p.add_argument(
        "--resume", action="store_true",
        help="Skip rows already present in output (keyed by user_id + image_paths)",
    )
    p.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable DEBUG logging to console",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    args = parse_args()
    logger = setup_logging(ROOT / "logs", args.verbose)

    logger.info("=" * 60)
    logger.info("Multi-Modal Evidence Review Pipeline")
    logger.info("=" * 60)
    logger.info("input   : %s", args.input)
    logger.info("output  : %s", args.output)
    logger.info("sample  : %s", args.sample)
    logger.info("model   : %s", args.model)
    logger.info("dry-run : %s", args.dry_run)
    logger.info("resume  : %s", args.resume)

    # ------------------------------------------------------------------
    # Input validation
    # ------------------------------------------------------------------
    missing = [p for p in (args.input, args.sample) if not p.exists()]
    if missing:
        for p in missing:
            logger.error("File not found: %s", p)
        return 1

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    test_rows = load_csv(args.input)
    sample_rows = load_csv(args.sample)
    logger.info("Loaded %d test rows, %d sample rows", len(test_rows), len(sample_rows))

    processed_keys: set[tuple[str, str]] = set()
    if args.resume:
        processed_keys = load_processed_keys(args.output)
        logger.info("Resume: %d rows already processed", len(processed_keys))

    # ------------------------------------------------------------------
    # Initialise pipeline
    # ------------------------------------------------------------------
    config = Config(
        model=args.model,
        images_root=args.images_root,
        max_concurrent_images=args.max_concurrent_images,
        dry_run=args.dry_run,
        use_cache=not args.no_cache,
    )

    history = UserHistoryStore.from_files(
        history_path=args.user_history,
        sample_rows=sample_rows,
    )
    detector = InjectionDetector()
    analyzer = CombinedAnalyzer(config, sample_rows)
    processor = PostProcessor()
    tracker = CostTracker()

    # ------------------------------------------------------------------
    # Dry-run: inspect plan without API calls
    # ------------------------------------------------------------------
    if args.dry_run:
        logger.info("DRY RUN — rows that would be processed:")
        n_would_run = 0
        for row in test_rows:
            key = (row["user_id"], row["image_paths"])
            if key in processed_keys:
                logger.info("  SKIP  [%s]", row["user_id"])
                continue
            imgs = row["image_paths"].split(";")
            inj = detector.detect(row["user_claim"])
            hist = history.get_flags(row["user_id"])
            flags_preview = " ".join(f"[{f}]" for f in inj.flags + hist)
            logger.info(
                "  RUN   [%-12s] obj=%-8s imgs=%d %s",
                row["user_id"], row["claim_object"], len(imgs), flags_preview,
            )
            n_would_run += 1
        logger.info("Would process %d/%d rows.", n_would_run, len(test_rows))
        return 0

    # ------------------------------------------------------------------
    # Process rows — write output incrementally
    # ------------------------------------------------------------------
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_mode = "a" if args.resume and args.output.exists() else "w"

    rows_ok = 0
    rows_skip = 0
    rows_fail = 0

    with open(args.output, write_mode, newline="", encoding="utf-8") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=OUTPUT_COLUMNS, quoting=csv.QUOTE_ALL)
        if write_mode == "w":
            writer.writeheader()
            out_f.flush()

        total = len(test_rows)
        for i, row in enumerate(test_rows, 1):
            key = (row["user_id"], row["image_paths"])

            if key in processed_keys:
                rows_skip += 1
                continue

            logger.info("─── Row %d / %d  [%s] ───", i, total, row["user_id"])
            tracker.begin_row()

            try:
                output = process_row(
                    row=row,
                    config=config,
                    history=history,
                    detector=detector,
                    analyzer=analyzer,
                    processor=processor,
                    tracker=tracker,
                    logger=logger,
                )
                writer.writerow(output)
                out_f.flush()
                rows_ok += 1

            except KeyboardInterrupt:
                logger.warning("Interrupted after %d rows — output is partial.", rows_ok)
                break

            except Exception as exc:
                rows_fail += 1
                logger.error(
                    "[%s] Pipeline failed — writing fallback row. Error: %s",
                    row.get("user_id", "?"), exc,
                    exc_info=True,
                )
                writer.writerow(fallback_row(row, str(exc)))
                out_f.flush()

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    summary = tracker.summary()
    logger.info("=" * 60)
    logger.info("Run complete")
    logger.info("  Processed : %d", rows_ok)
    logger.info("  Skipped   : %d", rows_skip)
    logger.info("  Failed    : %d", rows_fail)
    logger.info("  API calls : %d", summary["total_calls"])
    logger.info("  Images    : %d", summary["total_images_analyzed"])
    logger.info("  In tokens : %d", summary["input_tokens"])
    logger.info("  Out tokens: %d", summary["output_tokens"])
    logger.info("  Cost (est): $%.4f", summary["estimated_cost_usd"])
    logger.info("  Output    : %s", args.output)

    if summary.get("by_stage"):
        logger.info("  Cost by stage:")
        for stage, data in summary["by_stage"].items():
            logger.info(
                "    %-25s calls=%d  cost=$%.4f",
                stage, data["calls"], data["cost"],
            )

    logger.info("=" * 60)

    return 0 if rows_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
