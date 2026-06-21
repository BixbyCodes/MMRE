"""
Per-row and total cost tracking for Anthropic API calls.
Tracks token counts and estimates USD cost based on model pricing.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Optional

from pipeline.config import MODEL_PRICING


@dataclass
class CallRecord:
    stage: str
    model: str
    input_tokens: int
    output_tokens: int
    image_count: int = 0


class CostTracker:
    """
    Thread-safe accumulator for API call cost.

    Usage:
        tracker = CostTracker()
        tracker.begin_row()                         # reset per-row counter
        tracker.record("image_analysis", model, 500, 200, images=1)
        cost = tracker.row_cost()                   # cost since begin_row
        summary = tracker.summary()                 # full run totals
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._all_calls: list[CallRecord] = []
        self._row_start_index: int = 0

    # ------------------------------------------------------------------
    # Row lifecycle
    # ------------------------------------------------------------------

    def begin_row(self) -> None:
        with self._lock:
            self._row_start_index = len(self._all_calls)

    def record(
        self,
        stage: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        image_count: int = 0,
    ) -> None:
        rec = CallRecord(
            stage=stage,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            image_count=image_count,
        )
        with self._lock:
            self._all_calls.append(rec)

    # ------------------------------------------------------------------
    # Cost queries
    # ------------------------------------------------------------------

    def row_cost(self) -> float:
        with self._lock:
            row_calls = self._all_calls[self._row_start_index:]
        return sum(self._call_cost(c) for c in row_calls)

    def total_cost(self) -> float:
        with self._lock:
            calls = list(self._all_calls)
        return sum(self._call_cost(c) for c in calls)

    def summary(self) -> dict:
        with self._lock:
            calls = list(self._all_calls)

        total_input = sum(c.input_tokens for c in calls)
        total_output = sum(c.output_tokens for c in calls)
        total_images = sum(c.image_count for c in calls)
        estimated_cost = sum(self._call_cost(c) for c in calls)

        by_stage: dict[str, dict] = {}
        for c in calls:
            if c.stage not in by_stage:
                by_stage[c.stage] = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost": 0.0}
            by_stage[c.stage]["calls"] += 1
            by_stage[c.stage]["input_tokens"] += c.input_tokens
            by_stage[c.stage]["output_tokens"] += c.output_tokens
            by_stage[c.stage]["cost"] += self._call_cost(c)

        return {
            "total_calls": len(calls),
            "total_images_analyzed": total_images,
            "input_tokens": total_input,
            "output_tokens": total_output,
            "estimated_cost_usd": round(estimated_cost, 6),
            "by_stage": by_stage,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _call_cost(rec: CallRecord) -> float:
        pricing = MODEL_PRICING.get(rec.model, MODEL_PRICING["claude-sonnet-4-6"])
        text_cost = (
            rec.input_tokens / 1_000_000 * pricing["input_per_m"]
            + rec.output_tokens / 1_000_000 * pricing["output_per_m"]
        )
        image_cost = rec.image_count * pricing.get("image_per_image", 0.0)
        return text_cost + image_cost
