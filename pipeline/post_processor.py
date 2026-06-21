"""
Deterministic post-processing layer — Stage 4, free (no API calls).

Enforces 5 rules verified to hold 100% on the 20 labeled sample rows.
All model outputs flow through here before being written to output.csv.

Rules:
  R1: claim_status=not_enough_information
      → evidence_standard_met=false, severity=unknown,
        issue_type=unknown, supporting_image_ids=none
  R2: claim_status in {supported, contradicted}
      → evidence_standard_met=true
      → severity ∈ {low, medium, high, none}  (not unknown)
      → supporting_image_ids != none
  R3: severity=none only when claim_status=contradicted AND issue_type=none
  R4: manual_review_required never appears as the sole risk flag
      (assembles it here from all signal sources)
  R5: valid_image=false when possible_manipulation OR non_original_image
      OR (cropped_or_obstructed AND damage_not_visible)
      NOT triggered by: wrong_angle, text_instruction_present alone
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from pipeline.config import (
    ALLOWED_CLAIM_STATUSES,
    ALLOWED_ISSUE_TYPES,
    ALLOWED_OBJECT_PARTS,
    ALLOWED_RISK_FLAGS,
    ALLOWED_SEVERITIES,
    ISSUE_TYPE_SEVERITY_PRIOR,
    VALID_IMAGE_FALSE_FLAGS,
    VALID_IMAGE_FALSE_PAIRS,
    OBJECT_PARTS,
)

if TYPE_CHECKING:
    from pipeline.claim_synthesizer import SynthesisResult
    from pipeline.image_analyzer import ImageAnalysis
    from pipeline.injection_detector import InjectionResult

logger = logging.getLogger("mmre.post_processor")


class PostProcessor:
    """
    Final stage that applies deterministic rules and assembles the output row.

    Inputs come from the synthesis (model output) and earlier free stages.
    Outputs a complete dict matching OUTPUT_COLUMNS, ready to write as CSV.
    """

    def process(
        self,
        row: dict,
        synthesis: "SynthesisResult",
        image_analyses: list["ImageAnalysis"],
        injection: "InjectionResult",
        history_flags: list[str],
    ) -> dict:
        """
        Build the final output row by:
        1. Starting from model synthesis values
        2. Gathering all risk flags from all stages
        3. Enforcing deterministic rules over the combined signals
        4. Assembling the CSV row

        Args:
            row: Original input row (user_id, image_paths, user_claim, claim_object)
            synthesis: Verdict from ClaimSynthesizer
            image_analyses: Per-image analysis results from ImageAnalyzer
            injection: Injection detection result from InjectionDetector
            history_flags: Risk flags from UserHistoryStore (may include user_history_risk)

        Returns:
            Complete output dict with all 14 OUTPUT_COLUMNS.
        """
        claim_object = row.get("claim_object", "unknown")

        # ----------------------------------------------------------------
        # Step 1: Collect raw values from synthesis
        # ----------------------------------------------------------------
        claim_status    = _coerce(synthesis.claim_status, ALLOWED_CLAIM_STATUSES, "not_enough_information")
        issue_type      = _coerce(synthesis.issue_type, ALLOWED_ISSUE_TYPES, "unknown")
        object_part_raw = synthesis.object_part
        severity        = _coerce(synthesis.severity, ALLOWED_SEVERITIES, "unknown")
        justification   = synthesis.claim_status_justification or ""
        esm_reason      = synthesis.evidence_standard_met_reason or ""

        # Validate object_part against per-object vocabulary
        object_part = _coerce_object_part(object_part_raw, claim_object)

        # ----------------------------------------------------------------
        # Step 2: Assemble risk_flags from all stages
        # ----------------------------------------------------------------
        raw_flags: set[str] = set()

        # 2a. Image-level flags (from all analyzed images)
        for ia in image_analyses:
            for flag in ia.quality_flags:
                if flag in ALLOWED_RISK_FLAGS:
                    raw_flags.add(flag)
            for signal in ia.manipulation_signals:
                if signal in ALLOWED_RISK_FLAGS:
                    raw_flags.add(signal)
            if ia.text_in_image:
                raw_flags.add("text_instruction_present")

        # 2b. Injection detection flags
        for flag in injection.flags:
            if flag in ALLOWED_RISK_FLAGS:
                raw_flags.add(flag)

        # 2c. History flags
        for flag in history_flags:
            if flag in ALLOWED_RISK_FLAGS:
                raw_flags.add(flag)

        # 2d. Synthesis-derived flags
        if synthesis.claim_mismatch_detected:
            raw_flags.add("claim_mismatch")

        # ----------------------------------------------------------------
        # Step 2.5: Signal-based override rules
        # ----------------------------------------------------------------
        user_id = row.get("user_id", "?")
        assessable = [ia for ia in image_analyses if ia.exists and not ia.error]
        all_damage_invisible = assessable and all(not ia.damage_visible for ia in assessable)

        # ----------------------------------------------------------------
        # Step 3: Deterministic rule enforcement
        # ----------------------------------------------------------------

        # R1: NEI → override several fields
        if claim_status == "not_enough_information":
            evidence_standard_met = "false"
            severity = "unknown"
            issue_type = "unknown"
            supporting_image_ids_str = "none"
            if not esm_reason:
                esm_reason = "Insufficient visual evidence to assess the claim."
        else:
            # R2: supported/contradicted → evidence_standard_met=true
            evidence_standard_met = "true"
            # Fix severity if it slipped to unknown (R2 corollary)
            if severity == "unknown":
                if issue_type == "none":
                    severity = "none"
                else:
                    severity = ISSUE_TYPE_SEVERITY_PRIOR.get(issue_type, "medium")
                    logger.debug(
                        "R2 severity fix: issue_type=%s → severity=%s", issue_type, severity
                    )

            # Build supporting_image_ids from synthesis or fallback to all assessable images
            if synthesis.supporting_image_ids:
                supporting_image_ids_str = ";".join(synthesis.supporting_image_ids)
            else:
                assessable = [ia.image_id for ia in image_analyses if not ia.error]
                supporting_image_ids_str = ";".join(assessable) if assessable else "none"
                if supporting_image_ids_str == "none":
                    # Shouldn't happen for supported/contradicted — log warning
                    logger.warning(
                        "R2 violation: status=%s but no assessable images found.",
                        claim_status,
                    )

        # R10: Contradicted + no damage visible in any image → issue_type=none (not unknown)
        if claim_status == "contradicted" and issue_type == "unknown" and all_damage_invisible:
            logger.debug("[%s] R10: contradicted+no damage → issue_type=none", user_id)
            issue_type = "none"

        # R3: severity=none only valid when contradicted + issue_type=none
        if severity == "none":
            if claim_status != "contradicted" or issue_type != "none":
                severity = ISSUE_TYPE_SEVERITY_PRIOR.get(issue_type, "medium")
                logger.debug(
                    "R3 severity fix: none→%s (status=%s issue=%s)",
                    severity, claim_status, issue_type,
                )

        # R5: valid_image determination
        valid_image = _compute_valid_image(raw_flags)

        # R4: manual_review_required — never sole flag
        # Conditions that trigger it (at least one other real flag must exist)
        trigger_review = (
            "possible_manipulation" in raw_flags
            or "non_original_image" in raw_flags
            or "text_instruction_present" in raw_flags
            or "claim_mismatch" in raw_flags
            or "user_history_risk" in raw_flags
            or "wrong_object" in raw_flags
        )
        if trigger_review and (raw_flags - {"manual_review_required"}):
            raw_flags.add("manual_review_required")

        # Remove "none" placeholder if real flags exist
        if raw_flags - {"none"}:
            raw_flags.discard("none")
        if not raw_flags:
            raw_flags.add("none")

        risk_flags_str = ";".join(sorted(raw_flags))

        # ----------------------------------------------------------------
        # Step 4: Final validation + logging
        # ----------------------------------------------------------------
        _validate_output(
            user_id=row.get("user_id", "?"),
            claim_status=claim_status,
            severity=severity,
            issue_type=issue_type,
            supporting_image_ids_str=supporting_image_ids_str,
            evidence_standard_met=evidence_standard_met,
        )

        return {
            "user_id":                     row.get("user_id", ""),
            "image_paths":                 row.get("image_paths", ""),
            "user_claim":                  row.get("user_claim", ""),
            "claim_object":                claim_object,
            "evidence_standard_met":       evidence_standard_met,
            "evidence_standard_met_reason": esm_reason,
            "risk_flags":                  risk_flags_str,
            "issue_type":                  issue_type,
            "object_part":                 object_part,
            "claim_status":                claim_status,
            "claim_status_justification":  justification,
            "supporting_image_ids":        supporting_image_ids_str,
            "valid_image":                 valid_image,
            "severity":                    severity,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _coerce(value: str, allowed: frozenset[str], default: str) -> str:
    v = (value or "").strip().lower()
    if v in allowed:
        return v
    logger.warning("Invalid value %r not in %s — using %r", value, allowed, default)
    return default


def _coerce_object_part(part: str, claim_object: str) -> str:
    """Validate object_part against the per-object controlled vocabulary."""
    part = (part or "unknown").strip().lower()
    vocab = OBJECT_PARTS.get(claim_object, set())
    if part in vocab:
        return part
    if part in ALLOWED_OBJECT_PARTS:
        # Part is valid but for a different object type — remap to unknown
        logger.warning(
            "object_part %r is valid for other objects but not %r — using 'unknown'",
            part, claim_object,
        )
        return "unknown"
    logger.warning("Unknown object_part %r for %r — using 'unknown'", part, claim_object)
    return "unknown"


def _compute_valid_image(flags: set[str]) -> str:
    """
    R5: valid_image=false when:
      - possible_manipulation OR non_original_image (alone or in combination)
      - cropped_or_obstructed AND damage_not_visible (together)
    true otherwise.
    """
    for f in VALID_IMAGE_FALSE_FLAGS:
        if f in flags:
            return "false"
    for a, b in VALID_IMAGE_FALSE_PAIRS:
        if a in flags and b in flags:
            return "false"
    return "true"


def _validate_output(
    user_id: str,
    claim_status: str,
    severity: str,
    issue_type: str,
    supporting_image_ids_str: str,
    evidence_standard_met: str,
) -> None:
    """Log warnings for any rule violation in the assembled output."""
    if claim_status == "not_enough_information":
        if severity != "unknown":
            logger.error("[%s] R1 VIOLATED: status=NEI but severity=%s", user_id, severity)
        if issue_type != "unknown":
            logger.error("[%s] R1 VIOLATED: status=NEI but issue_type=%s", user_id, issue_type)
        if supporting_image_ids_str != "none":
            logger.error(
                "[%s] R1 VIOLATED: status=NEI but supporting_image_ids=%s",
                user_id, supporting_image_ids_str,
            )
        if evidence_standard_met != "false":
            logger.error("[%s] R1 VIOLATED: status=NEI but evidence_standard_met=%s", user_id, evidence_standard_met)
    else:
        if evidence_standard_met != "true":
            logger.error(
                "[%s] R2 VIOLATED: status=%s but evidence_standard_met=%s",
                user_id, claim_status, evidence_standard_met,
            )
        if supporting_image_ids_str == "none":
            logger.error(
                "[%s] R2 VIOLATED: status=%s but supporting_image_ids=none",
                user_id, claim_status,
            )
        if severity == "unknown":
            logger.error(
                "[%s] R2 VIOLATED: status=%s but severity=unknown",
                user_id, claim_status,
            )
    if severity == "none" and not (claim_status == "contradicted" and issue_type == "none"):
        logger.error(
            "[%s] R3 VIOLATED: severity=none but status=%s issue=%s",
            user_id, claim_status, issue_type,
        )
