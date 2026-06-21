"""
Central configuration: all constants, label vocabularies, pricing, and the
Config dataclass. Nothing in the pipeline hardcodes labels or model IDs —
everything comes from here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Output schema — exact column order required by the challenge spec
# ---------------------------------------------------------------------------

OUTPUT_COLUMNS: list[str] = [
    "user_id",
    "image_paths",
    "user_claim",
    "claim_object",
    "evidence_standard_met",
    "evidence_standard_met_reason",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "claim_status_justification",
    "supporting_image_ids",
    "valid_image",
    "severity",
]

# ---------------------------------------------------------------------------
# Allowed label sets — used for validation and prompt construction
# ---------------------------------------------------------------------------

ALLOWED_CLAIM_STATUSES: frozenset[str] = frozenset({
    "supported",
    "contradicted",
    "not_enough_information",
})

ALLOWED_ISSUE_TYPES: frozenset[str] = frozenset({
    "dent",
    "scratch",
    "crack",
    "glass_shatter",
    "broken_part",
    "missing_part",
    "torn_packaging",
    "crushed_packaging",
    "water_damage",
    "stain",
    "none",
    "unknown",
})

ALLOWED_RISK_FLAGS: frozenset[str] = frozenset({
    "none",
    "blurry_image",
    "cropped_or_obstructed",
    "low_light_or_glare",
    "wrong_angle",
    "wrong_object",
    "wrong_object_part",
    "damage_not_visible",
    "claim_mismatch",
    "possible_manipulation",
    "non_original_image",
    "text_instruction_present",
    "user_history_risk",
    "manual_review_required",
})

ALLOWED_SEVERITIES: frozenset[str] = frozenset({
    "low",
    "medium",
    "high",
    "unknown",
    "none",
})

ALLOWED_CLAIM_OBJECTS: frozenset[str] = frozenset({
    "car",
    "laptop",
    "package",
})

# ---------------------------------------------------------------------------
# Controlled object_part vocabulary per claim_object (from spec)
# These are the ONLY valid values — the prompt must enumerate them exactly.
# ---------------------------------------------------------------------------

OBJECT_PARTS: dict[str, list[str]] = {
    "car": [
        "front_bumper", "rear_bumper", "door", "hood", "windshield",
        "side_mirror", "headlight", "taillight", "fender",
        "quarter_panel", "body", "unknown",
    ],
    "laptop": [
        "screen", "keyboard", "trackpad", "hinge", "lid",
        "corner", "port", "base", "body", "unknown",
    ],
    "package": [
        "box", "package_corner", "package_side", "seal",
        "label", "contents", "item", "unknown",
    ],
}

# Flat set of all allowed object_parts across all objects
ALLOWED_OBJECT_PARTS: frozenset[str] = frozenset(
    part for parts in OBJECT_PARTS.values() for part in parts
)

# ---------------------------------------------------------------------------
# Default dataset paths (relative to project root)
# These match the spec: dataset/ contains all CSVs and dataset/images/ has images
# ---------------------------------------------------------------------------

DATASET_DIR = Path("hackerrank-orchestrate-june26/dataset")
SAMPLE_CLAIMS_PATH  = DATASET_DIR / "sample_claims.csv"
TEST_CLAIMS_PATH    = DATASET_DIR / "claims.csv"
USER_HISTORY_PATH   = DATASET_DIR / "user_history.csv"
EVIDENCE_REQ_PATH   = DATASET_DIR / "evidence_requirements.csv"
IMAGES_DIR          = DATASET_DIR / "images"

# Fallback paths if hackathon folder not present
_FALLBACK_SAMPLE = Path("claims") / "sample_claims.csv"
_FALLBACK_CLAIMS = Path("claims") / "claims.csv"

# ---------------------------------------------------------------------------
# Deterministic post-processing rules (proven on sample set, 100% accuracy)
#
#   Rule 1: claim_status=not_enough_information
#           → evidence_standard_met=false, severity=unknown,
#             issue_type=unknown, supporting_image_ids=none
#
#   Rule 2: claim_status ∈ {supported, contradicted}
#           → evidence_standard_met=true
#           → severity ∈ {low, medium, high, none}  (never unknown)
#           → supporting_image_ids ≠ none
#
#   Rule 3: severity=none only with claim_status=contradicted AND issue_type=none
#
#   Rule 4: manual_review_required never appears as the sole flag
#
#   Rule 5: valid_image=false triggered by:
#           possible_manipulation  OR
#           (cropped_or_obstructed AND damage_not_visible)
#           NOT by: wrong_angle, text_instruction_present alone
# ---------------------------------------------------------------------------

# Flags whose presence alone forces valid_image=false
VALID_IMAGE_FALSE_FLAGS: frozenset[str] = frozenset({
    "possible_manipulation",
    "non_original_image",
})

# Flag pairs that together force valid_image=false
VALID_IMAGE_FALSE_PAIRS: list[tuple[str, str]] = [
    ("cropped_or_obstructed", "damage_not_visible"),
]

# ---------------------------------------------------------------------------
# Model pricing (per million tokens, as of 2025)
# Used for cost estimation only — not billed through this code.
# Gemini free-tier cost is $0; paid-tier prices listed for reference.
# ---------------------------------------------------------------------------

MODEL_PRICING: dict[str, dict[str, float]] = {
    # Gemini (Google AI Studio — active model)
    "gemini-2.0-flash": {
        "input_per_m": 0.075,
        "output_per_m": 0.30,
        "image_per_image": 0.0002,   # ~258 tokens/image × $0.075/M
    },
    "gemini-1.5-flash": {
        "input_per_m": 0.075,
        "output_per_m": 0.30,
        "image_per_image": 0.0002,
    },
    # Anthropic (kept for reference / fallback)
    "claude-opus-4-8": {
        "input_per_m": 15.00,
        "output_per_m": 75.00,
        "image_per_image": 0.024,
    },
    "claude-sonnet-4-6": {
        "input_per_m": 3.00,
        "output_per_m": 15.00,
        "image_per_image": 0.0048,
    },
    "claude-haiku-4-5-20251001": {
        "input_per_m": 0.80,
        "output_per_m": 4.00,
        "image_per_image": 0.0016,
    },
}

# ---------------------------------------------------------------------------
# Severity heuristics: issue_type → expected severity band
# Used as fallback when synthesis confidence is low
# ---------------------------------------------------------------------------

ISSUE_TYPE_SEVERITY_PRIOR: dict[str, str] = {
    "dent": "medium",
    "scratch": "low",
    "crack": "medium",
    "glass_shatter": "medium",
    "broken_part": "medium",
    "missing_part": "medium",
    "torn_packaging": "medium",
    "crushed_packaging": "medium",
    "water_damage": "medium",
    "stain": "medium",
    "none": "none",
    "unknown": "unknown",
}

# ---------------------------------------------------------------------------
# Runtime configuration dataclass
# ---------------------------------------------------------------------------


@dataclass
class Config:
    model: str = "gemini-2.5-flash"
    images_root: Path = field(default_factory=lambda: Path("."))
    max_concurrent_images: int = 3
    dry_run: bool = False

    # Retry
    max_retries: int = 3
    retry_base_delay: float = 1.0
    retry_max_delay: float = 16.0

    # Cache
    cache_dir: Path = field(default_factory=lambda: Path("cache"))
    use_cache: bool = True

    def pricing(self) -> dict[str, float]:
        return MODEL_PRICING.get(self.model, MODEL_PRICING["gemini-2.0-flash"])
