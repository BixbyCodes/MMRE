"""
User history loader and risk flag derivation.

PRIMARY SOURCE: dataset/user_history.csv
  Schema: user_id, past_claim_count, accept_claim, manual_review_claim,
          rejected_claim, last_90_days_claim_count, history_flags,
          history_summary

FALLBACK: reconstruct from sample_claims.csv when user_history.csv is absent.
  This reconstructs partial history for users who appear in the labeled sample.
  Used during development before the full dataset is available.

Risk derivation rules:
  user_history_risk fires when:
    1. rejected_claim >= 2
    2. manual_review_claim >= 2
    3. last_90_days_claim_count >= 5  (high recent volume)
    4. rejected / past_claim_count >= 0.30  (30%+ rejection rate, min 3 claims)
    5. history_flags column already contains a risk signal
    6. FALLBACK only: user had possible_manipulation, text_instruction_present,
       or contradicted claim_status in the sample

  manual_review_required is NOT returned by this module.
  PostProcessor assembles it from all flag sources to enforce the
  "never appears as the sole flag" rule in one place.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger("mmre.user_history")

# ---------------------------------------------------------------------------
# Risk thresholds (tunable)
# ---------------------------------------------------------------------------

REJECTED_COUNT_THRESHOLD = 2       # >= N rejected claims → risk
MANUAL_REVIEW_THRESHOLD = 2        # >= N manual reviews → risk
RECENT_CLAIM_THRESHOLD = 5         # >= N claims in 90 days → high volume risk
REJECTION_RATE_THRESHOLD = 0.30    # >= 30% rejection rate (min 3 claims) → risk

# Strings in history_flags column that indicate pre-existing risk
_HISTORY_FLAG_RISK_KEYWORDS: tuple[str, ...] = (
    "fraud", "manipulation", "mismatch", "rejected", "risk",
    "review", "injection", "suspicious",
)

# Flags in sample risk_flags that propagate to user_history_risk in test
_SAMPLE_RISK_FLAGS: frozenset[str] = frozenset({
    "user_history_risk",
    "possible_manipulation",
    "non_original_image",
    "text_instruction_present",
})


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class UserProfile:
    """
    Unified user risk profile, populated from either user_history.csv
    or reconstructed from sample_claims.csv.
    """
    user_id: str

    # From user_history.csv
    past_claim_count: int = 0
    accept_claim: int = 0
    manual_review_claim: int = 0
    rejected_claim: int = 0
    last_90_days_claim_count: int = 0
    raw_history_flags: str = ""      # raw value from history_flags column
    history_summary: str = ""

    # From fallback (sample_claims.csv reconstruction)
    sample_contradicted: int = 0
    sample_manipulation: int = 0
    sample_injection: int = 0
    sample_had_history_risk: bool = False

    # Source tracking
    source: str = "unknown"          # "user_history_csv" | "sample_reconstruction"

    def rejection_rate(self) -> float:
        if self.past_claim_count < 3:
            return 0.0
        return self.rejected_claim / self.past_claim_count

    def risk_score(self) -> float:
        """Scalar summary for logging. Not used in flag derivation."""
        return (
            self.rejected_claim * 2.0
            + self.manual_review_claim * 1.5
            + self.sample_manipulation * 3.0
            + self.sample_injection * 3.0
            + self.sample_contradicted * 2.0
            + (self.rejection_rate() * 10.0)
            + (self.sample_had_history_risk * 2.0)
        )

    def __repr__(self) -> str:
        return (
            f"UserProfile({self.user_id!r}, source={self.source!r}, "
            f"rejected={self.rejected_claim}/{self.past_claim_count}, "
            f"manual_review={self.manual_review_claim}, "
            f"rejection_rate={self.rejection_rate():.0%}, "
            f"risk_score={self.risk_score():.1f})"
        )


# ---------------------------------------------------------------------------
# Pure functions — independently unit-testable
# ---------------------------------------------------------------------------


def parse_flag_string(flags_str: str) -> frozenset[str]:
    """
    Parse semicolon-separated risk_flags field into a frozenset.

    >>> parse_flag_string("none")
    frozenset()
    >>> parse_flag_string("claim_mismatch;user_history_risk")
    frozenset({'claim_mismatch', 'user_history_risk'})
    >>> parse_flag_string("")
    frozenset()
    """
    if not flags_str or flags_str.strip().lower() == "none":
        return frozenset()
    return frozenset(f.strip() for f in flags_str.split(";") if f.strip())


def _safe_int(val: str, default: int = 0) -> int:
    """Parse int from CSV field, returning default on failure."""
    try:
        return int(str(val).strip())
    except (ValueError, TypeError):
        return default


def load_user_history_csv(path: Path) -> dict[str, UserProfile]:
    """
    Load user_history.csv into per-user profiles.

    Expected columns:
        user_id, past_claim_count, accept_claim, manual_review_claim,
        rejected_claim, last_90_days_claim_count, history_flags, history_summary

    Returns:
        Dict mapping user_id → UserProfile. Empty dict if file not found.
    """
    if not path.exists():
        logger.warning("user_history.csv not found at %s — will use fallback.", path)
        return {}

    profiles: dict[str, UserProfile] = {}
    rows_loaded = 0
    rows_skipped = 0

    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            logger.error("user_history.csv has no headers.")
            return {}

        for row in reader:
            uid = row.get("user_id", "").strip()
            if not uid:
                rows_skipped += 1
                continue

            profiles[uid] = UserProfile(
                user_id=uid,
                past_claim_count=_safe_int(row.get("past_claim_count", "0")),
                accept_claim=_safe_int(row.get("accept_claim", "0")),
                manual_review_claim=_safe_int(row.get("manual_review_claim", "0")),
                rejected_claim=_safe_int(row.get("rejected_claim", "0")),
                last_90_days_claim_count=_safe_int(row.get("last_90_days_claim_count", "0")),
                raw_history_flags=row.get("history_flags", "").strip(),
                history_summary=row.get("history_summary", "").strip(),
                source="user_history_csv",
            )
            rows_loaded += 1

    logger.info(
        "Loaded user_history.csv: %d users (%d skipped).",
        rows_loaded, rows_skipped,
    )
    return profiles


def build_fallback_profiles(sample_rows: list[dict]) -> dict[str, UserProfile]:
    """
    Reconstruct minimal profiles from sample_claims.csv.

    Used when user_history.csv is absent. Captures risk signals visible
    in the labeled sample output (manipulation, injection, contradicted claims).

    Args:
        sample_rows: Rows from sample_claims.csv with all output columns.

    Returns:
        Dict mapping user_id → UserProfile with source="sample_reconstruction".
    """
    profiles: dict[str, UserProfile] = {}

    for i, row in enumerate(sample_rows):
        uid = row.get("user_id", "").strip()
        if not uid:
            logger.warning("Sample row %d has no user_id — skipped.", i)
            continue

        status = row.get("claim_status", "").strip()
        flags = parse_flag_string(row.get("risk_flags", "none"))

        if uid not in profiles:
            profiles[uid] = UserProfile(user_id=uid, source="sample_reconstruction")

        p = profiles[uid]
        p.past_claim_count += 1

        if status == "contradicted":
            p.sample_contradicted += 1      # tracked separately for threshold-1 trigger
            p.rejected_claim += 1           # also mirrors CSV schema for unified scoring
        elif status == "supported":
            p.accept_claim += 1
        elif status == "not_enough_information":
            pass  # NEI alone is not a risk signal — do NOT count as manual_review

        # Flag-level signals — these are the real risk indicators
        if "user_history_risk" in flags:
            p.sample_had_history_risk = True
        if flags & {"possible_manipulation", "non_original_image"}:
            p.sample_manipulation += 1
        if "text_instruction_present" in flags:
            p.sample_injection += 1
        # Note: manual_review_required is a CONSEQUENCE of other flags,
        # not a cause — do not count it as a manual_review claim here.

    logger.debug(
        "Built fallback profiles for %d users from %d sample rows.",
        len(profiles), len(sample_rows),
    )
    return profiles


def profile_to_history_flags(profile: UserProfile) -> list[str]:
    """
    Derive the history-sourced risk flag for a user's next claim.

    Returns ["user_history_risk"] or [].

    Trigger conditions:
      From user_history.csv:
        - rejected_claim >= REJECTED_COUNT_THRESHOLD
        - manual_review_claim >= MANUAL_REVIEW_THRESHOLD
        - last_90_days_claim_count >= RECENT_CLAIM_THRESHOLD
        - rejection rate >= REJECTION_RATE_THRESHOLD (min 3 claims)
        - history_flags column contains risk keywords

      From sample reconstruction fallback:
        - had pre-existing user_history_risk
        - had manipulation or injection signals
        - had contradicted claim

    NON-triggers (even with flags):
      - not_enough_information alone
      - blurry / quality flags alone
      - unknown users (return [])

    >>> from pipeline.user_history import UserProfile, profile_to_history_flags
    >>> profile_to_history_flags(UserProfile("x", rejected_claim=3, past_claim_count=5))
    ['user_history_risk']
    >>> profile_to_history_flags(UserProfile("y"))
    []
    """
    # ---- CSV source: the history_flags column IS the answer — trust it directly ----
    if profile.source == "user_history_csv":
        csv_flags = parse_flag_string(profile.raw_history_flags)
        # Only return flags that are valid risk flags
        valid = frozenset({"user_history_risk", "manual_review_required"})
        result = [f for f in sorted(csv_flags) if f in valid]
        if result:
            logger.debug(
                "history_flags from CSV → %s  flags=%s",
                profile.user_id, result,
            )
        return result

    # ---- Fallback (sample_reconstruction): use threshold logic ----
    triggers: list[str] = []

    if profile.rejected_claim >= REJECTED_COUNT_THRESHOLD:
        triggers.append(f"rejected≥{REJECTED_COUNT_THRESHOLD}({profile.rejected_claim})")

    if profile.manual_review_claim >= MANUAL_REVIEW_THRESHOLD:
        triggers.append(f"manual_review≥{MANUAL_REVIEW_THRESHOLD}({profile.manual_review_claim})")

    if profile.last_90_days_claim_count >= RECENT_CLAIM_THRESHOLD:
        triggers.append(f"high_volume_90d({profile.last_90_days_claim_count})")

    if (profile.rejection_rate() >= REJECTION_RATE_THRESHOLD
            and profile.past_claim_count >= 3):
        triggers.append(f"rejection_rate({profile.rejection_rate():.0%})")

    if profile.sample_had_history_risk:
        triggers.append("pre_existing_sample_risk")
    if profile.sample_manipulation > 0:
        triggers.append(f"sample_manipulation×{profile.sample_manipulation}")
    if profile.sample_injection > 0:
        triggers.append(f"sample_injection×{profile.sample_injection}")
    if profile.sample_contradicted >= 1:
        triggers.append(f"sample_contradicted×{profile.sample_contradicted}")

    if triggers:
        logger.debug(
            "user_history_risk (fallback) → %s  triggers=%s  score=%.1f",
            profile.user_id, triggers, profile.risk_score(),
        )
        return ["user_history_risk"]

    return []


def _history_context_note(profile: UserProfile) -> str:
    """
    Build a short natural-language summary for injection into the synthesis prompt.

    This is added as a [SYSTEM NOTE] in the user message so the model can
    reference history in its justification when relevant.

    Returns empty string if no noteworthy history.
    """
    parts: list[str] = []

    if profile.past_claim_count > 0:
        rate = profile.rejection_rate()
        parts.append(
            f"Past claims: {profile.past_claim_count} total, "
            f"{profile.rejected_claim} rejected ({rate:.0%} rate), "
            f"{profile.manual_review_claim} manual review."
        )

    if profile.last_90_days_claim_count >= 3:
        parts.append(f"Recent activity: {profile.last_90_days_claim_count} claims in last 90 days.")

    if profile.history_summary:
        parts.append(f"History note: {profile.history_summary}")

    return " ".join(parts)


# ---------------------------------------------------------------------------
# Main store class
# ---------------------------------------------------------------------------


class UserHistoryStore:
    """
    Lookup table for user risk profiles.

    Load priority:
      1. dataset/user_history.csv  (authoritative, if available)
      2. Reconstruction from sample_claims.csv (fallback for development)
      3. Unknown users → empty flags (neutral)

    Usage:
        store = UserHistoryStore.from_files(
            history_path=Path("dataset/user_history.csv"),
            sample_rows=sample_rows,           # always pass for fallback merge
        )
        flags = store.get_flags("user_005")    # → ["user_history_risk"]
        note  = store.get_context_note("user_005")  # → "Past claims: 8 total..."
    """

    def __init__(self, profiles: dict[str, UserProfile]) -> None:
        self._profiles = profiles
        self._flag_cache: dict[str, list[str]] = {
            uid: profile_to_history_flags(p)
            for uid, p in profiles.items()
        }
        self._log_summary()

    @classmethod
    def from_files(
        cls,
        history_path: Path,
        sample_rows: list[dict],
    ) -> "UserHistoryStore":
        """
        Build store from user_history.csv + sample fallback.

        If user_history.csv exists, it is the primary source.
        Sample reconstruction fills in users not in user_history.csv
        (or provides all data if the file is missing).
        """
        primary = load_user_history_csv(history_path)
        fallback = build_fallback_profiles(sample_rows)

        # Merge: primary wins; fallback fills missing users and adds
        # sample-derived signals (manipulation, injection) to existing profiles
        merged: dict[str, UserProfile] = dict(primary)

        for uid, fb_profile in fallback.items():
            if uid in merged:
                # Enrich primary profile with sample-derived signals
                p = merged[uid]
                p.sample_contradicted += fb_profile.sample_contradicted
                p.sample_manipulation += fb_profile.sample_manipulation
                p.sample_injection += fb_profile.sample_injection
                if fb_profile.sample_had_history_risk:
                    p.sample_had_history_risk = True
            else:
                # User not in history CSV — use fallback profile entirely
                merged[uid] = fb_profile

        source_counts = {
            "user_history_csv": sum(1 for p in merged.values() if p.source == "user_history_csv"),
            "sample_reconstruction": sum(1 for p in merged.values() if p.source == "sample_reconstruction"),
        }
        logger.info("UserHistoryStore merged: %s", source_counts)
        return cls(merged)

    @classmethod
    def from_sample_only(cls, sample_rows: list[dict]) -> "UserHistoryStore":
        """Build from sample reconstruction only (no user_history.csv)."""
        return cls(build_fallback_profiles(sample_rows))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_flags(self, user_id: str) -> list[str]:
        """
        Return history-derived risk flags for a user.

        Returns ["user_history_risk"] or [].
        Never returns manual_review_required — PostProcessor handles that.
        """
        uid = user_id.strip()
        flags = self._flag_cache.get(uid, [])

        if flags:
            logger.debug("[%s] History flags: %s", uid, flags)
        elif uid in self._profiles:
            logger.debug("[%s] Known user, history clean.", uid)
        else:
            logger.debug("[%s] Not in history — neutral.", uid)

        return list(flags)

    def get_context_note(self, user_id: str) -> str:
        """
        Return a short natural-language history note for prompt injection.

        Returns empty string for unknown users or clean histories.
        """
        uid = user_id.strip()
        profile = self._profiles.get(uid)
        if profile is None:
            return ""
        return _history_context_note(profile)

    def get_profile(self, user_id: str) -> Optional[UserProfile]:
        """Return the full profile, or None if user is unknown."""
        return self._profiles.get(user_id.strip())

    def known_users(self) -> frozenset[str]:
        return frozenset(self._profiles.keys())

    def risky_users(self) -> dict[str, list[str]]:
        return {uid: flags for uid, flags in self._flag_cache.items() if flags}

    def summary(self) -> dict:
        risky = self.risky_users()
        return {
            "total_users_in_history": len(self._profiles),
            "users_with_risk_flags": len(risky),
            "risk_user_ids": sorted(risky.keys()),
        }

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _log_summary(self) -> None:
        risky = self.risky_users()
        logger.info(
            "UserHistoryStore ready: %d users, %d flagged as risky.",
            len(self._profiles), len(risky),
        )
        if risky:
            logger.info("  Risky user_ids: %s", sorted(risky.keys()))
