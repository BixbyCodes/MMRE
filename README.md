# Multi-Modal Evidence Review (MMRE)

Insurance damage claim verification using multi-modal AI — images, multi-turn conversation history, and user risk signals combined into a single structured verdict.

Built for [HackerRank Orchestrate — June 2026](https://www.hackerrank.com/).

---

## How it works

Each claim row goes through four stages:

```
Stage 0  Injection detection        regex, free
Stage 1  User history lookup        dict lookup, free
Stage 2  Combined vision + verdict  1 API call per row (images + synthesis together)
Stage 3  Deterministic rules        post-processing, free
```

The model receives all images for a claim in a single call and returns a structured JSON verdict. A rule-based post-processor enforces consistency constraints before writing the output row.

---

## Setup

```bash
pip install -r requirements.txt
```

Choose one of two free-tier backends:

**Option A — GitHub Models (GPT-4o-mini, 150 req/day)**
```bash
export GITHUB_TOKEN=your_github_personal_access_token
```

**Option B — Google AI Studio (Gemini 2.5 Flash, 20 req/day)**
```bash
export GOOGLE_API_KEY=your_google_ai_studio_key
```

The pipeline auto-detects which key is set. `GITHUB_TOKEN` takes priority.

---

## Run

```bash
# Run on test set (produces dataset/output.csv)
python3 run.py --verbose

# Run on sample set (for local evaluation)
python3 run.py \
  --input dataset/sample_claims.csv \
  --output dataset/sample_output.csv \
  --images-root dataset/ \
  --verbose

# Resume after hitting quota mid-run
python3 run.py --resume --verbose

# Dry run — see what would be processed without API calls
python3 run.py --dry-run --verbose
```

---

## Evaluate

```bash
python3 evaluate.py \
  --pred dataset/sample_output.csv \
  --gold dataset/sample_claims.csv
```

---

## Dataset layout

The pipeline expects this structure (from HackerRank):

```
dataset/
  claims.csv
  sample_claims.csv
  images/
    user_001/
      img1.jpg
      img2.jpg
    ...
```

Place `dataset/` at the repo root. It is excluded from git.

---

## Architecture

### Pipeline modules

| File | Purpose |
|---|---|
| `pipeline/combined_stage.py` | Combined image analysis + verdict in one API call |
| `pipeline/post_processor.py` | Deterministic rules enforced after model output |
| `pipeline/injection_detector.py` | Prompt injection detection (EN/HI/ES/ZH) |
| `pipeline/user_history.py` | Per-user risk flags from claim history |
| `pipeline/config.py` | Allowed vocabularies, output columns, constants |
| `pipeline/cost_tracker.py` | Token and cost tracking |
| `run.py` | CLI entry point |
| `evaluate.py` | Weighted scoring against ground truth |
| `evaluation/metrics.py` | Jaccard similarity, per-field scoring |

### Output (14 fields)

| Field | Description |
|---|---|
| `claim_status` | `supported` / `contradicted` / `not_enough_information` |
| `issue_type` | Type of damage observed (`dent`, `crack`, `water_damage`, …) |
| `severity` | `low` / `medium` / `high` / `none` / `unknown` |
| `risk_flags` | Signals like `non_original_image`, `claim_mismatch`, `user_history_risk` |
| `evidence_standard_met` | Whether the images are sufficient to assess the claim |
| `object_part` | Which part of the claimed object is relevant |
| `valid_image` | Whether the images are original and unmanipulated |
| `supporting_image_ids` | Which images support the verdict |
| `claim_status_justification` | Free-text rationale |
| `evidence_standard_met_reason` | Free-text evidence quality note |

### Post-processing rules

| Rule | Trigger | Effect |
|---|---|---|
| R1 | `claim_status = not_enough_information` | Forces `severity=unknown`, `issue_type=unknown`, `supporting_image_ids=none`, `evidence_standard_met=false` |
| R2 | `claim_status ∈ {supported, contradicted}` | Forces `evidence_standard_met=true`, `severity ≠ unknown` |
| R3 | `severity = none` | Only valid when `contradicted` + `issue_type=none` |
| R4 | `manual_review_required` | Never the sole risk flag |
| R5 | `valid_image = false` | Triggered by `possible_manipulation`, `non_original_image`, or `(cropped_or_obstructed AND damage_not_visible)` |
| R10 | `contradicted` + no visible damage | Forces `issue_type=none` |

### Evaluation weights

| Field | Weight |
|---|---|
| `claim_status` | 0.30 |
| `risk_flags` | 0.20 |
| `issue_type` | 0.15 |
| `severity` | 0.10 |
| `object_part` | 0.08 |
| `evidence_standard_met` | 0.06 |
| `valid_image` | 0.06 |
| `supporting_image_ids` | 0.05 |

Multi-label fields (`risk_flags`, `supporting_image_ids`) use Jaccard similarity.

---

## CLI reference

```
--input PATH          Input claims CSV  (default: dataset/claims.csv)
--output PATH         Output CSV        (default: dataset/output.csv)
--sample PATH         Labeled sample CSV for few-shot context
--user-history PATH   user_history.csv path
--images-root PATH    Root dir for resolving image paths
--model NAME          Model ID          (auto-selected from env)
--resume              Skip rows already in output — safe for quota recovery
--dry-run             Log plan without making API calls
--verbose, -v         Enable DEBUG logging
```
