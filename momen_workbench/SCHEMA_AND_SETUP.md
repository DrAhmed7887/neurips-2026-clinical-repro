# Momen Workbench: Schema & Setup Guide (Paper 3 Clinical Audit)

> **Status: Ready — CSVs currently carry blank clinician adjudication fields (pending blinded human review) until scored post-review via score_blinded_audit.py.**

This directory defines the Momen data tables, CSV export/validation tooling, and post-review scoring scripts for the Paper 3 (`arXiv:2603.14326v2`) manual clinician audits:

1. **Blinded Grader Audit (`n = 100`, `seed = 42`):** adjudicates automatic heuristic grader decisions while hiding both model identity (`model`) and grader decision (`heuristic_verdict`).
2. **Physician Error Taxonomy (`n = 100`, `seed = 42`):** descriptive categorization of a stratified random sample of model errors across the 17 PTB-XL diagnoses using a pre-declared 6-category codebook.

> **Privacy & Blinding Rules**
> - `blinded_grader_audit_n100.csv` must NEVER contain `model`, `heuristic_verdict`, or `patient_id` columns.
> - `physician_error_taxonomy_n100.csv` must NEVER contain `patient_id` (or `mrn`, `dob`, `date_of_birth`, `ssn`).
> - `SEALED_grader_audit_key_n100.json` stays offline/local and is NEVER imported into Momen or committed to a public dataset.

---

## 1. Momen Database Table Schemas

### Table 1: `blinded_grader_audit`

| Column | Momen Type | Required | Constraints / Options | Notes |
|---|---|---|---|---|
| `audit_id` | `TEXT` | Yes | Unique key (`AUDIT-001`..`AUDIT-100`) | Joins to `SEALED_grader_audit_key_n100.json` post-review |
| `case_id` | `TEXT` | Yes | Benchmark sample ID | Traceability without model identity |
| `ecg_id` | `TEXT` | Yes | PTB-XL `ecg_id` | Links to waveform rendering |
| `diagnosis` | `TEXT` | Yes | PTB-XL diagnosis label | Reference context |
| `step_type` | `TEXT` | Yes | Reasoning step type | e.g., `criterion_selection`, `finding_identification`, `lead_grounding`, `wave_grounding`, `measurement_grounding`, `diagnostic_decision` |
| `question` | `TEXT` | Yes | Step prompt text | Shown to rater |
| `ground_truth` | `TEXT` | Yes | Reference answer | Shown to rater |
| `model_response` | `TEXT` | Yes | Raw model output | Shown to rater (zero model-name prefix) |
| `human_verdict` | `ENUM` | Yes (on review) | `correct`, `incorrect`, `ambiguous_unparsed` | Blank on import; filled in Momen |
| `human_notes` | `TEXT` | No | Free-text rationale | Optional |

### Table 2: `physician_error_taxonomy`

| Column | Momen Type | Required | Constraints / Options | Notes |
|---|---|---|---|---|
| `taxonomy_id` | `TEXT` | Yes | Unique key (`TAX-001`..`TAX-100`) | Stratified sample ID |
| `case_id` | `TEXT` | Yes | Benchmark sample ID | No `patient_id` allowed |
| `ecg_id` | `TEXT` | Yes | PTB-XL `ecg_id` | Links to waveform rendering |
| `diagnosis` | `TEXT` | Yes | One of 17 PTB-XL diagnoses | Stratified across diagnoses |
| `model` | `TEXT` | Yes | Model identifier | e.g., `Qwen3-VL-8B`, `ECG-R1-8B-RL`, `Autonomous` |
| `step_type` | `TEXT` | Yes | Reasoning step type | Step where error occurred |
| `question` | `TEXT` | Yes | Step prompt text | Shown to rater |
| `ground_truth` | `TEXT` | Yes | Reference answer | Shown to rater |
| `model_response` | `TEXT` | Yes | Raw model output | Shown to rater |
| `heuristic_verdict` | `TEXT` | Yes | Automatic grader label | e.g., `incorrect`, `unparsed` |
| `error_category` | `ENUM` | Yes (on review) | See 6 pre-declared codebook options below | Blank on import; filled in Momen |
| `clinical_severity` | `ENUM` | No | `minor`, `moderate`, `critical` | Optional descriptive tag |
| `clinical_notes` | `TEXT` | No | Free-text clinical note | Optional |

### Pre-Declared Codebook Enum Options (`error_category`)

1. `wrong-criterion-selected` — Model selects a diagnostic criterion that does not match the clinical question or target ECG pattern.
2. `missed-waveform-finding` — Model fails to detect or misidentifies a waveform morphology/rhythm finding present in the tracing.
3. `grounding-lead-error` — Model cites the wrong ECG lead(s) or fails to localize the finding to anatomically/electrophysiologically valid leads.
4. `premature-commit` — Model terminates the reasoning chain early before completing required intermediate verification steps.
5. `reasoning-ignored` — Model generates intermediate reasoning steps (or receives prior context) whose conclusion contradicts or is ignored by its final step.
6. `unparsed-format` — Output fails structural/formatting constraints so the automatic parser cannot extract a valid option or label.

---

## 2. Export, Import, and Post-Review Workflow

### Step A: Generate and Validate Import CSVs

```bash
python3 momen_workbench/export_momen_csvs.py \
  --inputs results/gate3/audits/step_records_qwen3vl_full.jsonl results/gate3/audits/step_records_ecgr1_full.jsonl \
  --output-dir results/gate3/momen_export \
  --sample-size 100 \
  --seed 42
```

This writes:
- `results/gate3/momen_export/blinded_grader_audit_n100.csv`
- `results/gate3/momen_export/physician_error_taxonomy_n100.csv`
- `results/gate3/momen_export/SEALED_grader_audit_key_n100.json` (keep local/sealed)

To validate existing CSVs before import:

```bash
python3 momen_workbench/export_momen_csvs.py \
  --validate-only \
  --audit-csv results/gate3/momen_export/blinded_grader_audit_n100.csv \
  --taxonomy-csv results/gate3/momen_export/physician_error_taxonomy_n100.csv
```

### Step B: Import into Momen

1. In your Momen project's **Data Model**, create `blinded_grader_audit` and `physician_error_taxonomy` with the exact column names and `ENUM` options above.
2. Use **Import CSV** on `blinded_grader_audit` with `blinded_grader_audit_n100.csv` (map headers 1:1). Confirm `model` and `heuristic_verdict` do not exist anywhere in the table.
3. Use **Import CSV** on `physician_error_taxonomy` with `physician_error_taxonomy_n100.csv` (map headers 1:1). Confirm `patient_id` does not exist anywhere in the table.
4. Build two Momen review pages (one per table) displaying `case_id`, `ecg_id`, `diagnosis`, `step_type`, `question`, `ground_truth`, `model_response`, and the enum dropdown + notes field, updating the row on submit.

### Step C: Export Reviewed CSV & Compute Agreement

1. In Momen **Data Model**, select **Export CSV** for `blinded_grader_audit` (save as e.g. `results/gate3/momen_export/reviewed_blinded_grader_audit_n100.csv`) and optionally for `physician_error_taxonomy`.
2. Run the scorer against the sealed key:

```bash
python3 momen_workbench/score_blinded_audit.py \
  --reviewed-csv results/gate3/momen_export/reviewed_blinded_grader_audit_n100.csv \
  --sealed-key results/gate3/momen_export/SEALED_grader_audit_key_n100.json \
  --taxonomy-csv results/gate3/momen_export/reviewed_physician_error_taxonomy_n100.csv \
  --output-json results/gate3/momen_export/blinded_audit_agreement.json
```

> **Reporting note:** The physician error taxonomy is **descriptive only** (single clinician rater limitation stated explicitly; if a second clinician scores a subset, report inter-rater Cohen's kappa).
