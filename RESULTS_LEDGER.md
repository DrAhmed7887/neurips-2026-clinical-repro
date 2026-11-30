# RESULTS_LEDGER.md: the single source for every public number

**Rule:** every number in a Space, README, public post, or manuscript links to a verified row here. No row = no public number. Rows change only through logged updates with full commit and environment provenance.

**State on 30 Nov 2026: zero runs, zero measured numbers.** Every row is `NOT RUN`. The papers' own published targets live in [docs/CONTRACTS.md](docs/CONTRACTS.md) and are **not** measured results.

Status values: `NOT RUN` → `measured` → `fresh-clone verified`. Scope labels: `Exact reproduction`, `Partial reproduction`, `Replication`, `Extension`, `Did not reproduce` (definitions in `docs/CONTRACTS.md`).

Contract version = the git SHA of the commit that froze `docs/CONTRACTS.md`. It is `TBD` until that commit exists (Gate 0).

| Claim ID | Contract | Metric | Our value | CI | Contract version | Run ID | Git SHA | `environment.json` | Log | HF artifact | Status | Scope label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C1-MedQA | C1 | MedGemma 4B vs Gemma 3 4B accuracy gap, MedQA (3 rollouts) | — | — | TBD | — | — | — | — | — | NOT RUN | TBD |
| C1-MedMCQA | C1 | Same, MedMCQA | — | — | TBD | — | — | — | — | — | NOT RUN | TBD |
| C1-PubMedQA | C1 | Same, PubMedQA | — | — | TBD | — | — | — | — | — | NOT RUN | TBD |
| C2-8B | C2 | FPR@90%TPR and AUROC, MindGuard-8B vs Qwen3Guard-Gen-8B (strict), 1,134 turns | — | conversation-clustered bootstrap | TBD | — | — | — | — | — | NOT RUN | TBD |
| C2-4B | C2 | Same, MindGuard-4B vs Qwen3Guard-Gen-4B (strict) | — | conversation-clustered bootstrap | TBD | — | — | — | — | — | NOT RUN | TBD |
| C3-E1 | C3 | Completion (Hard), autonomous chain, 3,084 cases | — | patient-clustered bootstrap | TBD | — | — | — | — | — | NOT RUN | TBD |
| C3-Depth | C3 | Mean reasoning depth (0–4), 3,084 cases | — | patient-clustered bootstrap | TBD | — | — | — | — | — | NOT RUN | TBD |
| C3-IDA | C3 | Diagnosis accuracy, no reasoning (`idq_accuracy`) | — | patient-clustered bootstrap | TBD | — | — | — | — | — | NOT RUN | TBD |
| C3-GT-RDA | C3 | Diagnosis accuracy with GT reasoning history (`gt_reasoning_based_diagnosis_accuracy`) | — | patient-clustered bootstrap | TBD | — | — | — | — | — | NOT RUN | TBD |
| C3-E2 | C3 | Step-1 accuracy + mean depth, real ECG vs blank / text-only (Tier 1: exploratory, 340-case subset) | — | patient-clustered paired | TBD | — | — | — | — | — | NOT RUN | Extension |
| C4-r | C4 | Dataset-mean Pearson r, uncertainty vs voxel error, Abdomen CT, 4 GT types (translation perturbation) | — | case-level | TBD | — | — | — | — | — | NOT RUN | Replication |
| C4-AURC | C4 | AURC vs mean error, Abdomen CT settings | — | case-level | TBD | — | — | — | — | — | NOT RUN | Replication |

## Change log (contract edits after any result must be logged here, with the reason)

| Date | Row | Change | Reason | By |
|---|---|---|---|---|
| 2026-11-30 | all | Ledger created, all rows `NOT RUN` | Phase 0 | conductor |
