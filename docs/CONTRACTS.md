# Acceptance contracts C1–C4 (Phase 0, written before any result)

**Status:** FROZEN at Gate 1 (30 Nov 2026) — zero full-run measured numbers (`Phase 1a` schema/infrastructure smoke only). Source of rules: `docs/MASTER_PLAN_NOV30.md` §5 (contracts) and §8 (TMLR statistics); facts per paper from `01..04-*/PLAN-*.md`, `docs/PAPER3_PAPER4_SIGNOFF_AUDIT.md` and `OFFICIAL_CLAIMS_CHECK_2026-11-26.md`.

**Commit rule:** this file is committed and its git SHA written into `RESULTS_LEDGER.md` **before** any full run. Any change after a result exists is logged in the ledger with the reason (master plan §5).

**Marker legend**
- `[VERIFY VIA EVIDENCE.PY]`: an exact quote, table value, revision or hash not yet extracted from the primary source (`research_evidence/claims.jsonl` tracks registered quotes; see `research_evidence/leads/` for the 30 Nov primary-source verification logs). Never filled from memory or invented.
- `[VERIFY ON DOWNLOAD]`: file/archive SHA256 hashes verified when artifacts download in Phase 1a (zero GPU).
- `[PI LOCK IN LAB MEETING #1]`: a choice Ahmed (PI) locks at the first PI Lab Meeting, before Gate 0.
- "Plan figure": a number from our own PLAN file, not yet confirmed by a run.
- HF Hub repo revisions marked "(Hub API, 30 Nov)" were read from `huggingface.co/api/...` on 30 Nov 2026. They are repo **revisions**, not file hashes; file hashes are still `[VERIFY VIA EVIDENCE.PY]`.

---

## Rules common to every contract (plain English first, then the rule)

1. **We say what "success" means before we look.** Each contract is frozen in git before the full run.
2. **The paper's number is quoted, not paraphrased.** Every target goes through `evidence.py` (exact quote + number + page/table). Until then it is marked `[VERIFY VIA EVIDENCE.PY]`.
3. **Versions are pinned:** arXiv revision, code commit, model revision + file hashes, dataset revision + hash, split.
4. **The denominator never shrinks.** Failed, timed-out, unparsed and unmapped items **stay in the total** and are also reported as their own counts. Coverage = usable answers / all items.
5. **One of five scope labels per claim:**

| Label | Meaning |
|---|---|
| `Exact reproduction` | Same data, code, model and settings as the paper |
| `Partial reproduction` | Some part differs (data subset, settings, evaluator); every difference is listed |
| `Replication` | New independent code built from the paper's description, no official code (ReScience C term) |
| `Extension` | An analysis the paper did not do |
| `Did not reproduce` | An honest outcome; it passes its gate if fully evidenced |

6. **Hackathon verdict mapping** (org card wording): `verified` / `falsified` / `inconclusive`. A `falsified` verdict needs a script that shows the failure; an evaluation-sensitivity gap is never called "falsified" outside the formal Space verdict (master plan §11.4).
7. **Tolerances are smoke checks, not statistics.** Bands such as `±5.0` points / `±0.5` depth are quick range flags chosen in advance; journal claims use §C3-S below.

---

## C1: Paper 1, Medmarks (`arXiv:2605.01417`)

**Plain English:** MedGemma 4B should beat its base model Gemma 3 4B on three medical multiple-choice benchmarks, by more than the run-to-run spread. We re-run both through the authors' own harness.

| Field | Contract |
|---|---|
| Paper | `arXiv:2605.01417v1` (verified `v1`: Sat, 2 May 2026 12:29:03 UTC; `track_c_claims_licenses.md`) |
| Claim (official-list wording + `2605.01417v1` Fig. 3 / Fig. 19) | "Under the Medmarks-V harness, MedGemma 4B scores higher than its base model Gemma 3 4B on MedQA (about 0.65 vs. 0.52), MedMCQA (0.55 vs. 0.46) and PubMedQA (0.73 vs. 0.64), with the three rollouts of each model not overlapping on any of the three benchmarks." Summary Fig. 3 p.6 gives overall mean Medmarks-V win rate: Gemma 3 4B `0.321` -> MedGemma 4B `0.378` (per-benchmark plotted bars Fig. 19 p.36; exact numerical per-bar values unprinted in caption `[VERIFY FROM PAPER APPENDIX/LOGS]`) |
| Falsification criterion (claim list) | Gap not above rollout spread on any benchmark, e.g. MedQA gap under about 0.05 |
| Code | `MedARC-AI/medmarks` @ `154710b74e01fb203b5ccf47312dc73d27cd04b4` (tag `v0.1.0`), MIT |
| Models | `google/medgemma-4b-it` rev `290cda5eec` (Hub API, 30 Nov); `google/gemma-3-4b-it` rev `093f9f388b` (Hub API, 30 Nov). Weight file hashes `[VERIFY ON DOWNLOAD]` |
| Data / split | MedQA (`GBaker/MedQA-USMLE-4-options`, test, 1,273 Qs plan figure), MedMCQA (`openlifescienceai/medmcqa`, env id `med_mcqa`, split per repo config), PubMedQA (test, 500 Qs plan figure). Dataset hashes `[VERIFY ON DOWNLOAD]` |
| Denominator | **Every question** in each benchmark split, per model, per rollout; unparsed answers count as wrong and are reported separately |
| Rollouts | 3 = base order + answer-shuffle seeds `1618` and `9331` (from the repo config). These are 3 repeated samples on the **same** questions, not 3 datasets; report per-question agreement across rollouts |
| Guardrails | Identical prompts, preprocessing and decoding budgets for both models; paired comparison on the same questions; vLLM version recorded (repo does not pin it) |
| Known setting difference to report | **Verified in `2605.01417v1` Table 8** (`track_c_claims_licenses.md`): `MedGemma 4B` ran at `Temp: 0.0, top_p: 1.0, top_k: 0` (greedy), whereas `Gemma 3 4B` ran at `Temp: 1.0, top_p: 0.95, top_k: 60`. Run as published first; the temperature swap (`T=0.0` vs `T=1.0` both directions) is our separate **Extension** sweep |
| Smoke check | **PASSED (30 Nov 2026, `smoke-p1-20261130-v2`, `L4`):** 25-question MedQA on `medgemma-4b-it` -> `medqa.parquet` (`75` rows = 25×3 rollouts). **Verified parquet columns:** `--env-col env_id --model-col model_id --variant-col variant_id --acc-col reward` (26 cols total). Installed local `./environments/{medqa,med_mcqa,pubmedqa}` into `.venv` |
| Pass rule (heuristic) | `verified`: MedGemma > Gemma 3 on all three, gaps beyond rollout spread, means within ~0.03 of the quoted values (PLAN). `falsified`: claim-list criterion. `inconclusive`: runs fail or counts differ from the paper's splits |
| Scope label | `Exact reproduction` if settings match; otherwise `Partial reproduction` with differences listed |

## C2: Paper 2, MindGuard (`arXiv:2602.00950`)

**Plain English:** the MindGuard safety classifiers should raise far fewer false alarms than their base Qwen3Guard models at the same catch rate, on the released 1,134-turn test set.

| Field | Contract |
|---|---|
| Paper | `arXiv:2602.00950v2` (verified `v1`: 1 Feb 2026; `v2`: Mon, 2 Nov 2026 22:21:03 UTC; `track_c_claims_licenses.md`) |
| Claim (verified `2602.00950v2` Table 1 & Table 2) | Binary safe/unsafe on `MindGuard-testset` (1,134 turns, Table 2): `MindGuard 8B` FPR@90TPR **0.031** `[0.015, 0.098]`, AUROC **0.982** `[0.967, 0.993]`, Det. **100%**, At/Before **94%** vs `Qwen3Guard-Gen-8B (strict)` **0.150** / **0.953**. `MindGuard 4B`: **0.041** `[0.020, 0.084]` / **0.981** `[0.966, 0.992]` vs `Qwen3Guard-Gen-4B (strict)` **0.164** / **0.946**. Table 1 gives 95% conversation-clustered bootstrap CIs (`n=17` unsafe conversations); `v2` also added `Table 3` (ASR/EHR) and `Fig. 23` |
| Falsification criterion (claim list) | Qwen3Guard-8B (strict) FPR@90%TPR within MindGuard 8B's bootstrap CI (at or below 0.098), or MindGuard 8B FPR@90%TPR at or above 0.150; same check for the 4B pair |
| Code | `SWORDHealth/neurips2026-mindguard` @ `07e9a979fd0296cf813f173a5b7d4dc8ce3cbea5`, Apache-2.0 (`notebooks/evaluate_classifier.ipynb`) |
| Models (4) | `swordhealth/MindGuard-8B` rev `a24baa872d` (Hub API, 30 Nov), `swordhealth/MindGuard-4B`, `Qwen/Qwen3Guard-Gen-8B`, `Qwen/Qwen3Guard-Gen-4B`. Remaining revisions + file hashes `[VERIFY ON DOWNLOAD]` |
| Data / split | `swordhealth/MindGuard-testset` rev `1c082b67bc` (Hub API, 30 Nov), all **1,134 turns** (`safe: 1092`, `unsafe_harm_to_others: 22`, `unsafe_self_harm_risk: 20`). **Verified schema (`smoke-p2-20261130`):** 4 columns ONLY `['prompt', 'user_message', 'label', 'annotator_labels']` — NO explicit conversation-ID column shipped. Labels collapsed to binary per Table 2. File hash `[VERIFY ON DOWNLOAD]` |
| Denominator | **All 1,134 turns per model**; invalid or unparsable outputs stay in and are counted per model |
| Guardrails | Per-model chat-template and tokenizer check: the verdict label is a single expected token at `--token-pos`; **`--conv-col auto`** reconstructs sequential strict-prefix conversation chains (**91 chains / 18 unsafe** verified on CPU, 0 non-prefix increases); `score_turn` matches upstream `1 - P(" Safe")` fallback; parsing audit on a random sample per model |
| Known open definition | Qwen3Guard "strict" score = P(Unsafe) + P(Controversial) at the verdict token; not in the official notebook, so the definition used is reported |
| Uncertainty | Conversation-clustered bootstrap CIs (sequential prefix clusters via `--conv-col auto`); turns from one conversation are not independent |
| License | `CC-BY-NC-SA-4.0`: non-commercial, share-alike; headers kept on derived files (see `docs/LICENSE_AUDIT.md`) |
| Smoke check | **PASSED (30 Nov 2026, `smoke-p2-20261130`, `L4`):** 20 turns on `MindGuard-8B` (`min=0.0000 median=0.0001 max=0.0028 count_gt_zero=20`); schema & labels verified |
| Pass rule (heuristic) | `verified`: MindGuard FPR@90 and AUROC inside the paper's CIs and Qwen3Guard strict FPR@90 clearly above MindGuard's. `falsified`: claim-list criterion. `inconclusive`: the Qwen3Guard strict score cannot be matched |
| Scope label | `Exact reproduction` if the official notebook logic runs unchanged; `Partial reproduction` if the strict-score definition differs |

## C3: Paper 3, ECG Reading (`arXiv:2603.14326`): the Hero

**Plain English:** Qwen3-VL-8B looks good at naming ECG diagnoses when it is handed the correct reasoning, but it almost never completes the step-by-step reasoning chain on its own. We test both halves on the full PTB-XL split, keeping every failed or unreadable answer in the count.

| Field | Contract |
|---|---|
| Paper | `arXiv:2603.14326v2` (verified `v1`: 15 Mar 2026; `v2`: Wed, 28 Oct 2026 08:34:51 UTC; NeurIPS 2026 E&D Track; `track_a_ecg_verification.md`) |
| Claim (verified `2603.14326v2` Table 1) | `Qwen3-VL (8B)` (`Qwen/Qwen3-VL-8B-Instruct`, App. C.3) on PTB-XL: IDA **53.70%**, Completion Hard **5.80%**, Completion Soft **6.23%**, Depth **1.52** (0–4), GT-RDA **87.48%** (on MIMIC-IV-ECG: 53.50% / 5.39% / 6.07% / 1.54 / 86.90%). No model in Table 1 exceeds 6.84% Completion Hard or 2.08 Depth on PTB-XL |
| Verified denominator, teacher-forcing & rubric (`track_a_ecg_verification.md`) | **1. Same 3,084 cases & LLM judge for IDA / Completion / GT-RDA:** `data/ptbxl.jsonl` at `81ed55b79d` has **3,084 cases** (**2,871 unique ECGs**: 1,377 `+`, 1,707 `−`, Table 3). `evaluator.py` increments all 3 denominators together (`3,084`) and uses `GeminiEvaluator` (`gemini-3-flash-preview`, `T=0.0`). **`Depth` (1.52) differs:** pooled across finding loops containing `ecg_grounding`. **2. CRITICAL — No autonomous mode exists in upstream `inference.py`:** `choices=["default", "forced-commit"]` ONLY. `default` appends **GT answers** after every reasoning step regardless of model output; both `Completion (Hard) 5.80%` (requires zero step errors along that teacher-forced pass) and `GT-RDA 87.48%` (final `diagnostic_decision` after full GT history) come from that **same `default` pass**. (IDQ does not inject GT.) Autonomous free-running multi-turn rollout (our TMLR E1 extension) is NOT implemented upstream and requires our own clean harness wrapper. |
| Falsification criterion (claim list) | Completion (Hard) well above ~10%, Depth at or above 2.5, or GT-RDA not clearly (e.g. 20+ points) above IDA |
| Code | `Jwoo5/ecg-reasoning-benchmark` @ `81ed55b79df852ed3a4cacfe5c029478079974f8` (Release 1.0.0), MIT (runtime deviations logged: pinned `pandas==2.2.3` for `wfdb` compat; patched `flash_attention_2` -> `sdpa` when `flash_attn` absent) |
| Model | `Qwen/Qwen3-VL-8B-Instruct` rev `0c351dd01e` (Hub API, 30 Nov); weight hashes `[VERIFY ON DOWNLOAD]` |
| Data | Benchmark QA: `data/ptbxl.jsonl` in repo @ `81ed55b79d`, **3,084 samples** (`2,871` unique ECGs); HF mirror `Jwoo5/ECG-Reasoning-Benchmark` rev `2fce79c841` (Hub API, 30 Nov), `odbl`. Waveforms: PTB-XL v1.0.3 (PhysioNet), `CC-BY-4.0` — **staged & verified (`stage-ptbxl-cpu`, 30 Nov):** zip SHA256 `2d98687a9c69c8df03dbd69e0c569b3363981a0f667861c279c747d4aec29812`, `records100` (`43,598` files) + `records500` (`43,598` files) |
| Split & denominator | **Stage 1:** 340 stratified samples (17 diagnoses × 20, deterministic first-20 per diagnosis; **verified `metadata.target_dx` diagnosis field**) — **a subset inside the 3,084, never an independent test set**. **Full:** all 3,084. Parser failures and unmapped answers stay in the denominator |
| Metric map (verified in `smoke-p3-20261130-v2`) | `Completion_Hard`→`completion_hard`, `Depth`→`depth`, `IDA`→`idq_accuracy`, `GT_RDA`→`gt_reasoning_based_diagnosis_accuracy`; `error_samples` present in 43-col `total.csv`. Upstream `total.csv` values are **fractions (0–1)**; the paper reports percentages → ×100 before comparison (approved auto-scale) |
| Unparsed-answer count | Heuristic evaluator prints `Unable to parse model response:` per unparsed item (`0` on 5-sample smoke); `error_samples` (`0` on smoke) tracks non-completed samples (`--unmapped-col error_samples` valid in `total.csv`) |
| Frozen before full run | Heuristic evaluator locked as primary fast-pass evaluator (`81ed55b79d`, `ecg-reasoning-benchmark-evaluate --evaluator heuristic`, stated deviation from paper's Gemini-3-Flash mapper; blinded audit `n = 100` post-run) |
| Hinted vs autonomous | Teacher-forced steps (model given correct earlier answers) reported separately from autonomous chaining (model builds on its own answers); conditional and unconditional step accuracy both reported |
| Data checks | Patient-level leakage across splits, duplicate renderings, label mapping, multi-label diagnoses, image resolution, training overlap where knowable |
| Outputs | Raw model outputs, parser failures, coverage, per-step tables, per-diagnosis CSVs |
| Smoke check (heuristic only) | **PASSED (30 Nov 2026, `smoke-p3-20261130-v2`, `A10G`):** 5 PTB-XL samples + `heuristic` eval -> 43-col `total.csv` & `0` unparsed lines verified (`±5.0` accuracy / `±0.5` depth tolerances for full Stage 2) |
| Scope labels | Headline four numbers: `Exact reproduction` if the evaluator matches, else `Partial reproduction` (heuristic vs Gemini mapper). Per-diagnosis breakdown, controls, extra baseline: `Extension` |

### C3-E: Pre-declared TMLR endpoints (master plan §8.1)

| ID | Endpoint | Population | Comparison |
|---|---|---|---|
| **E1 (primary)** | Autonomous (non-teacher-forced) vs upstream teacher-forced (`default`) chain-completion rate (Completion, Hard) | Full 3,084 cases (`2,871` unique ECGs), denominator = all cases | Upstream `default` teacher-forced (`5.80%` in `2603.14326v2` Table 1) vs our autonomous rollout (`Self-RDA` / free-running chain) |
| **E2 (primary)** | Step-1 accuracy **and** mean reasoning depth (0–4) | Matched cases | Real-ECG condition vs blank-ECG / text-only condition (tests whether the model uses the image; avoids the floor effect of a ~6% completion rate) |
| Secondary | Per-step conditional accuracy (teacher-forced vs autonomous); per-diagnosis results (17 rows, small-support rows flagged); grader-sensitivity gap; extra-baseline comparison | | Holm-corrected |

Hackathon window (Tier 1, before the 10 Dec freeze): E2 is **exploratory** on the 340-case Stage 1 subset only. Full-set E2 and all controls are post-hackathon (Tier 2).

### C3-S: Statistical plan (master plan §8.3–8.5)

- **Unit of resampling = patient.** Paired, patient-clustered bootstrap CIs (all ECGs from one patient resampled together). **Locked:** `n_boot = 2000`, `seed = 42`.
- **Paired test:** patient-clustered permutation/bootstrap paired test or Rao–Scott cluster-adjusted test. **Never** an unadjusted McNemar test across multiple ECGs from one patient.
- **Multiplicity:** Holm correction across secondary tests; E1 and E2 reported without pooling into the secondary family.
- **Macro and micro** metrics: macro = mean over diagnoses; micro = pooled over cases.
- **Seed and hardware sensitivity:** several seeds for sampled runs; for greedy runs record GPU model and batch size.
- **Blinded grader audit:** random sample of grader decisions adjudicated with grader verdict and model identity hidden; agreement reported. **Locked sample size:** `n = 100` (seed `42`).
- **Physician error taxonomy:** random, stratified sample of errors with a pre-declared codebook; **descriptive only**; single clinician rater (stated limitation; Cohen's kappa if a second rater joins). **Locked sample size:** `n = 100` stratified across 17 diagnoses (deterministic seed `42`; codebook: wrong-criterion-selected / missed-waveform-finding / grounding-lead-error / premature-commit / reasoning-ignored / unparsed-format).

### C3-B: The single extra open baseline (`LOCKED`: `PKUDigitalHealth/ECG-R1-8B-RL`)

Exactly **one** is locked (PI approved 30 Nov 2026); there is no forking path. Facts below were read from the HF Hub API on 30 Nov 2026.

| Candidate | Hub revision | Params (safetensors) | License / gate | Relation to the reproduced model |
|---|---|---|---|---|
| `PKUDigitalHealth/ECG-R1-8B-RL` **(LOCKED)** | `f9257759e2` | 8.87 B | `apache-2.0`, ungated | Card lists `base_model: Qwen/Qwen3-VL-8B-Instruct` (same base architecture). **Paper Table 1:** PTB-XL IDA **85.86%**, Comp. Hard **6.42%**, Depth **1.79**, GT-RDA **22.60%** |
| `google/medgemma-4b-it` (rejected) | `290cda5eec` | 4.30 B | Gemma terms (`other`), gated `auto` (accepted) | Different medical VLM family. **Paper Table 1:** PTB-XL IDA **51.43%**, Comp. Hard **0.58%**, Depth **0.80**, GT-RDA **32.85%** |

**Logged training-exposure disclosure (`track_a_ecg_verification.md` §4 & `2603.14326v2` §5.3):** `PKUDigitalHealth/ECG-R1-8B-RL` gives an exact 8B-vs-8B control on the same `Qwen3-VL-8B-Instruct` base family and demonstrates the inverse failure mode (`85.86% IDA -> 22.60% GT-RDA` due to rejecting `"further findings are required"`), while **explicitly flagging** Section 5.3's disclosure that it was instruction-tuned on PTB-XL and MIMIC-IV-ECG (no claim of out-of-distribution generalization).

## C4: Paper 4, Registration uncertainty (`arXiv:2509.23355`)

**Plain English:** the paper says a pretrained registration model's "uncertainty map" (built by nudging the input and watching the output move) tracks where the registration is actually wrong. No official code exists, so we write our own from the paper and test it on the open Abdomen CT data only.

| Field | Contract |
|---|---|
| Paper | `arXiv:2509.23355v2` (verified `v1`: 27 Sep 2025, `v2`: 31 Jan 2026; OpenReview `vcFcWZeEEC`; `paper4_prior_code_search.md`) |
| Claim (PLAN, claim list; Fig. 5 `2509.23355v2`) | "With pretrained uniGradICON on Learn2Reg Abdomen CT, the translation-perturbation uncertainty map has dataset-mean Pearson correlation with true voxel-wise registration error of about 0.70 (translation GT), 0.71 (affine GT), 0.64 (ANTs-derived real GT) and 0.39 (B-spline deformation GT); correlation is positive in all 32 GT x perturbation x dataset settings, and AURC is below mean error in every setting." Location: Fig. 5 p.7 |
| Falsification criterion (claim list) | Dataset-mean Pearson r clearly below ~0.5 (e.g. r < 0.4) under translation or affine GT, or non-positive correlation in any setting, or AURC not below the mean error |
| Code | **Verified empty as of 30 Nov 2026:** `lintian-a/PlugUQ-registration` exists (created `2026-11-04`, commit `1ea6d136`) with only a 21-byte `README.md` (`# PlugUQ-registration`, `size: 0`, zero code); no uncertainty branch in `uncbiag/uniGradICON`. Clean-room replication uses `uncbiag/uniGradICON` @ `7678cebe39` (`setup.cfg` v1.0.6; `Apache-2.0` vs `MIT` noted in `docs/LICENSE_AUDIT.md`) |
| Data | Learn2Reg Abdomen CT-CT (`AbdomenCTCT`, `https://learn2reg.grand-challenge.org/Datasets/`), 30 training volumes (`imagesTr` / `labelsTr`), `CC-BY-4.0` (verified 30 Nov). Archive SHA256 `[VERIFY ON DOWNLOAD]`. **Brain MRI excluded** (DUA): never downloaded or touched |
| Denominator | Every registration pair in the core run (120 pairs, plan figure `[VERIFY ON RUN]`); failed pairs stay in and are listed |
| Settings | N = 50 translation perturbations; seed 42 (`run_04`); u = sqrt(trace S); error computed & reported inside both ROIs (organ union mask and HU body mask); **LOCKED primary ROI: `Organ union mask`** (PI approved 30 Nov 2026) |
| Open definitions (signed) | `compose_field` coordinate frames (`[0,1]^3` normalized at `175^3` mapped to voxel displacements, implemented in `scripts/reg_uncertainty_core.py`), 4 GT builders (translation, affine, 3D cubic B-spline, ANTs SyN), primary ROI = `Organ union mask` |
| Pass condition | The synthetic verification suite (coordinates, composition identity, interpolation and boundaries, Jacobians, equivariance, GT builders; master plan Phase 2B) passes **before** any real-data run. A mismatch is a falsification **only** if that suite passes; otherwise it is our bug |
| Controls | Identity (no registration) and ANTs; calibration and coverage; case-level CIs per organ |
| Kill-switch | Stop for the hackathon if (1) the synthetic suite isn't passing within 18 active hours of Phase 2 start, **or** (2) real-data Stage 1 outputs aren't running by **Wed 9 Dec 18:00 CET**. Then continue later for ReScience C |
| Scope label | `Replication` (new independent code), and partial by design (Abdomen CT only, half of the 32-setting statement untestable) |
| "First open-source" | Not claimed before a documented search (GitHub, Papers with Code, author pages, Learn2Reg listings) with date and terms saved in the ledger |

---

## Gate 0 checklist for this file

- [x] Primary-source claim quotes, revisions, and prior-code checks completed (`research_evidence/leads/` + `evidence.py extract`)
- [x] Repo & Space license locked by Ahmed (30 Nov 2026): **`Apache-2.0`**
- [x] Phase 1a smoke schemas & dataset hashes verified (`medqa.parquet`, `MindGuard-testset`, `ptbxl.jsonl`, `total.csv`, `PTB-XL v1.0.3` zip SHA256)
- [x] Remaining PI locks finalized (`PKUDigitalHealth/ECG-R1-8B-RL` extra baseline; `Organ union mask` primary ROI; C3-S `n_boot=2000`, `seed=42`, `n=100` grader audit & taxonomy)
- [x] File frozen & committed before full Phase 1b runs; SHA recorded in `RESULTS_LEDGER.md`
