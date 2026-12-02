# Independent clean-room audit: C3-E1, C3-E2 (Paper 3) and C4-r / C4-AURC (Paper 4)

- **Auditor:** Lor (independent session). **Date:** 2 Dec 2026 (CET). **Repo HEAD:** `b547fdd`, working tree clean before this audit.
- **Scope asked:** statistical scripts and saved outputs for `C3-E1`, `C3-E2`, `C4-r`; every number in `RESULTS_LEDGER.md` against the JSON/CSV on disk; edge cases and reporting gaps.
- **Constraints kept:** no Modal or cloud job was started; `RESULTS_LEDGER.md` was not edited; nothing in the repo was changed except this file and the companion scripts in `results/gate3/lor_independent_audit_scripts/`.
- **Independence:** all recomputation uses my own code on the per-case / per-pair files. I read the two earlier audits in `results/gate3/mistral_data_grill*.md` only after my analysis was finished, and only by heading and keyword; none of the findings H1–H3 or M1–M8 below appears there.

---

## 1. Bottom line

1. **The numbers are right.** Every value in the ledger reproduces from the files on disk: 0 mismatches. The four in-scope rows were recomputed from per-case and per-pair data with an independent implementation of the bootstrap and the permutation test; the other 13 rows were traced to their summary files (116 value checks, 0 failures; C1 and C1-TempSwap also recomputed from the 36 parquet files).
2. **Two provenance fields are wrong.** `C3-E1` and `C3-E2` list git SHA `7f61fc0`; both runs record `b4bb260` in every shard and in the driver. The code path is the same (the only diff between the two commits adds `modal_runners/extract_ecg_existing_cpu.py`).
3. **Three findings change how the numbers should be read** (not the numbers themselves):
   - **H1 (C3-E2):** the blank-ECG `IDA 8.24%` and the `-45.29 pp` drop are an artifact of the label mix of the Stage 1 subset, which is 312 positive and 28 negative cases. With a blank image the model was scored "No" on all 340 cases. On the full label mix the same behaviour would score 55.35%, above the real-ECG IDA of 54.64%.
   - **H2 (C3-E1):** the pre-declared primary endpoint (Completion Hard, autonomous vs teacher-forced) cannot differ by construction, and its one discordant case lies inside run-to-run noise. The `-21.56 pp` contrast that carries the result was added after the data were seen, and the "free-running, zero GT" wording overstates the design: the question sequence is still scripted from the ground-truth path.
   - **H3 (C4-r):** the 40 "pairs" are 24 unique fixed volumes for the three synthetic GT types (the moving volume is not used), so the case-level CI assumes independence that is not there. The verdict survives on the point estimates and against the ~0.5 threshold; against the literal `r < 0.4` example it is not CI-robust for translation.
4. **What I could not verify:** raw model outputs for the autonomous and blank-ECG runs are not on disk, so parsing, the content of the prompt history and the blank image itself are checked only through code and summary counts (section 7).

---

## 2. Findings, ranked

Each finding states what I observed, then what I infer. "Hypothesis" marks anything not tested.

### High

**H1. C3-E2: blank-ECG IDA is the share of negative cases in the subset, not a measure of image use.**
- Observed: the Stage 1 subset is "first 20 per diagnosis in file order" (`scripts/run_03_ecg_reasoning.py::stage1_stratified_run`), and the upstream file lists positives first. I rebuilt the subset from the pinned `ptbxl.jsonl` and it equals the 340 ids on disk: **312 `dx_label=True`, 28 `False`** (17 in 2nd-degree and 11 in 3rd-degree AV block). The full set is 1,377 / 1,707.
- Observed: blank-ECG IDA is correct on exactly the 28 negatives and wrong on all 312 positives. The blank evaluation logged 0 unparsable lines, so every one of the 340 responses was scored as "No". The ledger's "hits only in 2nd-degree AV block (17/20) and 3rd-degree AV block (11/20)" is this label mix.
- Observed (real ECG, from the raw Stage 1 outputs on disk): sensitivity 156/312 = 50.0%, specificity 26/28.
- Consequence: `8.24%` and `-45.29 pp` depend on the subset composition. The interpretable statement is **sensitivity 50.0% → 0.0% (paired, patient-clustered difference 50.0 pp, 95% CI [44.4, 55.7], 289 clusters) and specificity 26/28 → 28/28**. On the full label mix an always-"No" responder scores 1,707/3,084 = **55.35%**, which is above the real-ECG IDA of 54.64%.
- Also: the reported CI for blank IDA, `[5.28%, 11.17%]`, bootstraps a design constant (28 of 340) and carries no information about the model.
- Caveat: the upstream heuristic maps any answer that starts or ends with "no" to "No" (`startswith("no")` also matches "Not ...", "No ECG is visible ..."). Whether the model answered a plain "No" or refused cannot be told without the raw outputs.
- The same label mix applies to every Stage 1 number: `C3-Stage1` IDA 53.53% is mostly a sensitivity.

**H2. C3-E1: the pre-declared endpoint is a null by construction; the reported effect is post hoc; the mode is not free-running.**
- Observed (code): autonomous mode is a one-line patch of upstream `inference.py::proceed_step` (`INFER_STEP_NEW`). It changes only which assistant turn is appended (the model's own answer instead of the GT answer). The question sequence is unchanged, and those questions come from the GT reasoning path (for example "In which segment can you observe a P wave that demonstrates the prolonged PR interval?" tells the model the finding is present). Loop counts are identical in both modes for every case (6,964 loops, 5,958 with grounding).
- Inference: until the first wrong step both modes show the model an equivalent history, so a chain completes in one mode if and only if it completes in the other, up to answer formatting and numerical noise. Completion Hard and Self-RDA cannot separate the modes. Data agree: Completion Hard 2×2 = 179 both, 1 teacher-forced only, 0 autonomous only; Self-RDA 7 discordant.
- Observed (noise floor): the IDQ prompt is byte-identical in both modes and decoding is greedy (`do_sample=False`), yet **IDA differs in 22 cases** (9 vs 13) and Step 1 in 9 cases between the two runs. The single Completion Hard discordant case (`id=1925`) is one of those 22, so its chain diverged at the mode-independent first turn. All 30 noisy cases have ids 1586–2762, which lies inside teacher-forced shards 5–8 (ids 1544–2775); the other six shards show no flip. Hypothesis: a hardware or environment difference in those shards; the first invocation of that run timed out and its shard environments are not in the cited log.
- Observed (ledger history): the contract (`C3-E`) pre-declares E1 as Completion Hard. `Final_Decision_OwnChain_vs_GT_RDA` was added on 1 Dec after the results (ledger change log), and `ecg_gate3_statistical_report.json` labels it `"co_primary"`.
- Consequence: report E1 as "pre-declared endpoint: no difference, uninformative by design (the ledger already says near-invariant)"; label the `-21.56 pp` contrast **post hoc / exploratory**; replace "autonomous free-running chain (zero GT in prompt history)" with "own-answer history, GT-scripted question sequence".

**H3. C4-r: effective sample size, and how robust "falsified" is.**
- Observed (code): for translation, affine and B-spline GT the moving image is `warp(fixed, phi_gt)`; volume `i` of the pair is never read. The 40 sampled pairs contain **24 unique fixed volumes** (multiplicities 4, 3×5, 2×3, 1×15); 6 of the 30 volumes are never a fixed image. Only the ANTs GT uses both volumes.
- Observed: `bootstrap_mean_ci` resamples the 40 rows as independent. Resampling fixed volumes instead changes little for translation/organ (one-way ICC 0.13) but all intervals widen a little:

| Cell | Mean r | Ledger CI (40 rows) | CI clustered by fixed volume | Two-way volume bootstrap |
|---|---|---|---|---|
| translation / organ_union | 0.3656 | [0.3025, 0.4313] | [0.2948, 0.4372] | [0.2576, 0.4752] |
| affine / organ_union | 0.3282 | [0.2816, 0.3758] | [0.2797, 0.3737] | [0.2271, 0.4162] |
| bspline / organ_union | 0.2769 | [0.2383, 0.3179] | [0.2286, 0.3244] | [0.2079, 0.3518] |
| ANTs / organ_union | 0.4824 | [0.4279, 0.5344] | [0.4184, 0.5522] | [0.3778, 0.5863] |

  (Clustered and two-way: 20,000 draws, my seeds. The two-way version is the relevant one for ANTs and conservative for the synthetic types.)
- Consequence for the verdict: the script applies `mean r < 0.4` to the point estimate, and both translation and affine meet it. Every interval is below 0.5, so "clearly below ~0.5" holds under all variants. The translation interval crosses 0.4 under every variant, so the literal `r < 0.4` reading rests on affine alone once uncertainty is counted. 62.5% of pairs (translation) and 65% (affine) have r < 0.4.
- Observed: the verdict flips with the ROI, within the same pairs: body_hu minus organ_union = +0.365 [0.294, 0.432] (translation) and +0.370 [0.313, 0.425] (affine). The ledger discloses this. The repo does not record which ROI the paper used (`04-reg-uncertainty/PLAN-reg-uncertainty.md` lists ROI as a way our implementation may differ). Contract rule 6 says an evaluation-sensitivity gap is not called "falsified" outside the formal Space verdict; whether this case is one is a PI decision, not something the data settle.
- Hypothesis (untested, needs the voxel maps): inside organs the error is sub-voxel (mean 0.45–0.51 voxels, uncertainty about 0.12 voxels) with little spread, which lowers r by range restriction; the body ROI adds air, bowel gas and field-of-view edges where both are large.

### Medium

**M1. Depth (case-mean) includes 217 cases where Depth is undefined.** 217 of 3,084 cases have no grounding loop (`n_Depth = 0`); upstream excludes such loops from Depth, but `compute_gate3_ecg_stats.py::depth_aggregations` and the paired tests keep those cases with value 0.0. Over the 2,867 defined cases the case-mean is **1.553 (teacher-forced) and 1.558 (autonomous)**, not 1.444 and 1.448. This affects `C3-E1`, `C3-Depth` and `C3-ECGR1`. The paired conclusion is unchanged (+0.0045, CI [-0.012, 0.021], p = 0.58). Stage 1 has no such case, so `C3-E2` is unaffected.

**M2. C3-E1: the pooled `-21.56 pp` hides large heterogeneity.**
- By label: positives 97.68% → 55.48% (**-42.19 pp** [-45.15, -39.16], n = 1,377); negatives 79.14% → 74.22% (**-4.92 pp** [-6.96, -2.87], n = 1,707).
- By diagnosis: from -45.0 pp (lateral MI) to **+24.3 pp** [12.7, 36.0] in 3rd-degree AV block, where the own-chain decision is better than the GT-history decision. Teacher-forced GT-RDA is exactly 100% in 9 of 17 diagnoses and 54–65% in RVH, LVH and 3rd-degree AV block.
- The own-chain final decision is still above no-reasoning IDA: 65.86% vs 54.51% (+11.35 pp [9.50, 13.16]). This cannot be attributed to the model's reasoning, because the scripted questions leak the GT path (H2).

**M3. C3-E2: Step 1 is a text-only question, so its tie is a negative control, not evidence about image use.** Step 1 is `criterion_selection` ("which criterion should be evaluated to diagnose X?"); the answer does not depend on the ECG. Equal accuracy (319/340 both, 4 discordant cases, paired diff 0.00 pp [-1.48, 1.19]) is the expected result. The image-dependent steps tell the story, and they are on disk but not in the ledger (loop level, teacher-forced, Stage 1):

| Step | Real ECG | Blank ECG |
|---|---|---|
| criterion_selection | 695/803 = 86.6% | 694/803 = 86.4% |
| finding_identification | 556/803 = 69.2% | 333/803 = 41.5% |
| lead_grounding | 202/305 = 66.2% | 201/305 = 65.9% |
| wave_grounding | 164/648 = 25.3% | 161/648 = 24.8% |
| measurement_grounding | 76/315 = 24.1% | 64/315 = 20.3% |
| diagnostic_decision | 399/803 = 49.7% | 385/803 = 47.9% |

  The Depth gap comes almost entirely from finding identification; the three grounding steps are at the blank-image level even with the real ECG. No CIs: per-step per-case data for the blank run are not on disk. Also unreported: GT-RDA 98.24% → 96.18% without the ECG (paired drop 2.06 pp, 95% CI [0.59, 3.60], p = 0.014), which shows GT-RDA is driven by the text history.

**M4. Permutation p-values at the floor are printed as exact.** With `n_perm = 5000` the smallest possible p is 1/5001 = 0.0002. The three values reported as `p=0.0002` in the in-scope rows (E1 final decision, E2 IDA, E2 Depth) are floors, as are the `0.0002` entries of the secondary table, and should read `p < 0.0002` or `p ≤ 1/5001`. Cluster-level z scores for reference: E1 final decision z = -20.5, E2 IDA z = 11.5, E2 Depth z = 10.4.

**M5. C4: the ANTs GT is not reproducible and has an unflagged outlier.**
- The first 4 pairs were run twice (`stage1-p4-20261201` and `full-p4-20261201`, same seed). Synthetic GT rows agree to 8e-5 in r. ANTs rows differ by up to **0.137** (pair 27→16, organ_union: 0.443 vs 0.580; mean absolute difference 0.023). `ants.registration(..., random_seed=seed)` is called without pinning ITK threads. This run-to-run variation is not in the bootstrap CI.
- Pair 29→12 under ANTs GT: the organ ROI collapses to 9,064 voxels (median 284,632), mean error 52.6 voxels, r = 0.063, `status = ok`. Three pairs carry 61% of the ANTs organ mean error, so the ledger's `2.6479 vs 3.4031` is outlier-driven; medians are 0.954 vs 1.275. There is no quality gate on the ANTs GT (mask size, plausibility of the warp).

**M6. C4: contract items not delivered.** The contract lists controls "Identity (no registration) and ANTs; calibration and coverage; case-level CIs per organ". None of identity control, calibration/coverage or per-organ CIs exists in the script or outputs. The core run has 40 of the 120 planned pairs (disclosed as a scale reduction in `environment.json` and the ledger).

**M7. Provenance and fresh-clone verifiability.**
- Git SHA for `C3-E1` and `C3-E2`: ledger `7f61fc0`, recorded `b4bb260` (all 8 and all 6 shard environments, driver metadata, `summary_ecg_sharded.json`).
- The `environment.json` column for both rows points to `summary_ecg_sharded.json`, which holds no package list; the real environments are in `logs/ecg-sharded/20261201T142903Z_gpu-run.json` and `...135631Z_gpu-run.json`.
- `.gitignore` excludes `results/*` except five folders, and `results/gate3/*` except `stats/`. The evidence files named in the ledger for almost every row (`environment.json`, per-case JSON, `per_pair_metrics.csv`, `summary_reg_uncertainty.json`, several logs) exist only on this machine. A fresh clone has the point estimates (`results/0X-*/metrics.json`, `results/03-ecg-reasoning/workflow_summary.json`, `results/gate3/stats/`) but cannot recompute a CI, the C4 AURC row, or rerun `compute_gate3_ecg_stats.py`. The tracked copies I compared match the untracked sources. The next ledger status, `fresh-clone verified`, is not reachable for these rows as the repo stands.
- This report and its scripts fall under the same ignore rule and need `git add -f` to be committed.

**M8. C3-E2: the real-ECG arm is a different run from a different day and commit** (`stage1-p3-20261130`, `13a610d`, one A10G; blank run `b4bb260`, four A10 and two A10G shards). Against the full run on the same 340 ids the Stage 1 run differs in 2 IDA cases and 7 Depth values, with Step 1, Completion Hard and GT-RDA identical. The effect sizes dwarf this, but the ledger does not say which real arm was used or that a noise floor exists.

### Low

- **L1.** One pair (index 31, 5→10, translation, organ_union) has r = -0.002 and AURC 0.388 above mean error 0.380; its GT shift is the smallest in the run (1.8 voxels). The ledger gives the 0.975 AURC fraction but not that `frac_r_positive` is also 0.975. The dataset-level claims hold in all 8 cells.
- **L2.** Degenerate intervals: E1 Completion Hard difference `[-0.10, 0.00]` comes from one discordant case and can never include a positive value; blank Completion Hard 0/340 has bootstrap CI [0, 0] in the summary JSON, where an exact upper bound is 1.08%.
- **L3.** "Reproduced on body_hu" has no pre-registered tolerance: the run used `--tol-r` unset, so the script can only return `falsified` or `inconclusive`. Translation and affine intervals contain the paper values (0.70, 0.71); B-spline 0.479 [0.441, 0.516] and ANTs 0.692 [0.650, 0.733] exclude 0.39 and 0.64, both on the high side.
- **L4.** Context missing from the IDA rows: real-ECG IDA 54.64% is below the always-"No" baseline of 55.35% (sensitivity 48.73%, specificity 59.40%, balanced accuracy 54.07%).
- **L5.** `compute_secondary_family` applies Holm within each metric (5 metrics × 18 tests) and not across them; the contract says "Holm correction across secondary tests".
- **L6.** `C3-E2` gives single-arm CIs but not the paired-difference CIs that exist in the stats report: Step 1 0.00 [-1.48, 1.19], IDA 45.29 [39.77, 51.05], Depth (case-mean) 0.59 [0.50, 0.67]. Loop-pooled Depth has no paired test in the script; mine gives +0.381 [0.314, 0.448].
- **L7.** Outside the requested scope, seen while tracing: the C1 rollout triples in the ledger are not in a consistent variant order (MedQA MedGemma is base, 9331, 1618; Gemma is 1618, base, 9331), min–max ranges unaffected. `C3-StepEnv` compares against `random_agent` (0.2946) although `defer_until_final_agent` scores 0.4821 and `majority_option_agent` 0.3864 in the same replay; the cached Qwen replay has `completion_hard = 0.0` and 284 unmapped steps where the upstream evaluator gives 14/340 and 0 unparsed.
- **L8.** The log cited for the `C3-TF-*` rows covers only the resume invocation; 6 of 10 shards were refused as already complete and have no environment there.

---

## 3. Number verification: C3-E1 (`auto-p3-qwen3vl-20261201`)

Sources: `results/gate3/ecg-autonomous-full/{per_case_metrics.json,total.csv,17 per-dx CSVs,summary_ecg_sharded.json}`, `results/gate3/audits/per_case_qwen3vl_full.json`, `results/gate2/ecg-full/results/total.csv`.

Integrity: 3,084 records, 3,084 unique ids, same id set in both modes, 2,698 patients, 2,871 ECGs, no missing patient id, ids / `ecg_id` / diagnosis all equal to the pinned upstream file; per-case sums equal `total.csv`; the 17 per-diagnosis CSVs sum to `total.csv`; `error_samples = 0`, 0 unparsable lines.

| Ledger value | Recomputed | Match |
|---|---|---|
| Comp_Hard 5.80% (179/3,084), CI [4.96, 6.63] | 179/3,084 = 5.8042%, [4.9632, 6.6323] | yes |
| Self_RDA 15.47% (477/3,084), CI [14.20, 16.80] | 477/3,084 = 15.4669%, [14.1977, 16.7980] | yes |
| IDA 54.51% (1,681/3,084) | 1,681/3,084 = 54.5071% | yes |
| Final decision own chain 65.86% (2,031/3,084), CI [64.10, 67.61] | 2,031/3,084 = 65.8560%, [64.0973, 67.6120] | yes |
| TF GT_RDA 87.42% (2,696/3,084) | 2,696/3,084 = 87.4189% | yes |
| Depth loop-pooled 1.538 (5,958 loops); TF 1.537 | 9,165.5/5,958 = 1.53835; 9,159.7/5,958 = 1.53738 | yes |
| Depth case-mean 1.448; TF 1.444 | 1.44818; 1.44403 (see M1) | yes |
| Step1_Acc 92.44% | 2,851/3,084 = 92.4449% | yes |
| 2,698 clusters, n_boot 2000, seed 42 | 2,698; same settings | yes |
| Comp_Hard diff -0.03 pp [-0.10, 0.00], p = 1.00, 1 discordant (id 1925) | -0.0324 [-0.0982, 0.0000], p = 1.0000, 1 discordant, id 1925 | yes |
| Final decision diff -21.56 pp [-23.29, -19.78], p = 0.0002, 919 discordant | -21.5629 [-23.2915, -19.7771], p = 1/5001, 919 (792 TF only, 127 autonomous only), 842 clusters | yes |
| Depth (case-mean) diff +0.00 [-0.01, 0.02], p = 0.59 | +0.0042 [-0.0101, 0.0186], p = 0.5889 | yes |
| Git SHA `7f61fc0` | recorded `b4bb260` | **no** |

Robustness (different seed, 20,000 draws, and a cluster-robust analytic interval): all interval bounds agree with the ledger to within about 0.1 pp.

## 4. Number verification: C3-E2 (`blank-p3-stage1-20261201`)

Sources: `results/gate3/ecg-blank-stage1/*`, `results/gate3/audits/per_case_qwen3vl_stage1.json`, `results/phase1b/ecg-reasoning/stage1-p3-20261130/` (including the 340 raw real-ECG outputs).

Integrity: 340 records in each arm, same ids, 316 patients, 327 ECGs, ids equal to the first 20 per diagnosis of the pinned file; per-case sums equal `total.csv`; per-diagnosis CSVs sum to `total.csv`; `error_samples = 0`.

| Ledger value | Recomputed | Match |
|---|---|---|
| Step1_Acc blank 93.82% vs real 93.82%, diff 0.00, p = 1.00; per case 319/340 | 319/340 both; diff 0.0000, p = 1.0000; 4 discordant cases in 3 patients | yes |
| Step1_Acc CI [91.33, 96.23] | blank [91.3292, 96.2322] (real [91.0447, 96.3858]) | yes |
| IDA 8.24% vs 53.53%, -45.29 pp, p = 0.0002 | 28/340 vs 182/340; -45.2941, p = 1/5001; 158 discordant | yes |
| IDA CI [5.28, 11.17] | [5.2786, 11.1748] | yes |
| IDA hits only in 2nd-degree (17/20) and 3rd-degree AV block (11/20) | 17 and 11, all other diagnoses 0 | yes |
| Comp_Hard 0.00% | 0/340 | yes |
| Depth loop-pooled 1.230 vs 1.611, 677 loops; CI [1.17, 1.29] | 832.6/677 = 1.22984 vs 1,090.7/677 = 1.61108; [1.1728, 1.2907] | yes |
| Depth case-mean 1.164 vs 1.754, paired -0.59, p = 0.0002; CI [1.12, 1.21] | 1.16395 vs 1.75412; 0.5902 [0.5022, 0.6748]; p = 1/5001; blank [1.1182, 1.2129] | yes |
| GT_RDA 96.18% | 327/340 = 96.1765% | yes |
| Loop-level criterion selection 86.43% (694/803) | 694/803 = 86.4259% | yes |
| 316 clusters, n_boot 2000, n_perm 5000, seed 42 | same | yes |
| Git SHA `7f61fc0` | recorded `b4bb260` | **no** |

## 5. Number verification: C4-r and C4-AURC (`full-p4-20261201`)

Sources: `results/gate2/reg-uncertainty/full-p4-20261201/results/{per_pair_metrics.csv,summary_reg_uncertainty.json}`, `environment.json`, `run.log`, `logs/reg_uncertainty_unit_test.log`.

Integrity: 320 rows = 40 pairs × 4 GT types × 2 ROIs, all `status = ok`, no empty numeric cell; the pair list is reproducible from seed 42; the synthetic suite passed before the run (19 tests), which the contract requires before a mismatch counts; convention cosine 0.99952; recorded git SHA `3836d00` equals the ledger; `run_04_reg_uncertainty.py` and `reg_uncertainty_core.py` are unchanged between `3836d00` and HEAD; 0 of 40 ANTs GT fields fold (minimum Jacobian determinant 0.065).

| GT / ROI | Ledger mean r and CI | Recomputed | Ledger AURC vs mean error | Recomputed | Fraction AURC < mean |
|---|---|---|---|---|---|
| translation / organ_union | 0.3656 [0.3025, 0.4313] | 0.3656 [0.3025, 0.4313] | 0.4408 vs 0.5141 | 0.4408 vs 0.5141 | 0.975 |
| affine / organ_union | 0.3282 [0.2816, 0.3758] | 0.3282 [0.2816, 0.3758] | 0.4276 vs 0.4902 | 0.4276 vs 0.4902 | 1.0 |
| bspline / organ_union | 0.2769 [0.2383, 0.3179] | 0.2769 [0.2383, 0.3179] | 0.4067 vs 0.4515 | 0.4067 vs 0.4515 | 1.0 |
| ANTs / organ_union | 0.4824 [0.4279, 0.5344] | 0.4824 [0.4279, 0.5344] | 2.6479 vs 3.4031 | 2.6479 vs 3.4031 | 1.0 |
| translation / body_hu | 0.7307 [0.6923, 0.7656] | 0.7307 [0.6923, 0.7656] | 0.4668 vs 0.8294 | 0.4668 vs 0.8294 | 1.0 |
| affine / body_hu | 0.6978 [0.6564, 0.7339] | 0.6978 [0.6564, 0.7339] | 0.4469 vs 0.7724 | 0.4469 vs 0.7724 | 1.0 |
| bspline / body_hu | 0.4788 [0.4407, 0.5164] | 0.4788 [0.4407, 0.5164] | 0.3965 vs 0.5067 | 0.3965 vs 0.5067 | 1.0 |
| ANTs / body_hu | 0.6916 [0.6501, 0.7333] | 0.6916 [0.6501, 0.7333] | 2.2030 vs 3.9608 | 2.2030 vs 3.9608 | 1.0 |

All 8 means, 16 interval bounds, 16 AURC / error means and 8 fractions match to the printed digits; `n_failed = 0`. The verdict logic re-applied to the summary gives the same two reasons (translation 0.366 < 0.4, affine 0.328 < 0.4). Other per-pair statistics for the primary ROI: median r 0.350 / 0.340 / 0.248 / 0.482, range -0.002 to 0.854 for translation, Fisher-z means 0.392 / 0.338 / 0.283 / 0.501.

## 6. Other ledger rows (traced, not deeply audited)

| Row | Checked against | Result |
|---|---|---|
| C1-MedQA, C1-MedMCQA, C1-PubMedQA | `summary_medmarks.json`, and recomputed from 18 parquet files (35,736 rows, 1,273 / 4,183 / 500 questions per rollout, no missing reward) | all values match |
| C1-TempSwap | `summary_medmarks_tempswap.json`, recomputed from 18 parquet files; deltas recomputed against the C1 baseline | all values match |
| C2-8B, C2-4B | `summary_mindguard.json` only | all 24 values match; per-turn scores are not on disk, so the FPR, AUROC and CIs were not recomputed |
| C3-Stage1 | Stage 1 `total.csv`, per-case file | all values match |
| C3-TF-Comp, C3-Depth, C3-IDA, C3-GT-RDA | per-case file, `summary_ecg_sharded.json` | all values match (M1 applies to the case-mean) |
| C3-ECGR1 | per-case file, `summary_ecg_sharded.json` | all values match |
| C3-StepEnv | reran `environments/ecg_stepenv/baselines.py` locally on the cached trajectories (CPU, deterministic) | 0.5575, 93.8%, 0.5043, 0.2946, 0.386, 340 cases, 3,677 steps all match (see L7) |

Recorded git SHAs match the ledger for C1, C1-TempSwap, C2, C3-Stage1, the Gate 2 ECG rows and C4. They do not match for C3-E1 and C3-E2.

## 7. Script review

**`scripts/ecg_stats_clustered.py`: correct for what it claims.**
- Cluster bootstrap resamples patients and uses the ratio estimator (sum over count), so multi-ECG patients stay together (306 patients have more than one case, up to 7; 196 ECGs appear in more than one case).
- The permutation test flips signs per patient cluster and uses (1 + exceed) / (n_perm + 1), a valid p-value. With one discordant cluster it returns 1.0, which is the exact two-sided answer.
- Holm step-down is implemented correctly.
- Monte Carlo error at 2,000 draws is small here (checked against 20,000 draws and an analytic interval).

**`scripts/compute_gate3_ecg_stats.py`: reproducible, with the edge cases above.**
- Rerunning it on the files on disk reproduces `ecg_gate3_tables.md` byte for byte and the JSON up to 1e-15 in a few Depth means (floating-point summation order).
- Edge cases: undefined-Depth cases kept as zero (M1); p floor (M4); no paired test for loop-pooled Depth (L6); Holm per metric (L5); the fraction-to-percent rule (`max ≤ 1` means fraction) is safe on these files but would misfire on a subset whose percent values are all 0 or 1.
- Pairing is by case id and checks that patient ids agree; no duplicate ids exist, so the duplicate-suffix path is never used.

**`modal_runners/run_03_ecg_sharded_modal.py` (per-case extraction and single-arm CIs): consistent.** Each case is scored with a fresh upstream accumulator, so per-case values sum to `total.csv` (confirmed). Depth CIs weight each case by its loop count, which matches the upstream ratio; this is why Depth has 2,519 clusters and the other metrics 2,698.

**`scripts/run_04_reg_uncertainty.py` and `reg_uncertainty_core.py`: the algebra I checked is consistent.**
- Perturbation and un-perturbation (`moving(x+s)`, then `phi ∘ (id - s)`), error and masks are all in the moving frame; error is in voxels of the 175-lattice; r and AURC are scale-free, so the unit of `u` does not matter.
- Statistics issues: independence in the bootstrap (H3), ANTs determinism and no GT quality gate (M5), `verified` unreachable without `--tol-r` (L3), verdict applied to point estimates only (H3).
- GT magnitudes (translation ±0.05, affine ±0.05 / ±0.03, B-spline 5³ control points ±0.03) and the perturbation size (0.01, about 1.7 voxels) are our choices; the summary records them. The result is conditional on them.

## 8. Not verified

- **Raw model outputs for the autonomous and blank-ECG runs are not on disk** (only the Stage 1 real-ECG run has them). I could not inspect the autonomous prompt histories, the blank-run answers, `parsing_error` / `n_failed_steps` flags, or confirm that the white image was what the model received. These rest on the patch code and on the summary counts.
- The contract asks for conditional and unconditional per-step accuracy in both modes. Unconditional loop-level accuracy is in `total.csv`; conditional accuracy cannot be computed from the files on disk and is not in the ledger.
- C2 statistics (no per-turn scores on disk).
- The C4 voxel maps and volumes are not on disk, so the range-restriction hypothesis in H3 and any boundary effect in the body ROI are untested.
- Whether the paper's Fig. 5 used an organ, body or whole-image ROI.
- The cause of the 30 nondeterministic cases in H2.
- The "HF artifact" column: I did not open any remote artifact.

## 9. Suggested corrections (for the conductor; nothing was changed)

1. `C3-E1`, `C3-E2`: git SHA `b4bb260`; point the environment column to the `logs/ecg-sharded/*_gpu-run.json` files.
2. `C3-E2`: state the subset label mix (312 / 28); replace the IDA contrast by sensitivity 50.0% → 0.0% and specificity 26/28 → 28/28; drop the blank IDA CI; say Step 1 is a text-only negative control; add the per-step table and the GT-RDA contrast; give the paired-difference CIs.
3. `C3-E1`: call the mode "own-answer history with GT-scripted questions"; mark the final-decision contrast post hoc; report the noise floor (22 IDA and 9 Step 1 flips between runs with identical prompts); add the split by label and the per-diagnosis range.
4. All ECG rows: print floor p-values as `p < 0.0002`; report Depth (case-mean) over the 2,867 cases where it is defined, or say that 217 undefined cases count as 0.
5. `C4-r`: say "40 warps of 24 fixed volumes" for the synthetic GT types; add the volume-clustered CIs; state that the verdict uses point estimates, that all intervals are below 0.5 and that translation crosses 0.4; note the ANTs run-to-run variation and report ANTs AURC / error medians beside the means; list the contract controls not yet run.
6. Decide whether the evidence files named in the ledger should be tracked or published, since `fresh-clone verified` needs them.

## 10. How to rerun this audit

Scripts are in `results/gate3/lor_independent_audit_scripts/` (read-only, CPU, no network):

- `01_ecg_e1_e2_recompute.py`: integrity, point estimates, clustered CIs, paired tests, noise floor, label analysis for E1 and E2.
- `02_ecg_heterogeneity.py`: E1 by label and by diagnosis, own-chain vs IDA, E2 sensitivity.
- `03_c4_recompute.py`: C4 means, CIs (ledger algorithm, volume-clustered, two-way), AURC, outliers, Stage 1 vs full overlap.
- `04_other_ledger_rows.py`: value trace for the remaining rows (needs pandas and pyarrow for the parquet part).

Scripts 01 and 02 need the pinned benchmark file, which is not in this repo: set `PTBXL_JSONL` to `data/ptbxl.jsonl` from `Jwoo5/ecg-reasoning-benchmark` at `81ed55b79df852ed3a4cacfe5c029478079974f8` (3,084 lines, SHA256 `353ddc413b68c751a0e2c5c44a11a182de4519e278c5ae49fe0bf089c674b39b`).
