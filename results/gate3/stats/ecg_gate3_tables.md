# Gate 3 ECG Statistical Report (Paper 3)

- Resampling unit: `patient_id` cluster (`n_boot=2000`, `n_perm=5000`, `seed=42`)
- Multiple-comparison rule: Primary E1 and E2 reported separately (NOT pooled into secondary Holm family); Secondary 17-diagnosis + overall comparison Holm-Bonferroni corrected (`alpha=0.05`, `small_support: n_cases < 20`)

## Primary E1: Autonomous vs Teacher-Forced (Full Set)

| Metric | Autonomous (95% CI) | Teacher-Forced (95% CI) | Diff (Auto - TF) [95% CI] | Cluster Perm p | n_cases (n_patients) |
|---|---|---|---|---|---|
| Completion_Hard | 5.80 [4.96, 6.63] | 5.84 [4.99, 6.68] | -0.03 [-0.10, 0.00] | 1.0000 | 3084 (2698) |
| Self_RDA | 15.47 [14.20, 16.80] | 15.56 [14.29, 16.88] | -0.10 [-0.26, 0.07] | 0.4321 | 3084 (2698) |
| Depth (case-mean) | 1.45 [1.42, 1.47] | 1.44 [1.42, 1.47] | 0.00 [-0.01, 0.02] | 0.5889 | 3084 (2698) |
| **Final_Decision_OwnChain_vs_GT_RDA** | 65.86 [64.10, 67.61] | 87.42 [86.14, 88.68] | -21.56 [-23.29, -19.78] | 0.0002 | 3084 (2698) |

Note (E1): Completion_Hard is structurally near-invariant between modes: every step answer is scored against GT in both, and under deterministic decoding an autonomous completion implies a teacher-forced completion (1 discordant case, id=1925). The final decision on the model's own chain moves -21.56 pp (65.86% vs 87.42%; 919 discordant cases), so it carries the E1 effect.
Note (`Final_Decision_OwnChain_vs_GT_RDA`): upstream `GT_RDA` column; in autonomous mode it holds the final decision on the model's own chain (the column name assumes teacher forcing).

## Primary E2: Real ECG vs Blank ECG (Stage 1 Paired)

| Metric | Real ECG (95% CI) | Blank ECG (95% CI) | Diff (Real - Blank) [95% CI] | Cluster Perm p | n_cases (n_patients) |
|---|---|---|---|---|---|
| Step1_Accuracy | 93.82 [91.04, 96.39] | 93.82 [91.33, 96.23] | 0.00 [-1.48, 1.19] | 1.0000 | 340 (316) |
| Depth (case-mean) | 1.75 [1.67, 1.84] | 1.16 [1.12, 1.21] | 0.59 [0.50, 0.67] | 0.0002 | 340 (316) |
| IDA | 53.53 [48.24, 58.81] | 8.24 [5.28, 11.17] | 45.29 [39.77, 51.05] | 0.0002 | 340 (316) |

Note (Step1_Accuracy): per case, blank 319/340 = 93.82%; upstream loop-level `criterion_selection_accuracy_w_gt` is a different denominator (blank 694/803 = 86.43%).

## Depth: Loop-Pooled vs Case-Mean

| Arm | Depth (loop-pooled) | Depth (case-mean) | n_cases | n_loops |
|---|---|---|---|---|
| Autonomous (full) | 1.538 | 1.448 | 3084 | 5958 |
| Teacher-Forced (full) | 1.537 | 1.444 | 3084 | 5958 |
| ECG-R1-8B-RL (full) | 1.781 | 1.654 | 3084 | 5958 |
| Real ECG (Stage 1) | 1.611 | 1.754 | 340 | 677 |
| Blank ECG (Stage 1) | 1.230 | 1.164 | 340 | 677 |

Note (Depth): `Depth (loop-pooled)` = sum(Depth x n_Depth) / sum(n_Depth) over finding loops (matches upstream `total.csv` and summary JSONs). `Depth (case-mean)` = unweighted mean over cases; the paired E1/E2 tests above resample this one. The two can differ in either direction.

## Secondary Family: Qwen3-VL-8B vs ECG-R1-8B-RL (Holm-Corrected)

- Metric: `Completion_Hard` | Holm family size `m = 18` | Macro avg Qwen3-VL-8B=6.68, ECG-R1-8B-RL=7.62

| Strata | n_cases (n_patients) | Small Support (<20) | Qwen3-VL-8B | ECG-R1-8B-RL | Diff [95% CI] | Raw p | Holm Adj p | Sig (0.05) |
|---|---|---|---|---|---|---|---|---|
| **Overall** | 3084 (2698) | False | 5.84 | 6.26 | -0.42 [-1.14, 0.26] | 0.2845 | 1.0000 | False |
| anterior_ischemia | 200 (198) | False | 1.50 | 0.00 | 1.50 [0.00, 3.03] | 0.2468 | 1.0000 | False |
| anterior_myocardial_infarction | 200 (197) | False | 3.50 | 0.50 | 3.00 [0.50, 5.97] | 0.0692 | 1.0000 | False |
| complete_left_bundle_branch_block | 200 (188) | False | 0.00 | 1.00 | -1.00 [-2.53, 0.00] | 0.5049 | 1.0000 | False |
| complete_right_bundle_branch_block | 200 (192) | False | 0.00 | 2.00 | -2.00 [-4.04, -0.50] | 0.1254 | 1.0000 | False |
| first_degree_av_block | 200 (198) | False | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 1.0000 | 1.0000 | False |
| inferior_ischemia | 200 (196) | False | 0.50 | 0.00 | 0.50 [0.00, 1.51] | 1.0000 | 1.0000 | False |
| inferior_myocardial_infarction | 200 (192) | False | 5.00 | 2.00 | 3.00 [0.00, 6.44] | 0.1418 | 1.0000 | False |
| lateral_ischemia | 200 (200) | False | 1.50 | 0.50 | 1.00 [0.00, 2.50] | 0.4961 | 1.0000 | False |
| lateral_myocardial_infarction | 200 (190) | False | 0.50 | 0.00 | 0.50 [0.00, 1.54] | 1.0000 | 1.0000 | False |
| left_anterior_fascicular_block | 202 (192) | False | 2.48 | 11.88 | -9.41 [-13.50, -5.45] | 0.0002 | 0.0036 | True |
| left_posterior_fascicular_block | 132 (127) | False | 0.00 | 27.27 | -27.27 [-34.89, -19.69] | 0.0002 | 0.0036 | True |
| left_ventricular_hypertrophy | 200 (198) | False | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 1.0000 | 1.0000 | False |
| premature_atrial_complex | 200 (199) | False | 25.00 | 12.00 | 13.00 [8.50, 17.59] | 0.0002 | 0.0036 | True |
| premature_ventricular_complex | 200 (199) | False | 25.00 | 23.00 | 2.00 [0.50, 4.02] | 0.1214 | 1.0000 | False |
| right_ventricular_hypertrophy | 136 (127) | False | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 1.0000 | 1.0000 | False |
| second_degree_av_block | 103 (103) | False | 48.54 | 46.60 | 1.94 [0.00, 4.85] | 0.5087 | 1.0000 | False |
| third_degree_av_block | 111 (109) | False | 0.00 | 2.70 | -2.70 [-6.25, 0.00] | 0.2454 | 1.0000 | False |
