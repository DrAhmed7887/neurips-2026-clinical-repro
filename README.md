# hack-hf-neurips-repro

Empirical reproducibility suite for the HF "Reproduce with ML Intern" NeurIPS 2026 hackathon (30 Nov to 13 Dec 2026). Every published target and measured result is tracked in `RESULTS_LEDGER.md` and `CLAIMS.md`, and synced into the Hugging Face Spaces under `spaces/` via `scripts/sync_spaces_from_ledger.py`.

| # | Paper | Published claim | Measured result (`RESULTS_LEDGER.md`) | Verdict | Space |
|---|---|---|---|---|---|
| 1 | Medmarks `2605.01417` | MedGemma 4B beats Gemma 3 4B: MedQA ~0.65 vs 0.52, MedMCQA 0.55 vs 0.46, PubMedQA 0.73 vs 0.64 | MedQA `0.6457` vs `0.5048` (`+0.1409`), MedMCQA `0.5516` vs `0.4651` (`+0.0865`), PubMedQA `0.7273` vs `0.6307` (`+0.0967`), all `separated=True` (`full-p1-20261130-v2`); TempSwap extension `separated=True` | `verified` | `spaces/01-medmarks/` |
| 2 | MindGuard `2602.00950` | 8B FPR@90%TPR 0.031 / AUROC 0.982 vs Qwen3Guard-8B strict 0.150 / 0.953 | MindGuard-8B `0.0321` / `0.9823` vs Qwen3Guard-8B strict `0.2381` / `0.9129`; MindGuard-4B `0.0412` / `0.9811` vs Qwen3Guard-4B strict `0.4038` / `0.8878` (`full-p2-20261130-v2`) | `verified` | `spaces/02-mindguard/` |
| 3 | ECG-Reasoning-Benchmark `2603.14326` | Qwen3-VL-8B on PTB-XL: Completion(Hard) 5.80%, Depth 1.52, IDA 53.70%, GT-RDA 87.48% | Qwen3-VL-8B (`3,084` cases): Comp_Hard `5.84%`, Depth `1.537`, IDA `54.64%`, GT-RDA `87.42%`, Self-RDA `15.56%`; ECG-R1-8B-RL extension: IDA `85.80%`, GT-RDA `22.73%`; Gate 3 `C3-E1` own-answer history with GT-scripted questions (`3,084` cases): Comp_Hard `5.80%` (`179/3,084`), final decision on own chain `65.86%` (`2,031/3,084`) vs `87.42%` (`2,696/3,084`) teacher-forced (`-21.56 pp`, post hoc / exploratory, `p <= 0.0002`), Self-RDA `15.47%` (`477/3,084`); `C3-E2` blank ECG (`340` Stage 1 cases, `312` positive / `28` negative): IDA sensitivity `50.0%` -> `0.0%`, specificity `26/28` -> `28/28`, Step1_Accuracy `93.82% = 93.82%` (per case; text-only negative control), GT-RDA `98.24%` -> `96.18%`, Depth (loop-pooled) `1.230` vs `1.611` | `verified` | `spaces/03-ecg-reasoning/` (submission Space) · `spaces/03-ecg-explainer-static/` (Best Explainer award) |
| 4 | Registration uncertainty `2509.23355` | Pearson r 0.70 / 0.71 / 0.64 / 0.39 (Abdomen CT, translation perturbation) | Primary `organ_union` ROI (`40` Abdomen CT pairs): `0.3656` / `0.3282` / `0.4824` / `0.2769`; sensitivity `body_hu` ROI: `0.7307` / `0.6978` / `0.6916` / `0.4788`; Brain MRI excluded (DUA) | `falsified`: falsified on locked primary ROI organ_union (trans r=0.366 [0.303, 0.431], affine r=0.328; 40 pairs); reproduced on body_hu sensitivity ROI (trans 0.731 / affine 0.698 / ANTs 0.692 / bspline 0.479); AURC < mean error holds in both ROIs (0.975–1.0); synthetic GT types are 40 warps of 24 unique fixed volumes, synthetic GT (trans/affine/bspline) CIs sit below 0.5 (<=0.48); ANTs CI reaches 0.55 (clustered) / 0.59 (two-way); translation CI crosses 0.4 | `spaces/04-reg-uncertainty/` |

## Workflows & Tooling

- **Modal ephemeral GPU runners:** `modal_runners/run_01_medmarks_modal.py`, `run_02_mindguard_modal.py`, `run_03_ecg_sharded_modal.py`, `run_04_reg_uncertainty_modal.py` (`--dry-run` default, `--confirm-gpu` to run).
- **Sync Spaces from verified ledger results:** `python3 scripts/sync_spaces_from_ledger.py`
- **Build self-contained HF Space staging bundles (`cpu-basic` / `static` only):** `python3 scripts/publish_hf_spaces_and_buckets.py` (`--dry-run` default; pass `--deploy` to push).

_Research only, not for clinical use._
