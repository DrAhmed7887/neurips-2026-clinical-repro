---
title: ECG Reasoning Benchmark — Interactive Static Explainer
emoji: ⚡
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
license: apache-2.0
pinned: false
---

# ECG-Reasoning-Benchmark Interactive Explainer (arXiv 2603.14326)

Fast `<1s` static interactive explainer powered by `data.json` (synced from `RESULTS_LEDGER.md` via `scripts/sync_spaces_from_ledger.py`).

## Why We Chose This Concept & How This Space Explains It

- **Why we chose it:** When reading `ECG-Reasoning-Benchmark (arXiv 2603.14326)`, `Qwen/Qwen3-VL-8B-Instruct` reports `87.42%` `GT-RDA`, which at first glance looks like strong diagnostic reasoning on 12-lead ECGs—yet its strict end-to-end `Completion (Hard)` is only `5.84%`.
- **What was confusing:** It was not obvious why a model could score `87.42%` on final-step reasoning accuracy while failing over `94%` of complete chains, or why a specialist ECG model (`ECG-R1-8B-RL`) scored `85.80%` on `IDA` yet collapsed to `22.73%` on `GT-RDA`. Similarly, in Paper 4 (`arXiv 2509.23355`), it was confusing why an unspecified ROI mask could swing Pearson `r` from `0.73` down to `0.37` on the exact same Abdomen CT warps.
- **How this Space explains it:** This single-page explorer turns those hidden failure modes into interactive toggles: switching from **Teacher-Forced GT History** (`87.42%`) to **Own-Answer Chain (`C3-E1`)** (`65.86%`, `-21.56 pp`), toggling the **Blank-ECG Negative Control (`C3-E2`)** where `Step1_Accuracy` stays `93.82%` (text-only) while `IDA` sensitivity drops `50.0% → 0.0%`, and switching **Abdomen CT ROIs** (`organ_union` vs. `body_hu`), backed by two short audio walkthroughs.

## Key Verified Metrics

- **Teacher-Forcing Illusion:** `Qwen/Qwen3-VL-8B-Instruct` (`3,084` PTB-XL cases) achieves `87.42%` `GT-RDA` when handed ground-truth reasoning history, yet drops to `15.56%` `Self-RDA` and `5.84%` `Completion (Hard)`.
- **Specialist Trap:** `PKUDigitalHealth/ECG-R1-8B-RL` (PTB-XL training exposure flagged per `2603.14326v2` §5.3) hits `85.80%` `IDA` without reasoning, yet collapses to `22.73%` `GT-RDA` (`6.26%` `Completion (Hard)`).
- **Organ-ROI Boundary Discovery (arXiv 2509.23355):** On 40 Learn2Reg Abdomen CT pairs (Brain MRI excluded under DUA), `falsified`: falsified on locked primary ROI organ_union (trans r=0.366 [0.303, 0.431], affine r=0.328; 40 pairs); reproduced on body_hu sensitivity ROI (r=0.731/0.698/0.479/0.692); AURC < mean error holds in both ROIs (0.975–1.0).
- **Gate 3 `C3-E1` (autonomous chain, `3,084` cases):** Completion (Hard) `5.80%` (`179/3,084`) barely moves, but the final decision on the model's own chain falls to `65.86%` (`2,031/3,084`) vs `87.42%` (`2,696/3,084`) teacher-forced: `-21.56 pp`; Self-RDA `15.47%` (`477/3,084`).
- **Gate 3 `C3-E2` (blank-ECG control, `340` Stage 1 cases):** IDA `8.24%` (`28/340`, all in `2nd-degree AV block` `17/20` and `3rd-degree AV block` `11/20`) vs `53.53%` on the real ECG; Step1_Accuracy `93.82% = 93.82%` (per case); GT-RDA `96.18%`; Depth (loop-pooled) `1.230` vs `1.611`.
- **Audio Walkthrough:** `assets/audio/ecg_explainer_45s_v4.mp3` & `assets/audio/portfolio_intro_30s.mp3`.

## Data, Model & Code Licenses

- `PTB-XL v1.0.3` ECG waveforms (PhysioNet): `CC-BY-4.0`
- `Jwoo5/ECG-Reasoning-Benchmark` QA split (`3,084` cases): `ODbL` (`Jwoo5/ecg-reasoning-benchmark` code: `MIT`)
- `Qwen/Qwen3-VL-8B-Instruct` & `PKUDigitalHealth/ECG-R1-8B-RL`: `Apache-2.0`
- `Learn2Reg AbdomenCTCT`: `CC-BY-4.0` (Brain MRI excluded under DUA)
- This Space's code: `Apache-2.0`. Per-asset readings: `docs/LICENSE_AUDIT.md` in the project repo.

_Research only, not for clinical use._
