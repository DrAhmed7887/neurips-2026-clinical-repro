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

- **Teacher-Forcing Illusion:** `Qwen/Qwen3-VL-8B-Instruct` (`3,084` PTB-XL cases) achieves `87.42%` `GT-RDA` when handed ground-truth reasoning history, yet drops to `15.56%` `Self-RDA` and `5.84%` `Completion (Hard)`.
- **Specialist Trap:** `PKUDigitalHealth/ECG-R1-8B-RL` (PTB-XL training exposure flagged per `2603.14326v2` §5.3) hits `85.80%` `IDA` without reasoning, yet collapses to `22.73%` `GT-RDA` (`6.26%` `Completion (Hard)`).
- **Organ-ROI Boundary Discovery (arXiv 2509.23355):** On 40 Learn2Reg Abdomen CT pairs (Brain MRI excluded under DUA), locked primary `organ_union` ROI yields `r = 0.3656` (translation) and `0.3282` (affine) — `falsified` — whereas `body_hu` sensitivity yields `0.7307` and `0.6978`, tracking the paper.
- **Gate 3 (`C3-E1` autonomous & `C3-E2` blank-ECG):** `PENDING GATE 3` until Gate 3 files land on disk.
- **Audio Walkthrough:** `assets/audio/ecg_explainer_45s_v4.mp3` & `assets/audio/portfolio_intro_30s.mp3`.

_Research only, not for clinical use._
