---
title: ECG Reasoning Benchmark — Single-Concept Static Explainer
emoji: ⚡
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
license: apache-2.0
pinned: false
---

# Teacher-Forced vs Own-Answer-History Evaluation in ECG Reasoning (arXiv 2603.14326)

Self-contained single-screen static explainer (`index.html`, plain HTML/CSS/JS, zero external network requests) focused on one concept from **ECG-Reasoning-Benchmark** (`arXiv:2603.14326`, `Qwen/Qwen3-VL-8B-Instruct` on PTB-XL, `3,084` cases): why teacher-forced `GT-RDA` (`87.42%`) looks strong even when full-chain `Completion (Hard)` is `5.84%`, what changes when ground-truth answer overwrite is removed (`C3-E1`), and what happens when the ECG image is blanked out (`C3-E2`).

## Why does 87.42% accuracy sit next to 5.84% completion?

If you open Table 1 of ECG-Reasoning-Benchmark (`arXiv:2603.14326`), one pair of numbers immediately catches the eye. On 3,084 PTB-XL 12-lead ECGs, `Qwen/Qwen3-VL-8B-Instruct` scores `54.64%` on direct diagnosis without reasoning (`IDA`), `5.84%` on full-chain `Completion (Hard)`, and `87.42%` on final diagnosis after reasoning (`GT-RDA`).

That 81.6 percentage-point spread comes from the exact same evaluation pass.

Anyone glancing at `87.42%` on its own could easily think the model is close to reliable step-by-step ECG interpretation. However, the model only gets every intermediate step right in 180 of 3,084 cases. Explaining why those two numbers coexist in the same run felt essential, because clinicians and ML engineers reading benchmark tables need to know what `GT-RDA` actually measures.

### What was confusing during reproduction?

In the benchmark's default teacher-forced loop, the harness appends the ground-truth answer to the conversation history after every intermediate step, such as criterion selection, waveform finding, and lead grounding. Even when the model misses a step, its wrong answer gets overwritten with the right one before the next turn. By the time the final diagnostic question arrives, the model is reading a clean ground-truth reasoning transcript rather than its own work.

That raised a simple question during our reproduction. What happens if we stop overwriting the model's intermediate answers while keeping the same ground-truth question script (`C3-E1`, `n=3,084`)?

`Completion (Hard)` barely moved at all, going from `5.84%` to `5.80%` (`179/3,084`, `p=1.00`, 1 discordant case), because every individual step is still graded against ground truth. However, the final diagnostic decision dropped by `-21.56 pp`, falling from `87.42%` down to `65.86%` (`2,031/3,084`, `919` discordant cases), with positive cases dropping `-42.19 pp`.

The blank-ECG control (`C3-E2`, `n=340` Stage 1 cases) made the effect even harder to miss. We replaced every 12-lead ECG image with a blank white canvas under teacher forcing. Direct `IDA` sensitivity collapsed from `50.0%` (`156/312`) to `0.0%` (`0/312`), and `Depth` fell from `1.611` to `1.230`. Even with no ECG on screen, `GT-RDA` stayed at `96.18%` compared to `98.24%` on real ECGs (`-2.06 pp`, `p=0.014`). Simply put, the injected ground-truth history already tells the model the diagnosis without needing to see the waveform.

### How this Space explains it

Everything fits on a single screen with zero external requests, so a reader can follow the mechanism in under a minute. You can switch between three modes (Teacher-Forced, Own-Answer History, and Blank-ECG Control) and toggle an early waveform mistake on or off to watch whether that error gets repaired with ground truth or carries forward into the final decision.

Right beside the interactive flow, bar charts and a ledger table line up the paper's published Table 1 targets next to our measured numbers and 95% confidence intervals across metrics such as `IDA`, `Completion (Hard)`, `Depth`, and `GT-RDA`. Putting the mechanism and the ledger numbers side by side on one screen makes the gap between `5.84%` and `87.42%` clear right away.

## Ledger-verified numbers shown in the explainer

| Metric | Ledger Row | Paper (`2603.14326v2` Table 1) | Our Measured Value |
|---|---|---|---|
| `IDA` (no reasoning, `n=3,084`) | `C3-IDA` | `53.70%` | `54.64%` (`1,685/3,084`, 95% CI `[52.84%, 56.42%]`) |
| `Completion (Hard)`, teacher-forced | `C3-TF-Comp` | `5.80%` | `5.84%` (`180/3,084`, `[4.99%, 6.68%]`; `Self-RDA` `15.56%`) |
| `Depth` (loop-pooled, 0–4) | `C3-Depth` | `1.52` | `1.537` (`9,159.7 / 5,958` loops, `[1.514, 1.560]`; case-mean `1.444`) |
| `GT-RDA` (final decision after GT history) | `C3-GT-RDA` | `87.48%` | `87.42%` (`2,696/3,084`, `[86.14%, 88.68%]`) |
| Own-answer history final decision (`n=3,084`, GT-scripted questions) | `C3-E1` | — (extension) | `65.86%` (`2,031/3,084`, `[64.10%, 67.61%]`; `-21.56 pp [-23.29, -19.78]` vs TF, post hoc / exploratory, `p <= 0.0002`, `919` discordant cases) |
| Own-answer history `Completion (Hard)` | `C3-E1` | — (extension) | `5.80%` (`179/3,084`, `[4.96%, 6.63%]`; `-0.03 pp`, `p=1.00`, `1` discordant case `id=1925`) |
| Blank-ECG control (`n=340` Stage 1, `312` pos / `28` neg) | `C3-E2` / `C3-Stage1` | — (control) | `GT-RDA` `98.24%` real → `96.18%` blank (`-2.06 pp`, `p=0.014`); `IDA` sensitivity `50.0%` (`156/312`) → `0.0%` (`0/312`); `Step1_Acc` `93.82% = 93.82%` (text-only negative control); `Depth (loop-pooled)` `1.611` → `1.230` |

Note: the earlier multi-paper compiled bundle is preserved untouched in the repository under `spaces/03-ecg-explainer-static/legacy-multi-paper-bundle/` and is not staged into the Space.

## Data, Model & Code Licenses

- `PTB-XL v1.0.3` ECG waveforms (PhysioNet): `CC-BY-4.0`
- `Jwoo5/ECG-Reasoning-Benchmark` QA split (`3,084` cases): `ODbL` (`Jwoo5/ecg-reasoning-benchmark` code: `MIT`)
- `Qwen/Qwen3-VL-8B-Instruct`: `Apache-2.0`
- This Space's code: `Apache-2.0`. Per-asset readings: `docs/LICENSE_AUDIT.md` in the project repo.

- **Sanitized Agent Traces:** [DrZayed/neurips-2026-clinical-repro-traces](https://huggingface.co/datasets/DrZayed/neurips-2026-clinical-repro-traces)

_Research only, not for clinical use._
