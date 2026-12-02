---
title: Repro Medmarks (MedGemma vs Gemma 3)
emoji: 🩺
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
license: apache-2.0
pinned: false
---

# Reproduction: Medmarks (arXiv 2605.01417)

Space name: `repro-medmarks-medgemma-vs-gemma3`.

- **Paper:** arXiv 2605.01417. Claim: MedGemma 4B beats Gemma 3 4B on MedQA (~0.65 vs ~0.52), MedMCQA (0.55 vs 0.46), and PubMedQA (0.73 vs 0.64) with non-overlapping 3-rollout spreads.
- **Our number:** MedQA `0.6457` (`0.6575`, `0.6394`, `0.6402`) vs `0.5048` (`0.5067`, `0.5051`, `0.5027`), gap `+0.1409`; MedMCQA `0.5516` (`0.5486`, `0.5465`, `0.5596`) vs `0.4651` (`0.4690`, `0.4585`, `0.4676`), gap `+0.0865`; PubMedQA `0.7273` (`0.7140`, `0.7120`, `0.7560`) vs `0.6307` (`0.6100`, `0.6600`, `0.6220`), gap `+0.0967` (`separated=True` on all three; run `full-p1-20261130-v2`; PubMedQA gaps computed from unrounded 3-rollout means, e.g. `0.727333 − 0.630667 = +0.0967`). Extension `tempswap-p1-20261201-v2` (`MedGemma T=1.0` vs `Gemma-3 T=0.0`): MedQA `0.6324` vs `0.5148` (`+0.1176`), MedMCQA `0.5411` vs `0.4645` (`+0.0766`), PubMedQA `0.7127` vs `0.6253` (`+0.0873`), all `separated=True`.
- **Verdict:** verified (`full-p1-20261130-v2`, git SHA `09a8186`, plus TempSwap extension `a12b670`).
- **Modal runner:** `python3 -m modal_runners.run_01_medmarks_modal --confirm-gpu --run-id full-p1-20261130-v2` (and `--dry-run` for plan).
- **Code:** `scripts/run_01_medmarks.py`, `modal_runners/run_01_medmarks_modal.py`, `01-medmarks/medmarks_repro.ipynb`.
- **Environment:** `requirements-medmarks.txt` + remote GPU container `environment.json` (archived in `logs/medmarks/`).
- **Logs:** `logs/01-medmarks/run.log` (sanitized), `logs/01-medmarks/verdict.json`.
- **Scale reduction:** none (`1,273` MedQA, `4,183` MedMCQA, `500` PubMedQA questions per rollout × 3 rollouts × 2 models).
- **Gate:** `google/gemma-3-4b-it` requires manual Hub approval; `google/medgemma-4b-it` requires Health AI Developer Foundations click-through.

- **Sanitized Agent Traces:** [DrZayed/neurips-2026-clinical-repro-traces](https://huggingface.co/datasets/DrZayed/neurips-2026-clinical-repro-traces)

_Research only, not for clinical use._
