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

- **Paper:** *Medmarks: A Comprehensive Open-Source LLM Benchmark Suite for Medical Tasks*, [arXiv 2605.01417](https://arxiv.org/abs/2605.01417). This Space is an independent reproduction of the paper's central claim (not the authors' code release). Claim: MedGemma 4B beats Gemma 3 4B on MedQA (~0.65 vs ~0.52), MedMCQA (0.55 vs 0.46), and PubMedQA (0.73 vs 0.64) with non-overlapping 3-rollout spreads.
- **Our number:** MedQA `0.6457` (`0.6575`, `0.6394`, `0.6402`) vs `0.5048` (`0.5067`, `0.5051`, `0.5027`), gap `+0.1409`; MedMCQA `0.5516` (`0.5486`, `0.5465`, `0.5596`) vs `0.4651` (`0.4690`, `0.4585`, `0.4676`), gap `+0.0865`; PubMedQA `0.7273` (`0.7140`, `0.7120`, `0.7560`) vs `0.6307` (`0.6100`, `0.6600`, `0.6220`), gap `+0.0967` (`separated=True` on all three; run `full-p1-20261130-v2`; PubMedQA gaps computed from unrounded 3-rollout means, e.g. `0.727333 − 0.630667 = +0.0967`). Extension `tempswap-p1-20261201-v2` (`MedGemma T=1.0` vs `Gemma-3 T=0.0`): MedQA `0.6324` vs `0.5148` (`+0.1176`), MedMCQA `0.5411` vs `0.4645` (`+0.0766`), PubMedQA `0.7127` vs `0.6253` (`+0.0873`), all `separated=True`.
- **Verdict:** verified (`full-p1-20261130-v2`, git SHA `09a8186`, plus TempSwap extension `a12b670`).
- **Modal runner:** `python3 -m modal_runners.run_01_medmarks_modal --confirm-gpu --run-id full-p1-20261130-v2` (and `--dry-run` for plan).
- **Code:** `scripts/run_01_medmarks.py`, `modal_runners/run_01_medmarks_modal.py`, `01-medmarks/medmarks_repro.ipynb`.
- **Environment:** `requirements-medmarks.txt` (in this Space: `polars`, `pandas`, `vllm`; upstream repo `MedARC-AI/medmarks` pinned at commit `154710b74e`, tag `v0.1.0`). The exact installed package versions from the Modal GPU container are unknown in this repository and Space because the container's `environment.json` is not stored in this repo (`repro-artifacts:runs/medmarks/`).
- **Logs:** `logs/01-medmarks/run.log` (sanitized), `logs/01-medmarks/verdict.json`. `logs/01-medmarks/run.log` contains only the sanitized Modal runner JSON summaries for `full-p1-20261130-v2` (`returncode: 0`, `status: "completed"`) and `tempswap-p1-20261201-v2` (`returncode: 1`, `status: "failed"`). Full container stdout/stderr logs and earlier failed-run logs (e.g. `smoke-p1-20261130`, `full-p1-20261130`, `tempswap-p1-20261201`) do not exist in this repository or Space. Specifically for TempSwap (`tempswap-p1-20261201-v2`): the run log records runner exit `1` (`failed`), while `results/01-medmarks/metrics.json` (and ledger row `C1-TempSwap`) carries the aggregated TempSwap metrics; the underlying `summary_medmarks_tempswap.json` and per-rollout parquets are not stored in this repository checkout (`SPEND_LEDGER.md` notes that `18/18` rollout parquets / `35,736` rows completed and the summary was built locally, `ERR-2026-106`).
- **Scale reduction:** none (`1,273` MedQA, `4,183` MedMCQA, `500` PubMedQA questions per rollout × 3 rollouts × 2 models).
- **Gate:** `google/gemma-3-4b-it` requires manual Hub approval; `google/medgemma-4b-it` requires Health AI Developer Foundations click-through.

- **Sanitized Agent Traces:** [DrZayed/neurips-2026-clinical-repro-traces](https://huggingface.co/datasets/DrZayed/neurips-2026-clinical-repro-traces)

_Research only, not for clinical use._
