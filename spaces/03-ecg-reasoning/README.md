---
title: Repro ECG-Reasoning-Benchmark (PTB-XL)
emoji: ❤️
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
license: apache-2.0
pinned: false
---

# Reproduction: ECG-Reasoning-Benchmark (arXiv 2603.14326)

Space name: `repro-ecg-reasoning-benchmark` (Paper 3's single official per-paper submission Space; companion award Spaces: `repro-ecg-reasoning-explainer` for Best Explainer and `ecg-stepenv-openenv` for Best RL Environment).

- **Paper:** *ECG-Reasoning-Benchmark: A Benchmark for Evaluating Clinical Reasoning Capabilities in ECG Interpretation*, [arXiv 2603.14326](https://arxiv.org/abs/2603.14326). This Space is an independent reproduction of the paper's central claim (not the authors' code release). Claim: Qwen3-VL-8B on PTB-XL (`3,084` cases), Completion(Hard) `5.80%`, Depth `1.52`, IDA `53.70%`, GT-RDA `87.48%`.
- **Our number:**
  - `Qwen/Qwen3-VL-8B-Instruct` (`full-p3-qwen3vl-20261201`, `3,084/3,084` cases, `2,698` patient clusters, `error_samples=0`, `unable_to_parse=0`): Completion(Hard) `5.84%` (`[4.99%, 6.68%]`), Depth `1.537` (`[1.514, 1.560]`), IDA `54.64%` (`[52.84%, 56.42%]`), GT-RDA `87.42%` (`[86.14%, 88.68%]`), Self-RDA `15.56%` (`[14.29%, 16.88%]`).
  - Extension `PKUDigitalHealth/ECG-R1-8B-RL` (`full-p3-ecgr1-20261201`, PTB-XL training exposure flagged per `2603.14326v2` §5.3): IDA `85.80%` (`[84.51%, 87.12%]`), Completion(Hard) `6.26%` (`[5.39%, 7.10%]`), Depth `1.781` (`[1.759, 1.803]`), GT-RDA `22.73%` (`[21.29%, 24.21%]`), Self-RDA `19.62%` (`[18.14%, 21.07%]`).
  - Gate 3 `C3-E1` own-answer history with GT-scripted questions (`3,084` cases, `2,698` patient clusters; not a free-running chain): Completion(Hard) `5.80%` (`179/3,084`; `1` discordant case vs teacher-forced, `id=1925`, inside run-to-run noise of `22` IDA / `9` Step 1 flips on identical prompts); final decision on own chain `65.86%` (`2,031/3,084`) vs `87.42%` (`2,696/3,084`) teacher-forced, paired `-21.56 pp` `[-23.29, -19.78]` (post hoc / exploratory, cluster permutation `p <= 0.0002`, `919` discordant cases; positives `-42.19 pp`, negatives `-4.92 pp`, per-dx range `-45.0 pp` to `+24.3 pp`); Self-RDA `15.47%` (`477/3,084`). Upstream's `GT_RDA` column holds the own-chain final decision in own-answer mode.
  - Gate 3 `C3-E2` blank-ECG control (`340` Stage 1 cases, label mix `312` positive / `28` negative; real arm `stage1-p3-20261130`): IDA sensitivity collapses `50.0%` (`156/312`) → `0.0%` (`0/312`, paired `-50.0 pp [-55.7, -44.4]`, `289` clusters) while specificity goes `26/28` → `28/28` (raw blank `IDA 8.24%` = `28/340` is an always-"No" label-mix artifact); `Step1_Acc` `93.82% = 93.82%` is a text-only negative control; loop-level `finding_identification` drops `69.2%` → `41.5%` while grounding steps stay near-identical real vs blank; `GT-RDA` `98.24%` → `96.18%` (`-2.06 pp [-3.60, -0.59]`, `p=0.014`); Depth (loop-pooled) `1.230` vs `1.611` real (case-mean `1.164` vs `1.754`, `p <= 0.0002`).
  - Automated blinded **LLM-as-a-Judge** audit (`C3-LLM-Audit`, `n=100`, `seed=42`, Claude Sonnet strictly blinded from sealed key; **not** a human physician audit): **`100.0%` agreement (`100/100`), Cohen's `kappa = 1.000`** vs upstream `heuristic` grader (`Qwen3-VL-8B` `50/50`, `ECG-R1-8B-RL` `50/50`); automated descriptive error taxonomy (`n=100`): `missed-waveform-finding` `71`, `premature-commit` `10`, `reasoning-ignored` `8`, `wrong-criterion-selected` `6`, `grounding-lead-error` `5`, `unparsed-format` `0`.
- **Verdict:** verified (`full-p3-qwen3vl-20261201`, git SHA `902935b`; `heuristic` evaluator, deviation from paper's Gemini-3-Flash mapper documented).
- **Modal runner:** `python3 -m modal_runners.run_03_ecg_sharded_modal --run-id full-p3-qwen3vl-20261201 --num-shards 10 --gpu A10G --confirm-gpu` (and `--dry-run` for plan).
- **Code:** `scripts/run_03_ecg_reasoning.py`, `modal_runners/run_03_ecg_sharded_modal.py`, `03-ecg-reasoning/ecg_reasoning_repro.ipynb`.
- **Environment:** `requirements-ecg-reasoning.txt` (in this Space; pinned versions, plus `torch==2.6.0` and `torchvision==0.21.0` in `modal_runners/run_03_ecg_sharded_modal.py`). Full remote GPU container `pip_freeze` snapshots for the sharded runs are also recorded inside the sanitized `logs/ecg-sharded/*_gpu-run.json` files staged in this Space.
- **Logs:** `logs/03-ecg-reasoning/run.log` (sanitized; includes merged heuristic evaluation logs for `full-p3-qwen3vl-20261201` and `full-p3-ecgr1-20261201`), `logs/03-ecg-reasoning/verdict.json`, and sanitized copies of all 10 run records (8 GPU runs + 2 dry-run plans; one `.json` and one `.log` each, 20 files) in `logs/ecg-sharded/` (including failed runs `20261201T042627Z_gpu-run` [`FunctionTimeoutError` 7200s] and `20261201T134458Z_gpu-run` [offline `missing-shards`], plus Gate 2 full runs and Gate 3 `C3-E1`/`C3-E2` runs). Raw per-shard container stdout/stderr and the Phase 1b `stage1-p3-20261130` log are not present in this repository or Space.
- **Scale reduction:** none on Stage 2 (`3,084/3,084` PTB-XL cases); Stage 1 gate was `340` stratified cases.
- **Data:** PTB-XL v1.0.3 (`CC BY 4.0`) and ECG-Reasoning-Benchmark ptbxl split (`ODbL`). De-identified public data only.

- **Sanitized Agent Traces:** [DrZayed/neurips-2026-clinical-repro-traces](https://huggingface.co/datasets/DrZayed/neurips-2026-clinical-repro-traces)

_Research only, not for clinical use._
