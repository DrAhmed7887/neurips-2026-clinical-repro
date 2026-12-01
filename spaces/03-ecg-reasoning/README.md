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

Space name: `repro-ecg-reasoning-benchmark`.

- **Paper:** arXiv 2603.14326. Claim: Qwen3-VL-8B on PTB-XL (`3,084` cases), Completion(Hard) `5.80%`, Depth `1.52`, IDA `53.70%`, GT-RDA `87.48%`.
- **Our number:**
  - `Qwen/Qwen3-VL-8B-Instruct` (`full-p3-qwen3vl-20261201`, `3,084/3,084` cases, `2,698` patient clusters, `error_samples=0`, `unable_to_parse=0`): Completion(Hard) `5.84%` (`[4.99%, 6.68%]`), Depth `1.537` (`[1.514, 1.560]`), IDA `54.64%` (`[52.84%, 56.42%]`), GT-RDA `87.42%` (`[86.14%, 88.68%]`), Self-RDA `15.56%` (`[14.29%, 16.88%]`).
  - Extension `PKUDigitalHealth/ECG-R1-8B-RL` (`full-p3-ecgr1-20261201`, PTB-XL training exposure flagged per `2603.14326v2` §5.3): IDA `85.80%` (`[84.51%, 87.12%]`), Completion(Hard) `6.26%` (`[5.39%, 7.10%]`), Depth `1.781` (`[1.759, 1.803]`), GT-RDA `22.73%` (`[21.29%, 24.21%]`), Self-RDA `19.62%` (`[18.14%, 21.07%]`).
  - Gate 3 `C3-E1` autonomous free-running chain (`3,084` cases, `2,698` patient clusters): Completion(Hard) `5.80%` (`179/3,084`; `1` discordant case vs teacher-forced, so near-invariant by construction); final decision on the model's own chain `65.86%` (`2,031/3,084`) vs `87.42%` (`2,696/3,084`) teacher-forced, `-21.56 pp` `[-23.29, -19.78]`, cluster permutation `p=0.0002`, `919` discordant cases; Self-RDA `15.47%` (`477/3,084`). Upstream's `GT_RDA` column holds the own-chain final decision in autonomous mode.
  - Gate 3 `C3-E2` blank-ECG control (`340` Stage 1 cases): IDA `8.24%` (`28/340`, all in `2nd-degree AV block` `17/20` and `3rd-degree AV block` `11/20`) vs `53.53%` on the real ECG; Step1_Accuracy `93.82% = 93.82%` (per case); GT-RDA `96.18%`; Depth (loop-pooled) `1.230` vs `1.611` real (case-mean `1.164` vs `1.754`).
- **Verdict:** verified (`full-p3-qwen3vl-20261201`, git SHA `902935b`; `heuristic` evaluator, deviation from paper's Gemini-3-Flash mapper documented).
- **Modal runner:** `python3 -m modal_runners.run_03_ecg_sharded_modal --run-id full-p3-qwen3vl-20261201 --num-shards 10 --gpu A10G --confirm-gpu` (and `--dry-run` for plan).
- **Code & versions:** `scripts/run_03_ecg_reasoning.py`, `modal_runners/run_03_ecg_sharded_modal.py`, `03-ecg-reasoning/ecg_reasoning_repro.ipynb`, `requirements-ecg-reasoning.txt`.
- **Logs:** `logs/03-ecg-reasoning/run.log` (sanitized), `logs/03-ecg-reasoning/verdict.json`.
- **Scale reduction:** none on Stage 2 (`3,084/3,084` PTB-XL cases); Stage 1 gate was `340` stratified cases.
- **Data:** PTB-XL v1.0.3 (`CC BY 4.0`) and ECG-Reasoning-Benchmark ptbxl split (`ODbL`). De-identified public data only.

_Research only, not for clinical use._
