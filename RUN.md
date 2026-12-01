# RUN.md: target number and run command per paper

Nothing here has been executed. Every GPU run needs Ahmed's explicit yes for that named run and its cost (Colab units or HF credits). Targets are the numbers the papers publish (see each PLAN file for page references).

| # | Paper | Target (published) | Run command | Smoke test (free) | Colab units (est.) |
|---|---|---|---|---|---|
| 1 | Medmarks 2605.01417 | MedQA ~0.65 vs 0.52, MedMCQA 0.55 vs 0.46, PubMedQA 0.73 vs 0.64 (MedGemma 4B vs Gemma 3 4B) | Colab L4: open `01-medmarks/medmarks_repro.ipynb`, Runtime > Run all; per model `medarc-eval <env> -m <alias>`; then `medarc-eval process` | `medarc-eval medqa -m <alias> -n 25` | 8-10 |
| 2 | MindGuard 2602.00950 | 8B: FPR@90%TPR 0.031, AUROC 0.982 vs Qwen3Guard-8B strict 0.150 / 0.953 | Colab L4: `02-mindguard/mindguard_repro.ipynb`, Run all | 20-turn run on MindGuard-8B | ~5 |
| 3 | ECG-Reasoning-Benchmark 2603.14326 | Qwen3-VL-8B on PTB-XL: Completion(Hard) 5.80%, Depth 1.52, IDA 53.70%, GT-RDA 87.48% | Colab L4: `03-ecg-reasoning/ecg_reasoning_repro.ipynb`, Stage 1 (340 samples) then Stage 2 (3,084) | Stage 1, 340 samples | 3 (stage 1), 8-23 (full) |
| 4 | Registration uncertainty 2509.23355 | Pearson r 0.70 / 0.71 / 0.64 / 0.39 (Abdomen CT, translation perturbation) | Colab T4 or L4: `04-reg-uncertainty/reg_uncertainty_repro.ipynb`; the synthetic equivariance unit test must pass first | equivariance unit test, CPU | 12-15 |

Order of runs once approved: 1, 2, 3, 4. Gates first: `google/gemma-3-4b-it` is `manual` approval, so request it before anything else.

## Execution lanes

Two interchangeable lanes per paper; both feed the same `results/` + `logs/` + Space README. Nothing below has been executed.

### Lane A — Colab (existing)
Table above: `0{1..4}-*/` notebook, Runtime > Run all, or `scripts/run_0{1..4}_*.py`. Costs Colab compute units (balance `590.59`, verified 26 Nov 2026).

### Lane B — Modal (new, targets the $5,000 Best Reproduction on Modal prize)
- Runners: `modal_runners/run_01_medmarks_modal.py`, `run_02_mindguard_modal.py`, `run_03_ecg_reasoning_modal.py`, `run_04_reg_uncertainty_modal.py` — thin wrappers that mount the matching `scripts/run_0{1..4}_*.py` and run it on a Modal GPU.
- **Safety defaults:** every runner starts in **`--dry-run`** (prints the resolved app, image, GPU type, volumes and estimated cost; runs nothing). A real GPU run requires **both** the explicit **`--confirm-gpu`** flag **and** Ahmed's `"yes"` for that named run in this session — same GPU gate as Colab. Modal balance `$371.53` (verified 26 Nov 2026) with a **$15 safety floor**; no unattended runs.
- **Zero persistent endpoints:** runners use ephemeral `modal run` / function calls only. No persistent Modal endpoints, webhooks or scheduled triggers are left running; anything created is torn down at the end of the run.
- Office hours for Modal-run help: Dec 1, 9am PT YouTube livestream (link TBD).

## Optional metric logging — Trackio
Each runner optionally logs metrics to [Trackio](https://huggingface.co/docs/hub/trackio) (`huggingface-trackio`, per the org card's recommended stack). Off by default; enable with `--trackio` per run. Logs stay local unless Ahmed approves syncing to a HF Space.

## Agent-trace publishing (required per Space)
Every run session produces an agent trace. Before any trace leaves this machine:
1. `python3 tools/sanitize_trace.py <raw-trace> -o logs/traces/<paper>_trace_sanitized.json` — strips personal data, secrets, tokens and local paths (the org card requires this before publishing).
2. Ahmed reviews the sanitized file (HITL click).
3. Upload to a **public Hub dataset** and link it from the paper's Space README under "Agent trace".

Honest-scale rule (org card): say in each Space README if steps or data were reduced. Falsified verdicts need a script that shows the problem.
