# NeurIPS 2026 Clinical AI Reproducibility Suite

> **Research only — not for clinical use.**  
> **Project status (Day 1, 30 Nov 2026):** Pre-run infrastructure, acceptance contracts, license audit, and verification tests complete. **Zero GPU runs executed (`NOT RUN` in [`RESULTS_LEDGER.md`](RESULTS_LEDGER.md)).**

Independent clinical AI reproducibility workspace for the [Hugging Face × NeurIPS 2026 ML Intern Reproducibility Hackathon](https://huggingface.co/Neurips-2026-MLIntern-Repro) (Nov 30 – Dec 13, 2026), led by **Dr. Ahmed Zayed** (physician & ML engineer, independent researcher).

---

## Portfolio (3 Core Papers + 1 Time-Boxed Replication)

| # | Paper (arXiv) | Domain | Published Claim Target *(paper's numbers, not measured)* | Folder & Script | Status |
|---|---|---|---|---|---|
| 1 | [Medmarks (`2605.01417v1`)](https://arxiv.org/abs/2605.01417) | Clinical QA benchmarks | MedGemma 4B > Gemma 3 4B on MedQA (`~0.65 vs 0.52`), MedMCQA (`0.55 vs 0.46`), PubMedQA (`0.73 vs 0.64`) + `T=0` vs `T=1` swap | [`01-medmarks/`](01-medmarks/) · [`run_01_medmarks.py`](scripts/run_01_medmarks.py) | `NOT RUN` |
| 2 | [MindGuard (`2602.00950v2`)](https://arxiv.org/abs/2602.00950) | Mental-health AI guardrails | MindGuard 8B FPR@90TPR `0.031`, AUROC `0.982` vs Qwen3Guard-Gen-8B (`0.150` / `0.953`) across `1,134` turns | [`02-mindguard/`](02-mindguard/) · [`run_02_mindguard.py`](scripts/run_02_mindguard.py) | `NOT RUN` |
| 3 | [**ECG Reasoning (`2603.14326v2`)**](https://arxiv.org/abs/2603.14326) *(Hero)* | 12-lead ECG clinical reasoning | Qwen3-VL-8B on PTB-XL (`3,084` cases): `5.80%` Completion (Hard), `1.52` Depth, `53.70%` IDA -> `87.48%` GT-RDA + autonomous extension | [`03-ecg-reasoning/`](03-ecg-reasoning/) · [`run_03_ecg_reasoning.py`](scripts/run_03_ecg_reasoning.py) | `NOT RUN` |
| 4 | [Registration Uncertainty (`2509.23355v2`)](https://arxiv.org/abs/2509.23355) *(Time-boxed)* | Abdominal CT registration | Clean-room `uniGradICON` equivariance uncertainty on `AbdomenCTCT`: Pearson r `~0.70` (trans.), `0.71` (affine), `0.64` (ANTs), `0.39` (B-spline); Brain MRI excluded | [`04-reg-uncertainty/`](04-reg-uncertainty/) · [`run_04_reg_uncertainty.py`](scripts/run_04_reg_uncertainty.py) | `NOT RUN` |

Full frozen acceptance criteria, denominators, statistical methods, and pre-run code audits live in [`docs/CONTRACTS.md`](docs/CONTRACTS.md) and [`research_evidence/leads/`](research_evidence/leads/).

---

## Architecture & Guarantees

```
Local Driver (dry-run default, $0)
   ├── modal_runners/run_0{1..4}_*_modal.py  ──(explicit --confirm-gpu + credit cap)──▶ Ephemeral Modal Container
   │                                                                                      ├── /repo/scripts (no .git/.env)
   │                                                                                      ├── /root/.cache/huggingface (HF_HUB_OFFLINE=1 default)
   │                                                                                      └── /artifacts/runs/<slug>/<run_id>/ (COMPLETED sentinel)
   ├── tools/sanitize_trace.py (fail-closed exit 4 on keys/env/PHI) ──▶ Public HF Datasets
   └── spaces/0{1..4}-* (Gradio / static result & explainer UIs)    ──▶ Public HF Spaces
```

* **Ephemeral compute only:** No persistent Modal web endpoints; every runner defaults to `--dry-run` and enforces timeout, retry, and credit-floor guards.
* **Fail-closed trace hygiene:** [`tools/sanitize_trace.py`](tools/sanitize_trace.py) scrubs API tokens, environment assignments, home paths, and patient-metadata markers before any trace is published.
* **Honest ledgers:** Public numbers are restricted strictly to rows recorded in [`RESULTS_LEDGER.md`](RESULTS_LEDGER.md) linked to git commits and container `environment.json`.

---

## Quickstart (Local Tests & `$0` Dry-Runs)

```bash
# Run full offline test suite
uv run --with pytest --with numpy pytest -q

# Run with Modal 1.6.4 + Hugging Face Hub SDK checks
uv run --with pytest --with numpy --with modal --with huggingface_hub pytest -q

# Local T1–T7 persistence & resume simulation (no Modal calls)
python3 modal_runners/verify_persistence_t1_t7.py --local-simulation

# Plan-only dry-runs ($0 compute)
python3 modal_runners/run_03_ecg_reasoning_modal.py --dry-run
```

---

## Key Documentation

* [`docs/CONTRACTS.md`](docs/CONTRACTS.md) — Pre-run C1–C4 acceptance contracts, denominators, and TMLR statistical plan
* [`RESULTS_LEDGER.md`](RESULTS_LEDGER.md) — Single source of truth for measured metrics (`NOT RUN` on Day 1)
* [`docs/LICENSE_AUDIT.md`](docs/LICENSE_AUDIT.md) — Per-asset license and data-safety audit across models, datasets, and weights
* [`docs/PAPER3_PAPER4_SIGNOFF_AUDIT.md`](docs/PAPER3_PAPER4_SIGNOFF_AUDIT.md) — Detailed technical sign-off checks on Papers 3 & 4
* [`JUDGES.md`](JUDGES.md) — Category mapping, submission contract, and multi-agent transparency disclosure
* [`CLAIMS.md`](CLAIMS.md) · [`DATA_CARD.md`](DATA_CARD.md) · [`RUN.md`](RUN.md) — Per-paper claim commands and provenance
* `LICENSE` — Apache License 2.0 (see [`docs/LICENSE_AUDIT.md`](docs/LICENSE_AUDIT.md) for third-party dataset/weight licenses such as `CC-BY-NC-SA-4.0` and `ODbL`)
