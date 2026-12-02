---
title: Repro Registration Uncertainty (Abdomen CT)
emoji: 🩻
colorFrom: red
colorTo: yellow
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
license: apache-2.0
pinned: false
---

# Reproduction: Registration uncertainty via transformation equivariance (arXiv 2509.23355)

Space name: `repro-registration-uncertainty-equivariance`.

- **Paper:** arXiv 2509.23355. Claim (Abdomen CT, translation perturbation): Pearson r `0.70` (translation GT), `0.71` (affine GT), `0.64` (ANTs real GT), `0.39` (B-spline GT).
- **Our number:** **Primary (`organ_union` ROI, 40 Abdomen CT pairs = 40 warps of 24 unique fixed volumes, `n_failed=0`, `cos=0.99952`; authoritative 24-volume clustered 95% CIs, `n_boot=10000`, `scripts/analyze_p4_roi_falsification.py`):** translation `0.3656` (`[0.2952, 0.4372]`), affine `0.3282` (`[0.2798, 0.3749]`), ANTs `0.4824` (`[0.4189, 0.5532]`; two-way `[0.3776, 0.5864]`), B-spline `0.2769` (`[0.2282, 0.3243]`); AURC below mean error (`0.975`–`1.0`). **Sensitivity (`body_hu` ROI, 24-volume clustered 95% CIs):** translation `0.7307` (`[0.6842, 0.7808]`), affine `0.6978` (`[0.6615, 0.7328]`), ANTs `0.6916` (`[0.6393, 0.7453]`), B-spline `0.4788` (`[0.4288, 0.5257]`). *(Row-level `n_boot=2000` ledger CIs are archived separately in `RESULTS_LEDGER.md`.)*
- **Verdict:** falsified on locked primary ROI organ_union (trans r=0.366 [0.303, 0.431], affine r=0.328; 40 pairs); reproduced on body_hu sensitivity ROI (trans 0.731 / affine 0.698 / ANTs 0.692 / bspline 0.479); AURC < mean error holds in both ROIs (`0.975`–`1.0`). Contract C4's formal verdict stays `falsified` on the locked primary `organ_union` ROI, while as a paper-error or official-code-bug claim it is **ROI-dependent / `inconclusive`** because `arXiv:2509.23355v1` does not specify the Abdomen CT ROI mask (and notes in Appendix C.3 on ACDC cardiac MRI that *"the use of label maps of heart structures as the ROI mask: the small ROI size and limited texture variation within it produce uniformly high uncertainty values, which in turn weaken the correlation"*). What is rigorously proved is a **large paired ROI-definition sensitivity / organ-local generalization failure** (`body_hu − organ_union` delta `+0.365 [0.289, 0.443]` trans, `+0.370 [0.313, 0.431]` affine, 24-volume clustered). *(Caveats: synthetic GT translation clustered CI `[0.2952, 0.4372]` crosses `0.4` while staying below `0.5`; affine CI `[0.2798, 0.3749]` sits below both `0.4` and `0.5`; contract controls for identity warp, calibration/coverage, and per-organ CIs are not yet run.)*
- **Modal runner:** `python3 -m modal_runners.run_04_reg_uncertainty_modal --confirm-gpu --run-id full-p4-20261201 -- --max-pairs 40` (and `--dry-run` for plan).
- **Code:** `scripts/run_04_reg_uncertainty.py`, `scripts/reg_uncertainty_core.py`, `scripts/analyze_p4_roi_falsification.py` (paired ROI analysis in `results/gate3/p4_roi_falsification_analysis.md`), `04-reg-uncertainty/reg_uncertainty_repro.ipynb`, `tests/test_equivariance.py`.
- **Environment:** `requirements-reg-uncertainty.txt` + remote GPU container `environment.json` (archived in `results/gate2/reg-uncertainty/`).
- **Logs:** `logs/04-reg-uncertainty/run.log` (sanitized), `logs/04-reg-uncertainty/verdict.json`.
- **Scale reduction:** 40 Learn2Reg Abdomen CT pairs (`N=50` translation perturbations, `seed=42`); Brain MRI excluded (DUA).

- **Sanitized Agent Traces:** [DrZayed/neurips-2026-clinical-repro-traces](https://huggingface.co/datasets/DrZayed/neurips-2026-clinical-repro-traces)

_Research only, not for clinical use._
