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
- **Our number:** **Primary (`organ_union` ROI, 40 Abdomen CT pairs, `n_failed=0`, `cos=0.99952`):** translation `0.3656` (`[0.3025, 0.4313]`), affine `0.3282` (`[0.2816, 0.3758]`), ANTs `0.4824` (`[0.4279, 0.5344]`), B-spline `0.2769` (`[0.2383, 0.3179]`); AURC below mean error (`0.975`–`1.0`). **Sensitivity (`body_hu` ROI):** translation `0.7307` (`[0.6923, 0.7656]`), affine `0.6978` (`[0.6564, 0.7339]`), ANTs `0.6916` (`[0.6501, 0.7333]`), B-spline `0.4788` (`[0.4407, 0.5164]`).
- **Verdict:** falsified on locked primary ROI organ_union (trans r=0.366 [0.303, 0.431], affine r=0.328; 40 pairs); reproduced on body_hu sensitivity ROI (trans 0.731 / affine 0.698 / ANTs 0.692 / bspline 0.479); AURC < mean error holds in both ROIs (0.975–1.0). The formal verdict stays `falsified` because the locked primary ROI decides it (Organ-ROI boundary discovery). *(Design & caveats: the 3 synthetic GT types are 40 warps of 24 unique fixed volumes; verdict uses point estimates; synthetic GT CIs sit below 0.5 (`<=0.48`), ANTs CI reaches `0.55` clustered / `0.59` two-way, and translation CI crosses `0.4`; contract controls for identity, calibration/coverage, and per-organ CIs are not yet run.)*
- **Modal runner:** `python3 -m modal_runners.run_04_reg_uncertainty_modal --confirm-gpu --run-id full-p4-20261201 -- --max-pairs 40` (and `--dry-run` for plan).
- **Code & versions:** `scripts/run_04_reg_uncertainty.py`, `scripts/reg_uncertainty_core.py`, `scripts/analyze_p4_roi_falsification.py` (paired ROI falsification proof & range-restriction report in `results/gate3/p4_roi_falsification_analysis.md`: paired `body_hu − organ_union` delta `+0.365 [0.289, 0.443]` trans / `+0.370 [0.313, 0.431]` affine, 24-volume clustered), `04-reg-uncertainty/reg_uncertainty_repro.ipynb`, `tests/test_equivariance.py`, `requirements-reg-uncertainty.txt`.
- **Logs:** `logs/04-reg-uncertainty/run.log` (sanitized), `logs/04-reg-uncertainty/verdict.json`.
- **Scale reduction:** 40 Learn2Reg Abdomen CT pairs (`N=50` translation perturbations, `seed=42`); Brain MRI excluded (DUA).

- **Sanitized Agent Traces:** [DrZayed/neurips-2026-clinical-repro-traces](https://huggingface.co/datasets/DrZayed/neurips-2026-clinical-repro-traces)

_Research only, not for clinical use._
