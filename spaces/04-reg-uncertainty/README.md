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

- **Paper:** *Uncertainty Estimation for Pretrained Medical Image Registration Models via Transformation Equivariance*, [arXiv 2509.23355](https://arxiv.org/abs/2509.23355). This Space is an independent reproduction of the paper's central claim (not the authors' code release). Claim (Abdomen CT, translation perturbation): Pearson r `0.70` (translation GT), `0.71` (affine GT), `0.64` (ANTs real GT), `0.39` (B-spline GT). The official claim list (`docs/CONTRACTS.md` C4) also says the correlation is positive in all 32 GT × perturbation × dataset settings; we ran Abdomen CT with the translation perturbation only (4 ground-truth types), so that part is **not tested** here (all 4 of our correlations are positive in both ROIs).
- **Our number:** **Primary (`organ_union` ROI, 40 Abdomen CT pairs = 40 warps of 24 unique fixed volumes, `n_failed=0`, `cos=0.99952`; 24-volume clustered 95% CIs, `n_boot=10000`, `scripts/analyze_p4_roi_falsification.py`, output `results/gate3/p4_roi_falsification_analysis.md`, `CLAIMS.md` row 4):** translation `0.3656` (`[0.2952, 0.4372]`), affine `0.3282` (`[0.2798, 0.3749]`), ANTs `0.4824` (`[0.4189, 0.5532]`; two-way `[0.3776, 0.5864]`), B-spline `0.2769` (`[0.2282, 0.3243]`); AURC below mean error (`0.975`–`1.0`). **Sensitivity (`body_hu` ROI, 24-volume clustered 95% CIs):** translation `0.7307` (`[0.6842, 0.7808]`), affine `0.6978` (`[0.6615, 0.7328]`), ANTs `0.6916` (`[0.6393, 0.7453]`), B-spline `0.4788` (`[0.4288, 0.5257]`). *(Row-level and clustered `n_boot=2000` CIs are in ledger row `C4-r`.)*
- **Verdict:** falsified (`falsified` under the locked `organ_union` contract; ROI-dependent and `inconclusive` as a paper-error claim).
  - **Problem type:** the paper does not specify the Abdomen CT ROI mask (underspecified evaluation protocol) — not a paper error and not a bug in official code (`arXiv:2509.23355v1` Appendix C.3 notes on ACDC cardiac MRI that *"the use of label maps of heart structures as the ROI mask: the small ROI size and limited texture variation within it produce uniformly high uncertainty values, which in turn weaken the correlation"*).
  - **Scope detail:** falsified on locked primary ROI organ_union (trans r=0.366 [0.303, 0.431], affine r=0.328; 40 pairs); reproduced on body_hu sensitivity ROI (trans 0.731 / affine 0.698 / ANTs 0.692 / bspline 0.479); AURC < mean error holds in both ROIs (`0.975`–`1.0`). What is rigorously proved is a large paired ROI-definition sensitivity (`body_hu − organ_union` delta `+0.365 [0.289, 0.443]` trans, `+0.370 [0.313, 0.431]` affine, 24-volume clustered). *(Caveats: synthetic GT translation clustered CI `[0.2952, 0.4372]` crosses `0.4` while staying below `0.5`; affine CI `[0.2798, 0.3749]` sits below both `0.4` and `0.5`; contract controls for identity warp, calibration/coverage, and per-organ CIs are not yet run.)*
- **Modal runner:** `python3 -m modal_runners.run_04_reg_uncertainty_modal --confirm-gpu --run-id full-p4-20261201 -- --max-pairs 40` (and `--dry-run` for plan).
- **Code:** `scripts/run_04_reg_uncertainty.py`, `scripts/reg_uncertainty_core.py`, `scripts/analyze_p4_roi_falsification.py` (paired ROI analysis in `results/gate3/p4_roi_falsification_analysis.md`; input CSV `results/gate2/reg-uncertainty/full-p4-20261201/results/per_pair_metrics.csv`), `04-reg-uncertainty/reg_uncertainty_repro.ipynb`, `tests/test_equivariance.py`.
- **Environment:** `requirements-reg-uncertainty.txt` (in this Space: `torch==2.6.0` and `torchvision==0.21.0` pinned from `modal_runners/run_04_reg_uncertainty_modal.py`, and `uncbiag/uniGradICON@7678cebe39` pinned by commit). Exact installed versions for the remaining packages (`antspyx`, `nibabel`, `SimpleITK`, `scipy`, `pandas`, `numpy`, `pytest`) are unknown in this repository and Space because the GPU container's `environment.json` (`repro-artifacts:runs/reg-uncertainty/full-p4-20261201`) is not stored in this repo.
- **Logs:** `logs/04-reg-uncertainty/run.log` (sanitized full 40-pair per-pair output + Modal runner summary for `full-p4-20261201`), `logs/04-reg-uncertainty/verdict.json`, and `results/gate2/reg-uncertainty/full-p4-20261201/results/summary_reg_uncertainty.json`. No failed Paper 4 runs occurred; the 4-pair Stage 1 gate log (`stage1-p4-20261201`) is not stored in this repository or Space.
- **Scale reduction:** 40 Learn2Reg Abdomen CT pairs (`N=50` translation perturbations, `seed=42`); Brain MRI excluded (DUA).

## How to run the proof from this Space

The paired ROI analysis runs locally on CPU from the files staged in this Space (Python standard library + `numpy` only; no GPU, no network, no image downloads):

```bash
python3 scripts/analyze_p4_roi_falsification.py \
  --csv results/gate2/reg-uncertainty/full-p4-20261201/results/per_pair_metrics.csv \
  --out-md results/gate3/p4_roi_falsification_analysis.md
```

- **Sanitized Agent Traces:** [DrZayed/neurips-2026-clinical-repro-traces](https://huggingface.co/datasets/DrZayed/neurips-2026-clinical-repro-traces)

_Research only, not for clinical use._
