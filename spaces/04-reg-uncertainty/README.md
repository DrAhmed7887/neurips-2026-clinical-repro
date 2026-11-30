# Reproduction: Registration uncertainty via transformation equivariance (arXiv 2509.23355)

STUB. Nothing has been run. Proposed Space name: `repro-registration-uncertainty-equivariance`.

- Paper number: arXiv 2509.23355. Claim (Abdomen CT, translation perturbation): Pearson r 0.70 (translation GT), 0.71 (affine GT), 0.64 (ANTs real GT), 0.39 (B-spline GT).
- Our number: NOT RUN
- Verdict: NOT RUN (verified, falsified or inconclusive, with a short reason, only after a run)
- Code: `04-reg-uncertainty/reg_uncertainty_repro.ipynb`, to be exported as one script. No official code exists for the method; we implement it ourselves. Unit test: `tests/test_equivariance.py` (a toy check of our composition and uncertainty code, not of uniGradICON).
- Logs: `logs/` (all runs, failed runs included), to be added.
- Scale reduction: the Brain MRI cells are out of scope (data use agreement), so at most half of the paper's 32-setting statement can be tested. Core run plan: 120 pairs, N=50 translation perturbations, seed 42. State here any further reduction.
