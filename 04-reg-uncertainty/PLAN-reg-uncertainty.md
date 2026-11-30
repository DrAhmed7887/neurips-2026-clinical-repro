# PLAN: Registration uncertainty via transformation equivariance (uniGradICON, Abdomen CT) (arXiv 2509.23355), claim order 4
Prepared 18 Nov 2026. Nothing has been run. Notebook: `04-reg-uncertainty/*.ipynb` (skeleton, not executed).

## Paper and code
- Title: Uncertainty Estimation for Pretrained Medical Image Registration Models via Transformation Equivariance
- Links: arXiv https://arxiv.org/abs/2509.23355 | OpenReview https://openreview.net/forum?id=vcFcWZeEEC
- Code: NO official code for the method found. Backbone only: https://github.com/uncbiag/uniGradICON, GitHub says Apache-2.0 (setup.cfg classifier says MIT: check), commit 7678cebe39 (15 Oct 2026), version 1.0.6 in setup.cfg, release v1.0.4.

## Headline claim to reproduce (Fig. 5 p.7)
> With pretrained uniGradICON on Learn2Reg Abdomen CT, the translation-perturbation uncertainty map has dataset-mean Pearson correlation with true voxel-wise registration error of about 0.70 (translation GT), 0.71 (affine GT), 0.64 (ANTs-derived real GT) and 0.39 (B-spline deformation GT); correlation is positive in all 32 GT x perturbation x dataset settings, and AURC is below mean error in every setting.

## Falsification criterion (from the hackathon claim list)
> On Learn2Reg Abdomen CT with uniGradICON, the translation-perturbation uncertainty map gives dataset-mean Pearson r clearly below ~0.5 under translation or affine ground truth (e.g. r < 0.4), or non-positive correlation in any setting, or AURC not below the mean error.

## Data
| Dataset | Licence | Size | Download today? |
|---|---|---|---|
| Learn2Reg Abdomen CT-CT (30 train volumes) | CC BY 4.0 | 1.12 GB zip | yes, no login (Luebeck Nextcloud link) |
| Brain MRI (11 repos incl. ADNI, OASIS3, HCP) | DUA | n/a | NO: out of scope |
Weights come with the unigradicon package.

## Minimum compute
Peak ~2.7 GB VRAM (paper Table 2); 12.09 s per pair for 50 translation perturbations on an RTX 4500 Ada; ANTs SyN ground truth for 30 pairs ~35-45 min CPU.
- Colab units: Core claim ~0.4 h GPU; full 16-cell Abdomen grid ~2.2 h GPU => ~12-15 units on L4 (estimate); T4 works too
- Ahmed + agent time: 1.5-2.5 h hands-on (agent plan figure) but the hardest of the four: we implement the method ourselves (estimate)

## Steps
1. Write the synthetic equivariance unit test and the coordinate-frame composition; it must pass first.
2. Download Abdomen CT; build the 4 GT types (translation, affine, B-spline, ANTs real, cache to Drive).
3. Core run: 120 pairs, N=50 translation perturbations; Pearson r per GT type.
4. Compute both ROI definitions (organ union, body mask).
5. Stretch: remaining 3 perturbation families (full 16 cells).

## Success / failure
verified: Pearson r near 0.70/0.71/0.64/0.39 (within ~0.1) on the Abdomen cells. falsified: see criterion (only if the unit test passes, else it is our bug). inconclusive: Brain MRI cells blocked, so the 32-setting statement can only be half tested.

## Risks
- No released code: our implementation may differ (ROI, B-spline parametrisation, ANTs flags). A mismatch is not a falsification unless the unit test passes.
- Brain MRI half of the claim cannot be tested (DUA).
- Coordinate frames of icon_registration ([0,1]^3 at 175^3) vs image-percent perturbations.
- Licence ambiguity of uniGradICON (Apache vs MIT).

## Rules that bind this run
Public HF Space per paper with code, exact versions, paper number and our number, full logs (failed runs too), verdict (verified / falsified / inconclusive), agent trace uploaded to a Hub dataset (redact secrets and paths first). State any scale reduction. Submit by Sun 13 Dec 2026, hour TBD (not published); our own submit-by is Fri 11 Dec. Source: HF org README raw, read 2026-11-21. No paid APIs; Colab units only after Ahmed's yes.
