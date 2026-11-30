"""Paper 4: registration uncertainty via transformation equivariance (arXiv 2509.23355).

NOT RUN, and NOT COMPLETE: this script runs the gates (GPU, CPU equivariance test, data
layout) and then stops with a clear message. PLAN-reg-uncertainty.md says there is NO official
code for the method and does not specify the pieces below, so writing them now would mean
inventing them (ROI definition, B-spline parametrisation, ANTs flags, coordinate frames):
  1. compose_field(tau, phi) on uniGradICON's [0,1]^3 maps at 175^3
  2. the four ground-truth builders (translation, affine, 2x B-spline, ANTs real)
  3. the per-pair loop (N=50 translations, u = sqrt(trace S), error inside both ROIs, Pearson r)
Blocker for Ahmed: choose and sign off those three definitions (Sec. 3.3 / App. C.1-C.2 of the
paper), then fill `run_core` below. Until then no result and no verdict file is produced.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import _common as c

SEED = 42  # notebook skeleton + test_repo_schema.py: "Seed 42"
N_PERTURB = 50  # PLAN step 3
EXPECTED_VOLUMES = 30  # PLAN data table: 30 training volumes
PAPER = {"translation_GT": 0.70, "affine_GT": 0.71, "ANTs_real_GT": 0.64, "bspline_GT": 0.39}  # Fig. 5 p.7


def run_core(data_dir: pathlib.Path) -> None:
    raise NotImplementedError(
        "Paper-4 core loop is not implemented: PLAN has no released code for the method and leaves "
        "ROI, B-spline parametrisation, ANTs flags and coordinate frames open. See module docstring.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="unzipped Learn2Reg AbdomenCTCT folder (imagesTr/, labelsTr/)")
    ap.add_argument("--scale-reduction", required=True)
    a = ap.parse_args()

    c.require_cuda(4)  # PLAN: peak ~2.7 GB VRAM
    c.run([sys.executable, "-m", "pytest", "-q", str(c.ROOT / "tests" / "test_equivariance.py")], "reg_uncertainty_unit_test")
    data = pathlib.Path(a.data_dir)
    images = sorted((data / "imagesTr").glob("*.nii.gz")) if (data / "imagesTr").is_dir() else []
    if len(images) < EXPECTED_VOLUMES:
        c.die(f"{data}/imagesTr has {len(images)} volumes, expected {EXPECTED_VOLUMES} (Learn2Reg Abdomen CT-CT, CC BY 4.0). "
              "PLAN: layout unverified until first run.")
    if not (data / "labelsTr").is_dir():
        c.die(f"{data}/labelsTr missing (needed for the 13-organ ROI).")
    c.freeze_versions("reg_uncertainty")
    run_core(data)


if __name__ == "__main__":
    main()
