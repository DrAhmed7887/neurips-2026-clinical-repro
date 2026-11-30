"""Unit tests for the pure helpers in scripts/ (no GPU, no network). NOT RUN when written (21 Nov 2026)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import run_01_medmarks as m1  # noqa: E402
import run_03_ecg_reasoning as m3  # noqa: E402


@pytest.mark.parametrize("smoke", [True, False])
def test_eval_cmd_always_carries_endpoint_port_and_key(smoke):
    cmd = m1.eval_cmd("medgemma-4b-it", 8123, smoke)
    assert "--endpoints-path" in cmd
    assert cmd[cmd.index("--api-base-url") + 1] == "http://127.0.0.1:8123/v1"
    assert cmd[cmd.index("--api-key-var") + 1] == "VLLM_API_KEY"
    assert ("-n" in cmd) == smoke


def test_rollout_means_requires_exactly_three():
    assert m1.rollout_means([0.6, 0.6, 0.6], [0.3, 0.3, 0.3]) == pytest.approx((0.6, 0.3))
    assert m1.rollout_means([0.6] * 4, [0.3] * 3) is None  # 4 would give accuracy > 1.0 when summed / 3
    assert m1.rollout_means([0.6] * 2, [0.3] * 3) is None
    assert m1.rollout_means(None, [0.3] * 3) is None


def _ptbxl(base: Path) -> None:
    (base / "records100").mkdir(parents=True)
    (base / "records500").mkdir()


def test_find_ptbxl_root_direct_and_nested(tmp_path):
    direct = tmp_path / "direct"
    _ptbxl(direct)
    assert m3.find_ptbxl_root(direct) == direct
    nested = tmp_path / "nested"
    inner = nested / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
    _ptbxl(inner)
    assert m3.find_ptbxl_root(nested) == inner
    empty = tmp_path / "empty"
    empty.mkdir()
    assert m3.find_ptbxl_root(empty) is None
    assert m3.find_ptbxl_root(tmp_path / "missing") is None


PAPER = dict(m3.PAPER)


def test_verdict_depth_uses_its_own_tolerance():
    ours = dict(PAPER)
    ours["Depth"] = PAPER["Depth"] + 0.4  # 0.4 on a 0-4 scale; 5 points would pass trivially
    assert m3.decide_verdict(ours, 5.0, 0.2, 0.0, 0.1) == "inconclusive"
    assert m3.decide_verdict(ours, 5.0, 0.5, 0.0, 0.1) == "verified"


def test_verdict_high_unmapped_rate_is_inconclusive():
    assert m3.decide_verdict(dict(PAPER), 5.0, 0.5, 0.0, 0.1) == "verified"
    assert m3.decide_verdict(dict(PAPER), 5.0, 0.5, 0.4, 0.1) == "inconclusive"


def test_verdict_falsified_still_detected():
    ours = dict(PAPER, Completion_Hard=15.0)
    assert m3.decide_verdict(ours, 5.0, 0.5, 0.0, 0.1) == "falsified"


def test_fraction_accuracies_convert_to_percentages_depth_never_scaled():
    # Upstream total.csv (Jwoo5/ecg-reasoning-benchmark@81ed55b, evaluator.py::
    # reduce_metrics) writes every accuracy/rate column as a fraction correct/total
    # in [0,1]; "depth" is depth_avg on the paper's 0-4 scale, NOT a fraction.
    raw = {"Completion_Hard": 0.058, "Depth": 1.52, "IDA": 0.537, "GT_RDA": 0.8748}
    ours = {k: m3.paper_units(k, v) for k, v in raw.items()}
    assert ours["Completion_Hard"] == pytest.approx(5.80)
    assert ours["IDA"] == pytest.approx(53.70)
    assert ours["GT_RDA"] == pytest.approx(87.48)
    assert ours["Depth"] == pytest.approx(1.52)  # NEVER multiplied by 100


def test_paper_units_modes_and_depth_safety():
    assert m3.paper_units("IDA", 0.537) == pytest.approx(53.70)  # auto: fraction in [0,1] -> x100
    assert m3.paper_units("IDA", 53.70) == pytest.approx(53.70)  # auto: >1 cannot be a fraction
    assert m3.paper_units("IDA", 0.537, mode="always") == pytest.approx(53.70)
    assert m3.paper_units("IDA", 53.70, mode="never") == pytest.approx(53.70)
    # Depth is on the 0-4 scale: raw even when it lands in [0,1], and even in mode "always"
    assert m3.paper_units("Depth", 0.5) == pytest.approx(0.5)
    assert m3.paper_units("Depth", 1.52, mode="always") == pytest.approx(1.52)
    assert m3.paper_units("Depth", 1.52, mode="never") == pytest.approx(1.52)
    with pytest.raises(ValueError):
        m3.paper_units("Bogus", 1.0)
    with pytest.raises(ValueError):
        m3.paper_units("IDA", 1.0, mode="bogus")


def test_verdict_after_fraction_to_percent_conversion():
    # The audit's trap (docs/PAPER3_PAPER4_SIGNOFF_AUDIT.md): feeding raw fractions to
    # decide_verdict falsely triggers the GT_RDA-IDA < 20 falsify rule; after the
    # fraction->percent conversion the same numbers verify against the paper.
    raw = {"Completion_Hard": 0.058, "Depth": 1.52, "IDA": 0.537, "GT_RDA": 0.8748}
    assert m3.decide_verdict(raw, 5.0, 0.5, 0.0, 0.1) == "falsified"  # unscaled fractions: wrong
    ours = {k: m3.paper_units(k, v) for k, v in raw.items()}
    assert m3.decide_verdict(ours, 5.0, 0.5, 0.0, 0.1) == "verified"
