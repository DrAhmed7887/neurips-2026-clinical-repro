"""Unit tests for modal_runners/stage_abdomen_ct_cpu.py.
No network, no GPU, no Modal calls."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from modal_runners import stage_abdomen_ct_cpu as sa  # noqa: E402


def _abdomen_zip(path: Path, prefix: str = "", n_train: int = 30, n_test: int = 2,
                 extra_members: dict[str, bytes] | None = None) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        for i in range(1, n_train + 1):
            zf.writestr(f"{prefix}imagesTr/AbdomenCTCT_{i:04d}_0000.nii.gz", f"img-{i}")
            zf.writestr(f"{prefix}labelsTr/AbdomenCTCT_{i:04d}.nii.gz", f"lbl-{i}")
        for i in range(1, n_test + 1):
            zf.writestr(f"{prefix}imagesTs/AbdomenCTCT_{n_train + i:04d}_0000.nii.gz", f"ts-{i}")
        zf.writestr(f"{prefix}dataset.json", json.dumps({"name": "AbdomenCTCT"}))
        for name, content in (extra_members or {}).items():
            zf.writestr(name, content)


def test_dry_run_default_prints_plan_without_modal(capsys, monkeypatch):
    monkeypatch.setattr(sa.c, "load_modal", lambda: pytest.fail("dry-run must not load Modal"))
    assert sa.main([]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["mode"] == "dry-run"
    assert plan["gpu"] is None
    assert plan["timeout_s"] == 1800
    assert plan["retries"] == 0
    assert plan["volume"] == sa.c.ARTIFACTS_VOLUME
    assert plan["mount"] == sa.c.ARTIFACTS_MOUNT
    assert plan["target"] == "/artifacts/datasets/abdomen-ctct"
    assert plan["url"] == sa.ABDOMEN_CT_URL


def test_dry_run_flag_overrides_confirm_cpu(monkeypatch):
    monkeypatch.setattr(sa.c, "load_modal", lambda: pytest.fail("--dry-run must not load Modal"))
    assert sa.main(["--confirm-cpu", "--dry-run"]) == 0


def test_source_requests_no_gpu():
    src = (ROOT / "modal_runners" / "stage_abdomen_ct_cpu.py").read_text(encoding="utf-8")
    assert "gpu=" not in src
    assert "timeout=CPU_TIMEOUT_S" in src
    assert sa.CPU_TIMEOUT_S == 1800
    assert "retries=0" in src


@pytest.mark.parametrize("prefix", ["", "AbdomenCTCT/"])
def test_stage_flat_and_nested_zip_manifest_and_idempotent(tmp_path, prefix):
    z = tmp_path / "src.zip"
    _abdomen_zip(z, prefix=prefix, n_train=30, n_test=2)
    vol = tmp_path / "vol"
    commits = []
    res = sa.stage(vol, url=z.as_uri(), commit=lambda: commits.append(1))
    target = vol / "datasets" / "abdomen-ctct"
    assert (target / "imagesTr").is_dir() and (target / "labelsTr").is_dir()
    assert not (vol / "datasets" / "abdomen-ctct.zip").exists()
    m = json.loads((target / "MANIFEST.json").read_text(encoding="utf-8"))
    assert set(m) == {
        "dataset", "license", "url", "sha256",
        "imagesTr_count", "labelsTr_count", "imagesTs_count", "created_at",
    }
    assert m["dataset"] == "abdomen-ctct"
    assert m["license"] == "CC-BY-4.0"
    assert m["imagesTr_count"] == 30
    assert m["labelsTr_count"] == 30
    assert m["imagesTs_count"] == 2
    assert len(m["sha256"]) == 64
    assert res["skipped"] is False and commits == [1]

    again = sa.stage(vol, url="file:///does-not-exist.zip")
    assert again["skipped"] is True
    assert again["manifest"] == m


def test_zip_slip_is_rejected(tmp_path):
    z = tmp_path / "evil.zip"
    _abdomen_zip(z, extra_members={"../evil.txt": b"x"})
    with pytest.raises(ValueError, match="unsafe path"):
        sa.stage(tmp_path / "vol", url=z.as_uri())


@pytest.mark.parametrize("bad_member", [
    "BrainMRI/sub_01.nii.gz",
    "AbdomenCTCT/imagesTr/brain_0001.nii.gz",
    "oasis3/scan.nii.gz",
    "ixi/IXI012-T1.nii.gz",
    "ADNI/vol.nii.gz",
    "HCP/t1w.nii.gz",
    "dua_gated/scan.nii.gz",
])
def test_brain_mri_paths_in_zip_rejected(tmp_path, bad_member):
    z = tmp_path / "bad_data.zip"
    _abdomen_zip(z, extra_members={bad_member: b"x"})
    with pytest.raises(ValueError, match="Abdomen CT-CT ONLY"):
        sa.stage(tmp_path / "vol", url=z.as_uri())


def test_brain_mri_url_rejected_in_main():
    with pytest.raises(ValueError, match="Abdomen CT-CT ONLY"):
        sa.main(["--url", "https://example.com/OASIS3_brain_mri.zip"])


def test_insufficient_volumes_rejected(tmp_path):
    z = tmp_path / "short.zip"
    _abdomen_zip(z, n_train=29)
    with pytest.raises(ValueError, match="expected >= 30"):
        sa.stage(tmp_path / "vol", url=z.as_uri())
