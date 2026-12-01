"""CPU-only: stage Learn2Reg AbdomenCTCT (CC-BY-4.0) onto the `repro-artifacts` Modal Volume.

Paper 4 (arXiv 2509.23355, registration uncertainty) needs Learn2Reg Abdomen CT-CT
(imagesTr/ and labelsTr/, >= 30 volumes each) under /artifacts/datasets/abdomen-ctct/.
Brain MRI / DUA-gated datasets are strictly banned.

This app streams the Luebeck Nextcloud zip once, hashes it, validates every zip
member against zip-slip and Brain MRI/DUA paths, extracts flat, verifies >= 30
volumes in imagesTr/ and labelsTr/, deletes the zip, writes MANIFEST.json, and
commits the volume. It never requests a GPU.

Default is --dry-run: prints the plan and makes ZERO Modal calls. Only --confirm-cpu
touches Modal. The app is ephemeral (one-shot, never deployed or served).

Usage:
  python3 -m modal_runners.stage_abdomen_ct_cpu                         # dry-run plan (default)
  python3 -m modal_runners.stage_abdomen_ct_cpu --confirm-cpu           # real CPU-only staging
  python3 -m modal_runners.stage_abdomen_ct_cpu --confirm-cpu --force   # re-download even if present
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import pathlib
import re
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from typing import Any, Dict, List, Optional

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from modal_runners import common as c  # noqa: E402

ABDOMEN_CT_URL = "https://cloud.imi.uni-luebeck.de/s/32WaSRaTnFk2JeT/download/AbdomenCTCT.zip"
DATASET_NAME = "abdomen-ctct"
DATASETS_SUBDIR = "datasets"
CPU_TIMEOUT_S = 1800
MIN_VOLUMES = 30

# Strict DUA ban: Learn2Reg Abdomen CT-CT ONLY (no Brain MRI / IXI / OASIS / ADNI / HCP / DUA).
BANNED_PATH_TOKENS = ("brain", "mri", "oasis", "ixi", "adni", "hcp", "dua")
BANNED_PATH_SUBSTRINGS = ("brain", "oasis", "adni")


def dataset_dir(root: "str | pathlib.Path") -> pathlib.Path:
    return pathlib.Path(root) / DATASETS_SUBDIR / DATASET_NAME


def check_abdomen_ct_only_path(value: str, label: str = "path") -> str:
    """Reject any Brain MRI / IXI / OASIS / ADNI / HCP / DUA path or URL."""
    raw = (value or "").lower()
    tokens = set(re.findall(r"[a-z]+", raw))
    token_hits = [t for t in BANNED_PATH_TOKENS if t in tokens]
    sub_hits = [s for s in BANNED_PATH_SUBSTRINGS if s in raw]
    hits = sorted(set(token_hits + sub_hits))
    if hits:
        raise ValueError(
            f"Abdomen CT-CT ONLY (strict DUA ban): {label} {value!r} matches banned term(s) {hits}"
        )
    return value


def volume_files(d: pathlib.Path) -> List[pathlib.Path]:
    """Return sorted NIfTI volume files directly inside `d`, ignoring AppleDouble files."""
    if not d.is_dir():
        return []
    return sorted(
        p for p in d.iterdir()
        if p.is_file()
        and not p.name.startswith("._")
        and (p.name.endswith(".nii.gz") or p.name.endswith(".nii"))
    )


def is_staged(target: pathlib.Path) -> bool:
    return (
        len(volume_files(target / "imagesTr")) >= MIN_VOLUMES
        and len(volume_files(target / "labelsTr")) >= MIN_VOLUMES
    )


def download(url: str, dest: pathlib.Path, chunk: int = 1 << 20) -> str:
    """Stream url to dest; return the SHA256 of the bytes written."""
    check_abdomen_ct_only_path(url, label="url")
    h = hashlib.sha256()
    req = urllib.request.Request(url, headers={"User-Agent": "repro-stage-abdomen-ct"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as fh:  # noqa: S310
        while True:
            buf = resp.read(chunk)
            if not buf:
                break
            h.update(buf)
            fh.write(buf)
    return h.hexdigest()


def extract_flat(zip_path: pathlib.Path, target: pathlib.Path) -> None:
    """Extract so imagesTr/ and labelsTr/ sit directly under target (handles one nested top folder)."""
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        tmp_p = pathlib.Path(tmp)
        tmp_resolved = tmp_p.resolve()
        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.namelist():
                if member.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", member):
                    raise ValueError(f"unsafe path in zip: {member!r}")
                if not (tmp_p / member).resolve().is_relative_to(tmp_resolved):
                    raise ValueError(f"unsafe path in zip: {member!r}")
                check_abdomen_ct_only_path(member, label="zip member")
            zf.extractall(tmp_p)
        src = tmp_p
        if not ((src / "imagesTr").is_dir() and (src / "labelsTr").is_dir()):
            nested = [
                d for d in sorted(tmp_p.iterdir())
                if d.is_dir()
                and d.name != "__MACOSX"
                and (d / "imagesTr").is_dir()
                and (d / "labelsTr").is_dir()
            ]
            if len(nested) != 1:
                raise RuntimeError("zip has no imagesTr/ + labelsTr/ (directly or in one nested folder)")
            src = nested[0]
        n_img = len(volume_files(src / "imagesTr"))
        n_lbl = len(volume_files(src / "labelsTr"))
        if n_img < MIN_VOLUMES or n_lbl < MIN_VOLUMES:
            raise ValueError(
                f"expected >= {MIN_VOLUMES} volumes in imagesTr and labelsTr, got {n_img} and {n_lbl}"
            )
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(src), str(target))


def stage(root: "str | pathlib.Path", url: str = ABDOMEN_CT_URL, force: bool = False,
          commit: Optional[Any] = None) -> Dict[str, Any]:
    """Idempotent staging over a directory (the volume mount, or a temp dir in tests)."""
    check_abdomen_ct_only_path(url, label="url")
    target = dataset_dir(root)
    if is_staged(target) and not force:
        manifest = target / "MANIFEST.json"
        existing = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
        return {
            "skipped": True,
            "reason": f"imagesTr/ and labelsTr/ already present with >= {MIN_VOLUMES} volumes",
            "manifest": existing,
        }
    target.parent.mkdir(parents=True, exist_ok=True)
    zip_path = target.parent / f"{DATASET_NAME}.zip"
    try:
        sha = download(url, zip_path)
        extract_flat(zip_path, target)
    finally:
        zip_path.unlink(missing_ok=True)
    manifest = {
        "dataset": DATASET_NAME,
        "license": "CC-BY-4.0",
        "url": url,
        "sha256": sha,
        "imagesTr_count": len(volume_files(target / "imagesTr")),
        "labelsTr_count": len(volume_files(target / "labelsTr")),
        "imagesTs_count": len(volume_files(target / "imagesTs")),
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    (target / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if commit is not None:
        commit()
    return {"skipped": False, "manifest": manifest}


def build_app():
    """Ephemeral CPU-only app: one function, repro-artifacts at /artifacts. No GPU is requested anywhere."""
    modal = c.load_modal()
    image = (modal.Image.debian_slim(python_version=c.container_python_version())
             .add_local_python_source("modal_runners"))
    app = modal.App("hack-hf-neurips-repro-stage-abdomen-ct-cpu")
    vol = modal.Volume.from_name(c.ARTIFACTS_VOLUME, create_if_missing=True)

    @app.function(image=image, timeout=CPU_TIMEOUT_S, retries=0, serialized=True,
                  volumes={c.ARTIFACTS_MOUNT: vol})
    def stage_remote(url: str, force: bool) -> Dict[str, Any]:
        from modal_runners import stage_abdomen_ct_cpu as s
        vol.reload()
        return s.stage(c.ARTIFACTS_MOUNT, url=url, force=force, commit=vol.commit)

    return app, stage_remote


def plan(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "mode": "dry-run",
        "gpu": None,
        "timeout_s": CPU_TIMEOUT_S,
        "retries": 0,
        "volume": c.ARTIFACTS_VOLUME,
        "mount": c.ARTIFACTS_MOUNT,
        "dataset": DATASET_NAME,
        "license": "CC-BY-4.0",
        "url": args.url,
        "target": str(dataset_dir(c.ARTIFACTS_MOUNT)),
        "min_volumes": MIN_VOLUMES,
        "force": bool(args.force),
        "steps": [
            f"skip if imagesTr/ + labelsTr/ have >= {MIN_VOLUMES} volumes each (unless --force)",
            "stream zip + SHA256 (reject Brain MRI / DUA paths)",
            "extract flat (handle nested top folder, reject zip-slip / Brain MRI paths)",
            f"verify >= {MIN_VOLUMES} volumes in imagesTr/ and labelsTr/",
            "delete zip",
            "write MANIFEST.json",
            "volume.commit()",
            "print manifest",
        ],
        "note": "plan-only: no Modal call was made. Re-run with --confirm-cpu to stage the dataset.",
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="CPU-only Learn2Reg AbdomenCTCT staging onto repro-artifacts; dry-run by default."
    )
    ap.add_argument("--dry-run", action="store_true", help="plan only (default without --confirm-cpu)")
    ap.add_argument("--confirm-cpu", action="store_true", help="really call Modal (CPU only, no GPU)")
    ap.add_argument("--force", action="store_true", help="re-download even if already staged")
    ap.add_argument("--url", default=ABDOMEN_CT_URL, help="Learn2Reg AbdomenCTCT zip URL")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    check_abdomen_ct_only_path(args.url, label="url")
    if not args.confirm_cpu or args.dry_run:
        print(json.dumps(plan(args), indent=2, sort_keys=True))
        return 0
    app, stage_remote = build_app()
    with app.run():
        result = stage_remote.remote(args.url, bool(args.force))
    print(json.dumps(result.get("manifest", result), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
