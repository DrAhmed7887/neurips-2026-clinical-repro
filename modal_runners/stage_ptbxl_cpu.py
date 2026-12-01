"""CPU-only: stage PTB-XL v1.0.3 (CC BY 4.0) onto the `repro-artifacts` Modal Volume.

Paper 3 (ECG-Reasoning-Benchmark) needs records100/ and records500/ under
/artifacts/datasets/ptb-xl-1.0.3/. This app downloads the PhysioNet zip once, hashes it,
extracts it, writes MANIFEST.json and commits the volume. It never requests a GPU.

Default is --dry-run: prints the plan and makes ZERO Modal calls. Only --confirm-cpu
touches Modal (same safety pattern as verify_persistence_t1_t7.py). The app is
ephemeral (one-shot, never deployed or served).

Usage:
  python3 -m modal_runners.stage_ptbxl_cpu                         # dry-run plan (default)
  python3 -m modal_runners.stage_ptbxl_cpu --confirm-cpu           # real CPU-only staging
  python3 -m modal_runners.stage_ptbxl_cpu --confirm-cpu --force   # re-download even if present
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import pathlib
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

PTBXL_URL = ("https://physionet.org/static/published-projects/ptb-xl/"
             "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip")
DATASET_NAME = "ptb-xl-1.0.3"
DATASETS_SUBDIR = "datasets"
CPU_TIMEOUT_S = 1200


def dataset_dir(root: "str | pathlib.Path") -> pathlib.Path:
    return pathlib.Path(root) / DATASETS_SUBDIR / DATASET_NAME


def is_staged(target: pathlib.Path) -> bool:
    return (target / "records100").is_dir() and (target / "records500").is_dir()


def count_files(d: pathlib.Path) -> int:
    return sum(1 for p in d.rglob("*") if p.is_file())


def download(url: str, dest: pathlib.Path, chunk: int = 1 << 20) -> str:
    """Stream url to dest; return the SHA256 of the bytes written."""
    h = hashlib.sha256()
    req = urllib.request.Request(url, headers={"User-Agent": "repro-stage-ptbxl"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as fh:  # noqa: S310
        while True:
            buf = resp.read(chunk)
            if not buf:
                break
            h.update(buf)
            fh.write(buf)
    return h.hexdigest()


def extract_flat(zip_path: pathlib.Path, target: pathlib.Path) -> None:
    """Extract so records100/ and records500/ sit directly under target (handles one nested top folder)."""
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        tmp_p = pathlib.Path(tmp)
        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.namelist():  # zip-slip guard
                if not (tmp_p / member).resolve().is_relative_to(tmp_p.resolve()):
                    raise ValueError(f"unsafe path in zip: {member!r}")
            zf.extractall(tmp_p)
        src = tmp_p
        if not is_staged(src):
            nested = [d for d in sorted(tmp_p.iterdir()) if d.is_dir() and is_staged(d)]
            if len(nested) != 1:
                raise RuntimeError("zip has no records100/ + records500/ (directly or in one nested folder)")
            src = nested[0]
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(src), str(target))


def stage(root: "str | pathlib.Path", url: str = PTBXL_URL, force: bool = False,
          commit: Optional[Any] = None) -> Dict[str, Any]:
    """Idempotent staging over a directory (the volume mount, or a temp dir in tests)."""
    target = dataset_dir(root)
    if is_staged(target) and not force:
        manifest = target / "MANIFEST.json"
        existing = json.loads(manifest.read_text()) if manifest.exists() else {}
        return {"skipped": True, "reason": "records100/ and records500/ already present", "manifest": existing}
    target.parent.mkdir(parents=True, exist_ok=True)
    zip_path = target.parent / f"{DATASET_NAME}.zip"
    try:
        sha = download(url, zip_path)
        extract_flat(zip_path, target)
    finally:
        zip_path.unlink(missing_ok=True)
    manifest = {
        "url": url,
        "sha256": sha,
        "records100_count": count_files(target / "records100"),
        "records500_count": count_files(target / "records500"),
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
    app = modal.App("hack-hf-neurips-repro-stage-ptbxl-cpu")
    vol = modal.Volume.from_name(c.ARTIFACTS_VOLUME, create_if_missing=True)

    @app.function(image=image, timeout=CPU_TIMEOUT_S, retries=0, serialized=True,
                  volumes={c.ARTIFACTS_MOUNT: vol})
    def stage_remote(url: str, force: bool) -> Dict[str, Any]:
        from modal_runners import stage_ptbxl_cpu as s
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
        "url": args.url,
        "target": str(dataset_dir(c.ARTIFACTS_MOUNT)),
        "force": bool(args.force),
        "steps": ["skip if records100/ + records500/ exist (unless --force)", "stream zip + SHA256",
                  "extract flat (handle nested top folder)", "delete zip", "write MANIFEST.json",
                  "volume.commit()", "print manifest"],
        "note": "plan-only: no Modal call was made. Re-run with --confirm-cpu to stage the dataset.",
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="CPU-only PTB-XL staging onto repro-artifacts; dry-run by default.")
    ap.add_argument("--dry-run", action="store_true", help="plan only (default without --confirm-cpu)")
    ap.add_argument("--confirm-cpu", action="store_true", help="really call Modal (CPU only, no GPU)")
    ap.add_argument("--force", action="store_true", help="re-download even if already staged")
    ap.add_argument("--url", default=PTBXL_URL, help="PTB-XL zip URL")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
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
