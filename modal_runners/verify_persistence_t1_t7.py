"""CPU-only verification of the Modal Volume persistence contract (T1-T7).

Run this ONCE, cheaply, before any GPU card relies on `repro-artifacts` / `hf-model-cache`.
It never requests a GPU. Default is --dry-run: it prints the 7-step plan and makes ZERO
Modal calls. Only `--confirm-cpu` touches Modal (a few CPU seconds on two scratch volumes
named `<prefix>-artifacts` / `<prefix>-hf`, never the real ones).

  T1  mount & write          a writer container writes a file into the volume and commits
  T2  commit/reload          a DIFFERENT container (reader function) reloads and reads it back
  T3  crash recovery         writer commits a checkpoint, writes more, then crashes; the
                             committed checkpoint must survive for the next container
  T4  download + hash        the driver downloads the file from the volume and checks sha256
  T5  resumable folder       common.remote_execute: COMPLETED guard (refuse, then --force-rerun)
  T6  offline cache read     HF_HUB_OFFLINE=1 reads a seeded cache entry, and a missing repo
                             fails (proves no network fallback)
  T7  kill-and-resume        row writer killed mid-run, resumed: no duplicate or lost rows

The step bodies are plain functions over a directory, so `simulate_locally()` exercises the
same logic on a temp dir (used by tests/test_modal_v164.py) with no Modal at all.

Usage:
  python3 -m modal_runners.verify_persistence_t1_t7                 # dry-run plan (default)
  python3 -m modal_runners.verify_persistence_t1_t7 --confirm-cpu   # real CPU-only check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from modal_runners import common as c  # noqa: E402

DEFAULT_PREFIX = "persist-test-t1t7"
CPU_TIMEOUT_S = 300
CRASH_MARKER = "SIMULATED_CRASH"
T1_PAYLOAD = "t1 persistence payload: written by the writer container\n" * 64
T6_REPO = "repro/t6-tiny"      # seeded cache entry (folder models--repro--t6-tiny)
T6_REVISION = "0123456789abcdef0123456789abcdef01234567"
T7_TOTAL = 10
T7_CRASH_AFTER = 5

STEPS: List[Dict[str, str]] = [
    {"id": "T1", "title": "mount & write", "where": "writer container"},
    {"id": "T2", "title": "commit/reload across containers", "where": "reader container"},
    {"id": "T3", "title": "crash recovery checkpoint commit", "where": "writer crash, reader verify"},
    {"id": "T4", "title": "volume download + hash check", "where": "driver"},
    {"id": "T5", "title": "resumable folder + COMPLETED guard", "where": "writer container"},
    {"id": "T6", "title": "HF_HUB_OFFLINE=1 cache read", "where": "reader container"},
    {"id": "T7", "title": "kill-and-resume without duplicate rows", "where": "writer crash, reader resume"},
]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Step bodies: pure functions over a directory (the volume mount, or a temp dir in tests)
# ---------------------------------------------------------------------------

def t1_write(root: pathlib.Path) -> Dict[str, Any]:
    d = root / "t1"
    d.mkdir(parents=True, exist_ok=True)
    (d / "hello.txt").write_text(T1_PAYLOAD, encoding="utf-8")
    return {"ok": True, "path": "t1/hello.txt", "sha256": sha256_text(T1_PAYLOAD)}


def t2_read(root: pathlib.Path, expected_sha: str) -> Dict[str, Any]:
    p = root / "t1" / "hello.txt"
    if not p.exists():
        return {"ok": False, "error": "t1/hello.txt not visible after commit/reload"}
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    return {"ok": got == expected_sha, "sha256": got}


def t3_write_checkpoint(root: pathlib.Path) -> Dict[str, Any]:
    """Writes checkpoint 1 (to be committed). Checkpoint 2 is written AFTER the commit."""
    d = root / "t3"
    d.mkdir(parents=True, exist_ok=True)
    (d / "checkpoint_1.json").write_text(json.dumps({"step": 1}), encoding="utf-8")
    return {"ok": True}


def t3_write_uncommitted(root: pathlib.Path) -> None:
    (root / "t3" / "checkpoint_2.json").write_text(json.dumps({"step": 2}), encoding="utf-8")


def t3_verify(root: pathlib.Path) -> Dict[str, Any]:
    ck1 = (root / "t3" / "checkpoint_1.json").exists()
    ck2 = (root / "t3" / "checkpoint_2.json").exists()
    # ok means only the committed checkpoint is guaranteed; ck2 is reported, not required
    return {"ok": ck1, "committed_checkpoint_survived": ck1, "uncommitted_write_survived": ck2}


def t5_resumable(root: pathlib.Path, volumes: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """COMPLETED guard via the real remote_execute path, with a trivial CPU command."""
    cmd = [sys.executable, "-c", "print('t5 ok')"]
    kw: Dict[str, Any] = dict(run_id="t5-run", artifacts_root=root, cwd=str(root), volumes=volumes,
                              include_pip_freeze=False, checkpoint_interval_s=3600)
    first = c.remote_execute("t5", cmd, **kw)
    marker = c.is_completed(c.run_dir_for("t5", "t5-run", root))
    second = c.remote_execute("t5", cmd, **kw)           # must refuse: COMPLETED exists
    forced = c.remote_execute("t5", cmd, force_rerun=True, **kw)
    ok = (first["returncode"] == 0 and marker
          and second["returncode"] == c.EXIT_ALREADY_COMPLETED and second["environment"] is None
          and forced["returncode"] == 0)
    return {"ok": ok, "first_rc": first["returncode"], "completed_marker": marker,
            "second_rc": second["returncode"], "forced_rc": forced["returncode"]}


def t6_seed_cache(hf_root: pathlib.Path) -> pathlib.Path:
    """Seed a minimal Hugging Face hub cache entry (stdlib only)."""
    repo = hf_root / "hub" / ("models--" + T6_REPO.replace("/", "--"))
    snap = repo / "snapshots" / T6_REVISION
    snap.mkdir(parents=True, exist_ok=True)
    (repo / "refs").mkdir(parents=True, exist_ok=True)
    (repo / "refs" / "main").write_text(T6_REVISION, encoding="utf-8")
    (snap / "config.json").write_text(json.dumps({"t6": "cached"}), encoding="utf-8")
    return snap / "config.json"


_T6_READER = (
    "import sys\n"
    "from huggingface_hub import hf_hub_download\n"
    "print(hf_hub_download(sys.argv[1], 'config.json'))\n"
)


def t6_offline_read(hf_root: pathlib.Path) -> Dict[str, Any]:
    """With HF_HUB_OFFLINE=1 the seeded entry reads and an uncached repo fails (no network)."""
    t6_seed_cache(hf_root)
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HOME=str(hf_root))
    env.pop("HF_HUB_CACHE", None)
    hit = subprocess.run([sys.executable, "-c", _T6_READER, T6_REPO], env=env,
                         capture_output=True, text=True, timeout=120)
    if "No module named 'huggingface_hub'" in hit.stderr:
        return {"ok": False, "skipped": True, "error": "huggingface_hub not installed here"}
    miss = subprocess.run([sys.executable, "-c", _T6_READER, "repro/not-cached"], env=env,
                          capture_output=True, text=True, timeout=120)
    ok = hit.returncode == 0 and "config.json" in hit.stdout and miss.returncode != 0
    return {"ok": ok, "cached_read_rc": hit.returncode, "uncached_read_rc": miss.returncode}


def _load_rows(path: pathlib.Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break  # torn final line from a kill: drop it and everything after
    return rows


def t7_process_rows(root: pathlib.Path, total: int = T7_TOTAL, crash_after: Optional[int] = None,
                    on_checkpoint: Optional[Callable[[], None]] = None) -> Dict[str, Any]:
    """Idempotent row writer: resumes from results.jsonl, never re-emits a finished row id."""
    d = root / "t7"
    d.mkdir(parents=True, exist_ok=True)
    path = d / "results.jsonl"
    done = _load_rows(path)
    # rewrite only the valid prefix so a torn line cannot corrupt the resumed file
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in done), encoding="utf-8")
    seen = {r["id"] for r in done}
    written = 0
    with open(path, "a", encoding="utf-8") as fh:
        for i in range(total):
            if i in seen:
                continue
            fh.write(json.dumps({"id": i, "value": i * i}, sort_keys=True) + "\n")
            fh.flush()
            written += 1
            if on_checkpoint:
                on_checkpoint()  # volume commit after each row: the checkpoint cadence under test
            if crash_after is not None and written >= crash_after:
                raise RuntimeError(f"{CRASH_MARKER}: killed after {written} new rows")
    return {"ok": True, "skipped_existing": len(seen), "written": written}


def t7_verify(root: pathlib.Path, total: int = T7_TOTAL) -> Dict[str, Any]:
    ids = [r["id"] for r in _load_rows(root / "t7" / "results.jsonl")]
    return {"ok": sorted(ids) == list(range(total)), "rows": len(ids), "unique": len(set(ids))}


# ---------------------------------------------------------------------------
# Local simulation (no Modal): same step bodies on a temp dir
# ---------------------------------------------------------------------------

def simulate_locally(root: "str | pathlib.Path") -> Dict[str, Dict[str, Any]]:
    root = pathlib.Path(root)
    art, hf = root / "artifacts", root / "hf"
    art.mkdir(parents=True, exist_ok=True)
    hf.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Dict[str, Any]] = {}
    out["T1"] = t1_write(art)
    out["T2"] = t2_read(art, out["T1"]["sha256"])
    t3_write_checkpoint(art)
    t3_write_uncommitted(art)
    out["T3"] = t3_verify(art)
    data = (art / "t1" / "hello.txt").read_bytes()  # T4 stand-in: no download locally
    out["T4"] = {"ok": hashlib.sha256(data).hexdigest() == out["T1"]["sha256"]}
    out["T5"] = t5_resumable(art)
    out["T6"] = t6_offline_read(hf)
    try:
        t7_process_rows(art, crash_after=T7_CRASH_AFTER)
        out["T7"] = {"ok": False, "error": "crash was not raised"}
    except RuntimeError as exc:
        if CRASH_MARKER not in str(exc):
            raise
        resumed = t7_process_rows(art)
        out["T7"] = {**t7_verify(art), "resumed": resumed}
    return out


# ---------------------------------------------------------------------------
# Modal wiring (only reached with --confirm-cpu)
# ---------------------------------------------------------------------------

def build_app(prefix: str):
    """Two CPU-only functions (distinct containers) over two scratch volumes. No GPU is requested anywhere."""
    modal = c.load_modal()
    image = (modal.Image.debian_slim(python_version=c.container_python_version())
             .pip_install("huggingface_hub")
             .add_local_python_source("modal_runners"))
    app = modal.App(f"{prefix}-app")
    art_vol = modal.Volume.from_name(f"{prefix}-artifacts", create_if_missing=True)
    hf_vol = modal.Volume.from_name(f"{prefix}-hf", create_if_missing=True)
    mounts = {c.ARTIFACTS_MOUNT: art_vol, c.HF_CACHE_MOUNT: hf_vol}
    vols = {"artifacts": art_vol, "hf": hf_vol}

    def _dispatch(step: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        from modal_runners import verify_persistence_t1_t7 as v
        art, hf = pathlib.Path(c.ARTIFACTS_MOUNT), pathlib.Path(c.HF_CACHE_MOUNT)
        if step == "T1":
            r = v.t1_write(art)
            art_vol.commit()
            return r
        if step == "T2":
            art_vol.reload()
            return v.t2_read(art, payload["sha256"])
        if step == "T3_crash":
            v.t3_write_checkpoint(art)
            art_vol.commit()          # checkpoint 1 is durable
            v.t3_write_uncommitted(art)
            raise RuntimeError(f"{v.CRASH_MARKER}: T3 writer crashed before the second commit")
        if step == "T3_verify":
            art_vol.reload()
            return v.t3_verify(art)
        if step == "T5":
            return v.t5_resumable(art, volumes={"artifacts": art_vol})
        if step == "T6":
            r = v.t6_offline_read(hf)
            hf_vol.commit()
            return r
        if step == "T7_crash":
            v.t7_process_rows(art, crash_after=v.T7_CRASH_AFTER, on_checkpoint=art_vol.commit)
            return {"ok": False, "error": "crash was not raised"}
        if step == "T7_resume":
            art_vol.reload()
            r = v.t7_process_rows(art, on_checkpoint=art_vol.commit)
            art_vol.commit()
            return {**v.t7_verify(art), "resumed": r}
        raise ValueError(f"unknown step {step}")

    @app.function(image=image, timeout=CPU_TIMEOUT_S, retries=0, serialized=True, volumes=mounts)
    def writer_step(step: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        return _dispatch(step, payload)

    @app.function(image=image, timeout=CPU_TIMEOUT_S, retries=0, serialized=True, volumes=mounts)
    def reader_step(step: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        return _dispatch(step, payload)

    return app, writer_step, reader_step, art_vol


def _expect_crash(call: Callable[[], Any]) -> Dict[str, Any]:
    try:
        call()
    except Exception as exc:
        return {"ok": CRASH_MARKER in str(exc), "crash": str(exc)[:200]}
    return {"ok": False, "error": "expected the simulated crash, none raised"}


def run_cpu_check(prefix: str) -> Dict[str, Dict[str, Any]]:
    app, writer, reader, art_vol = build_app(prefix)
    out: Dict[str, Dict[str, Any]] = {}
    with app.run():
        out["T1"] = writer.remote("T1", {})
        out["T2"] = reader.remote("T2", {"sha256": out["T1"]["sha256"]})
        crash = _expect_crash(lambda: writer.remote("T3_crash", {}))
        out["T3"] = {**reader.remote("T3_verify", {}), "crash_raised": crash["ok"]}
        out["T3"]["ok"] = bool(out["T3"]["ok"] and crash["ok"])
        data = b"".join(art_vol.read_file("t1/hello.txt"))
        out["T4"] = {"ok": hashlib.sha256(data).hexdigest() == out["T1"]["sha256"], "bytes": len(data)}
        out["T5"] = writer.remote("T5", {})
        out["T6"] = reader.remote("T6", {})
        crash7 = _expect_crash(lambda: writer.remote("T7_crash", {}))
        out["T7"] = reader.remote("T7_resume", {})
        out["T7"]["ok"] = bool(out["T7"]["ok"] and crash7["ok"])
    return out


def plan(prefix: str) -> Dict[str, Any]:
    return {
        "mode": "dry-run",
        "steps": STEPS,
        "scratch_volumes": [f"{prefix}-artifacts", f"{prefix}-hf"],
        "gpu": None,
        "timeout_s_per_call": CPU_TIMEOUT_S,
        "note": "plan-only: no Modal call was made. Re-run with --confirm-cpu for the CPU-only check.",
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="CPU-only Modal Volume persistence check (T1-T7); dry-run by default.")
    ap.add_argument("--dry-run", action="store_true", help="plan only (default without --confirm-cpu)")
    ap.add_argument("--confirm-cpu", action="store_true",
                    help="really call Modal (CPU only, scratch volumes, a few seconds)")
    ap.add_argument("--volume-prefix", default=DEFAULT_PREFIX,
                    help=f"scratch volume name prefix (default {DEFAULT_PREFIX})")
    ap.add_argument("--local-simulation", action="store_true",
                    help="run the same steps on a temp dir, no Modal at all")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.local_simulation:
        with tempfile.TemporaryDirectory() as tmp:
            report = simulate_locally(tmp)
    elif args.confirm_cpu and not args.dry_run:
        report = run_cpu_check(args.volume_prefix)
    else:
        print(json.dumps(plan(args.volume_prefix), indent=2, sort_keys=True))
        return 0
    print(json.dumps(report, indent=2, sort_keys=True, default=str))
    return 0 if all(r.get("ok") or r.get("skipped") for r in report.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
