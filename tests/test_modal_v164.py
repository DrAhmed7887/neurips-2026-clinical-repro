"""Offline CPU tests for the Modal 1.6.4 Phase 0 fixes.

Covers: add_local_dir/add_local_file image building (no modal.Mount), the two persistent
Volumes, COMPLETED/resume semantics, remote-vs-driver metadata, worst-case cap + portfolio
floor, and the T1-T7 harness in --dry-run. Zero Modal calls: modal is replaced by a fake
module (and, when the real SDK is installed, signatures are checked against it).
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import pathlib
import subprocess
import sys
from typing import Any, Dict, List

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modal_runners import common as mc  # noqa: E402
from modal_runners import run_01_medmarks_modal as r1  # noqa: E402
from modal_runners import run_02_mindguard_modal as r2  # noqa: E402
from modal_runners import run_03_ecg_reasoning_modal as r3  # noqa: E402
from modal_runners import run_04_reg_uncertainty_modal as r4  # noqa: E402
from modal_runners import verify_persistence_t1_t7 as vp  # noqa: E402

RUNNERS = [r1, r2, r3, r4]
HAS_MODAL = importlib.util.find_spec("modal") is not None


def _plan_from_stdout(out: str) -> dict:
    return json.loads(out[out.index("{"):])


# ------------------------- fake modal (records every call) -------------------------

class FakeImage:
    def __init__(self, calls: List[tuple]) -> None:
        self.calls = calls

    def _rec(self, name: str, *a: Any, **kw: Any) -> "FakeImage":
        self.calls.append((name, a, kw))
        return self

    def apt_install(self, *a: Any, **kw: Any):
        return self._rec("apt_install", *a, **kw)

    def pip_install(self, *a: Any, **kw: Any):
        return self._rec("pip_install", *a, **kw)

    def add_local_dir(self, local_path, remote_path, *, copy=False, ignore=()):
        return self._rec("add_local_dir", str(local_path), remote_path, copy=copy, ignore=list(ignore))

    def add_local_file(self, local_path, remote_path, *, copy=False):
        return self._rec("add_local_file", str(local_path), remote_path, copy=copy)

    def add_local_python_source(self, *modules, copy=False, ignore=()):
        return self._rec("add_local_python_source", *modules)


class FakeVolume:
    def __init__(self, name: str) -> None:
        self.name = name
        self.commits = 0

    def commit(self) -> None:
        self.commits += 1

    def reload(self) -> None:
        pass


class FakeModal:
    """No `Mount` attribute, exactly like modal 1.6.4."""

    def __init__(self) -> None:
        self.image_calls: List[tuple] = []
        self.functions: List[Dict[str, Any]] = []
        self.volumes: List[tuple] = []
        outer = self

        class Image:
            @staticmethod
            def debian_slim(python_version=None):
                outer.image_calls.append(("debian_slim", (), {"python_version": python_version}))
                return FakeImage(outer.image_calls)

        class Secret:
            @staticmethod
            def from_name(name):
                return ("secret", name)

        class Volume:
            @staticmethod
            def from_name(name, *, create_if_missing=False):
                outer.volumes.append((name, create_if_missing))
                return FakeVolume(name)

        class App:
            def __init__(self, name):
                self.name = name

            def function(self, **kwargs):
                def deco(fn):
                    outer.functions.append({"fn": fn, "kwargs": kwargs})
                    return fn
                return deco

        self.Image, self.Secret, self.Volume, self.App = Image, Secret, Volume, App


@pytest.fixture
def fake_modal(monkeypatch):
    fm = FakeModal()
    monkeypatch.setattr(mc, "load_modal", lambda: fm)
    return fm


def _args(mod, extra=None):
    return mod.parse_args(["--logs-dir", "/tmp/unused-l", "--results-dir", "/tmp/unused-r", *(extra or [])])


# ------------------------- 1. Mount -> add_local_* migration -------------------------

@pytest.mark.parametrize("mod", RUNNERS, ids=lambda m: m.SLUG)
def test_build_app_uses_add_local_and_never_passes_mounts(mod, fake_modal):
    mod.build_app(_args(mod))
    names = [c[0] for c in fake_modal.image_calls]
    assert names.count("add_local_dir") == 2 and names.count("add_local_file") == 1
    dirs = {c[1][1]: c[1][0] for c in fake_modal.image_calls if c[0] == "add_local_dir"}
    # remote paths -> local sources
    assert dirs["/repo/scripts"] == str(ROOT / "scripts")
    assert dirs["/repo/tests"] == str(ROOT / "tests")
    files = [c for c in fake_modal.image_calls if c[0] == "add_local_file"]
    assert files[0][1] == (str(ROOT / mod.REQUIREMENTS_FILE), "/repo/" + mod.REQUIREMENTS_FILE)
    # the repo root itself is never uploaded
    assert all(c[1][0] != str(ROOT) for c in fake_modal.image_calls if c[0] == "add_local_dir")
    assert ("add_local_python_source", ("modal_runners",), {}) in fake_modal.image_calls
    kwargs = fake_modal.functions[0]["kwargs"]
    assert "mounts" not in kwargs  # modal 1.6.4 has no Mount and no mounts= parameter


def test_local_layers_come_after_build_layers(fake_modal):
    r1.build_app(_args(r1))
    names = [c[0] for c in fake_modal.image_calls]
    assert max(names.index("apt_install"), names.index("pip_install")) < names.index("add_local_dir")


def test_targeted_mounts_is_empty_without_mount_and_legacy_compatible():
    fm = FakeModal()
    assert mc.targeted_mounts(fm, "requirements-medmarks.txt") == []

    class Legacy:
        class Mount:
            @staticmethod
            def from_local_dir(p, remote_path):
                return ("dir", p, remote_path)

            @staticmethod
            def from_local_file(p, remote_path):
                return ("file", p, remote_path)

    legacy = mc.targeted_mounts(Legacy, "requirements-medmarks.txt")
    assert legacy[0] == ("dir", str(ROOT / "scripts"), "/repo/scripts")
    assert legacy[1][2] == "/repo/requirements-medmarks.txt"


@pytest.mark.skipif(not HAS_MODAL, reason="real modal SDK not installed")
def test_signatures_match_real_modal():
    import modal  # type: ignore
    assert not hasattr(modal, "Mount")
    inspect.signature(modal.Image.add_local_dir).bind(
        None, str(ROOT / "scripts"), remote_path="/repo/scripts", ignore=["**/__pycache__"])
    inspect.signature(modal.Image.add_local_file).bind(None, "x", remote_path="/repo/x")
    inspect.signature(modal.Image.add_local_python_source).bind(None, "modal_runners")
    params = inspect.signature(modal.App.function).parameters
    for key in ("image", "gpu", "timeout", "retries", "secrets", "volumes", "serialized"):
        assert key in params, key
    assert "mounts" not in params or hasattr(modal, "Mount")
    inspect.signature(modal.Volume.from_name).bind("x", create_if_missing=True)


@pytest.mark.skipif(not HAS_MODAL, reason="real modal SDK not installed")
def test_real_modal_image_chain_builds_offline():
    import modal  # type: ignore
    image = (modal.Image.debian_slim(python_version="3.11")
             .apt_install("git", "wget", "unzip").pip_install("uv"))
    mc.targeted_local_mounts(image, "requirements-medmarks.txt")  # lazy: nothing is built or uploaded


# ------------------------- 2. image dependencies -------------------------

@pytest.mark.parametrize("mod", RUNNERS, ids=lambda m: m.SLUG)
def test_image_installs_git_wget_unzip_and_uv(mod, fake_modal):
    mod.build_app(_args(mod))
    apt = [c for c in fake_modal.image_calls if c[0] == "apt_install"]
    assert apt and apt[0][1] == ("git", "wget", "unzip")
    pip = [c for c in fake_modal.image_calls if c[0] == "pip_install"]
    assert "uv" in pip[0][1]
    for pkg in mc.load_requirements(ROOT / mod.REQUIREMENTS_FILE):
        assert pkg in pip[0][1]


def test_paper4_tests_dir_is_in_the_container_for_equivariance(fake_modal):
    r4.build_app(_args(r4))
    assert any(c[0] == "add_local_dir" and c[1][1] == "/repo/tests" for c in fake_modal.image_calls)
    assert (ROOT / "tests" / "test_equivariance.py").exists()


# ------------------------- 3. Volume wiring -------------------------

@pytest.mark.parametrize("mod", RUNNERS, ids=lambda m: m.SLUG)
def test_two_named_volumes_are_wired_with_create_if_missing(mod, fake_modal):
    mod.build_app(_args(mod))
    assert sorted(fake_modal.volumes) == sorted([(mc.HF_CACHE_VOLUME, True), (mc.ARTIFACTS_VOLUME, True)])
    assert mc.HF_CACHE_VOLUME == "hf-model-cache" and mc.ARTIFACTS_VOLUME == "repro-artifacts"
    vols = fake_modal.functions[0]["kwargs"]["volumes"]
    assert set(vols) == {"/root/.cache/huggingface", "/artifacts"}
    assert vols["/artifacts"].name == "repro-artifacts"
    assert vols["/root/.cache/huggingface"].name == "hf-model-cache"
    kw = fake_modal.functions[0]["kwargs"]
    assert kw["serialized"] is True and kw["retries"] == 0 and kw["timeout"] == mod.GPU_TIMEOUT_S


def test_smoke_function_gets_fixed_timeout_and_one_retry(fake_modal):
    r1.build_app(_args(r1, ["--smoke"]))
    kw = fake_modal.functions[0]["kwargs"]
    assert kw["timeout"] == 900 and kw["retries"] == 1


def _remote_fn(fake_modal):
    return fake_modal.functions[0]["fn"]


def test_remote_run_requires_confirm_and_commits_artifacts_volume(fake_modal, tmp_path, monkeypatch):
    r1.build_app(_args(r1))
    fn = _remote_fn(fake_modal)
    with pytest.raises(ValueError):
        fn(False, [], "rid", False, False, {}, None)
    seen: Dict[str, Any] = {}

    def fake_exec(slug, cmd, **kw):
        seen.update(slug=slug, cmd=cmd, **kw)
        return {"returncode": 0, "status": "completed", "run_id": kw["run_id"],
                "artifact_dir": "/artifacts/runs/medmarks/rid", "environment": {}}

    monkeypatch.setattr(mc, "remote_execute", fake_exec)
    out = fn(True, ["--x"], "rid", False, False, {}, None)
    assert out["run_id"] == "rid" and seen["cmd"][-1] == "--x"
    assert set(seen["volumes"]) == {mc.ARTIFACTS_VOLUME}          # cache volume untouched by default
    fn(True, [], "rid", False, True, {}, None)
    assert set(seen["volumes"]) == {mc.ARTIFACTS_VOLUME, mc.HF_CACHE_VOLUME}  # --warm-cache writes it


def test_paper4_remote_keeps_abdomen_guard(fake_modal):
    r4.build_app(_args(r4))
    with pytest.raises(ValueError):
        _remote_fn(fake_modal)(True, [], "rid", False, False, {}, None, "OASIS3 brain MRI")


def test_launch_remote_returns_returncode_and_records_remote_environment(fake_modal, monkeypatch):
    app_runs = []

    class _Ctx:
        def __enter__(self):
            app_runs.append("enter")

        def __exit__(self, *a):
            return False

    result = {"returncode": 0, "status": "completed", "run_id": "rid", "artifact_dir": "/artifacts/runs/x/rid",
              "environment": {"role": "remote_container", "gpu_type": "NVIDIA L4"}, "commit_errors": {}}

    class _Remote:
        @staticmethod
        def remote(*a):
            assert a[2] == "rid"  # run id forwarded
            return result

    monkeypatch.setattr(r1, "build_app", lambda args: (type("A", (), {"run": lambda self: _Ctx()})(), _Remote))
    plan: Dict[str, Any] = {}
    args = _args(r1, ["--confirm-gpu", "--run-id", "rid"])
    assert r1.launch_remote(plan, args) == 0
    assert plan["remote_result"]["artifact_dir"].endswith("/rid")
    assert plan["remote_environment"]["role"] == "remote_container"


# ------------------------- 3b. COMPLETED marker / resume -------------------------

def _py(code: str) -> List[str]:
    return [sys.executable, "-c", code]


def _exec(tmp_path, cmd, **kw):
    base = dict(run_id="r1", artifacts_root=tmp_path, cwd=str(tmp_path), include_pip_freeze=False,
                checkpoint_interval_s=3600)
    base.update(kw)
    return mc.remote_execute("demo", cmd, **base)


def test_completed_marker_only_on_clean_exit(tmp_path):
    bad = _exec(tmp_path, _py("import sys; sys.exit(5)"), run_id="bad")
    assert bad["returncode"] == 5 and bad["status"] == "failed"
    assert not mc.is_completed(mc.run_dir_for("demo", "bad", tmp_path))
    ok = _exec(tmp_path, _py("print('hi')"), run_id="good")
    assert ok["returncode"] == 0 and ok["status"] == "completed"
    run_dir = mc.run_dir_for("demo", "good", tmp_path)
    assert mc.is_completed(run_dir) and (run_dir / "COMPLETED").read_text().count("good")
    assert "hi" in (run_dir / "run.log").read_text()
    assert ok["artifact_dir"] == str(run_dir) and ok["run_id"] == "good"


def test_refuses_overwrite_of_completed_without_force_or_new_run_id(tmp_path):
    first = _exec(tmp_path, _py("open('out.txt','w').write('1')"))
    assert first["returncode"] == 0
    refused = _exec(tmp_path, _py("raise SystemExit(0)"))
    assert refused["returncode"] == mc.EXIT_ALREADY_COMPLETED == 3
    assert refused["status"] == "refused-completed" and refused["environment"] is None
    forced = _exec(tmp_path, _py("print('again')"), force_rerun=True)
    assert forced["returncode"] == 0 and forced["status"] == "completed"
    fresh = _exec(tmp_path, _py("print('new')"), run_id="r2")
    assert fresh["returncode"] == 0
    assert mc.is_completed(mc.run_dir_for("demo", "r2", tmp_path))


def test_resume_reuses_the_unfinished_folder_and_appends_the_log(tmp_path):
    failed = _exec(tmp_path, _py("print('part1'); raise SystemExit(1)"))
    assert failed["returncode"] == 1
    run_dir = mc.run_dir_for("demo", "r1", tmp_path)
    assert not mc.is_completed(run_dir)
    resumed = _exec(tmp_path, _py("print('part2')"))
    assert resumed["returncode"] == 0 and resumed["environment"]["resumed"] is True
    log = (run_dir / "run.log").read_text()
    assert "part1" in log and "part2" in log


def test_volumes_committed_at_start_and_exit_and_on_crash(tmp_path):
    vol = FakeVolume("artifacts")
    _exec(tmp_path, _py("print('x')"), volumes={"artifacts": vol})
    assert vol.commits >= 2  # checkpoint 0 + final
    crash_vol = FakeVolume("artifacts")
    with pytest.raises(FileNotFoundError):
        _exec(tmp_path, ["definitely-not-a-real-binary-xyz"], run_id="crash", volumes={"artifacts": crash_vol})
    assert crash_vol.commits >= 2  # committed even though the command never started
    assert not mc.is_completed(mc.run_dir_for("demo", "crash", tmp_path))


def test_periodic_checkpoint_commits_while_running(tmp_path):
    vol = FakeVolume("artifacts")
    _exec(tmp_path, _py("import time; time.sleep(0.6)"), volumes={"artifacts": vol},
          checkpoint_interval_s=0.1)
    assert vol.commits >= 4


def test_commit_failure_is_reported_not_raised(tmp_path):
    class Boom:
        def commit(self):
            raise RuntimeError("volume gone")

    res = _exec(tmp_path, _py("print('x')"), volumes={"artifacts": Boom()})
    assert res["returncode"] == 0 and "volume gone" in res["commit_errors"]["artifacts"]


def test_default_is_offline_cache_and_warm_cache_allows_network(tmp_path):
    probe = _py("import os; print('OFFLINE=' + os.environ['HF_HUB_OFFLINE']); print('HOME=' + os.environ['HF_HOME'])")
    _exec(tmp_path, probe, run_id="off")
    log = (mc.run_dir_for("demo", "off", tmp_path) / "run.log").read_text()
    assert "OFFLINE=1" in log and "HOME=/root/.cache/huggingface" in log
    _exec(tmp_path, probe, run_id="warm", warm_cache=True)
    assert "OFFLINE=0" in (mc.run_dir_for("demo", "warm", tmp_path) / "run.log").read_text()


def test_run_id_must_be_a_safe_folder_name():
    for bad in ["../x", "a/b", "", ".", "..", "x" * 65, "-lead", "sp ace"]:
        with pytest.raises(SystemExit) as exc:
            mc.validate_run_id(bad)
        assert exc.value.code == mc.EXIT_FATAL
    assert mc.validate_run_id("2026-11-30_a.b-c") == "2026-11-30_a.b-c"
    assert mc.run_dir_for("s", "r", "/artifacts") == pathlib.Path("/artifacts/runs/s/r")


def test_completed_marker_refuses_nonzero_returncode(tmp_path):
    with pytest.raises(ValueError):
        mc.write_completed_marker(tmp_path, 1, "r")


# ------------------------- 4. remote vs driver metadata -------------------------

def test_remote_environment_json_has_container_fields(tmp_path):
    res = _exec(tmp_path, _py("print('x')"), seeds={"--seed": "7"}, git_sha="deadbeef")
    on_disk = json.loads((mc.run_dir_for("demo", "r1", tmp_path) / "environment.json").read_text())
    for key in ("role", "gpu_count", "gpu_type", "nvidia_driver", "cuda_runtime", "torch", "python",
                "git_sha", "command", "seeds", "started_at", "ended_at", "returncode"):
        assert key in on_disk, key
    assert on_disk["role"] == "remote_container" and on_disk["seeds"] == {"--seed": "7"}
    assert on_disk["ended_at"] and on_disk["started_at"] <= on_disk["ended_at"]
    assert on_disk["returncode"] == 0 and res["environment"]["command"] == on_disk["command"]
    assert on_disk["gpu_count"] == 0 or on_disk["gpu_type"]  # no GPU on a CPU test box is fine


def test_remote_metadata_parses_nvidia_smi(monkeypatch):
    monkeypatch.setattr(mc, "_run_text", lambda cmd, timeout=60:
                        "NVIDIA L4, 550.54.15, 23034 MiB\nNVIDIA L4, 550.54.15, 23034 MiB"
                        if cmd[0] == "nvidia-smi" else None)
    meta = mc.remote_environment_metadata("cmd", None, "t0", "t1", "abc", include_pip_freeze=False)
    assert (meta["gpu_count"], meta["gpu_type"], meta["nvidia_driver"]) == (2, "NVIDIA L4", "550.54.15")
    assert meta["git_sha"] == "abc" and meta["ended_at"] == "t1"


def test_extract_seeds():
    assert mc.extract_seeds(["--seed", "3", "--data-seed=9", "--x", "1", "--seed-all"]) == {
        "--seed": "3", "--data-seed": "9"}


@pytest.mark.parametrize("mod", RUNNERS, ids=lambda m: m.SLUG)
def test_dry_run_records_driver_metadata_not_remote_environment(mod, tmp_path):
    logs = tmp_path / "logs"
    with pytest.raises(SystemExit):
        mod.main(["--logs-dir", str(logs), "--results-dir", str(tmp_path / "r")])
    art = json.loads(next((logs / mod.SLUG).glob("*.json")).read_text())
    assert art["driver_metadata"]["role"].startswith("driver")
    assert "gpu_type" not in art["driver_metadata"] and "remote_environment" not in art
    assert "remote_environment" not in art["plan"]


# ------------------------- 5. smoke, worst-case cap, portfolio floor -------------------------

@pytest.mark.parametrize("timeout,gpu,retries,expected", [
    (900, "L4", 1, 0.4),
    (3600, "A10G", 0, 1.1),
    (4 * 3600, "L4", 0, 3.2),
    (7200, "L4:2", 1, 6.4),
    (900, "SOME-NEW-GPU", 0, round(900 / 3600 * 3.95, 4)),
])
def test_worst_case_cap_math(timeout, gpu, retries, expected):
    assert mc.worst_case_cap_usd(timeout, gpu, retries) == pytest.approx(expected)
    manual = round((timeout / 3600.0) * mc.gpu_hourly_rate(gpu) * (1 + retries), 4)
    assert mc.worst_case_cap_usd(timeout, gpu, retries) == manual


@pytest.mark.parametrize("mod", RUNNERS, ids=lambda m: m.SLUG)
def test_smoke_flag_fixes_timeout_and_retry_and_plan_cap(mod, tmp_path):
    args = mod.parse_args(["--smoke", "--timeout", "99999", "--logs-dir", str(tmp_path),
                           "--results-dir", str(tmp_path)])
    assert (args.timeout, args.retries) == (900, 1)
    plan = mod.build_plan(args, "cmd")
    assert plan["smoke"] is True and plan["retries"] == 1 and plan["timeout_s"] == 900
    assert plan["worst_case_cap_usd"] == mc.worst_case_cap_usd(900, mod.DEFAULT_GPU, 1)
    assert plan["est_cost_usd"] <= plan["worst_case_cap_usd"]


def test_non_smoke_defaults_have_no_retries_and_generated_run_id(tmp_path):
    args = _args(r1)
    assert args.retries == 0 and args.smoke is False
    assert mc.validate_run_id(args.run_id) == args.run_id
    plan = r1.build_plan(args, "cmd")
    assert plan["worst_case_cap_usd"] == mc.worst_case_cap_usd(r1.GPU_TIMEOUT_S, r1.DEFAULT_GPU, 0)
    assert plan["volumes"] == {"repro-artifacts": "/artifacts", "hf-model-cache": "/root/.cache/huggingface"}
    assert _args(r1, ["--run-id", "mine", "--warm-cache", "--active-cards-usd", "7.5"]).run_id == "mine"


def _run_main(mod, tmp_path, monkeypatch, balance, extra):
    launched: List[bool] = []
    monkeypatch.setattr(mod, "launch_remote", lambda plan, args: launched.append(True) or 0)
    monkeypatch.setenv(mc.ENV_REMAINING_CREDITS, str(balance))
    argv = ["--confirm-gpu", "--smoke", "--logs-dir", str(tmp_path / "l"),
            "--results-dir", str(tmp_path / "r"), *extra]
    try:
        rc = mod.main(argv)
    except SystemExit as exc:
        rc = exc.code
    return rc, launched


def test_portfolio_floor_refuses_when_active_plus_worst_case_exceeds_headroom(tmp_path, monkeypatch, capsys):
    # smoke L4 worst-case = 0.25 h * 0.80 * 2 = 0.40; headroom = balance - 15
    rc, launched = _run_main(r1, tmp_path, monkeypatch, 25.0, ["--active-cards-usd", "9.61"])
    assert rc == 2 and launched == []
    err = capsys.readouterr().err
    assert "portfolio" in err and "safety floor" in err


def test_portfolio_floor_allows_exact_boundary_and_below(tmp_path, monkeypatch):
    rc, launched = _run_main(r1, tmp_path, monkeypatch, 25.0, ["--active-cards-usd", "9.6"])
    assert rc == 0 and launched == [True]  # 9.6 + 0.4 == 25 - 15
    rc, launched = _run_main(r1, tmp_path, monkeypatch, 100.0, ["--active-cards-usd", "50"])
    assert rc == 0 and launched == [True]


def test_portfolio_floor_not_enforced_without_balance(tmp_path, monkeypatch):
    launched: List[bool] = []
    monkeypatch.setattr(r1, "launch_remote", lambda plan, args: launched.append(True) or 0)
    monkeypatch.delenv(mc.ENV_REMAINING_CREDITS, raising=False)
    rc = r1.main(["--confirm-gpu", "--active-cards-usd", "99999", "--logs-dir", str(tmp_path / "l"),
                  "--results-dir", str(tmp_path / "r")])
    assert rc == 0 and launched == [True]


def test_full_timeout_worst_case_blocks_where_smoke_would_pass(tmp_path, monkeypatch, capsys):
    # default 4 h L4 -> worst-case $3.20; balance 18 -> headroom 3.00 < 3.20
    launched: List[bool] = []
    monkeypatch.setattr(r1, "launch_remote", lambda plan, args: launched.append(True) or 0)
    monkeypatch.setenv(mc.ENV_REMAINING_CREDITS, "18")
    with pytest.raises(SystemExit) as exc:
        r1.main(["--confirm-gpu", "--logs-dir", str(tmp_path / "l"), "--results-dir", str(tmp_path / "r")])
    assert exc.value.code == 2 and launched == []
    assert mc.portfolio_headroom(18, 0, 3.2) == pytest.approx(-0.2)


def test_dry_run_plan_reports_cap_fields(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        r1.main(["--smoke", "--active-cards-usd", "5", "--logs-dir", str(tmp_path / "l"),
                 "--results-dir", str(tmp_path / "r")])
    assert exc.value.code == 0
    plan = _plan_from_stdout(capsys.readouterr().out)
    assert plan["worst_case_cap_usd"] == 0.4 and plan["active_cards_usd"] == 5 and plan["mode"] == "dry-run"


def test_new_run_id_flag_rejected_when_unsafe(tmp_path):
    with pytest.raises(SystemExit) as exc:
        r1.parse_args(["--run-id", "../escape"])
    assert exc.value.code == 2


# ------------------------- 6. T1-T7 harness -------------------------

def test_verify_persistence_dry_run_makes_zero_modal_calls(monkeypatch, capsys):
    def boom():
        raise AssertionError("modal must not be loaded in --dry-run")

    monkeypatch.setattr(mc, "load_modal", boom)
    assert vp.main([]) == 0
    plan = _plan_from_stdout(capsys.readouterr().out)
    assert vp.main(["--dry-run"]) == 0
    assert plan["mode"] == "dry-run" and plan["gpu"] is None
    assert [s["id"] for s in plan["steps"]] == ["T1", "T2", "T3", "T4", "T5", "T6", "T7"]
    assert "--confirm-cpu" in plan["note"]
    # --confirm-cpu together with --dry-run is still a dry run
    assert vp.main(["--confirm-cpu", "--dry-run"]) == 0


def test_verify_persistence_dry_run_subprocess():
    proc = subprocess.run([sys.executable, str(ROOT / "modal_runners" / "verify_persistence_t1_t7.py"), "--dry-run"],
                          cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert '"mode": "dry-run"' in proc.stdout


def test_verify_persistence_is_cpu_only_and_ephemeral():
    src = (ROOT / "modal_runners" / "verify_persistence_t1_t7.py").read_text(encoding="utf-8")
    assert "gpu=" not in src and ".deploy(" not in src and "web_endpoint" not in src
    assert "app.run()" in src and "from_name(f\"{prefix}-artifacts\"" in src
    assert vp.DEFAULT_PREFIX not in (mc.ARTIFACTS_VOLUME, mc.HF_CACHE_VOLUME)  # scratch, never the real volumes


def test_t1_to_t7_step_logic_on_a_temp_dir(tmp_path):
    report = vp.simulate_locally(tmp_path)
    assert set(report) == {"T1", "T2", "T3", "T4", "T5", "T6", "T7"}
    for step in ("T1", "T2", "T3", "T4", "T5", "T7"):
        assert report[step]["ok"], (step, report[step])
    assert report["T5"]["second_rc"] == 3 and report["T5"]["completed_marker"] is True
    assert report["T7"]["rows"] == report["T7"]["unique"] == vp.T7_TOTAL
    assert report["T7"]["resumed"]["skipped_existing"] == vp.T7_CRASH_AFTER
    if report["T6"].get("skipped"):
        pytest.skip("huggingface_hub not installed: T6 offline read not exercised")
    assert report["T6"]["ok"] and report["T6"]["uncached_read_rc"] != 0


def test_t7_resume_drops_a_torn_last_line_and_never_duplicates(tmp_path):
    d = tmp_path / "t7"
    d.mkdir()
    (d / "results.jsonl").write_text('{"id": 0, "value": 0}\n{"id": 1, "value": 1}\n{"id": 2, "va', encoding="utf-8")
    vp.t7_process_rows(tmp_path)
    assert vp.t7_verify(tmp_path) == {"ok": True, "rows": vp.T7_TOTAL, "unique": vp.T7_TOTAL}
    vp.t7_process_rows(tmp_path)  # idempotent second pass
    assert vp.t7_verify(tmp_path)["rows"] == vp.T7_TOTAL


def test_t3_reports_uncommitted_write_separately(tmp_path):
    vp.t3_write_checkpoint(tmp_path)
    res = vp.t3_verify(tmp_path)
    assert res["ok"] and res["uncommitted_write_survived"] is False


def test_verify_persistence_builds_cpu_app_with_fake_modal(fake_modal):
    app, writer, reader, art_vol = vp.build_app("unit-prefix")
    assert [v[0] for v in fake_modal.volumes] == ["unit-prefix-artifacts", "unit-prefix-hf"]
    assert len(fake_modal.functions) == 2
    for f in fake_modal.functions:
        assert "gpu" not in f["kwargs"] and f["kwargs"]["retries"] == 0
        assert f["kwargs"]["timeout"] == vp.CPU_TIMEOUT_S
        assert set(f["kwargs"]["volumes"]) == {"/artifacts", "/root/.cache/huggingface"}


# ------------------------- static guards on the files this change owns -------------------------

OWNED = ["common.py", "run_01_medmarks_modal.py", "run_02_mindguard_modal.py",
         "run_03_ecg_reasoning_modal.py", "run_04_reg_uncertainty_modal.py", "verify_persistence_t1_t7.py"]


@pytest.mark.parametrize("name", OWNED)
def test_no_modal_mount_calls_or_repo_root_upload(name):
    text = (ROOT / "modal_runners" / name).read_text(encoding="utf-8")
    assert "modal.Mount." not in text  # no calls into the removed API (comments may mention it)
    assert "add_local_dir(str(ROOT)" not in text and "add_local_dir(str(c.ROOT)" not in text
    assert 'remote_path="/repo",' not in text and 'remote_path="/repo")' not in text


def test_negative_active_cards_rejected(tmp_path):
    with pytest.raises(SystemExit) as exc:
        r1.parse_args(["--active-cards-usd", "-5", "--logs-dir", str(tmp_path), "--results-dir", str(tmp_path)])
    assert exc.value.code == mc.EXIT_FATAL


def test_force_rerun_preserves_completed_prev_on_failure(tmp_path):
    first = mc.remote_execute(
        "s", [sys.executable, "-c", "print('ok')"], run_id="prev-test",
        artifacts_root=tmp_path, cwd=str(tmp_path), include_pip_freeze=False)
    assert first["returncode"] == 0
    run_dir = mc.run_dir_for("s", "prev-test", tmp_path)
    failed = mc.remote_execute(
        "s", [sys.executable, "-c", "import sys; sys.exit(2)"], run_id="prev-test",
        force_rerun=True, artifacts_root=tmp_path, cwd=str(tmp_path), include_pip_freeze=False)
    assert failed["returncode"] == 2
    assert (run_dir / "COMPLETED.prev").exists() and not (run_dir / "COMPLETED").exists()
    second = mc.remote_execute(
        "s", [sys.executable, "-c", "print('recovered')"], run_id="prev-test",
        artifacts_root=tmp_path, cwd=str(tmp_path), include_pip_freeze=False)
    assert second["returncode"] == 0
    assert (run_dir / "COMPLETED").exists() and not (run_dir / "COMPLETED.prev").exists()


def test_remote_environment_metadata_casts_torch_version_to_plain_str(monkeypatch):
    class TorchVersion(str):
        pass

    class FakeCuda:
        cuda = TorchVersion("13.0")

    class FakeTorch:
        __version__ = TorchVersion("2.14.0+cu130")
        version = FakeCuda()

    monkeypatch.setitem(sys.modules, "torch", FakeTorch())
    meta = mc.remote_environment_metadata("cmd", {}, "2026-11-30T00:00:00Z", include_pip_freeze=False)
    assert type(meta["torch"]) is str and meta["torch"] == "2.14.0+cu130"
    assert type(meta["cuda_runtime"]) is str and meta["cuda_runtime"] == "13.0"
