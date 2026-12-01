"""Offline CPU tests for modal_runners/* and tools/sanitize_trace.py.

No GPU, no network, no modal/trackio install required (CI installs only
requirements.txt + requirements-dev.txt). Fake secrets below are built by
concatenation so this file itself never contains a literal secret shape.

Run: python3 -m pytest -q tests/test_modal_and_sanitizer.py
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from modal_runners import common as mc  # noqa: E402
from modal_runners import run_01_medmarks_modal as r1  # noqa: E402
from modal_runners import run_02_mindguard_modal as r2  # noqa: E402
from modal_runners import run_03_ecg_reasoning_modal as r3  # noqa: E402
from modal_runners import run_04_reg_uncertainty_modal as r4  # noqa: E402
import sanitize_trace as st  # noqa: E402

RUNNERS = [r1, r2, r3, r4]

# --- fake secrets/PII, built by concatenation (never a literal in this file) ---
HF_TOKEN = "hf_" + "aB3xY9" * 6
SK_KEY = "sk-" + "Kq7" * 8
SK_ANT = "sk-ant-" + "Zm4" * 8
GHP = "ghp_" + "A1b2" * 9
GITHUB_PAT = "github_pat_" + "fG7" * 8
AKIA = "AKIA" + "0123456789ABCDEF"
MODAL_AK = "ak-" + "mN5" * 8
MODAL_AS = "as-" + "pQ9" * 8
SLACK = "xox" + "b-" + "111222333444"
BEARER = "Bearer " + "abcDEF123._-~+/=" * 2
JWT = "eyJ" + "hB9" * 5 + "." + "pL4" * 5 + "." + "sG8" * 4
PRIVKEY = "-----BEGIN " + "RSA PRIVATE KEY-----"
EMAIL = "ahmed.zayed@example.com"
IP = "192.168.1.100"
HOME_PATH = "/Users/researcher/Projects/hack-hf-neurips-repro/secret.txt"


def _sample_text() -> str:
    return "\n".join([
        f"HF token: {HF_TOKEN}",
        f"openai-style key: {SK_KEY}",
        f"anthropic key: {SK_ANT}",
        f"github: {GHP} and fine-grained {GITHUB_PAT}",
        f"aws {AKIA}; modal {MODAL_AK} / {MODAL_AS}; slack {SLACK}",
        f"authorization: {BEARER}",
        f"jwt: {JWT}",
        PRIVKEY,
        f"contact {EMAIL} from {IP}",
        f"local path {HOME_PATH}",
        "internal project codename AcmeCorp",
    ])


def _plan_from_stdout(out: str) -> dict:
    return json.loads(out[out.index("{"):])


# ------------------------- modal_runners/common.py -------------------------

def test_load_requirements_strips_comments_and_blanks():
    assert mc.load_requirements(ROOT / "requirements-medmarks.txt") == ["polars", "pandas", "vllm"]
    reg = mc.load_requirements(ROOT / "requirements-reg-uncertainty.txt")
    assert any(l.startswith("git+https://") and "uniGradICON@" in l for l in reg)
    assert all(l and not l.startswith("#") for l in reg)


def test_require_gpu_confirmation_dry_run_prints_plan_and_exits_0(capsys):
    with pytest.raises(SystemExit) as exc:
        mc.require_gpu_confirmation(False, "2605.01417", "L4", 3.2)
    assert exc.value.code == 0
    plan = _plan_from_stdout(capsys.readouterr().out)
    assert plan["mode"] == "dry-run"
    assert plan["paper_id"] == "2605.01417"
    assert plan["gpu"] == "L4"
    assert plan["est_cost_usd"] == 3.2
    assert plan["credit_floor_usd"] == 15.0
    assert plan["confirm_gpu"] is False


def test_require_gpu_confirmation_confirmed_returns_plan(capsys, monkeypatch):
    monkeypatch.delenv(mc.ENV_REMAINING_CREDITS, raising=False)
    plan = mc.require_gpu_confirmation(True, "2602.00950", "L4", 4.8)
    assert plan["mode"] == "gpu-run"
    assert _plan_from_stdout(capsys.readouterr().out)["confirm_gpu"] is True


def test_credit_floor_refuses_even_with_confirm_gpu(monkeypatch, capsys):
    monkeypatch.setenv(mc.ENV_REMAINING_CREDITS, "16.0")  # 16 - 3.2 = 12.8 < 15 floor
    with pytest.raises(SystemExit) as exc:
        mc.require_gpu_confirmation(True, "2605.01417", "L4", 3.2)
    assert exc.value.code == 2
    assert "safety floor" in capsys.readouterr().err


def test_credit_floor_allows_when_balance_is_sufficient(monkeypatch):
    monkeypatch.setenv(mc.ENV_REMAINING_CREDITS, "100.0")
    plan = mc.require_gpu_confirmation(True, "2605.01417", "L4", 3.2)
    assert plan["remaining_credits_usd"] == 100.0


def test_capture_run_artifacts_dry_run_writes_logs_only(tmp_path):
    logs, results = tmp_path / "logs", tmp_path / "results"
    art = mc.capture_run_artifacts("medmarks", "dry-run-plan", "echo hi", fn=None, real_run=False,
                                   logs_dir=logs, results_dir=results)
    assert art["mode"] == "dry-run" and art["exit_code"] == 0
    assert "environment" in art and "packages" in art["environment"] and "python" in art["environment"]
    slug_logs = logs / "medmarks"
    assert len(list(slug_logs.glob("*.json"))) == 1
    assert len(list(slug_logs.glob("*.log"))) == 1
    assert not (results / "medmarks").exists()  # results/ only on real runs


def test_capture_run_artifacts_real_run_records_stdout_exit_code_and_results(tmp_path):
    logs, results = tmp_path / "logs", tmp_path / "results"

    def ok():
        print("hello stdout")
        return 0

    art = mc.capture_run_artifacts("mindguard", "run-ok", "cmd-ok", fn=ok, real_run=True,
                                   logs_dir=logs, results_dir=results)
    assert art["exit_code"] == 0 and art["wall_time_s"] >= 0 and art["error"] is None
    log_text = pathlib.Path(art["log"]).read_text(encoding="utf-8")
    assert "$ cmd-ok" in log_text and "hello stdout" in log_text
    res_files = list((results / "mindguard").glob("*.json"))
    assert res_files and json.loads(res_files[0].read_text())["exit_code"] == 0


def test_capture_run_artifacts_keeps_failed_run_log_and_exit_code(tmp_path):
    logs, results = tmp_path / "logs", tmp_path / "results"

    def boom():
        print("partial output before failure")
        raise RuntimeError("kaput")

    art = mc.capture_run_artifacts("mindguard", "run-fail", "cmd-fail", fn=boom, real_run=True,
                                   logs_dir=logs, results_dir=results)
    assert art["exit_code"] == 1 and "kaput" in art["error"]
    log_text = pathlib.Path(art["log"]).read_text(encoding="utf-8")
    assert "partial output before failure" in log_text and "RuntimeError" in log_text
    assert list((results / "mindguard").glob("*.json"))  # failed real runs are recorded too


def test_trackio_helper_noops_cleanly():
    assert mc.log_to_trackio_if_enabled(False, project="p", run_name="r", metrics={"a": 1}) is None
    # enabled: no-op (and no exception) when trackio is missing, returns dict when present
    result = mc.log_to_trackio_if_enabled(True, project="p", run_name="r", metrics={"a": 1})
    assert result is None or result.get("project") == "p"


def test_capture_run_artifacts_coerces_systemexit_code_safely(tmp_path):
    """SystemExit.code may be None, an int, or a non-int message; coerce without crashing."""
    logs, results = tmp_path / "logs", tmp_path / "results"

    def int_code():
        raise SystemExit(7)

    def none_code():
        raise SystemExit(None)

    def str_code():
        raise SystemExit("boom")  # non-int code: interpreter semantics = exit 1

    art = mc.capture_run_artifacts("s", "int", "c", fn=int_code, real_run=False,
                                   logs_dir=logs, results_dir=results)
    assert art["exit_code"] == 7
    art = mc.capture_run_artifacts("s", "none", "c", fn=none_code, real_run=False,
                                   logs_dir=logs, results_dir=results)
    assert art["exit_code"] == 0
    art = mc.capture_run_artifacts("s", "str", "c", fn=str_code, real_run=False,
                                   logs_dir=logs, results_dir=results)
    assert art["exit_code"] == 1


# ------------------------- the four runners -------------------------

@pytest.mark.parametrize("mod", RUNNERS, ids=lambda m: m.SLUG)
def test_runner_dry_run_by_default_plan_only_no_results(mod, tmp_path, capsys):
    logs, results = tmp_path / "logs", tmp_path / "results"
    with pytest.raises(SystemExit) as exc:
        mod.main(["--logs-dir", str(logs), "--results-dir", str(results)])
    assert exc.value.code == 0  # clean exit, dry-run JSON on stdout
    plan = _plan_from_stdout(capsys.readouterr().out)
    assert plan["mode"] == "dry-run"
    assert plan["paper_id"] == mod.PAPER_ID
    assert plan["gpu"] == mod.DEFAULT_GPU
    assert plan["timeout_s"] <= mod.MAX_TIMEOUT_S
    assert list((logs / mod.SLUG).glob("*.json")) and list((logs / mod.SLUG).glob("*.log"))
    assert not (results / mod.SLUG).exists()


@pytest.mark.parametrize("mod", RUNNERS, ids=lambda m: m.SLUG)
def test_runner_explicit_dry_run_flag(mod, tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        mod.main(["--dry-run", "--logs-dir", str(tmp_path / "l"), "--results-dir", str(tmp_path / "r")])
    assert exc.value.code == 0
    assert _plan_from_stdout(capsys.readouterr().out)["mode"] == "dry-run"


@pytest.mark.parametrize("mod", RUNNERS, ids=lambda m: m.SLUG)
def test_runner_refuses_gpu_launch_without_confirm_flag(mod, tmp_path, monkeypatch):
    launched = []
    monkeypatch.setattr(mod, "launch_remote", lambda plan, args: launched.append(True) or 0)
    monkeypatch.delenv(mc.ENV_REMAINING_CREDITS, raising=False)
    with pytest.raises(SystemExit) as exc:
        mod.main(["--logs-dir", str(tmp_path / "l"), "--results-dir", str(tmp_path / "r")])
    assert exc.value.code == 0
    assert launched == []  # the GPU path was never reached


@pytest.mark.parametrize("mod", RUNNERS, ids=lambda m: m.SLUG)
def test_runner_confirm_gpu_blocked_by_credit_floor(mod, tmp_path, monkeypatch, capsys):
    launched = []
    monkeypatch.setattr(mod, "launch_remote", lambda plan, args: launched.append(True) or 0)
    monkeypatch.setenv(mc.ENV_REMAINING_CREDITS, "15.5")  # 15.5 - est < 15 for every runner's est
    with pytest.raises(SystemExit) as exc:
        mod.main(["--confirm-gpu", "--logs-dir", str(tmp_path / "l"), "--results-dir", str(tmp_path / "r")])
    assert exc.value.code == 2
    assert launched == []
    assert "safety floor" in capsys.readouterr().err


@pytest.mark.parametrize("mod", RUNNERS, ids=lambda m: m.SLUG)
def test_runner_confirm_gpu_launches_and_captures_artifacts(mod, tmp_path, monkeypatch):
    calls = []

    def fake_launch(plan, args):
        calls.append((plan["paper_id"], args.gpu))
        return 0

    monkeypatch.setattr(mod, "launch_remote", fake_launch)
    monkeypatch.delenv(mc.ENV_REMAINING_CREDITS, raising=False)
    logs, results = tmp_path / "logs", tmp_path / "results"
    rc = mod.main(["--confirm-gpu", "--logs-dir", str(logs), "--results-dir", str(results)])
    assert rc == 0
    assert calls == [(mod.PAPER_ID, mod.DEFAULT_GPU)]
    res_files = list((results / mod.SLUG).glob("*.json"))
    assert res_files and json.loads(res_files[0].read_text())["exit_code"] == 0
    # a failed remote run surfaces as its exit code, not as a hidden success
    monkeypatch.setattr(mod, "launch_remote", lambda plan, args: 3)
    assert mod.main(["--confirm-gpu", "--logs-dir", str(logs), "--results-dir", str(results)]) == 3


@pytest.mark.parametrize("mod", RUNNERS, ids=lambda m: m.SLUG)
def test_runner_timeout_hard_cap(mod, tmp_path):
    with pytest.raises(SystemExit) as exc:
        mod.main(["--confirm-gpu", "--timeout", str(mod.MAX_TIMEOUT_S + 1),
                  "--logs-dir", str(tmp_path / "l"), "--results-dir", str(tmp_path / "r")])
    assert exc.value.code == 2


@pytest.mark.parametrize("mod,req", [
    (r1, "requirements-medmarks.txt"),
    (r2, "requirements-mindguard.txt"),
    (r3, "requirements-ecg-reasoning.txt"),
    (r4, "requirements-reg-uncertainty.txt"),
], ids=lambda m: getattr(m, "SLUG", m))
def test_runner_plan_pins_paper_requirements(mod, req, tmp_path):
    args = mod.parse_args(["--logs-dir", str(tmp_path), "--results-dir", str(tmp_path)])
    plan = mod.build_plan(args, "cmd")
    assert plan["paper_id"] == mod.PAPER_ID
    assert plan["requirements_file"] == req
    assert plan["image_packages"] == mc.load_requirements(ROOT / req)
    assert plan["gpu"] == mod.DEFAULT_GPU


FORBIDDEN_PERSISTENT_PATTERNS = ["modal.web_endpoint", "web_endpoint", "asgi_app", "wsgi_app", ".deploy("]


def test_modal_runners_are_ephemeral_only_static_check():
    pkg = ROOT / "modal_runners"
    files = sorted(pkg.glob("*.py"))
    assert [f.name for f in files] == [
        "__init__.py", "common.py", "extract_ecg_existing_cpu.py",
        "run_01_medmarks_modal.py",
        "run_02_mindguard_modal.py", "run_03_ecg_reasoning_modal.py",
        "run_03_ecg_sharded_modal.py", "run_04_reg_uncertainty_modal.py",
        "stage_abdomen_ct_cpu.py", "stage_ptbxl_cpu.py",
        "verify_persistence_t1_t7.py",
    ]
    for f in files:
        text = f.read_text(encoding="utf-8")
        for bad in FORBIDDEN_PERSISTENT_PATTERNS:
            assert bad not in text, f"{f.name} contains forbidden persistent-serving pattern {bad!r}"


def test_modal_runners_never_mount_the_repo_root_static_check():
    """No modal_runners/*.py may mount c.ROOT/ROOT: .git/, .env and logs/ must never
    be uploaded to Modal. Only scripts/ (/repo/scripts) and the paper's
    requirements file (/repo/<requirements-*.txt>) may be mounted."""
    pkg = ROOT / "modal_runners"
    root_mount = re.compile(r"from_local_dir\(\s*str\(\s*\w*\.?ROOT\s*\)\s*[,)]")
    for f in sorted(pkg.glob("*.py")):
        text = f.read_text(encoding="utf-8")
        assert "from_local_dir(str(c.ROOT)" not in text, f"{f.name} mounts the repo root"
        assert "from_local_dir(str(ROOT)" not in text, f"{f.name} mounts the repo root"
        assert not root_mount.search(text), f"{f.name} mounts the repo root directly"
        assert 'remote_path="/repo"' not in text, f"{f.name} mounts the whole repo at /repo"
    # positive check: every runner builds its mounts through the targeted helper,
    # which mounts only scripts/ and the requirements file
    for mod in RUNNERS:
        src = (pkg / f"{mod.__name__.split('.')[-1]}.py").read_text(encoding="utf-8")
        assert "c.targeted_mounts(modal, REQUIREMENTS_FILE)" in src, mod.__name__
    helper = (pkg / "common.py").read_text(encoding="utf-8")
    assert 'str(ROOT / "scripts")' in helper and 'remote_path="/repo/scripts"' in helper
    assert "from_local_file" in helper and 'remote_path="/repo/"' in helper
    assert not root_mount.search(helper), "common.py must not mount the repo root either"


@pytest.mark.parametrize("mod", RUNNERS, ids=lambda m: m.SLUG)
def test_runner_source_defines_ephemeral_app_with_gpu_timeout_and_secret_wiring(mod):
    src = (ROOT / "modal_runners" / f"{mod.__name__.split('.')[-1]}.py").read_text(encoding="utf-8")
    assert "modal.App(" in src
    assert "app.function(" in src
    assert "gpu=" in src and "timeout=" in src
    assert "Secret.from_name" in src  # optional HF token secret wiring
    assert "app.run()" in src  # ephemeral one-shot execution
    assert mod.GPU_TIMEOUT_S <= mod.MAX_TIMEOUT_S


def test_runners_importable_without_modal_installed():
    import importlib.util
    if importlib.util.find_spec("modal") is None:
        for mod in RUNNERS:  # imported at the top of this file with modal absent
            assert callable(mod.main) and callable(mod.build_app)
    else:
        pytest.skip("modal is installed here; the lazy-import path is not exercised")


# ------------------------- Paper 4: Abdomen CT only -------------------------

@pytest.mark.parametrize("bad", [
    "brain", "Brain MRI", "ixi", "IXI", "ixi-012", "OASIS3", "oasis", "ADNI",
    "HCP-1200", "DUA-gated set", "fmri brain scan", "t1 brain mri",
])
def test_paper4_rejects_non_abdomen_datasets(bad):
    with pytest.raises(ValueError):
        r4.assert_abdomen_ct_only(bad)


@pytest.mark.parametrize("good", [
    "Learn2Reg AbdomenCTCT", "abdomen_ct", "Abdomen CT-CT", "learn2reg abdomen ctct",
])
def test_paper4_accepts_abdomen_ct(good):
    assert r4.assert_abdomen_ct_only(good) == good


def test_paper4_guard_runs_before_dry_run_in_main(tmp_path):
    with pytest.raises(ValueError):
        r4.main(["--dataset", "OASIS3 brain MRI",
                 "--logs-dir", str(tmp_path / "l"), "--results-dir", str(tmp_path / "r")])
    with pytest.raises(ValueError):
        r4.main(["--dataset", "ixi", "--confirm-gpu",
                 "--logs-dir", str(tmp_path / "l"), "--results-dir", str(tmp_path / "r")])


def test_paper4_remote_function_carries_the_runtime_assertion():
    src = (ROOT / "modal_runners" / "run_04_reg_uncertainty_modal.py").read_text(encoding="utf-8")
    assert "assert_abdomen_ct_only(dataset)" in src


# ------------------------- tools/sanitize_trace.py -------------------------

def test_redact_text_removes_every_secret_shape_and_pii():
    clean, counts = st.redact_text(_sample_text(), deny_terms=["AcmeCorp"])
    assert st.find_violations(clean) == []
    for ph in [
        "<REDACTED:HF_TOKEN>", "<REDACTED:OPENAI_STYLE_KEY>", "<REDACTED:ANTHROPIC_KEY>",
        "<REDACTED:GITHUB_TOKEN>", "<REDACTED:GITHUB_FINE_GRAINED_PAT>",
        "<REDACTED:AWS_ACCESS_KEY_ID>", "<REDACTED:MODAL_ACCESS_KEY>",
        "<REDACTED:MODAL_SECRET_KEY>", "<REDACTED:SLACK_TOKEN>", "<REDACTED:BEARER_TOKEN>",
        "<REDACTED:JWT>", "<REDACTED:PRIVATE_KEY_HEADER>", "<REDACTED:EMAIL>",
        "<REDACTED:IPV4>", "<HOME>/Projects/hack-hf-neurips-repro/secret.txt", "<DENY:AcmeCorp>",
    ]:
        assert ph in clean, ph
    for raw in [HF_TOKEN, SK_KEY, SK_ANT, GHP, GITHUB_PAT, AKIA, MODAL_AK, MODAL_AS, SLACK,
                EMAIL, IP, "/Users/researcher", "codename AcmeCorp"]:
        assert raw not in clean
    assert counts["HF_TOKEN"] == 1 and counts["DENY:AcmeCorp"] == 1 and counts["HOME_PATH"] == 1


def test_redact_text_is_deterministic():
    a, ca = st.redact_text(_sample_text(), ["AcmeCorp"])
    b, cb = st.redact_text(_sample_text(), ["AcmeCorp"])
    assert a == b and ca == cb


def test_find_violations_flags_raw_secrets_but_not_placeholders():
    v = st.find_violations(_sample_text())
    names = {x["pattern"] for x in v}
    assert {"HF_TOKEN", "OPENAI_STYLE_KEY", "ANTHROPIC_KEY", "GITHUB_TOKEN", "JWT"} <= names
    assert st.find_violations("<REDACTED:HF_TOKEN> <HOME>/x") == []


def test_find_violations_never_leaks_secret_characters():
    """Only pattern name, location and length may be reported - zero chars of the match."""
    text = _sample_text()
    v = st.find_violations(text)
    assert v
    blob = json.dumps(v)
    for item in v:
        assert set(item) == {"pattern", "location", "length"}
        assert item["pattern"] in dict(st._CANONICAL_SECRET_PATTERNS)
        assert isinstance(item["location"], int) and isinstance(item["length"], int)
        chunk = text[item["location"]:item["location"] + item["length"]]
        assert chunk and chunk not in blob  # no fragment of the secret is printed
        assert chunk[:6] not in blob


def test_sanitize_obj_recurses_into_nested_structures():
    obj = {"path": HOME_PATH, "items": [HF_TOKEN, {"nested": {"ip": IP, "n": 5}}]}
    clean, _ = st.sanitize_obj(obj, ["AcmeCorp"])
    blob = json.dumps(clean)
    assert st.find_violations(blob) == []
    assert "<HOME>" in blob and "<REDACTED:HF_TOKEN>" in blob and "<REDACTED:IPV4>" in blob
    assert clean["items"][1]["nested"]["n"] == 5


def _write_vibe_export(base: pathlib.Path) -> pathlib.Path:
    export = {"sessions": [
        {"messages": [
            {"role": "user", "content": f"run with {HF_TOKEN} at {HOME_PATH}"},
            {"role": "assistant", "content": f"using key {SK_KEY}, mail {EMAIL}"},
        ]},
        {"messages": [{"role": "user", "content": f"modal creds {MODAL_AK} {MODAL_AS}"}]},
    ]}
    (base / "export.json").write_text(json.dumps(export), encoding="utf-8")
    sess = base / "session"
    sess.mkdir()
    (sess / "s1.json").write_text(json.dumps({"trace": [f"gh {GHP}", f"jwt {JWT}", f"pat {GITHUB_PAT}"]}),
                                  encoding="utf-8")
    (base / "trace.jsonl").write_text(
        json.dumps({"line": f"auth {BEARER}"}) + "\n" + "\n" + json.dumps({"line": f"aws {AKIA}"}) + "\n",
        encoding="utf-8")
    (base / "notes.md").write_text(
        f"# notes\npath {HOME_PATH}, ip {IP}, slack {SLACK}, key {SK_ANT}, deny AcmeCorp\n{ PRIVKEY }\n",
        encoding="utf-8")
    return base


def test_sanitize_file_handles_vibe_export_jsonl_and_markdown(tmp_path):
    src = _write_vibe_export(tmp_path)
    records, counts = [], {}
    files = st.collect_inputs([str(src)])
    assert len(files) == 4
    for f in files:
        recs, c = st.sanitize_file(f, ["AcmeCorp"])
        records.extend(recs)
        for k, v in c.items():
            counts[k] = counts.get(k, 0) + v
    blob = json.dumps(records)
    assert st.find_violations(blob) == []
    assert len(records) == 6  # 2 sessions + 1 session file + 2 jsonl lines + 1 markdown
    assert counts["HF_TOKEN"] == 1 and counts["EMAIL"] == 1 and counts["DENY:AcmeCorp"] == 1


def test_main_happy_path_writes_clean_jsonl_and_dataset_card(tmp_path, capsys):
    src = _write_vibe_export(tmp_path)
    out = tmp_path / "out" / "clean.jsonl"
    card = tmp_path / "out" / "README.md"
    rc = st.main([str(src), "--output", str(out), "--card", str(card),
                  "--deny-term", "AcmeCorp", "--name", "test-trace"])
    assert rc == 0
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines and all(json.loads(l) for l in lines)
    assert st.find_violations(out.read_text(encoding="utf-8")) == []
    card_text = card.read_text(encoding="utf-8")
    assert card_text.startswith("---\n") and "test-trace" in card_text
    assert "Redactions applied" in card_text and "fail-closed" in card_text
    assert "zero secret-pattern matches" in capsys.readouterr().out


def test_main_fail_closed_exit_4_and_writes_nothing_when_a_shape_survives(tmp_path, monkeypatch):
    src = _write_vibe_export(tmp_path)
    out = tmp_path / "clean.jsonl"
    # simulate a redaction pattern miss: HF_TOKEN no longer redacted, but the
    # fail-closed validator still knows the canonical shape and must refuse
    monkeypatch.setattr(st, "SECRET_PATTERNS", [p for p in st.SECRET_PATTERNS if p[0] != "HF_TOKEN"])
    rc = st.main([str(src), "--output", str(out)])
    assert rc == 4
    assert not out.exists()


def test_main_missing_input_returns_2(tmp_path):
    assert st.main([str(tmp_path / "nope"), "--output", str(tmp_path / "o.jsonl")]) == 2


def test_main_malformed_json_exits_2_cleanly_without_traceback(tmp_path, capsys):
    bad = tmp_path / "broken.json"
    bad.write_text('{"sessions": [not json', encoding="utf-8")
    out = tmp_path / "clean.jsonl"
    rc = st.main([str(bad), "--output", str(out)])
    assert rc == 2
    assert not out.exists()
    err = capsys.readouterr().err
    assert "not valid JSON" in err
    assert "Traceback" not in err


def test_main_malformed_jsonl_line_exits_2_cleanly_without_traceback(tmp_path, capsys):
    bad = tmp_path / "broken.jsonl"
    bad.write_text(json.dumps({"ok": 1}) + "\n" + "{oops not jsonl\n", encoding="utf-8")
    out = tmp_path / "clean.jsonl"
    rc = st.main([str(bad), "--output", str(out)])
    assert rc == 2
    assert not out.exists()
    err = capsys.readouterr().err
    assert "not valid JSON" in err
    assert "Traceback" not in err


def test_main_fail_closed_stderr_reports_no_secret_characters(tmp_path, monkeypatch, capsys):
    src = _write_vibe_export(tmp_path)
    out = tmp_path / "clean.jsonl"
    # simulate a redaction miss so the fail-closed path prints violation lines
    monkeypatch.setattr(st, "SECRET_PATTERNS", [p for p in st.SECRET_PATTERNS if p[0] != "HF_TOKEN"])
    rc = st.main([str(src), "--output", str(out)])
    assert rc == 4
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert HF_TOKEN not in err and HF_TOKEN[:6] not in err  # zero secret chars on stderr


# ------------------------- end-to-end CLI subprocess checks -------------------------

def test_runner_cli_dry_run_subprocess(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "modal_runners.run_01_medmarks_modal", "--dry-run",
         "--logs-dir", str(tmp_path / "logs"), "--results-dir", str(tmp_path / "results")],
        cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert '"mode": "dry-run"' in proc.stdout
    assert list((tmp_path / "logs" / "medmarks").glob("*.json"))
    assert not (tmp_path / "results" / "medmarks").exists()


def test_sanitize_cli_subprocess(tmp_path):
    src = _write_vibe_export(tmp_path)
    out = tmp_path / "clean.jsonl"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "sanitize_trace.py"), str(src),
         "--output", str(out), "--deny-term", "AcmeCorp"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert out.exists()
    assert st.find_violations(out.read_text(encoding="utf-8")) == []
