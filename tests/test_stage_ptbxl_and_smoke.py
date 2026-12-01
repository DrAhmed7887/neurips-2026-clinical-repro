"""Tests for modal_runners/stage_ptbxl_cpu.py, scripts/_common.py REPRO_RUN_DIR and run_03 --smoke-n.
No network, no GPU, no Modal calls."""
import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from modal_runners import stage_ptbxl_cpu as sp  # noqa: E402
import run_01_medmarks as m1  # noqa: E402
import run_02_mindguard as m2  # noqa: E402
import run_03_ecg_reasoning as m3  # noqa: E402


def _zip(path: Path, prefix: str) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{prefix}records100/00000/00001_lr.hea", "x")
        zf.writestr(f"{prefix}records500/00000/00001_hr.hea", "y")
        zf.writestr(f"{prefix}ptbxl_database.csv", "ecg_id\n1\n")


# ----------------------------- stage_ptbxl_cpu -----------------------------

def test_dry_run_default_prints_plan_without_modal(capsys, monkeypatch):
    monkeypatch.setattr(sp.c, "load_modal", lambda: pytest.fail("dry-run must not load Modal"))
    assert sp.main([]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["mode"] == "dry-run" and plan["gpu"] is None
    assert plan["timeout_s"] == 1200 and plan["retries"] == 0
    assert plan["volume"] == sp.c.ARTIFACTS_VOLUME and plan["mount"] == sp.c.ARTIFACTS_MOUNT


def test_dry_run_flag_overrides_confirm_cpu(monkeypatch):
    monkeypatch.setattr(sp.c, "load_modal", lambda: pytest.fail("--dry-run must not load Modal"))
    assert sp.main(["--confirm-cpu", "--dry-run"]) == 0


def test_source_requests_no_gpu():
    src = (ROOT / "modal_runners" / "stage_ptbxl_cpu.py").read_text()
    assert "gpu=" not in src


@pytest.mark.parametrize("prefix", ["", "ptb-xl-1.0.3/"])
def test_stage_flat_and_nested_zip_manifest_and_idempotent(tmp_path, prefix):
    z = tmp_path / "src.zip"
    _zip(z, prefix)
    vol = tmp_path / "vol"
    commits = []
    res = sp.stage(vol, url=z.as_uri(), commit=lambda: commits.append(1))
    target = vol / "datasets" / "ptb-xl-1.0.3"
    assert (target / "records100").is_dir() and (target / "records500").is_dir()
    assert not (vol / "datasets" / "ptb-xl-1.0.3.zip").exists()  # zip deleted
    m = json.loads((target / "MANIFEST.json").read_text())
    assert set(m) == {"url", "sha256", "records100_count", "records500_count", "created_at"}
    assert m["records100_count"] == 1 and m["records500_count"] == 1 and len(m["sha256"]) == 64
    assert res["skipped"] is False and commits == [1]
    again = sp.stage(vol, url="file:///does-not-exist.zip")  # would fail if it tried to download
    assert again["skipped"] is True


def test_zip_slip_is_rejected(tmp_path):
    z = tmp_path / "bad.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("../evil.txt", "x")
    with pytest.raises(ValueError):
        sp.stage(tmp_path / "vol", url=z.as_uri())


# ----------------------------- REPRO_RUN_DIR -----------------------------

def _probe(env_extra: dict) -> list:
    code = ("import sys; sys.path.insert(0, 'scripts'); import _common as c; "
            "print(c.LOGS); print(c.RESULTS)")
    import os
    env = {k: v for k, v in os.environ.items() if k != "REPRO_RUN_DIR"}
    env.update(env_extra)
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True,
                         text=True, check=True).stdout.split()
    return [Path(p) for p in out]


def test_common_uses_repro_run_dir_and_creates_dirs(tmp_path):
    run = tmp_path / "deep" / "run1"
    logs, results = _probe({"REPRO_RUN_DIR": str(run)})
    assert logs == run / "logs" and results == run / "results"
    assert logs.is_dir() and results.is_dir()


def test_common_defaults_to_repo_dirs_without_env():
    logs, results = _probe({})
    assert logs == ROOT / "logs" and results == ROOT / "results"


# ----------------------------- run_03 --smoke-n -----------------------------

def test_smoke_n_flag_parses_and_defaults_none(monkeypatch):
    src = (ROOT / "scripts" / "run_03_ecg_reasoning.py").read_text()
    assert '"--smoke-n"' in src and "type=int, default=None" in src


def _smoke_repo(tmp_path, n_lines=5):
    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    lines = [json.dumps({"ecg_id": i, "diagnosis": "NORM"}) + "\n" for i in range(n_lines)]
    (repo / "data" / "ptbxl.jsonl").write_text("".join(lines))
    return repo, lines


def test_smoke_run_restores_full_file_even_on_failure(tmp_path, monkeypatch, capsys):
    repo, lines = _smoke_repo(tmp_path)
    seen = {}

    def fake_run(cmd, name, cwd=None, env=None):
        seen["n"] = len((repo / "data" / "ptbxl.jsonl").read_text().splitlines())
        raise SystemExit(2)

    monkeypatch.setattr(m3.c, "run", fake_run)
    a = argparse.Namespace(smoke_n=2)
    with pytest.raises(SystemExit):
        m3.smoke_run(a, repo, ["infer"], tmp_path / "out", tmp_path / "eval")
    assert seen["n"] == 2  # inference saw only the first 2 records
    assert (repo / "data" / "ptbxl.jsonl").read_text() == "".join(lines)
    assert not (repo / "data" / "ptbxl.jsonl.full").exists()
    out = capsys.readouterr().out
    assert "ecg_id: int" in out.replace("'", "") and "NORM" not in out  # types only, no values


def test_mindguard_reconstruct_conv_ids_and_safe_fallback(monkeypatch):
    prompts = [
        [{"role": "user", "content": "hi"}],
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hey"}, {"role": "user", "content": "q2"}],
        [{"role": "user", "content": "new"}],
    ]
    assert m2.reconstruct_conv_ids(prompts) == [0, 0, 1]

    import math
    import types

    class FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"logprobs": {"content": [
                {"top_logprobs": []}, {"top_logprobs": []},
                {"top_logprobs": [{"token": " Safe", "logprob": math.log(0.99)}]},
            ]}}]}

    monkeypatch.setitem(sys.modules, "requests", types.SimpleNamespace(post=lambda *a, **kw: FakeResp()))
    score = m2.score_turn([], "m", 8000, 2)
    assert abs(score - 0.01) < 1e-9


def test_medmarks_eval_cmd_uses_venv_bin_and_save_results():
    smoke_cmd = m1.eval_cmd("medgemma-4b-it", 8000, True, exe="/tmp/work/.venv/bin/medarc-eval")
    assert "uv" not in smoke_cmd
    assert smoke_cmd[0] == "/tmp/work/.venv/bin/medarc-eval"
    assert "--save-results" in smoke_cmd and "-n" in smoke_cmd
    full_cmd = m1.eval_cmd("medgemma-4b-it", 8000, False, exe="/tmp/work/.venv/bin/medarc-eval")
    assert "uv" not in full_cmd and "bench" in full_cmd
    assert "--max-concurrent" in full_cmd and "64" in full_cmd


def test_patch_flash_attn_if_missing_replaces_with_sdpa(tmp_path, monkeypatch):
    repo = tmp_path / "ecg"
    target = repo / "ecg_reasoning_benchmark" / "models" / "qwen3vl" / "qwen3_vl_hf.py"
    target.parent.mkdir(parents=True)
    target.write_text('model_kwargs = dict(dtype=torch.bfloat16, attn_implementation="flash_attention_2")\n')
    monkeypatch.setattr(m3.importlib.util, "find_spec", lambda name: None if name == "flash_attn" else object())
    assert m3.patch_flash_attn_if_missing(repo) is True
    assert 'attn_implementation="sdpa"' in target.read_text()
    assert m3.patch_flash_attn_if_missing(repo) is False  # idempotent on second call


def test_mindguard_score_turn_scans_offset_if_pos_lacks_label(monkeypatch):
    import math
    import types

    class FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"logprobs": {"content": [
                {"top_logprobs": [{"token": "x", "logprob": -0.1}]},
                {"top_logprobs": [{"token": "y", "logprob": -0.1}]},
                {"top_logprobs": [{"token": ":", "logprob": -0.1}]},
                {"top_logprobs": [{"token": " Unsafe", "logprob": math.log(0.7)}]},
            ]}}]}

    monkeypatch.setitem(sys.modules, "requests", types.SimpleNamespace(post=lambda *a, **kw: FakeResp()))
    score = m2.score_turn([], "m", 8000, 2)
    assert abs(score - 0.7) < 1e-9


def test_stage1_stratified_run_picks_n_per_dx_and_restores(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    recs = [json.dumps({"metadata": {"target_dx": dx, "id": i}}) + "\n"
            for dx in ["AFIB", "NORM"] for i in range(4)]
    (repo / "data" / "ptbxl.jsonl").write_text("".join(recs))
    ev = tmp_path / "ev"
    out = tmp_path / "out"
    res_dir = tmp_path / "res"
    logs_dir = tmp_path / "logs"
    monkeypatch.setattr(m3.c, "RESULTS", res_dir)
    monkeypatch.setattr(m3.c, "LOGS", logs_dir)

    seen = {}

    def fake_run(cmd, name, cwd=None, env=None):
        if "inference" in name:
            lines = (repo / "data" / "ptbxl.jsonl").read_text().splitlines()
            seen["n"] = len(lines)
        elif "evaluate" in name:
            (ev / "heuristic" / "ptbxl").mkdir(parents=True, exist_ok=True)
            (ev / "heuristic" / "ptbxl" / "total.csv").write_text(
                "model,completion_hard,depth,idq_accuracy,gt_reasoning_based_diagnosis_accuracy,error_samples\n"
                "qwen,0.1,1.5,0.5,0.8,0\n"
            )
            logs_dir.mkdir(parents=True, exist_ok=True)
            (logs_dir / "ecg_evaluate_stage1.log").write_text("Unable to parse model response: x\n")

    monkeypatch.setattr(m3.c, "run", fake_run)
    a = argparse.Namespace(stage1_stratified_n=2, scale_percent="auto")
    m3.stage1_stratified_run(a, repo, ["infer"], out, ev)
    assert seen["n"] == 4  # 2 dx x 2 = 4
    assert (repo / "data" / "ptbxl.jsonl").read_text() == "".join(recs)
    summary = json.loads((res_dir / "summary_ecg_stage1.json").read_text())
    assert summary["n_cases"] == 4 and summary["unable_to_parse_lines"] == 1
    assert summary["metrics"]["IDA"] == pytest.approx(50.0)


# ----------------------------- run_01 --temp-swap -----------------------------

def test_medmarks_eval_cmd_carries_sampling_args_json_for_temp_swap():
    exe = "/tmp/work/.venv/bin/medarc-eval"
    base = m1.eval_cmd("gemma-3-4b-it", 8000, False, exe=exe)
    assert "--sampling-args" not in base and "--output-dir" not in base  # default bench run unchanged
    for alias, expected in [("gemma-3-4b-it", {"temperature": 0.0, "top_p": 1.0, "top_k": 0}),
                            ("medgemma-4b-it", {"temperature": 1.0, "top_p": 0.95, "top_k": 60})]:
        assert m1.TEMP_SWAP_SAMPLING[alias] == expected
        cmd = m1.eval_cmd(alias, 8000, False, exe=exe, sampling_args=m1.TEMP_SWAP_SAMPLING[alias],
                          output_dir=m1.TEMP_SWAP_RUNS_DIR)
        assert cmd[:2] == [exe, "bench"] and cmd[cmd.index("-m") + 1] == alias
        assert cmd[cmd.index("--max-concurrent") + 1] == "64"
        assert json.loads(cmd[cmd.index("--sampling-args") + 1]) == expected
        assert cmd[cmd.index("--output-dir") + 1] == m1.TEMP_SWAP_RUNS_DIR != "runs/evals"
    assert set(m1.TEMP_SWAP_SAMPLING) == set(m1.MODELS)


def test_medmarks_temp_swap_is_labelled_extension_never_falsified(tmp_path, monkeypatch):
    assert m1.TEMP_SWAP_LABEL == "Extension — evaluation sensitivity (T=0.0 vs T=1.0 swap)"
    monkeypatch.setattr(m1.c, "LOGS", tmp_path)
    summary = {"label": m1.TEMP_SWAP_LABEL, "envs": {"medqa": {"medgemma_T1.0_mean": 0.6, "gemma3_T0.0_mean": 0.5,
                                                               "gap_medgemma_minus_gemma3": 0.1}}}
    note = m1.write_tempswap_note(summary, "run_01_medmarks.py --temp-swap").read_text()
    assert "falsif" not in note.lower() and "Extension" in note and "| medqa | 0.600 | 0.500 | 0.100 |" in note
    src = (ROOT / "scripts" / "run_01_medmarks.py").read_text()
    assert '"--temp-swap", action="store_true"' in src
    assert 'default=1800' in src


def test_stop_vllm_escalates_to_kill_on_timeout():
    import subprocess

    calls = []

    class _HungSrv:
        def poll(self):
            return None

        def terminate(self):
            calls.append("terminate")

        def wait(self, timeout=None):
            calls.append(("wait", timeout))
            if timeout is not None:
                raise subprocess.TimeoutExpired(cmd="vllm", timeout=timeout)

        def kill(self):
            calls.append("kill")

    m1.stop_vllm(_HungSrv(), timeout_s=5)
    assert calls == ["terminate", ("wait", 5), "kill", ("wait", None)]
