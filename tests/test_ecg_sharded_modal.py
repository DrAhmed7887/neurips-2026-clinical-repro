"""Offline unit tests for modal_runners/run_03_ecg_sharded_modal.py (zero GPU, zero Modal)."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Dict, List

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from modal_runners import common as mc  # noqa: E402
from modal_runners import run_03_ecg_sharded_modal as sharded  # noqa: E402
import run_03_ecg_reasoning as m3  # noqa: E402


class _FakeImage:
    def __init__(self, calls: List[tuple]) -> None:
        self.calls = calls

    def _rec(self, name: str, *a: Any, **kw: Any) -> "_FakeImage":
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


class _FakeModal:
    def __init__(self) -> None:
        self.image_calls: List[tuple] = []
        self.functions: List[Dict[str, Any]] = []
        self.volumes: List[tuple] = []
        outer = self

        class Image:
            @staticmethod
            def debian_slim(python_version=None):
                outer.image_calls.append(("debian_slim", (), {"python_version": python_version}))
                return _FakeImage(outer.image_calls)

        class Secret:
            @staticmethod
            def from_name(name):
                return ("secret", name)

        class Volume:
            def __init__(self, name):
                self.name = name

            @staticmethod
            def from_name(name, *, create_if_missing=False):
                outer.volumes.append((name, create_if_missing))
                return Volume(name)

        class App:
            def __init__(self, name):
                self.name = name

            def function(self, **kwargs):
                def deco(fn):
                    outer.functions.append({"name": fn.__name__, "fn": fn, "kwargs": kwargs})
                    return fn
                return deco

        self.Image, self.Secret, self.Volume, self.App = Image, Secret, Volume, App


@pytest.mark.parametrize("num_shards", [1, 5, 8, 10, 16])
def test_split_indices_covers_all_3084_without_gaps_or_overlap(num_shards):
    slices = sharded.split_indices(3084, num_shards)
    assert len(slices) == num_shards
    covered: List[int] = []
    for i, (s, e) in enumerate(slices):
        assert 0 <= s <= e <= 3084
        if i > 0:
            assert s == slices[i - 1][1]
        covered.extend(range(s, e))
    assert covered == list(range(3084))


def test_split_indices_when_shards_exceed_total():
    slices = sharded.split_indices(5, 10)
    assert slices == [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 5), (5, 5), (5, 5), (5, 5), (5, 5)]


def test_dry_run_default_computes_sharded_cap_without_modal(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(mc, "load_modal", lambda: pytest.fail("dry-run must never load Modal"))
    with pytest.raises(SystemExit) as exc:
        sharded.main(["--num-shards", "8", "--gpu", "A10G", "--timeout", "5400",
                      "--logs-dir", str(tmp_path / "l"), "--results-dir", str(tmp_path / "r")])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    top = json.loads(out[out.index("{"):])
    plan = top["plan"]
    assert top["mode"] == "dry-run"
    assert plan["num_shards"] == 8
    assert plan["hf_hub_offline"] is True
    assert plan["per_shard_worst_case_cap_usd"] == pytest.approx(mc.worst_case_cap_usd(5400, "A10G", 0))
    assert plan["worst_case_cap_usd"] == pytest.approx(8 * plan["per_shard_worst_case_cap_usd"])


def test_portfolio_floor_blocks_when_sharded_cap_exceeds_headroom(tmp_path, monkeypatch):
    monkeypatch.setattr(mc, "load_modal", lambda: pytest.fail("blocked run must never load Modal"))
    monkeypatch.setenv(mc.ENV_REMAINING_CREDITS, "20.00")  # only $5 usable above $15 floor
    with pytest.raises(SystemExit) as exc:
        sharded.main(["--confirm-gpu", "--num-shards", "8", "--gpu", "A10G", "--timeout", "5400",
                      "--logs-dir", str(tmp_path / "l"), "--results-dir", str(tmp_path / "r")])
    assert exc.value.code == mc.EXIT_FATAL


def test_build_app_wires_gpu_shard_and_cpu_merge(tmp_path, monkeypatch):
    fm = _FakeModal()
    monkeypatch.setattr(mc, "load_modal", lambda: fm)
    args = sharded.parse_args(["--num-shards", "8", "--logs-dir", str(tmp_path / "l"),
                               "--results-dir", str(tmp_path / "r")])
    app, run_shard, merge_fn = sharded.build_app(args)
    assert app.name == "hack-hf-neurips-repro-ecg-sharded"
    assert len(fm.functions) == 2
    by_name = {f["name"]: f["kwargs"] for f in fm.functions}
    assert by_name["run_shard"]["gpu"] == "A10G"
    assert by_name["run_shard"]["serialized"] is True
    assert set(by_name["run_shard"]["volumes"]) == {"/artifacts", "/root/.cache/huggingface"}
    assert "gpu" not in by_name["merge_and_evaluate"]
    assert by_name["merge_and_evaluate"]["serialized"] is True
    assert set(by_name["merge_and_evaluate"]["volumes"]) == {"/artifacts"}
    assert all(c[1][0] != str(ROOT) for c in fm.image_calls if c[0] == "add_local_dir")


def test_build_app_merge_takes_model_name_and_variant(tmp_path, monkeypatch):
    import inspect
    fm = _FakeModal()
    monkeypatch.setattr(mc, "load_modal", lambda: fm)
    args = sharded.parse_args(["--logs-dir", str(tmp_path / "l"), "--results-dir", str(tmp_path / "r")])
    sharded.build_app(args)
    merge = next(f["fn"] for f in fm.functions if f["name"] == "merge_and_evaluate")
    params = list(inspect.signature(merge).parameters)
    assert params[:6] == ["run_id", "num_shards", "mode", "model_name", "model_variant", "git_sha"]


# ------------------------- shard slicing (scripts/run_03_ecg_reasoning.py) -------------------------

@pytest.mark.parametrize("total,shards", [(0, 1), (5, 10), (7, 3), (3084, 8), (3084, 10)])
def test_script_split_indices_identical_to_runner(total, shards):
    assert m3.split_indices(total, shards) == sharded.split_indices(total, shards)
    assert m3._local_split_indices(total, shards) == sharded.split_indices(total, shards)


def _ptbxl_repo(tmp_path, n=10):
    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    dxs = ["AFIB", "NORM", "LBBB"]
    lines = [json.dumps({"metadata": {"id": f"s{i}", "target_dx": dxs[i % 3], "ecg_id": 100 + i}}) + "\n"
             for i in range(n)]
    (repo / "data" / "ptbxl.jsonl").write_text("".join(lines))
    return repo, lines


def _fake_infer_writer(repo, out, folder, seen):
    def fake_run(cmd, name, cwd=None, env=None):
        sub = (repo / "data" / "ptbxl.jsonl").read_text().splitlines()
        seen["lines"] = sub
        seen["name"] = name
        for ln in sub:
            md = json.loads(ln)["metadata"]
            p = out / folder / "ptbxl" / md["target_dx"] / f"{md['id']}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"metadata": md}))
    return fake_run


def test_shard_run_truncates_slices_writes_manifest_and_restores(tmp_path, monkeypatch):
    repo, lines = _ptbxl_repo(tmp_path)
    out = tmp_path / "work" / "out"
    monkeypatch.setattr(m3.c, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(m3.c, "LOGS", tmp_path / "logs")
    monkeypatch.delenv("REPRO_RUN_DIR", raising=False)
    seen: Dict[str, Any] = {}
    a = argparse.Namespace(smoke_n=7, model_name="qwen3-vl-hf", model_variant="8B-Instruct")
    monkeypatch.setattr(m3.c, "run", _fake_infer_writer(repo, out, "qwen3-vl-hf_8B-Instruct", seen))
    man = m3.shard_run(a, repo, ["infer"], out, 1, 3, "teacher-forced")
    # 7 lines over 3 shards -> (0,3), (3,5), (5,7): shard 1 sees lines 3 and 4 only
    assert (man["start"], man["end"], man["total_lines"], man["slice_count"]) == (3, 5, 7, 2)
    assert man["sample_ids"] == ["s3", "s4"] and man["outputs_found"] == 2 and man["outputs_missing"] == []
    assert seen["lines"] == [ln.rstrip("\n") for ln in lines[3:5]]
    assert seen["name"] == "ecg_inference_shard01"
    on_disk = json.loads((tmp_path / "results" / "slice_manifest.json").read_text())
    assert on_disk["shard_idx"] == 1 and on_disk["num_shards"] == 3
    assert on_disk["model_folder"] == "qwen3-vl-hf_8B-Instruct"
    assert (repo / "data" / "ptbxl.jsonl").read_text() == "".join(lines)
    assert not (repo / "data" / "ptbxl.jsonl.full").exists()


def test_shard_run_fails_loudly_when_predictions_missing_and_still_restores(tmp_path, monkeypatch):
    repo, lines = _ptbxl_repo(tmp_path)
    monkeypatch.setattr(m3.c, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(m3.c, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(m3.c, "run", lambda *a, **k: None)  # inference "ran" but wrote nothing
    a = argparse.Namespace(smoke_n=None, model_name="qwen3-vl-hf", model_variant="8B-Instruct")
    with pytest.raises(SystemExit):
        m3.shard_run(a, repo, ["infer"], tmp_path / "out", 0, 2, "teacher-forced")
    assert (repo / "data" / "ptbxl.jsonl").read_text() == "".join(lines)
    assert not (repo / "data" / "ptbxl.jsonl.full").exists()


def test_shard_env_reads_both_vars_or_none(monkeypatch):
    monkeypatch.delenv("ECG_SHARD_INDEX", raising=False)
    monkeypatch.delenv("ECG_SHARD_TOTAL", raising=False)
    assert m3.shard_env() is None
    monkeypatch.setenv("ECG_SHARD_INDEX", "2")
    assert m3.shard_env() is None  # both are required
    monkeypatch.setenv("ECG_SHARD_TOTAL", "8")
    assert m3.shard_env() == (2, 8)
    monkeypatch.setenv("ECG_SHARD_INDEX", "8")
    with pytest.raises(SystemExit):
        m3.shard_env()


# ------------------------- model loader patch -------------------------

QWEN_SRC = (
    'class Qwen3VLHFModel(BaseModel):\n'
    '    def __init__(self, model_variant: str = "32B-Instruct"):\n'
    '        self.model_variant = model_variant\n\n'
    '        model_id = f"Qwen/Qwen3-VL-{model_variant}"\n\n'
    '        model_kwargs = dict(dtype=torch.bfloat16, attn_implementation="flash_attention_2", device_map="auto")\n'
)


def _qwen_repo(tmp_path):
    repo = tmp_path / "ecg"
    target = repo / "ecg_reasoning_benchmark" / "models" / "qwen3vl" / "qwen3_vl_hf.py"
    target.parent.mkdir(parents=True)
    target.write_text(QWEN_SRC)
    return repo, target


def _model_id(src: str, variant: str) -> str:
    line = next(ln.strip() for ln in src.splitlines() if ln.strip().startswith("model_id ="))
    ns: Dict[str, Any] = {"model_variant": variant}
    exec(line, ns)  # noqa: S102 - evaluates the single patched assignment only
    return ns["model_id"]


def test_patch_model_loader_uses_repo_id_variant_and_keeps_default(tmp_path, monkeypatch):
    repo, target = _qwen_repo(tmp_path)
    monkeypatch.setattr(m3.importlib.util, "find_spec", lambda name: None if name == "flash_attn" else object())
    done = m3.patch_model_loader(repo, "PKUDigitalHealth/ECG-R1-8B-RL")
    assert done == {"sdpa": True, "repo_id": True}
    src = target.read_text()
    assert 'attn_implementation="sdpa"' in src
    assert _model_id(src, "PKUDigitalHealth/ECG-R1-8B-RL") == "PKUDigitalHealth/ECG-R1-8B-RL"
    assert _model_id(src, "8B-Instruct") == "Qwen/Qwen3-VL-8B-Instruct"  # backward compatible
    assert m3.patch_model_loader(repo, "PKUDigitalHealth/ECG-R1-8B-RL") == {"sdpa": False, "repo_id": False}
    assert target.read_text() == src  # idempotent


def test_patch_model_loader_leaves_model_id_alone_for_plain_variant(tmp_path, monkeypatch):
    repo, target = _qwen_repo(tmp_path)
    monkeypatch.setattr(m3.importlib.util, "find_spec", lambda name: object())  # flash_attn present
    assert m3.patch_model_loader(repo, "8B-Instruct") == {"sdpa": False, "repo_id": False}
    assert target.read_text() == QWEN_SRC


def test_model_folder_matches_upstream_naming():
    a = argparse.Namespace(model_name="qwen3-vl-hf", model_variant="PKUDigitalHealth/ECG-R1-8B-RL")
    assert m3.model_folder(a) == "qwen3-vl-hf_PKUDigitalHealth/ECG-R1-8B-RL"
    assert m3.model_folder(argparse.Namespace()) == "qwen3-vl-hf_8B-Instruct"
    assert sharded.model_folder_name("qwen3-vl-hf", "8B-Instruct") == "qwen3-vl-hf_8B-Instruct"


# ------------------------- runner forwarding -------------------------

def test_execute_shard_work_forwards_model_flags_and_env(monkeypatch):
    seen: Dict[str, Any] = {}

    def fake_remote_execute(slug, cmd, **kw):
        seen.update({"slug": slug, "cmd": list(cmd), **kw})
        return {"returncode": 0}

    monkeypatch.setattr(mc, "remote_execute", fake_remote_execute)
    sharded._execute_shard_work(
        3, 8, mode="teacher-forced", model_name="qwen3-vl-hf", model_variant="PKUDigitalHealth/ECG-R1-8B-RL",
        ptbxl_dir="/artifacts/datasets/ptb-xl-1.0.3", max_samples=None, run_id="r1", force_rerun=False,
        warm_cache=False, git_sha=None, volumes={})
    cmd = seen["cmd"]
    assert seen["slug"] == "ecg-sharded-shard-03"
    assert cmd[cmd.index("--model-name") + 1] == "qwen3-vl-hf"
    assert cmd[cmd.index("--model-variant") + 1] == "PKUDigitalHealth/ECG-R1-8B-RL"
    assert cmd[cmd.index("--stage") + 1] == "2" and "--smoke-n" not in cmd
    env = seen["extra_env"]
    assert (env["ECG_SHARD_INDEX"], env["ECG_SHARD_TOTAL"]) == ("3", "8")
    assert env["ECG_MODEL_VARIANT"] == "PKUDigitalHealth/ECG-R1-8B-RL"
    assert json.loads(env["ECG_SHARD_CONFIG_JSON"])["shard_dir"].endswith("runs/ecg-sharded-shard-03/r1")


def test_paper_reference_copy_matches_script():
    assert sharded.PAPER_REFERENCE == m3.PAPER
    assert sharded.UPSTREAM_SHA == m3.SHA


# ------------------------- merge_and_evaluate aggregation (mocked evaluator) -------------------------

FOLDER = "qwen3-vl-hf_8B-Instruct"
DXS = [f"DX{k:02d}" for k in range(17)]


def _make_shard(root, run_id, idx, samples, *, completed=True, write=None):
    sdir = mc.run_dir_for(sharded.shard_slug(idx), run_id, root)
    (sdir / "results").mkdir(parents=True)
    man = {"shard_idx": idx, "slice_count": len(samples), "start": 0, "end": len(samples),
           "model_folder": FOLDER, "out_dir": "work/out", "samples": samples}
    (sdir / "results" / "slice_manifest.json").write_text(json.dumps(man))
    for s in (samples if write is None else write):
        p = sdir / "work" / "out" / FOLDER / "ptbxl" / s["target_dx"] / f"{s['id']}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"metadata": {"id": s["id"], "target_dx": s["target_dx"], "ecg_id": s["ecg_id"]}}))
    if completed:
        mc.write_completed_marker(sdir, 0, run_id)
    return sdir


def _samples(ids):
    return [{"id": f"s{i}", "target_dx": DXS[i % 17], "ecg_id": str(100 + i)} for i in ids]


class _FakeEval:
    def __init__(self):
        self.calls: List[List[str]] = []

    def __call__(self, cmd, log_path, cwd=None):
        self.calls.append(list(cmd))
        save = pathlib.Path(cmd[cmd.index("--save-dir") + 1]) / "heuristic" / "ptbxl"
        save.mkdir(parents=True, exist_ok=True)
        header = ("model,idq_accuracy,completion_hard,completion_soft,depth,gt_reasoning_based_diagnosis_accuracy,"
                  "self_reasoning_based_diagnosis_accuracy,error_samples\n")
        row = f"{FOLDER},0.5,0.25,0.5,1.5,0.75,0.25,0\n"
        (save / "total.csv").write_text(header + row)
        for dx in DXS:
            (save / f"{dx}.csv").write_text(header + row)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("Unable to parse model response: a\nok\nUnable to parse model response: b\n")
        return 0


# per case: (IDA, Completion_Hard, Depth, GT_RDA, Self_RDA); means 0.5, 0.25, 1.5, 0.75, 0.25
_CASE_VALUES = {"s0": (1, 0, 1, 1, 1), "s1": (0, 0, 2, 1, 0), "s2": (1, 1, 1, 1, 0), "s3": (0, 0, 2, 0, 0)}


def _fake_per_case(paths, folder):
    rows = []
    for p in paths:
        md = json.loads(p.read_text())["metadata"]
        ida, comp, depth, gt, self_ = _CASE_VALUES[md["id"]]
        rows.append({"ecg_id": md["ecg_id"], "id": md["id"],
                     "IDA": ida, "n_IDA": 1, "Completion_Hard": comp, "n_Completion_Hard": 1,
                     "Depth": depth, "n_Depth": 1, "GT_RDA": gt, "n_GT_RDA": 1, "Self_RDA": self_, "n_Self_RDA": 1})
    return rows


def _ptbxl_db(tmp_path):
    d = tmp_path / "ptbxl"
    d.mkdir()
    # 4 ECGs from 2 patients
    (d / "ptbxl_database.csv").write_text("ecg_id,patient_id\n100,7.0\n101,7.0\n102,9.0\n103,9.0\n")
    return d


def test_merge_and_evaluate_local_aggregates_and_marks_completed(tmp_path):
    root = tmp_path / "artifacts"
    _make_shard(root, "r1", 0, _samples([0, 1]))
    _make_shard(root, "r1", 1, _samples([2, 3]))
    fake = _FakeEval()
    res = sharded.merge_and_evaluate_local(
        root, "r1", 2, "teacher-forced", "qwen3-vl-hf", "8B-Instruct", "abc123", str(_ptbxl_db(tmp_path)),
        run_cmd=fake, ensure_installed=None, per_case_fn=_fake_per_case)
    assert res["returncode"] == 0 and res["status"] == "completed"
    json.dumps(res)  # plain JSON types only
    merged = mc.run_dir_for("ecg-sharded", "r1", root)
    assert mc.is_completed(merged)
    cmd = fake.calls[0]  # evaluator saw <root>/<folder>/ptbxl/<dx>/<id>.json with the right --model
    assert cmd[cmd.index("--model") + 1] == FOLDER and cmd[cmd.index("--evaluator") + 1] == "heuristic"
    assert len(sorted((merged / "merged_out" / FOLDER / "ptbxl").rglob("*.json"))) == 4
    results = merged / "results"
    assert (results / "total.csv").is_file() and len(list(results.glob("DX*.csv"))) == 17
    summary = json.loads((results / "summary_ecg_sharded.json").read_text())
    m = summary["metrics"]
    assert m["IDA"] == pytest.approx(50.0) and m["Completion_Hard"] == pytest.approx(25.0)
    assert m["Depth"] == pytest.approx(1.5)  # raw 0-4 scale, never x100
    assert m["GT_RDA"] == pytest.approx(75.0) and m["Self_RDA"] == pytest.approx(25.0)
    assert summary["unable_to_parse_lines"] == 2
    assert summary["merged_predictions"] == summary["expected_predictions"] == 4
    assert summary["dx_csv_count"] == 17 and summary["dx_csv_complete"] is True
    boot = summary["bootstrap"]
    assert boot["cluster_level"] == "patient_id" and boot["n_boot"] == 2000 and boot["seed"] == 42
    assert boot["metrics"]["IDA"]["n_clusters"] == 2
    assert all(summary["bootstrap_point_matches_total_csv"].values())
    assert summary["paper_reference"] == m3.PAPER
    verdict = (merged / "logs" / "verdict-ecg-reasoning.md").read_text()
    assert "| IDA | 50.00 |" in verdict and "not assigned" in verdict


def test_merge_falls_back_to_ecg_id_clusters_without_ptbxl_database(tmp_path):
    root = tmp_path / "artifacts"
    _make_shard(root, "r1", 0, _samples([0, 1, 2, 3]))
    res = sharded.merge_and_evaluate_local(
        root, "r1", 1, "teacher-forced", "qwen3-vl-hf", "8B-Instruct", None, str(tmp_path / "nope"),
        run_cmd=_FakeEval(), ensure_installed=None, per_case_fn=_fake_per_case)
    assert res["returncode"] == 0
    boot = res["environment"]["bootstrap"]
    assert boot["cluster_level"].startswith("ecg_id")
    assert boot["metrics"]["IDA"]["n_clusters"] == 4


def test_merge_fails_loudly_on_missing_shard(tmp_path):
    root = tmp_path / "artifacts"
    _make_shard(root, "r1", 0, _samples([0, 1]))
    _make_shard(root, "r1", 1, _samples([2, 3]), completed=False)
    fake = _FakeEval()
    res = sharded.merge_and_evaluate_local(root, "r1", 3, "teacher-forced", "qwen3-vl-hf", "8B-Instruct", None,
                                           run_cmd=fake, ensure_installed=None, per_case_fn=_fake_per_case)
    assert res["returncode"] == 1 and res["status"] == "missing-shards"
    assert res["environment"]["missing_shards"] == [1, 2]
    assert fake.calls == []  # never evaluates a partial union
    assert not mc.is_completed(mc.run_dir_for("ecg-sharded", "r1", root))


def test_merge_fails_loudly_on_prediction_count_mismatch(tmp_path):
    root = tmp_path / "artifacts"
    samples = _samples([0, 1, 2])
    _make_shard(root, "r1", 0, samples, write=samples[:2])  # manifest says 3, only 2 JSONs on disk
    fake = _FakeEval()
    res = sharded.merge_and_evaluate_local(root, "r1", 1, "teacher-forced", "qwen3-vl-hf", "8B-Instruct", None,
                                           run_cmd=fake, ensure_installed=None, per_case_fn=_fake_per_case)
    assert res["returncode"] == 1 and res["status"] == "count-mismatch"
    assert any("missing or empty prediction" in e for e in res["environment"]["errors"])
    assert fake.calls == []


def test_merge_rejects_duplicate_samples_across_shards(tmp_path):
    root = tmp_path / "artifacts"
    _make_shard(root, "r1", 0, _samples([0, 1]))
    _make_shard(root, "r1", 1, _samples([1, 2]))
    res = sharded.merge_and_evaluate_local(root, "r1", 2, "teacher-forced", "qwen3-vl-hf", "8B-Instruct", None,
                                           run_cmd=_FakeEval(), ensure_installed=None, per_case_fn=_fake_per_case)
    assert res["returncode"] == 1
    assert any("also produced by shard 0" in e for e in res["environment"]["errors"])


def test_launch_remote_accepts_already_completed_and_rejects_real_failures(monkeypatch):
    class _FakeApp:
        def run(self):
            class _Ctx:
                def __enter__(self):
                    return None
                def __exit__(self, *a):
                    return False
            return _Ctx()

    results_queue: List[List[Dict[str, Any]]] = [
        [{"returncode": 0}, {"returncode": mc.EXIT_ALREADY_COMPLETED}],
        [{"returncode": 0}, {"returncode": 2}],
    ]

    class _FakeRunShard:
        def map(self, *a, **kw):
            return results_queue.pop(0)

    class _FakeMerge:
        def remote(self, *a, **kw):
            return {"returncode": 0, "status": "completed"}

    monkeypatch.setattr(sharded, "build_app", lambda args: (_FakeApp(), _FakeRunShard(), _FakeMerge()))
    monkeypatch.setattr(sharded.c, "local_git_sha", lambda: "deadbeef")
    monkeypatch.setattr(sharded.c, "record_remote_result", lambda plan, merge_res: 0)

    args = argparse.Namespace(
        confirm_gpu=True, dry_run=False, num_shards=2, mode="teacher-forced",
        model_name="qwen3-vl-hf", model_variant="8B-Instruct",
        ptbxl_dir="/artifacts/datasets/ptb-xl-1.0.3", max_samples=None,
        run_id="r-resume", force_rerun=False, warm_cache=False,
    )
    assert sharded.launch_remote({}, args) == 0
    assert sharded.launch_remote({}, args) == 1


def test_upstream_per_case_metrics_initializes_total_and_target_dx(tmp_path, monkeypatch):
    import types

    seen_inits: List[tuple] = []

    class _FakeHeuristicEval:
        @classmethod
        def parse_arguments(cls, argv):
            return argparse.Namespace()

        def __init__(self, args):
            self.metrics = None

        def init_metrics(self, key, reset=False):
            seen_inits.append((key, reset))
            if self.metrics is None:
                self.metrics = {}
            self.metrics[key] = {
                "reasoning": {"total": 1, "per_loop": {"depth_total": 1}},
                "initial_diagnostic_question": {"total": 1},
                "gt_reasoning_based_diagnosis": {"total": 1},
                "self_reasoning_based_diagnosis": {"total": 1},
            }

        def evaluate(self, result):
            dx = result["metadata"]["target_dx"]
            if not self.metrics or "total" not in self.metrics or dx not in self.metrics:
                raise ValueError("init_metrics missing for total or target_dx")

        def reduce_metrics(self, key):
            return {}

        def to_csv_row(self, reduced, folder):
            return {
                "completion_hard": 100.0,
                "idq_accuracy": 50.0,
                "gt_reasoning_based_diagnosis_accuracy": 100.0,
                "self_reasoning_based_diagnosis_accuracy": 0.0,
                "depth": 2.0,
            }

    pkg = types.ModuleType("ecg_reasoning_benchmark")
    ev_mod = types.ModuleType("ecg_reasoning_benchmark.evaluators")
    ev_mod.get_evaluator_cls = lambda name: _FakeHeuristicEval
    monkeypatch.setitem(sys.modules, "ecg_reasoning_benchmark", pkg)
    monkeypatch.setitem(sys.modules, "ecg_reasoning_benchmark.evaluators", ev_mod)

    case_path = tmp_path / "case1.json"
    case_path.write_text(json.dumps({"metadata": {"ecg_id": 100, "id": "s0", "target_dx": "AFIB"}}))
    rows = sharded.upstream_per_case_metrics([case_path], "qwen3-vl-hf_8B-Instruct")
    assert seen_inits == [("total", True), ("AFIB", True)]
    assert len(rows) == 1
    assert rows[0]["Completion_Hard"] == 100.0 and rows[0]["Depth"] == 2.0


# ------------------------- Gate 3: autonomous, blank-ecg, stage1_stratified_n, Step1 CI -------------------------

UPSTREAM_INFER_SNIPPET = (
    'import os\n'
    'from PIL import Image\n\n'
    'class _FakePlot:\n'
    '    pass\n\n'
    'class Inferencer:\n'
    '    def visualize_ecg(self, ecg_signal, sampling_rate: int) -> Image.Image:\n'
    '        image = Image.open(buf).convert("RGB")\n'
    '        plt.close(fig)\n\n'
    '        return image\n\n'
    '    def proceed_step(self, step, conversation):\n'
    '        if step["question_type"] != "initial_diagnostic_question":\n'
    '            if isinstance(step["answer"], list):\n'
    '                answer_str = ", ".join(step["answer"])\n'
    '            else:\n'
    '                answer_str = step["answer"]\n\n'
    '            conversation.add_model_turn(answer_str)\n'
    '        else:\n'
    '            conversation.add_model_turn(response or "")\n\n'
    '    def inference(self, sample: Dict, ecg_base_dir: str, enable_condensed_chat: bool = False) -> Dict:\n'
    '        dx = sample["metadata"]["target_dx"].replace("_", " ")\n\n'
    '        sample_result = sample.copy()\n'
    '        sample_result["metadata"]["model"] = self.model_name\n'
)


def _infer_repo(tmp_path, src=UPSTREAM_INFER_SNIPPET):
    repo = tmp_path / "ecg"
    target = repo / "ecg_reasoning_benchmark" / "inference.py"
    target.parent.mkdir(parents=True)
    target.write_text(src)
    return repo, target


def test_patch_inference_mode_autonomous_and_blank_ecg_idempotent_and_fail_closed(tmp_path):
    repo, target = _infer_repo(tmp_path)
    assert m3.patch_inference_mode(repo, "teacher-forced") == {"autonomous": False, "blank_ecg": False}
    assert target.read_text() == UPSTREAM_INFER_SNIPPET

    res_auto = m3.patch_inference_mode(repo, "autonomous")
    assert res_auto == {"autonomous": True, "blank_ecg": False}
    patched_auto = target.read_text()
    assert 'os.environ.get("ECG_SHARD_MODE") != "autonomous"' in patched_auto
    assert 'sample_result["metadata"]["inference_mode"] = os.environ.get("ECG_SHARD_MODE", "default")' in patched_auto
    assert m3.patch_inference_mode(repo, "autonomous") == {"autonomous": False, "blank_ecg": False}
    assert target.read_text() == patched_auto

    res_blank = m3.patch_inference_mode(repo, "blank-ecg")
    assert res_blank == {"autonomous": False, "blank_ecg": True}
    patched_both = target.read_text()
    assert 'Image.new("RGB", image.size, (255, 255, 255))' in patched_both
    assert 'sample_result["metadata"]["ecg_condition"] = "blank_ecg"' in patched_both
    assert m3.patch_inference_mode(repo, "blank-ecg") == {"autonomous": False, "blank_ecg": False}

    bad_repo, _ = _infer_repo(tmp_path / "bad", src="# unrelated file\n")
    with pytest.raises(SystemExit):
        m3.patch_inference_mode(bad_repo, "autonomous")
    with pytest.raises(SystemExit):
        m3.patch_inference_mode(bad_repo, "blank-ecg")
    with pytest.raises(SystemExit):
        m3.patch_inference_mode(repo, "mismatched-ecg")


def test_shard_run_applies_stage1_stratified_n_before_smoke_and_split(tmp_path, monkeypatch):
    # 3 diagnoses x 3 samples each = 9 total; stage1_stratified_n=2 -> 6 sorted-dx samples before split
    repo, lines = _ptbxl_repo(tmp_path, n=9)
    out = tmp_path / "work" / "out"
    monkeypatch.setattr(m3.c, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(m3.c, "LOGS", tmp_path / "logs")
    monkeypatch.delenv("REPRO_RUN_DIR", raising=False)
    seen: Dict[str, Any] = {}
    a = argparse.Namespace(smoke_n=None, stage1_stratified_n=2, model_name="qwen3-vl-hf", model_variant="8B-Instruct")
    monkeypatch.setattr(m3.c, "run", _fake_infer_writer(repo, out, "qwen3-vl-hf_8B-Instruct", seen))
    man = m3.shard_run(a, repo, ["infer"], out, 0, 2, "blank-ecg")
    # sorted dxs: AFIB (s0,s3), LBBB (s2,s5), NORM (s1,s4) -> shard 0 gets [s0, s3, s2]
    assert man["total_lines"] == 6
    assert man["stage1_stratified_n"] == 2
    assert man["sample_ids"] == ["s0", "s3", "s2"]
    assert (repo / "data" / "ptbxl.jsonl").read_text() == "".join(lines)


def test_stage1_stratified_n_wiring_across_plan_args_and_execute(monkeypatch, tmp_path):
    args = sharded.parse_args(["--mode", "blank-ecg", "--stage1-stratified-n", "20", "--num-shards", "6",
                               "--logs-dir", str(tmp_path / "l"), "--results-dir", str(tmp_path / "r")])
    plan = sharded.build_plan(args, "cmd")
    assert plan["stage1_stratified_n"] == 20
    sargs = sharded.shard_script_args(0, 6, mode="blank-ecg", model_name="qwen3-vl-hf",
                                      model_variant="8B-Instruct", ptbxl_dir="/p",
                                      max_samples=None, stage1_stratified_n=20)
    assert sargs[sargs.index("--stage") + 1] == "1"
    assert sargs[sargs.index("--stage1-stratified-n") + 1] == "20"
    assert "--stage1-args=--verbose" in sargs

    seen: Dict[str, Any] = {}
    monkeypatch.setattr(mc, "remote_execute", lambda slug, cmd, **kw: seen.update({"cmd": list(cmd)}) or {"returncode": 0})
    sharded._execute_shard_work(
        0, 6, mode="blank-ecg", model_name="qwen3-vl-hf", model_variant="8B-Instruct",
        ptbxl_dir="/p", max_samples=None, stage1_stratified_n=20, run_id="r1",
        force_rerun=False, warm_cache=False, git_sha=None, volumes={})
    assert "--stage1-stratified-n" in seen["cmd"] and "--stage1-args=--verbose" in seen["cmd"]


def test_step1_accuracy_extracted_written_and_bootstrapped(tmp_path, monkeypatch):
    import types

    class _FakeHeuristicEval:
        @classmethod
        def parse_arguments(cls, argv):
            return argparse.Namespace()

        def __init__(self, args):
            self.metrics = None

        def init_metrics(self, key, reset=False):
            if self.metrics is None:
                self.metrics = {}
            self.metrics[key] = {
                "reasoning": {"total": 1, "per_loop": {"depth_total": 1}},
                "initial_diagnostic_question": {"total": 1},
                "gt_reasoning_based_diagnosis": {"total": 1},
                "self_reasoning_based_diagnosis": {"total": 1},
            }

        def evaluate(self, result):
            pass

        def _validate_step(self, question, gt, model_response, question_type):
            assert question_type == "criterion_selection"
            return model_response == gt

        def reduce_metrics(self, key):
            return {}

        def to_csv_row(self, reduced, folder):
            return {
                "completion_hard": 1.0, "idq_accuracy": 1.0,
                "gt_reasoning_based_diagnosis_accuracy": 1.0,
                "self_reasoning_based_diagnosis_accuracy": 1.0, "depth": 1.0,
            }

    pkg = types.ModuleType("ecg_reasoning_benchmark")
    ev_mod = types.ModuleType("ecg_reasoning_benchmark.evaluators")
    ev_mod.get_evaluator_cls = lambda name: _FakeHeuristicEval
    monkeypatch.setitem(sys.modules, "ecg_reasoning_benchmark", pkg)
    monkeypatch.setitem(sys.modules, "ecg_reasoning_benchmark.evaluators", ev_mod)

    root = tmp_path / "artifacts"
    samples = _samples([0, 1])
    sdir = _make_shard(root, "r1", 0, samples)
    for i, ans_ok in enumerate([True, False]):
        p = sdir / "work" / "out" / FOLDER / "ptbxl" / samples[i]["target_dx"] / f"{samples[i]['id']}.json"
        p.write_text(json.dumps({
            "metadata": {"id": samples[i]["id"], "target_dx": samples[i]["target_dx"], "ecg_id": samples[i]["ecg_id"],
                         "inference_mode": "autonomous", "ecg_condition": "blank_ecg"},
            "data": {"reasoning": [{"criterion_selection": {"question": "q", "answer": "A",
                                                            "model_response": "A" if ans_ok else "B"}}]},
        }))
    res = sharded.merge_and_evaluate_local(
        root, "r1", 1, "autonomous", "qwen3-vl-hf", "8B-Instruct", "abc", str(_ptbxl_db(tmp_path)),
        run_cmd=_FakeEval(), ensure_installed=None)
    assert res["returncode"] == 0
    results = mc.run_dir_for("ecg-sharded", "r1", root) / "results"
    per_case = json.loads((results / "per_case_metrics.json").read_text())
    assert len(per_case) == 2
    assert per_case[0]["patient_id"] == "7" and per_case[0]["inference_mode"] == "autonomous"
    assert per_case[0]["ecg_condition"] == "blank_ecg"
    assert [r["step1_correct"] for r in per_case] == [True, False]
    summary = json.loads((results / "summary_ecg_sharded.json").read_text())
    s1_ci = summary["bootstrap"]["metrics"]["Step1_Accuracy"]
    assert s1_ci["mean"] == pytest.approx(50.0)
    assert s1_ci["n_cases"] == 2 and s1_ci["n_clusters"] == 1
