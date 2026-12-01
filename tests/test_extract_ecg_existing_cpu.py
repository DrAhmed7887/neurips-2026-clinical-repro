"""Offline unit tests for modal_runners/extract_ecg_existing_cpu.py (zero GPU, zero Modal)."""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modal_runners import extract_ecg_existing_cpu as ext  # noqa: E402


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
        return str(model_response or "").strip().lower() == str(gt).strip().lower()

    def reduce_metrics(self, key):
        return {}

    def to_csv_row(self, reduced, folder):
        return {
            "completion_hard": 0.0,
            "idq_accuracy": 1.0,
            "gt_reasoning_based_diagnosis_accuracy": 1.0,
            "self_reasoning_based_diagnosis_accuracy": 0.0,
            "depth": 1.0,
        }


def _write_case(root: pathlib.Path, folder: str, dx: str, idx: int, *, correct_step1: bool) -> None:
    p = root / folder / "ptbxl" / dx / f"s{idx}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({
        "metadata": {"id": f"s{idx}", "ecg_id": str(100 + idx), "target_dx": dx, "dx_label": True},
        "data": {
            "initial_diagnostic_question": {
                "question": f"Does this suggest {dx}?", "options": ["Yes", "No"],
                "answer": "Yes", "model_response": "Yes", "question_type": "initial_diagnostic_question",
            },
            "reasoning": [{
                "criterion_selection": {
                    "question": "Which criterion?", "options": ["CritA", "CritB"],
                    "answer": "CritA", "model_response": "CritA" if correct_step1 else "CritB",
                    "question_type": "criterion_selection",
                },
                "finding_identification": {
                    "question": "Present?", "options": ["Yes", "No"],
                    "answer": "Yes", "model_response": "Yes", "question_type": "finding_identification",
                },
                "ecg_grounding": [],
                "diagnostic_decision": {
                    "question": "Final?", "options": ["Yes", "No"],
                    "answer": "Yes", "model_response": "Yes", "question_type": "diagnostic_decision",
                },
            }],
        },
    }))


def test_run_extraction_local_produces_all_audits_and_zero_phi(tmp_path, monkeypatch):
    import types
    pkg = types.ModuleType("ecg_reasoning_benchmark")
    ev_mod = types.ModuleType("ecg_reasoning_benchmark.evaluators")
    ev_mod.get_evaluator_cls = lambda name: _FakeHeuristicEval
    monkeypatch.setitem(sys.modules, "ecg_reasoning_benchmark", pkg)
    monkeypatch.setitem(sys.modules, "ecg_reasoning_benchmark.evaluators", ev_mod)

    q_dir = tmp_path / "qwen_full"
    e_dir = tmp_path / "ecgr1_full"
    s_dir = tmp_path / "qwen_stage1"
    ptb = tmp_path / "ptbxl"
    ptb.mkdir()
    dxs = [f"dx_{k:02d}" for k in range(17)]
    db_rows = ["ecg_id,patient_id"]
    for i in range(34):
        dx = dxs[i % 17]
        _write_case(q_dir, "qwen3-vl-hf_8B-Instruct", dx, i, correct_step1=False)
        _write_case(e_dir, "ecg-r1-hf_RL", dx, i, correct_step1=(i % 2 == 0))
        if i < 17:
            _write_case(s_dir, "qwen3-vl-hf_8B-Instruct", dx, i, correct_step1=False)
        db_rows.append(f"{100 + i},{500 + (i // 2)}")
    (ptb / "ptbxl_database.csv").write_text("\n".join(db_rows) + "\n")

    manifest = ext.run_extraction_local(
        run_id="test-extract",
        artifacts_root=tmp_path / "artifacts",
        qwen3vl_full_dir=q_dir,
        ecgr1_full_dir=e_dir,
        qwen3vl_stage1_dir=s_dir,
        ptbxl_dir=ptb,
        ensure_installed=None,
    )
    audits = pathlib.Path(manifest["audits_dir"])
    pc_q = json.loads((audits / "per_case_qwen3vl_full.json").read_text())
    assert len(pc_q) == 34
    for key in ("id", "ecg_id", "patient_id", "target_dx", "IDA", "Step1_Accuracy",
                "Completion_Hard", "Depth", "n_Depth", "GT_RDA", "Self_RDA"):
        assert key in pc_q[0]

    with (audits / "blinded_grader_audit_n100.csv").open() as fh:
        audit_reader = csv.DictReader(fh)
        assert "model" not in audit_reader.fieldnames
        assert "heuristic_verdict" not in audit_reader.fieldnames
        assert "patient_id" not in audit_reader.fieldnames
        audit_rows = list(audit_reader)
    assert len(audit_rows) == 100
    sealed = json.loads((audits / "SEALED_grader_audit_key_n100.json").read_text())
    assert sealed["model_counts"] == {"Qwen3-VL-8B": 50, "ECG-R1-8B-RL": 50}

    with (audits / "physician_error_taxonomy_n100.csv").open() as fh:
        tax_reader = csv.DictReader(fh)
        assert "patient_id" not in tax_reader.fieldnames
        tax_rows = list(tax_reader)
    assert len(tax_rows) == 34
    assert len({r["diagnosis"] for r in tax_rows}) == 17

    stepenv = json.loads((audits / "ecg_stepenv_cached_trajectories_stage1.json").read_text())
    assert stepenv["n_cases"] == 17
    assert "patient_id" not in json.dumps(stepenv)
    assert len(stepenv["models"]["Qwen3-VL-8B"]) == 17
    assert len(stepenv["models"]["ECG-R1-8B-RL"]) == 17
