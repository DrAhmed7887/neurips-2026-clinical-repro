"""Offline unit tests for scripts/compute_gate3_ecg_stats.py."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import compute_gate3_ecg_stats as g3  # noqa: E402
import ecg_stats_clustered as esc  # noqa: E402

DIAGNOSES_17 = [f"DX_{i:02d}" for i in range(1, 18)]


def _make_paired_fixture(tmp_path: pathlib.Path):
    """Build synthetic Gate 3 inputs across 17 diagnoses with multi-ECG patient clusters."""
    qwen_full = []
    ecgr1_full = []
    auto_full = []

    case_idx = 0
    for dx_idx, dx in enumerate(DIAGNOSES_17):
        # First 2 diagnoses have small support (< 20 cases); rest have 24 cases.
        n_dx_cases = 12 if dx_idx < 2 else 24
        for j in range(n_dx_cases):
            case_idx += 1
            # 2 ECGs per patient cluster to test patient-clustered resampling.
            pid = f"P_{dx_idx:02d}_{j // 2:02d}"
            eid = str(10000 + case_idx)
            cid = f"case_{case_idx:04d}"

            # Qwen teacher-forced: ~10% completion on most dx, ~80% on DX_03 to trigger Holm sig
            q_comp = 1.0 if (dx == "DX_03" and j < 20) or (j % 10 == 0) else 0.0
            q_ida = 1.0 if j % 2 == 0 else 0.0
            q_gt_rda = 1.0 if j % 5 != 0 else 0.0
            q_self_rda = 1.0 if j % 3 == 0 else 0.0
            q_depth = 2.0 if q_comp else 1.0

            # ECG-R1: 0% completion on DX_03 (strong contrast), higher IDA
            r_comp = 0.0 if dx == "DX_03" else (1.0 if j % 10 == 0 else 0.0)
            r_ida = 1.0 if j % 4 != 0 else 0.0
            r_gt_rda = 1.0 if j % 4 == 0 else 0.0
            r_self_rda = 1.0 if j % 4 == 0 else 0.0
            r_depth = 1.5 if r_comp else 1.2

            # Autonomous rollout: higher completion & Self_RDA on several cases
            a_comp = 1.0 if j % 4 == 0 else 0.0
            a_self_rda = 1.0 if j % 2 == 0 else 0.0
            a_depth = 2.5 if a_comp else 1.5
            a_gt_rda = 1.0 if j % 3 == 0 else 0.0  # own-chain final decision (lower than TF)

            qwen_full.append({
                "case_id": cid, "ecg_id": eid, "patient_id": pid, "diagnosis": dx,
                "Completion_Hard": q_comp, "IDA": q_ida, "GT_RDA": q_gt_rda,
                "Self_RDA": q_self_rda, "Depth": q_depth,
            })
            ecgr1_full.append({
                "case_id": cid, "ecg_id": eid, "patient_id": pid, "diagnosis": dx,
                "Completion_Hard": r_comp, "IDA": r_ida, "GT_RDA": r_gt_rda,
                "Self_RDA": r_self_rda, "Depth": r_depth,
            })
            auto_full.append({
                "case_id": cid, "ecg_id": eid, "patient_id": pid, "diagnosis": dx,
                "completion_hard": a_comp, "final_rda": a_self_rda, "depth": a_depth,
                "gt_rda": a_gt_rda, "n_Depth": 2 if a_comp else 1,
            })

    # Stage 1: 340 paired cases (17 dx * 20), Real ECG vs Blank ECG
    qwen_s1 = []
    blank_s1 = []
    s1_idx = 0
    for dx_idx, dx in enumerate(DIAGNOSES_17):
        for j in range(20):
            s1_idx += 1
            pid = f"S1_P_{dx_idx:02d}_{j // 2:02d}"
            cid = f"s1_{s1_idx:04d}"
            qwen_s1.append({
                "case_id": cid, "ecg_id": str(20000 + s1_idx), "patient_id": pid, "diagnosis": dx,
                "criterion_selection": 1.0 if j < 15 else 0.0,
                "Depth": 2.2 if j < 15 else 1.0,
                "IDA": 1.0 if j % 2 == 0 else 0.0,
            })
            blank_s1.append({
                "case_id": cid, "ecg_id": str(20000 + s1_idx), "patient_id": pid, "diagnosis": dx,
                "Step1_Accuracy": 1.0 if j < 6 else 0.0,
                "depth": 0.9,
                "ida_correct": j % 4 == 0,
            })

    paths = {
        "qwen3vl_full": tmp_path / "per_case_qwen3vl_full.json",
        "ecgr1_full": tmp_path / "per_case_ecgr1_full.json",
        "qwen3vl_stage1": tmp_path / "per_case_qwen3vl_stage1.json",
        "blank_stage1": tmp_path / "blank_per_case_metrics.json",
        "autonomous_full": tmp_path / "auto_per_case_metrics.json",
    }
    paths["qwen3vl_full"].write_text(json.dumps(qwen_full), encoding="utf-8")
    paths["ecgr1_full"].write_text(json.dumps(ecgr1_full), encoding="utf-8")
    paths["qwen3vl_stage1"].write_text(json.dumps({"cases": qwen_s1}), encoding="utf-8")
    paths["blank_stage1"].write_text(json.dumps({"records": blank_s1}), encoding="utf-8")
    paths["autonomous_full"].write_text(json.dumps(auto_full), encoding="utf-8")
    return paths


def test_full_gate3_report_e1_e2_and_secondary_holm(tmp_path: pathlib.Path):
    paths = _make_paired_fixture(tmp_path)
    report = g3.build_gate3_report(
        qwen3vl_full_path=paths["qwen3vl_full"],
        ecgr1_full_path=paths["ecgr1_full"],
        qwen3vl_stage1_path=paths["qwen3vl_stage1"],
        blank_stage1_path=paths["blank_stage1"],
        autonomous_full_path=paths["autonomous_full"],
        n_boot=400,
        n_perm=500,
        seed=42,
        min_support=20,
    )

    e1 = report["primary_e1"]
    assert e1["status"] == "completed"
    assert e1["pooled_into_secondary_holm"] is False
    assert set(e1["metrics"]) == {"Completion_Hard", "Self_RDA", "Depth", "Final_Decision_OwnChain_vs_GT_RDA"}
    oc = e1["metrics"]["Final_Decision_OwnChain_vs_GT_RDA"]
    assert oc["source_column"] == "GT_RDA"
    assert oc["unit"] == "percentage_points"
    assert oc["diff"] < 0.0 and oc["ci_low"] <= oc["diff"] <= oc["ci_high"]
    assert oc["discordant_cases"] > 0
    assert e1["co_primary"] == "Final_Decision_OwnChain_vs_GT_RDA"
    assert "structurally near-invariant" in e1["footnote"]
    assert e1["metrics"]["Depth"]["aggregation"] == "case-mean"
    assert e1["metrics"]["Completion_Hard"]["unit"] == "percentage_points"
    assert e1["metrics"]["Depth"]["unit"] == "score_0_4"
    assert e1["metrics"]["Completion_Hard"]["n_cases"] == 12 * 2 + 24 * 15
    assert e1["metrics"]["Completion_Hard"]["n_patients"] == e1["metrics"]["Completion_Hard"]["n_cases"] // 2

    e2 = report["primary_e2"]
    assert e2["status"] == "completed"
    assert e2["pooled_into_secondary_holm"] is False
    assert set(e2["metrics"]) == {"Step1_Accuracy", "Depth", "IDA"}
    assert e2["metrics"]["Step1_Accuracy"]["n_cases"] == 340
    assert e2["metrics"]["Step1_Accuracy"]["diff"] > 20.0
    assert e2["metrics"]["Step1_Accuracy"]["ci_low"] <= e2["metrics"]["Step1_Accuracy"]["diff"] <= e2["metrics"]["Step1_Accuracy"]["ci_high"]

    sec = report["secondary_family"]
    assert sec["status"] == "completed"
    assert sec["n_diagnoses"] == 17
    assert sec["holm_family_size"] == 18  # 17 diagnoses + overall
    assert sec["per_diagnosis"]["DX_01"]["small_support"] is True
    assert sec["per_diagnosis"]["DX_02"]["small_support"] is True
    assert sec["per_diagnosis"]["DX_03"]["small_support"] is False
    assert sec["per_diagnosis"]["DX_03"]["holm_significant_0_05"] is True

    # Verify Holm step-down matches ecg_stats_clustered.holm_bonferroni exactly
    p_map = {"overall": sec["overall"]["raw_p_value"]}
    for dx, row in sec["per_diagnosis"].items():
        p_map[dx] = row["raw_p_value"]
    expected_holm = esc.holm_bonferroni(p_map, alpha=0.05)
    assert sec["overall"]["holm_adjusted_p"] == pytest.approx(expected_holm["adjusted_p_values"]["overall"])
    for dx in DIAGNOSES_17:
        assert sec["per_diagnosis"][dx]["holm_adjusted_p"] == pytest.approx(expected_holm["adjusted_p_values"][dx])
        assert sec["per_diagnosis"][dx]["holm_significant_0_05"] == expected_holm["rejected"][dx]


def test_patient_clustering_is_mandatory_and_ptbxl_map_works(tmp_path: pathlib.Path):
    p_missing = tmp_path / "missing_pid.json"
    p_missing.write_text(json.dumps([{"case_id": "c1", "ecg_id": "101", "Completion_Hard": 1.0}]), encoding="utf-8")
    with pytest.raises(ValueError, match="patient_id"):
        g3.load_per_case_records(p_missing)

    db = tmp_path / "ptbxl_database.csv"
    db.write_text("ecg_id,patient_id\n101,9001\n", encoding="utf-8")
    pmap = g3.load_ptbxl_patient_map(db)
    recs = g3.load_per_case_records(p_missing, patient_map=pmap)
    assert recs[0]["patient_id"] == "9001"


def test_allow_partial_skips_missing_and_strict_fails(tmp_path: pathlib.Path):
    paths = _make_paired_fixture(tmp_path)
    missing_blank = tmp_path / "does_not_exist.json"

    with pytest.raises(FileNotFoundError):
        g3.build_gate3_report(
            qwen3vl_full_path=paths["qwen3vl_full"],
            ecgr1_full_path=paths["ecgr1_full"],
            qwen3vl_stage1_path=paths["qwen3vl_stage1"],
            blank_stage1_path=missing_blank,
            autonomous_full_path=paths["autonomous_full"],
            allow_partial=False,
        )

    partial = g3.build_gate3_report(
        qwen3vl_full_path=paths["qwen3vl_full"],
        ecgr1_full_path=paths["ecgr1_full"],
        qwen3vl_stage1_path=paths["qwen3vl_stage1"],
        blank_stage1_path=missing_blank,
        autonomous_full_path=paths["autonomous_full"],
        allow_partial=True,
        n_boot=200,
        n_perm=200,
    )
    assert partial["primary_e1"]["status"] == "completed"
    assert partial["secondary_family"]["status"] == "completed"
    assert partial["primary_e2"]["status"] == "skipped_missing_inputs"
    assert str(missing_blank) in partial["primary_e2"]["missing_files"]


def test_cluster_resampling_invariant_under_within_patient_replication():
    """Replicating identical ECGs inside each patient must not shrink p-values or CI widths."""
    base_a = [
        {"case_key": f"c{i}", "patient_id": f"p{i}", "diagnosis": "NORM", "Completion_Hard": 100.0 if i < 12 else 0.0}
        for i in range(16)
    ]
    base_b = [
        {"case_key": f"c{i}", "patient_id": f"p{i}", "diagnosis": "NORM", "Completion_Hard": 100.0 if i < 3 else 0.0}
        for i in range(16)
    ]
    rep_a = [
        {"case_key": f"c{i}_{k}", "patient_id": f"p{i}", "diagnosis": "NORM", "Completion_Hard": 100.0 if i < 12 else 0.0}
        for i in range(16) for k in range(5)
    ]
    rep_b = [
        {"case_key": f"c{i}_{k}", "patient_id": f"p{i}", "diagnosis": "NORM", "Completion_Hard": 100.0 if i < 3 else 0.0}
        for i in range(16) for k in range(5)
    ]
    r1 = g3.compute_paired_metric(base_a, base_b, "Completion_Hard", arm_a_label="A", arm_b_label="B", n_boot=500, n_perm=1000, seed=42)
    r5 = g3.compute_paired_metric(rep_a, rep_b, "Completion_Hard", arm_a_label="A", arm_b_label="B", n_boot=500, n_perm=1000, seed=42)
    assert r1["p_value"] == pytest.approx(r5["p_value"])
    assert (r1["ci_high"] - r1["ci_low"]) == pytest.approx(r5["ci_high"] - r5["ci_low"])


def test_cli_end_to_end_outputs_json_and_md(tmp_path: pathlib.Path):
    paths = _make_paired_fixture(tmp_path)
    out_json = tmp_path / "stats" / "report.json"
    out_md = tmp_path / "stats" / "tables.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "compute_gate3_ecg_stats.py"),
            "--qwen3vl-full", str(paths["qwen3vl_full"]),
            "--ecgr1-full", str(paths["ecgr1_full"]),
            "--qwen3vl-stage1", str(paths["qwen3vl_stage1"]),
            "--blank-stage1", str(paths["blank_stage1"]),
            "--autonomous-full", str(paths["autonomous_full"]),
            "--output-json", str(out_json),
            "--output-md", str(out_md),
            "--n-boot", "200",
            "--n-perm", "200",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_json.is_file() and out_md.is_file()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["secondary_family"]["holm_family_size"] == 18
    md = out_md.read_text(encoding="utf-8")
    assert "Primary E1" in md and "Primary E2" in md and "Secondary Family" in md
    assert "Holm Adj p" in md
    assert "Final_Decision_OwnChain_vs_GT_RDA" in md
    assert "Depth (loop-pooled)" in md and "Depth (case-mean)" in md
    assert "structurally near-invariant" in md


def test_depth_aggregations_loop_pooled_vs_case_mean():
    recs = [
        {"Depth": 2.0, "n_Depth": 3},
        {"Depth": 1.0, "n_Depth": 1},
        {"Depth": 0.0},  # missing n_Depth counts as one loop
    ]
    out = g3.depth_aggregations(recs)
    assert out["loop_pooled"] == pytest.approx((2.0 * 3 + 1.0 * 1 + 0.0) / 5)
    assert out["case_mean"] == pytest.approx(1.0)
    assert out["n_cases"] == 3 and out["n_loops"] == 5
    assert g3.depth_aggregations([{"IDA": 1.0}]) == {"status": "unavailable_in_input"}


def test_step1_note_separates_per_case_from_loop_level(tmp_path: pathlib.Path):
    total = tmp_path / "total.csv"
    total.write_text("criterion_selection_total_w_gt,criterion_selection_correct_w_gt\n803,694\n", encoding="utf-8")
    recs = [{"Step1_Accuracy": 100.0}] * 319 + [{"Step1_Accuracy": 0.0}] * 21
    note = g3.step1_per_case_vs_loop_level(recs, total)
    assert note["blank_per_case"] == {"correct": 319, "total": 340, "pct": pytest.approx(93.8235294)}
    assert note["blank_loop_level"]["correct"] == 694 and note["blank_loop_level"]["total"] == 803
    assert note["blank_loop_level"]["pct"] == pytest.approx(86.4259029)


_REAL_REPORT = ROOT / "results" / "gate3" / "stats" / "ecg_gate3_statistical_report.json"


@pytest.mark.skipif(not _REAL_REPORT.is_file(), reason="Gate 3 statistical report not on disk")
def test_real_gate3_report_carries_verified_numbers():
    rep = json.loads(_REAL_REPORT.read_text(encoding="utf-8"))
    cfg = rep["config"]
    assert (cfg["n_boot"], cfg["n_perm"], cfg["seed"]) == (2000, 5000, 42)
    e1 = rep["primary_e1"]["metrics"]
    oc = e1["Final_Decision_OwnChain_vs_GT_RDA"]
    assert oc["n_cases"] == 3084 and oc["n_patients"] == 2698
    assert oc["arm_a"]["mean"] == pytest.approx(65.856, abs=0.01)
    assert oc["arm_b"]["mean"] == pytest.approx(87.419, abs=0.01)
    assert oc["diff"] == pytest.approx(-21.56, abs=0.01)
    assert oc["discordant_cases"] == 919
    ch = e1["Completion_Hard"]
    assert ch["discordant_cases"] == 1 and ch["discordant_case_keys"] == ["1925"]
    da = rep["depth_aggregation"]
    assert da["Autonomous (full)"]["loop_pooled"] == pytest.approx(1.538, abs=0.001)
    assert da["Autonomous (full)"]["case_mean"] == pytest.approx(1.448, abs=0.001)
    assert da["Teacher-Forced (full)"]["loop_pooled"] == pytest.approx(1.537, abs=0.001)
    assert da["Teacher-Forced (full)"]["case_mean"] == pytest.approx(1.444, abs=0.001)
    assert da["Real ECG (Stage 1)"]["loop_pooled"] == pytest.approx(1.611, abs=0.001)
    assert da["Real ECG (Stage 1)"]["case_mean"] == pytest.approx(1.754, abs=0.001)
    assert da["Blank ECG (Stage 1)"]["loop_pooled"] == pytest.approx(1.230, abs=0.001)
    assert da["Blank ECG (Stage 1)"]["case_mean"] == pytest.approx(1.164, abs=0.001)
    s1 = rep["step1_accuracy_note"]
    assert (s1["blank_per_case"]["correct"], s1["blank_per_case"]["total"]) == (319, 340)
    if "blank_loop_level" in s1:
        assert (s1["blank_loop_level"]["correct"], s1["blank_loop_level"]["total"]) == (694, 803)
