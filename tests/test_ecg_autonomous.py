"""Unit tests for Paper 3 autonomous rollout, blank-ECG control, and clustered stats.

All tests run on CPU with mocked model responses (zero GPU, zero network).
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
from PIL import Image, ImageDraw
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import ecg_stats_clustered as stats  # noqa: E402
import run_03_ecg_autonomous as auto  # noqa: E402


def _make_sample_case(
    case_id: str = "case_001",
    patient_id: str = "pat_001",
    dx: str = "NORM",
    image_path: str | None = None,
) -> auto.EcgCase:
    return auto.parse_ptbxl_case({
        "case_id": case_id,
        "patient_id": patient_id,
        "ecg_id": f"ecg_{case_id}",
        "dx": dx,
        "image_path": image_path,
        "initial_diagnostic_question": {
            "question": f"Does this ECG suggest {dx}?",
            "options": ["Yes", "No"],
            "ground_truth": "Yes",
        },
        "reasoning": [
            {
                "steps": [
                    {
                        "step_type": "criterion_selection",
                        "question": "Select the primary criterion.",
                        "options": ["Criterion A", "Criterion B"],
                        "ground_truth": "SECRET_GT_STEP0",
                    },
                    {
                        "step_type": "finding_identification",
                        "question": "Identify the finding.",
                        "options": ["Finding X", "Finding Y"],
                        "ground_truth": "Finding X",
                    },
                    {
                        "step_type": "ecg_grounding",
                        "question": "Which lead shows the finding?",
                        "options": ["Lead II", "Lead V1"],
                        "ground_truth": "Lead II",
                    },
                    {
                        "step_type": "diagnostic_decision",
                        "question": "Final decision?",
                        "options": ["Yes", "No", "Further findings are required"],
                        "ground_truth": "Yes",
                    },
                ]
            }
        ],
    })


def test_autonomous_mode_never_leaks_gt_and_tracks_conditional_accuracy():
    case = auto.parse_ptbxl_case({
        "case_id": "c1",
        "patient_id": "p1",
        "dx": "AFIB",
        "initial_diagnostic_question": {
            "question": "Does this ECG suggest AFIB?",
            "options": ["Yes", "No"],
            "ground_truth": "Yes",
        },
        "reasoning": [
            {
                "steps": [
                    {
                        "step_type": "criterion_selection",
                        "question": "Select criterion",
                        "options": ["SECRET_GT_CRIT", "WRONG_MODEL_CRIT"],
                        "ground_truth": "SECRET_GT_CRIT",
                    },
                    {
                        "step_type": "finding_identification",
                        "question": "Identify finding",
                        "options": ["Finding_GT", "Finding_Alt"],
                        "ground_truth": "Finding_GT",
                    },
                    {
                        "step_type": "ecg_grounding",
                        "question": "Locate lead",
                        "options": ["Lead II", "Lead V6"],
                        "ground_truth": "Lead II",
                    },
                    {
                        "step_type": "diagnostic_decision",
                        "question": "Final decision",
                        "options": ["Yes", "No"],
                        "ground_truth": "Yes",
                    },
                ]
            }
        ],
    })

    seen_histories_auto: list[list[dict[str, str]]] = []
    seen_histories_tf: list[list[dict[str, str]]] = []

    def mock_model(messages: list[dict[str, str]], image_path: str | None, meta: dict) -> str:
        if meta["mode"] == "autonomous":
            seen_histories_auto.append(list(messages))
        else:
            seen_histories_tf.append(list(messages))

        stype = meta["step_type"]
        if stype == "initial_diagnostic_question":
            return "Yes"
        if stype == "criterion_selection":
            return "WRONG_MODEL_CRIT"  # Deliberate step-0 error
        if stype == "finding_identification":
            return "Finding_GT"  # Correct on step 1 despite step 0 error
        if stype == "ecg_grounding":
            return "Lead II"
        if stype == "diagnostic_decision":
            # In teacher-forced mode (assistant turns contain SECRET_GT_CRIT), outputs Yes;
            # in autonomous mode (assistant turns contain WRONG_MODEL_CRIT), outputs No.
            assistant_blob = " ".join(m["content"] for m in messages[:-1] if m["role"] == "assistant")
            return "Yes" if "SECRET_GT_CRIT" in assistant_blob else "No"
        return ""

    comp = auto.compare_teacher_forced_vs_autonomous([case], mock_model)
    auto_res = comp["autonomous"]["cases"][0]
    tf_res = comp["teacher_forced"]["cases"][0]

    # Step 1+ in autonomous mode must contain WRONG_MODEL_CRIT and NEVER SECRET_GT_CRIT
    # in assistant turns (options in user prompt naturally list choices; check assistant turns).
    for msgs in seen_histories_auto[2:]:  # after IDQ and step 0
        assistant_turns = [m["content"] for m in msgs if m["role"] == "assistant"]
        assert "WRONG_MODEL_CRIT" in assistant_turns
        assert all("SECRET_GT_CRIT" not in txt for txt in assistant_turns)

    # In teacher-forced mode, assistant turn after step 0 MUST inject GT.
    tf_step1_assistants = [m["content"] for m in seen_histories_tf[2] if m["role"] == "assistant"]
    assert tf_step1_assistants == ["SECRET_GT_CRIT"]

    # Check step accuracy and conditional accuracy tracking.
    assert auto_res.step1_correct is False
    assert auto_res.completion_hard is False
    assert auto_res.final_decision_correct is False
    assert tf_res.final_decision_correct is True
    assert auto_res.depth == pytest.approx(0.0)  # first step failed -> 0 consecutive steps

    # Conditional accuracy: step 0 had prior_chain_correct=True (and failed); steps 1..3 had prior_chain_correct=False.
    step_metrics = comp["autonomous"]["summary"]["step_metrics"]
    assert step_metrics["finding_identification"]["unconditional_accuracy"] == pytest.approx(1.0)
    assert step_metrics["finding_identification"]["conditional_total"] == 0
    assert step_metrics["finding_identification"]["conditional_accuracy"] is None


def test_unmapped_answers_stay_in_denominator_and_depth_counts_grounding_loops():
    case = auto.parse_ptbxl_case({
        "case_id": "c_unmap",
        "patient_id": "p2",
        "dx": "STTC",
        "reasoning": [
            {
                "steps": [
                    {"step_type": "criterion_selection", "question": "Q1", "options": ["A1", "A2"], "ground_truth": "A1"},
                    {"step_type": "finding_identification", "question": "Q2", "options": ["B1", "B2"], "ground_truth": "B1"},
                    {"step_type": "ecg_grounding", "question": "Q3", "options": ["V1", "V2"], "ground_truth": "V1"},
                    {"step_type": "diagnostic_decision", "question": "Q4", "options": ["Yes", "No"], "ground_truth": "Yes"},
                ]
            }
        ],
    })

    def bad_parser_model(messages, image_path, meta) -> str:
        stype = meta["step_type"]
        if stype == "criterion_selection":
            return "A1"
        if stype == "finding_identification":
            return "B1"
        if stype == "ecg_grounding":
            return "I am unsure what lead this is."  # Unmappable
        return ""  # Empty

    res = auto.run_rollout([case], bad_parser_model, mode="autonomous")
    s = res["summary"]
    c = res["cases"][0]
    assert c.total_steps == 4
    assert c.correct_steps == 2
    assert c.unmapped_steps == 2
    assert c.depth == pytest.approx(2.0)  # 2 consecutive correct before unmapped step 2
    assert c.completion_hard is False
    assert s["coverage"] == pytest.approx(0.5)
    assert s["unmapped_rate"] == pytest.approx(0.5)


def test_blank_ecg_generator_preserves_dimensions_mode_and_dpi(tmp_path):
    src_rgb = tmp_path / "ecg_rgb.png"
    img = Image.new("RGB", (640, 420), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.line([(10, 200), (300, 50), (600, 200)], fill=(0, 0, 0), width=3)
    img.save(src_rgb, dpi=(150, 150))

    src_gray = tmp_path / "ecg_gray.png"
    img_g = Image.new("L", (320, 240), 120)
    img_g.save(src_gray, dpi=(300, 300))

    manifest = auto.generate_blank_ecg_batch([src_rgb, src_gray], tmp_path / "blanks")
    assert len(manifest) == 2

    m_rgb = manifest[str(src_rgb)]
    assert m_rgb["width"] == 640
    assert m_rgb["height"] == 420
    assert m_rgb["dpi"] == pytest.approx([150.0, 150.0], abs=0.05)
    with Image.open(m_rgb["blank_path"]) as b_rgb:
        assert b_rgb.size == (640, 420)
        assert b_rgb.mode == "RGB"
        assert b_rgb.info["dpi"] == pytest.approx((150.0, 150.0), abs=0.05)
        arr = np.asarray(b_rgb)
        assert np.all(arr == 255)

    m_gray = manifest[str(src_gray)]
    with Image.open(m_gray["blank_path"]) as b_gray:
        assert b_gray.size == (320, 240)
        assert b_gray.mode == "L"
        assert b_gray.info["dpi"] == pytest.approx((300.0, 300.0), abs=0.05)
        assert np.all(np.asarray(b_gray) == 255)

    # Verify E2 pipeline switches image path to blank control while keeping prompts identical.
    case = _make_sample_case(image_path=str(src_rgb))
    case = auto.EcgCase(
        case_id=case.case_id,
        patient_id=case.patient_id,
        ecg_id=case.ecg_id,
        diagnosis=case.diagnosis,
        image_path=str(src_rgb),
        idq_question=None,
        idq_ground_truth=None,
        idq_options=(),
        loops=(
            auto.ReasoningLoop(
                loop_idx=0,
                steps=(
                    auto.ReasoningStep("criterion_selection", "Select criterion", "Criterion A", ("Criterion A", "Criterion B")),
                    auto.ReasoningStep("ecg_grounding", "Select lead", "Lead II", ("Lead II", "Lead V1")),
                ),
            ),
        ),
    )

    def visual_mock(messages, image_path, meta) -> str:
        # Real image -> always right; blank white image -> wrong
        with Image.open(image_path) as im:
            is_blank = bool(np.all(np.asarray(im) == 255))
        if is_blank:
            return "Criterion B" if meta["step_type"] == "criterion_selection" else "Lead V1"
        return "Criterion A" if meta["step_type"] == "criterion_selection" else "Lead II"

    real_run = auto.run_rollout([case], visual_mock, mode="autonomous", condition="real_ecg")
    blank_run = auto.run_rollout(
        [case],
        visual_mock,
        mode="autonomous",
        condition="blank_ecg",
        blank_image_map={str(src_rgb): m_rgb["blank_path"]},
    )
    assert real_run["summary"]["step1_accuracy"] == pytest.approx(1.0)
    assert real_run["summary"]["depth"] == pytest.approx(2.0)
    assert blank_run["summary"]["step1_accuracy"] == pytest.approx(0.0)
    assert blank_run["summary"]["depth"] == pytest.approx(0.0)


def test_patient_clustered_bootstrap_and_permutation_invariant_to_within_patient_replication():
    """Replicating identical ECGs per patient must NOT change cluster bootstrap CIs or permutation p."""
    base_records = []
    # 12 patients: 9 favor A over B, 3 favor B over A
    for i in range(12):
        a_val, b_val = (1.0, 0.0) if i < 9 else (0.0, 1.0)
        base_records.append({"patient_id": f"P{i:02d}", "metric_a": a_val, "metric_b": b_val})

    # Replicate each patient's ECG 10 times (simulating correlated repeated ECGs per patient).
    replicated_records = []
    for r in base_records:
        for k in range(10):
            replicated_records.append({
                "patient_id": r["patient_id"],
                "case_id": f"{r['patient_id']}_{k}",
                "metric_a": r["metric_a"],
                "metric_b": r["metric_b"],
            })

    boot_1 = stats.paired_patient_bootstrap_ci(base_records, n_boot=1000, seed=42)
    boot_10 = stats.paired_patient_bootstrap_ci(replicated_records, n_boot=1000, seed=42)
    assert boot_1["diff"] == pytest.approx(0.5)
    assert boot_10["diff"] == pytest.approx(0.5)
    assert boot_1["ci_low"] == pytest.approx(boot_10["ci_low"], abs=1e-12)
    assert boot_1["ci_high"] == pytest.approx(boot_10["ci_high"], abs=1e-12)
    assert boot_10["n_patients"] == 12
    assert boot_10["n_cases"] == 120

    perm_1 = stats.patient_clustered_paired_permutation_test(base_records, n_perm=2000, seed=42)
    perm_10 = stats.patient_clustered_paired_permutation_test(replicated_records, n_perm=2000, seed=42)
    assert perm_1["p_value"] == pytest.approx(perm_10["p_value"], abs=1e-12)
    assert perm_10["n_patients"] == 12
    assert perm_10["n_cases"] == 120


def test_patient_clustered_refuses_missing_patient_id():
    with pytest.raises(ValueError, match="patient_id"):
        stats.paired_patient_bootstrap_ci([{"metric_a": 1.0, "metric_b": 0.0}])
    with pytest.raises(ValueError, match="patient_id"):
        stats.patient_clustered_paired_permutation_test([{"patient_id": "", "metric_a": 1.0, "metric_b": 0.0}])


def test_micro_macro_across_17_diagnoses_and_small_support_flag():
    diagnoses = [f"DX_{i:02d}" for i in range(17)]
    records = []
    # First 16 diagnoses: 25 cases each, all 1.0; last diagnosis: 5 cases, all 0.0.
    for d_idx, dx in enumerate(diagnoses):
        n = 25 if d_idx < 16 else 5
        val = 1.0 if d_idx < 16 else 0.0
        for j in range(n):
            records.append({
                "patient_id": f"{dx}_p{j}",
                "diagnosis": dx,
                "value": val,
            })

    res = stats.micro_macro_across_diagnoses(
        records,
        expected_diagnoses=diagnoses,
        min_support=20,
        compute_ci=False,
    )
    expected_micro = (16 * 25) / (16 * 25 + 5)
    expected_macro = 16.0 / 17.0
    assert res["n_diagnoses_present"] == 17
    assert res["missing_diagnoses"] == []
    assert res["micro_average"] == pytest.approx(expected_micro)
    assert res["macro_average"] == pytest.approx(expected_macro)
    assert res["per_diagnosis"]["DX_16"]["small_support"] is True
    assert res["per_diagnosis"]["DX_00"]["small_support"] is False


def test_holm_bonferroni_adjustment_and_step_down_monotonicity():
    # Classic example: sorted p = [0.005, 0.01, 0.03, 0.04], m = 4, alpha = 0.05
    # Multipliers: x4=0.020, x3=0.030, x2=0.060 (>0.05), x1=0.040 -> monotone max = 0.060 (NOT rejected)
    res = stats.holm_bonferroni([0.01, 0.04, 0.03, 0.005], alpha=0.05)
    assert res["adjusted_p_values"] == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert res["rejected"] == [True, False, False, True]

    named = stats.holm_bonferroni({"s1": 0.001, "s2": 0.04, "s3": 0.20}, alpha=0.05)
    assert named["rejected"] == {"s1": True, "s2": False, "s3": False}
    assert named["adjusted_p_values"]["s1"] == pytest.approx(0.003)
    assert named["adjusted_p_values"]["s2"] == pytest.approx(0.08)
    assert named["adjusted_p_values"]["s3"] == pytest.approx(0.20)

    with pytest.raises(ValueError):
        stats.holm_bonferroni([0.5, 1.2])
    with pytest.raises(ValueError):
        stats.holm_bonferroni([])
