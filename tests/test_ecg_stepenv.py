# Copyright 2026 Ahmed Zayed
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit and API tests for environments/ecg_stepenv."""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from environments.ecg_stepenv import (  # noqa: E402
    CANONICAL_17_DIAGNOSES,
    ECGStepEnv,
    load_gate3_cached_trajectories,
    parse_action_response,
)
from environments.ecg_stepenv.baselines import (  # noqa: E402
    cached_replay_agent,
    defer_until_final_agent,
    evaluate_policy,
    main as baselines_main,
    majority_option_agent,
    random_agent,
    run_benchmark,
)
from environments.ecg_stepenv.server import EnvService, create_app  # noqa: E402

FORBIDDEN_GT_KEYS = frozenset(
    {
        "ground_truth",
        "answer",
        "gt",
        "expected_answer",
        "correct_answer",
        "idq_ground_truth",
    }
)


def _walk_keys_and_strings(obj: Any) -> tuple[set[str], list[str]]:
    keys: set[str] = set()
    strings: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k).casefold())
            sub_k, sub_s = _walk_keys_and_strings(v)
            keys.update(sub_k)
            strings.extend(sub_s)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            sub_k, sub_s = _walk_keys_and_strings(item)
            keys.update(sub_k)
            strings.extend(sub_s)
    elif isinstance(obj, str):
        strings.append(obj)
    return keys, strings


def _assert_no_gt_leak(payload: Any, secret_strings: set[str] | None = None) -> None:
    keys, strings = _walk_keys_and_strings(payload)
    leaked_keys = keys & FORBIDDEN_GT_KEYS
    assert not leaked_keys, f"Forbidden GT keys leaked: {sorted(leaked_keys)}"
    if secret_strings:
        joined = "\n".join(strings)
        for sec in secret_strings:
            assert sec not in joined, f"Secret GT value {sec!r} leaked in payload"


def _make_adversarial_case() -> dict[str, Any]:
    return {
        "case_id": "adv_case_1",
        "patient_id": "syn_adv_p1",
        "ecg_id": "syn_adv_e1",
        "dx": "anterior_ischemia",
        "is_synthetic": True,
        "reasoning": [
            {
                "steps": [
                    {
                        "step_type": "criterion_selection",
                        "question": "Select criterion",
                        "options": ["SECRET_GT_STEP_0", "WRONG_OPT_0"],
                        "ground_truth": "SECRET_GT_STEP_0",
                    },
                    {
                        "step_type": "finding_identification",
                        "question": "Identify finding",
                        "options": ["SECRET_GT_STEP_1", "WRONG_OPT_1"],
                        "ground_truth": "SECRET_GT_STEP_1",
                    },
                    {
                        "step_type": "ecg_grounding",
                        "question": "Locate leads",
                        "options": ["SECRET_GT_STEP_2", "WRONG_OPT_2"],
                        "ground_truth": "SECRET_GT_STEP_2",
                    },
                    {
                        "step_type": "diagnostic_decision",
                        "question": "Confirm diagnosis?",
                        "options": [
                            "Yes",
                            "No",
                            "Further findings are required to confirm the diagnosis",
                        ],
                        "ground_truth": "Yes",
                    },
                ]
            }
        ],
    }


def test_fixture_covers_all_17_diagnoses_without_patient_pii(tmp_path: pathlib.Path):
    env = ECGStepEnv(gate3_cache_path=tmp_path / "missing_gate3_cache.json")
    assert env.data_source == "synthetic_fixture"
    assert env.num_cases == 17
    assert tuple(env.diagnoses) == tuple(sorted(CANONICAL_17_DIAGNOSES))

    raw_text = (ROOT / "environments" / "ecg_stepenv" / "data_fixture.json").read_text(encoding="utf-8")
    for forbidden in ("@gmail.com", "mrn", "ssn", "dob", "/Users/", "patient_name"):
        assert forbidden.casefold() not in raw_text.casefold()

    default_env = ECGStepEnv()
    assert default_env.data_source in {"synthetic_fixture", "gate3_cached_stage1"}
    assert tuple(default_env.diagnoses) == tuple(sorted(CANONICAL_17_DIAGNOSES))


def test_leakage_guard_across_all_turns_and_all_fixture_cases():
    # 1. Adversarial secret sentinel test in step_dense mode:
    # Step 0 submits WRONG_OPT_0, then verify SECRET_GT_STEP_0 never leaks into
    # observation, history, info, or state() on subsequent steps.
    env = ECGStepEnv(cases=[_make_adversarial_case()], mode="step_dense")
    reset_pack = env.reset(seed=1)
    _assert_no_gt_leak(reset_pack["observation"], {"SECRET_GT_STEP_1", "SECRET_GT_STEP_2"})
    _assert_no_gt_leak(reset_pack["info"], {"SECRET_GT_STEP_0", "SECRET_GT_STEP_1", "SECRET_GT_STEP_2"})
    _assert_no_gt_leak(env.state(), {"SECRET_GT_STEP_0", "SECRET_GT_STEP_1", "SECRET_GT_STEP_2"})

    r1 = env.step("WRONG_OPT_0")
    assert r1["done"] is False
    assert r1["reward"] == 0.0
    _assert_no_gt_leak(r1["observation"], {"SECRET_GT_STEP_0", "SECRET_GT_STEP_2"})
    _assert_no_gt_leak(r1["info"], {"SECRET_GT_STEP_0", "SECRET_GT_STEP_1", "SECRET_GT_STEP_2"})
    _assert_no_gt_leak(env.state(), {"SECRET_GT_STEP_0", "SECRET_GT_STEP_1", "SECRET_GT_STEP_2"})
    assert [h["agent_action"] for h in r1["observation"]["history"]] == ["WRONG_OPT_0"]

    r2 = env.step("WRONG_OPT_1")
    assert r2["done"] is False
    _assert_no_gt_leak(r2["observation"], {"SECRET_GT_STEP_0", "SECRET_GT_STEP_1"})
    _assert_no_gt_leak(r2["info"], {"SECRET_GT_STEP_0", "SECRET_GT_STEP_1", "SECRET_GT_STEP_2"})
    assert [h["agent_action"] for h in r2["observation"]["history"]] == ["WRONG_OPT_0", "WRONG_OPT_1"]

    r3 = env.step("WRONG_OPT_2")
    assert r3["done"] is False
    _assert_no_gt_leak(r3["observation"], {"SECRET_GT_STEP_0", "SECRET_GT_STEP_1", "SECRET_GT_STEP_2"})

    r4 = env.step("No")
    assert r4["done"] is True
    assert r4["truncated"] is False
    _assert_no_gt_leak(r4["observation"], {"SECRET_GT_STEP_0", "SECRET_GT_STEP_1", "SECRET_GT_STEP_2"})

    # 2. Sweep all 17 bundled cases ensuring no forbidden GT keys appear while done=False.
    full_env = ECGStepEnv(mode="step_dense")
    for cid in full_env.case_ids:
        step_res = full_env.reset(seed=42, case_id=cid)
        _assert_no_gt_leak(step_res["observation"])
        _assert_no_gt_leak(step_res["info"])
        while not step_res["done"]:
            _assert_no_gt_leak(full_env.state())
            step_res = full_env.step(0)
            if not step_res["done"]:
                _assert_no_gt_leak(step_res["observation"])
                _assert_no_gt_leak(step_res["info"])


@pytest.mark.parametrize("mode", ["step_dense", "chain_hard"])
def test_deterministic_replay_same_seed_and_actions(mode: str):
    env_a = ECGStepEnv(mode=mode)
    env_b = ECGStepEnv(mode=mode)

    reset_a = env_a.reset(seed=2026)
    reset_b = env_b.reset(seed=2026)
    assert reset_a == reset_b

    # Replay identical actions (option indices + string) and verify byte-identical outputs.
    actions = [0, 1, "C", 0, 1, 0, 2, 0]
    for act in actions:
        if reset_a["done"]:
            break
        out_a = env_a.step(act)
        out_b = env_b.step(act)
        assert out_a == out_b
        assert env_a.state() == env_b.state()
        reset_a = out_a


def test_chain_hard_reward_and_termination_semantics():
    case = _make_adversarial_case()

    # 1. Full correct chain -> +1/N per step + 1.0 completion bonus = 2.0 total.
    env = ECGStepEnv(cases=[case], mode="chain_hard")
    env.reset(seed=1)
    correct_actions = [
        "SECRET_GT_STEP_0",
        "SECRET_GT_STEP_1",
        "SECRET_GT_STEP_2",
        "Yes",
    ]
    rewards: list[float] = []
    for idx, act in enumerate(correct_actions):
        out = env.step(act)
        rewards.append(out["reward"])
        if idx < len(correct_actions) - 1:
            assert out["done"] is False
            assert out["reward"] == pytest.approx(0.25)
        else:
            assert out["done"] is True
            assert out["truncated"] is False
            assert out["reward"] == pytest.approx(1.25)
            assert out["info"]["metrics"]["completion_hard"] is True
            assert out["info"]["metrics"]["depth"] == pytest.approx(4.0)
    assert sum(rewards) == pytest.approx(2.0)

    # Stepping after done=True raises RuntimeError.
    with pytest.raises(RuntimeError):
        env.step("Yes")

    # 2. First wrong step terminates immediately with 0.0 completion bonus.
    env.reset(seed=1)
    r0 = env.step("SECRET_GT_STEP_0")
    assert r0["done"] is False
    assert r0["reward"] == pytest.approx(0.25)

    r1 = env.step("WRONG_OPT_1")
    assert r1["done"] is True
    assert r1["truncated"] is False
    assert r1["reward"] == 0.0
    assert r1["info"]["metrics"]["completion_hard"] is False
    assert r1["info"]["metrics"]["cumulative_reward"] == pytest.approx(0.25)
    assert r1["info"]["metrics"]["depth"] == pytest.approx(1.0)


def test_step_dense_self_chaining_truncation_and_action_parsing():
    case = _make_adversarial_case()
    env = ECGStepEnv(cases=[case], mode="step_dense")
    env.reset(seed=7)

    # Step 0 wrong, Step 1 unmapped, Step 2 right, Step 3 right -> never terminates early.
    r0 = env.step("WRONG_OPT_0")
    assert r0["done"] is False
    assert r0["reward"] == 0.0

    r1 = env.step("   ")  # unmapped/empty stays in denominator
    assert r1["done"] is False
    assert r1["reward"] == 0.0
    assert r1["info"]["is_parsed"] is False

    r2 = env.step({"option_idx": 0})  # SECRET_GT_STEP_2
    assert r2["done"] is False
    assert r2["reward"] == pytest.approx(0.25)

    r3 = env.step("A")  # "Yes"
    assert r3["done"] is True
    assert r3["truncated"] is False
    assert r3["reward"] == pytest.approx(0.25)
    metrics = r3["info"]["metrics"]
    assert metrics["completion_hard"] is False
    assert metrics["completion_soft"] == pytest.approx(0.5)
    assert metrics["unmapped_steps"] == 1
    assert metrics["self_rda"] is True
    assert metrics["cumulative_reward"] == pytest.approx(0.5)

    # Verify history recorded ONLY agent's own actions across all 4 turns.
    assert [h["agent_action"] for h in r3["observation"]["history"]] == [
        "WRONG_OPT_0",
        "",
        "SECRET_GT_STEP_2",
        "Yes",
    ]

    # Verify max_steps truncation.
    env_trunc = ECGStepEnv(cases=[case], mode="step_dense", max_steps=2)
    env_trunc.reset(seed=7)
    t0 = env_trunc.step(0)
    assert t0["done"] is False
    assert t0["truncated"] is False
    t1 = env_trunc.step(0)
    assert t1["done"] is True
    assert t1["truncated"] is True
    assert t1["info"]["terminated"] is False
    assert t1["info"]["truncated"] is True

    # Parser edge cases.
    assert parse_action_response("Answer: B", ["X", "Y"]) == ("Y", True, "Answer: B")
    assert parse_action_response(99, ["X", "Y"]) == (None, False, "99")


def test_baselines_random_majority_defer_and_cached_replay(tmp_path: pathlib.Path, capsys):
    missing_cache = tmp_path / "missing_gate3_cache.json"
    env = ECGStepEnv(mode="step_dense", seed=42, gate3_cache_path=missing_cache)

    # Random agent reproducibility with seed=42.
    res_rand_1 = evaluate_policy(env, random_agent(seed=42), seed=42)
    res_rand_2 = evaluate_policy(env, random_agent(seed=42), seed=42)
    assert res_rand_1 == res_rand_2
    assert res_rand_1["n_cases"] == 17

    # Majority agent determinism.
    res_maj = evaluate_policy(env, majority_option_agent(), seed=42)
    assert res_maj["n_cases"] == 17
    assert 0.0 <= res_maj["completion_soft"] <= 1.0

    # Defer-until-final agent defers intermediate decision and commits on final decision.
    defer = defer_until_final_agent()
    assert (
        defer(
            {
                "step_type": "diagnostic_decision",
                "steps_remaining": 5,
                "options": ["Yes", "No", "Further findings are required to confirm the diagnosis"],
            }
        )
        == "Further findings are required to confirm the diagnosis"
    )
    assert (
        defer(
            {
                "step_type": "diagnostic_decision",
                "steps_remaining": 1,
                "options": ["Yes", "No", "Further findings are required to confirm the diagnosis"],
            }
        )
        == "Yes"
    )
    res_defer = evaluate_policy(env, defer, seed=42)
    assert res_defer["n_cases"] == 17

    # Full benchmark with bundled fixture fallback (Gate 3 cache absent).
    bench = run_benchmark(mode="step_dense", seed=42, gate3_cache_path=missing_cache)
    assert bench["gate3_cache_present"] is False
    assert bench["gate3_status"] == "PENDING GATE 3"
    assert bench["cache_source"] == "synthetic_fixture"
    assert set(bench["agents"]) == {
        "random_agent",
        "majority_option_agent",
        "defer_until_final_agent",
        "cached_replay:Qwen3-VL-8B",
        "cached_replay:ECG-R1-8B-RL",
    }

    # Gate 3 cache auto-loading when results/gate3/audits/ecg_stepenv_cached_trajectories_stage1.json exists.
    custom_cache = tmp_path / "ecg_stepenv_cached_trajectories_stage1.json"
    custom_cache.write_text(
        json.dumps(
            {
                "cases": [_make_adversarial_case()],
                "models": {
                    "Qwen/Qwen3-VL-8B-Instruct": {
                        "adv_case_1": [
                            "SECRET_GT_STEP_0",
                            "SECRET_GT_STEP_1",
                            "SECRET_GT_STEP_2",
                            "Yes",
                        ]
                    },
                    "PKUDigitalHealth/ECG-R1-8B-RL": {
                        "adv_case_1": [
                            "SECRET_GT_STEP_0",
                            "SECRET_GT_STEP_1",
                            "SECRET_GT_STEP_2",
                            "Further findings are required to confirm the diagnosis",
                        ]
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    g3_loaded = load_gate3_cached_trajectories(custom_cache)
    assert g3_loaded["present"] is True
    assert len(g3_loaded["cases"]) == 1

    bench_g3 = run_benchmark(mode="step_dense", seed=42, gate3_cache_path=custom_cache)
    assert bench_g3["gate3_cache_present"] is True
    assert bench_g3["gate3_status"] == "LOADED"
    assert bench_g3["cache_source"] == "gate3_cached_stage1"
    assert bench_g3["agents"]["cached_replay:Qwen3-VL-8B"]["completion_hard"] == 1.0
    assert bench_g3["agents"]["cached_replay:ECG-R1-8B-RL"]["completion_hard"] == 0.0
    assert bench_g3["agents"]["cached_replay:ECG-R1-8B-RL"]["self_rda"] == 0.0

    # Verify cached_replay_agent standalone helper resolves aliases.
    pol, meta = cached_replay_agent("qwen3-vl-hf_8B-Instruct", gate3_cache_path=custom_cache)
    assert meta["model"] == "Qwen3-VL-8B"
    assert pol({"case_id": "adv_case_1", "step_idx": 0}) == "SECRET_GT_STEP_0"

    # CLI JSON run.
    rc = baselines_main(["--mode", "chain_hard", "--seed", "42", "--json"])
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["mode"] == "chain_hard"
    assert captured["num_diagnoses"] == 17


def test_pure_python_env_service_and_fastapi_endpoints():
    # Pure-Python service checks (works regardless of FastAPI).
    svc = EnvService()
    health = svc.health()
    assert health["status"] == "ok"
    assert health["license"] == "Apache-2.0"
    assert "Research only, not for clinical use" in health["disclaimer"]
    landing = svc.render_landing_html()
    assert "Research only, not for clinical use" in landing
    assert "Apache-2.0" in landing

    # FastAPI HTTP endpoint checks.
    fastapi = pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    assert fastapi is not None
    app = create_app(EnvService())
    client = TestClient(app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "Research only, not for clinical use" in r_root.text
    assert "Apache-2.0" in r_root.text

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["num_diagnoses"] == 17

    r_reset = client.post("/reset", json={"session_id": "s1", "seed": 42, "mode": "step_dense"})
    assert r_reset.status_code == 200
    payload = r_reset.json()
    assert payload["done"] is False
    _assert_no_gt_leak(payload["observation"])
    _assert_no_gt_leak(payload["info"])

    r_state_mid = client.get("/state", params={"session_id": "s1"})
    assert r_state_mid.status_code == 200
    assert r_state_mid.json()["initialized"] is True
    _assert_no_gt_leak(r_state_mid.json())

    while not payload["done"]:
        r_step = client.post("/step", json={"session_id": "s1", "action": 0})
        assert r_step.status_code == 200
        payload = r_step.json()
        if not payload["done"]:
            _assert_no_gt_leak(payload["observation"])
            _assert_no_gt_leak(payload["info"])

    assert "metrics" in payload["info"]

    # Error handling: stepping completed episode -> 409; unknown session -> 404; bad case -> 404.
    assert client.post("/step", json={"session_id": "s1", "action": 0}).status_code == 409
    assert client.post("/step", json={"session_id": "missing", "action": 0}).status_code == 404
    assert client.post("/reset", json={"case_id": "no_such_case"}).status_code == 404

    r_bench = client.get("/benchmark", params={"mode": "step_dense", "seed": 42})
    assert r_bench.status_code == 200
    bdata = r_bench.json()
    assert bdata["num_cases"] in {17, 340}
    assert bdata["num_diagnoses"] == 17
    assert "random_agent" in bdata["agents"]
    assert "cached_replay:Qwen3-VL-8B" in bdata["agents"]
