# Copyright 2026 Ahmed Zayed
# SPDX-License-Identifier: Apache-2.0
"""Deterministic baseline agents and benchmark runner for ECG-StepEnv.

Includes:
- ``random_agent(seed=42)``
- ``majority_option_agent``
- ``defer_until_final_agent``
- ``cached_replay_agent`` (for ``Qwen3-VL-8B`` and ``ECG-R1-8B-RL``)

Auto-loads ``results/gate3/audits/ecg_stepenv_cached_trajectories_stage1.json``
when present; otherwise falls back cleanly to the synthetic fixture demo cache
with explicit ``gate3_cache_present: False`` / ``"PENDING GATE 3"`` status.

Research only, not for clinical use.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
from typing import Any, Callable, Mapping, Sequence

from environments.ecg_stepenv.env import (
    DEFAULT_FIXTURE_PATH,
    DEFAULT_GATE3_CACHE_PATH,
    ECGStepEnv,
    MODEL_NAME_ALIASES,
    _normalize_trajectory_map,
    load_gate3_cached_trajectories,
)

PolicyFn = Callable[[Mapping[str, Any]], Any]


def _canonical_model_name(model_name: str) -> str:
    low = model_name.strip().casefold()
    for canon, aliases in MODEL_NAME_ALIASES.items():
        if any(low == a.casefold() for a in aliases):
            return canon
    return model_name.strip()


def random_agent(seed: int = 42) -> PolicyFn:
    """Return a deterministic uniform-random option selector seeded by ``seed``."""
    rng = random.Random(seed)

    def _act(observation: Mapping[str, Any]) -> str:
        options = observation.get("options") or ()
        if not options:
            return ""
        return str(options[rng.randrange(len(options))])

    return _act


def majority_option_agent(default_index: int = 0) -> PolicyFn:
    """Return a zero-leakage deterministic majority-option selector.

    Selects ``"Yes"`` when present in binary/decision options, otherwise selects
    ``options[default_index % len(options)]`` (canonical first option).
    """

    def _act(observation: Mapping[str, Any]) -> str:
        options = observation.get("options") or ()
        if not options:
            return ""
        for opt in options:
            if str(opt).strip().casefold() == "yes":
                return str(opt)
        return str(options[default_index % len(options)])

    return _act


def defer_until_final_agent() -> PolicyFn:
    """Defer intermediate ``diagnostic_decision`` steps; commit on the final step.

    On non-final ``diagnostic_decision`` steps (``steps_remaining > 1``), selects
    the ``"Further findings are required..."`` option if available. On the final
    step (``steps_remaining <= 1``), commits to ``"Yes"`` (or ``options[0]``).
    On intermediate non-decision steps, selects ``options[0]``.
    """

    def _act(observation: Mapping[str, Any]) -> str:
        options = [str(o) for o in (observation.get("options") or ())]
        if not options:
            return ""
        step_type = str(observation.get("step_type") or "")
        steps_remaining = int(observation.get("steps_remaining") or 0)
        if step_type == "diagnostic_decision":
            if steps_remaining > 1:
                for opt in options:
                    low = opt.casefold()
                    if "further findings" in low or "defer" in low or "uncertain" in low:
                        return opt
            for opt in options:
                if opt.strip().casefold() == "yes":
                    return opt
        return options[0]

    return _act


def load_cached_model_trajectories(
    *,
    gate3_cache_path: str | pathlib.Path | None = None,
    fixture_path: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Load cached trajectories, preferring Gate 3 Stage 1 cache if present."""
    g3 = load_gate3_cached_trajectories(gate3_cache_path)
    if g3["present"] and g3["trajectories"]:
        return {
            "gate3_cache_present": True,
            "cache_source": "gate3_cached_stage1",
            "cache_path": g3["path"],
            "trajectories": g3["trajectories"],
            "gate3_status": "LOADED",
        }

    fpath = pathlib.Path(fixture_path) if fixture_path is not None else DEFAULT_FIXTURE_PATH
    trajectories: dict[str, dict[str, list[str]]] = {}
    if fpath.is_file():
        payload = json.loads(fpath.read_text(encoding="utf-8"))
        trajectories = _normalize_trajectory_map(payload)

    return {
        "gate3_cache_present": False,
        "cache_source": "synthetic_fixture",
        "cache_path": str(fpath),
        "trajectories": trajectories,
        "gate3_status": "PENDING GATE 3",
    }


def cached_replay_agent(
    model_name: str,
    *,
    gate3_cache_path: str | pathlib.Path | None = None,
    fixture_path: str | pathlib.Path | None = None,
    trajectories_by_case: Mapping[str, Sequence[str]] | None = None,
) -> tuple[PolicyFn, dict[str, Any]]:
    """Create a replay agent for ``Qwen3-VL-8B`` or ``ECG-R1-8B-RL``.

    Returns ``(policy_fn, cache_metadata)``.
    """
    canon = _canonical_model_name(model_name)
    if trajectories_by_case is not None:
        case_map = {str(k): [str(x) for x in v] for k, v in trajectories_by_case.items()}
        meta = {
            "model": canon,
            "gate3_cache_present": False,
            "cache_source": "explicit_override",
            "gate3_status": "CUSTOM",
        }
    else:
        loaded = load_cached_model_trajectories(
            gate3_cache_path=gate3_cache_path,
            fixture_path=fixture_path,
        )
        case_map = loaded["trajectories"].get(canon, {})
        meta = {
            "model": canon,
            "gate3_cache_present": loaded["gate3_cache_present"],
            "cache_source": loaded["cache_source"],
            "cache_path": loaded["cache_path"],
            "gate3_status": loaded["gate3_status"],
            "cached_cases_available": len(case_map),
        }

    def _act(observation: Mapping[str, Any]) -> str:
        cid = str(observation.get("case_id") or "")
        step_idx = int(observation.get("step_idx") or 0)
        actions = case_map.get(cid)
        if actions is None or step_idx < 0 or step_idx >= len(actions):
            return ""
        return str(actions[step_idx])

    return _act, meta


def evaluate_policy(
    env: ECGStepEnv,
    policy: PolicyFn,
    *,
    seed: int = 42,
    case_ids: Sequence[str] | None = None,
    mode: str | None = None,
) -> dict[str, Any]:
    """Evaluate a policy deterministically across ``case_ids`` (default: all cases)."""
    selected_ids = list(case_ids) if case_ids is not None else env.case_ids
    n_cases = len(selected_ids)
    if n_cases == 0:
        raise ValueError("Cannot evaluate on zero cases")

    total_reward = 0.0
    comp_hard_hits = 0
    comp_soft_sum = 0.0
    self_rda_hits = 0
    step1_hits = 0
    depth_vals: list[float] = []
    total_steps = 0
    unmapped_steps = 0
    per_dx: dict[str, dict[str, Any]] = collections.defaultdict(
        lambda: {"n_cases": 0, "completion_hard_hits": 0, "completion_soft_sum": 0.0, "self_rda_hits": 0}
    )

    for idx, cid in enumerate(selected_ids):
        ep_seed = seed + idx
        res = env.reset(seed=ep_seed, case_id=cid, mode=mode)
        obs = res["observation"]
        ep_reward = 0.0
        final_info = res["info"]

        while not res["done"]:
            action = policy(obs)
            res = env.step(action)
            obs = res["observation"]
            ep_reward += float(res["reward"])
            final_info = res["info"]

        metrics = final_info["metrics"]
        dx = str(final_info["diagnosis"])
        total_reward += ep_reward
        comp_hard_hits += int(bool(metrics["completion_hard"]))
        comp_soft_sum += float(metrics["completion_soft"])
        self_rda_hits += int(bool(metrics["self_rda"]))
        step1_hits += int(bool(metrics["step1_correct"]))
        if int(metrics["depth_loop_count"]) > 0:
            depth_vals.append(float(metrics["depth"]))
        total_steps += int(metrics["n_steps_attempted"])
        unmapped_steps += int(metrics["unmapped_steps"])

        dx_rec = per_dx[dx]
        dx_rec["n_cases"] += 1
        dx_rec["completion_hard_hits"] += int(bool(metrics["completion_hard"]))
        dx_rec["completion_soft_sum"] += float(metrics["completion_soft"])
        dx_rec["self_rda_hits"] += int(bool(metrics["self_rda"]))

    per_dx_summary = {
        dx: {
            "n_cases": rec["n_cases"],
            "completion_hard": round(rec["completion_hard_hits"] / rec["n_cases"], 4),
            "completion_soft": round(rec["completion_soft_sum"] / rec["n_cases"], 4),
            "self_rda": round(rec["self_rda_hits"] / rec["n_cases"], 4),
        }
        for dx, rec in sorted(per_dx.items())
    }

    return {
        "n_cases": n_cases,
        "mean_reward": round(total_reward / n_cases, 6),
        "completion_hard": round(comp_hard_hits / n_cases, 6),
        "completion_soft": round(comp_soft_sum / n_cases, 6),
        "self_rda": round(self_rda_hits / n_cases, 6),
        "step1_accuracy": round(step1_hits / n_cases, 6),
        "mean_depth": round(sum(depth_vals) / len(depth_vals), 6) if depth_vals else 0.0,
        "total_steps_attempted": total_steps,
        "unmapped_steps": unmapped_steps,
        "per_diagnosis": per_dx_summary,
    }


def run_benchmark(
    *,
    mode: str = "step_dense",
    seed: int = 42,
    data_path: str | pathlib.Path | None = None,
    gate3_cache_path: str | pathlib.Path | None = None,
    fixture_path: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Run all deterministic baseline agents and cached-replay baselines."""
    env = ECGStepEnv(
        data_path=data_path,
        gate3_cache_path=gate3_cache_path,
        mode=mode,
        seed=seed,
    )

    agents: dict[str, dict[str, Any]] = {}

    agents["random_agent"] = {
        "agent_type": "baseline",
        "seed": seed,
        **evaluate_policy(env, random_agent(seed=seed), seed=seed, mode=mode),
    }
    agents["majority_option_agent"] = {
        "agent_type": "baseline",
        **evaluate_policy(env, majority_option_agent(), seed=seed, mode=mode),
    }
    agents["defer_until_final_agent"] = {
        "agent_type": "baseline",
        **evaluate_policy(env, defer_until_final_agent(), seed=seed, mode=mode),
    }

    cache_status: dict[str, Any] = {}
    for model_name in ("Qwen3-VL-8B", "ECG-R1-8B-RL"):
        policy, meta = cached_replay_agent(
            model_name,
            gate3_cache_path=gate3_cache_path,
            fixture_path=fixture_path,
        )
        cache_status = meta
        agents[f"cached_replay:{model_name}"] = {
            "agent_type": "cached_replay",
            "model": model_name,
            "cache_source": meta["cache_source"],
            "gate3_cache_present": meta["gate3_cache_present"],
            "gate3_status": meta["gate3_status"],
            **evaluate_policy(env, policy, seed=seed, mode=mode),
        }

    return {
        "environment": "ECG-StepEnv",
        "license": "Apache-2.0",
        "disclaimer": "Research only, not for clinical use",
        "mode": mode,
        "seed": seed,
        "data_source": env.data_source,
        "num_cases": env.num_cases,
        "num_diagnoses": len(env.diagnoses),
        "gate3_cache_present": bool(cache_status.get("gate3_cache_present", False)),
        "gate3_status": cache_status.get("gate3_status", "PENDING GATE 3"),
        "cache_source": cache_status.get("cache_source", "synthetic_fixture"),
        "default_gate3_cache_path": str(DEFAULT_GATE3_CACHE_PATH),
        "agents": agents,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run ECG-StepEnv baseline benchmarks.")
    parser.add_argument("--mode", choices=("step_dense", "chain_hard"), default="step_dense")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-path", type=pathlib.Path, default=None)
    parser.add_argument("--gate3-cache-path", type=pathlib.Path, default=None)
    parser.add_argument("--json", action="store_true", help="Emit full JSON benchmark report.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    report = run_benchmark(
        mode=args.mode,
        seed=args.seed,
        data_path=args.data_path,
        gate3_cache_path=args.gate3_cache_path,
    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(
            f"ECG-StepEnv Benchmark | mode={report['mode']} | seed={report['seed']} "
            f"| cases={report['num_cases']} | dx={report['num_diagnoses']} "
            f"| data_source={report['data_source']} | gate3={report['gate3_status']}"
        )
        print(f"Disclaimer: {report['disclaimer']} | License: {report['license']}")
        for name, res in report["agents"].items():
            print(
                f"  - {name:30s} comp_hard={res['completion_hard']:.3f} "
                f"comp_soft={res['completion_soft']:.3f} "
                f"self_rda={res['self_rda']:.3f} "
                f"depth={res['mean_depth']:.3f} "
                f"reward={res['mean_reward']:.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
