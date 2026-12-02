---
title: ECG-StepEnv
emoji: 🫀
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
license: apache-2.0
short_description: OpenEnv RL environment for ECG clinical reasoning chains
---

# ECG-StepEnv

> **Research only, not for clinical use.**

**License:** `Apache-2.0`

`ECG-StepEnv` is an [OpenEnv](openenv.yaml)-compatible reinforcement learning environment for evaluating and training multi-step clinical ECG reasoning agents across the 17 cardiac diagnoses of `ECG-Reasoning-Benchmark` (`arXiv:2603.14326`).

## Key Features

- **Strict Leakage Guard:** Ground-truth answers (`ground_truth` / `answer`) never appear in `observation`, `info`, or `state()` while an episode is in progress (`done=False`).
- **Two Reward & Termination Modes:**
  - `chain_hard`: awards `+1 / N_steps` per correct step, terminates immediately with `0.0` completion bonus on the first wrong step, and adds a `+1.0` completion bonus if the entire chain is solved.
  - `step_dense`: evaluates every step (`+1 / N_steps` per correct step, `0.0` per incorrect step) without early termination while appending **only** the agent's own action history to subsequent observations (exact RL analog of `C3-E1` own-answer history with GT-scripted questions).
- **Deterministic Replay:** Setting the same `seed` and replaying the same `actions` guarantees identical `observation`, `reward`, `done`, `truncated`, and `info` dicts.
- **17-Diagnosis Fixture + Gate 3 Auto-Loading:** Ships with a compact, synthetic, schema-matched 17-diagnosis fixture (`data_fixture.json`, zero patient-identifying data) and automatically loads `results/gate3/audits/ecg_stepenv_cached_trajectories_stage1.json` when present.
- **Zero-GPU Baselines & Replay:** Includes `random_agent(seed=42)`, `majority_option_agent`, `defer_until_final_agent`, and `cached_replay_agent` (`Qwen3-VL-8B` and `ECG-R1-8B-RL`). Real Gate 3 cached Stage 1 trajectories are loaded from `results/gate3/audits/ecg_stepenv_cached_trajectories_stage1.json` (`340` cases, `17` diagnoses, `seed=42`); when that file is absent the benchmark reports `gate3_status` as not loaded instead of inventing trajectories.

## API Endpoints (FastAPI / OpenEnv)

| Method & Path | Description |
|---|---|
| `GET /` | HTML status page (`Research only, not for clinical use`, `Apache-2.0`) |
| `GET /health` | JSON liveness check, data source, diagnosis count, and Gate 3 cache status |
| `POST /reset` | Start an episode (`seed`, `case_id`, `mode`, `session_id`, `max_steps`) |
| `POST /step` | Submit an action (`str`, option `int`, or `dict`) and receive `{observation, reward, done, truncated, info}` |
| `GET /state` | Inspect current non-leaking session state |
| `GET /benchmark` | Run deterministic baseline agents and cached trajectory replay |

## Quickstart

### Python API

```python
from environments.ecg_stepenv import ECGStepEnv

env = ECGStepEnv(mode="step_dense", seed=42)
obs_pack = env.reset(seed=42)
while not obs_pack["done"]:
    action = obs_pack["observation"]["options"][0]
    obs_pack = env.step(action)
print(obs_pack["info"]["metrics"])
```

### Local HTTP Server & Benchmark CLI

```bash
# Run deterministic baselines
python -m environments.ecg_stepenv.baselines --mode step_dense --seed 42

# Start OpenEnv FastAPI server
uvicorn environments.ecg_stepenv.server:app --host 0.0.0.0 --port 7860
```

### Docker

```bash
docker build -t ecg-stepenv environments/ecg_stepenv
docker run --rm -p 7860:7860 ecg-stepenv
```

### Live Maritime Sandbox Verification (2 Dec 2026)

Verified end-to-end inside an ephemeral [Maritime](https://maritime.sh) micro-VM (`sbx-iu3ctlspkorlmbwm`, auto-killed on exit, total cost `$0.000063`, `0` running sandboxes):

```bash
maritime sandbox run -- bash -lc "git clone https://github.com/DrAhmed7887/neurips-2026-clinical-repro.git && cd neurips-2026-clinical-repro && python3 -m venv .venv && .venv/bin/pip install -q fastapi httpx pydantic && .venv/bin/python -m environments.ecg_stepenv.baselines --mode step_dense --seed 42"
```

Verified output (**synthetic 17-diagnosis fixture**, `17` cases, `step_dense`, `seed=42`; distinct from the `340`-case Gate 3 cached replay in `RESULTS_LEDGER.md` where `Qwen3-VL-8B` `comp_soft=0.5575`):
- `random_agent`: `comp_hard=0.000`, `comp_soft=0.221`, `self_rda=0.176`, `depth=0.147`
- `majority_option_agent`: `comp_hard=0.000`, `comp_soft=0.404`, `self_rda=0.647`, `depth=0.735`
- `defer_until_final_agent`: `comp_hard=0.000`, `comp_soft=0.463`, `self_rda=0.647`, `depth=0.735`
- `cached_replay:Qwen3-VL-8B`: `comp_hard=0.529`, `comp_soft=0.912`, `self_rda=1.000`, `depth=3.412`
- `cached_replay:ECG-R1-8B-RL`: `comp_hard=0.235`, `comp_soft=0.860`, `self_rda=0.235`, `depth=3.441`

- **Sanitized Agent Traces:** [DrZayed/neurips-2026-clinical-repro-traces](https://huggingface.co/datasets/DrZayed/neurips-2026-clinical-repro-traces)
