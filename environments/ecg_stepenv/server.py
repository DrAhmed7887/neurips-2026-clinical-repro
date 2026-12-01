# Copyright 2026 Ahmed Zayed
# SPDX-License-Identifier: Apache-2.0
"""FastAPI / OpenEnv HTTP server for ECG-StepEnv.

Endpoints:
- ``GET  /``          HTML status landing page ("Research only, not for clinical use", Apache-2.0)
- ``GET  /health``    JSON liveness & dataset/cache metadata
- ``POST /reset``     Start a new episode (optional ``seed``, ``case_id``, ``mode``, ``session_id``)
- ``POST /step``      Advance active episode with ``action`` (returns ``observation``, ``reward``, ``done``, ``truncated``, ``info``)
- ``GET  /state``     Inspect non-leaking environment state for ``session_id``
- ``GET  /benchmark`` Run deterministic baselines & cached replay benchmarks

Also exposes pure-Python ``EnvService`` so core server handlers remain
importable and testable even when FastAPI is unavailable.

Research only, not for clinical use.
"""
from __future__ import annotations

import html
import pathlib
from typing import Any

from environments.ecg_stepenv.baselines import run_benchmark
from environments.ecg_stepenv.env import DEFAULT_GATE3_CACHE_PATH, ECGStepEnv, VALID_MODES

try:
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.responses import HTMLResponse
    from pydantic import BaseModel, Field

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover - pure-Python fallback path
    FastAPI = None  # type: ignore[assignment]
    HTTPException = None  # type: ignore[assignment]
    Query = None  # type: ignore[assignment]
    HTMLResponse = None  # type: ignore[assignment]
    BaseModel = object  # type: ignore[assignment,misc]
    Field = None  # type: ignore[assignment]
    _HAS_FASTAPI = False


class EnvService:
    """Pure-Python session manager backing the FastAPI OpenEnv endpoints."""

    def __init__(
        self,
        *,
        data_path: str | pathlib.Path | None = None,
        gate3_cache_path: str | pathlib.Path | None = None,
        default_mode: str = "step_dense",
    ) -> None:
        self.data_path = data_path
        self.gate3_cache_path = gate3_cache_path
        self.default_mode = default_mode
        self._sessions: dict[str, ECGStepEnv] = {}
        # Pre-initialize default session probe for health metadata
        self._probe_env = self._make_env()

    def _make_env(self) -> ECGStepEnv:
        return ECGStepEnv(
            data_path=self.data_path,
            gate3_cache_path=self.gate3_cache_path,
            mode=self.default_mode,
        )

    def _get_or_create(self, session_id: str) -> ECGStepEnv:
        if session_id not in self._sessions:
            self._sessions[session_id] = self._make_env()
        return self._sessions[session_id]

    def health(self) -> dict[str, Any]:
        g3_path = (
            pathlib.Path(self.gate3_cache_path)
            if self.gate3_cache_path is not None
            else DEFAULT_GATE3_CACHE_PATH
        )
        return {
            "status": "ok",
            "environment": "ECG-StepEnv",
            "spec": "OpenEnv",
            "license": "Apache-2.0",
            "disclaimer": "Research only, not for clinical use",
            "data_source": self._probe_env.data_source,
            "num_cases": self._probe_env.num_cases,
            "num_diagnoses": len(self._probe_env.diagnoses),
            "gate3_cache_present": g3_path.is_file(),
            "gate3_status": "LOADED" if g3_path.is_file() else "PENDING GATE 3",
            "active_sessions": len(self._sessions),
        }

    def reset(
        self,
        *,
        session_id: str = "default",
        seed: int | None = None,
        case_id: str | None = None,
        mode: str | None = None,
        include_idq: bool | None = None,
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        env = self._get_or_create(session_id)
        out = env.reset(
            seed=seed,
            case_id=case_id,
            mode=mode,
            include_idq=include_idq,
            max_steps=max_steps,
        )
        return {"session_id": session_id, **out}

    def step(self, *, action: Any, session_id: str = "default") -> dict[str, Any]:
        env = self._sessions.get(session_id)
        if env is None:
            raise KeyError(f"Unknown session_id {session_id!r}; call /reset first.")
        out = env.step(action)
        return {"session_id": session_id, **out}

    def state(self, *, session_id: str = "default") -> dict[str, Any]:
        env = self._sessions.get(session_id)
        if env is None:
            return {
                "session_id": session_id,
                **self._probe_env.state(),
            }
        return {"session_id": session_id, **env.state()}

    def benchmark(self, *, mode: str = "step_dense", seed: int = 42) -> dict[str, Any]:
        if mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {sorted(VALID_MODES)}, got {mode!r}")
        return run_benchmark(
            mode=mode,
            seed=seed,
            data_path=self.data_path,
            gate3_cache_path=self.gate3_cache_path,
        )

    def render_landing_html(self) -> str:
        info = self.health()
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ECG-StepEnv (OpenEnv)</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; max-width: 820px; margin: 2.5rem auto; padding: 0 1.25rem; color: #0f172a; line-height: 1.55; }}
    .banner {{ background: #fef3c7; border: 1px solid #f59e0b; border-radius: 8px; padding: 0.75rem 1rem; font-weight: 600; margin-bottom: 1.5rem; }}
    .card {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 1.25rem; margin-bottom: 1rem; }}
    code {{ background: #e2e8f0; padding: 0.15rem 0.35rem; border-radius: 4px; font-size: 0.92em; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 0.5rem; }}
    th, td {{ text-align: left; padding: 0.45rem 0.6rem; border-bottom: 1px solid #e2e8f0; }}
    .meta {{ color: #475569; font-size: 0.92rem; }}
  </style>
</head>
<body>
  <h1>ECG-StepEnv — Multi-Step Clinical ECG Reasoning RL Environment</h1>
  <div class="banner">Research only, not for clinical use.</div>
  <div class="card">
    <p><strong>Spec:</strong> OpenEnv &nbsp;|&nbsp; <strong>License:</strong> {html.escape(info['license'])} &nbsp;|&nbsp; <strong>Status:</strong> {html.escape(info['status'])}</p>
    <p class="meta">
      Data source: <code>{html.escape(info['data_source'])}</code> &nbsp;|&nbsp;
      Cases: <strong>{info['num_cases']}</strong> &nbsp;|&nbsp;
      Diagnoses: <strong>{info['num_diagnoses']}</strong> &nbsp;|&nbsp;
      Gate 3 cached trajectories: <strong>{html.escape(info['gate3_status'])}</strong>
    </p>
  </div>
  <div class="card">
    <h2>API Endpoints</h2>
    <table>
      <thead><tr><th>Method &amp; Path</th><th>Purpose</th></tr></thead>
      <tbody>
        <tr><td><code>GET /health</code></td><td>Liveness check, license, data source, and Gate 3 cache status</td></tr>
        <tr><td><code>POST /reset</code></td><td>Start a deterministic episode (<code>seed</code>, <code>case_id</code>, <code>mode</code>: <code>chain_hard</code> | <code>step_dense</code>)</td></tr>
        <tr><td><code>POST /step</code></td><td>Submit an action and receive leakage-guarded <code>observation</code>, <code>reward</code>, <code>done</code>, <code>truncated</code>, <code>info</code></td></tr>
        <tr><td><code>GET /state</code></td><td>Inspect current non-leaking session state</td></tr>
        <tr><td><code>GET /benchmark</code></td><td>Evaluate deterministic baselines (<code>random</code>, <code>majority</code>, <code>defer</code>, cached model replay)</td></tr>
      </tbody>
    </table>
  </div>
  <p class="meta">Licensed under <strong>Apache-2.0</strong>. Bundled fixture data is 100% synthetic with zero patient-identifying information.</p>
</body>
</html>
"""


if _HAS_FASTAPI:

    class ResetRequest(BaseModel):
        session_id: str = Field(default="default")
        seed: int | None = Field(default=None)
        case_id: str | None = Field(default=None)
        mode: str | None = Field(default=None)
        include_idq: bool | None = Field(default=None)
        max_steps: int | None = Field(default=None)

    class StepRequest(BaseModel):
        session_id: str = Field(default="default")
        action: Any


def create_app(service: EnvService | None = None) -> Any:
    """Create and configure the FastAPI application."""
    if not _HAS_FASTAPI:
        raise RuntimeError(
            "FastAPI is not installed. Run with `uv run --with fastapi --with uvicorn ...` "
            "or install environments/ecg_stepenv/requirements.txt."
        )

    svc = service or EnvService()

    fastapi_app = FastAPI(
        title="ECG-StepEnv",
        description="OpenEnv RL environment for multi-step ECG reasoning chains. Research only, not for clinical use.",
        version="0.1.0",
        license_info={"name": "Apache-2.0"},
    )
    fastapi_app.state.env_service = svc

    @fastapi_app.get("/", response_class=HTMLResponse)
    def landing_page() -> str:
        return svc.render_landing_html()

    @fastapi_app.get("/health")
    def health() -> dict[str, Any]:
        return svc.health()

    @fastapi_app.post("/reset")
    def reset_episode(req: ResetRequest) -> dict[str, Any]:
        try:
            return svc.reset(
                session_id=req.session_id,
                seed=req.seed,
                case_id=req.case_id,
                mode=req.mode,
                include_idq=req.include_idq,
                max_steps=req.max_steps,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @fastapi_app.post("/step")
    def step_episode(req: StepRequest) -> dict[str, Any]:
        try:
            return svc.step(action=req.action, session_id=req.session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @fastapi_app.get("/state")
    def get_state(session_id: str = Query(default="default")) -> dict[str, Any]:
        return svc.state(session_id=session_id)

    @fastapi_app.get("/benchmark")
    def run_benchmark_endpoint(
        mode: str = Query(default="step_dense"),
        seed: int = Query(default=42),
    ) -> dict[str, Any]:
        try:
            return svc.benchmark(mode=mode, seed=seed)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return fastapi_app


app = create_app() if _HAS_FASTAPI else None
