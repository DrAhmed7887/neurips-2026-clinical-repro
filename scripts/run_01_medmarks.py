"""Paper 1: Medmarks (arXiv 2605.01417), MedGemma 4B vs Gemma 3 4B. Start to finish.

NOT RUN. Source: 01-medmarks/PLAN-medmarks.md and the notebook skeleton.
Needs: CUDA GPU (L4 24 GB), HF_TOKEN with google/gemma-3-4b-it (manual approval)
and google/medgemma-4b-it terms accepted, git, uv, vllm.

Result-parquet column names are UNVERIFIED (PLAN risk: "column names unverified
until first run"), so they are passed as flags. If they are missing the script
prints the real columns and stops.
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import time
import urllib.request

import _common as c

SHA = "154710b74e"  # PLAN: commit 154710b74e, tag v0.1.0
REPO = "https://github.com/MedARC-AI/medmarks.git"
ENVS = ["medqa", "med_mcqa", "pubmedqa"]  # PLAN risk: env id is med_mcqa
SEEDS = [1618, 9331]  # PLAN: copied from the repo's configs/medmarks-verified.toml
MODELS = {"gemma-3-4b-it": "google/gemma-3-4b-it", "medgemma-4b-it": "google/medgemma-4b-it"}
PAPER = {"medqa": (0.65, 0.52), "med_mcqa": (0.55, 0.46), "pubmedqa": (0.73, 0.64)}  # (MedGemma, Gemma 3), Fig. 19 p.36
MEDQA_GAP_MIN = 0.05  # PLAN falsification / success: MedQA gap ~0.05
MEAN_TOL = 0.03  # PLAN success: means within ~0.03 of quoted values


def toml_text() -> str:
    out = 'save_results = true\noutput_dir = "runs/evals"\n'
    for e in ENVS:
        out += (f'\n[[eval]]\nenv_id = "{e}"\nnum_examples = -1\nrollouts_per_example = 1\n'
                f'\n[[ablation]]\nenv_id = "{e}"\nname = "shuffle_seed-{{env_args.shuffle_seed}}"\n'
                f'num_examples = -1\nrollouts_per_example = 1\nenv_args = {{ shuffle_answers = true }}\n'
                f'\n[ablation.sweep.env_args]\nshuffle_seed = {SEEDS}\n')
    return out


def eval_cmd(alias: str, port: int, smoke: bool) -> list[str]:
    """medarc-eval command. Smoke and full runs share the endpoint, port and key flags."""
    conn = ["--endpoints-path", "configs/medmarks-endpoints.toml",
            "--api-base-url", f"http://127.0.0.1:{port}/v1", "--api-key-var", "VLLM_API_KEY"]
    base = ["uv", "run", "medarc-eval"]
    if smoke:
        return base + ["medqa", "-m", alias, "-n", "25"] + conn  # RUN.md smoke test
    return base + ["bench", "--config", "configs/mini.toml", "-m", alias] + conn


def rollout_means(mg: list[float] | None, g3: list[float] | None) -> tuple[float, float] | None:
    """Mean accuracy per model, or None unless there are exactly 3 rollouts each.
    Extra parquets (smoke run, ablation leftovers) must not inflate the mean."""
    if mg is None or g3 is None or len(mg) != 3 or len(g3) != 3:
        return None
    return sum(mg) / 3, sum(g3) / 3


def wait_ready(port: int, timeout_s: int, srv: subprocess.Popen | None = None) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if srv is not None and srv.poll() is not None:
            c.die(f"vLLM server exited early (code {srv.returncode}); see logs/vllm_*.log")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5)
            return
        except Exception:
            time.sleep(5)
    c.die(f"vLLM server on port {port} not ready after {timeout_s}s; see logs/vllm_*.log")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="25 questions on medgemma only, no verdict")
    ap.add_argument("--workdir", default=str(c.ROOT / "work" / "medmarks"))
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--ready-timeout", type=int, default=900)
    ap.add_argument("--env-col")
    ap.add_argument("--model-col")
    ap.add_argument("--variant-col")
    ap.add_argument("--acc-col")
    ap.add_argument("--scale-reduction", required=True, help='e.g. "none" or what was reduced')
    a = ap.parse_args()

    c.require_cuda(22)
    c.require_env("HF_TOKEN", "Gemma 3 4B is manual-gated; accept terms first")
    work = pathlib.Path(a.workdir)
    repo = work / "medmarks"
    work.mkdir(parents=True, exist_ok=True)
    if not repo.exists():
        c.run(["git", "clone", REPO, str(repo)], "medmarks_clone")
    c.run(["git", "checkout", SHA], "medmarks_checkout", cwd=repo)
    c.run(["uv", "sync"], "medmarks_uv_sync", cwd=repo)
    c.freeze_versions("medmarks")  # vLLM is not pinned by the repo: record it
    (repo / "configs" / "mini.toml").write_text(toml_text())

    aliases = ["medgemma-4b-it"] if a.smoke else list(MODELS)
    for alias in aliases:
        model = MODELS[alias]
        c.LOGS.mkdir(exist_ok=True)
        log = open(c.LOGS / f"vllm_{alias}.log", "w")
        srv = subprocess.Popen(["vllm", "serve", model, "--dtype", "bfloat16", "--max-model-len", "4096",
                                "--max-num-seqs", "128", "--port", str(a.port)],
                               stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_ready(a.port, a.ready_timeout, srv)
            env = {"VLLM_API_KEY": "local-key"}
            c.run(eval_cmd(alias, a.port, a.smoke), f"medmarks_eval_{alias}", cwd=repo, env=env)
        finally:
            srv.terminate()
            srv.wait()
            log.close()

    if a.smoke:
        print("smoke finished; no verdict is written for a smoke run.")
        return

    c.run(["uv", "run", "medarc-eval", "process", "--runs-dir", "runs/evals"], "medmarks_process", cwd=repo)
    import polars as pl
    files = sorted((repo / "runs").rglob("*.parquet"))
    if not files:
        c.die(f"no parquet under {repo / 'runs'} after `medarc-eval process`.")
    df = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
    cols = {"--env-col": a.env_col, "--model-col": a.model_col,
            "--variant-col": a.variant_col, "--acc-col": a.acc_col}
    missing = [k for k, v in cols.items() if v is None or v not in df.columns]
    if missing:
        c.die(f"set {missing} to real column names. Columns found: {df.columns}")
    g = (df.group_by([a.model_col, a.env_col, a.variant_col]).agg(pl.col(a.acc_col).mean().alias("acc")))
    acc: dict[tuple[str, str], list[float]] = {}
    for m, e, _v, x in g.iter_rows():
        acc.setdefault((str(m), str(e)), []).append(float(x))

    parts, falsified, verified = [], False, True
    for env, (pm, pg) in PAPER.items():
        mg = next((v for (m, e), v in acc.items() if e == env and "medgemma" in m.lower()), None)
        g3 = next((v for (m, e), v in acc.items() if e == env and "medgemma" not in m.lower()), None)
        means = rollout_means(mg, g3)
        if means is None:
            c.write_verdict("medmarks", 1, "2605.01417", "see CLAIMS.md", f"need exactly 3 rollouts per model for {env}",
                            "inconclusive", a.scale_reduction, " ".join(sys.argv),
                            f"Counts differ from the paper's 3 rollouts per model (extra parquets from a smoke or ablation run also trigger this; clear runs/ first). Found: {acc}")
            return
        mg_mean, g3_mean = means
        gap = mg_mean - g3_mean
        separated = min(mg) > max(g3)  # our definition of 'rollouts not overlapping'
        parts.append(f"{env}: MedGemma {mg_mean:.3f} vs Gemma3 {g3_mean:.3f} (paper {pm} vs {pg}), gap {gap:.3f}, separated={separated}")
        if not separated or (env == "medqa" and gap < MEDQA_GAP_MIN):
            falsified = True
        if abs(mg_mean - pm) > MEAN_TOL or abs(g3_mean - pg) > MEAN_TOL:
            verified = False
    verdict = "falsified" if falsified else ("verified" if verified else "inconclusive")
    c.write_verdict("medmarks", 1, "2605.01417",
                    "MedQA 0.65/0.52, MedMCQA 0.55/0.46, PubMedQA 0.73/0.64 (MedGemma/Gemma3), Fig. 19 p.36",
                    "; ".join(parts), verdict, a.scale_reduction, " ".join(sys.argv),
                    "Rollouts = base order + shuffle seeds 1618 and 9331. Split sizes unverified until this run.")


if __name__ == "__main__":
    main()
