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
import json
import os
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

# Extension (not a paper claim): swap each model's decoding settings. Passed to
# `medarc-eval bench --sampling-args <JSON>` (verified in medarc_verifiers/cli/main.py @154710b74e:
# build_batch_parser has --sampling-args, applied to every TOML eval via EvalConfigOverrides).
# top_k is moved into extra_body by medarc's sanitize_sampling_args for OpenAI chat -> vLLM.
TEMP_SWAP_LABEL = "Extension — evaluation sensitivity (T=0.0 vs T=1.0 swap)"
TEMP_SWAP_SAMPLING = {
    "gemma-3-4b-it": {"temperature": 0.0, "top_p": 1.0, "top_k": 0},
    "medgemma-4b-it": {"temperature": 1.0, "top_p": 0.95, "top_k": 60},
}
TEMP_SWAP_RUNS_DIR = "runs/evals_tempswap"  # separate from runs/evals: bench resumes from existing artifacts
TEMP_SWAP_PROCESSED_DIR = "runs/processed_tempswap"


def toml_text() -> str:
    out = 'save_results = true\noutput_dir = "runs/evals"\n'
    for e in ENVS:
        out += (f'\n[[eval]]\nenv_id = "{e}"\nnum_examples = -1\nrollouts_per_example = 1\n'
                f'\n[[ablation]]\nenv_id = "{e}"\nname = "shuffle_seed-{{env_args.shuffle_seed}}"\n'
                f'num_examples = -1\nrollouts_per_example = 1\nenv_args = {{ shuffle_answers = true }}\n'
                f'\n[ablation.sweep.env_args]\nshuffle_seed = {SEEDS}\n')
    return out


def eval_cmd(alias: str, port: int, smoke: bool, exe: str = ".venv/bin/medarc-eval",
             sampling_args: dict | None = None, output_dir: str | None = None) -> list[str]:
    """medarc-eval command. Invoke .venv/bin/medarc-eval directly so uv never re-syncs local envs.
    sampling_args -> `--sampling-args <JSON>`; output_dir -> `--output-dir` (bench only)."""
    conn = ["--endpoints-path", "configs/medmarks-endpoints.toml",
            "--api-base-url", f"http://127.0.0.1:{port}/v1", "--api-key-var", "VLLM_API_KEY"]
    base = [exe]
    if smoke:
        return base + ["medqa", "-m", alias, "-n", "25", "--save-results"] + conn  # RUN.md smoke test
    cmd = base + ["bench", "--config", "configs/mini.toml", "--no-auto-install", "--max-concurrent", "64", "-m", alias] + conn
    if sampling_args is not None:
        cmd += ["--sampling-args", json.dumps(sampling_args, sort_keys=True)]
    if output_dir is not None:
        cmd += ["--output-dir", output_dir]
    return cmd


def tempswap_summary(files: list[pathlib.Path], cols: dict[str, str | None],
                     baseline: dict | None) -> dict:
    """Per (model, env) mean accuracy over rollouts at the swapped settings, plus deltas vs the
    baseline summary_medmarks.json when present. Descriptive only: no verdict on the paper claim."""
    import polars as pl
    out: dict = {"label": TEMP_SWAP_LABEL, "sampling_args": TEMP_SWAP_SAMPLING,
                 "parquets": [f.name for f in files], "envs": {}}
    df = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
    missing = [k for k, v in cols.items() if v is None or v not in df.columns]
    if missing:
        out["error"] = f"set {missing} to real column names to aggregate"
        out["columns"] = df.columns
        return out
    g = df.group_by([cols["--model-col"], cols["--env-col"], cols["--variant-col"]]).agg(
        pl.col(cols["--acc-col"]).mean().alias("acc"))
    acc: dict[tuple[str, str], list[float]] = {}
    for m, e, _v, x in g.iter_rows():
        acc.setdefault((str(m), str(e)), []).append(float(x))
    base_envs = (baseline or {}).get("envs") or {}
    for env in ENVS:
        mg = next((v for (m, e), v in acc.items() if e == env and "medgemma" in m.lower()), None)
        g3 = next((v for (m, e), v in acc.items() if e == env and "medgemma" not in m.lower()), None)
        row: dict = {"medgemma_T1.0_rollouts": mg, "gemma3_T0.0_rollouts": g3,
                     "medgemma_T1.0_mean": sum(mg) / len(mg) if mg else None,
                     "gemma3_T0.0_mean": sum(g3) / len(g3) if g3 else None}
        b = base_envs.get(env) or {}
        if row["medgemma_T1.0_mean"] is not None and b.get("medgemma_mean") is not None:
            row["medgemma_delta_vs_baseline"] = row["medgemma_T1.0_mean"] - b["medgemma_mean"]
        if row["gemma3_T0.0_mean"] is not None and b.get("gemma3_mean") is not None:
            row["gemma3_delta_vs_baseline"] = row["gemma3_T0.0_mean"] - b["gemma3_mean"]
        if row["medgemma_T1.0_mean"] is not None and row["gemma3_T0.0_mean"] is not None:
            row["gap_medgemma_minus_gemma3"] = row["medgemma_T1.0_mean"] - row["gemma3_T0.0_mean"]
        out["envs"][env] = row
    return out


def write_tempswap_note(summary: dict, command: str) -> pathlib.Path:
    """logs/note-medmarks-tempswap-<date>.md: an extension note, not a verdict on the paper claim."""
    lines = [f"# Paper 1 (2605.01417): {TEMP_SWAP_LABEL}", "",
             "Scope: extension. This measures how sensitive the reported gap is to decoding settings; "
             "it does not test the paper's claim and assigns no verdict.", "",
             f"- Sampling: {json.dumps(TEMP_SWAP_SAMPLING, sort_keys=True)}",
             f"- Command: {command}", f"- Date: {c.today()}", ""]
    if summary.get("error"):
        lines += [f"Aggregation skipped: {summary['error']}", ""]
    else:
        lines += ["| Env | MedGemma (T=1.0) | Gemma 3 (T=0.0) | Gap | MedGemma delta vs baseline | Gemma 3 delta vs baseline |",
                  "|---|---|---|---|---|---|"]

        def f(x: object) -> str:
            return f"{x:.3f}" if isinstance(x, float) else "n/a"
        for env, r in summary["envs"].items():
            lines.append(f"| {env} | {f(r.get('medgemma_T1.0_mean'))} | {f(r.get('gemma3_T0.0_mean'))} | "
                         f"{f(r.get('gap_medgemma_minus_gemma3'))} | {f(r.get('medgemma_delta_vs_baseline'))} | "
                         f"{f(r.get('gemma3_delta_vs_baseline'))} |")
        lines.append("")
    c.LOGS.mkdir(parents=True, exist_ok=True)
    path = c.LOGS / f"note-medmarks-tempswap-{c.today()}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"extension note written: {path}")
    return path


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


def stop_vllm(srv: subprocess.Popen, timeout_s: int = 15) -> None:
    """Terminate vLLM cleanly, escalating to SIGKILL if init ignores SIGTERM."""
    if srv.poll() is not None:
        return
    srv.terminate()
    try:
        srv.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        srv.kill()
        srv.wait()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="25 questions on medgemma only, no verdict")
    ap.add_argument("--workdir", default=("/tmp/work/medmarks" if os.environ.get("REPRO_RUN_DIR") else str(c.ROOT / "work" / "medmarks")))
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--ready-timeout", type=int, default=1800)
    ap.add_argument("--env-col")
    ap.add_argument("--model-col")
    ap.add_argument("--variant-col")
    ap.add_argument("--acc-col")
    ap.add_argument("--scale-reduction", required=True, help='e.g. "none" or what was reduced')
    ap.add_argument("--temp-swap", action="store_true",
                    help="extension: Gemma 3 at T=0.0/top_p=1.0/top_k=0 and MedGemma at T=1.0/top_p=0.95/top_k=60 "
                         "on medqa, med_mcqa, pubmedqa; writes summary_medmarks_tempswap.json and a note, no verdict")
    a = ap.parse_args()
    if a.temp_swap and a.smoke:
        c.die("--temp-swap and --smoke are exclusive (the swap runs the full 3-benchmark config).")

    c.require_cuda(22)
    c.require_env("HF_TOKEN", "Gemma 3 4B is manual-gated; accept terms first")
    c.LOGS.mkdir(parents=True, exist_ok=True)
    work = pathlib.Path(a.workdir)
    repo = work / "medmarks"
    work.mkdir(parents=True, exist_ok=True)
    if not repo.exists():
        c.run(["git", "clone", REPO, str(repo)], "medmarks_clone")
    c.run(["git", "checkout", SHA], "medmarks_checkout", cwd=repo)
    c.run(["uv", "sync"], "medmarks_uv_sync", cwd=repo)
    c.run(
        ["uv", "pip", "install", "--python", ".venv/bin/python",
         "-e", "environments/medqa", "-e", "environments/med_mcqa", "-e", "environments/pubmedqa"],
        "medmarks_env_install", cwd=repo,
    )
    c.freeze_versions("medmarks")  # vLLM is not pinned by the repo: record it
    (repo / "configs" / "mini.toml").write_text(toml_text())

    medarc_exe = str(repo / ".venv" / "bin" / "medarc-eval")
    aliases = ["medgemma-4b-it"] if a.smoke else list(MODELS)
    for alias in aliases:
        model = MODELS[alias]
        c.LOGS.mkdir(parents=True, exist_ok=True)
        log = open(c.LOGS / f"vllm_{alias}.log", "w")
        srv = subprocess.Popen(["vllm", "serve", model, "--dtype", "bfloat16", "--max-model-len", "4096",
                                "--max-num-seqs", "128", "--port", str(a.port)],
                               stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_ready(a.port, a.ready_timeout, srv)
            env = {"VLLM_API_KEY": "local-key"}
            if a.temp_swap:
                c.run(eval_cmd(alias, a.port, False, exe=medarc_exe, sampling_args=TEMP_SWAP_SAMPLING[alias],
                               output_dir=TEMP_SWAP_RUNS_DIR),
                      f"medmarks_eval_tempswap_{alias}", cwd=repo, env=env)
            else:
                c.run(eval_cmd(alias, a.port, a.smoke, exe=medarc_exe), f"medmarks_eval_{alias}", cwd=repo, env=env)
        finally:
            stop_vllm(srv)
            log.close()

    if a.temp_swap:
        import shutil
        c.run([medarc_exe, "process", "--runs-dir", TEMP_SWAP_RUNS_DIR, "--output-dir", TEMP_SWAP_PROCESSED_DIR],
              "medmarks_process_tempswap", cwd=repo)
        c.RESULTS.mkdir(parents=True, exist_ok=True)
        files = sorted((repo / TEMP_SWAP_PROCESSED_DIR).rglob("*.parquet"))
        if not files:
            c.die(f"no parquet under {repo / TEMP_SWAP_PROCESSED_DIR} after `medarc-eval process`.")
        for idx, f in enumerate(files):
            shutil.copy2(f, c.RESULTS / f"tempswap_{idx}_{f.name}")
        base_path = c.RESULTS / "summary_medmarks.json"
        try:
            baseline = json.loads(base_path.read_text()) if base_path.is_file() else None
        except ValueError:
            baseline = None
        cols = {"--env-col": a.env_col, "--model-col": a.model_col,
                "--variant-col": a.variant_col, "--acc-col": a.acc_col}
        summary = tempswap_summary(files, cols, baseline)
        summary["baseline_summary"] = str(base_path) if baseline else None
        (c.RESULTS / "summary_medmarks_tempswap.json").write_text(json.dumps(summary, indent=2))
        write_tempswap_note(summary, " ".join(sys.argv))
        print("temp-swap extension finished; no verdict is written for an extension run.")
        return

    if a.smoke:
        import shutil
        c.RESULTS.mkdir(parents=True, exist_ok=True)
        jsonl_files = sorted(repo.rglob("results.jsonl"))
        print(f"smoke results.jsonl count={len(jsonl_files)} paths={[str(p.relative_to(repo)) for p in jsonl_files]}")
        if jsonl_files:
            first_line = jsonl_files[0].read_text(encoding="utf-8", errors="replace").splitlines()[:1]
            if first_line:
                try:
                    rec = json.loads(first_line[0])
                    print("smoke results.jsonl row0 keys:", sorted(rec.keys()) if isinstance(rec, dict) else type(rec).__name__)
                except Exception:
                    pass
        runs_candidates = [p for p in [repo / "runs" / "evals", repo / "outputs" / "evals",
                                       repo / "environments" / "medqa" / "outputs" / "evals"] if p.is_dir()]
        if not runs_candidates and jsonl_files:
            runs_candidates = [jsonl_files[0].parent]
        for cand in runs_candidates:
            try:
                c.run([medarc_exe, "process", "--runs-dir", str(cand)],
                      "medmarks_smoke_process", cwd=repo)
                break
            except SystemExit:
                print(f"smoke: `medarc-eval process --runs-dir {cand}` failed; see logs/medmarks_smoke_process.log", file=sys.stderr)
            except Exception as exc:  # noqa: BLE001
                print(f"smoke: `medarc-eval process` raised {exc!r}", file=sys.stderr)
        try:
            import polars as pl
            parquets = sorted(set(repo.rglob("*.parquet")))
            print(f"smoke parquet count={len(parquets)}")
            for f in parquets:
                df = pl.read_parquet(f)
                print(f"parquet: {f}\n  columns: {df.columns}\n  rows: {df.height}")
                shutil.copy2(f, c.RESULTS / f.name)
            for idx, jf in enumerate(jsonl_files[:3]):
                shutil.copy2(jf, c.RESULTS / f"smoke_{idx}_{jf.name}")
        except Exception as exc:  # noqa: BLE001
            print(f"smoke: parquet inspection failed: {exc!r}", file=sys.stderr)
        print("smoke finished; no verdict is written for a smoke run.")
        return

    c.run([medarc_exe, "process", "--runs-dir", "runs/evals"], "medmarks_process", cwd=repo)
    import json
    import shutil
    import polars as pl
    c.RESULTS.mkdir(parents=True, exist_ok=True)
    files = sorted((repo / "runs").rglob("*.parquet"))
    if not files:
        c.die(f"no parquet under {repo / 'runs'} after `medarc-eval process`.")
    for idx, f in enumerate(files):
        shutil.copy2(f, c.RESULTS / f"{idx}_{f.name}")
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

    summary_data: dict[str, dict] = {}
    parts, falsified, verified = [], False, True
    for env, (pm, pg) in PAPER.items():
        mg = next((v for (m, e), v in acc.items() if e == env and "medgemma" in m.lower()), None)
        g3 = next((v for (m, e), v in acc.items() if e == env and "medgemma" not in m.lower()), None)
        means = rollout_means(mg, g3)
        if means is None:
            (c.RESULTS / "summary_medmarks.json").write_text(
                json.dumps({"error": f"incomplete rollouts for {env}", "acc": {f"{m}|{e}": v for (m, e), v in acc.items()}}, indent=2))
            c.write_verdict("medmarks", 1, "2605.01417", "see CLAIMS.md", f"need exactly 3 rollouts per model for {env}",
                            "inconclusive", a.scale_reduction, " ".join(sys.argv),
                            f"Counts differ from the paper's 3 rollouts per model (extra parquets from a smoke or ablation run also trigger this; clear runs/ first). Found: {acc}")
            return
        mg_mean, g3_mean = means
        gap = mg_mean - g3_mean
        separated = min(mg) > max(g3)  # our definition of 'rollouts not overlapping'
        summary_data[env] = {
            "medgemma_mean": mg_mean, "gemma3_mean": g3_mean,
            "medgemma_rollouts": mg, "gemma3_rollouts": g3,
            "gap": gap, "separated": separated,
            "paper_medgemma": pm, "paper_gemma3": pg,
        }
        parts.append(f"{env}: MedGemma {mg_mean:.3f} vs Gemma3 {g3_mean:.3f} (paper {pm} vs {pg}), gap {gap:.3f}, separated={separated}")
        if not separated or (env == "medqa" and gap < MEDQA_GAP_MIN):
            falsified = True
        if abs(mg_mean - pm) > MEAN_TOL or abs(g3_mean - pg) > MEAN_TOL:
            verified = False
    verdict = "falsified" if falsified else ("verified" if verified else "inconclusive")
    (c.RESULTS / "summary_medmarks.json").write_text(
        json.dumps({"verdict": verdict, "envs": summary_data}, indent=2))
    c.write_verdict("medmarks", 1, "2605.01417",
                    "MedQA 0.65/0.52, MedMCQA 0.55/0.46, PubMedQA 0.73/0.64 (MedGemma/Gemma3), Fig. 19 p.36",
                    "; ".join(parts), verdict, a.scale_reduction, " ".join(sys.argv),
                    "Rollouts = base order + shuffle seeds 1618 and 9331. Split sizes unverified until this run.")


if __name__ == "__main__":
    main()
