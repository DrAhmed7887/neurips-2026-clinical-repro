#!/usr/bin/env python3
"""Stage self-contained $0 Hugging Face Space bundles and optionally deploy them.

Safety & cost guardrails:
- Defaults to ``--dry-run`` (builds and safety-scans staging bundles; makes zero network calls).
- Requires explicit ``--deploy`` to upload to Hugging Face Hub.
- Enforces ``$0`` ``cpu-basic`` (native Gradio/Docker) or ``static`` hardware ONLY; refuses any GPU/paid tier.
- ``--sdk-mode static`` (default) republishes every Space as a static bundle (generated index.html +
  space_state.json, runnable artifacts still staged for Files); ``--sdk-mode native`` keeps gradio/docker.
- Never includes ``05-er-reason``, ``SEALED_*``, ``clean_traces.jsonl``, or unredacted logs.
- Fail-closed scan across every staged text file using ``tools.sanitize_trace.find_violations``
  plus strict checks for raw home paths and institution deny-terms.
"""
from __future__ import annotations

import argparse
import html as _html
import importlib.util
import json
import pathlib
import re
import shutil
import sys
from typing import Any, Dict, List, Optional, Sequence

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools import sanitize_trace as st  # noqa: E402

ALLOWED_HARDWARE = {"cpu-basic", "static"}
SDK_MODES = ("static", "native")
FORBIDDEN_NAMES = ("SEALED_", "clean_traces.jsonl", "05-er-reason", "privacy-private")
FORBIDDEN_TERMS = ("/users/", "/home/", "rw" + "th", "aac" + "hen", "05-er-reason")
TEXT_SUFFIXES = {".py", ".md", ".json", ".html", ".log", ".txt"}

PUBLIC_SPACES: List[Dict[str, Any]] = [
    {
        "slug": "01-medmarks",
        "space_name": "repro-medmarks-medgemma-vs-gemma3",
        "sdk": "gradio",
        "hardware": "cpu-basic",
        "include_audio": False,
    },
    {
        "slug": "02-mindguard",
        "space_name": "repro-mindguard-8b-safety-classifier",
        "sdk": "gradio",
        "hardware": "cpu-basic",
        "include_audio": False,
    },
    {
        "slug": "03-ecg-reasoning",
        "space_name": "repro-ecg-reasoning-benchmark",
        "sdk": "gradio",
        "hardware": "cpu-basic",
        "include_audio": True,
    },
    {
        "slug": "03-ecg-explainer-static",
        "space_name": "repro-ecg-reasoning-explainer",
        "sdk": "static",
        "hardware": "static",
        "include_audio": True,
    },
    {
        "slug": "04-reg-uncertainty",
        "space_name": "repro-registration-uncertainty-equivariance",
        "sdk": "gradio",
        "hardware": "cpu-basic",
        "include_audio": False,
    },
    {
        "slug": "ecg-stepenv-openenv",
        "space_name": "ecg-stepenv-openenv",
        "sdk": "docker",
        "hardware": "cpu-basic",
        "source_dir": "environments/ecg_stepenv",
        "include_audio": False,
    },
]

AUDIO_ASSETS = (
    "assets/audio/ecg_explainer_45s_v4.mp3",
    "assets/audio/portfolio_intro_30s.mp3",
)


CLINICAL_BANNER = "Research only, not for clinical use."
STATIC_RUN_FILES = {
    "01-medmarks": ("scripts/run_01_medmarks.py", "modal_runners/run_01_medmarks_modal.py"),
    "02-mindguard": ("scripts/run_02_mindguard.py", "modal_runners/run_02_mindguard_modal.py"),
    "03-ecg-reasoning": ("scripts/run_03_ecg_reasoning.py", "modal_runners/run_03_ecg_sharded_modal.py"),
    "04-reg-uncertainty": ("scripts/run_04_reg_uncertainty.py", "modal_runners/run_04_reg_uncertainty_modal.py"),
}
STEPENV_BASELINES = [
    {"agent": "Qwen3-VL-8B (cached replay)", "completion_soft": 0.5575},
    {"agent": "ECG-R1-8B-RL (cached replay)", "completion_soft": 0.5043},
    {"agent": "random_agent", "completion_soft": 0.2946},
]


def _rewrite_frontmatter(readme: pathlib.Path, *, drop_keys: Sequence[str]) -> None:
    """Switch ``sdk:`` to static and strip the given frontmatter keys; keep the body untouched."""
    text = readme.read_text(encoding="utf-8")
    m = re.match(r"^---\n(.*?)\n---\n", text, flags=re.S)
    if not m:
        raise ValueError(f"README without YAML frontmatter: {readme}")
    lines = []
    for line in m.group(1).splitlines():
        key = line.split(":", 1)[0].strip()
        if key in drop_keys:
            continue
        if key == "sdk":
            line = "sdk: static"
        lines.append(line)
    readme.write_text("---\n" + "\n".join(lines) + "\n---\n" + text[m.end():], encoding="utf-8")


def _json_for_script(obj: Any) -> str:
    """JSON safe to embed inside a <script> tag."""
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/").replace("<!--", "<\\!--")


def _load_app_module(root: pathlib.Path, slug: str) -> Any:
    app = root / "spaces" / slug / "app.py"
    spacesdir = str(root / "spaces")
    if spacesdir not in sys.path:
        sys.path.insert(0, spacesdir)
    spec = importlib.util.spec_from_file_location(f"_static_pub_{slug.replace('-', '_')}", app)
    if not (spec and spec.loader):
        raise FileNotFoundError(f"cannot load {app}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_json(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


_STATIC_CSS = """
:root{--bg:#0f1420;--card:#171e2e;--ink:#e8ecf4;--mute:#9aa7bf;--acc:#5b8cff;--ok:#38c172;--bad:#ef5b5b;--warn:#f0b429}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;background:var(--bg);color:var(--ink)}
header,main{max-width:1000px;margin:0 auto;padding:14px 16px}
.banner{background:#3a2a10;border:1px solid var(--warn);color:#ffd98a;padding:8px 12px;border-radius:8px;font-weight:600}
h1{font-size:1.35rem;margin:.6em 0 .2em}h2{font-size:1.1rem}a{color:var(--acc)}
nav{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0}
nav button{background:var(--card);color:var(--ink);border:1px solid #2b3550;border-radius:8px;padding:8px 12px;cursor:pointer}
nav button[aria-selected=true]{background:var(--acc);border-color:var(--acc);color:#fff}
section.tab{display:none}section.tab.on{display:block}
table{width:100%;border-collapse:collapse;margin:8px 0;background:var(--card);border-radius:8px;overflow:hidden}
th,td{padding:6px 10px;text-align:left;border-bottom:1px solid #263049;vertical-align:top;font-size:.9rem}
th{color:var(--mute);font-weight:600}
.pill{display:inline-block;padding:2px 10px;border-radius:99px;font-weight:700;font-size:.85rem}
.verified,.within{background:#123d27;color:var(--ok)}.falsified,.outside{background:#451a1a;color:var(--bad)}
.inconclusive,.notrun{background:#3a3412;color:var(--warn)}
pre{background:#0a0e17;border:1px solid #263049;border-radius:8px;padding:10px;overflow:auto;max-height:420px;font-size:.8rem;white-space:pre-wrap}
input[type=range]{width:100%}.card{background:var(--card);border-radius:10px;padding:12px;margin:10px 0}
button.act{background:var(--acc);color:#fff;border:0;border-radius:8px;padding:8px 14px;cursor:pointer;margin:3px}
button.opt{display:block;width:100%;text-align:left;background:#0a0e17;color:var(--ink);border:1px solid #2b3550;border-radius:8px;padding:8px;margin:4px 0;cursor:pointer}
button.opt[aria-pressed=true]{border-color:var(--acc);background:#1a2650}
.muted{color:var(--mute)}audio{width:100%}
@media(max-width:600px){th,td{font-size:.8rem;padding:5px 6px}}
"""

_SPACE_JS = r"""
const S=JSON.parse(document.getElementById('state').textContent);
const $=(i)=>document.getElementById(i);
const esc=(t)=>String(t).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const fmt=(v)=>v==null?'NOT RUN':(Math.abs(v)>=100?v.toFixed(1):(+v.toPrecision(4)).toString());
document.querySelectorAll('nav button').forEach(b=>b.addEventListener('click',()=>{
  document.querySelectorAll('nav button').forEach(x=>x.setAttribute('aria-selected',x===b));
  document.querySelectorAll('section.tab').forEach(t=>t.classList.toggle('on',t.id===b.dataset.t));}));
$('claims').innerHTML=S.claims.map(c=>`<tr><td>${esc(c.metric)}</td><td>${esc(c.paper)}</td><td>${esc(c.measured)}</td></tr>`).join('');
$('compare').innerHTML=S.comparison.map(c=>`<tr><td>${esc(c.metric)}</td><td>${esc(c.target)}</td><td>${esc(c.baseline)}</td><td>${esc(c.measured)}</td></tr>`).join('');
const band=$('band');
function renderTol(){
  const f=+band.value; $('bandv').textContent=f.toFixed(2);
  $('tol').innerHTML=S.tolerances.map(t=>{
    const b=f*(t.band_max/20), lo=t.published-b, hi=t.published+b, m=t.measured;
    const st=m==null?'notrun':(m>=lo&&m<=hi?'within':'outside');
    return `<tr><td>${esc(t.label)}</td><td>${esc(t.display)}</td><td>[${fmt(lo)}, ${fmt(hi)}]</td><td>${fmt(m)}</td><td><span class="pill ${st}">${st==='notrun'?'NOT RUN':st}</span></td></tr>`;}).join('');
}
band.addEventListener('input',renderTol);renderTol();
$('log').textContent=S.log;
"""

_SPACE_TEMPLATE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title>
<style>__CSS__</style></head><body>
<header><div class="banner">__BANNER__</div><h1>__TITLE__</h1>
<div class="muted">Paper <a href="__PAPER_URL__">arXiv __ARXIV__</a> · verdict <span class="pill __VCLS__">__VERDICT__</span></div></header>
<main><nav role="tablist">
<button data-t="t1" aria-selected="true">Verdict &amp; Claims</button>
<button data-t="t2" aria-selected="false">Tolerance Explorer</button>
<button data-t="t3" aria-selected="false">Reproducibility</button>
<button data-t="t4" aria-selected="false">Sanitized Logs</button></nav>
<section class="tab on" id="t1"><div class="card"><b>Headline claim.</b> __HEADLINE__</div>
<p class="muted">__VREASON__</p>
<h2>Published vs measured claims</h2>
<table><thead><tr><th>Metric</th><th>Paper's published claim</th><th>Our measured result</th></tr></thead><tbody id="claims"></tbody></table>
<h2>Side by side</h2>
<table><thead><tr><th>Metric</th><th>__THEAD__</th><th>__BHEAD__</th><th>Measured</th></tr></thead><tbody id="compare"></tbody></table>
__EXTRA__</section>
<section class="tab" id="t2"><div class="card"><b>Tolerance band</b> ± <span id="bandv"></span> (fraction of each metric's max band)
<input type="range" id="band" min="0" max="20" step="0.05" value="__BAND__"></div>
<p class="muted">A metric is <i>within</i> when our measured value lies in [published − band, published + band]. Only published numbers and our measured values are used.</p>
<table><thead><tr><th>Metric</th><th>Published</th><th>Window</th><th>Measured</th><th>Status</th></tr></thead><tbody id="tol"></tbody></table></section>
<section class="tab" id="t3"><h2>Reproducibility contract</h2>
<ul><li>Run script: <code>__SCRIPT__</code></li><li>Modal runner (plan only): <code>python3 -m __MODAL_MOD__ --dry-run</code></li>
<li>Environment: <code>__ENVFILE__</code></li>
<li>Artifacts: <a href="./app.py">app.py</a> · <a href="./results/__SLUG__/metrics.json">results/__SLUG__/metrics.json</a> · <a href="./logs/__SLUG__/verdict.json">logs/__SLUG__/verdict.json</a></li></ul>
<pre>__RUNCMD__</pre></section>
<section class="tab" id="t4"><div class="banner">__BANNER__</div><pre id="log"></pre></section>
<p class="muted">__BANNER__</p></main>
<script type="application/json" id="state">__STATE__</script><script>__JS__</script></body></html>
"""

_AUDIO_BLOCK = """<h2>Audio explainer</h2><audio controls preload="none" src="__SRC__"></audio>"""


def _fill(template: str, mapping: Dict[str, str]) -> str:
    for key, value in mapping.items():
        template = template.replace(f"__{key}__", value)
    return template


def _build_space_state(root: pathlib.Path, slug: str) -> Dict[str, Any]:
    module = _load_app_module(root, slug)
    paper = module.PAPER
    metrics = _read_json(root / f"results/{slug}/metrics.json") or {}
    verdict = _read_json(root / f"logs/{slug}/verdict.json") or {}
    log_path = root / f"logs/{slug}/run.log"
    log_text = log_path.read_text(encoding="utf-8", errors="replace")[:200_000] if log_path.is_file() else ""

    def num(key: Optional[str]) -> Optional[float]:
        v = metrics.get(key) if key else None
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    def show(v: Optional[float]) -> str:
        return "NOT RUN" if v is None else f"{v:.4g}"

    claims = []
    for row in paper["claims"]:
        if row.get("measured_key"):
            measured = show(num(row["measured_key"]))
        elif row.get("measured_pair"):
            pair = [show(num(k)) for k in row["measured_pair"]]
            measured = " vs ".join(pair)
        else:
            measured = "NOT RUN"
        claims.append({"metric": row["metric"], "paper": row["paper"], "measured": measured})

    comparison = []
    for row in paper["comparison"]["rows"]:
        tk, bk = row.get("target_key"), row.get("baseline_key")
        measured = (f"{show(num(tk))} vs {show(num(bk))}" if tk or bk else "n/a")
        comparison.append({"metric": row["metric"], "target": row["target"],
                           "baseline": row["baseline"], "measured": measured})

    tolerances = [dict(t, measured=num(t["key"])) for t in paper["tolerances"]]
    return {
        "slug": slug,
        "title": paper["title"],
        "arxiv": paper["arxiv"],
        "paper_url": paper["paper_url"],
        "headline": paper["headline_claim"],
        "target_header": paper["comparison"].get("target_header") or f"{paper['target_model']} (paper)",
        "baseline_header": paper["comparison"].get("baseline_header") or f"{paper['baseline_model']} (paper)",
        "verdict": verdict.get("verdict", "NOT RUN"),
        "verdict_reason": verdict.get("reason", ""),
        "metrics_present": bool(metrics),
        "claims": claims,
        "comparison": comparison,
        "tolerances": tolerances,
        "run": paper["run"],
        "log": log_text,
        "disclaimer": CLINICAL_BANNER,
    }


def _ecg_extra_html(root: pathlib.Path, state: Dict[str, Any]) -> str:
    """Qwen3-VL vs ECG-R1, autonomous C3-E1, blank-ECG C3-E2, 17-dx table, audio player."""
    metrics = _read_json(root / "results/03-ecg-reasoning/metrics.json") or {}
    wf = _read_json(root / "results/03-ecg-reasoning/workflow_summary.json") or {}

    def f(key: str, nd: int = 2) -> str:
        v = metrics.get(key)
        return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "NOT RUN"

    e = _html.escape
    parts = ["<h2>Qwen3-VL-8B vs ECG-R1-8B-RL (3,084 PTB-XL cases)</h2><table><thead><tr><th>Metric</th><th>Qwen3-VL-8B</th><th>ECG-R1-8B-RL</th></tr></thead><tbody>"]
    for label, a, b in (("Completion (Hard) %", "completion_hard", "ecgr1_completion_hard"),
                        ("Depth (0-4)", "depth", "ecgr1_depth"),
                        ("IDA %", "ida", "ecgr1_ida"),
                        ("GT-RDA %", "gt_rda", "ecgr1_gt_rda"),
                        ("Self-RDA %", "self_rda", "ecgr1_self_rda")):
        parts.append(f"<tr><td>{e(label)}</td><td>{f(a)}</td><td>{f(b)}</td></tr>")
    parts.append("</tbody></table><p class='muted'>ECG-R1 carries a flagged PTB-XL training-exposure caveat.</p>")
    own = metrics.get("autonomous_own_chain_decision")
    tf = metrics.get("gt_rda")
    own_diff = (f"{own - tf:+.2f} pp" if isinstance(own, (int, float)) and isinstance(tf, (int, float))
                else "NOT RUN")
    parts.append("<h2>Autonomous C3-E1 (3,084 cases)</h2><table><tbody>"
                 f"<tr><td>Final decision on own chain % (upstream GT_RDA column)</td><td>{f('autonomous_own_chain_decision')}"
                 f" vs {f('gt_rda')} teacher-forced ({own_diff})</td></tr>"
                 f"<tr><td>Completion (Hard) %</td><td>{f('autonomous_completion_hard')} (near-invariant by construction)</td></tr>"
                 f"<tr><td>Depth (loop-pooled)</td><td>{f('autonomous_depth', 3)}</td></tr>"
                 f"<tr><td>Self-RDA %</td><td>{f('autonomous_self_rda')}</td></tr></tbody></table>"
                 "<p class='muted'>In autonomous mode the upstream GT_RDA column holds the final decision "
                 "on the model's own chain (the column name assumes teacher forcing).</p>")
    loc = ((((wf.get("gate3") or {}).get("c3_e2_blank_ecg") or {}).get("ida_localization") or {})
           .get("diagnoses_with_hits") or {})
    loc_txt = ", ".join(f"{k.replace('_', ' ')} {v.get('correct')}/{v.get('total')}" for k, v in loc.items())
    parts.append("<h2>Blank-ECG C3-E2 (340 Stage 1 cases)</h2><table><tbody>"
                 f"<tr><td>IDA %</td><td>{f('blank_ecg_ida')} vs 53.53 on the real ECG"
                 + (f" (only in {e(loc_txt)})" if loc_txt else "") + "</td></tr>"
                 f"<tr><td>GT-RDA %</td><td>{f('blank_ecg_gt_rda')}</td></tr>"
                 f"<tr><td>Step 1 accuracy % (per case)</td><td>{f('blank_ecg_step1')}</td></tr>"
                 f"<tr><td>Depth (loop-pooled)</td><td>{f('blank_ecg_depth', 3)}</td></tr></tbody></table>")
    rows = wf.get("dx_breakdown") or []
    if rows:
        parts.append("<h2>17-diagnosis breakdown</h2><table><thead><tr><th>Diagnosis</th><th>n</th>"
                     "<th>Qwen3-VL Depth</th><th>ECG-R1 Depth</th><th>Qwen3-VL IDA %</th><th>ECG-R1 IDA %</th></tr></thead><tbody>")
        for r in rows:
            q, g = r.get("qwen3vl", {}), r.get("ecgr1", {})
            parts.append(f"<tr><td>{e(str(r.get('diagnosis', '')))}</td><td>{r.get('n_cases', '')}</td>"
                         f"<td>{q.get('depth', 0):.2f}</td><td>{g.get('depth', 0):.2f}</td>"
                         f"<td>{q.get('ida', 0):.1f}</td><td>{g.get('ida', 0):.1f}</td></tr>")
        parts.append("</tbody></table>")
    audio = next((a for a in AUDIO_ASSETS if (root / a).is_file()), None)
    if audio:
        parts.append(_AUDIO_BLOCK.replace("__SRC__", "./" + audio))
    return "".join(parts)


def _write_space_static_files(spec: Dict[str, Any], root: pathlib.Path, bundle_dir: pathlib.Path) -> List[str]:
    slug = spec["slug"]
    state = _build_space_state(root, slug)
    script, modal = STATIC_RUN_FILES[slug]
    run = state["run"]
    verdict = str(state["verdict"])
    vcls = verdict if verdict in ("verified", "falsified", "inconclusive") else "notrun"
    tol0 = state["tolerances"][0]
    mapping = {
        "CSS": _STATIC_CSS, "JS": _SPACE_JS,
        "TITLE": _html.escape(state["title"]), "BANNER": CLINICAL_BANNER,
        "PAPER_URL": _html.escape(state["paper_url"]), "ARXIV": _html.escape(state["arxiv"]),
        "VERDICT": _html.escape(verdict.upper()), "VCLS": vcls,
        "HEADLINE": _html.escape(state["headline"]), "VREASON": _html.escape(state["verdict_reason"]),
        "THEAD": _html.escape(state["target_header"]), "BHEAD": _html.escape(state["baseline_header"]),
        "BAND": str(tol0.get("band_default", 1)),
        "SCRIPT": script, "MODAL_MOD": modal[:-3].replace("/", "."),
        "ENVFILE": _html.escape(str(run.get("env_file", "n/a"))), "SLUG": slug,
        "RUNCMD": _html.escape("\n".join(str(run.get(k, "")) for k in ("script", "modal") if run.get(k))),
        "EXTRA": _ecg_extra_html(root, state) if slug == "03-ecg-reasoning" else "",
    }
    # Large substitutions last so their content is never re-scanned for tokens.
    page = _fill(_SPACE_TEMPLATE, {k: v for k, v in mapping.items() if k not in ("CSS", "JS", "EXTRA")})
    state_json = _json_for_script({k: state[k] for k in (
        "claims", "comparison", "tolerances", "log")})
    page = page.replace("__EXTRA__", mapping["EXTRA"]).replace("__STATE__", state_json)
    page = page.replace("__CSS__", mapping["CSS"]).replace("__JS__", mapping["JS"])
    (bundle_dir / "index.html").write_text(page, encoding="utf-8")
    (bundle_dir / "space_state.json").write_text(json.dumps(
        {k: v for k, v in state.items() if k != "log"}, indent=2, ensure_ascii=False), encoding="utf-8")
    return ["index.html", "space_state.json"]


_STEPENV_JS = r"""
const F=JSON.parse(document.getElementById('fixture').textContent);
const $=(i)=>document.getElementById(i);
const esc=(t)=>String(t).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
let ep=null; // ground truth stays in this closure; it is never rendered before done
function flat(c){const o=[];(c.reasoning||[]).forEach(l=>l.steps.forEach(s=>o.push(s)));return o;}
function reset(){
  const c=F.cases[Math.floor(Math.random()*F.cases.length)];
  ep={c,steps:flat(c),i:0,picked:null,hist:[],reward:0,done:false};render();}
function step(){
  if(!ep||ep.done||ep.picked==null)return;
  const s=ep.steps[ep.i],opt=s.options[ep.picked],ok=opt===s.ground_truth;
  ep.hist.push({q:s.question,a:opt,ok});ep.reward+=ok?1/ep.steps.length:0;ep.i++;ep.picked=null;
  ep.done=ep.i>=ep.steps.length;render();}
function render(){
  const o=$('ep');
  if(!ep){o.innerHTML='<p class="muted">Press <b>Reset</b> to draw a synthetic case.</p>';return;}
  let h=`<p><b>Case</b> ${esc(ep.c.case_id)} · step ${Math.min(ep.i+1,ep.steps.length)}/${ep.steps.length} · reward ${ep.reward.toFixed(3)}</p><p class="muted">${esc(ep.c.ecg_summary)}</p>`;
  if(!ep.done){const s=ep.steps[ep.i];h+=`<p><b>${esc(s.question)}</b></p>`+s.options.map((t,k)=>`<button class="opt" aria-pressed="${ep.picked===k}" data-k="${k}">${'ABCDEFGH'[k]}. ${esc(t)}</button>`).join('');}
  else{const n=ep.hist.filter(x=>x.ok).length;h+=`<div class="card"><b>Episode done.</b> Correct ${n}/${ep.hist.length} · diagnosis: ${esc(ep.c.dx)}</div>`+
    '<table><tbody>'+ep.hist.map(x=>`<tr><td>${esc(x.q)}</td><td>${esc(x.a)}</td><td>${x.ok?'correct':'wrong'}</td></tr>`).join('')+'</tbody></table>';}
  o.innerHTML=h;o.querySelectorAll('button.opt').forEach(b=>b.addEventListener('click',()=>{ep.picked=+b.dataset.k;render();}));}
$('reset').addEventListener('click',reset);$('step').addEventListener('click',step);render();
"""

_STEPENV_TEMPLATE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>ECG-StepEnv (OpenEnv)</title>
<style>__CSS__</style></head><body>
<header><div class="banner">__BANNER__</div><h1>ECG-StepEnv: OpenEnv RL environment for multi-step ECG reasoning</h1>
<div class="muted">Static showcase. The runnable Docker/FastAPI environment is in Files.</div></header>
<main>
<h2>Verified Gate 3 baselines (340 cached Stage 1 cases, 17 diagnoses, step_dense, seed 42)</h2>
<table><thead><tr><th>Agent</th><th>Completion (soft)</th></tr></thead><tbody>__BASE__</tbody></table>
<h2>Play an Episode in Browser</h2>
<div class="card"><button class="act" id="reset">Reset</button><button class="act" id="step">Step</button>
<span class="muted">Choose an option (A..D), then Step. The answer key is not shown until the episode is done.</span><div id="ep"></div></div>
<h2>Run it locally</h2>
<pre>docker build -t ecg-stepenv .
docker run -p 7860:7860 ecg-stepenv
curl -X POST localhost:7860/reset -H 'content-type: application/json' -d '{"seed": 42}'
curl -X POST localhost:7860/step  -H 'content-type: application/json' -d '{"action": "A"}'
python3 -m environments.ecg_stepenv.baselines --mode step_dense</pre>
<p class="muted">Fixture is synthetic and schema-matched; no patient data. __BANNER__</p></main>
<script type="application/json" id="fixture">__FIXTURE__</script><script>__JS__</script></body></html>
"""


def _write_stepenv_static_files(bundle_dir: pathlib.Path) -> List[str]:
    fixture = json.loads((bundle_dir / "data_fixture.json").read_text(encoding="utf-8"))
    base = "".join(f"<tr><td>{_html.escape(b['agent'])}</td><td>{b['completion_soft']:.4f}</td></tr>"
                   for b in STEPENV_BASELINES)
    page = (_STEPENV_TEMPLATE.replace("__BANNER__", CLINICAL_BANNER).replace("__BASE__", base)
            .replace("__CSS__", _STATIC_CSS).replace("__FIXTURE__", _json_for_script(fixture))
            .replace("__JS__", _STEPENV_JS))
    (bundle_dir / "index.html").write_text(page, encoding="utf-8")
    return ["index.html"]


def _assert_safe_filename(path: pathlib.Path) -> None:
    s = path.as_posix()
    for bad in FORBIDDEN_NAMES:
        if bad in s:
            raise RuntimeError(f"Refusing forbidden artifact in public staging bundle: {s}")


def _scan_staged_bundle(bundle_dir: pathlib.Path) -> None:
    """Fail-closed scan of all files in a staging bundle."""
    for file_path in sorted(bundle_dir.rglob("*")):
        if not file_path.is_file():
            continue
        _assert_safe_filename(file_path.relative_to(bundle_dir))
        if file_path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        text = file_path.read_text(encoding="utf-8", errors="replace")
        violations = st.find_violations(text)
        if violations:
            raise RuntimeError(f"Secret shape in staged file {file_path}: {violations}")
        low = text.lower()
        for term in FORBIDDEN_TERMS:
            if term in low:
                raise RuntimeError(f"Forbidden term {term!r} found in staged file {file_path}")


def _copy_if_exists(src: pathlib.Path, dst: pathlib.Path) -> Optional[str]:
    if not src.is_file():
        return None
    _assert_safe_filename(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst.name


def stage_space_bundle(
    spec: Dict[str, Any],
    root: pathlib.Path,
    staging_root: pathlib.Path,
    sdk_mode: str = "static",
) -> Dict[str, Any]:
    """Build a self-contained staging directory for one Space and verify safety.

    ``sdk_mode="static"`` republishes Gradio/Docker Spaces as static bundles (generated
    index.html + space_state.json; every runnable artifact is still staged for Files).
    ``sdk_mode="native"`` keeps each Space's own SDK.
    """
    if sdk_mode not in SDK_MODES:
        raise ValueError(f"sdk_mode must be one of {SDK_MODES}, got {sdk_mode!r}")
    if spec["hardware"] not in ALLOWED_HARDWARE:
        raise ValueError(f"Hardware {spec['hardware']!r} not allowed; must be in {sorted(ALLOWED_HARDWARE)}")
    if spec["slug"] == "05-er-reason":
        raise RuntimeError("05-er-reason must never be staged or published publicly")

    slug = spec["slug"]
    src_space = root / (spec.get("source_dir") or f"spaces/{slug}")
    bundle_dir = staging_root / spec["space_name"]
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    staged_files: List[str] = []
    native_sdk = spec["sdk"]
    to_static = sdk_mode == "static" and native_sdk != "static"
    sdk = "static" if sdk_mode == "static" else native_sdk

    if native_sdk == "static":
        for name in ("index.html", "README.md", "data.json"):
            p = src_space / name
            if not p.is_file():
                raise FileNotFoundError(f"Missing required static Space file: {p}")
            shutil.copy2(p, bundle_dir / name)
            staged_files.append(name)
        src_assets = src_space / "assets"
        if src_assets.is_dir():
            for p in sorted(src_assets.rglob("*")):
                if not p.is_file() or "__pycache__" in p.parts:
                    continue
                rel_p = p.relative_to(src_space)
                _assert_safe_filename(rel_p)
                dst = bundle_dir / rel_p
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
                staged_files.append(rel_p.as_posix())
        if sdk_mode == "static":
            # Static Spaces serve index.html by default; drop the redundant key.
            _rewrite_frontmatter(bundle_dir / "README.md", drop_keys=("app_file",))
    elif native_sdk == "docker":
        for p in sorted(src_space.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc":
                continue
            rel_p = p.relative_to(src_space)
            _assert_safe_filename(rel_p)
            dst = bundle_dir / rel_p
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            staged_files.append(rel_p.as_posix())
    else:
        for name in ("app.py", "README.md", "requirements.txt"):
            p = src_space / name
            if not p.is_file():
                raise FileNotFoundError(f"Missing required Gradio Space file: {p}")
            shutil.copy2(p, bundle_dir / name)
            staged_files.append(name)

        shared_ui = root / "spaces" / "_shared_ui.py"
        if not shared_ui.is_file():
            raise FileNotFoundError(f"Missing shared UI helper: {shared_ui}")
        shutil.copy2(shared_ui, bundle_dir / "_shared_ui.py")
        staged_files.append("_shared_ui.py")

        data_card = root / "DATA_CARD.md"
        if data_card.is_file():
            shutil.copy2(data_card, bundle_dir / "DATA_CARD.md")
            staged_files.append("DATA_CARD.md")

        # Results and sanitized logs for this Space
        for rel in (
            f"results/{slug}/metrics.json",
            f"results/{slug}/workflow_summary.json",
            f"logs/{slug}/verdict.json",
            f"logs/{slug}/run.log",
        ):
            src = root / rel
            if src.is_file():
                dst = bundle_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                staged_files.append(rel)

    if to_static:
        if native_sdk == "docker":
            _rewrite_frontmatter(bundle_dir / "README.md", drop_keys=("app_port",))
            staged_files += _write_stepenv_static_files(bundle_dir)
        else:
            _rewrite_frontmatter(bundle_dir / "README.md", drop_keys=("app_file", "sdk_version"))
            staged_files += _write_space_static_files(spec, root, bundle_dir)

    if spec.get("include_audio"):
        for audio_rel in AUDIO_ASSETS:
            src_audio = root / audio_rel
            if src_audio.is_file():
                dst_audio = bundle_dir / audio_rel
                dst_audio.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_audio, dst_audio)
                staged_files.append(audio_rel)

    _scan_staged_bundle(bundle_dir)
    return {
        "slug": slug,
        "space_name": spec["space_name"],
        "sdk": sdk,
        "hardware": "static" if sdk == "static" else spec["hardware"],
        "bundle_dir": str(bundle_dir),
        "files": sorted(staged_files),
    }


def deploy_bundle(bundle: Dict[str, Any], namespace: str) -> Dict[str, Any]:
    """Upload one verified $0 Space bundle to Hugging Face Hub."""
    if bundle["hardware"] not in ALLOWED_HARDWARE:
        raise ValueError(f"Refusing non-$0 hardware: {bundle['hardware']!r}")
    from huggingface_hub import HfApi

    api = HfApi()
    repo_id = f"{namespace}/{bundle['space_name']}"
    if bundle["sdk"] == "static":
        # Never pass space_hardware for static Spaces.
        api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="static", exist_ok=True)
    else:
        api.create_repo(repo_id=repo_id, repo_type="space", space_sdk=bundle["sdk"],
                        space_hardware="cpu-basic", exist_ok=True)
    api.upload_folder(
        folder_path=bundle["bundle_dir"],
        repo_id=repo_id,
        repo_type="space",
        commit_message=f"Sync verified Space bundle ({bundle['slug']})",
    )
    return {"repo_id": repo_id, "url": f"https://huggingface.co/spaces/{repo_id}", "deployed": True}


def run_publish(
    root: pathlib.Path,
    staging_dir: pathlib.Path,
    namespace: Optional[str] = None,
    deploy: bool = False,
    only_slugs: Optional[Sequence[str]] = None,
    sdk_mode: str = "static",
) -> Dict[str, Any]:
    selected = [s for s in PUBLIC_SPACES if not only_slugs or s["slug"] in set(only_slugs)]
    if only_slugs:
        for req in only_slugs:
            if req == "05-er-reason":
                raise RuntimeError("05-er-reason is excluded from public publishing")
    bundles = [stage_space_bundle(spec, root, staging_dir, sdk_mode) for spec in selected]

    resolved_ns = namespace
    deployments: List[Dict[str, Any]] = []
    if deploy:
        if not resolved_ns:
            from huggingface_hub import HfApi

            resolved_ns = HfApi().whoami()["name"]
        for bundle in bundles:
            deployments.append(deploy_bundle(bundle, resolved_ns))

    return {
        "mode": "deploy" if deploy else "dry-run",
        "namespace": resolved_ns or "<hf-username>",
        "sdk_mode": sdk_mode,
        "hardware_policy": "$0 static ONLY" if sdk_mode == "static" else "$0 cpu-basic / static ONLY",
        "bundles": bundles,
        "deployments": deployments,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Stage self-contained $0 HF Space bundles (defaults to --dry-run).",
    )
    ap.add_argument("--root", type=pathlib.Path, default=_REPO_ROOT, help="Repository root")
    ap.add_argument(
        "--staging-dir",
        type=pathlib.Path,
        default=None,
        help="Output directory for self-contained staging bundles (default: <root>/work/hf_staging)",
    )
    ap.add_argument("--namespace", default=None, help="HF username or org for Space repo IDs")
    ap.add_argument("--slug", action="append", default=None, help="Optional subset of Space slugs to stage")
    ap.add_argument("--sdk-mode", choices=SDK_MODES, default="static",
                    help="static (default): publish every Space as static; native: keep gradio/docker")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Stage & scan only (default)")
    mode.add_argument("--deploy", action="store_true", help="Actually upload staged Spaces to HF Hub")
    args = ap.parse_args(argv)

    root = args.root.resolve()
    staging = (args.staging_dir or (root / "work" / "hf_staging")).resolve()
    report = run_publish(
        root=root,
        staging_dir=staging,
        namespace=args.namespace,
        deploy=bool(args.deploy),
        only_slugs=args.slug,
        sdk_mode=args.sdk_mode,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
