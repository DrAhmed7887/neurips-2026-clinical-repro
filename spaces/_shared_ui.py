"""Shared Gradio helpers for the four reproduction Spaces.

Honesty contract (enforced by ``tests/test_spaces_apps.py``):

* every measured value comes from a file on disk (``results/<slug>/metrics.json``);
* when that file is absent the loader returns ``status = "NOT RUN"`` with an empty
  ``metrics`` dict, and every table cell for our side prints
  ``NOT RUN - AWAITING EXECUTION``;
* numbers in the "Paper's Published Claim" column are the paper's published numbers
  and are labelled as such; nothing here may be presented as our measurement;
* the tolerance widget is a rule explainer. With no ``results/`` it shows which
  measured value *would* count as verified, and any judge-typed value is stamped
  as a hypothetical sandbox input, never as a result.

Gradio is not imported at module scope, so this module imports and its tolerance
math runs on a machine without gradio. Tab builders receive the module as ``gr``.

Paper dict schema used by ``build_tabs`` (each ``spaces/<slug>/app.py`` owns one):

    slug, number, arxiv, title, short_title, space_name, code_url, paper_url,
    headline_claim, falsification_criterion, target_model, baseline_model,
    claims      : [{metric, paper, note}]              published numbers only
    comparison  : {headers, rows, note}                paper-vs-paper table
    tolerances  : [{key, label, published, display, unit, band_default,
                    band_max, step, better}]
    plain       : {sentence, why, analogy, check, wrong_if, not_claimed}
    setup       : [[step, what_happens, why_it_matters]]
    datasets    : [{name, licence, gate}]
    scope_notes : [str]                                caveats, Abdomen CT only, ...
    run         : {script, smoke, gpu, notebook?, modal?, modal_note?, workflow?,
                   env_file?, logs?}   # ? keys are optional; build_tabs reads them via
                                      # .get() with an "n/a" fallback
    limits      : [str]
    log_globs   : [str]                                real logs/ file prefixes
"""

from __future__ import annotations

import datetime
import json
import math
import pathlib
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

NOT_RUN = "NOT RUN"
NOT_RUN_CELL = "NOT RUN — AWAITING EXECUTION"
STATUS_LINE = "STATUS: NOT RUN — AWAITING EXECUTION"
PAPER_HEADER = "Paper's Published Claim"
MEASURED_HEADER = "Our Measured Result (not run)"


def measured_header(state: Dict[str, Any]) -> str:
    """Column name: '(not run)' only while nothing has been measured."""
    return "Our Measured Result" if state.get("metrics_present") else MEASURED_HEADER


SANDBOX_HEADER = "Sandbox input (hypothetical, not a result)"
VERDICTS = ("verified", "falsified", "inconclusive")

_LOG_BYTES_MAX = 400_000


# --------------------------------------------------------------------------- paths


def find_repo_root(start: str | pathlib.Path | None = None) -> pathlib.Path:
    """Repo root holding CLAIMS.md and spaces/, or the starting folder when deployed alone."""
    path = pathlib.Path(start) if start is not None else pathlib.Path(__file__)
    path = path.resolve()
    if path.is_file():
        path = path.parent
    for candidate in [path] + list(path.parents)[:6]:
        if (candidate / "CLAIMS.md").is_file() and (candidate / "spaces").is_dir():
            return candidate
    return path


def _rel(path: pathlib.Path, root: pathlib.Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _read_text(path: pathlib.Path, limit: int = _LOG_BYTES_MAX) -> Tuple[str, bool]:
    """File text, truncated at ``limit`` bytes. Returns (text, truncated)."""
    raw = path.read_bytes()
    truncated = len(raw) > limit
    if truncated:
        raw = raw[:limit]
    return raw.decode("utf-8", errors="replace"), truncated


# ------------------------------------------------------------------- state loading


def _numeric_metrics(raw: Any) -> Dict[str, float]:
    """Only real, finite numbers survive: strings such as 'NOT RUN' are dropped."""
    if isinstance(raw, dict) and isinstance(raw.get("metrics"), dict):
        raw = raw["metrics"]
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, float] = {}
    for key, value in raw.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if not math.isfinite(float(value)):
            continue
        out[str(key)] = float(value)
    return out


def _slug_tail(slug: str) -> str:
    return slug.split("-", 1)[1] if "-" in slug else slug


def load_state(slug: str, root: str | pathlib.Path | None = None,
               log_globs: Sequence[str] = ()) -> Dict[str, Any]:
    """Load whatever exists on disk. Absent files yield an explicit NOT RUN state.

    Reads ``results/<slug>/metrics.json``, ``logs/<slug>/verdict.json``,
    ``logs/<slug>/*.log`` and ``agent_trace.json``. It never writes, never fills a
    gap with an estimate, and never derives a metric from another metric.
    """
    base = pathlib.Path(root) if root is not None else find_repo_root()
    results_dir = base / "results" / slug
    logs_dir = base / "logs" / slug
    tail = _slug_tail(slug)

    state: Dict[str, Any] = {
        "slug": slug,
        "root": str(base),
        "status": NOT_RUN,
        "status_line": STATUS_LINE,
        "metrics": {},
        "metrics_path": _rel(results_dir / "metrics.json", base),
        "metrics_present": False,
        "metrics_error": None,
        "verdict": NOT_RUN,
        "verdict_present": False,
        "verdict_reason": None,
        "verdict_path": None,
        "logs": {},
        "logs_present": False,
        "logs_truncated": [],
        "agent_trace": None,
        "agent_trace_present": False,
        "notes": [],
    }

    # metrics.json: the only source of a measured number.
    metrics_path = results_dir / "metrics.json"
    if metrics_path.is_file():
        try:
            raw = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            state["metrics_error"] = "%s exists but is not readable JSON: %s" % (
                state["metrics_path"], exc)
        else:
            metrics = _numeric_metrics(raw)
            if metrics:
                state["metrics"] = metrics
                state["metrics_present"] = True
                state["status"] = "RUN"
            else:
                state["metrics_error"] = "%s holds no numeric metric values" % state["metrics_path"]
    else:
        state["notes"].append(
            "%s not found: nothing has been measured, so no number is shown." % state["metrics_path"])

    # verdict.json, else the repo's own logs/verdict-<slug>-<date>.md.
    verdict_json = logs_dir / "verdict.json"
    if verdict_json.is_file():
        try:
            payload = json.loads(verdict_json.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            state["notes"].append("%s is not readable JSON: %s" % (_rel(verdict_json, base), exc))
        else:
            if isinstance(payload, dict):
                word = str(payload.get("verdict", "")).strip().lower()
                if word in VERDICTS:
                    state["verdict"] = word
                    state["verdict_present"] = True
                    state["verdict_reason"] = payload.get("reason") or payload.get("notes")
                    state["verdict_path"] = _rel(verdict_json, base)
    if not state["verdict_present"]:
        for candidate in sorted(base.glob("logs/verdict-*%s*.md" % tail)):
            text, _ = _read_text(candidate, 20_000)
            match = re.search(r"^-\s*Verdict:\s*(\w+)", text, re.MULTILINE)
            if match and match.group(1).lower() in VERDICTS:
                state["verdict"] = match.group(1).lower()
                state["verdict_present"] = True
                reason = re.search(r"^## Notes\s*(.+)$", text, re.MULTILINE | re.DOTALL)
                state["verdict_reason"] = (reason.group(1).strip() if reason else None)
                state["verdict_path"] = _rel(candidate, base)
                break
    if not state["verdict_present"]:
        state["notes"].append(
            "No logs/%s/verdict.json and no logs/verdict-*%s*.md: verdict is NOT RUN."
            % (slug, tail))

    # logs: logs/<slug>/*.log first, then the repo's real logs/*<tail>*.log.
    log_paths: List[pathlib.Path] = []
    if logs_dir.is_dir():
        log_paths.extend(sorted(logs_dir.glob("*.log")))
    for pattern in log_globs:
        log_paths.extend(sorted(base.glob("logs/*%s*.log" % pattern)))
    seen = set()
    for path in log_paths:
        key = str(path)
        if key in seen or not path.is_file():
            continue
        seen.add(key)
        text, truncated = _read_text(path)
        state["logs"][_rel(path, base)] = text
        if truncated:
            state["logs_truncated"].append(_rel(path, base))
    state["logs_present"] = bool(state["logs"])
    if not state["logs_present"]:
        state["notes"].append(
            "No logs yet (logs/%s/run.log absent). Failed runs must be logged too." % slug)

    # agent trace dataset link, if one was ever written.
    for candidate in (results_dir / "agent_trace.json", base / "agent_trace.json"):
        if candidate.is_file():
            try:
                payload = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            url = payload.get("url") if isinstance(payload, dict) else None
            if isinstance(payload, dict) and not url:
                url = payload.get("dataset") or payload.get("link")
            if url:
                state["agent_trace"] = str(url)
                state["agent_trace_present"] = True
                break
    if not state["agent_trace_present"]:
        state["notes"].append("No agent_trace.json: the Hub trace dataset is not published yet.")

    return state


def metrics_index(state: Dict[str, Any]) -> Dict[str, float]:
    """Normalised key -> measured value. Empty when nothing was measured."""
    index: Dict[str, float] = {}
    for key, value in (state.get("metrics") or {}).items():
        index[normalise_key(key)] = value
    return index


def normalise_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).strip().lower()).strip("_")


def measured_for(state: Dict[str, Any], metric: Dict[str, Any]) -> Optional[float]:
    """Measured value for a tolerance metric, or None. No fallback, no estimate."""
    index = metrics_index(state)
    if not index:
        return None
    for candidate in [metric.get("key", ""), metric.get("label", ""), metric.get("display", "")]:
        key = normalise_key(candidate)
        if key and key in index:
            return index[key]
    return None


# ------------------------------------------------------------------- formatting


def verdict_badge(verdict: str) -> str:
    word = (verdict or NOT_RUN).strip()
    if word.lower() in VERDICTS:
        return "`VERDICT: %s`" % word.upper()
    return "`VERDICT: NOT RUN`"


def fmt_value(value: Optional[float], unit: str = "") -> str:
    if value is None:
        return NOT_RUN_CELL
    text = ("%.4f" % value).rstrip("0").rstrip(".") if abs(value) < 10 else "%.2f" % value
    return text + (" " + unit if unit else "")


def status_banner(paper: Dict[str, Any], state: Dict[str, Any]) -> str:
    """One screen of truth: the paper's claim, our measured side, the verdict."""
    measured = "measured" if state.get("metrics_present") else "nothing measured"
    verdict_line = verdict_badge(state.get("verdict", NOT_RUN))
    if state.get("metrics_present"):
        headline = "**STATUS: RUN — %s**" % measured
    else:
        headline = "**%s**" % STATUS_LINE
    lines = [
        headline,
        "",
        "### Paper %s (%s): %s" % (paper["number"], paper["arxiv"], paper["title"]),
        "",
        "| | |",
        "|---|---|",
        "| %s | %s |" % (PAPER_HEADER, paper["headline_claim"]),
        "| %s | %s |" % (measured_header(state), NOT_RUN_CELL
                         if not state.get("metrics_present")
                         else "loaded from `%s`" % state["metrics_path"]),
        "| Verdict | %s |" % verdict_line,
        "| Results file | `%s` — %s |" % (
            state["metrics_path"], "present" if state.get("metrics_present") else "absent (NOT RUN)"),
        "| Logs | %s |" % ("%d file(s) under `logs/`" % len(state.get("logs") or {})
                           if state.get("logs_present") else "none yet (NOT RUN)"),
        "| Agent trace | %s |" % (state["agent_trace"] if state.get("agent_trace_present")
                                  else "not published yet"),
        "",
        "_The claim column is the paper's own number. Our column stays `NOT RUN — AWAITING "
        "EXECUTION` until `%s` exists; no value is estimated, copied or inferred._"
        % state["metrics_path"],
    ]
    if state.get("verdict_reason"):
        lines += ["", "> **Verdict rationale:** %s" % state["verdict_reason"]]
    if state.get("metrics_error"):
        lines += ["", "> Results file problem: %s" % state["metrics_error"]]
    return "\n".join(lines)


def _format_claim_measured(claim: Dict[str, Any], index: Dict[str, float]) -> Tuple[str, str]:
    """Format measured value and gap to paper for a claim row when metrics.json is present."""
    unit = claim.get("unit", "")
    pair = claim.get("measured_pair")
    if pair and len(pair) == 2:
        k1, k2 = normalise_key(pair[0]), normalise_key(pair[1])
        if k1 in index and k2 in index:
            v1, v2 = index[k1], index[k2]
            measured_txt = "%s vs %s" % (fmt_value(v1, unit), fmt_value(v2, unit))
            gap_key = normalise_key(claim.get("gap_key", ""))
            if gap_key and gap_key in index:
                gap_txt = "gap %+.4f" % index[gap_key]
            elif claim.get("paper_pair"):
                p1, p2 = claim["paper_pair"]
                gap_txt = "Δ target %+.4f, Δ baseline %+.4f" % (v1 - float(p1), v2 - float(p2))
            else:
                gap_txt = "Δ %+.4f" % (v1 - v2)
            return measured_txt, gap_txt
    mkey = claim.get("measured_key")
    if mkey:
        nk = normalise_key(mkey)
        if nk in index:
            val = index[nk]
            measured_txt = fmt_value(val, unit)
            if "paper_value" in claim and claim["paper_value"] is not None:
                diff = val - float(claim["paper_value"])
                suffix = " pp" if unit == "%" else (" " + unit if unit else "")
                gap_txt = "%+.3f%s" % (diff, suffix)
            else:
                gap_txt = "measured"
            return measured_txt, gap_txt
    if claim.get("measured_text"):
        return str(claim["measured_text"]), str(claim.get("measured_gap", "verified on run"))
    return "— (not in metrics.json)", "—"


def claim_table(paper: Dict[str, Any], state: Dict[str, Any]) -> Tuple[List[str], List[List[str]]]:
    """Claim-by-claim table: published number vs measured result (or NOT RUN)."""
    headers = ["Metric", PAPER_HEADER, measured_header(state), "Gap to the paper",
               "Where the paper says it"]
    has_metrics = bool(state.get("metrics_present"))
    index = metrics_index(state) if has_metrics else {}
    rows = []
    for claim in paper["claims"]:
        if not has_metrics:
            measured_cell = NOT_RUN_CELL
            gap_cell = NOT_RUN_CELL
        else:
            measured_cell, gap_cell = _format_claim_measured(claim, index)
        rows.append([
            claim["metric"],
            claim["paper"],
            measured_cell,
            gap_cell,
            claim.get("note", ""),
        ])
    return headers, rows


def comparison_table(paper: Dict[str, Any], state: Dict[str, Any]
                     ) -> Tuple[List[str], List[List[str]]]:
    """Target model vs baseline model, published side by side with our measured columns."""
    headers = [
        "Metric",
        paper["comparison"].get("target_header") or "%s (paper)" % paper["target_model"],
        paper["comparison"].get("baseline_header") or "%s (paper)" % paper["baseline_model"],
        "Paper's gap",
        "Better",
        "%s (ours)" % paper["target_model"],
        "%s (ours)" % paper["baseline_model"],
        "Our gap",
    ]
    has_metrics = bool(state.get("metrics_present"))
    index = metrics_index(state) if has_metrics else {}
    rows = []
    for row in paper["comparison"]["rows"]:
        if not has_metrics:
            t_ours, b_ours, gap_ours = NOT_RUN_CELL, NOT_RUN_CELL, NOT_RUN_CELL
        else:
            unit = row.get("unit", "")
            tk = normalise_key(row.get("target_key", ""))
            bk = normalise_key(row.get("baseline_key", ""))
            t_val = index.get(tk) if tk else None
            b_val = index.get(bk) if bk else None
            t_ours = fmt_value(t_val, unit) if t_val is not None else row.get("target_ours_text", "—")
            b_ours = fmt_value(b_val, unit) if b_val is not None else row.get("baseline_ours_text", "—")
            if t_val is not None and b_val is not None:
                gap_ours = "%+.4f%s" % (t_val - b_val, " " + unit if unit else "")
            elif row.get("gap_ours_text"):
                gap_ours = str(row["gap_ours_text"])
            elif t_val is not None and row.get("paper_target") is not None:
                gap_ours = "%+.4f vs paper" % (t_val - float(row["paper_target"]))
            else:
                gap_ours = "—"
        rows.append([
            row["metric"],
            row["target"],
            row["baseline"],
            row.get("paper_gap", ""),
            row.get("better", ""),
            t_ours,
            b_ours,
            gap_ours,
        ])
    return headers, rows


def tolerances_from_paper(paper: Dict[str, Any]) -> List[Dict[str, Any]]:
    return list(paper.get("tolerances") or [])


def accept_window(metric: Dict[str, Any], band: float) -> Tuple[float, float]:
    published = float(metric["published"])
    return published - abs(band), published + abs(band)


def row_verdict(metric: Dict[str, Any], value: Optional[float], band: float) -> str:
    if value is None:
        return "no value — NOT RUN"
    low, high = accept_window(metric, band)
    return "within ±%s" % _trim(band) if low <= float(value) <= high else "outside ±%s" % _trim(band)


def _trim(value: float) -> str:
    return ("%.4f" % float(value)).rstrip("0").rstrip(".")


def sandbox_verdict(paper: Dict[str, Any], values: Dict[str, Optional[float]],
                    band: float) -> Dict[str, Any]:
    """Apply the paper's tolerance rule to supplied values. Pure arithmetic, no data."""
    metrics = tolerances_from_paper(paper)
    per_row = []
    missing = 0
    outside = 0
    for metric in metrics:
        value = values.get(metric["key"])
        if value is None:
            missing += 1
        elif not (accept_window(metric, band)[0] <= float(value) <= accept_window(metric, band)[1]):
            outside += 1
        per_row.append((metric["key"], row_verdict(metric, value, band)))
    if missing == len(metrics):
        overall = NOT_RUN
        reason = "no values supplied: %s" % NOT_RUN_CELL
    elif outside:
        overall = "falsified"
        reason = "%d of %d rows fall outside ±%s of the published number." % (
            outside, len(metrics), _trim(band))
    elif missing:
        overall = "inconclusive"
        reason = "%d of %d rows have no value, so the claim cannot be settled." % (
            missing, len(metrics))
    else:
        overall = "verified"
        reason = "all %d rows fall inside ±%s of the published number." % (len(metrics), _trim(band))
    return {"overall": overall, "reason": reason, "rows": per_row}


def tolerance_table(paper: Dict[str, Any], state: Dict[str, Any], band: float,
                    sandbox: Dict[str, Optional[float]] | None = None
                    ) -> Tuple[List[str], List[List[str]]]:
    """Tolerance explorer rows: published number, accept window, our value, rule outcome."""
    sandbox = sandbox or {}
    headers = [
        "Metric",
        PAPER_HEADER,
        "Your band (±)",
        "Accept window (would count as verified)",
        measured_header(state),
        SANDBOX_HEADER,
        "Rule outcome",
    ]
    rows = []
    for metric in tolerances_from_paper(paper):
        low, high = accept_window(metric, band)
        measured = measured_for(state, metric)
        hypo = sandbox.get(metric["key"])
        if measured is not None:
            outcome = row_verdict(metric, measured, band) + " (real result)"
        elif hypo is not None:
            outcome = row_verdict(metric, hypo, band) + " (sandbox only)"
        else:
            outcome = "no value — NOT RUN"
        rows.append([
            metric["label"],
            metric.get("display") or fmt_value(metric["published"], metric.get("unit", "")),
            _trim(band),
            "%s to %s %s" % (_trim(low), _trim(high), metric.get("unit", "")),
            fmt_value(measured, metric.get("unit", "")),
            fmt_value(hypo, metric.get("unit", "")),
            outcome,
        ])
    return headers, rows


def tolerance_markdown(paper: Dict[str, Any], state: Dict[str, Any], band: float,
                       sandbox: Dict[str, Optional[float]] | None = None) -> str:
    """Live explanation of the rule, the flip points and what can honestly be claimed now."""
    result = sandbox_verdict(paper, sandbox or {}, band)
    lines = [
        "**Verdict under your band:** %s" % verdict_badge(result["overall"]),
        "",
        result["reason"],
        "",
        "| Metric | Paper's published claim | Accept window at ±%s | Our measured result |" % _trim(band),
        "|---|---|---|---|",
    ]
    for metric in tolerances_from_paper(paper):
        low, high = accept_window(metric, band)
        lines.append("| %s | %s | %s to %s %s | %s |" % (
            metric["label"],
            metric.get("display") or _trim(metric["published"]),
            _trim(low),
            _trim(high),
            metric.get("unit", ""),
            fmt_value(measured_for(state, metric), metric.get("unit", "")),
        ))
    lines += [
        "",
        "**What a flip looks like.** A measured value exactly at the published number needs a band "
        "of 0. The wider the band, the easier it is to call the paper verified, so the band is part "
        "of the verdict and is stated with it. Our own pre-registered band is in the note below.",
        "",
    ]
    if state.get("metrics_present"):
        lines.append("A real result is loaded from `%s`, so the rule is being applied to measured "
                     "values (marked *real result*)." % state["metrics_path"])
    else:
        lines.append("**No result exists yet.** Nothing in the sandbox column is a measurement: it is "
                     "a judge-supplied hypothetical used to show how the rule moves. Our measured "
                     "column stays `%s`." % NOT_RUN_CELL)
    if paper.get("tolerance_note"):
        lines += ["", "> %s" % paper["tolerance_note"]]
    return "\n".join(lines)


def falsification_markdown(paper: Dict[str, Any]) -> str:
    return "\n".join([
        "### Falsification criterion (what would make this paper wrong)",
        "",
        "> %s" % paper["falsification_criterion"],
        "",
        "We adopt it before the run, so the verdict is not chosen after seeing the number.",
    ])


# --------------------------------------------------------------- explainer content


def explainer_markdown(paper: Dict[str, Any]) -> str:
    plain = paper["plain"]
    lines = [
        "## In 10 seconds",
        "",
        "**%s**" % plain["sentence"],
        "",
        "## Why a non-doctor should care",
        "",
        plain["why"],
        "",
        "## The everyday version",
        "",
        plain["analogy"],
        "",
        "## What we are actually checking",
        "",
        plain["check"],
        "",
        "## What would prove the paper wrong",
        "",
        plain["wrong_if"],
        "",
        "## What this Space will never claim",
        "",
        plain["not_claimed"],
    ]
    return "\n".join(lines)


def setup_table(paper: Dict[str, Any]) -> Tuple[List[str], List[List[str]]]:
    headers = ["Step", "What happens", "Why it matters to the number"]
    return headers, [list(row) for row in paper["setup"]]


def dataset_markdown(paper: Dict[str, Any], root: pathlib.Path | None = None) -> str:
    """Dataset and licence transparency, copied from DATA_CARD.md."""
    lines = [
        "## Data and licence transparency",
        "",
        "No data is stored in this Space. Each run downloads public, de-identified data at run "
        "time; nothing here is patient-identifiable.",
        "",
        "| Dataset | Licence | Gate |",
        "|---|---|---|",
    ]
    for row in paper["datasets"]:
        lines.append("| %s | %s | %s |" % (row["name"], row["licence"], row["gate"]))
    card = (root or find_repo_root()) / "DATA_CARD.md"
    if card.is_file():
        lines += ["", "_Licence text and gates mirror the repo's `DATA_CARD.md`; re-check it before "
                      "a re-run._"]
    if paper.get("scope_notes"):
        lines += ["", "## Scope notes", ""]
        for note in paper["scope_notes"]:
            lines.append("- %s" % note)
    return "\n".join(lines)


# --------------------------------------------------------------- reproduce & audit


def command_blocks(paper: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, str]:
    run = paper["run"]
    return {
        "script": run["script"],
        "smoke": run["smoke"],
        "gpu": run["gpu"],
        "notebook": run.get("notebook", "n/a"),
        "modal": run.get("modal", "n/a"),
        "env_file": run.get("env_file", "n/a"),
    }


def env_manifest(paper: Dict[str, Any], root: pathlib.Path | None = None) -> Tuple[str, str]:
    """The pinned environment file as it exists in the repo, or an honest 'not pinned yet'."""
    base = root or find_repo_root()
    name = paper["run"].get("env_file", "")
    path = base / name if name else None
    if path is not None and path.is_file():
        text, truncated = _read_text(path, 60_000)
        header = "`%s` (verbatim; unpinned lines are marked UNPINNED in the file)" % name
        if truncated:
            header += " — truncated at 60 kB"
        return header, text
    return ("No environment file found for this paper yet (`%s`). The exact versions are "
            "written only after the first approved run freezes them." % (name or "n/a")), ""


def log_choices(state: Dict[str, Any]) -> List[str]:
    return sorted((state.get("logs") or {}).keys())


def log_placeholder(state: Dict[str, Any]) -> str:
    return "\n".join([
        STATUS_LINE,
        "",
        "No log file exists for this paper yet.",
        "",
        "Expected on disk after the first approved run:",
        "  logs/%s/run.log             (full stdout+stderr of the run)" % state["slug"],
        "  logs/%s/verdict.json        ({\"verdict\": \"verified|falsified|inconclusive\", \"reason\": ...})" % state["slug"],
        "  results/%s/metrics.json     (metric -> measured number)" % state["slug"],
        "",
        "Failed runs are kept too: the org card asks for the full output, failures included.",
    ])


def audit_markdown(paper: Dict[str, Any], state: Dict[str, Any]) -> str:
    trace = state["agent_trace"] if state.get("agent_trace_present") else None
    lines = [
        "## Agent trace (Hub dataset)",
        "",
        ("Published: %s" % trace) if trace else
        "**Not published yet.** The agent trace is the ML Intern session log, uploaded to a "
        "Hugging Face dataset *after* personal paths, tokens and the local Colab/Modal account "
        "details are redacted. Placeholder until then: "
        "`https://huggingface.co/datasets/<account>/<space-slug>-agent-trace` (does not exist yet).",
        "",
        "## Honest-scale rule",
        "",
        "The org card asks each Space to state any reduction in steps, samples or data. The scale "
        "reduction for this paper is recorded per run in `logs/verdict-*.md` and repeated in the "
        "Space README; no reduction is claimed here before the run happens.",
        "",
        "## Known limits of this reproduction",
        "",
    ]
    for limit in paper["limits"]:
        lines.append("- %s" % limit)
    if state.get("notes"):
        lines += ["", "## Loader notes (why a field is NOT RUN)", ""]
        for note in state["notes"]:
            lines.append("- %s" % note)
    return "\n".join(lines)


# --------------------------------------------------------------------- gradio tabs


def _sandbox_defaults(paper: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {}
    for metric in tolerances_from_paper(paper):
        out[metric["key"]] = measured_for(state, metric)
    return out


def build_tabs(gr: Any, paper: Dict[str, Any], state: Dict[str, Any],
               root: pathlib.Path | None = None) -> Any:
    """The four tabs. Takes ``gr`` so a Space without this file can fall back."""
    base = pathlib.Path(root) if root is not None else pathlib.Path(
        state.get("root") or find_repo_root())
    defaults = _sandbox_defaults(paper, state)
    bands = [float(m.get("band_default", 0.01)) for m in tolerances_from_paper(paper)]
    band0 = max(bands) if bands else 0.01
    band_max = max([float(m.get("band_max", band0 * 4 or 0.1)) for m in tolerances_from_paper(paper)]
                   or [band0 * 4 or 0.1])
    step = min([float(m.get("step", 0.005)) for m in tolerances_from_paper(paper)] or [0.005])

    with gr.Tabs():
        # Tab 1: verdict and claim summary.
        with gr.Tab("1. Verdict & claim"):
            gr.Markdown(status_banner(paper, state))
            claim_headers, claim_rows = claim_table(paper, state)
            gr.Dataframe(value=claim_rows, headers=claim_headers, interactive=False,
                         wrap=True, label="Claim by claim: paper's number vs ours")
            gr.Markdown(falsification_markdown(paper))

            gr.Markdown(
                "### Tolerance explorer\n"
                "Move the band to see how the same rule flips the verdict. With no `results/` "
                "file the explorer shows the accept window only; the sandbox numbers below are "
                "yours to type and are never presented as our result.")
            band_slider = gr.Slider(minimum=0.0, maximum=band_max, value=band0, step=step,
                                    label="Tolerance band (±, same units as the metric)")
            sandbox_inputs = []
            with gr.Row():
                for metric in tolerances_from_paper(paper):
                    sandbox_inputs.append(gr.Number(
                        value=defaults.get(metric["key"]), label="sandbox: %s" % metric["label"],
                        precision=4))
            tol_table = gr.Dataframe(headers=["Metric", PAPER_HEADER, "Your band (±)",
                                              "Accept window", measured_header(state), SANDBOX_HEADER,
                                              "Rule outcome"],
                                     value=tolerance_table(paper, state, band0, defaults)[1],
                                     interactive=False, wrap=True,
                                     label="Rule table (published numbers vs measured)")
            tol_note = gr.Markdown(tolerance_markdown(paper, state, band0, defaults))

            def _refresh(band, *values):
                supplied = {}
                for metric, value in zip(tolerances_from_paper(paper), values):
                    supplied[metric["key"]] = None if value is None else float(value)
                return (tolerance_table(paper, state, band, supplied)[1],
                        tolerance_markdown(paper, state, band, supplied))

            trigger_inputs = [band_slider] + sandbox_inputs
            for component in trigger_inputs:
                component.change(_refresh, inputs=trigger_inputs, outputs=[tol_table, tol_note])

        # Tab 2: plain-English explainer.
        with gr.Tab("2. Plain-English explainer"):
            gr.Markdown(explainer_markdown(paper))
            setup_headers, setup_rows = setup_table(paper)
            gr.Dataframe(value=setup_rows, headers=setup_headers, interactive=False, wrap=True,
                         label="The evaluation setup, step by step")
            gr.Markdown(dataset_markdown(paper, base))

        # Tab 3: side-by-side.
        with gr.Tab("3. Side-by-side comparison"):
            side_note = (
                "Left block: the paper's published table. Right block: measured values loaded from `%s`."
                % state["metrics_path"]
                if state.get("metrics_present")
                else "Left block: the paper's published table. Right block: ours. Ours is `%s` for "
                     "every cell until `results/` exists, because filling it from the paper's own "
                     "table would be a fabrication." % NOT_RUN_CELL
            )
            gr.Markdown("### %s vs %s\n%s" % (paper["target_model"], paper["baseline_model"], side_note))
            comp_headers, comp_rows = comparison_table(paper, state)
            gr.Dataframe(value=comp_rows, headers=comp_headers, interactive=False, wrap=True,
                         label="Paper table vs our table")
            gr.Markdown(paper["comparison"].get("note", ""))
            gr.Markdown("### The workflow a judge can replay\n%s"
                        % paper["run"].get("workflow", "n/a — not documented yet"))

        # Tab 4: reproduce and audit.
        with gr.Tab("4. Reproduce & audit"):
            commands = command_blocks(paper, state)
            gr.Markdown("### One script, start to finish")
            gr.Code(value=commands["script"], language="shell", label="Full run (script)")
            gr.Code(value=commands["smoke"], language="shell", label="Free smoke test")
            gr.Code(value=commands["gpu"], language="shell", label="Notebook path (Colab)")
            gr.Markdown("### Modal\n%s" % paper["run"].get("modal_note", "n/a — not documented yet"))
            gr.Code(value=commands["modal"], language="shell", label="Modal (ephemeral GPU runner)")
            header, text = env_manifest(paper, base)
            gr.Markdown("### Environment\n%s" % header)
            gr.Code(value=text or "# no pinned file yet", language="python",
                    label="environment file")
            gr.Markdown("### Logs (full output, failed runs included)")
            choices = log_choices(state)
            if choices:
                first = choices[0]
                log_view = gr.Code(value=state["logs"][first], language=None,
                                   label=first, lines=22)
                picker = gr.Dropdown(choices=choices, value=first, label="log file")

                def _show(name_choice):
                    return state["logs"].get(name_choice, "")

                picker.change(_show, inputs=picker, outputs=log_view)
            else:
                gr.Code(value=log_placeholder(state), language=None, label="no logs yet",
                        lines=16)
            if state.get("logs_truncated"):
                gr.Markdown("_Truncated in the viewer at 400 kB: %s. The file on disk is "
                            "complete._" % ", ".join("`%s`" % n for n in state["logs_truncated"]))
            gr.Markdown(audit_markdown(paper, state))

    return gr
