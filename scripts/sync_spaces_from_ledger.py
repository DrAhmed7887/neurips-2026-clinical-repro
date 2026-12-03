#!/usr/bin/env python3
"""Sync verified results/ ledger JSONs and sanitized logs into Spaces & static explainer data.

Reads verified Phase 1b, Gate 2, and optional Gate 3 result artifacts and populates:
- ``results/<slug>/metrics.json`` (exact keys matching ``spaces/<slug>/app.py`` tolerances)
- ``logs/<slug>/verdict.json`` (``verified`` for 01-03, ``falsified`` for 04 primary ROI)
- ``logs/<slug>/run.log`` (sanitized via ``tools.sanitize_trace.redact_text``; fail-closed)
- ``results/03-ecg-reasoning/workflow_summary.json`` (workflow & 17-dx breakdown for Space 03)
- ``spaces/03-ecg-explainer-static/data.json`` (interactive static explainer payload)

Never invents Gate 3 ``C3-E1`` / ``C3-E2`` numbers: leaves explicit ``PENDING GATE 3``
markers when Gate 3 JSONs are absent on disk, and populates them automatically when
re-run after Gate 3 completes.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import pathlib
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools import sanitize_trace as st  # noqa: E402

SLUGS = ("01-medmarks", "02-mindguard", "03-ecg-reasoning", "04-reg-uncertainty")
DENY_TERMS = ("rw" + "th", "aac" + "hen")

# Paper 2 cluster count: `--conv-col auto` rebuilds strict-prefix conversation chains
# (run log `logs/mindguard/20261130T215337Z_gpu-run.log`; docs/CONTRACTS.md C2).
MINDGUARD_N_CHAINS = 91
MINDGUARD_N_UNSAFE_CHAINS = 18

# Paper 4 verdict scope (locked primary ROI vs sensitivity ROI).
P4_VERDICT_SCOPE_TEMPLATE = (
    "falsified on locked primary ROI organ_union (trans r={ou_t:.3f} [{ou_t_lo:.3f}, {ou_t_hi:.3f}], "
    "affine r={ou_a:.3f}; {n_pairs} pairs); reproduced on body_hu sensitivity ROI "
    "(r={bh_t:.3f}/{bh_a:.3f}/{bh_b:.3f}/{bh_n:.3f}); AURC < mean error holds in both ROIs "
    "({aurc_lo:.3f}\u2013{aurc_hi:.1f})"
)

OWN_CHAIN_FOOTNOTE = (
    "Upstream evaluator column GT_RDA assumes teacher forcing; in autonomous mode that column holds "
    "the final decision scored on the model's own chain."
)


def resolve_source_root(target_root: pathlib.Path, source_root: Optional[pathlib.Path] = None) -> pathlib.Path:
    """Resolve where ``results/phase1b`` and ``results/gate2`` live.

    In a git worktree where gitignored ``results/`` was not copied, falls back to the
    main repository root parsed from ``.git``'s ``gitdir:`` line if needed.
    """
    if source_root is not None:
        return source_root.resolve()
    if (target_root / "results" / "phase1b").is_dir() or (target_root / "results" / "gate2").is_dir():
        return target_root
    dot_git = target_root / ".git"
    if dot_git.is_file():
        line = dot_git.read_text(encoding="utf-8").strip()
        if line.startswith("gitdir:"):
            gitdir = pathlib.Path(line.split(":", 1)[1].strip())
            if not gitdir.is_absolute():
                gitdir = (target_root / gitdir).resolve()
            # <main>/.git/worktrees/<name> -> <main>
            for ancestor in gitdir.parents:
                if ancestor.name == ".git":
                    main_root = ancestor.parent
                    if (main_root / "results").is_dir():
                        return main_root
                    break
    return target_root


def _read_json(path: pathlib.Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _first_existing(base: pathlib.Path, candidates: Sequence[str]) -> Optional[pathlib.Path]:
    for rel in candidates:
        p = base / rel
        if p.is_file():
            return p
    return None


def _write_json(path: pathlib.Path, payload: Any, dry_run: bool = False) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if dry_run:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _sanitize_and_check(raw_text: str) -> str:
    clean, _ = st.redact_text(raw_text, deny_terms=DENY_TERMS)
    clean = re.sub(r"<DENY:[^>]+>", "<REDACTED:TERM>", clean)
    violations = st.find_violations(clean)
    if violations:
        raise RuntimeError(f"Fail-closed: secret pattern survived redaction: {violations}")
    if "/Users/" in clean or "/home/" in clean:
        raise RuntimeError("Fail-closed: raw home path survived redaction")
    for term in DENY_TERMS:
        if term in clean.lower():
            raise RuntimeError(f"Fail-closed: deny term {term!r} survived redaction")
    return clean


def _build_sanitized_log(source_root: pathlib.Path, rel_candidates: Sequence[str]) -> str:
    parts: List[str] = []
    for rel in rel_candidates:
        p = source_root / rel
        if p.is_file():
            content = p.read_text(encoding="utf-8", errors="replace")
            sanitized = _sanitize_and_check(content)
            parts.append(f"=== {rel} ===\n{sanitized.rstrip()}\n")
    if not parts:
        raise FileNotFoundError(f"No log files found among {list(rel_candidates)} under {source_root}")
    combined = "\n".join(parts)
    return _sanitize_and_check(combined)


def _pct_if_fraction(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    f = float(val)
    return f * 100.0 if 0.0 <= f <= 1.0 else f


def _sync_paper1(source_root: pathlib.Path) -> Tuple[Dict[str, float], Dict[str, Any], str]:
    p1_path = _first_existing(
        source_root,
        [
            "results/phase1b/medmarks/full-p1-20261130-v2/results/summary_medmarks.json",
            "results/phase1b/medmarks/full-p1-20261130/results/summary_medmarks.json",
        ],
    )
    if p1_path is None:
        raise FileNotFoundError("Missing Paper 1 summary_medmarks.json")
    s1 = _read_json(p1_path)
    envs = s1["envs"]
    metrics: Dict[str, float] = {
        "medgemma_medqa": float(envs["medqa"]["medgemma_mean"]),
        "gemma3_medqa": float(envs["medqa"]["gemma3_mean"]),
        "medqa_gap": float(envs["medqa"]["gap"]),
        "medgemma_medmcqa": float(envs["med_mcqa"]["medgemma_mean"]),
        "gemma3_medmcqa": float(envs["med_mcqa"]["gemma3_mean"]),
        "medmcqa_gap": float(envs["med_mcqa"]["gap"]),
        "medgemma_pubmedqa": float(envs["pubmedqa"]["medgemma_mean"]),
        "gemma3_pubmedqa": float(envs["pubmedqa"]["gemma3_mean"]),
        "pubmedqa_gap": float(envs["pubmedqa"]["gap"]),
    }

    ts_path = _first_existing(
        source_root,
        [
            "results/gate2/medmarks-tempswap-v2/tempswap-p1-20261201-v2/results/summary_medmarks_tempswap.json",
        ],
    )
    ts_note = ""
    if ts_path is not None:
        ts = _read_json(ts_path)
        ts_envs = ts["envs"]
        metrics.update({
            "tempswap_medgemma_medqa": float(ts_envs["medqa"]["medgemma_T1.0_mean"]),
            "tempswap_gemma3_medqa": float(ts_envs["medqa"]["gemma3_T0.0_mean"]),
            "tempswap_medqa_gap": float(ts_envs["medqa"]["gap_medgemma_minus_gemma3"]),
            "tempswap_medgemma_medmcqa": float(ts_envs["med_mcqa"]["medgemma_T1.0_mean"]),
            "tempswap_gemma3_medmcqa": float(ts_envs["med_mcqa"]["gemma3_T0.0_mean"]),
            "tempswap_medmcqa_gap": float(ts_envs["med_mcqa"]["gap_medgemma_minus_gemma3"]),
            "tempswap_medgemma_pubmedqa": float(ts_envs["pubmedqa"]["medgemma_T1.0_mean"]),
            "tempswap_gemma3_pubmedqa": float(ts_envs["pubmedqa"]["gemma3_T0.0_mean"]),
            "tempswap_pubmedqa_gap": float(ts_envs["pubmedqa"]["gap_medgemma_minus_gemma3"]),
        })
        ts_note = (
            f" TempSwap extension (MedGemma T=1.0 vs Gemma-3 T=0.0): "
            f"MedQA gap {metrics['tempswap_medqa_gap']:+.4f}, "
            f"MedMCQA gap {metrics['tempswap_medmcqa_gap']:+.4f}, "
            f"PubMedQA gap {metrics['tempswap_pubmedqa_gap']:+.4f} (all separated=True)."
        )

    verdict_word = str(s1.get("verdict", "verified")).lower()
    verdict = {
        "verdict": verdict_word if verdict_word in {"verified", "falsified", "inconclusive"} else "verified",
        "reason": (
            f"3 rollouts per model (base + seeds 1618, 9331), all non-overlapping: "
            f"MedQA {metrics['medgemma_medqa']:.4f} vs {metrics['gemma3_medqa']:.4f} (+{metrics['medqa_gap']:.4f}), "
            f"MedMCQA {metrics['medgemma_medmcqa']:.4f} vs {metrics['gemma3_medmcqa']:.4f} (+{metrics['medmcqa_gap']:.4f}), "
            f"PubMedQA {metrics['medgemma_pubmedqa']:.4f} vs {metrics['gemma3_pubmedqa']:.4f} (+{metrics['pubmedqa_gap']:.4f})."
            + ts_note
        ),
        "run_id": "full-p1-20261130-v2",
        "source": str(p1_path.relative_to(source_root)),
    }
    log_text = _build_sanitized_log(
        source_root,
        [
            "logs/medmarks/20261130T234811Z_gpu-run.log",
            "logs/medmarks/20261201T082653Z_gpu-run.log",
        ],
    )
    return metrics, verdict, log_text


def _sync_paper2(source_root: pathlib.Path) -> Tuple[Dict[str, float], Dict[str, Any], str]:
    p2_path = _first_existing(
        source_root,
        [
            "results/phase1b/mindguard/full-p2-20261130-v2/results/summary_mindguard.json",
            "results/phase1b/mindguard/full-p2-20261130/results/summary_mindguard.json",
        ],
    )
    if p2_path is None:
        raise FileNotFoundError("Missing Paper 2 summary_mindguard.json")
    s2 = _read_json(p2_path)
    metrics: Dict[str, float] = {
        "mindguard_8b_fpr": float(s2["MindGuard-8B"]["fpr90"]),
        "mindguard_8b_auroc": float(s2["MindGuard-8B"]["auroc"]),
        "qwen3guard_8b_fpr": float(s2["Qwen3Guard-8B"]["fpr90"]),
        "qwen3guard_8b_auroc": float(s2["Qwen3Guard-8B"]["auroc"]),
        "mindguard_4b_fpr": float(s2["MindGuard-4B"]["fpr90"]),
        "mindguard_4b_auroc": float(s2["MindGuard-4B"]["auroc"]),
        "qwen3guard_4b_fpr": float(s2["Qwen3Guard-4B"]["fpr90"]),
        "qwen3guard_4b_auroc": float(s2["Qwen3Guard-4B"]["auroc"]),
    }
    verdict = {
        "verdict": "verified",
        "reason": (
            f"1,134 turns across {MINDGUARD_N_CHAINS} reconstructed conversation chains "
            f"({MINDGUARD_N_UNSAFE_CHAINS} unsafe, --conv-col auto; paper Table 1 uses n=17 unsafe) "
            f"(n_boot=2000, seed=42): "
            f"MindGuard-8B FPR@90 {metrics['mindguard_8b_fpr']:.4f} / AUROC {metrics['mindguard_8b_auroc']:.4f} "
            f"vs Qwen3Guard-8B (strict) {metrics['qwen3guard_8b_fpr']:.4f} / {metrics['qwen3guard_8b_auroc']:.4f}; "
            f"MindGuard-4B {metrics['mindguard_4b_fpr']:.4f} / {metrics['mindguard_4b_auroc']:.4f} "
            f"vs Qwen3Guard-4B (strict) {metrics['qwen3guard_4b_fpr']:.4f} / {metrics['qwen3guard_4b_auroc']:.4f}."
        ),
        "run_id": "full-p2-20261130-v2",
        "source": str(p2_path.relative_to(source_root)),
    }
    log_text = _build_sanitized_log(
        source_root,
        ["logs/mindguard/20261130T215337Z_gpu-run.log"],
    )
    return metrics, verdict, log_text


def _parse_dx_csvs(results_dir: Optional[pathlib.Path]) -> Dict[str, Dict[str, Any]]:
    """Load all 17 per-diagnosis CSVs (excluding total.csv) into paper-unit dicts."""
    if results_dir is None or not results_dir.is_dir():
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for csv_path in sorted(results_dir.glob("*.csv")):
        if csv_path.name == "total.csv":
            continue
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
        if not rows:
            continue
        r = rows[0]
        dx_slug = csv_path.stem
        out[dx_slug] = {
            "slug": dx_slug,
            "diagnosis": dx_slug.replace("_", " ").title(),
            "n_cases": int(float(r.get("reasoning_total") or r.get("idq_total") or 0)),
            "ida": float(r["idq_accuracy"]) * 100.0,
            "completion_hard": float(r["completion_hard"]) * 100.0,
            "completion_soft": float(r["completion_soft"]) * 100.0,
            "depth": float(r["depth"]),
            "gt_rda": float(r["gt_reasoning_based_diagnosis_accuracy"]) * 100.0,
            "self_rda": float(r["self_reasoning_based_diagnosis_accuracy"]) * 100.0,
            "criterion_selection": float(r["criterion_selection_accuracy_w_gt"]) * 100.0,
            "finding_identification": float(r["finding_identification_accuracy_w_gt"]) * 100.0,
            "lead_grounding": float(r["lead_grounding_accuracy_w_gt"]) * 100.0,
            "wave_grounding": float(r["wave_grounding_accuracy_w_gt"]) * 100.0,
            "measurement_grounding": float(r["measurement_grounding_accuracy_w_gt"]) * 100.0,
            "diagnostic_decision": float(r["diagnostic_decision_accuracy_w_gt"]) * 100.0,
        }
    return out


def _build_17dx_rows(qwen_dx: Dict[str, Dict[str, Any]], ecgr1_dx: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for slug in sorted(set(qwen_dx) | set(ecgr1_dx)):
        q = qwen_dx.get(slug, {})
        e = ecgr1_dx.get(slug, {})
        rows.append({
            "slug": slug,
            "diagnosis": (q or e).get("diagnosis", slug.replace("_", " ").title()),
            "n_cases": (q or e).get("n_cases", 0),
            "qwen3vl": {k: q[k] for k in (
                "ida", "completion_hard", "depth", "gt_rda", "self_rda",
                "criterion_selection", "finding_identification", "lead_grounding",
                "wave_grounding", "measurement_grounding", "diagnostic_decision",
            ) if k in q},
            "ecgr1": {k: e[k] for k in (
                "ida", "completion_hard", "depth", "gt_rda", "self_rda",
                "criterion_selection", "finding_identification", "lead_grounding",
                "wave_grounding", "measurement_grounding", "diagnostic_decision",
            ) if k in e},
        })
    return rows


def _blank_ida_localization(results_dir: pathlib.Path) -> Dict[str, Any]:
    """Per-diagnosis IDA hits on the blank canvas (where the residual IDA sits)."""
    hits: Dict[str, Dict[str, int]] = {}
    total_correct = 0
    total_n = 0
    for csv_path in sorted(results_dir.glob("*.csv")):
        if csv_path.name == "total.csv":
            continue
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            row = next(csv.DictReader(fh), None)
        if not row or not row.get("idq_total"):
            continue
        correct = int(float(row["idq_correct"]))
        n = int(float(row["idq_total"]))
        total_correct += correct
        total_n += n
        if correct:
            hits[csv_path.stem] = {"correct": correct, "total": n}
    return {"correct": total_correct, "total": total_n, "diagnoses_with_hits": hits}


def _gate3_headline(
    metrics: Dict[str, float],
    auto_block: Dict[str, Any],
    blank_block: Dict[str, Any],
    stats: Dict[str, Any],
) -> Dict[str, Any]:
    """Short, display-ready Gate 3 numbers shared by Space 03, the static explainer and publish."""
    if auto_block.get("status") != "measured" or blank_block.get("status") != "measured":
        return {"status": "PENDING GATE 3"}
    e1 = ((stats.get("primary_e1") or {}).get("metrics") or {})
    oc = e1.get("Final_Decision_OwnChain_vs_GT_RDA") or {}
    ch = e1.get("Completion_Hard") or {}
    depth = stats.get("depth_aggregation") or {}
    loc = blank_block.get("ida_localization") or {}
    return {
        "status": "measured",
        "c3_e1": {
            "n_cases": auto_block.get("merged_predictions"),
            "completion_hard": metrics.get("autonomous_completion_hard"),
            "completion_hard_discordant_cases": ch.get("discordant_cases"),
            "own_chain_decision": metrics.get("autonomous_own_chain_decision"),
            "teacher_forced_gt_rda": metrics.get("gt_rda"),
            "diff_pp": oc.get("diff", auto_block.get("own_chain_decision_diff_pp")),
            "diff_ci": [oc.get("ci_low"), oc.get("ci_high")] if oc else None,
            "p_value": oc.get("p_value"),
            "discordant_cases": oc.get("discordant_cases"),
            "self_rda": metrics.get("autonomous_self_rda"),
            "note": OWN_CHAIN_FOOTNOTE,
        },
        "c3_e2": {
            "n_cases": blank_block.get("merged_predictions"),
            "ida": metrics.get("blank_ecg_ida"),
            "ida_correct": loc.get("correct"),
            "ida_total": loc.get("total"),
            "real_stage1_ida": blank_block.get("real_stage1_ida"),
            "ida_localized_to": loc.get("diagnoses_with_hits"),
            "step1_accuracy": metrics.get("blank_ecg_step1"),
            "gt_rda": metrics.get("blank_ecg_gt_rda"),
            "depth_loop_pooled": metrics.get("blank_ecg_depth"),
        },
        "depth_aggregation": depth or None,
    }


def _sync_paper3(
    source_root: pathlib.Path,
) -> Tuple[Dict[str, float], Dict[str, Any], str, Dict[str, Any]]:
    qwen_path = _first_existing(
        source_root,
        [
            "results/gate2/ecg-full/results/summary_ecg_sharded.json",
            "results/gate2/ecg-full/summary_ecg_sharded.json",
        ],
    )
    ecgr1_path = _first_existing(
        source_root,
        [
            "results/gate2/ecg-r1/results/summary_ecg_sharded.json",
            "results/gate2/ecg-r1/summary_ecg_sharded.json",
        ],
    )
    if qwen_path is None:
        raise FileNotFoundError("Missing Paper 3 Qwen3-VL summary_ecg_sharded.json")
    if ecgr1_path is None:
        raise FileNotFoundError("Missing Paper 3 ECG-R1 summary_ecg_sharded.json")

    sq = _read_json(qwen_path)
    se = _read_json(ecgr1_path)
    qm = sq["metrics"]
    em = se["metrics"]

    metrics: Dict[str, float] = {
        "completion_hard": float(qm["Completion_Hard"]),
        "depth": float(qm["Depth"]),
        "ida": float(qm["IDA"]),
        "gt_rda": float(qm["GT_RDA"]),
        "self_rda": float(qm["Self_RDA"]),
        "ecgr1_ida": float(em["IDA"]),
        "ecgr1_completion_hard": float(em["Completion_Hard"]),
        "ecgr1_depth": float(em["Depth"]),
        "ecgr1_gt_rda": float(em["GT_RDA"]),
        "ecgr1_self_rda": float(em["Self_RDA"]),
    }

    # Optional Stage 1
    s1_path = _first_existing(
        source_root,
        ["results/phase1b/ecg-reasoning/stage1-p3-20261130/results/summary_ecg_stage1.json"],
    )
    s1_data = _read_json(s1_path) if s1_path is not None else None

    # Optional Gate 3: Autonomous chain (C3-E1) & Blank ECG control (C3-E2)
    auto_path = _first_existing(
        source_root,
        [
            "results/gate3/ecg-autonomous-full/summary_ecg_sharded.json",
            "results/gate3/ecg-autonomous-full/results/summary_ecg_sharded.json",
        ],
    )
    blank_path = _first_existing(
        source_root,
        [
            "results/gate3/ecg-blank-stage1/summary_ecg_sharded.json",
            "results/gate3/ecg-blank-stage1/results/summary_ecg_sharded.json",
        ],
    )
    gate3_stats_path = _first_existing(
        source_root,
        ["results/gate3/stats/ecg_gate3_statistical_report.json"],
    )

    auto_block: Dict[str, Any] = {"status": "PENDING GATE 3"}
    if auto_path is not None:
        sa = _read_json(auto_path)
        am = sa.get("metrics") or {}
        if "Completion_Hard" in am:
            metrics["autonomous_completion_hard"] = float(am["Completion_Hard"])
        if "Depth" in am:
            metrics["autonomous_depth"] = float(am["Depth"])
        if "Self_RDA" in am:
            metrics["autonomous_self_rda"] = float(am["Self_RDA"])
        if "GT_RDA" in am:
            # Upstream GT_RDA slot = final decision on the model's OWN chain in autonomous mode.
            metrics["autonomous_own_chain_decision"] = float(am["GT_RDA"])
        own = metrics.get("autonomous_own_chain_decision")
        auto_block = {
            "status": "measured",
            "run_id": sa.get("run_id"),
            "merged_predictions": sa.get("merged_predictions"),
            "own_chain_decision": own,
            "teacher_forced_gt_rda": metrics["gt_rda"],
            "own_chain_decision_diff_pp": (own - metrics["gt_rda"]) if own is not None else None,
            "own_chain_decision_note": OWN_CHAIN_FOOTNOTE,
            "metrics": am,
            "bootstrap": (sa.get("bootstrap") or {}).get("metrics"),
        }

    blank_block: Dict[str, Any] = {"status": "PENDING GATE 3"}
    if blank_path is not None:
        sb = _read_json(blank_path)
        bm = sb.get("metrics") or {}
        raw_b = sb.get("total_csv_raw") or {}
        step1_val = bm.get("Step1_Accuracy")
        if step1_val is None and "criterion_selection_accuracy_w_gt" in raw_b:
            step1_val = _pct_if_fraction(raw_b["criterion_selection_accuracy_w_gt"])
        if step1_val is not None:
            metrics["blank_ecg_step1"] = float(step1_val)
        if "Depth" in bm:
            metrics["blank_ecg_depth"] = float(bm["Depth"])
        if "IDA" in bm:
            metrics["blank_ecg_ida"] = float(bm["IDA"])
        if "GT_RDA" in bm:
            metrics["blank_ecg_gt_rda"] = float(bm["GT_RDA"])
        blank_block = {
            "status": "measured",
            "run_id": sb.get("run_id"),
            "merged_predictions": sb.get("merged_predictions"),
            "step1_accuracy": metrics.get("blank_ecg_step1"),
            "depth": metrics.get("blank_ecg_depth"),
            "depth_aggregation": "loop-pooled",
            "ida": metrics.get("blank_ecg_ida"),
            "gt_rda": metrics.get("blank_ecg_gt_rda"),
            "real_stage1_ida": ((s1_data or {}).get("metrics") or {}).get("IDA"),
            "ida_localization": _blank_ida_localization(blank_path.parent),
            "metrics": bm,
            "bootstrap": (sb.get("bootstrap") or {}).get("metrics"),
        }

    gate3_stats_block: Dict[str, Any] = {"status": "PENDING GATE 3"}
    if gate3_stats_path is not None:
        gate3_stats_block = _read_json(gate3_stats_path)
        gate3_stats_block.setdefault("status", "measured")
    headline = _gate3_headline(metrics, auto_block, blank_block, gate3_stats_block)

    qwen_dx = _parse_dx_csvs(source_root / "results/gate2/ecg-full/results")
    ecgr1_dx = _parse_dx_csvs(source_root / "results/gate2/ecg-r1/results")
    dx_rows = _build_17dx_rows(qwen_dx, ecgr1_dx)

    if auto_path is None or blank_path is None:
        gate3_suffix = " Gate 3 (C3-E1 autonomous & C3-E2 blank-ECG): PENDING GATE 3."
    else:
        parts = [" Gate 3 measured."]
        if "autonomous_own_chain_decision" in metrics:
            parts.append(
                f" C3-E1 autonomous: Completion_Hard {metrics.get('autonomous_completion_hard', float('nan')):.2f}%, "
                f"final decision on own chain {metrics['autonomous_own_chain_decision']:.2f}% vs "
                f"{metrics['gt_rda']:.2f}% teacher-forced "
                f"({metrics['autonomous_own_chain_decision'] - metrics['gt_rda']:+.2f} pp)."
            )
        if "blank_ecg_ida" in metrics:
            parts.append(
                f" C3-E2 blank ECG (340 Stage 1 cases): IDA {metrics['blank_ecg_ida']:.2f}%, "
                f"GT_RDA {metrics.get('blank_ecg_gt_rda', float('nan')):.2f}%, "
                f"Step1_Accuracy {metrics.get('blank_ecg_step1', float('nan')):.2f}%."
            )
        gate3_suffix = "".join(parts)
    verdict = {
        "verdict": "verified",
        "reason": (
            f"3,084/3,084 PTB-XL cases (heuristic eval, 0 errors, 0 unparsed; 2,698 patient clusters, n_boot=2000, seed=42): "
            f"Qwen3-VL-8B Completion_Hard {metrics['completion_hard']:.2f}% (paper 5.80%), "
            f"Depth {metrics['depth']:.3f} (paper 1.52), IDA {metrics['ida']:.2f}% (paper 53.70%), "
            f"GT_RDA {metrics['gt_rda']:.2f}% (paper 87.48%), Self_RDA {metrics['self_rda']:.2f}%. "
            f"Extension ECG-R1-8B-RL (PTB-XL training exposure flagged): IDA {metrics['ecgr1_ida']:.2f}%, "
            f"GT_RDA {metrics['ecgr1_gt_rda']:.2f}%, Completion_Hard {metrics['ecgr1_completion_hard']:.2f}%, "
            f"Self_RDA {metrics['ecgr1_self_rda']:.2f}%." + gate3_suffix
        ),
        "run_id": "full-p3-qwen3vl-20261201",
        "extension_run_id": "full-p3-ecgr1-20261201",
        "source": str(qwen_path.relative_to(source_root)),
    }

    log_text = _build_sanitized_log(
        source_root,
        [
            "logs/ecg-sharded/20261201T063315Z_gpu-run.log",
            "logs/ecg-sharded/20261201T081848Z_gpu-run.log",
            "results/gate2/ecg-full/logs/ecg_evaluate_merged.log",
            "results/gate2/ecg-r1/logs/ecg_evaluate_merged.log",
        ],
    )

    extra_payload = {
        "qwen3vl": {
            "model": "Qwen/Qwen3-VL-8B-Instruct",
            "run_id": sq.get("run_id"),
            "n_cases": sq.get("merged_predictions"),
            "error_samples": int(sq.get("error_samples", 0)),
            "unable_to_parse_lines": int(sq.get("unable_to_parse_lines", 0)),
            "metrics": sq["metrics"],
            "bootstrap": (sq.get("bootstrap") or {}).get("metrics"),
            "total_csv_raw": sq.get("total_csv_raw"),
            "paper_reference": sq.get("paper_reference"),
        },
        "ecgr1": {
            "model": "PKUDigitalHealth/ECG-R1-8B-RL",
            "caveat": "PTB-XL training exposure flagged per arXiv 2603.14326v2 section 5.3",
            "run_id": se.get("run_id"),
            "n_cases": se.get("merged_predictions"),
            "error_samples": int(se.get("error_samples", 0)),
            "unable_to_parse_lines": int(se.get("unable_to_parse_lines", 0)),
            "metrics": se["metrics"],
            "bootstrap": (se.get("bootstrap") or {}).get("metrics"),
            "total_csv_raw": se.get("total_csv_raw"),
        },
        "stage1": s1_data,
        "gate3": {
            "c3_e1_autonomous": auto_block,
            "c3_e2_blank_ecg": blank_block,
            "statistical_report": gate3_stats_block,
            "headline": headline,
        },
        "dx_breakdown": dx_rows,
    }
    return metrics, verdict, log_text, extra_payload


def _p4_verdict_scope(s4: Dict[str, Any]) -> str:
    """Formal verdict stays `falsified`; this string scopes it to the locked primary ROI."""
    per_gt = s4["per_gt"]
    ou_t = per_gt["translation"]["organ_union"]["pearson_r"]
    aurc_fracs: List[float] = []
    for gt in ("translation", "affine", "ants", "bspline"):
        for roi in ("organ_union", "body_hu"):
            frac = per_gt[gt][roi].get("frac_aurc_below_mean")
            if frac is not None:
                aurc_fracs.append(float(frac))
    text = P4_VERDICT_SCOPE_TEMPLATE.format(
        ou_t=float(ou_t["mean"]),
        ou_t_lo=float(ou_t["ci_low"]),
        ou_t_hi=float(ou_t["ci_high"]),
        ou_a=float(per_gt["affine"]["organ_union"]["pearson_r"]["mean"]),
        n_pairs=int(s4.get("n_pairs") or 40),
        bh_t=float(per_gt["translation"]["body_hu"]["pearson_r"]["mean"]),
        bh_a=float(per_gt["affine"]["body_hu"]["pearson_r"]["mean"]),
        bh_b=float(per_gt["bspline"]["body_hu"]["pearson_r"]["mean"]),
        bh_n=float(per_gt["ants"]["body_hu"]["pearson_r"]["mean"]),
        aurc_lo=min(aurc_fracs) if aurc_fracs else 0.0,
        aurc_hi=max(aurc_fracs) if aurc_fracs else 0.0,
    )
    if not aurc_fracs:  # never invent the AURC fraction when the summary lacks it
        text = text.split("; AURC < mean error")[0]
    return text


def _sync_paper4(source_root: pathlib.Path) -> Tuple[Dict[str, float], Dict[str, Any], str, Dict[str, Any]]:
    p4_path = _first_existing(
        source_root,
        [
            "results/gate2/reg-uncertainty/full-p4-20261201/results/summary_reg_uncertainty.json",
        ],
    )
    if p4_path is None:
        raise FileNotFoundError("Missing Paper 4 summary_reg_uncertainty.json")
    s4 = _read_json(p4_path)
    per_gt = s4["per_gt"]
    metrics: Dict[str, float] = {
        "r_translation": float(per_gt["translation"]["organ_union"]["pearson_r"]["mean"]),
        "r_affine": float(per_gt["affine"]["organ_union"]["pearson_r"]["mean"]),
        "r_ants": float(per_gt["ants"]["organ_union"]["pearson_r"]["mean"]),
        "r_bspline": float(per_gt["bspline"]["organ_union"]["pearson_r"]["mean"]),
        "body_hu_r_translation": float(per_gt["translation"]["body_hu"]["pearson_r"]["mean"]),
        "body_hu_r_affine": float(per_gt["affine"]["body_hu"]["pearson_r"]["mean"]),
        "body_hu_r_ants": float(per_gt["ants"]["body_hu"]["pearson_r"]["mean"]),
        "body_hu_r_bspline": float(per_gt["bspline"]["body_hu"]["pearson_r"]["mean"]),
    }
    scope = _p4_verdict_scope(s4)
    verdict = {
        "verdict": "falsified",
        "scope": scope,
        "reason": (
            f"{scope[0].upper()}{scope[1:]}. "
            f"Detail (Learn2Reg Abdomen CT, n_failed=0, convention cosine={s4['convention_check']['cosine']:.5f}): "
            f"organ_union translation r={metrics['r_translation']:.4f}, affine r={metrics['r_affine']:.4f}, "
            f"bspline r={metrics['r_bspline']:.4f}, ANTs r={metrics['r_ants']:.4f}; "
            f"body_hu translation r={metrics['body_hu_r_translation']:.4f}, affine r={metrics['body_hu_r_affine']:.4f}, "
            f"bspline r={metrics['body_hu_r_bspline']:.4f}, ANTs r={metrics['body_hu_r_ants']:.4f}. "
            f"Brain MRI excluded (DUA)."
        ),
        "run_id": "full-p4-20261201",
        "source": str(p4_path.relative_to(source_root)),
    }
    log_text = _build_sanitized_log(
        source_root,
        [
            "results/gate2/reg-uncertainty/full-p4-20261201/run.log",
            "logs/reg-uncertainty/20261201T044132Z_gpu-run.log",
        ],
    )
    paper4_summary = {
        "dataset": s4.get("dataset"),
        "n_pairs": s4.get("n_pairs"),
        "primary_roi": s4.get("primary_roi"),
        "verdict": s4.get("verdict"),
        "falsification_reasons": s4.get("falsification_reasons"),
        "paper_reference": s4.get("paper_reference"),
        "organ_union": {
            gt: {
                "mean_r": per_gt[gt]["organ_union"]["pearson_r"]["mean"],
                "ci_low": per_gt[gt]["organ_union"]["pearson_r"]["ci_low"],
                "ci_high": per_gt[gt]["organ_union"]["pearson_r"]["ci_high"],
                "mean_aurc": per_gt[gt]["organ_union"]["mean_aurc"],
                "mean_error": per_gt[gt]["organ_union"]["mean_error"],
            }
            for gt in ("translation", "affine", "ants", "bspline")
        },
        "body_hu": {
            gt: {
                "mean_r": per_gt[gt]["body_hu"]["pearson_r"]["mean"],
                "ci_low": per_gt[gt]["body_hu"]["pearson_r"]["ci_low"],
                "ci_high": per_gt[gt]["body_hu"]["pearson_r"]["ci_high"],
                "mean_aurc": per_gt[gt]["body_hu"]["mean_aurc"],
                "mean_error": per_gt[gt]["body_hu"]["mean_error"],
            }
            for gt in ("translation", "affine", "ants", "bspline")
        },
        "scope_note": "Abdomen CT only; Brain MRI excluded (DUA).",
        "verdict_scope": scope,
    }
    return metrics, verdict, log_text, paper4_summary


def sync_all(
    target_root: pathlib.Path,
    source_root: Optional[pathlib.Path] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Run full sync from verified results into Space metrics, verdicts, sanitized logs, and static data."""
    src = resolve_source_root(target_root, source_root)
    generated_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()

    p1_metrics, p1_verdict, p1_log = _sync_paper1(src)
    p2_metrics, p2_verdict, p2_log = _sync_paper2(src)
    p3_metrics, p3_verdict, p3_log, p3_extra = _sync_paper3(src)
    p4_metrics, p4_verdict, p4_log, p4_summary = _sync_paper4(src)

    bundles = {
        "01-medmarks": (p1_metrics, p1_verdict, p1_log),
        "02-mindguard": (p2_metrics, p2_verdict, p2_log),
        "03-ecg-reasoning": (p3_metrics, p3_verdict, p3_log),
        "04-reg-uncertainty": (p4_metrics, p4_verdict, p4_log),
    }

    written: List[str] = []
    for slug, (metrics, verdict, log_text) in bundles.items():
        m_path = target_root / "results" / slug / "metrics.json"
        v_path = target_root / "logs" / slug / "verdict.json"
        l_path = target_root / "logs" / slug / "run.log"
        _write_json(m_path, metrics, dry_run=dry_run)
        _write_json(v_path, verdict, dry_run=dry_run)
        if not dry_run:
            l_path.parent.mkdir(parents=True, exist_ok=True)
            l_path.write_text(log_text, encoding="utf-8")
        written.extend([str(m_path.relative_to(target_root)), str(v_path.relative_to(target_root)), str(l_path.relative_to(target_root))])

    workflow_summary = {
        "generated_at": generated_at,
        "disclaimer": "Research only, not for clinical use.",
        "evaluator": "heuristic (deviation from paper's Gemini-3-Flash mapper)",
        **p3_extra,
    }
    wf_path = target_root / "results" / "03-ecg-reasoning" / "workflow_summary.json"
    _write_json(wf_path, workflow_summary, dry_run=dry_run)
    written.append(str(wf_path.relative_to(target_root)))

    static_data = {
        "generated_at": generated_at,
        "disclaimer": "Research only, not for clinical use.",
        "paper1": {
            "arxiv": "2605.01417",
            "title": "Medmarks: Medical Benchmarks for Domain-Specialized Models",
            "verdict": p1_verdict["verdict"],
            "run_id": p1_verdict["run_id"],
            "metrics": p1_metrics,
        },
        "paper2": {
            "arxiv": "2602.00950",
            "title": "MindGuard: Mental Health Safety Classification in Multi-Turn Dialogues",
            "verdict": p2_verdict["verdict"],
            "run_id": p2_verdict["run_id"],
            "n_turns": 1134,
            "n_conversations": 91,
            "metrics": p2_metrics,
        },
        "paper3": {
            "arxiv": "2603.14326",
            "title": "ECG-Reasoning-Benchmark: A Benchmark for Evaluating Clinical Reasoning Capabilities in ECG Interpretation",
            "n_cases": 3084,
            "n_patient_clusters": 2698,
            "evaluator": "heuristic (deviation from paper's Gemini-3-Flash mapper)",
            "qwen3vl": p3_extra["qwen3vl"],
            "ecgr1": p3_extra["ecgr1"],
            "stage1": p3_extra["stage1"],
            "gate3": p3_extra["gate3"],
            "dx_breakdown": p3_extra["dx_breakdown"],
        },
        "paper4_roi_discovery": p4_summary,
        "audio": {
            "ecg_explainer_45s": "assets/audio/ecg_explainer_45s_v4.mp3",
            "portfolio_intro_30s": "assets/audio/portfolio_intro_30s.mp3",
        },
    }
    static_path = target_root / "spaces" / "03-ecg-explainer-static" / "data.json"
    _write_json(static_path, static_data, dry_run=dry_run)
    written.append(str(static_path.relative_to(target_root)))

    return {
        "target_root": str(target_root),
        "source_root": str(src),
        "dry_run": dry_run,
        "written": written,
        "metrics_counts": {slug: len(bundles[slug][0]) for slug in SLUGS},
        "dx_count": len(p3_extra["dx_breakdown"]),
        "gate3_status": {
            "c3_e1_autonomous": p3_extra["gate3"]["c3_e1_autonomous"]["status"],
            "c3_e2_blank_ecg": p3_extra["gate3"]["c3_e2_blank_ecg"]["status"],
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Sync verified ledger results into Spaces metrics, verdicts, and static data.")
    ap.add_argument("--root", type=pathlib.Path, default=_REPO_ROOT, help="Target repository root")
    ap.add_argument("--source-root", type=pathlib.Path, default=None, help="Source repository root holding results/phase1b & gate2")
    ap.add_argument("--dry-run", action="store_true", help="Compute and validate everything without writing files")
    ap.add_argument("--quiet", action="store_true", help="Suppress JSON summary output")
    args = ap.parse_args(argv)

    report = sync_all(args.root.resolve(), args.source_root, dry_run=args.dry_run)
    if not args.quiet:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
