"""CPU-only extraction of existing Gate 1b/2 ECG runs onto `repro-artifacts` ($0 GPU).

Reads completed predictions from:
- /artifacts/runs/ecg-sharded/full-p3-qwen3vl-20261201/merged_out (3,084 cases)
- /artifacts/runs/ecg-sharded/full-p3-ecgr1-20261201/merged_out (3,084 cases)
- /artifacts/runs/ecg-reasoning/stage1-p3-20261130/work/out (340 cases)

Exports into /artifacts/runs/ecg-extraction/<run_id>/audits/:
- per_case_qwen3vl_full.json
- per_case_ecgr1_full.json
- per_case_qwen3vl_stage1.json
- blinded_grader_audit_n100.csv & .json (n=100, seed=42, 50 Qwen3-VL + 50 ECG-R1, blinded)
- SEALED_grader_audit_key_n100.json (separate unblinding key)
- physician_error_taxonomy_n100.csv & .json (n=100 failed Qwen3-VL chains across 17 dx, seed=42, NO patient_id)
- ecg_stepenv_cached_trajectories_stage1.json (340 Stage 1 cases + mapped actions, NO PHI)
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import csv
import io
import json
import pathlib
import random
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from modal_runners import common as c  # noqa: E402
from modal_runners import run_03_ecg_sharded_modal as sharded  # noqa: E402

DEFAULT_RUN_ID = "extract-p3-existing-20261201"
DEFAULT_QWEN3VL_FULL = "/artifacts/runs/ecg-sharded/full-p3-qwen3vl-20261201/merged_out"
DEFAULT_ECGR1_FULL = "/artifacts/runs/ecg-sharded/full-p3-ecgr1-20261201/merged_out"
DEFAULT_QWEN3VL_STAGE1 = "/artifacts/runs/ecg-reasoning/stage1-p3-20261130/work/out"
DEFAULT_PTBXL_DIR = "/artifacts/datasets/ptb-xl-1.0.3"
CPU_TIMEOUT_S = 1800

BLINDED_AUDIT_COLUMNS: tuple[str, ...] = (
    "audit_id",
    "case_id",
    "ecg_id",
    "diagnosis",
    "step_type",
    "question",
    "ground_truth",
    "model_response",
    "human_verdict",
    "human_notes",
)

TAXONOMY_COLUMNS: tuple[str, ...] = (
    "taxonomy_id",
    "case_id",
    "ecg_id",
    "diagnosis",
    "model",
    "step_type",
    "question",
    "ground_truth",
    "model_response",
    "heuristic_verdict",
    "error_category",
    "clinical_severity",
    "clinical_notes",
)

BLINDED_FORBIDDEN = frozenset({
    "patient_id", "subject_id", "mrn", "dob", "date_of_birth", "ssn",
    "model", "model_name", "heuristic_verdict", "auto_verdict", "grader_verdict",
    "gt_verdict", "correct", "is_correct", "is_parsed",
})
PHI_FORBIDDEN = frozenset({"patient_id", "subject_id", "mrn", "dob", "date_of_birth", "ssn"})


def find_prediction_files(out_root: "str | pathlib.Path") -> Tuple[str, List[pathlib.Path]]:
    """Locate `<model_folder>/ptbxl/<dx>/<id>.json` files deterministically."""
    root = pathlib.Path(out_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Output directory not found: {root}")
    files = sorted(
        (p for p in root.rglob("*.json") if p.is_file() and p.parent.parent.name == "ptbxl"),
        key=lambda p: (p.parent.name, int(p.stem) if p.stem.isdigit() else p.stem),
    )
    if not files:
        raise FileNotFoundError(f"No prediction JSONs found under {root} (expected <folder>/ptbxl/<dx>/<id>.json)")
    folders = {p.parent.parent.parent.relative_to(root).as_posix() for p in files}
    if len(folders) != 1:
        raise ValueError(f"Expected exactly 1 model folder under {root}, found {sorted(folders)}")
    return next(iter(folders)), files


def _gt_to_str(gt: Any) -> str:
    if isinstance(gt, list):
        return ", ".join(str(x) for x in gt)
    return "" if gt is None else str(gt)


def _iter_case_steps(result: Mapping[str, Any]) -> List[Tuple[str, Dict[str, Any], Any]]:
    """Yield `(step_type, step_dict, gt_for_eval)` in exact evaluation order."""
    md = result.get("metadata") or {}
    data = result.get("data") or {}
    steps: List[Tuple[str, Dict[str, Any], Any]] = []

    idq = data.get("initial_diagnostic_question")
    if isinstance(idq, dict):
        dx_label = md.get("dx_label")
        idq_gt = "yes" if dx_label else "no"
        if dx_label is None and idq.get("answer") is not None:
            idq_gt = str(idq["answer"])
        steps.append(("initial_diagnostic_question", idq, idq_gt))

    for loop in data.get("reasoning") or []:
        if not isinstance(loop, dict):
            continue
        for key in ("criterion_selection", "finding_identification", "ecg_grounding", "diagnostic_decision"):
            if key not in loop:
                continue
            item = loop[key]
            if isinstance(item, list):
                for g in item:
                    if isinstance(g, dict):
                        stype = str(g.get("question_type") or key)
                        steps.append((stype, g, g.get("answer", "")))
            elif isinstance(item, dict):
                stype = str(item.get("question_type") or key)
                steps.append((stype, item, item.get("answer", "")))
    return steps


def _classify_verdict(ev: Any, step_type: str, question: str, gt_eval: Any, raw_resp: Any) -> str:
    resp_str = "" if raw_resp is None else str(raw_resp)
    if not resp_str.strip():
        return "unparsed"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ok = bool(ev._validate_step(
            question=question, gt=gt_eval, model_response=resp_str, question_type=step_type,
        ))
    if ok:
        return "correct"
    if "Unable to parse model response:" in buf.getvalue():
        return "unparsed"
    return "incorrect"


def extract_per_case_records(
    paths: List[pathlib.Path],
    folder: str,
    patient_map: Mapping[str, str],
) -> List[Dict[str, Any]]:
    """Compute per-case metrics + attach patient_id + Step1_Accuracy."""
    rows = sharded.upstream_per_case_metrics(paths, folder)
    for r in rows:
        eid = str(r.get("ecg_id"))
        pid = patient_map.get(eid)
        if patient_map and (pid is None or str(pid).strip() == ""):
            raise ValueError(f"Missing patient_id for ecg_id={eid!r} (id={r.get('id')!r})")
        r["patient_id"] = pid
        r["Step1_Accuracy"] = 1.0 if r.get("step1_correct") else 0.0
    return rows


def extract_step_records_and_failed_chains(
    paths: List[pathlib.Path],
    model_label: str,
    ev: Any,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Extract step-level audit records (NO patient_id) and first failed step per failed chain."""
    step_records: List[Dict[str, str]] = []
    failed_chain_first_steps: List[Dict[str, str]] = []
    for p in paths:
        result = json.loads(p.read_text(encoding="utf-8"))
        md = result.get("metadata") or {}
        if md.get("error"):
            continue
        case_id = str(md.get("id"))
        ecg_id = str(md.get("ecg_id"))
        dx = str(md.get("target_dx") or "unknown")
        first_reasoning_failure: Optional[Dict[str, str]] = None
        for step_type, step, gt_eval in _iter_case_steps(result):
            question = str(step.get("question") or "")
            gt_disp = _gt_to_str(step.get("answer", gt_eval))
            raw_resp = step.get("model_response")
            resp_str = "" if raw_resp is None else str(raw_resp)
            verdict = _classify_verdict(ev, step_type, question, gt_eval, raw_resp)
            rec = {
                "case_id": case_id,
                "ecg_id": ecg_id,
                "diagnosis": dx,
                "model": model_label,
                "step_type": step_type,
                "question": question,
                "ground_truth": gt_disp,
                "model_response": resp_str,
                "heuristic_verdict": verdict,
            }
            step_records.append(rec)
            if (
                step_type != "initial_diagnostic_question"
                and verdict != "correct"
                and first_reasoning_failure is None
            ):
                first_reasoning_failure = rec
        if first_reasoning_failure is not None:
            failed_chain_first_steps.append(first_reasoning_failure)
    return step_records, failed_chain_first_steps


def build_blinded_audit(
    qwen_steps: Sequence[Mapping[str, str]],
    ecgr1_steps: Sequence[Mapping[str, str]],
    *,
    n_per_model: int = 50,
    seed: int = 42,
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """Sample n_per_model steps from each model (seed=42) and strictly strip model/verdict/PHI."""
    q_sorted = sorted(qwen_steps, key=lambda r: (r["case_id"], r["step_type"], r["question"]))
    e_sorted = sorted(ecgr1_steps, key=lambda r: (r["case_id"], r["step_type"], r["question"]))
    rng = random.Random(seed)
    picked_q = rng.sample(q_sorted, min(n_per_model, len(q_sorted)))
    picked_e = rng.sample(e_sorted, min(n_per_model, len(e_sorted)))
    combined = [dict(r) for r in picked_q] + [dict(r) for r in picked_e]
    rng.shuffle(combined)

    audit_rows: List[Dict[str, str]] = []
    sealed_items: Dict[str, Dict[str, str]] = {}
    for idx, rec in enumerate(combined, start=1):
        aid = f"AUDIT-{idx:03d}"
        row = {
            "audit_id": aid,
            "case_id": rec["case_id"],
            "ecg_id": rec["ecg_id"],
            "diagnosis": rec["diagnosis"],
            "step_type": rec["step_type"],
            "question": rec["question"],
            "ground_truth": rec["ground_truth"],
            "model_response": rec["model_response"],
            "human_verdict": "",
            "human_notes": "",
        }
        assert not (set(row) & BLINDED_FORBIDDEN), f"Blinded leak: {set(row) & BLINDED_FORBIDDEN}"
        audit_rows.append(row)
        sealed_items[aid] = {
            "case_id": rec["case_id"],
            "ecg_id": rec["ecg_id"],
            "diagnosis": rec["diagnosis"],
            "step_type": rec["step_type"],
            "model": rec["model"],
            "heuristic_verdict": rec["heuristic_verdict"],
        }

    sealed_key = {
        "schema_version": "momen-sealed-audit-key-v1",
        "sample_size": len(audit_rows),
        "seed": seed,
        "model_counts": {"Qwen3-VL-8B": len(picked_q), "ECG-R1-8B-RL": len(picked_e)},
        "items": sealed_items,
    }
    return audit_rows, sealed_key


def build_error_taxonomy(
    failed_chain_steps: Sequence[Mapping[str, str]],
    *,
    sample_size: int = 100,
    seed: int = 42,
) -> List[Dict[str, str]]:
    """Stratified sample across diagnoses of failed Qwen3-VL chains (NO patient_id)."""
    rng = random.Random(seed)
    by_dx: Dict[str, List[Dict[str, str]]] = collections.defaultdict(list)
    for rec in failed_chain_steps:
        by_dx[rec["diagnosis"]].append(dict(rec))
    dxs = sorted(by_dx)
    for dx in dxs:
        by_dx[dx].sort(key=lambda r: (r["case_id"], r["step_type"], r["question"]))
        rng.shuffle(by_dx[dx])

    target = min(sample_size, len(failed_chain_steps))
    selected: List[Dict[str, str]] = []
    while len(selected) < target:
        progressed = False
        for dx in dxs:
            if by_dx[dx] and len(selected) < target:
                selected.append(by_dx[dx].pop(0))
                progressed = True
        if not progressed:
            break
    rng.shuffle(selected)

    rows: List[Dict[str, str]] = []
    for idx, rec in enumerate(selected, start=1):
        row = {
            "taxonomy_id": f"TAX-{idx:03d}",
            "case_id": rec["case_id"],
            "ecg_id": rec["ecg_id"],
            "diagnosis": rec["diagnosis"],
            "model": rec["model"],
            "step_type": rec["step_type"],
            "question": rec["question"],
            "ground_truth": rec["ground_truth"],
            "model_response": rec["model_response"],
            "heuristic_verdict": rec["heuristic_verdict"],
            "error_category": "",
            "clinical_severity": "",
            "clinical_notes": "",
        }
        assert not (set(row) & PHI_FORBIDDEN), f"PHI leak: {set(row) & PHI_FORBIDDEN}"
        rows.append(row)
    return rows


def map_step_response(raw_resp: Any, options: Sequence[str], step_type: str) -> str:
    """Map raw model output to a canonical option when cleanly matched; else return raw text."""
    if not isinstance(raw_resp, str) or not raw_resp.strip():
        return ""
    raw = raw_resp.strip()
    if not options:
        return raw
    norm = re.sub(r"\s+", " ", raw).casefold()
    for opt in options:
        if norm == re.sub(r"\s+", " ", str(opt)).casefold():
            return str(opt)
    stripped = raw.strip("-").strip(".").strip().casefold()
    for opt in options:
        if stripped == str(opt).strip().casefold():
            return str(opt)
    if step_type in ("finding_identification", "diagnostic_decision", "initial_diagnostic_question"):
        low = raw.strip(".").casefold()
        for yn in ("Yes", "No"):
            l_yn = yn.casefold()
            if (
                low == l_yn
                or low.startswith(l_yn)
                or low.startswith(f"**{l_yn}**")
                or low.endswith(l_yn)
                or low.endswith(f"**{l_yn}**")
            ):
                for opt in options:
                    if str(opt).strip().casefold() == l_yn:
                        return str(opt)
    return raw


def _case_to_stepenv_entry(result: Mapping[str, Any]) -> Dict[str, Any]:
    """Convert an upstream prediction JSON to an ecg_stepenv CaseSpec dict (ZERO PHI)."""
    md = result.get("metadata") or {}
    data = result.get("data") or {}
    idq = data.get("initial_diagnostic_question") or {}
    dx_label = md.get("dx_label")
    idq_gt = "Yes" if dx_label else "No"
    if dx_label is None and idq.get("answer") is not None:
        idq_gt = str(idq["answer"])

    loops_out: List[Dict[str, Any]] = []
    for loop in data.get("reasoning") or []:
        if not isinstance(loop, dict):
            continue
        flat_steps: List[Dict[str, Any]] = []
        for key in ("criterion_selection", "finding_identification", "ecg_grounding", "diagnostic_decision"):
            if key not in loop:
                continue
            item = loop[key]
            seq = item if isinstance(item, list) else [item]
            for s in seq:
                if not isinstance(s, dict):
                    continue
                flat_steps.append({
                    "step_type": str(s.get("question_type") or key),
                    "question": str(s.get("question") or ""),
                    "options": [str(o) for o in (s.get("options") or ())],
                    "ground_truth": _gt_to_str(s.get("answer", "")),
                })
        if flat_steps:
            loops_out.append({"steps": flat_steps})

    return {
        "case_id": str(md.get("id")),
        "ecg_id": str(md.get("ecg_id")),
        "dx": str(md.get("target_dx")),
        "dx_label": bool(dx_label) if dx_label is not None else None,
        "is_synthetic": False,
        "initial_diagnostic_question": {
            "question": str(idq.get("question") or ""),
            "options": [str(o) for o in (idq.get("options") or ("Yes", "No"))],
            "ground_truth": idq_gt,
        },
        "reasoning": loops_out,
    }


def _extract_mapped_actions(result: Mapping[str, Any]) -> List[str]:
    """Extract ordered mapped answers matching CaseSpec.reasoning_steps."""
    data = result.get("data") or {}
    actions: List[str] = []
    for loop in data.get("reasoning") or []:
        if not isinstance(loop, dict):
            continue
        for key in ("criterion_selection", "finding_identification", "ecg_grounding", "diagnostic_decision"):
            if key not in loop:
                continue
            item = loop[key]
            seq = item if isinstance(item, list) else [item]
            for s in seq:
                if not isinstance(s, dict):
                    continue
                stype = str(s.get("question_type") or key)
                opts = [str(o) for o in (s.get("options") or ())]
                actions.append(map_step_response(s.get("model_response"), opts, stype))
    return actions


def build_stepenv_cached_trajectories(
    stage1_paths: Sequence[pathlib.Path],
    qwen_full_paths: Sequence[pathlib.Path],
    ecgr1_full_paths: Sequence[pathlib.Path],
) -> Dict[str, Any]:
    """Build ecg_stepenv_cached_trajectories_stage1.json with ZERO PHI."""
    def _index_by_id(paths: Sequence[pathlib.Path]) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for p in paths:
            doc = json.loads(p.read_text(encoding="utf-8"))
            cid = str((doc.get("metadata") or {}).get("id"))
            out[cid] = doc
        return out

    qwen_by_id = _index_by_id(qwen_full_paths)
    ecgr1_by_id = _index_by_id(ecgr1_full_paths)

    cases: List[Dict[str, Any]] = []
    qwen_traj: Dict[str, List[str]] = {}
    ecgr1_traj: Dict[str, List[str]] = {}
    dxs: set[str] = set()

    for p in stage1_paths:
        s1_doc = json.loads(p.read_text(encoding="utf-8"))
        case_entry = _case_to_stepenv_entry(s1_doc)
        cid = case_entry["case_id"]
        cases.append(case_entry)
        dxs.add(case_entry["dx"])
        q_doc = qwen_by_id.get(cid, s1_doc)
        e_doc = ecgr1_by_id.get(cid)
        qwen_traj[cid] = _extract_mapped_actions(q_doc)
        if e_doc is not None:
            ecgr1_traj[cid] = _extract_mapped_actions(e_doc)

    return {
        "schema_version": "ecg-stepenv-cached-stage1-v1",
        "source": DEFAULT_RUN_ID,
        "n_cases": len(cases),
        "diagnoses_covered": sorted(dxs),
        "cases": cases,
        "models": {
            "Qwen3-VL-8B": qwen_traj,
            "ECG-R1-8B-RL": ecgr1_traj,
        },
    }


def _write_csv(path: pathlib.Path, columns: Sequence[str], rows: Sequence[Mapping[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in columns})


def run_extraction_local(
    *,
    run_id: str,
    artifacts_root: "str | pathlib.Path",
    qwen3vl_full_dir: "str | pathlib.Path",
    ecgr1_full_dir: "str | pathlib.Path",
    qwen3vl_stage1_dir: "str | pathlib.Path",
    ptbxl_dir: "str | pathlib.Path",
    ensure_installed=sharded.ensure_upstream_installed,
) -> Dict[str, Any]:
    """Run all Gate 3 CPU extractions and write into <artifacts_root>/runs/ecg-extraction/<run_id>/audits/."""
    run_dir = c.run_dir_for("ecg-extraction", run_id, artifacts_root)
    audits_dir = run_dir / "audits"
    audits_dir.mkdir(parents=True, exist_ok=True)

    if ensure_installed is not None:
        err = ensure_installed(run_dir / "upstream")
        if err:
            raise RuntimeError(f"upstream install failed: {err}")

    from ecg_reasoning_benchmark.evaluators import get_evaluator_cls  # type: ignore

    ev_cls = get_evaluator_cls("heuristic")
    ev = ev_cls(ev_cls.parse_arguments([]))

    pmap = sharded.load_patient_map(str(ptbxl_dir))
    if not pmap:
        raise RuntimeError(f"Empty patient_map loaded from {ptbxl_dir}")

    q_folder, q_paths = find_prediction_files(qwen3vl_full_dir)
    e_folder, e_paths = find_prediction_files(ecgr1_full_dir)
    s_folder, s_paths = find_prediction_files(qwen3vl_stage1_dir)

    pc_qwen_full = extract_per_case_records(q_paths, q_folder, pmap)
    pc_ecgr1_full = extract_per_case_records(e_paths, e_folder, pmap)
    pc_qwen_stage1 = extract_per_case_records(s_paths, s_folder, pmap)

    (audits_dir / "per_case_qwen3vl_full.json").write_text(
        json.dumps(pc_qwen_full, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (audits_dir / "per_case_ecgr1_full.json").write_text(
        json.dumps(pc_ecgr1_full, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (audits_dir / "per_case_qwen3vl_stage1.json").write_text(
        json.dumps(pc_qwen_stage1, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    q_steps, q_failed_chains = extract_step_records_and_failed_chains(q_paths, "Qwen3-VL-8B", ev)
    e_steps, _ = extract_step_records_and_failed_chains(e_paths, "ECG-R1-8B-RL", ev)

    audit_rows, sealed_key = build_blinded_audit(q_steps, e_steps, n_per_model=50, seed=42)
    _write_csv(audits_dir / "blinded_grader_audit_n100.csv", BLINDED_AUDIT_COLUMNS, audit_rows)
    (audits_dir / "blinded_grader_audit_n100.json").write_text(
        json.dumps(audit_rows, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (audits_dir / "SEALED_grader_audit_key_n100.json").write_text(
        json.dumps(sealed_key, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    taxonomy_rows = build_error_taxonomy(q_failed_chains, sample_size=100, seed=42)
    _write_csv(audits_dir / "physician_error_taxonomy_n100.csv", TAXONOMY_COLUMNS, taxonomy_rows)
    (audits_dir / "physician_error_taxonomy_n100.json").write_text(
        json.dumps(taxonomy_rows, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    stepenv_cache = build_stepenv_cached_trajectories(s_paths, q_paths, e_paths)
    (audits_dir / "ecg_stepenv_cached_trajectories_stage1.json").write_text(
        json.dumps(stepenv_cache, indent=2) + "\n", encoding="utf-8"
    )

    manifest = {
        "run_id": run_id,
        "extracted_at": c.utc_now(),
        "patient_map_size": len(pmap),
        "counts": {
            "per_case_qwen3vl_full": len(pc_qwen_full),
            "per_case_ecgr1_full": len(pc_ecgr1_full),
            "per_case_qwen3vl_stage1": len(pc_qwen_stage1),
            "qwen3vl_steps": len(q_steps),
            "ecgr1_steps": len(e_steps),
            "qwen3vl_failed_chains": len(q_failed_chains),
            "blinded_audit_rows": len(audit_rows),
            "blinded_audit_model_counts": sealed_key["model_counts"],
            "error_taxonomy_rows": len(taxonomy_rows),
            "error_taxonomy_dx_count": len({r["diagnosis"] for r in taxonomy_rows}),
            "stepenv_stage1_cases": stepenv_cache["n_cases"],
            "stepenv_qwen3vl_trajectories": len(stepenv_cache["models"]["Qwen3-VL-8B"]),
            "stepenv_ecgr1_trajectories": len(stepenv_cache["models"]["ECG-R1-8B-RL"]),
        },
        "audits_dir": str(audits_dir),
    }
    (run_dir / "extraction_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    c.write_completed_marker(run_dir, 0, run_id)
    return manifest


def build_app():
    """Ephemeral CPU-only Modal app mounting repro-artifacts (ZERO GPU)."""
    modal = c.load_modal()
    packages = c.load_requirements(c.ROOT / sharded.REQUIREMENTS_FILE)
    image = (
        modal.Image.debian_slim(python_version=c.container_python_version())
        .apt_install("git", "wget", "unzip")
        .pip_install("uv", "torch==2.6.0", "torchvision==0.21.0", *packages)
    )
    image = c.targeted_local_mounts(image, sharded.REQUIREMENTS_FILE)
    app = modal.App("hack-hf-neurips-repro-ecg-extract-cpu")
    vol = modal.Volume.from_name(c.ARTIFACTS_VOLUME, create_if_missing=True)

    @app.function(
        image=image,
        timeout=CPU_TIMEOUT_S,
        retries=0,
        serialized=True,
        volumes={c.ARTIFACTS_MOUNT: vol},
    )
    def extract_remote(
        run_id: str,
        qwen3vl_full_dir: str,
        ecgr1_full_dir: str,
        qwen3vl_stage1_dir: str,
        ptbxl_dir: str,
    ) -> Dict[str, Any]:
        vol.reload()
        try:
            manifest = run_extraction_local(
                run_id=run_id,
                artifacts_root=c.ARTIFACTS_MOUNT,
                qwen3vl_full_dir=qwen3vl_full_dir,
                ecgr1_full_dir=ecgr1_full_dir,
                qwen3vl_stage1_dir=qwen3vl_stage1_dir,
                ptbxl_dir=ptbxl_dir,
            )
        finally:
            commit_errors = c.commit_volumes({c.ARTIFACTS_VOLUME: vol})
        manifest["commit_errors"] = commit_errors
        return manifest

    return app, extract_remote


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="CPU-only Gate 3 extraction from existing ECG runs ($0 GPU).")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--confirm-cpu", action="store_true")
    ap.add_argument("--run-id", default=DEFAULT_RUN_ID)
    ap.add_argument("--qwen3vl-full-dir", default=DEFAULT_QWEN3VL_FULL)
    ap.add_argument("--ecgr1-full-dir", default=DEFAULT_ECGR1_FULL)
    ap.add_argument("--qwen3vl-stage1-dir", default=DEFAULT_QWEN3VL_STAGE1)
    ap.add_argument("--ptbxl-dir", default=DEFAULT_PTBXL_DIR)
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not args.confirm_cpu or args.dry_run:
        print(json.dumps({
            "mode": "dry-run",
            "gpu": None,
            "timeout_s": CPU_TIMEOUT_S,
            "run_id": args.run_id,
            "inputs": {
                "qwen3vl_full_dir": args.qwen3vl_full_dir,
                "ecgr1_full_dir": args.ecgr1_full_dir,
                "qwen3vl_stage1_dir": args.qwen3vl_stage1_dir,
                "ptbxl_dir": args.ptbxl_dir,
            },
        }, indent=2, sort_keys=True))
        return 0
    app, extract_remote = build_app()
    with app.run():
        manifest = extract_remote.remote(
            args.run_id,
            args.qwen3vl_full_dir,
            args.ecgr1_full_dir,
            args.qwen3vl_stage1_dir,
            args.ptbxl_dir,
        )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
