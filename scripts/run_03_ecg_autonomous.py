"""Autonomous rollout engine & blank-ECG control for Paper 3 (arXiv:2603.14326v2).

Implements TMLR extensions not present in upstream `Jwoo5/ecg-reasoning-benchmark`:
1. Primary Endpoint E1: Autonomous (non-teacher-forced) multi-turn rollout where
   each turn receives ONLY the model's OWN prior responses (zero ground-truth
   leakage), alongside a matched `teacher_forced` mode for side-by-side
   step-accuracy comparison (unconditional and conditional on prior steps).
2. Primary Endpoint E2: Blank-ECG visual control generator producing matched-
   dimension/DPI solid-white ECG images so the identical prompt pipeline can
   test image dependence vs text priors on Step-1 accuracy and Depth (0-4).

Denominator policy (docs/CONTRACTS.md): failed, empty, and unmapped model
outputs ALWAYS remain in the denominator (counted as incorrect and tracked via
`unmapped_count` / `coverage`).
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import json
import pathlib
import re
from typing import Any, Callable, Mapping, Sequence

from PIL import Image

GROUNDING_STEP_TYPES = frozenset({
    "ecg_grounding",
    "lead_grounding",
    "wave_grounding",
    "measurement_grounding",
})

ModelFn = Callable[[list[dict[str, str]], str | None, dict[str, Any]], str]
ParserFn = Callable[[str, Sequence[str] | None], tuple[str | None, bool]]


@dataclasses.dataclass(frozen=True)
class ReasoningStep:
    """One question-answer step inside a reasoning loop."""

    step_type: str
    question: str
    ground_truth: str
    options: tuple[str, ...] = ()
    step_id: str | None = None


@dataclasses.dataclass(frozen=True)
class ReasoningLoop:
    """One clinical finding verification loop (up to 4 canonical stages)."""

    loop_idx: int
    steps: tuple[ReasoningStep, ...]


@dataclasses.dataclass(frozen=True)
class EcgCase:
    """Normalized ECG reasoning benchmark case."""

    case_id: str
    patient_id: str
    ecg_id: str
    diagnosis: str
    image_path: str | None
    idq_question: str | None
    idq_ground_truth: str | None
    idq_options: tuple[str, ...]
    loops: tuple[ReasoningLoop, ...]


@dataclasses.dataclass(frozen=True)
class StepRecord:
    """Outcome of a single prompted turn (reasoning step or IDQ)."""

    case_id: str
    patient_id: str
    ecg_id: str
    diagnosis: str
    mode: str
    condition: str
    loop_idx: int
    step_idx: int
    global_step_idx: int
    step_type: str
    history_turns: tuple[dict[str, str], ...]
    model_response: str
    parsed_answer: str | None
    ground_truth: str
    is_parsed: bool
    correct: bool
    prior_chain_correct: bool


@dataclasses.dataclass(frozen=True)
class CaseResult:
    """Per-case summary for E1/E2 and patient-clustered statistical analysis."""

    case_id: str
    patient_id: str
    ecg_id: str
    diagnosis: str
    mode: str
    condition: str
    ida_correct: bool | None
    ida_parsed: bool | None
    step1_correct: bool
    completion_hard: bool
    completion_soft: float
    depth: float
    depth_loop_count: int
    final_decision_correct: bool
    total_steps: int
    correct_steps: int
    unmapped_steps: int
    steps: tuple[StepRecord, ...]


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).casefold()


def default_parse_answer(
    response: str,
    options: Sequence[str] | None = None,
) -> tuple[str | None, bool]:
    """Map a free-form model response to one of `options` (or stripped text).

    Returns `(mapped_answer, is_parsed)`. Empty or unmappable responses return
    `(None, False)` so callers keep them in the denominator as incorrect.
    """
    if not isinstance(response, str) or not response.strip():
        return None, False

    raw = response.strip()
    if not options:
        return raw, True

    norm_raw = _normalize_text(raw)
    opt_norms = [(_normalize_text(opt), opt) for opt in options]

    # 1. Exact full-string match.
    for norm_opt, opt in opt_norms:
        if norm_raw == norm_opt:
            return opt, True

    # 2. Explicit answer tag or option letter prefix (e.g. "Answer: B", "(A)", "A.").
    letter_match = re.match(
        r"^(?:answer\s*[:\-]\s*)?\(?([A-Za-z])\)?(?:[\.\)\:\-\s]|$)",
        raw,
        flags=re.IGNORECASE,
    )
    if letter_match:
        idx = ord(letter_match.group(1).upper()) - ord("A")
        if 0 <= idx < len(options):
            # Only treat bare leading letter as an option selector when the rest
            # is empty, punctuation, or matches that option (avoid "Yes" -> 'Y').
            trailing = raw[letter_match.end():].strip()
            if (
                len(letter_match.group(1)) == 1
                and (
                    raw.upper().startswith(("A.", "B.", "C.", "D.", "E.", "A)", "B)", "C)", "D)", "E)", "(A)", "(B)", "(C)", "(D)", "(E)"))
                    or re.match(r"^answer\s*[:\-]\s*[A-E]\b", raw, flags=re.IGNORECASE)
                    or raw.strip().upper() in {"A", "B", "C", "D", "E"}
                )
            ):
                if not trailing or _normalize_text(trailing) == opt_norms[idx][0]:
                    return options[idx], True
                if re.match(r"^(?:answer\s*[:\-]\s*)?\(?[A-E]\)?[\.\)\:\-\s]", raw, flags=re.IGNORECASE):
                    return options[idx], True

    # 3. Check for "Answer: <option>" suffix.
    ans_line = re.search(r"(?:final\s+)?answer\s*[:\-]\s*(.+)$", raw, flags=re.IGNORECASE | re.MULTILINE)
    if ans_line:
        candidate = _normalize_text(ans_line.group(1).rstrip("."))
        for norm_opt, opt in opt_norms:
            if candidate == norm_opt:
                return opt, True

    # 4. Unique option substring match at word boundaries.
    hits: list[str] = []
    for norm_opt, opt in opt_norms:
        if not norm_opt:
            continue
        pattern = r"(?<!\w)" + re.escape(norm_opt) + r"(?!\w)"
        if re.search(pattern, norm_raw):
            hits.append(opt)
    if len(hits) == 1:
        return hits[0], True

    return None, False


def _extract_step(step_dict: Mapping[str, Any]) -> ReasoningStep:
    step_type = str(step_dict.get("step_type") or step_dict.get("type") or step_dict.get("question_type") or "reasoning")
    question = str(step_dict.get("question") or step_dict.get("prompt") or "")
    gt = step_dict.get("ground_truth")
    if gt is None:
        gt = step_dict.get("answer")
    if gt is None:
        gt = step_dict.get("gt")
    options_raw = step_dict.get("options") or step_dict.get("choices") or ()
    options = tuple(str(o) for o in options_raw)
    step_id = step_dict.get("step_id")
    return ReasoningStep(
        step_type=step_type,
        question=question,
        ground_truth="" if gt is None else str(gt),
        options=options,
        step_id=None if step_id is None else str(step_id),
    )


def parse_ptbxl_case(raw: Mapping[str, Any]) -> EcgCase:
    """Normalize a raw JSONL record into an `EcgCase`."""
    case_id = str(raw.get("case_id") or raw.get("id") or raw.get("sample_id") or "")
    ecg_id = str(raw.get("ecg_id") or raw.get("record_id") or case_id)
    patient_id = str(raw.get("patient_id") or raw.get("subject_id") or ecg_id or case_id)
    diagnosis = str(raw.get("dx") or raw.get("dx_label") or raw.get("diagnosis") or "unknown")
    image_path = raw.get("image_path") or raw.get("ecg_path") or raw.get("image")
    image_path_str = None if image_path is None else str(image_path)

    idq = raw.get("initial_diagnostic_question")
    idq_q: str | None = None
    idq_gt: str | None = None
    idq_opts: tuple[str, ...] = ()
    if isinstance(idq, Mapping):
        idq_q = str(idq.get("question") or idq.get("prompt") or "")
        gt_val = idq.get("ground_truth", idq.get("answer", idq.get("gt")))
        idq_gt = None if gt_val is None else str(gt_val)
        idq_opts = tuple(str(o) for o in (idq.get("options") or idq.get("choices") or ("Yes", "No")))

    raw_loops = raw.get("reasoning") or raw.get("loops") or ()
    loops: list[ReasoningLoop] = []
    if isinstance(raw_loops, Sequence):
        # Support either list of loop-dicts/step-lists OR a single flat list of steps.
        if raw_loops and isinstance(raw_loops[0], Mapping) and "steps" not in raw_loops[0] and "reasoning" not in raw_loops[0]:
            steps = tuple(_extract_step(s) for s in raw_loops)
            loops.append(ReasoningLoop(loop_idx=0, steps=steps))
        else:
            for idx, loop_item in enumerate(raw_loops):
                if isinstance(loop_item, Mapping):
                    step_seq = loop_item.get("steps") or loop_item.get("reasoning") or ()
                elif isinstance(loop_item, Sequence):
                    step_seq = loop_item
                else:
                    continue
                steps = tuple(_extract_step(s) for s in step_seq)
                if steps:
                    loops.append(ReasoningLoop(loop_idx=idx, steps=steps))

    return EcgCase(
        case_id=case_id,
        patient_id=patient_id,
        ecg_id=ecg_id,
        diagnosis=diagnosis,
        image_path=image_path_str,
        idq_question=idq_q,
        idq_ground_truth=idq_gt,
        idq_options=idq_opts,
        loops=tuple(loops),
    )


def load_cases_jsonl(path: str | pathlib.Path) -> list[EcgCase]:
    """Load `EcgCase` records from a JSONL file."""
    cases: list[EcgCase] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            cases.append(parse_ptbxl_case(json.loads(text)))
    return cases


def compute_loop_depth(
    loop: ReasoningLoop,
    step_correct: Sequence[bool],
    grounding_types: frozenset[str] = GROUNDING_STEP_TYPES,
) -> tuple[float, bool]:
    """Compute Paper 3 loop depth on `[0, 4]` for a single reasoning loop.

    Matches upstream `evaluator.py` (L522-528): only loops containing at least
    one grounding step contribute to Depth (`counts_for_depth = True`). Depth
    equals the number of consecutive correct steps from the start of the loop,
    capped at 4.0.
    """
    has_grounding = any(s.step_type in grounding_types for s in loop.steps)
    if not has_grounding:
        return 0.0, False
    consecutive = 0
    for ok in step_correct:
        if ok:
            consecutive += 1
        else:
            break
    return float(min(4, consecutive)), True


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 16)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def generate_blank_ecg_from_spec(
    width: int,
    height: int,
    out_path: str | pathlib.Path,
    *,
    dpi: tuple[float, float] | tuple[int, int] | None = (100, 100),
    mode: str = "RGB",
    color: tuple[int, int, int] | int = (255, 255, 255),
) -> dict[str, Any]:
    """Generate a solid-white blank ECG control image with exact size & DPI."""
    if width <= 0 or height <= 0:
        raise ValueError(f"width and height must be positive, got {(width, height)}")
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fill: Any = color
    if mode == "L" and isinstance(color, tuple):
        fill = int(round(sum(color[:3]) / 3.0))
    img = Image.new(mode, (int(width), int(height)), fill)

    save_kwargs: dict[str, Any] = {}
    if dpi is not None:
        save_kwargs["dpi"] = (float(dpi[0]), float(dpi[1]))
    img.save(out, **save_kwargs)

    return {
        "blank_path": str(out),
        "width": int(width),
        "height": int(height),
        "dpi": None if dpi is None else [float(dpi[0]), float(dpi[1])],
        "mode": mode,
        "sha256": _sha256_file(out),
    }


def generate_blank_ecg_image(
    source_path: str | pathlib.Path,
    out_path: str | pathlib.Path,
    *,
    color: tuple[int, int, int] | int = (255, 255, 255),
) -> dict[str, Any]:
    """Create a blank white image matching `source_path`'s exact dimensions, mode, and DPI."""
    src = pathlib.Path(source_path)
    if not src.is_file():
        raise FileNotFoundError(f"source ECG image not found: {src}")
    with Image.open(src) as im:
        width, height = im.size
        mode = im.mode if im.mode in {"RGB", "L", "RGBA"} else "RGB"
        raw_dpi = im.info.get("dpi")
        dpi: tuple[float, float] | None = None
        if isinstance(raw_dpi, (tuple, list)) and len(raw_dpi) >= 2:
            dpi = (float(raw_dpi[0]), float(raw_dpi[1]))

    meta = generate_blank_ecg_from_spec(
        width,
        height,
        out_path,
        dpi=dpi,
        mode=mode,
        color=color,
    )
    meta["source_path"] = str(src)
    return meta


def generate_blank_ecg_batch(
    image_paths: Sequence[str | pathlib.Path],
    out_dir: str | pathlib.Path,
) -> dict[str, dict[str, Any]]:
    """Generate blank white matched controls for a sequence of ECG image paths."""
    out_root = pathlib.Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict[str, Any]] = {}
    for idx, src in enumerate(image_paths):
        src_p = pathlib.Path(src)
        suffix = src_p.suffix if src_p.suffix else ".png"
        dest = out_root / f"blank_{idx:05d}_{src_p.stem}{suffix}"
        manifest[str(src_p)] = generate_blank_ecg_image(src_p, dest)
    return manifest


def _format_turn_question(step: ReasoningStep) -> str:
    if not step.options:
        return step.question
    opts = "\n".join(f"{chr(65 + i)}. {opt}" for i, opt in enumerate(step.options))
    return f"{step.question}\nOptions:\n{opts}"


def run_case(
    case: EcgCase,
    model_fn: ModelFn,
    *,
    mode: str = "autonomous",
    condition: str = "real_ecg",
    image_override: str | None = None,
    parser_fn: ParserFn = default_parse_answer,
    include_idq_in_reasoning_history: bool = False,
) -> CaseResult:
    """Execute one ECG case in `autonomous` or `teacher_forced` mode.

    In `autonomous` mode, prior assistant turns contain ONLY the model's own
    responses (`model_response`). Ground truth is NEVER inserted into prompts.
    In `teacher_forced` mode, prior assistant turns for reasoning steps receive
    `step.ground_truth` (replicating upstream `inference.py` `default` mode).
    """
    if mode not in {"autonomous", "teacher_forced"}:
        raise ValueError(f"mode must be 'autonomous' or 'teacher_forced', got {mode!r}")
    if condition not in {"real_ecg", "blank_ecg"}:
        raise ValueError(f"condition must be 'real_ecg' or 'blank_ecg', got {condition!r}")

    effective_image = image_override if image_override is not None else case.image_path
    history: list[dict[str, str]] = []

    ida_correct: bool | None = None
    ida_parsed: bool | None = None
    if case.idq_question is not None and case.idq_ground_truth is not None:
        idq_step = ReasoningStep(
            step_type="initial_diagnostic_question",
            question=case.idq_question,
            ground_truth=case.idq_ground_truth,
            options=case.idq_options,
        )
        idq_prompt = _format_turn_question(idq_step)
        idq_messages = [{"role": "user", "content": idq_prompt}]
        idq_resp = model_fn(
            idq_messages,
            effective_image,
            {
                "case_id": case.case_id,
                "patient_id": case.patient_id,
                "dx": case.diagnosis,
                "mode": mode,
                "condition": condition,
                "step_type": "initial_diagnostic_question",
                "loop_idx": -1,
                "step_idx": 0,
            },
        )
        idq_mapped, idq_is_parsed = parser_fn(idq_resp, case.idq_options)
        ida_parsed = idq_is_parsed
        ida_correct = bool(
            idq_is_parsed
            and idq_mapped is not None
            and _normalize_text(idq_mapped) == _normalize_text(case.idq_ground_truth)
        )
        if include_idq_in_reasoning_history:
            history.append({"role": "user", "content": idq_prompt})
            # Per upstream inference.py L894-905, IDQ never injects GT.
            history.append({"role": "assistant", "content": str(idq_resp)})

    step_records: list[StepRecord] = []
    prior_all_correct = True
    global_idx = 0
    depth_values: list[float] = []
    final_decision_correct = False

    for loop in case.loops:
        loop_correct_flags: list[bool] = []
        for s_idx, step in enumerate(loop.steps):
            prompt_text = _format_turn_question(step)
            messages = [*history, {"role": "user", "content": prompt_text}]
            meta = {
                "case_id": case.case_id,
                "patient_id": case.patient_id,
                "dx": case.diagnosis,
                "mode": mode,
                "condition": condition,
                "step_type": step.step_type,
                "loop_idx": loop.loop_idx,
                "step_idx": s_idx,
                "global_step_idx": global_idx,
            }
            raw_resp = model_fn(messages, effective_image, meta)
            raw_resp_str = "" if raw_resp is None else str(raw_resp)
            mapped, is_parsed = parser_fn(raw_resp_str, step.options)
            is_correct = bool(
                is_parsed
                and mapped is not None
                and _normalize_text(mapped) == _normalize_text(step.ground_truth)
            )

            step_records.append(
                StepRecord(
                    case_id=case.case_id,
                    patient_id=case.patient_id,
                    ecg_id=case.ecg_id,
                    diagnosis=case.diagnosis,
                    mode=mode,
                    condition=condition,
                    loop_idx=loop.loop_idx,
                    step_idx=s_idx,
                    global_step_idx=global_idx,
                    step_type=step.step_type,
                    history_turns=tuple(dict(m) for m in messages),
                    model_response=raw_resp_str,
                    parsed_answer=mapped,
                    ground_truth=step.ground_truth,
                    is_parsed=is_parsed,
                    correct=is_correct,
                    prior_chain_correct=prior_all_correct,
                )
            )

            # Update prompt history strictly according to rollout mode.
            history.append({"role": "user", "content": prompt_text})
            if mode == "autonomous":
                history.append({"role": "assistant", "content": raw_resp_str})
            else:
                history.append({"role": "assistant", "content": step.ground_truth})

            loop_correct_flags.append(is_correct)
            prior_all_correct = prior_all_correct and is_correct
            final_decision_correct = is_correct
            global_idx += 1

        loop_depth, counts_for_depth = compute_loop_depth(loop, loop_correct_flags)
        if counts_for_depth:
            depth_values.append(loop_depth)

    total_steps = len(step_records)
    correct_steps = sum(1 for r in step_records if r.correct)
    unmapped_steps = sum(1 for r in step_records if not r.is_parsed)
    step1_correct = step_records[0].correct if step_records else bool(ida_correct)
    completion_hard = (total_steps > 0) and all(r.correct for r in step_records)
    completion_soft = (correct_steps / total_steps) if total_steps > 0 else 0.0
    mean_depth = (sum(depth_values) / len(depth_values)) if depth_values else 0.0

    # If the final loop ends with a diagnostic_decision step, track it explicitly;
    # otherwise fall back to the last step in the final loop.
    decision_steps = [r for r in step_records if r.step_type == "diagnostic_decision"]
    if decision_steps:
        final_decision_correct = decision_steps[-1].correct

    return CaseResult(
        case_id=case.case_id,
        patient_id=case.patient_id,
        ecg_id=case.ecg_id,
        diagnosis=case.diagnosis,
        mode=mode,
        condition=condition,
        ida_correct=ida_correct,
        ida_parsed=ida_parsed,
        step1_correct=step1_correct,
        completion_hard=completion_hard,
        completion_soft=completion_soft,
        depth=mean_depth,
        depth_loop_count=len(depth_values),
        final_decision_correct=final_decision_correct,
        total_steps=total_steps,
        correct_steps=correct_steps,
        unmapped_steps=unmapped_steps,
        steps=tuple(step_records),
    )


def summarize_rollout(
    results: Sequence[CaseResult],
    *,
    small_support_threshold: int = 20,
) -> dict[str, Any]:
    """Aggregate case-level, step-level (conditional & unconditional), and per-dx metrics."""
    n_cases = len(results)
    if n_cases == 0:
        return {
            "n_cases": 0,
            "n_patients": 0,
            "completion_hard": 0.0,
            "completion_soft": 0.0,
            "final_rda": 0.0,
            "step1_accuracy": 0.0,
            "ida": None,
            "depth": 0.0,
            "total_steps": 0,
            "unmapped_steps": 0,
            "unmapped_rate": 0.0,
            "coverage": 0.0,
            "step_metrics": {},
            "per_diagnosis": {},
        }

    patients = {r.patient_id for r in results}
    ida_vals = [r.ida_correct for r in results if r.ida_correct is not None]
    depth_vals = [r.depth for r in results if r.depth_loop_count > 0]
    total_steps = sum(r.total_steps for r in results)
    unmapped_steps = sum(r.unmapped_steps for r in results)

    by_step_type: dict[str, list[StepRecord]] = collections.defaultdict(list)
    by_dx: dict[str, list[CaseResult]] = collections.defaultdict(list)
    for res in results:
        by_dx[res.diagnosis].append(res)
        for st in res.steps:
            by_step_type[st.step_type].append(st)

    step_metrics: dict[str, dict[str, Any]] = {}
    for stype, recs in sorted(by_step_type.items()):
        cond_recs = [r for r in recs if r.prior_chain_correct]
        step_metrics[stype] = {
            "total": len(recs),
            "correct": sum(1 for r in recs if r.correct),
            "unconditional_accuracy": sum(1 for r in recs if r.correct) / len(recs),
            "conditional_total": len(cond_recs),
            "conditional_correct": sum(1 for r in cond_recs if r.correct),
            "conditional_accuracy": (
                sum(1 for r in cond_recs if r.correct) / len(cond_recs)
                if cond_recs
                else None
            ),
            "unmapped_count": sum(1 for r in recs if not r.is_parsed),
        }

    per_dx: dict[str, dict[str, Any]] = {}
    for dx, dx_res in sorted(by_dx.items()):
        n_dx = len(dx_res)
        dx_depth = [r.depth for r in dx_res if r.depth_loop_count > 0]
        per_dx[dx] = {
            "n_cases": n_dx,
            "n_patients": len({r.patient_id for r in dx_res}),
            "small_support": n_dx < small_support_threshold,
            "completion_hard": sum(1 for r in dx_res if r.completion_hard) / n_dx,
            "final_rda": sum(1 for r in dx_res if r.final_decision_correct) / n_dx,
            "step1_accuracy": sum(1 for r in dx_res if r.step1_correct) / n_dx,
            "depth": (sum(dx_depth) / len(dx_depth)) if dx_depth else 0.0,
        }

    return {
        "n_cases": n_cases,
        "n_patients": len(patients),
        "mode": results[0].mode,
        "condition": results[0].condition,
        "completion_hard": sum(1 for r in results if r.completion_hard) / n_cases,
        "completion_soft": sum(r.completion_soft for r in results) / n_cases,
        "final_rda": sum(1 for r in results if r.final_decision_correct) / n_cases,
        "step1_accuracy": sum(1 for r in results if r.step1_correct) / n_cases,
        "ida": (sum(1 for x in ida_vals if x) / len(ida_vals)) if ida_vals else None,
        "depth": (sum(depth_vals) / len(depth_vals)) if depth_vals else 0.0,
        "total_steps": total_steps,
        "unmapped_steps": unmapped_steps,
        "unmapped_rate": (unmapped_steps / total_steps) if total_steps else 0.0,
        "coverage": ((total_steps - unmapped_steps) / total_steps) if total_steps else 0.0,
        "step_metrics": step_metrics,
        "per_diagnosis": per_dx,
    }


def run_rollout(
    cases: Sequence[EcgCase],
    model_fn: ModelFn,
    *,
    mode: str = "autonomous",
    condition: str = "real_ecg",
    blank_image_map: Mapping[str, str] | None = None,
    parser_fn: ParserFn = default_parse_answer,
    include_idq_in_reasoning_history: bool = False,
) -> dict[str, Any]:
    """Run all `cases` under `mode` and `condition`, returning results + summary."""
    results: list[CaseResult] = []
    for case in cases:
        img_override = None
        if condition == "blank_ecg" and case.image_path is not None:
            if blank_image_map is None or case.image_path not in blank_image_map:
                raise KeyError(
                    f"blank_ecg condition requires blank_image_map entry for {case.image_path!r}"
                )
            img_override = blank_image_map[case.image_path]
        results.append(
            run_case(
                case,
                model_fn,
                mode=mode,
                condition=condition,
                image_override=img_override,
                parser_fn=parser_fn,
                include_idq_in_reasoning_history=include_idq_in_reasoning_history,
            )
        )
    return {
        "summary": summarize_rollout(results),
        "cases": results,
    }


def compare_teacher_forced_vs_autonomous(
    cases: Sequence[EcgCase],
    model_fn: ModelFn,
    *,
    condition: str = "real_ecg",
    blank_image_map: Mapping[str, str] | None = None,
    parser_fn: ParserFn = default_parse_answer,
) -> dict[str, Any]:
    """Run matched `teacher_forced` and `autonomous` rollouts and compute deltas."""
    tf = run_rollout(
        cases,
        model_fn,
        mode="teacher_forced",
        condition=condition,
        blank_image_map=blank_image_map,
        parser_fn=parser_fn,
    )
    auto = run_rollout(
        cases,
        model_fn,
        mode="autonomous",
        condition=condition,
        blank_image_map=blank_image_map,
        parser_fn=parser_fn,
    )
    tf_s = tf["summary"]
    auto_s = auto["summary"]

    all_step_types = sorted(set(tf_s["step_metrics"]) | set(auto_s["step_metrics"]))
    step_comparison: dict[str, dict[str, Any]] = {}
    for stype in all_step_types:
        tf_m = tf_s["step_metrics"].get(stype, {})
        au_m = auto_s["step_metrics"].get(stype, {})
        tf_acc = tf_m.get("unconditional_accuracy")
        au_acc = au_m.get("unconditional_accuracy")
        step_comparison[stype] = {
            "teacher_forced_unconditional": tf_acc,
            "autonomous_unconditional": au_acc,
            "unconditional_delta": (
                None if tf_acc is None or au_acc is None else au_acc - tf_acc
            ),
            "teacher_forced_conditional": tf_m.get("conditional_accuracy"),
            "autonomous_conditional": au_m.get("conditional_accuracy"),
        }

    return {
        "teacher_forced": tf,
        "autonomous": auto,
        "deltas": {
            "completion_hard_diff": auto_s["completion_hard"] - tf_s["completion_hard"],
            "final_rda_diff": auto_s["final_rda"] - tf_s["final_rda"],
            "depth_diff": auto_s["depth"] - tf_s["depth"],
            "step1_accuracy_diff": auto_s["step1_accuracy"] - tf_s["step1_accuracy"],
        },
        "step_comparison": step_comparison,
    }


def _serializable_summary(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Strip non-JSON dataclasses into dicts for CLI export."""
    out: dict[str, Any] = {}
    for k, v in payload.items():
        if k == "cases" and isinstance(v, list):
            out[k] = [dataclasses.asdict(c) for c in v]
        elif isinstance(v, dict):
            out[k] = _serializable_summary(v)
        else:
            out[k] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Paper 3 autonomous/blank-ECG control utilities.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    blank_ap = sub.add_parser("make-blank-ecgs", help="Generate matched blank white ECG control images.")
    blank_ap.add_argument("--input-dir", required=True, type=pathlib.Path)
    blank_ap.add_argument("--output-dir", required=True, type=pathlib.Path)
    blank_ap.add_argument("--manifest-out", required=True, type=pathlib.Path)

    eval_ap = sub.add_parser("summarize-jsonl", help="Parse a PTB-XL JSONL file and report schema stats.")
    eval_ap.add_argument("--input-jsonl", required=True, type=pathlib.Path)
    eval_ap.add_argument("--output-json", type=pathlib.Path)

    args = ap.parse_args()
    if args.cmd == "make-blank-ecgs":
        imgs = sorted(
            p for p in args.input_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        manifest = generate_blank_ecg_batch(imgs, args.output_dir)
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"generated {len(manifest)} blank ECG control images -> {args.manifest_out}")
    elif args.cmd == "summarize-jsonl":
        cases = load_cases_jsonl(args.input_jsonl)
        dx_counts = collections.Counter(c.diagnosis for c in cases)
        info = {
            "n_cases": len(cases),
            "n_patients": len({c.patient_id for c in cases}),
            "n_diagnoses": len(dx_counts),
            "diagnosis_counts": dict(sorted(dx_counts.items())),
        }
        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(info, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
