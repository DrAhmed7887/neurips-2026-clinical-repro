# Copyright 2026 Ahmed Zayed
# SPDX-License-Identifier: Apache-2.0
"""Core ECG-StepEnv Markov Decision Process (OpenEnv / Maritime compatible).

Implements:
- ``reset(seed=None, case_id=None) -> dict``
- ``step(action) -> dict`` returning ``observation``, ``reward``, ``done``, ``truncated``, ``info``
- ``state() -> dict``

Key properties:
1. Strict Leakage Guard: ``ground_truth`` / ``answer`` (and aliases) NEVER appear
   in ``observation`` or ``info`` (or ``state()``) while ``done=False``.
2. Two reward & termination modes:
   - ``chain_hard``: step reward ``+1/N_steps`` per correct step; terminates
     immediately on the first wrong step with ``0.0`` completion bonus; awards
     ``+1.0`` completion bonus if the entire chain is solved.
   - ``step_dense``: evaluates every step (``+1/N_steps`` per correct step,
     ``0.0`` per wrong step) without early termination, appending ONLY the
     agent's own action history to subsequent observations (exact RL analog of
     autonomous self-chaining ``C3-E1``).
3. Deterministic seed replay: same ``seed`` + same ``actions`` yield identical
   observations and rewards across runs.

Research only, not for clinical use.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import pathlib
import random
import re
from typing import Any, Mapping, Sequence

_HERE = pathlib.Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent

DEFAULT_FIXTURE_PATH = _HERE / "data_fixture.json"
DEFAULT_GATE3_CACHE_PATH = (
    _REPO_ROOT / "results" / "gate3" / "audits" / "ecg_stepenv_cached_trajectories_stage1.json"
)

VALID_MODES = frozenset({"chain_hard", "step_dense"})
GROUNDING_STEP_TYPES = frozenset(
    {
        "ecg_grounding",
        "lead_grounding",
        "wave_grounding",
        "measurement_grounding",
    }
)

CANONICAL_17_DIAGNOSES: tuple[str, ...] = (
    "anterior_ischemia",
    "anterior_myocardial_infarction",
    "complete_left_bundle_branch_block",
    "complete_right_bundle_branch_block",
    "first_degree_av_block",
    "inferior_ischemia",
    "inferior_myocardial_infarction",
    "lateral_ischemia",
    "lateral_myocardial_infarction",
    "left_anterior_fascicular_block",
    "left_posterior_fascicular_block",
    "left_ventricular_hypertrophy",
    "premature_atrial_complex",
    "premature_ventricular_complex",
    "right_ventricular_hypertrophy",
    "second_degree_av_block",
    "third_degree_av_block",
)

MODEL_NAME_ALIASES: dict[str, tuple[str, ...]] = {
    "Qwen3-VL-8B": (
        "Qwen3-VL-8B",
        "Qwen/Qwen3-VL-8B-Instruct",
        "qwen3-vl-hf_8B-Instruct",
        "qwen3-vl-8b-instruct",
        "qwen3-vl-8b",
    ),
    "ECG-R1-8B-RL": (
        "ECG-R1-8B-RL",
        "PKUDigitalHealth/ECG-R1-8B-RL",
        "ecg-r1-hf_RL",
        "ecg-r1-8b-rl",
        "ecg-r1-rl",
    ),
}


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).casefold()


def parse_action_response(
    action: Any,
    options: Sequence[str] | None = None,
) -> tuple[str | None, bool, str]:
    """Normalize an RL action (str, int index, or dict payload) to an option.

    Returns ``(mapped_option, is_parsed, raw_text)``. Empty or unmappable
    actions return ``(None, False, raw_text)`` so they remain in the
    denominator as incorrect (matching ``docs/CONTRACTS.md``).
    """
    raw_val: Any = action
    if isinstance(action, Mapping):
        if "option_idx" in action and isinstance(action["option_idx"], int) and not isinstance(action["option_idx"], bool):
            raw_val = action["option_idx"]
        elif "action" in action:
            raw_val = action["action"]
        elif "answer" in action:
            raw_val = action["answer"]
        elif "text" in action:
            raw_val = action["text"]
        else:
            return None, False, json.dumps(dict(action), sort_keys=True)

    if isinstance(raw_val, int) and not isinstance(raw_val, bool):
        if options and 0 <= raw_val < len(options):
            chosen = str(options[raw_val])
            return chosen, True, chosen
        return None, False, str(raw_val)

    if not isinstance(raw_val, str) or not raw_val.strip():
        return None, False, ""

    raw = raw_val.strip()
    if not options:
        return raw, True, raw

    norm_raw = _normalize_text(raw)
    opt_norms = [(_normalize_text(str(opt)), str(opt)) for opt in options]

    # 1. Exact full-string match.
    for norm_opt, opt in opt_norms:
        if norm_raw == norm_opt:
            return opt, True, raw

    # 2. Numeric string index ("0", "1", ...).
    if raw.isdigit():
        idx = int(raw)
        if 0 <= idx < len(options):
            return str(options[idx]), True, raw

    # 3. Letter selector ("A", "B.", "(C)", "Answer: B").
    letter_match = re.match(
        r"^(?:answer\s*[:\-]\s*)?\(?([A-Za-z])\)?(?:[\.\)\:\-\s]|$)",
        raw,
        flags=re.IGNORECASE,
    )
    if letter_match:
        idx = ord(letter_match.group(1).upper()) - ord("A")
        if 0 <= idx < len(options):
            trailing = raw[letter_match.end():].strip()
            if (
                len(letter_match.group(1)) == 1
                and (
                    raw.upper().startswith(
                        ("A.", "B.", "C.", "D.", "E.", "A)", "B)", "C)", "D)", "E)", "(A)", "(B)", "(C)", "(D)", "(E)")
                    )
                    or re.match(r"^answer\s*[:\-]\s*[A-E]\b", raw, flags=re.IGNORECASE)
                    or raw.strip().upper() in {"A", "B", "C", "D", "E"}
                )
            ):
                if not trailing or _normalize_text(trailing) == opt_norms[idx][0]:
                    return str(options[idx]), True, raw
                if re.match(r"^(?:answer\s*[:\-]\s*)?\(?[A-E]\)?[\.\)\:\-\s]", raw, flags=re.IGNORECASE):
                    return str(options[idx]), True, raw

    # 4. "Answer: <option>" suffix.
    ans_line = re.search(
        r"(?:final\s+)?answer\s*[:\-]\s*(.+)$",
        raw,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    if ans_line:
        candidate = _normalize_text(ans_line.group(1).rstrip("."))
        for norm_opt, opt in opt_norms:
            if candidate == norm_opt:
                return opt, True, raw

    # 5. Unique option word-boundary match.
    hits: list[str] = []
    for norm_opt, opt in opt_norms:
        if not norm_opt:
            continue
        pattern = r"(?<!\w)" + re.escape(norm_opt) + r"(?!\w)"
        if re.search(pattern, norm_raw):
            hits.append(opt)
    if len(hits) == 1:
        return hits[0], True, raw

    return None, False, raw


@dataclasses.dataclass(frozen=True)
class StepSpec:
    """Internal ground-truth-bearing step specification (never exposed to agent)."""

    global_step_idx: int
    loop_idx: int
    step_idx: int
    step_type: str
    question: str
    options: tuple[str, ...]
    ground_truth: str


@dataclasses.dataclass(frozen=True)
class CaseSpec:
    """Normalized internal case specification (GT stripped before observation)."""

    case_id: str
    patient_id: str
    ecg_id: str
    diagnosis: str
    dx_label: bool | None
    is_synthetic: bool
    ecg_summary: str
    image_path: str | None
    idq_step: StepSpec | None
    reasoning_steps: tuple[StepSpec, ...]
    loop_step_counts: tuple[int, ...]
    loop_has_grounding: tuple[bool, ...]


@dataclasses.dataclass(frozen=True)
class EpisodeStepResult:
    """Structured return type convertible to OpenEnv dict."""

    observation: dict[str, Any]
    reward: float
    done: bool
    truncated: bool
    info: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation": self.observation,
            "reward": self.reward,
            "done": self.done,
            "truncated": self.truncated,
            "info": self.info,
        }


def _extract_step_spec(
    raw_step: Mapping[str, Any],
    *,
    global_step_idx: int,
    loop_idx: int,
    step_idx: int,
) -> StepSpec:
    step_type = str(
        raw_step.get("step_type")
        or raw_step.get("type")
        or raw_step.get("question_type")
        or "reasoning"
    )
    question = str(raw_step.get("question") or raw_step.get("prompt") or "")
    gt = raw_step.get("ground_truth")
    if gt is None:
        gt = raw_step.get("answer")
    if gt is None:
        gt = raw_step.get("gt")
    options_raw = raw_step.get("options") or raw_step.get("choices") or ()
    options = tuple(str(o) for o in options_raw)
    return StepSpec(
        global_step_idx=global_step_idx,
        loop_idx=loop_idx,
        step_idx=step_idx,
        step_type=step_type,
        question=question,
        options=options,
        ground_truth="" if gt is None else str(gt),
    )


def parse_case_record(raw: Mapping[str, Any]) -> CaseSpec:
    """Parse a raw case dict (fixture or upstream JSONL schema) into ``CaseSpec``."""
    data_block = raw.get("data") if isinstance(raw.get("data"), Mapping) else raw
    meta_block = raw.get("metadata") if isinstance(raw.get("metadata"), Mapping) else raw

    case_id = str(
        raw.get("case_id")
        or meta_block.get("id")
        or raw.get("id")
        or raw.get("sample_id")
        or ""
    )
    ecg_id = str(raw.get("ecg_id") or meta_block.get("ecg_id") or raw.get("record_id") or case_id)
    patient_id = str(raw.get("patient_id") or meta_block.get("patient_id") or ecg_id or case_id)
    diagnosis = str(
        raw.get("dx")
        or meta_block.get("target_dx")
        or raw.get("dx_label_name")
        or raw.get("diagnosis")
        or "unknown"
    )
    dx_label_raw = raw.get("dx_label", meta_block.get("dx_label"))
    dx_label = dx_label_raw if isinstance(dx_label_raw, bool) else None
    is_synthetic = bool(raw.get("is_synthetic", False))
    ecg_summary = str(
        raw.get("ecg_summary")
        or f"12-lead ECG trace ({ecg_id}) evaluated for {diagnosis.replace('_', ' ')}."
    )
    image_path_raw = raw.get("image_path") or raw.get("ecg_path") or raw.get("image")
    image_path = None if image_path_raw is None else str(image_path_raw)

    idq_raw = data_block.get("initial_diagnostic_question")
    idq_step: StepSpec | None = None
    if isinstance(idq_raw, Mapping):
        idq_step = _extract_step_spec(
            {
                "step_type": "initial_diagnostic_question",
                "question": idq_raw.get("question") or idq_raw.get("prompt") or "",
                "options": idq_raw.get("options") or idq_raw.get("choices") or ("Yes", "No"),
                "ground_truth": idq_raw.get(
                    "ground_truth", idq_raw.get("answer", idq_raw.get("gt"))
                ),
            },
            global_step_idx=-1,
            loop_idx=-1,
            step_idx=0,
        )

    raw_loops = data_block.get("reasoning") or data_block.get("loops") or ()
    reasoning_steps: list[StepSpec] = []
    loop_step_counts: list[int] = []
    loop_has_grounding: list[bool] = []

    if isinstance(raw_loops, Sequence) and not isinstance(raw_loops, (str, bytes)):
        if (
            raw_loops
            and isinstance(raw_loops[0], Mapping)
            and "steps" not in raw_loops[0]
            and "reasoning" not in raw_loops[0]
        ):
            steps_seq: list[Mapping[str, Any]] = [s for s in raw_loops if isinstance(s, Mapping)]
            has_g = False
            for s_idx, step_d in enumerate(steps_seq):
                spec = _extract_step_spec(
                    step_d,
                    global_step_idx=len(reasoning_steps),
                    loop_idx=0,
                    step_idx=s_idx,
                )
                if spec.step_type in GROUNDING_STEP_TYPES:
                    has_g = True
                reasoning_steps.append(spec)
            if steps_seq:
                loop_step_counts.append(len(steps_seq))
                loop_has_grounding.append(has_g)
        else:
            for l_idx, loop_item in enumerate(raw_loops):
                if isinstance(loop_item, Mapping):
                    step_seq = loop_item.get("steps") or loop_item.get("reasoning") or ()
                elif isinstance(loop_item, Sequence) and not isinstance(loop_item, (str, bytes)):
                    step_seq = loop_item
                else:
                    continue
                cnt = 0
                has_g = False
                for s_idx, step_d in enumerate(step_seq):
                    if not isinstance(step_d, Mapping):
                        continue
                    spec = _extract_step_spec(
                        step_d,
                        global_step_idx=len(reasoning_steps),
                        loop_idx=l_idx,
                        step_idx=s_idx,
                    )
                    if spec.step_type in GROUNDING_STEP_TYPES:
                        has_g = True
                    reasoning_steps.append(spec)
                    cnt += 1
                if cnt > 0:
                    loop_step_counts.append(cnt)
                    loop_has_grounding.append(has_g)

    if not case_id:
        raise ValueError("Case record missing non-empty 'case_id' / 'id'")
    if not reasoning_steps:
        raise ValueError(f"Case {case_id!r} has zero reasoning steps")

    return CaseSpec(
        case_id=case_id,
        patient_id=patient_id,
        ecg_id=ecg_id,
        diagnosis=diagnosis,
        dx_label=dx_label,
        is_synthetic=is_synthetic,
        ecg_summary=ecg_summary,
        image_path=image_path,
        idq_step=idq_step,
        reasoning_steps=tuple(reasoning_steps),
        loop_step_counts=tuple(loop_step_counts),
        loop_has_grounding=tuple(loop_has_grounding),
    )


def _extract_cases_from_payload(payload: Any) -> list[CaseSpec]:
    if isinstance(payload, Mapping):
        raw_cases = payload.get("cases")
    elif isinstance(payload, list):
        raw_cases = payload
    else:
        raw_cases = None
    if not isinstance(raw_cases, list):
        return []
    return [parse_case_record(item) for item in raw_cases if isinstance(item, Mapping)]


def _normalize_trajectory_map(
    raw_payload: Any,
) -> dict[str, dict[str, list[str]]]:
    """Normalize cached model trajectories into ``{canonical_model: {case_id: [actions]}}``."""
    out: dict[str, dict[str, list[str]]] = {}

    def _canonical_model(name: str) -> str:
        low = name.strip().casefold()
        for canon, aliases in MODEL_NAME_ALIASES.items():
            if any(low == a.casefold() for a in aliases):
                return canon
        return name.strip()

    def _extract_actions(entry: Any) -> list[str]:
        if isinstance(entry, list):
            actions: list[str] = []
            for item in entry:
                if isinstance(item, Mapping):
                    val = (
                        item.get("model_response")
                        or item.get("action")
                        or item.get("response")
                        or item.get("parsed_answer")
                        or ""
                    )
                    actions.append(str(val))
                else:
                    actions.append(str(item))
            return actions
        if isinstance(entry, Mapping):
            seq = entry.get("actions") or entry.get("responses") or entry.get("steps") or ()
            return _extract_actions(list(seq))
        return []

    if isinstance(raw_payload, Mapping):
        models_block = raw_payload.get("models")
        if isinstance(models_block, Mapping):
            for model_name, per_case in models_block.items():
                if isinstance(per_case, Mapping):
                    canon = _canonical_model(str(model_name))
                    bucket = out.setdefault(canon, {})
                    for cid, entry in per_case.items():
                        bucket[str(cid)] = _extract_actions(entry)
        elif isinstance(raw_payload.get("trajectories"), list):
            for item in raw_payload["trajectories"]:
                if not isinstance(item, Mapping):
                    continue
                m_name = _canonical_model(str(item.get("model") or item.get("model_name") or ""))
                cid = str(item.get("case_id") or "")
                if m_name and cid:
                    out.setdefault(m_name, {})[cid] = _extract_actions(item)
        else:
            # Direct {model_name: {case_id: [...]}} layout
            for key, val in raw_payload.items():
                if key in {"cases", "metadata", "schema_version", "source", "license", "note", "cached_trajectories"}:
                    continue
                if isinstance(val, Mapping):
                    canon = _canonical_model(str(key))
                    bucket = out.setdefault(canon, {})
                    for cid, entry in val.items():
                        bucket[str(cid)] = _extract_actions(entry)
            if isinstance(raw_payload.get("cached_trajectories"), Mapping):
                nested = _normalize_trajectory_map(raw_payload["cached_trajectories"])
                for k, v in nested.items():
                    out.setdefault(k, {}).update(v)
    elif isinstance(raw_payload, list):
        for item in raw_payload:
            if not isinstance(item, Mapping):
                continue
            m_name = _canonical_model(str(item.get("model") or item.get("model_name") or ""))
            cid = str(item.get("case_id") or "")
            if m_name and cid:
                out.setdefault(m_name, {})[cid] = _extract_actions(item)

    return out


def load_gate3_cached_trajectories(
    cache_path: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Load Gate 3 cached Stage 1 trajectories when present on disk.

    Returns ``{"present": bool, "path": str, "trajectories": dict, "cases": list[CaseSpec], "metadata": dict}``.
    """
    path = pathlib.Path(cache_path) if cache_path is not None else DEFAULT_GATE3_CACHE_PATH
    if not path.is_file():
        return {
            "present": False,
            "path": str(path),
            "trajectories": {},
            "cases": [],
            "metadata": {},
        }
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        "present": True,
        "path": str(path),
        "trajectories": _normalize_trajectory_map(payload),
        "cases": _extract_cases_from_payload(payload),
        "metadata": dict(payload.get("metadata", {})) if isinstance(payload, Mapping) else {},
    }


def load_cases(
    data_path: str | pathlib.Path | None = None,
    *,
    gate3_cache_path: str | pathlib.Path | None = None,
    auto_load_gate3_cache: bool = True,
) -> tuple[list[CaseSpec], str]:
    """Load cases, auto-preferring Gate 3 Stage 1 cached cases when present.

    Returns ``(cases, source_label)``.
    """
    if auto_load_gate3_cache and data_path is None:
        g3 = load_gate3_cached_trajectories(gate3_cache_path)
        if g3["present"] and g3["cases"]:
            return g3["cases"], "gate3_cached_stage1"

    path = pathlib.Path(data_path) if data_path is not None else DEFAULT_FIXTURE_PATH
    if not path.is_file():
        raise FileNotFoundError(f"ECG-StepEnv data file not found: {path}")

    if path.suffix.lower() == ".jsonl":
        cases = [
            parse_case_record(json.loads(line))
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        cases = _extract_cases_from_payload(payload)

    if not cases:
        raise ValueError(f"No valid cases found in {path}")
    return cases, "synthetic_fixture"


class ECGStepEnv:
    """Multi-step RL environment for clinical ECG reasoning chains.

    Parameters
    ----------
    cases:
        Optional explicit sequence of ``CaseSpec`` objects or raw case dicts.
    data_path:
        Optional path to JSON/JSONL dataset (defaults to bundled ``data_fixture.json``).
    gate3_cache_path:
        Optional override path for Gate 3 Stage 1 cached trajectories.
    auto_load_gate3_cache:
        If True and ``cases`` / ``data_path`` are omitted, automatically loads
        cases from ``results/gate3/audits/ecg_stepenv_cached_trajectories_stage1.json``
        when that file exists and contains cases.
    mode:
        ``"chain_hard"`` or ``"step_dense"`` (default ``"step_dense"``).
    include_idq:
        Whether to prepend ``initial_diagnostic_question`` as step 0 (default ``False``,
        evaluating only the reasoning chain steps matching ``Completion_Hard`` / ``C3-E1``).
    seed:
        Optional default RNG seed.
    max_steps:
        Optional hard cap on episode steps (triggers ``truncated=True``).
    """

    def __init__(
        self,
        cases: Sequence[CaseSpec | Mapping[str, Any]] | None = None,
        *,
        data_path: str | pathlib.Path | None = None,
        gate3_cache_path: str | pathlib.Path | None = None,
        auto_load_gate3_cache: bool = True,
        mode: str = "step_dense",
        include_idq: bool = False,
        seed: int | None = None,
        max_steps: int | None = None,
    ) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {sorted(VALID_MODES)}, got {mode!r}")
        if max_steps is not None and max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")

        if cases is not None:
            self._cases = [
                c if isinstance(c, CaseSpec) else parse_case_record(c)
                for c in cases
            ]
            self.data_source = "custom"
        else:
            self._cases, self.data_source = load_cases(
                data_path=data_path,
                gate3_cache_path=gate3_cache_path,
                auto_load_gate3_cache=auto_load_gate3_cache,
            )

        if not self._cases:
            raise ValueError("ECGStepEnv requires at least one case")

        self._cases_by_id: dict[str, CaseSpec] = {c.case_id: c for c in self._cases}
        self._default_mode = mode
        self._default_include_idq = bool(include_idq)
        self._default_seed = seed
        self._default_max_steps = max_steps
        self._rng = random.Random(seed)
        self._episode_counter = 0

        # Active episode state
        self._active_case: CaseSpec | None = None
        self._active_steps: tuple[StepSpec, ...] = ()
        self._active_mode: str = mode
        self._active_seed: int | None = seed
        self._active_max_steps: int | None = max_steps
        self._episode_id: str | None = None
        self._step_idx: int = 0
        self._done: bool = False
        self._truncated: bool = False
        self._terminated: bool = False
        self._cumulative_reward: float = 0.0
        self._action_history: list[dict[str, Any]] = []
        self._step_correct_flags: list[bool] = []
        self._step_parsed_flags: list[bool] = []

    @property
    def case_ids(self) -> list[str]:
        return [c.case_id for c in self._cases]

    @property
    def diagnoses(self) -> list[str]:
        return sorted({c.diagnosis for c in self._cases})

    @property
    def num_cases(self) -> int:
        return len(self._cases)

    def _select_case(self, seed: int | None, case_id: str | None) -> CaseSpec:
        if case_id is not None:
            if case_id not in self._cases_by_id:
                raise KeyError(f"Unknown case_id: {case_id!r}")
            return self._cases_by_id[case_id]
        if seed is not None:
            local_rng = random.Random(seed)
            return self._cases[local_rng.randrange(len(self._cases))]
        return self._cases[self._rng.randrange(len(self._cases))]

    def _build_episode_steps(self, case: CaseSpec, include_idq: bool) -> tuple[StepSpec, ...]:
        if include_idq and case.idq_step is not None:
            return (case.idq_step, *case.reasoning_steps)
        return case.reasoning_steps

    def _build_observation(self) -> dict[str, Any]:
        assert self._active_case is not None
        case = self._active_case
        base: dict[str, Any] = {
            "case_id": case.case_id,
            "ecg_id": case.ecg_id,
            "diagnosis": case.diagnosis,
            "ecg_summary": case.ecg_summary,
            "image_path": case.image_path,
            "is_synthetic": case.is_synthetic,
            "mode": self._active_mode,
            "step_idx": self._step_idx,
            "total_steps": len(self._active_steps),
            "steps_remaining": max(0, len(self._active_steps) - self._step_idx),
            # Strict self-chaining history: ONLY agent's own prior actions, NEVER GT.
            "history": copy.deepcopy(self._action_history),
        }
        if not self._done and self._step_idx < len(self._active_steps):
            step = self._active_steps[self._step_idx]
            base.update(
                {
                    "loop_idx": step.loop_idx,
                    "loop_step_idx": step.step_idx,
                    "step_type": step.step_type,
                    "question": step.question,
                    "options": list(step.options),
                }
            )
        else:
            base.update(
                {
                    "loop_idx": None,
                    "loop_step_idx": None,
                    "step_type": None,
                    "question": None,
                    "options": [],
                }
            )
        return base

    def _compute_depth(self) -> tuple[float, int]:
        assert self._active_case is not None
        case = self._active_case
        offset = 1 if (self._active_steps and self._active_steps[0].loop_idx == -1) else 0
        reasoning_flags = self._step_correct_flags[offset:]
        cursor = 0
        depths: list[float] = []
        for count, has_grounding in zip(case.loop_step_counts, case.loop_has_grounding):
            loop_flags = reasoning_flags[cursor:cursor + count]
            cursor += count
            if not has_grounding or not loop_flags:
                continue
            consecutive = 0
            for ok in loop_flags:
                if ok:
                    consecutive += 1
                else:
                    break
            depths.append(float(min(4, consecutive)))
        if not depths:
            return 0.0, 0
        return sum(depths) / len(depths), len(depths)

    def _episode_metrics(self) -> dict[str, Any]:
        assert self._active_case is not None
        offset = 1 if (self._active_steps and self._active_steps[0].loop_idx == -1) else 0
        reasoning_steps = self._active_steps[offset:]
        reasoning_correct = self._step_correct_flags[offset:]
        reasoning_parsed = self._step_parsed_flags[offset:]
        n_total = len(reasoning_steps)
        n_correct = sum(1 for ok in reasoning_correct if ok)
        n_unmapped = sum(1 for p in reasoning_parsed if not p)
        depth_mean, depth_loops = self._compute_depth()

        # Final diagnostic decision (Self-RDA when autonomous/step_dense)
        decision_indices = [
            i for i, st in enumerate(reasoning_steps) if st.step_type == "diagnostic_decision"
        ]
        if decision_indices:
            last_dec_idx = decision_indices[-1]
            final_decision_correct = (
                last_dec_idx < len(reasoning_correct) and reasoning_correct[last_dec_idx]
            )
        else:
            final_decision_correct = bool(reasoning_correct and len(reasoning_correct) == n_total and reasoning_correct[-1])

        ida_correct: bool | None = None
        if offset == 1 and self._step_correct_flags:
            ida_correct = self._step_correct_flags[0]

        completion_hard = (len(reasoning_correct) == n_total > 0) and all(reasoning_correct)
        completion_soft = (n_correct / n_total) if n_total > 0 else 0.0
        step1_correct = bool(reasoning_correct and reasoning_correct[0])

        return {
            "n_steps_total": n_total,
            "n_steps_attempted": len(reasoning_correct),
            "correct_steps": n_correct,
            "unmapped_steps": n_unmapped,
            "step1_correct": step1_correct,
            "completion_hard": completion_hard,
            "completion_soft": completion_soft,
            "depth": depth_mean,
            "depth_loop_count": depth_loops,
            "self_rda": final_decision_correct,
            "ida_correct": ida_correct,
            "cumulative_reward": round(self._cumulative_reward, 8),
        }

    def _build_info(self, *, is_parsed: bool | None = None) -> dict[str, Any]:
        """Build step/reset info dict. NEVER includes GT/answers while ``done=False``."""
        assert self._active_case is not None
        info: dict[str, Any] = {
            "episode_id": self._episode_id,
            "case_id": self._active_case.case_id,
            "diagnosis": self._active_case.diagnosis,
            "mode": self._active_mode,
            "seed": self._active_seed,
            "data_source": self.data_source,
            "step_idx": self._step_idx,
            "total_steps": len(self._active_steps),
            "terminated": self._terminated,
            "truncated": self._truncated,
            "disclaimer": "Research only, not for clinical use",
        }
        if is_parsed is not None:
            info["is_parsed"] = is_parsed
        if self._done:
            info["metrics"] = self._episode_metrics()
        return info

    def reset(
        self,
        seed: int | None = None,
        case_id: str | None = None,
        *,
        mode: str | None = None,
        include_idq: bool | None = None,
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        """Reset environment to a new episode and return initial observation + info."""
        chosen_mode = self._default_mode if mode is None else mode
        if chosen_mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {sorted(VALID_MODES)}, got {chosen_mode!r}")

        chosen_include_idq = self._default_include_idq if include_idq is None else bool(include_idq)
        chosen_max_steps = self._default_max_steps if max_steps is None else max_steps
        if chosen_max_steps is not None and chosen_max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {chosen_max_steps}")

        effective_seed = self._default_seed if seed is None else seed
        if seed is not None:
            self._rng = random.Random(seed)
            self._episode_counter = 0

        self._episode_counter += 1
        case = self._select_case(effective_seed, case_id)
        steps = self._build_episode_steps(case, chosen_include_idq)

        self._active_case = case
        self._active_steps = steps
        self._active_mode = chosen_mode
        self._active_seed = effective_seed
        self._active_max_steps = chosen_max_steps
        self._episode_id = f"{case.case_id}:mode={chosen_mode}:seed={effective_seed}:ep={self._episode_counter}"
        self._step_idx = 0
        self._done = False
        self._truncated = False
        self._terminated = False
        self._cumulative_reward = 0.0
        self._action_history = []
        self._step_correct_flags = []
        self._step_parsed_flags = []

        return {
            "observation": self._build_observation(),
            "reward": 0.0,
            "done": False,
            "truncated": False,
            "info": self._build_info(),
        }

    def step(self, action: Any) -> dict[str, Any]:
        """Execute one step in the active episode using ``action``."""
        if self._active_case is None:
            raise RuntimeError("Environment must be reset() before calling step().")
        if self._done:
            raise RuntimeError("Episode has already terminated; call reset() before step().")

        current_step = self._active_steps[self._step_idx]
        mapped, is_parsed, raw_text = parse_action_response(action, current_step.options)
        is_correct = bool(
            is_parsed
            and mapped is not None
            and _normalize_text(mapped) == _normalize_text(current_step.ground_truth)
        )

        n_steps = len(self._active_steps)
        step_unit_reward = 1.0 / float(n_steps)

        # Record ONLY agent's own action in history (never ground truth or prior option lists).
        self._action_history.append(
            {
                "step_idx": self._step_idx,
                "loop_idx": current_step.loop_idx,
                "step_type": current_step.step_type,
                "question": current_step.question,
                "agent_action": mapped if mapped is not None else raw_text,
                "raw_action": raw_text,
                "is_parsed": is_parsed,
            }
        )
        self._step_correct_flags.append(is_correct)
        self._step_parsed_flags.append(is_parsed)
        self._step_idx += 1

        reached_end = self._step_idx >= n_steps
        hit_max_steps = (
            self._active_max_steps is not None
            and self._step_idx >= self._active_max_steps
            and not reached_end
        )

        reward = 0.0
        if self._active_mode == "chain_hard":
            if not is_correct:
                # Terminate immediately on first wrong step with 0 completion bonus.
                reward = 0.0
                self._terminated = True
                self._truncated = False
                self._done = True
            else:
                reward = step_unit_reward
                if reached_end:
                    # Whole chain solved: +1.0 completion bonus.
                    reward += 1.0
                    self._terminated = True
                    self._truncated = False
                    self._done = True
                elif hit_max_steps:
                    self._terminated = False
                    self._truncated = True
                    self._done = True
        else:  # step_dense (C3-E1 autonomous self-chaining analog)
            reward = step_unit_reward if is_correct else 0.0
            if reached_end:
                self._terminated = True
                self._truncated = False
                self._done = True
            elif hit_max_steps:
                self._terminated = False
                self._truncated = True
                self._done = True

        self._cumulative_reward += reward

        return EpisodeStepResult(
            observation=self._build_observation(),
            reward=float(reward),
            done=self._done,
            truncated=self._truncated,
            info=self._build_info(is_parsed=is_parsed),
        ).to_dict()

    def state(self) -> dict[str, Any]:
        """Return non-leaking snapshot of current environment state."""
        if self._active_case is None:
            return {
                "initialized": False,
                "mode": self._default_mode,
                "data_source": self.data_source,
                "num_cases": len(self._cases),
                "diagnoses": self.diagnoses,
                "done": False,
                "truncated": False,
                "disclaimer": "Research only, not for clinical use",
            }
        return {
            "initialized": True,
            "episode_id": self._episode_id,
            "case_id": self._active_case.case_id,
            "diagnosis": self._active_case.diagnosis,
            "mode": self._active_mode,
            "seed": self._active_seed,
            "data_source": self.data_source,
            "step_idx": self._step_idx,
            "total_steps": len(self._active_steps),
            "steps_remaining": max(0, len(self._active_steps) - self._step_idx),
            "done": self._done,
            "truncated": self._truncated,
            "terminated": self._terminated,
            "cumulative_reward": round(self._cumulative_reward, 8),
            "history": copy.deepcopy(self._action_history),
            "disclaimer": "Research only, not for clinical use",
        }
