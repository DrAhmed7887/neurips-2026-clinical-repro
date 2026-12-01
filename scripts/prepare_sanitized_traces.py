#!/usr/bin/env python3
"""Prepare sanitized agent traces for human review before any HF Hub dataset upload.

Wraps `tools/sanitize_trace.py`:
- Scans `logs/medmarks`, `logs/mindguard`, `logs/ecg-reasoning`, `logs/ecg-sharded`,
  and `logs/reg-uncertainty` (including `.json`, `.jsonl`, `.md`, `.txt`, `.log`).
- Explicitly passes `--deny-term rwth --deny-term aachen`.
- Excludes any `privacy-private` paths or `SEALED_*` files.
- Writes `results/gate3/sanitized_traces/clean_traces.jsonl` and `README.md`
  (`Apache-2.0` license + dataset card + `"HOLD FOR HUMAN REVIEW"` notice).
- Runs automated post-redaction assertions verifying exit 0 and zero occurrences
  of `/Users/`, `/home/`, `rwth`, `aachen`, secret-shaped `hf_`/`ak-`/`as-`/`sk-`
  tokens, or raw `patient_id`/PHI values. Never auto-uploads.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from typing import Any, Sequence

ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import sanitize_trace as st  # noqa: E402

DEFAULT_INPUT_DIRS: tuple[pathlib.Path, ...] = (
    pathlib.Path("logs/medmarks"),
    pathlib.Path("logs/mindguard"),
    pathlib.Path("logs/ecg-reasoning"),
    pathlib.Path("logs/ecg-sharded"),
    pathlib.Path("logs/reg-uncertainty"),
)
DEFAULT_OUTPUT_JSONL = pathlib.Path("results/gate3/sanitized_traces/clean_traces.jsonl")
DEFAULT_OUTPUT_CARD = pathlib.Path("results/gate3/sanitized_traces/README.md")
DEFAULT_DENY_TERMS: tuple[str, ...] = ("rwth", "aachen")
SUPPORTED_SUFFIXES: frozenset[str] = frozenset({".json", ".jsonl", ".md", ".txt", ".log"})

_PHI_KEYS = frozenset({"patient_id", "mrn", "dob", "date_of_birth", "ssn"})
_SECRET_TOKEN_CHECKS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("HF_SECRET_SHAPE", re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")),
    ("MODAL_AK_SHAPE", re.compile(r"\bak-[A-Za-z0-9_-]{8,}\b")),
    ("MODAL_AS_SHAPE", re.compile(r"\bas-[A-Za-z0-9_-]{8,}\b")),
    ("SK_SECRET_SHAPE", re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")),
)
_RAW_PHI_TEXT_RE = re.compile(
    r'(?i)\b(?:patient_id|mrn|dob|date_of_birth|ssn)["\']?\s*[:=]\s*'
    r'(?!<REDACTED:PATIENT_META>)(?!null\b)(?!""\b)(?!\'\'\b)[^\s,"\'}\]]+'
)


def is_excluded_path(path: pathlib.Path) -> bool:
    """Return True for `privacy-private` paths or `SEALED_*` files."""
    if path.name.upper().startswith("SEALED_"):
        return True
    return any("privacy-private" in part.lower() for part in path.parts)


def collect_trace_files(inputs: Sequence[pathlib.Path]) -> list[pathlib.Path]:
    """Collect trace files deterministically, excluding `privacy-private` and `SEALED_*`."""
    candidates: list[pathlib.Path] = []
    for raw in inputs:
        p = pathlib.Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"input not found: {p}")
        if is_excluded_path(p):
            continue
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if (
                    child.is_file()
                    and child.suffix.lower() in SUPPORTED_SUFFIXES
                    and not is_excluded_path(child)
                ):
                    candidates.append(child)
        elif p.is_file() and not is_excluded_path(p):
            candidates.append(p)

    seen: set[pathlib.Path] = set()
    unique: list[pathlib.Path] = []
    for f in candidates:
        resolved = f.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(f)
    return unique


def _check_json_phi_values(obj: Any, path: str = "$") -> list[str]:
    issues: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k.strip().lower() in _PHI_KEYS:
                if v is not None and not (isinstance(v, str) and (not v.strip() or v == "<REDACTED:PATIENT_META>")):
                    issues.append(f"unredacted PHI key {k!r} at {path}")
            issues.extend(_check_json_phi_values(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            issues.extend(_check_json_phi_values(item, f"{path}[{idx}]"))
    return issues


def assert_post_redaction_clean(
    clean_jsonl_path: pathlib.Path,
    readme_path: pathlib.Path,
    deny_terms: Sequence[str] = DEFAULT_DENY_TERMS,
) -> None:
    """Fail closed if any forbidden path, deny term, secret shape, or raw PHI value survives."""
    clean_text = clean_jsonl_path.read_text(encoding="utf-8")
    readme_text = readme_path.read_text(encoding="utf-8")

    for label, text in (("clean_traces.jsonl", clean_text), ("README.md", readme_text)):
        if st.find_violations(text):
            raise AssertionError(f"FAIL-CLOSED: canonical secret violation in {label}")
        if "/Users/" in text or "/home/" in text:
            raise AssertionError(f"FAIL-CLOSED: unredacted local home path found in {label}")
        for term in deny_terms:
            if term and re.search(re.escape(term), text, flags=re.IGNORECASE):
                raise AssertionError(f"FAIL-CLOSED: deny term {term!r} found in {label}")
        for name, rx in _SECRET_TOKEN_CHECKS:
            if rx.search(text):
                raise AssertionError(f"FAIL-CLOSED: {name} token shape found in {label}")
        if _RAW_PHI_TEXT_RE.search(text):
            raise AssertionError(f"FAIL-CLOSED: raw patient_id/PHI value found in {label}")

    for line_no, line in enumerate(clean_text.splitlines(), start=1):
        if not line.strip():
            continue
        obj = json.loads(line)
        issues = _check_json_phi_values(obj, f"line[{line_no}]")
        if issues:
            raise AssertionError("FAIL-CLOSED: " + "; ".join(issues[:3]))


def _render_dataset_card(
    name: str,
    n_records: int,
    n_files: int,
    counts: dict[str, int],
    scanned_inputs: Sequence[pathlib.Path],
) -> str:
    safe_counts: dict[str, int] = {}
    for k, v in counts.items():
        key = "DENY_TERM" if k.startswith("DENY:") else k
        safe_counts[key] = safe_counts.get(key, 0) + v
    redactions = "\n".join(f"- {k}: {v}" for k, v in sorted(safe_counts.items())) or "- (none needed)"
    dirs_txt = ", ".join(f"`{p.as_posix()}`" for p in scanned_inputs)
    return (
        "---\n"
        "license: apache-2.0\n"
        "tags:\n"
        "- agent-trace\n"
        "- sanitized\n"
        "- clinical-ai\n"
        "---\n"
        f"# {name}\n\n"
        "> **HOLD FOR HUMAN REVIEW:** These sanitized traces are staged for manual "
        "inspection by the PI before any Hugging Face Hub upload. Do NOT auto-upload.\n\n"
        f"- License: `Apache-2.0`\n"
        f"- Scanned inputs: {dirs_txt}\n"
        f"- Records: {n_records} (from {n_files} input file(s)), JSONL format\n"
        "- Scrubber: `tools/sanitize_trace.py` wrapped by `scripts/prepare_sanitized_traces.py` "
        "(fail-closed secret, PHI, home-path, and deny-term validation)\n"
        "- Exclusions: `privacy-private` paths and `SEALED_*` files excluded prior to scanning\n\n"
        "## Redactions Applied\n"
        f"{redactions}\n"
    )


def prepare_sanitized_traces(
    inputs: Sequence[pathlib.Path] = DEFAULT_INPUT_DIRS,
    output_jsonl: pathlib.Path = DEFAULT_OUTPUT_JSONL,
    output_card: pathlib.Path = DEFAULT_OUTPUT_CARD,
    deny_terms: Sequence[str] = DEFAULT_DENY_TERMS,
    dataset_name: str = "gate3-sanitized-agent-traces",
) -> dict[str, Any]:
    """Run `tools/sanitize_trace.py` over filtered logs, write card, and assert clean output."""
    files = collect_trace_files(inputs)
    if not files:
        raise FileNotFoundError("No trace files found in the provided inputs after exclusions")

    merged_deny = list(dict.fromkeys([*DEFAULT_DENY_TERMS, *(t for t in deny_terms if t)]))
    argv: list[str] = [str(f) for f in files] + ["--output", str(output_jsonl), "--name", dataset_name]
    for term in merged_deny:
        argv.extend(["--deny-term", term])

    rc = st.main(argv)
    if rc != st.EXIT_OK:
        raise RuntimeError(f"sanitize_trace failed with exit code {rc}")

    # Normalize <DENY:term> placeholders so deny-term substrings cannot survive literally.
    raw_out = output_jsonl.read_text(encoding="utf-8")
    norm_out = raw_out
    for term in merged_deny:
        norm_out = re.sub(rf"<DENY:{re.escape(term)}>", "<REDACTED:DENY_TERM>", norm_out, flags=re.IGNORECASE)
    if norm_out != raw_out:
        output_jsonl.write_text(norm_out, encoding="utf-8")

    # Recompute exact summary counts cleanly for the dataset card.
    total_counts: dict[str, int] = {}
    n_records = 0
    for f in files:
        recs, c = st.sanitize_file(f, merged_deny)
        n_records += len(recs)
        for k, v in c.items():
            total_counts[k] = total_counts.get(k, 0) + v

    card_text = _render_dataset_card(dataset_name, n_records, len(files), total_counts, inputs)
    output_card.parent.mkdir(parents=True, exist_ok=True)
    output_card.write_text(card_text, encoding="utf-8")

    assert_post_redaction_clean(output_jsonl, output_card, merged_deny)
    return {
        "exit_code": rc,
        "n_files": len(files),
        "n_records": n_records,
        "output_jsonl": str(output_jsonl),
        "output_card": str(output_card),
        "redactions": dict(sorted(total_counts.items())),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prepare sanitized Gate 3 agent traces (never auto-uploads).")
    ap.add_argument("--inputs", nargs="+", type=pathlib.Path, default=list(DEFAULT_INPUT_DIRS))
    ap.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT_JSONL)
    ap.add_argument("--card", type=pathlib.Path, default=DEFAULT_OUTPUT_CARD)
    ap.add_argument("--deny-term", action="append", default=[], help="Additional deny terms")
    ap.add_argument("--name", default="gate3-sanitized-agent-traces")
    args = ap.parse_args(argv)

    try:
        summary = prepare_sanitized_traces(
            inputs=args.inputs,
            output_jsonl=args.output,
            output_card=args.card,
            deny_terms=args.deny_term,
            dataset_name=args.name,
        )
    except (FileNotFoundError, RuntimeError, AssertionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return st.EXIT_FAIL_CLOSED if "FAIL-CLOSED" in str(exc) else st.EXIT_USAGE

    print(json.dumps(summary, indent=2, sort_keys=True))
    return st.EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
