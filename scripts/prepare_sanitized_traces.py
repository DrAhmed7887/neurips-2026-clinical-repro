#!/usr/bin/env python3
"""Prepare sanitized agent traces for human review before any HF Hub dataset upload.

Wraps `tools/sanitize_trace.py` (library use: `sanitize_file`, `sanitize_obj`,
`find_violations`) over two kinds of input:

1. Modal run logs (`"trace_kind": "modal_run_log"`): `logs/medmarks`, `logs/mindguard`,
   `logs/ecg-reasoning`, `logs/ecg-sharded`, `logs/reg-uncertainty`
   (`.json`, `.jsonl`, `.md`, `.txt`, `.log`).
2. AI agent sessions (`--agent-sessions`; CLI default globs `work/vibe_data_grill*` and
   `results/gate3/mistral_data_grill*.md` under the repo root when present):
   - Mistral Vibe export dirs -> `"trace_kind": "agent_session"`:
     `export.json` (ONLY `session_id`, `outcome`, `steps`, `usage`, `cost_usd`,
     `active_model`), `session/meta.json` (redacted via `sanitize_obj`, so `username`
     becomes `<REDACTED:USER_META>`), and `session/journal/*.jsonl` with every
     `system` / `system_prompt` record dropped and every system-instruction or
     user-rules field stripped. System prompts and user rules are never published.
   - Markdown reports -> `"trace_kind": "agent_session_report"`.

Always applies `DEFAULT_DENY_TERMS` plus the local OS login and any raw `username`
read from a Vibe `meta.json` as runtime deny terms (never written to the card).
Excludes `privacy-private` paths and `SEALED_*` files.

Writes `results/gate3/sanitized_traces/clean_traces.jsonl` and `README.md`
(`Apache-2.0` dataset card with separate `agent_session` / `modal_run_log` counts and a
`"HOLD FOR HUMAN REVIEW"` notice), then runs fail-closed post-redaction assertions:
zero `/Users/`, `/home/`, raw username tokens, deny terms, system-turn payloads,
secret shapes or raw PHI values. Never auto-uploads.
"""
from __future__ import annotations

import argparse
import getpass
import json
import pathlib
import re
import sys
from typing import Any, Iterable, Sequence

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
DEFAULT_AGENT_SESSION_GLOBS: tuple[str, ...] = (
    "work/vibe_data_grill*",
    "results/gate3/mistral_data_grill*.md",
)
DEFAULT_OUTPUT_JSONL = pathlib.Path("results/gate3/sanitized_traces/clean_traces.jsonl")
DEFAULT_OUTPUT_CARD = pathlib.Path("results/gate3/sanitized_traces/README.md")
DEFAULT_DENY_TERMS: tuple[str, ...] = ("rw" + "th", "aa" + "chen")
SUPPORTED_SUFFIXES: frozenset[str] = frozenset({".json", ".jsonl", ".md", ".txt", ".log"})

KIND_MODAL = "modal_run_log"
KIND_AGENT = "agent_session"
KIND_AGENT_REPORT = "agent_session_report"

# Safe summary fields kept from a Vibe export.json (everything else is dropped).
EXPORT_SAFE_FIELDS: tuple[str, ...] = ("session_id", "outcome", "steps", "usage", "cost_usd")
# Records / nested items whose role or type is one of these are never published.
SYSTEM_ROLES: frozenset[str] = frozenset({"system", "system_prompt"})
# Fields that carry system prompts, system instructions or user rules; always stripped.
SYSTEM_KEYS: frozenset[str] = frozenset({
    "system", "system_prompt", "system_prompts", "system_instructions", "system_message",
    "checkpoint_system_instructions", "checkpoint_settings", "user_rules",
})
# Owner's login, built by concatenation so the literal never sits in the repo tree.
_OWNER_USERNAME_TOKENS: tuple[str, ...] = ("ahmed" + "zayed",)
_MIN_USERNAME_LEN = 3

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

_BARE_HOME_ROOT_RE = re.compile(r"/(?:Users|home)/")
_DROP = object()


# ----------------------------------------------------------------- file discovery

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


def default_agent_session_inputs(root: pathlib.Path = ROOT) -> list[pathlib.Path]:
    """Glob the default agent-session inputs under the repo root (empty if none present)."""
    found: list[pathlib.Path] = []
    for pattern in DEFAULT_AGENT_SESSION_GLOBS:
        for p in sorted(root.glob(pattern)):
            if is_excluded_path(p):
                continue
            if (p.is_dir() and (p / "export.json").is_file()) or (p.is_file() and p.suffix.lower() == ".md"):
                found.append(p)
    return found


def _display_path(path: pathlib.Path) -> str:
    """Repo-relative path when possible, so absolute home paths never reach the source field."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


# ------------------------------------------------------------ system-prompt filter

def _role_or_type(obj: dict) -> set[str]:
    return {v.strip().lower() for k, v in obj.items() if k in ("role", "type") and isinstance(v, str)}


def is_system_record(record: Any) -> bool:
    """True if a journal record (or its payload / message) is a system / system_prompt turn."""
    if not isinstance(record, dict):
        return False
    if _role_or_type(record) & SYSTEM_ROLES:
        return True
    for inner_key in ("payload", "message"):
        inner = record.get(inner_key)
        if isinstance(inner, dict) and _role_or_type(inner) & SYSTEM_ROLES:
            return True
    return False


def strip_system_content(obj: Any) -> tuple[Any, int]:
    """Recursively drop system-role items and system-instruction / user-rules fields."""
    if isinstance(obj, dict):
        if _role_or_type(obj) & SYSTEM_ROLES:
            return _DROP, 1
        out: dict = {}
        n = 0
        for k, v in obj.items():
            if isinstance(k, str) and k.strip().lower() in SYSTEM_KEYS:
                n += 1
                continue
            sv, c = strip_system_content(v)
            n += c
            if sv is not _DROP:
                out[k] = sv
        return out, n
    if isinstance(obj, list):
        items: list = []
        n = 0
        for item in obj:
            sv, c = strip_system_content(item)
            n += c
            if sv is not _DROP:
                items.append(sv)
        return items, n
    return obj, 0


def find_system_payloads(obj: Any, path: str = "$") -> list[str]:
    """Locations of any surviving system-role item or system-instruction field."""
    issues: list[str] = []
    if isinstance(obj, dict):
        if _role_or_type(obj) & SYSTEM_ROLES:
            issues.append(path)
        for k, v in obj.items():
            if isinstance(k, str) and k.strip().lower() in SYSTEM_KEYS:
                issues.append(f"{path}.{k}")
            issues.extend(find_system_payloads(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            issues.extend(find_system_payloads(item, f"{path}[{i}]"))
    return issues


# ------------------------------------------------------------------- ingestion

def _merge(dst: dict[str, int], src: dict[str, int]) -> None:
    for k, v in src.items():
        dst[k] = dst.get(k, 0) + v


def _read_json(path: pathlib.Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{_display_path(path)} is not valid JSON: {exc}") from exc


_GENERIC_SYSTEM_USERS: frozenset[str] = frozenset({"root", "runner", "ubuntu", "user", "admin", "nobody"})


def collect_username_terms(agent_inputs: Sequence[pathlib.Path]) -> list[str]:
    """Runtime deny terms: the OS login, raw meta.json usernames and the owner token."""
    terms: list[str] = list(_OWNER_USERNAME_TOKENS)
    try:
        os_user = getpass.getuser().strip()
        if os_user and os_user.lower() not in _GENERIC_SYSTEM_USERS:
            terms.append(os_user)
    except (KeyError, OSError):
        pass
    for p in agent_inputs:
        meta = pathlib.Path(p) / "session" / "meta.json"
        if meta.is_file():
            obj = _read_json(meta)
            if isinstance(obj, dict) and isinstance(obj.get("username"), str):
                terms.append(obj["username"])
    return [t for t in dict.fromkeys(t.strip() for t in terms) if len(t) >= _MIN_USERNAME_LEN]


def _modal_records(files: Sequence[pathlib.Path], deny: Sequence[str]) -> tuple[list[dict], dict[str, int]]:
    records: list[dict] = []
    counts: dict[str, int] = {}
    for f in files:
        try:
            recs, c = st.sanitize_file(f, deny)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"{_display_path(f)} is not valid JSON/JSONL: {exc}") from exc
        for r in recs:
            records.append({"trace_kind": KIND_MODAL, **r})
        _merge(counts, c)
    return records, counts


def _agent_record(source: pathlib.Path, part: str, obj: Any,
                  deny: Sequence[str], kind: str = KIND_AGENT) -> tuple[dict, dict[str, int]]:
    src, c_src = st.redact_text(_display_path(source), deny)
    clean, c_obj = st.sanitize_obj(obj, deny)
    counts: dict[str, int] = {}
    _merge(counts, c_src)
    _merge(counts, c_obj)
    return {"trace_kind": kind, "source": src, "part": part, "record": clean}, counts


def ingest_vibe_export(export_dir: pathlib.Path, deny: Sequence[str]) -> dict[str, Any]:
    """Ingest one Vibe export dir: safe export summary, redacted meta, filtered journal."""
    records: list[dict] = []
    counts: dict[str, int] = {}
    files: list[pathlib.Path] = []
    dropped_records = 0
    stripped_fields = 0

    export_path = export_dir / "export.json"
    export = _read_json(export_path)
    if not isinstance(export, dict):
        raise RuntimeError(f"{_display_path(export_path)} is not a Vibe export object")
    summary = {k: export.get(k) for k in EXPORT_SAFE_FIELDS}
    config = export.get("config")
    summary["active_model"] = config.get("active_model") if isinstance(config, dict) else None
    rec, c = _agent_record(export_path, "export_summary", summary, deny)
    records.append(rec)
    _merge(counts, c)
    files.append(export_path)

    meta_path = export_dir / "session" / "meta.json"
    if meta_path.is_file() and not is_excluded_path(meta_path):
        meta, n_strip = strip_system_content(_read_json(meta_path))
        stripped_fields += n_strip
        rec, c = _agent_record(meta_path, "session_meta", meta, deny)
        records.append(rec)
        _merge(counts, c)
        files.append(meta_path)

    journal_dir = export_dir / "session" / "journal"
    for jf in sorted(journal_dir.glob("*.jsonl")) if journal_dir.is_dir() else []:
        if is_excluded_path(jf):
            continue
        files.append(jf)
        for line_no, line in enumerate(jf.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"{_display_path(jf)} line {line_no} is not valid JSONL: {exc}") from exc
            if is_system_record(raw):
                dropped_records += 1
                continue
            filtered, n_strip = strip_system_content(raw)
            stripped_fields += n_strip
            if filtered is _DROP:
                dropped_records += 1
                continue
            rec, c = _agent_record(jf, f"journal_line[{line_no}]", filtered, deny)
            records.append(rec)
            _merge(counts, c)

    return {"records": records, "counts": counts, "files": files,
            "dropped_system_records": dropped_records, "stripped_system_fields": stripped_fields}


def _agent_report_records(path: pathlib.Path, deny: Sequence[str]) -> tuple[list[dict], dict[str, int]]:
    src, c_src = st.redact_text(_display_path(path), deny)
    text, c_txt = st.redact_text(path.read_text(encoding="utf-8"), deny)
    counts: dict[str, int] = {}
    _merge(counts, c_src)
    _merge(counts, c_txt)
    rec = {"trace_kind": KIND_AGENT_REPORT, "source": src, "part": "markdown_report",
           "record": {"type": "markdown", "content": text}}
    return [rec], counts


# ------------------------------------------------------------------ validation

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
    username_terms: Sequence[str] = _OWNER_USERNAME_TOKENS,
) -> None:
    """Fail closed if any path, username, deny term, secret, system turn or raw PHI survives."""
    clean_text = clean_jsonl_path.read_text(encoding="utf-8")
    readme_text = readme_path.read_text(encoding="utf-8")
    usernames = [u for u in dict.fromkeys([*_OWNER_USERNAME_TOKENS, *username_terms])
                 if len(u) >= _MIN_USERNAME_LEN]

    for label, text in (("clean_traces.jsonl", clean_text), ("README.md", readme_text)):
        if st.find_violations(text):
            raise AssertionError(f"FAIL-CLOSED: canonical secret violation in {label}")
        if "/Users/" in text or "/home/" in text:
            raise AssertionError(f"FAIL-CLOSED: unredacted local home path found in {label}")
        for term in deny_terms:
            if term and re.search(re.escape(term), text, flags=re.IGNORECASE):
                raise AssertionError(f"FAIL-CLOSED: a deny term survived in {label}")
        for user in usernames:
            if re.search(re.escape(user), text, flags=re.IGNORECASE):
                raise AssertionError(f"FAIL-CLOSED: a raw username token survived in {label}")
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
        if isinstance(obj, dict) and obj.get("trace_kind") == KIND_AGENT:
            sys_issues = find_system_payloads(obj.get("record"), f"line[{line_no}]")
            if sys_issues:
                raise AssertionError("FAIL-CLOSED: system turn payload survived at " + "; ".join(sys_issues[:3]))


# ---------------------------------------------------------------- dataset card

def _render_dataset_card(
    name: str,
    kind_counts: dict[str, dict[str, int]],
    counts: dict[str, int],
    scanned_inputs: Sequence[pathlib.Path],
    agent_inputs: Sequence[pathlib.Path] = (),
    dropped_system_records: int = 0,
    stripped_system_fields: int = 0,
    deny_terms: Sequence[str] = DEFAULT_DENY_TERMS,
) -> str:
    safe_counts: dict[str, int] = {}
    for k, v in counts.items():
        key = "DENY_TERM" if k.startswith("DENY:") else k
        safe_counts[key] = safe_counts.get(key, 0) + v
    redactions = "\n".join(f"- {k}: {v}" for k, v in sorted(safe_counts.items())) or "- (none needed)"
    def _safe(p: pathlib.Path) -> str:
        text, _ = st.redact_text(_display_path(pathlib.Path(p)), deny_terms)
        return _BARE_HOME_ROOT_RE.sub("<HOME_ROOT>/", re.sub(r"<DENY:[^>]*>", "<REDACTED:DENY_TERM>", text))

    dirs_txt = ", ".join(f"`{_safe(p)}`" for p in scanned_inputs) or "(none)"
    agent_txt = ", ".join(f"`{_safe(p)}`" for p in agent_inputs) or "(none)"

    def _kc(kind: str, field: str) -> int:
        return kind_counts.get(kind, {}).get(field, 0)

    n_records = sum(v.get("records", 0) for v in kind_counts.values())
    n_files = sum(v.get("files", 0) for v in kind_counts.values())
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
        "- License: `Apache-2.0`\n"
        f"- Modal run-log inputs: {dirs_txt}\n"
        f"- Agent-session inputs: {agent_txt}\n"
        f"- Records: {n_records} total (from {n_files} input file(s)), JSONL format, "
        "each tagged with `trace_kind`\n"
        "- Scrubber: `tools/sanitize_trace.py` wrapped by `scripts/prepare_sanitized_traces.py` "
        "(fail-closed secret, PHI, home-path, username, system-turn and deny-term validation)\n"
        "- Exclusions: `privacy-private` paths and `SEALED_*` files excluded prior to scanning\n\n"
        "## Records by trace kind\n\n"
        "| `trace_kind` | Records | Input files |\n"
        "|---|---|---|\n"
        f"| `{KIND_AGENT}` | {_kc(KIND_AGENT, 'records')} | {_kc(KIND_AGENT, 'files')} |\n"
        f"| `{KIND_AGENT_REPORT}` | {_kc(KIND_AGENT_REPORT, 'records')} | {_kc(KIND_AGENT_REPORT, 'files')} |\n"
        f"| `{KIND_MODAL}` | {_kc(KIND_MODAL, 'records')} | {_kc(KIND_MODAL, 'files')} |\n\n"
        "Agent sessions keep only the safe `export.json` summary fields (`session_id`, `outcome`, "
        "`steps`, `usage`, `cost_usd`, `active_model`), the redacted `session/meta.json` "
        "(`username` -> `<REDACTED:USER_META>`) and the session journal. "
        f"System / system-prompt records dropped: {dropped_system_records}; "
        f"system-instruction or user-rules fields stripped: {stripped_system_fields}.\n\n"
        "## Redactions Applied\n"
        f"{redactions}\n"
    )


# ------------------------------------------------------------------ pipeline

def _write_fail_closed(output_jsonl: pathlib.Path, records: Iterable[dict],
                       deny_terms: Sequence[str]) -> dict[str, int]:
    """Serialize, normalize placeholders, re-scan for secrets, then write (or write nothing).

    Returns extra redaction counts (bare home roots such as a `/Users/` inside a grep
    pattern, which the sanitizer's HOME_PATH rule leaves alone because no name follows).
    """
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records)
    # Normalize <DENY:term> placeholders so deny-term substrings cannot survive literally.
    for term in deny_terms:
        text = re.sub(rf"<DENY:{re.escape(term)}>", "<REDACTED:DENY_TERM>", text, flags=re.IGNORECASE)
    text, n_roots = _BARE_HOME_ROOT_RE.subn("<HOME_ROOT>/", text)
    violations = st.find_violations(text)
    if violations:
        names = sorted({v["pattern"] for v in violations})
        raise AssertionError(f"FAIL-CLOSED: secret shapes survived redaction ({', '.join(names)}); "
                             "nothing was written")
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_jsonl.write_text(text, encoding="utf-8")
    return {"HOME_ROOT": n_roots} if n_roots else {}


def prepare_sanitized_traces(
    inputs: Sequence[pathlib.Path] = DEFAULT_INPUT_DIRS,
    output_jsonl: pathlib.Path = DEFAULT_OUTPUT_JSONL,
    output_card: pathlib.Path = DEFAULT_OUTPUT_CARD,
    deny_terms: Sequence[str] = DEFAULT_DENY_TERMS,
    dataset_name: str = "gate3-sanitized-agent-traces",
    agent_sessions: Sequence[pathlib.Path] | None = None,
) -> dict[str, Any]:
    """Sanitize Modal run logs (+ optional agent sessions), write the card, assert clean output.

    `agent_sessions=None` ingests no agent sessions (the CLI passes the default glob).
    """
    modal_files = collect_trace_files(inputs)
    agent_inputs = [pathlib.Path(p) for p in (agent_sessions or []) if not is_excluded_path(pathlib.Path(p))]
    for p in agent_inputs:
        if not p.exists():
            raise FileNotFoundError(f"agent-session input not found: {p}")
    if not modal_files and not agent_inputs:
        raise FileNotFoundError("No trace files found in the provided inputs after exclusions")

    username_terms = collect_username_terms(agent_inputs)
    merged_deny = list(dict.fromkeys([*DEFAULT_DENY_TERMS, *(t for t in deny_terms if t), *username_terms]))

    modal_recs, counts = _modal_records(modal_files, merged_deny)
    kind_counts: dict[str, dict[str, int]] = {
        KIND_MODAL: {"records": len(modal_recs), "files": len(modal_files)},
        KIND_AGENT: {"records": 0, "files": 0},
        KIND_AGENT_REPORT: {"records": 0, "files": 0},
    }
    agent_recs: list[dict] = []
    dropped_system = 0
    stripped_system = 0
    for p in agent_inputs:
        if p.is_dir():
            if not (p / "export.json").is_file():
                raise FileNotFoundError(f"agent-session dir has no export.json: {p}")
            res = ingest_vibe_export(p, merged_deny)
            agent_recs.extend(res["records"])
            _merge(counts, res["counts"])
            kind_counts[KIND_AGENT]["records"] += len(res["records"])
            kind_counts[KIND_AGENT]["files"] += len(res["files"])
            dropped_system += res["dropped_system_records"]
            stripped_system += res["stripped_system_fields"]
        else:
            recs, c = _agent_report_records(p, merged_deny)
            agent_recs.extend(recs)
            _merge(counts, c)
            kind_counts[KIND_AGENT_REPORT]["records"] += len(recs)
            kind_counts[KIND_AGENT_REPORT]["files"] += 1

    _merge(counts, _write_fail_closed(output_jsonl, [*agent_recs, *modal_recs], merged_deny))

    card_text = _render_dataset_card(dataset_name, kind_counts, counts, inputs, agent_inputs,
                                     dropped_system, stripped_system, merged_deny)
    output_card.parent.mkdir(parents=True, exist_ok=True)
    output_card.write_text(card_text, encoding="utf-8")

    assert_post_redaction_clean(output_jsonl, output_card, merged_deny, username_terms)
    safe_counts: dict[str, int] = {}
    for k, v in counts.items():
        key = "DENY_TERM" if k.startswith("DENY:") else k
        safe_counts[key] = safe_counts.get(key, 0) + v
    return {
        "exit_code": st.EXIT_OK,
        "n_files": sum(v["files"] for v in kind_counts.values()),
        "n_records": sum(v["records"] for v in kind_counts.values()),
        "by_trace_kind": kind_counts,
        "dropped_system_records": dropped_system,
        "stripped_system_fields": stripped_system,
        "output_jsonl": str(output_jsonl),
        "output_card": str(output_card),
        "redactions": dict(sorted(safe_counts.items())),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prepare sanitized Gate 3 agent traces (never auto-uploads).")
    ap.add_argument("--inputs", nargs="+", type=pathlib.Path, default=list(DEFAULT_INPUT_DIRS),
                    help="Modal run-log files or directories")
    ap.add_argument("--agent-sessions", nargs="*", type=pathlib.Path, default=None,
                    help="Vibe export dirs and/or markdown agent reports (default: glob "
                         + " + ".join(DEFAULT_AGENT_SESSION_GLOBS) + " under the repo root)")
    ap.add_argument("--no-agent-sessions", action="store_true", help="Skip agent-session ingestion")
    ap.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT_JSONL)
    ap.add_argument("--card", type=pathlib.Path, default=DEFAULT_OUTPUT_CARD)
    ap.add_argument("--deny-term", action="append", default=[], help="Additional deny terms")
    ap.add_argument("--name", default="gate3-sanitized-agent-traces")
    args = ap.parse_args(argv)

    if args.no_agent_sessions:
        agent_sessions: list[pathlib.Path] = []
    elif args.agent_sessions:
        agent_sessions = list(args.agent_sessions)
    else:
        agent_sessions = default_agent_session_inputs()

    try:
        summary = prepare_sanitized_traces(
            inputs=args.inputs,
            output_jsonl=args.output,
            output_card=args.card,
            deny_terms=args.deny_term,
            dataset_name=args.name,
            agent_sessions=agent_sessions,
        )
    except (FileNotFoundError, RuntimeError, AssertionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return st.EXIT_FAIL_CLOSED if "FAIL-CLOSED" in str(exc) else st.EXIT_USAGE

    print(json.dumps(summary, indent=2, sort_keys=True))
    return st.EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
