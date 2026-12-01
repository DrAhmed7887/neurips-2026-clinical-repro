#!/usr/bin/env python3
"""Sanitize agent traces for publication as a Hugging Face Hub dataset.

Hackathon mandatory Space item: the sanitized agent trace (personal data, tokens,
API keys and local paths stripped). Reads Mistral Vibe exports (export.json with a
"sessions" list, session/*.json, *.jsonl) or generic JSON / Markdown trace files.

Deterministic redaction:
- Secret shapes: HF tokens, OpenAI/Anthropic/Mistral-style keys, OpenRouter keys,
  Google/Gemini API keys, GitHub tokens and fine-grained PATs, Modal keys, Maritime
  and OpenServ keys, AWS access key ids, Slack tokens, Bearer tokens, JWTs,
  private-key headers -> <REDACTED:NAME>.
- Env-style secret assignments (MODAL_TOKEN_ID=..., GEMINI_API_KEY=..., etc.): the
  variable name is kept, the value becomes <REDACTED:ENV_SECRET_ASSIGN>. Shell
  references such as $GEMINI_API_KEY are not secrets and are left alone. The same
  names used as JSON object keys have their scalar value redacted.
- PII: email addresses, IPv4 addresses, absolute home paths
  (/Users/<name>/..., /home/<name>/... -> <HOME>/...) -> placeholders.
- Patient metadata: explicit PHI markers (patient_id, mrn, dob, date_of_birth, ssn)
  as key/value text or JSON object keys -> <REDACTED:PATIENT_META> (key kept).
- User metadata: the JSON object key "username" -> <REDACTED:USER_META> (key kept).
- Configurable deny-list terms (--deny-term) -> <DENY:term>.

Fail-closed: the sanitized output is re-scanned against the canonical secret shapes;
if ANY secret shape survives, nothing is written and the CLI exits 4.

CLI:
  python3 tools/sanitize_trace.py export.json session/ trace.jsonl notes.md \
      --output clean.jsonl [--card README.md] [--deny-term AcmeCorp] [--name my-trace]

Exit codes: 0 clean, 2 usage/input error (including malformed JSON/JSONL input, which
exits cleanly with no traceback), 4 fail-closed (a secret shape survived).

Library use: import sanitize_trace; redact_text / sanitize_obj / sanitize_file / main.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_FAIL_CLOSED = 4

# Canonical secret shapes. Fail-closed validation ALWAYS uses this private list;
# redaction uses SECRET_PATTERNS (same content, separately patchable in tests).
# Order matters: specific shapes (sk-ant-, sk-or-v1-) come before the generic sk- shape so
# they keep their own label; the generic env-assignment rule runs last.
_ENV_SECRET_NAMES = ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "SERV_API_KEY", "MARITIME_API_KEY",
                     "GEMINI_API_KEY", "OPENROUTER_API_KEY", "MISTRAL_API_KEY")
_PHI_KEY_NAMES = ("patient_id", "mrn", "dob", "date_of_birth", "ssn")
# user-identity metadata keys (e.g. the OS login recorded in a Vibe session/meta.json)
_USER_META_KEY_NAMES = ("username",)

_CANONICAL_SECRET_PATTERNS: List[Tuple[str, str]] = [
    ("HF_TOKEN", r"\bhf_[A-Za-z0-9]{20,}\b"),
    ("ANTHROPIC_KEY", r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"),
    ("OPENROUTER_KEY", r"\bsk-or-v1-[A-Za-z0-9]{20,}\b"),
    ("OPENAI_STYLE_KEY", r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    ("GITHUB_TOKEN", r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    ("GITHUB_FINE_GRAINED_PAT", r"\bgithub_pat_[A-Za-z0-9_]{22,}\b"),
    ("MODAL_ACCESS_KEY", r"\bak-[A-Za-z0-9]{20,}\b"),
    ("MODAL_SECRET_KEY", r"\bas-[A-Za-z0-9]{20,}\b"),
    ("AWS_ACCESS_KEY_ID", r"\bAKIA[0-9A-Z]{16}\b"),
    ("SLACK_TOKEN", r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    ("BEARER_TOKEN", r"\bBearer\s+[A-Za-z0-9._~+/=-]{10,}"),
    ("JWT", r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{5,}\b"),
    ("PRIVATE_KEY_HEADER", r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    ("GOOGLE_API_KEY", r"\bAIza[0-9A-Za-z_-]{35}(?![0-9A-Za-z_-])"),
    ("MARITIME_KEY", r"\b(?:mrt|maritime)_[A-Za-z0-9_-]{16,}\b"),
    ("OPENSERV_KEY", r"\b(?:serv|osv)_[A-Za-z0-9_-]{16,}\b"),
    # NAME=value, optionally quoted (also JSON-escaped quotes). Group 1 = name, group 2 =
    # "=" with its spacing. Values already redacted (<REDACTED...) and shell references
    # ($VAR) are skipped, so the rule is idempotent and the fail-closed re-scan stays quiet.
    ("ENV_SECRET_ASSIGN",
     r"(?i)\b(" + "|".join(_ENV_SECRET_NAMES) + r")(\s*=\s*)(?:\\?[\"'])?(?!<REDACTED|\$)"
     r"[^\s\"'\\]{6,}(?:\\?[\"'])?"),
]

SECRET_PATTERNS: List[Tuple[str, str]] = list(_CANONICAL_SECRET_PATTERNS)

PII_PATTERNS: List[Tuple[str, str]] = [
    ("EMAIL", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ("IPV4", r"\b(?:(?:25[0-5]|2[0-4][0-9]|1?[0-9]?[0-9])\.){3}(?:25[0-5]|2[0-4][0-9]|1?[0-9]?[0-9])\b"),
    ("HOME_PATH", r"(?:/Users|/home)/[A-Za-z0-9._-]+"),
    # explicit PHI markers as key/value text (unquoted token or quoted multi-token); group 1 = key, group 2 = separator
    ("PATIENT_META",
     r"(?i)\b(" + "|".join(_PHI_KEY_NAMES) + r")([\"']?\s*[:=]\s*)(?!<REDACTED)"
     r"(?:\"(?!<REDACTED)[^\"\n]*\"|'(?!<REDACTED)[^'\n]*'|[^\s,\"'}\]]+)"),
]

_PLACEHOLDER: Dict[str, str] = {name: f"<REDACTED:{name}>" for name, _ in _CANONICAL_SECRET_PATTERNS}
_PLACEHOLDER.update({name: f"<REDACTED:{name}>" for name, _ in PII_PATTERNS if name != "HOME_PATH"})
_PLACEHOLDER["HOME_PATH"] = "<HOME>"
# keep the variable / field name, drop only the value
_PLACEHOLDER["ENV_SECRET_ASSIGN"] = r"\g<1>\g<2><REDACTED:ENV_SECRET_ASSIGN>"
_PLACEHOLDER["PATIENT_META"] = r"\g<1>\g<2><REDACTED:PATIENT_META>"

# JSON object keys whose scalar value is always redacted (exact name, case-insensitive)
_SENSITIVE_KEYS: Dict[str, str] = {n.lower(): "ENV_SECRET_ASSIGN" for n in _ENV_SECRET_NAMES}
_SENSITIVE_KEYS.update({n.lower(): "PATIENT_META" for n in _PHI_KEY_NAMES})
_SENSITIVE_KEYS.update({n.lower(): "USER_META" for n in _USER_META_KEY_NAMES})

TRACE_SUFFIXES = {".json", ".jsonl", ".md", ".txt"}


def _compile(pairs: Sequence[Tuple[str, str]]) -> List[Tuple[str, "re.Pattern[str]"]]:
    return [(name, re.compile(rx)) for name, rx in pairs]


def _merge(dst: Dict[str, int], src: Dict[str, int]) -> None:
    for k, v in src.items():
        dst[k] = dst.get(k, 0) + v


def redact_text(text: str, deny_terms: Sequence[str] = (),
                patterns: Optional[Sequence[Tuple[str, str]]] = None) -> Tuple[str, Dict[str, int]]:
    """Deterministically redact secrets, PII, home paths and deny-list terms from text.

    Returns (redacted_text, counts). Order is fixed: secrets, then PII, then
    deny-list terms (longest first) - so the output is deterministic.
    """
    counts: Dict[str, int] = {}
    for name, rx in _compile(patterns if patterns is not None else SECRET_PATTERNS):
        text, n = rx.subn(_PLACEHOLDER.get(name, f"<REDACTED:{name}>"), text)
        if n:
            counts[name] = counts.get(name, 0) + n
    for name, rx in _compile(PII_PATTERNS):
        text, n = rx.subn(_PLACEHOLDER.get(name, f"<REDACTED:{name}>"), text)
        if n:
            counts[name] = counts.get(name, 0) + n
    for term in sorted({t for t in deny_terms if t}, key=lambda t: (-len(t), t)):
        text, n = re.subn(re.escape(term), f"<DENY:{term}>", text, flags=re.IGNORECASE)
        if n:
            counts[f"DENY:{term}"] = counts.get(f"DENY:{term}", 0) + n
    return text, counts


def find_violations(text: str) -> List[Dict[str, Any]]:
    """Fail-closed check: canonical secret shapes still present in text.

    Never returns any part of the secret itself: only the pattern name, the
    character offset of the match, and the match length - so stderr can never
    leak even a fragment of a surviving secret.
    """
    violations: List[Dict[str, Any]] = []
    for name, rx in _compile(_CANONICAL_SECRET_PATTERNS):
        for m in rx.finditer(text):
            violations.append({"pattern": name, "location": m.start(), "length": len(m.group(0))})
    return violations


def _is_redactable_scalar(v: Any) -> bool:
    """True for a non-empty str/int/float value that is not already a placeholder."""
    if isinstance(v, bool) or not isinstance(v, (str, int, float)):
        return False
    return not (isinstance(v, str) and (not v.strip() or v.startswith("<REDACTED")))


def sanitize_obj(obj: Any, deny_terms: Sequence[str] = ()) -> Tuple[Any, Dict[str, int]]:
    """Recursively redact every string (values and keys) in a JSON-like structure."""
    counts: Dict[str, int] = {}
    if isinstance(obj, str):
        return redact_text(obj, deny_terms)
    if isinstance(obj, list):
        out = []
        for item in obj:
            s, c = sanitize_obj(item, deny_terms)
            out.append(s)
            _merge(counts, c)
        return out, counts
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            sk, ck = sanitize_obj(k, deny_terms)
            label = _SENSITIVE_KEYS.get(k.strip().lower()) if isinstance(k, str) else None
            if label and _is_redactable_scalar(v):
                out[sk] = f"<REDACTED:{label}>"
                _merge(counts, ck)
                _merge(counts, {label: 1})
                continue
            sv, cv = sanitize_obj(v, deny_terms)
            out[sk] = sv
            _merge(counts, ck)
            _merge(counts, cv)
        return out, counts
    return obj, counts


def collect_inputs(inputs: Sequence[str]) -> List[pathlib.Path]:
    """Expand files/dirs into a deterministic, de-duplicated list of trace files."""
    files: List[pathlib.Path] = []
    for raw in inputs:
        p = pathlib.Path(raw)
        if p.is_dir():
            files.extend(sorted(q for q in p.rglob("*")
                                if q.is_file() and q.suffix.lower() in TRACE_SUFFIXES))
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"input not found: {raw}")
    seen = set()
    out: List[pathlib.Path] = []
    for f in files:
        r = f.resolve()
        if r not in seen:
            seen.add(r)
            out.append(f)
    return out


def _json_records(obj: Any) -> Iterable[Tuple[str, Any]]:
    """Yield (sub_label, record) from parsed JSON: Vibe export.json (sessions list), a list, or one object."""
    if isinstance(obj, dict) and isinstance(obj.get("sessions"), list):
        for i, s in enumerate(obj["sessions"]):
            yield f"session[{i}]", s
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            yield f"item[{i}]", item
    else:
        yield "root", obj


def sanitize_file(path: "str | pathlib.Path",
                  deny_terms: Sequence[str] = ()) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Sanitize one trace file into output records: [{"source": ..., "record": ...}, ...]."""
    path = pathlib.Path(path)
    src, counts = redact_text(str(path), deny_terms)
    records: List[Dict[str, Any]] = []
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            rec, c = sanitize_obj(json.loads(line), deny_terms)
            _merge(counts, c)
            records.append({"source": src, "line": i, "record": rec})
    elif suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        for label, rec in _json_records(obj):
            srec, c = sanitize_obj(rec, deny_terms)
            _merge(counts, c)
            records.append({"source": src, "part": label, "record": srec})
    else:  # .md / .txt: the whole file is one markdown record
        text, c = redact_text(path.read_text(encoding="utf-8"), deny_terms)
        _merge(counts, c)
        records.append({"source": src, "record": {"type": "markdown", "content": text}})
    return records, counts


def dataset_card_snippet(name: str, n_records: int, n_files: int, counts: Dict[str, int]) -> str:
    """HF dataset card (README.md) snippet for the sanitized agent-trace dataset."""
    redactions = "\n".join(f"- {k}: {v}" for k, v in sorted(counts.items())) or "- (none needed)"
    return (
        "---\n"
        "license: cc-by-4.0\n"
        "tags:\n"
        "- agent-trace\n"
        "- sanitized\n"
        "- hackathon\n"
        "---\n"
        f"# {name}\n\n"
        "Sanitized agent trace published for the Hugging Face x NeurIPS 2026 ML Intern "
        "Reproducibility Hackathon (mandatory Space item: sanitized agent trace with personal "
        "data, tokens, API keys and local paths stripped).\n\n"
        f"- Records: {n_records} (from {n_files} input file(s)), one JSON object per line (JSONL)\n"
        "- Tool: `tools/sanitize_trace.py` (deterministic redaction + fail-closed validation; "
        "exits 4 if any secret shape survives redaction)\n\n"
        "## Redactions applied\n"
        f"{redactions}\n\n"
        "Secret shapes (HF / OpenAI / Anthropic / Mistral / OpenRouter / Google-Gemini / GitHub / "
        "Modal / Maritime / OpenServ / AWS / Slack keys, env-style secret assignments, Bearer "
        "tokens, JWTs, private-key headers), email addresses, IPv4 addresses, patient-metadata "
        "fields (patient_id, mrn, dob, date_of_birth, ssn), user-metadata fields (username), "
        "absolute home paths "
        "(`/Users/<name>/...`, `/home/<name>/...` -> `<HOME>/...`) and deny-list terms were "
        "replaced with placeholders before upload. The published file was re-scanned and "
        "contains zero secret-pattern matches.\n"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="sanitize_trace",
        description="Sanitize agent traces (secrets, PII, home paths, deny-list terms) into a "
                    "clean JSONL ready to upload as a HF Hub dataset; fail-closed exit 4 if any "
                    "secret shape survives.")
    ap.add_argument("inputs", nargs="+",
                    help="trace files or directories (export.json, session/*.json, *.jsonl, *.md, *.txt)")
    ap.add_argument("--output", required=True, help="clean JSONL output path")
    ap.add_argument("--card", help="optional path to write the HF dataset card (README.md) snippet")
    ap.add_argument("--deny-term", action="append", default=[],
                    help="extra term to redact everywhere (repeatable)")
    ap.add_argument("--name", default="hack-hf-neurips-repro-agent-trace",
                    help="dataset name used in the card snippet")
    args = ap.parse_args(argv)

    try:
        files = collect_inputs(args.inputs)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if not files:
        print("error: no trace files found in the given inputs", file=sys.stderr)
        return EXIT_USAGE

    all_records: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    for f in files:
        try:
            records, c = sanitize_file(f, args.deny_term)
        except json.JSONDecodeError as exc:
            # malformed JSON/JSONL input: usage error, clean exit, no traceback
            print(f"error: {f} is not valid JSON/JSONL: {exc}", file=sys.stderr)
            return EXIT_USAGE
        all_records.extend(records)
        _merge(counts, c)

    output_text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                          for r in all_records)

    violations = find_violations(output_text)
    if violations:
        print("FAIL-CLOSED: secret shapes survived redaction; nothing was written.", file=sys.stderr)
        for v in violations:
            print(f"  {v['pattern']}: match at offset {v['location']} ({v['length']} chars)",
                  file=sys.stderr)
        return EXIT_FAIL_CLOSED

    out_path = pathlib.Path(args.output)
    if out_path.parent != pathlib.Path(""):
        out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(output_text, encoding="utf-8")
    if args.card:
        card_path = pathlib.Path(args.card)
        if card_path.parent != pathlib.Path(""):
            card_path.parent.mkdir(parents=True, exist_ok=True)
        card_path.write_text(dataset_card_snippet(args.name, len(all_records), len(files), counts),
                             encoding="utf-8")
    print(f"sanitized {len(all_records)} record(s) from {len(files)} file(s) -> {out_path}")
    if counts:
        print("redactions: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print("fail-closed validation: zero secret-pattern matches in the published output")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
