"""Extended offline tests for tools/sanitize_trace.py (Phase 0 scrubber upgrade).

Covers the shapes added on 30 Nov 2026: Google/Gemini API keys, OpenRouter keys,
Maritime and OpenServ keys, env-style secret assignments, and patient-metadata
key/value scrubbing, plus fail-closed exit 4 for each new canonical shape.

Every fake secret below is built by string concatenation, so this file never holds a
literal secret shape (the CI secret scan greps the whole tree).

Run: python3 -m pytest -q tests/test_sanitizer_extended.py
"""
from __future__ import annotations

import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import sanitize_trace as st  # noqa: E402

# --- fake secrets, built by concatenation (never a literal in this file) ---
GOOGLE_KEY = "AIza" + "SyDummy" + "x7Kq2" * 5 + "abc"           # AIza + 35 chars
OPENROUTER_KEY = "sk-or-" + "v1-" + "d3adb33f" * 4               # sk-or-v1- + 32 chars
MARITIME_KEY = "mrt" + "_" + "live_" + "Q9w8E7r6T5y4U3i2"         # mrt_ + 21 chars
MARITIME_LONG = "maritime" + "_" + "Zx" * 10                      # maritime_ + 20 chars
OPENSERV_KEY = "serv" + "_" + "Pk" * 9                            # serv_ + 18 chars
OSV_KEY = "osv" + "_" + "Lm-n_" * 4                               # osv_ + 20 chars
ENV_VALUE = "tok" + "Value" + "123456"                            # 14 chars, no known shape

NEW_SHAPES = {
    "GOOGLE_API_KEY": GOOGLE_KEY,
    "OPENROUTER_KEY": OPENROUTER_KEY,
    "MARITIME_KEY": MARITIME_KEY,
    "OPENSERV_KEY": OPENSERV_KEY,
}

ENV_NAMES = ["MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "SERV_API_KEY", "MARITIME_API_KEY",
             "GEMINI_API_KEY", "OPENROUTER_API_KEY", "MISTRAL_API_KEY"]


def test_google_key_shape_is_35_chars_after_prefix():
    assert len(GOOGLE_KEY) == 39
    clean, counts = st.redact_text(f"gemini key {GOOGLE_KEY} end")
    assert clean == "gemini key <REDACTED:GOOGLE_API_KEY> end"
    assert counts == {"GOOGLE_API_KEY": 1}


@pytest.mark.parametrize("name,secret", sorted(NEW_SHAPES.items()))
def test_each_new_shape_is_redacted_and_flagged(name, secret):
    text = f"value: {secret} ."
    assert {v["pattern"] for v in st.find_violations(text)} >= {name}
    clean, counts = st.redact_text(text)
    assert secret not in clean
    assert f"<REDACTED:{name}>" in clean
    assert counts.get(name) == 1
    assert st.find_violations(clean) == []


def test_openrouter_keeps_its_own_label_not_generic_sk():
    clean, counts = st.redact_text(OPENROUTER_KEY)
    assert clean == "<REDACTED:OPENROUTER_KEY>"
    assert "OPENAI_STYLE_KEY" not in counts


@pytest.mark.parametrize("secret,name", [(MARITIME_LONG, "MARITIME_KEY"), (OSV_KEY, "OPENSERV_KEY")])
def test_alternate_prefixes(secret, name):
    clean, counts = st.redact_text(f"k={secret}")
    assert secret not in clean and counts.get(name) == 1


def test_short_lookalikes_are_not_redacted():
    text = "mrt_short serv_tiny osv_x AIzaShort sk-or-v1-abc"
    clean, counts = st.redact_text(text)
    assert clean == text and counts == {}
    assert st.find_violations(text) == []


@pytest.mark.parametrize("var", ENV_NAMES)
@pytest.mark.parametrize("fmt", ["{v}={x}", "{v} = {x}", '{v}="{x}"', "export {v}='{x}'"])
def test_env_secret_assignment_keeps_name_drops_value(var, fmt):
    text = fmt.format(v=var, x=ENV_VALUE)
    assert any(v["pattern"] == "ENV_SECRET_ASSIGN" for v in st.find_violations(text))
    clean, counts = st.redact_text(text)
    assert ENV_VALUE not in clean
    assert var in clean and "<REDACTED:ENV_SECRET_ASSIGN>" in clean
    assert counts.get("ENV_SECRET_ASSIGN") == 1
    assert st.find_violations(clean) == []


def test_env_assignment_is_case_insensitive_and_idempotent():
    clean, _ = st.redact_text(f"gemini_api_key={ENV_VALUE}")
    assert clean == "gemini_api_key=<REDACTED:ENV_SECRET_ASSIGN>"
    again, counts = st.redact_text(clean)
    assert again == clean and counts == {}


def test_env_assignment_with_known_shape_value_is_clean():
    clean, _ = st.redact_text(f"GEMINI_API_KEY={GOOGLE_KEY}\nOPENROUTER_API_KEY={OPENROUTER_KEY}")
    assert GOOGLE_KEY not in clean and OPENROUTER_KEY not in clean
    assert "GEMINI_API_KEY=" in clean and "OPENROUTER_API_KEY=" in clean
    assert st.find_violations(clean) == []


def test_env_shell_reference_and_short_values_are_left_alone():
    text = "MODAL_TOKEN_ID=$MODAL_TOKEN_ID MISTRAL_API_KEY=abc"
    clean, counts = st.redact_text(text)
    assert clean == text and counts == {}


def test_env_assignment_detected_in_json_escaped_output():
    """The fail-closed re-scan runs on json.dumps output, where quotes are escaped."""
    blob = json.dumps({"cmd": f'MODAL_TOKEN_SECRET="{ENV_VALUE}"'})
    assert any(v["pattern"] == "ENV_SECRET_ASSIGN" for v in st.find_violations(blob))


@pytest.mark.parametrize("text,key", [
    ("patient_id: P-000123", "patient_id"),
    ("MRN=88812345", "MRN"),
    ("dob: 1990-01-01", "dob"),
    ('"date_of_birth": "1985-06-15"', "date_of_birth"),
    ("ssn='000-12-3456'", "ssn"),
])
def test_patient_metadata_text_is_scrubbed(text, key):
    value = text.split(":", 1)[-1] if ":" in text else text.split("=", 1)[-1]
    value = value.strip().strip("'\"")
    clean, counts = st.redact_text(text)
    assert value not in clean
    assert key in clean and "<REDACTED:PATIENT_META>" in clean
    assert counts.get("PATIENT_META") == 1
    again, c2 = st.redact_text(clean)
    assert again == clean and "PATIENT_META" not in c2


def test_patient_metadata_does_not_touch_ordinary_words():
    text = "the doberman ran; transmrn is not a key; ssnake: 5"
    clean, counts = st.redact_text(text)
    assert clean == text and counts == {}


def test_sanitize_obj_redacts_sensitive_json_keys():
    obj = {"patient_id": "P-000123", "MRN": 88812345, "dob": "1990-01-01",
           "MODAL_TOKEN_SECRET": ENV_VALUE, "gemini_api_key": ENV_VALUE,
           "ok": True, "n": 5, "note": "fine", "ssn": None, "nested": [{"Date_Of_Birth": "x1"}]}
    clean, counts = st.sanitize_obj(obj)
    blob = json.dumps(clean)
    assert ENV_VALUE not in blob and "P-000123" not in blob and "88812345" not in blob
    assert clean["patient_id"] == "<REDACTED:PATIENT_META>"
    assert clean["MRN"] == "<REDACTED:PATIENT_META>"
    assert clean["MODAL_TOKEN_SECRET"] == "<REDACTED:ENV_SECRET_ASSIGN>"
    assert clean["nested"][0]["Date_Of_Birth"] == "<REDACTED:PATIENT_META>"
    assert clean["ok"] is True and clean["n"] == 5 and clean["note"] == "fine"
    assert clean["ssn"] is None
    assert counts["PATIENT_META"] == 4 and counts["ENV_SECRET_ASSIGN"] == 2


def test_new_names_are_canonical_and_mirrored_in_secret_patterns():
    canon = dict(st._CANONICAL_SECRET_PATTERNS)
    for name in [*NEW_SHAPES, "ENV_SECRET_ASSIGN"]:
        assert name in canon
        assert name in dict(st.SECRET_PATTERNS)
    assert "PATIENT_META" in dict(st.PII_PATTERNS)


# ------------------------- fail-closed CLI (exit 4) -------------------------

def _trace(tmp_path: pathlib.Path, secret_line: str) -> pathlib.Path:
    src = tmp_path / "trace.jsonl"
    src.write_text(json.dumps({"role": "assistant", "content": secret_line}) + "\n",
                   encoding="utf-8")
    return src


@pytest.mark.parametrize("name,secret", sorted(NEW_SHAPES.items()))
def test_main_fail_closed_exit_4_for_each_new_shape(tmp_path, monkeypatch, capsys, name, secret):
    src = _trace(tmp_path, f"using {secret} now")
    out = tmp_path / "clean.jsonl"
    # simulate a redaction miss for this shape; the canonical validator must still refuse.
    # An OpenRouter key is also caught by the generic sk- rule, so drop both for that case.
    missed = {name} | ({"OPENAI_STYLE_KEY"} if name == "OPENROUTER_KEY" else set())
    monkeypatch.setattr(st, "SECRET_PATTERNS", [p for p in st.SECRET_PATTERNS if p[0] not in missed])
    rc = st.main([str(src), "--output", str(out)])
    assert rc == st.EXIT_FAIL_CLOSED == 4
    assert not out.exists()
    err = capsys.readouterr().err
    assert name in err
    assert secret not in err and secret[:8] not in err


def test_main_fail_closed_exit_4_for_env_assignment(tmp_path, monkeypatch, capsys):
    src = _trace(tmp_path, f"MODAL_TOKEN_SECRET={ENV_VALUE}")
    out = tmp_path / "clean.jsonl"
    monkeypatch.setattr(st, "SECRET_PATTERNS",
                        [p for p in st.SECRET_PATTERNS if p[0] != "ENV_SECRET_ASSIGN"])
    rc = st.main([str(src), "--output", str(out)])
    assert rc == 4 and not out.exists()
    err = capsys.readouterr().err
    assert "ENV_SECRET_ASSIGN" in err and ENV_VALUE not in err


def test_main_happy_path_with_all_new_shapes_and_phi(tmp_path, capsys):
    lines = [f"{k} {v}" for k, v in sorted(NEW_SHAPES.items())]
    lines += [f"{n}={ENV_VALUE}" for n in ENV_NAMES]
    lines += ["patient_id: P-000123", "mrn=88812345"]
    src = tmp_path / "notes.md"
    src.write_text("\n".join(lines) + "\n", encoding="utf-8")
    jsrc = tmp_path / "rec.json"
    jsrc.write_text(json.dumps({"dob": "1990-01-01", "MISTRAL_API_KEY": ENV_VALUE}),
                    encoding="utf-8")
    out = tmp_path / "out" / "clean.jsonl"
    card = tmp_path / "out" / "README.md"
    rc = st.main([str(src), str(jsrc), "--output", str(out), "--card", str(card)])
    assert rc == 0
    text = out.read_text(encoding="utf-8")
    assert st.find_violations(text) == []
    for raw in [*NEW_SHAPES.values(), ENV_VALUE, "P-000123", "88812345", "1990-01-01"]:
        assert raw not in text
    card_text = card.read_text(encoding="utf-8")
    assert "PATIENT_META" in card_text and "ENV_SECRET_ASSIGN" in card_text
    assert "zero secret-pattern matches" in capsys.readouterr().out


def test_google_key_trailing_hyphen_and_quoted_multitoken_phi():
    gkey = "AIza" + "SyDummy000111222333444555666777888-"  # 4 + 35 = 39 chars ending in '-'
    txt, counts = st.redact_text(f'key={gkey} dob: "Jan 1, 1990" patient_id: "ABC 123"')
    assert gkey not in txt and "Jan 1, 1990" not in txt and "ABC 123" not in txt
    assert counts["GOOGLE_API_KEY"] == 1 and counts["PATIENT_META"] == 2
    assert st.find_violations(gkey)[0]["pattern"] == "GOOGLE_API_KEY"


def test_prepare_sanitized_traces_excludes_sealed_and_private_and_passes_assertions(tmp_path: pathlib.Path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import prepare_sanitized_traces as pst  # noqa: E402

    log_dir = tmp_path / "logs" / "ecg-sharded"
    priv_dir = log_dir / "privacy-private"
    log_dir.mkdir(parents=True)
    priv_dir.mkdir(parents=True)

    term_a = "rw" + "th"
    term_b = "aa" + "chen"
    # Excluded files that must never appear in clean output
    (priv_dir / "secret_notes.json").write_text(json.dumps({"leak": "DO_NOT_INCLUDE_PRIV"}), encoding="utf-8")
    (log_dir / "SEALED_grader_audit_key_n100.json").write_text(json.dumps({"leak": "DO_NOT_INCLUDE_SEALED"}), encoding="utf-8")

    # Included files with paths, deny terms, secrets, and PHI
    (log_dir / "run.log").write_text(
        f"path /Users/testuser/work {term_a} {term_b} key={GOOGLE_KEY} patient_id=P-4242\n",
        encoding="utf-8",
    )
    (log_dir / "run.json").write_text(
        json.dumps({"patient_id": "P-9999", "note": f"{OPENROUTER_KEY} /home/alice/x"}),
        encoding="utf-8",
    )

    out_jsonl = tmp_path / "out" / "clean_traces.jsonl"
    out_card = tmp_path / "out" / "README.md"
    summary = pst.prepare_sanitized_traces(
        inputs=[log_dir],
        output_jsonl=out_jsonl,
        output_card=out_card,
    )
    assert summary["exit_code"] == 0
    assert summary["n_files"] == 2
    clean_text = out_jsonl.read_text(encoding="utf-8")
    card_text = out_card.read_text(encoding="utf-8")
    assert "DO_NOT_INCLUDE_PRIV" not in clean_text
    assert "DO_NOT_INCLUDE_SEALED" not in clean_text
    assert "P-4242" not in clean_text and "P-9999" not in clean_text
    assert "/Users/" not in clean_text and "/home/" not in clean_text
    assert term_a not in clean_text.lower() and term_b not in clean_text.lower()
    assert "apache-2.0" in card_text.lower()
    assert "HOLD FOR HUMAN REVIEW" in card_text
    pst.assert_post_redaction_clean(out_jsonl, out_card)


def test_sanitize_obj_redacts_username_as_user_meta():
    login = "test" + "login" + "42"
    clean, counts = st.sanitize_obj({"username": login, "nested": {"Username": login}, "n": 1})
    assert clean["username"] == "<REDACTED:USER_META>"
    assert clean["nested"]["Username"] == "<REDACTED:USER_META>"
    assert login not in json.dumps(clean)
    assert counts["USER_META"] == 2 and clean["n"] == 1


def test_prepare_sanitized_traces_ingests_vibe_session_and_strips_system(tmp_path: pathlib.Path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import prepare_sanitized_traces as pst  # noqa: E402

    login = "vibe" + "tester"
    sys_text = "SYSTEM_PROMPT_" + "MUST_NOT_SURVIVE"
    rules_text = "USER_RULES_" + "MUST_NOT_SURVIVE"
    ok_text = "assistant reply " + "kept"

    log_dir = tmp_path / "logs" / "ecg-sharded"
    log_dir.mkdir(parents=True)
    (log_dir / "run.log").write_text("modal run ok\n", encoding="utf-8")

    vibe = tmp_path / "work" / "vibe_data_grill_test"
    journal = vibe / "session" / "journal"
    journal.mkdir(parents=True)
    (vibe / "export.json").write_text(json.dumps({
        "session_id": "s-1", "outcome": "finished", "steps": 3, "cost_usd": 0.0,
        "usage": {"input_tokens": 10, "output_tokens": 5},
        "config": {"active_model": "mistral-test", "providers": ["SECRET_PROVIDER_CFG"]},
        "warnings": ["DROP_ME_WARNING"],
    }), encoding="utf-8")
    (vibe / "session" / "meta.json").write_text(json.dumps({
        "session_id": "s-1", "username": login,
        "origin_directory": f"/Users/{login}/Projects/repo",
    }), encoding="utf-8")
    events = [
        {"type": "message", "role": "system", "content": sys_text},
        {"type": "system_prompt", "content": sys_text},
        {"type": "core_input", "payload": {"checkpoint_system_instructions": sys_text,
                                           "checkpoint_settings": rules_text,
                                           "input": {"text": f"user asks, home /home/{login}/x"}}},
        {"type": "message", "role": "assistant", "content": f"{ok_text} by {login}"},
    ]
    (journal / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n",
                                         encoding="utf-8")
    report = tmp_path / "results" / "gate3" / "mistral_data_grill_test.md"
    report.parent.mkdir(parents=True)
    report.write_text("# grill report\nall clear\n", encoding="utf-8")

    out_jsonl = tmp_path / "out" / "clean_traces.jsonl"
    out_card = tmp_path / "out" / "README.md"
    summary = pst.prepare_sanitized_traces(
        inputs=[log_dir], output_jsonl=out_jsonl, output_card=out_card,
        agent_sessions=[vibe, report],
    )
    assert summary["exit_code"] == 0
    kinds = summary["by_trace_kind"]
    # export summary + meta + 2 surviving journal lines (2 system records dropped)
    assert kinds["agent_session"]["records"] == 4
    assert kinds["agent_session_report"]["records"] == 1
    assert kinds["modal_run_log"]["records"] == 1
    assert summary["dropped_system_records"] == 2
    assert summary["stripped_system_fields"] == 2

    text = out_jsonl.read_text(encoding="utf-8")
    card = out_card.read_text(encoding="utf-8")
    for leaked in (sys_text, rules_text, login, "SECRET_PROVIDER_CFG", "DROP_ME_WARNING",
                   "/Users/", "/home/"):
        assert leaked not in text, leaked
        assert leaked not in card, leaked
    assert ok_text in text
    assert "<REDACTED:USER_META>" in text

    recs = [json.loads(line) for line in text.splitlines() if line.strip()]
    export_rec = next(r for r in recs if r.get("part") == "export_summary")
    assert set(export_rec["record"]) == {"session_id", "outcome", "steps", "usage", "cost_usd",
                                         "active_model"}
    assert export_rec["record"]["active_model"] == "mistral-test"
    meta_rec = next(r for r in recs if r.get("part") == "session_meta")
    assert meta_rec["record"]["username"] == "<REDACTED:USER_META>"
    assert all(r["trace_kind"] in {"agent_session", "agent_session_report", "modal_run_log"} for r in recs)
    for r in recs:
        if r["trace_kind"] == "agent_session":
            assert pst.find_system_payloads(r["record"]) == []

    assert "| `agent_session` | 4 |" in card
    assert "| `modal_run_log` | 1 |" in card
    pst.assert_post_redaction_clean(out_jsonl, out_card, username_terms=[login])
