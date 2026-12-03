# JUDGES.md

Judging criteria as published on the live org card ([Neurips-2026-MLIntern-Repro](https://huggingface.co/Neurips-2026-MLIntern-Repro)), verified Mon 30 Nov 2026: **7 award categories, $11,000+ in total prizes**, and a fixed per-paper Space contract. Reproducing **at least 1 paper qualifies for all categories**. The live claim list holds **2,075 papers** (papers Space, ~17:28 CET; limit 5 per person). Any AI agent is allowed; the submission form asks for agent + model + human involvement level.

## Award categories (org card, 30 Nov 2026)

| Category | Prize | What wins (per org card) |
|---|---|---|
| Best Reproduction on Modal | **$5,000** Modal credits | Clean, complete, easy to re-run on Modal; code, logs, results, trace on the Hub |
| Best RL environment | $1,000 Maritime LLM credits | Harbor or OpenEnv format |
| Best workflow app | $1,000 Modal credits | Gradio workflow app comparing the paper vs earlier work or connecting to a related model |
| Best explainer | $1,000 Modal credits | Visualization or interactive Space explaining the paper to a general audience |
| Best falsification | $1,000 Lor credits (Mirendil) | Script + clear proof of a paper error or an official code bug |
| Open artifact | $1,000 Modal credits | Model, dataset, or tool |
| Community choice | $1,000 Modal credits | Community vote |

## Per-paper submission contract (exactly 1 public Space per paper)

| Requirement (org card) | Evidence in our Space | Status |
|---|---|---|
| Code: one script running the experiment start to finish | `scripts/run_0{1..4}_*.py` + Modal lane `modal_runners/run_01..04_*_modal.py` (RUN.md) | done (`verified` on Papers 1–3; `falsified` on Paper 4 locked `organ_union` ROI — see [RESULTS_LEDGER.md](RESULTS_LEDGER.md)) |
| Environment: exact software versions | per-paper `requirements-*.txt` + remote `environment.json` captured inside the GPU container (master plan §6.2) | done (`verified` on Papers 1–3; `falsified` on Paper 4 locked `organ_union` ROI — see [RESULTS_LEDGER.md](RESULTS_LEDGER.md)) |
| Results: paper reported number vs our number | Space README table; every number links to a [RESULTS_LEDGER.md](RESULTS_LEDGER.md) row | done (`verified` on Papers 1–3; `falsified` on Paper 4 locked `organ_union` ROI — see [RESULTS_LEDGER.md](RESULTS_LEDGER.md)) |
| Logs: full output of each run, including failed runs | `logs/` + run folders `runs/<paper>/<run_id>/` | done (`verified` on Papers 1–3; `falsified` on Paper 4 locked `organ_union` ROI — see [RESULTS_LEDGER.md](RESULTS_LEDGER.md)) |
| Verdict: `verified`, `falsified`, or `inconclusive`, with a short reason | Space README + `logs/VERDICT_TEMPLATE.md`; rules in [docs/CONTRACTS.md](docs/CONTRACTS.md) | done (`verified` on Papers 1–3; `falsified` on Paper 4 locked `organ_union` ROI — see [RESULTS_LEDGER.md](RESULTS_LEDGER.md)) |
| Agent trace: log of the AI agent session, saved to a public Hub dataset | `tools/sanitize_trace.py` (fail-closed, exit 4) → Ahmed reviews → public Hub dataset | done — live at [DrZayed/neurips-2026-clinical-repro-traces](https://huggingface.co/datasets/DrZayed/neurips-2026-clinical-repro-traces) (`789` records, `Apache-2.0`) |

Recommended HF stack (org card): `hf` CLI (`hf skills add --global`), HF Jobs, HF Buckets, Trackio, Inference Providers, Modal GPUs, Spaces.

## Our award-targeting map (master plan v4: 3+1 portfolio, Slot 5 dropped)

| Category | Prize | Our concrete target |
|---|---|---|
| Best Reproduction on Modal | $5,000 | **Primary.** Papers 1–3 end-to-end on Modal (Paper 4 if its time-box passes): persistent Volumes, resumable run IDs, remote environment capture, `--dry-run` default, `--confirm-gpu` only after Ahmed's "yes", zero persistent endpoints |
| Best explainer | $1,000 | Companion award Space `DrZayed/repro-ecg-reasoning-explainer` (fast static `sdk: static` 12-lead ECG explainer with 45s audio; Paper 3's single official submission Space is `DrZayed/repro-ecg-reasoning-benchmark`) |
| Open artifact | $1,000 | Sanitized agent traces (`DrZayed/neurips-2026-clinical-repro-traces`) + public HF Bucket (`DrZayed/neurips-2026-clinical-repro-artifacts`) + `tools/sanitize_trace.py` |
| Best RL environment | $1,000 | Companion award Space `DrZayed/ecg-stepenv-openenv` (`ECG-StepEnv`, `OpenEnv` format; replays cached outputs; Maritime spend `< $50`). **Live Maritime sandbox verification:** sandbox `sbx-iu3ctlspkorlmbwm` ran all 5 `ECG-StepEnv` baselines; cost `$0.000063`; `0` sandboxes left running ([RESULTS_LEDGER.md](RESULTS_LEDGER.md), `C3-StepEnv`) |
| Best workflow app | $1,000 | Runnable Gradio 5.29 `app.py` staged in each per-paper Space Files (static-hosted at `$0` because HF Hub returns `402` for `cpu-basic` Gradio hosting without PRO) |
| Best falsification | $1,000 | **Paper 4 (`2509.23355`, Contract C4 `falsified` on locked `organ_union` ROI; ROI-dependent / `inconclusive` as a paper-error bug):** standalone proof script [scripts/analyze_p4_roi_falsification.py](scripts/analyze_p4_roi_falsification.py) + report [results/gate3/p4_roi_falsification_analysis.md](results/gate3/p4_roi_falsification_analysis.md) proving paired `body_hu − organ_union` ROI collapse (`+0.365 [0.289, 0.443]` trans, `+0.370 [0.313, 0.431]` affine, 24-volume clustered), sub-voxel range-restriction association (`Spearman +0.45..+0.75`), and quoting `arXiv:2509.23355v1` Appendix C.3's omission of the Abdomen CT ROI mask alongside its ACDC cardiac organ-ROI caveat |
| Community choice | $1,000 | Public per-paper Spaces with an honest trail (`NOT RUN` → measured → verdict) |

## Agent and human-involvement declaration (for the submission form)

- **Agents used:** **Mistral Vibe** (`vibe` CLI, primary code builder and trace generator), **Claude Code** (CLI; precision engineering: sanitizer, statistics scripts, contracts, Paper 4 math, drafting), **Antigravity** (Gemini 4 family; orchestration, audits and plan reviews; non-commercial use), **Mirendil Lor** (Fable desktop agent; independent clean-room statistical and provenance audit, report in [results/gate3/lor_independent_audit.md](results/gate3/lor_independent_audit.md)), and **Lovable** (frontend generator for the static Best Explainer UI in `spaces/03-ecg-explainer-static/`). Declare each model exactly as used in the trace; any other agent that touches the repo is added here before submission.
- **Human involvement:** Ahmed (physician, PI) designs and signs every evaluation decision (contracts, controls, tolerances, error taxonomy), approves every paid run with a named cap ("yes" per run card), reviews every sanitized trace before upload, and clicks submit. For the grader audit, Ahmed chose an **automated blinded LLM-as-a-Judge audit** (Claude Sonnet, `C3-LLM-Audit`, Cohen's `kappa = 1.000`, `n=100`) over manual scoring; it is explicitly labelled as **automated, not human clinician grading**. No agent launches paid compute or publishes anything on its own.

## Day-0 lines

- **Consequential agent action:** the judged workflow is the logged run itself. Agents run scripts and write files; any GPU run, spend or public release needs Ahmed's explicit "yes" first.
- **Judge line:** a judge opens one public Space per paper and sees the paper's reported number, our number, the full logs (including failed runs) and a verdict with a reason, plus a link to the sanitized agent trace on the Hub.
- **Stake line:** whoever relies on a published claim (a clinician-facing safety score, a benchmark ranking) is told whether it held up, including when it did not.
- **Honest-scale rule:** each Space README says if steps or data were reduced (e.g. Paper 4 = Abdomen CT only); falsified verdicts need a script that shows the problem. "Research only, not for clinical use" on every Space.

## Dates and provenance (verified)

- Registration closed 29 Nov 2026 23:59 GMT; event 30 Nov – 13 Dec 2026; submission deadline 13 Dec 2026 (hour not published); our freeze Thu 10 Dec, submit-by Fri 11 Dec. Source: HF org page and welcome email, 30 Nov 2026.
- Verification provenance: every public number traces to a row in [RESULTS_LEDGER.md](RESULTS_LEDGER.md) (run ID, git SHA, `environment.json`, log path); the locked targets, tolerances and verdict rules are in [docs/CONTRACTS.md](docs/CONTRACTS.md) (contract SHA `516ad42`). Fresh-clone reproducibility verified on **Hugging Face Jobs** ([DrZayed/6b105cd0219d723235d48bd4](https://huggingface.co/jobs/DrZayed/6b105cd0219d723235d48bd4), `cpu-basic`, `STAGE: COMPLETED`: `DrAhmed7887/neurips-2026-clinical-repro@700f3e8`, `393 passed, 6 skipped`, all 5 `ECG-StepEnv` baselines, `scripts/analyze_p4_roi_falsification.py`, `AUDIT_KAPPA=1.0`, `P4_ROWS=320`, `HF_JOB_FINAL_VERIFY=OK`; prior verified run [DrZayed/6b0f65cb6c5d61fff194847a](https://huggingface.co/jobs/DrZayed/6b0f65cb6c5d61fff194847a)). Public artifact bundle mirrored to **Hugging Face Buckets** at [DrZayed/neurips-2026-clinical-repro-artifacts](https://huggingface.co/buckets/DrZayed/neurips-2026-clinical-repro-artifacts).
- Claim list: live, 2,075 papers, all 4 targets present. Submission form: Gradio app + MCP server, link still `TBD` on org card v19 (verified 2 Dec 2026). Office hours: Modal Dec 2 9am PT, Mirendil Dec 3 10am PT.

## Review and fix backlog

| Date | Source | Finding | Est. hours | Status |
|---|---|---|---|---|
| 2026-11-20 | dates check | Submission form, participant guide and Space template were TBD on the org card | 0.2 h | done 30 Nov: criteria, categories and contract published; form link still TBD |
| 2026-11-30 | live org card re-check | 7 categories ($11,000+) and 6-item Space contract captured | 0.2 h | done |
| 2026-11-30 | master plan v4 reconcile | Paper count `1,750` → `2,075`; single agent of record → full multi-agent declaration; RL environment now targeted (ECG-StepEnv) | 0.3 h | done |
| 2026-11-30 | backlog | Live Maritime RL prize format (`Harbor` vs `OpenEnv`) and prize eligibility of non-commercial assets: re-read on the org card, save the quote + URL | 0.2 h | done (`OpenEnv` implemented in `environments/ecg_stepenv/`; per-asset license audit in [docs/LICENSE_AUDIT.md](docs/LICENSE_AUDIT.md)) |
