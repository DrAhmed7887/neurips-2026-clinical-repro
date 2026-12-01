# License audit (Phase 0, per asset)

**Status:** DRAFT, 30 Nov 2026. Required by `docs/MASTER_PLAN_NOV30.md` §10: Gate 0 needs **no blocking "unknown"**.

**How each row was checked**
- "Hub API, 30 Nov" = the `cardData.license` field read from `huggingface.co/api/{models,datasets}/<id>` on 30 Nov 2026 (this is the license the uploader declares on the card, not a legal reading of the license text).
- "GitHub API, 30 Nov" = `api.github.com/repos/<repo>/license` (`spdx_id` of the LICENSE file) read on 30 Nov 2026.
- "PLAN" = recorded in `0N-*/PLAN-*.md` or `DATA_CARD.md` (18 Nov), not re-read today.
- **Verified 30 Nov (`research_evidence/leads/`):** Workstream 3 checked HF API/cards, GitHub `LICENSE`/`setup.cfg`, Learn2Reg Datasets page, and Org Card v17 (`Neurips-2026-MLIntern-Repro/README`). Remaining `[VERIFY ON FETCH]` items (such as the PhysioNet PTB-XL page or Gemma HTML text) are noted explicitly below.

## Per-asset table

| # | Asset | Used in | License | Source of the reading | Main obligations | Open question | Blocking? |
|---|---|---|---|---|---|---|---|
| 1 | PTB-XL v1.0.3 ECG waveforms (PhysioNet) | C3 | `CC-BY-4.0` | PLAN / `ecg-reasoning-benchmark` README L402 -> `physionet.org/content/ptb-xl/1.0.3/` | Attribution (cite dataset + paper) | Direct PhysioNet HTML page `[VERIFY ON FETCH]`; CC-BY-4.0 allows rendered figures with attribution | No |
| 2 | `Jwoo5/ECG-Reasoning-Benchmark` QA data (`data/ptbxl.jsonl`) | C3 | `ODbL` | Hub API, 30 Nov (`odbl`) | Attribution; **share-alike for derived databases** (any published derived QA/answer table stays ODbL) | Which of our outputs count as a "derived database" (e.g. per-case outputs joined to the QA rows) vs a "produced work" | Decide per file before upload |
| 3 | `Jwoo5/ecg-reasoning-benchmark` code @ `81ed55b79d` | C3 | `MIT` | GitHub API, 30 Nov | Keep copyright + license notice | — | No |
| 4 | `Qwen/Qwen3-VL-8B-Instruct` weights | C3 | `Apache-2.0` | Hub API, 30 Nov (`apache-2.0`) | Keep notice; no trademark use | — | No |
| 5 | `google/gemma-3-4b-it` | C1 | Gemma terms (`gemma`), gated `manual`, access accepted | Hub API + `track_c_claims_licenses.md` (30 Nov) | Follow the Gemma terms and prohibited-use policy; **don't redistribute weights**; outputs may be published | Full Gemma legal text link `[VERIFY ON FETCH]` if redistributing model derivatives | No |
| 6 | `google/medgemma-4b-it` | C1 (+ C3 baseline candidate) | `other` / `health-ai-developer-foundations` (`developers.google.com/health-ai-developer-foundations/terms`), gated `auto`, access accepted | Hub API + `track_c_claims_licenses.md` (30 Nov) | Follow Health AI Developer Foundations terms; **don't redistribute weights** | Check clinical-use disclaimer requirements before Space release | No |
| 7 | `swordhealth/MindGuard-8B`, `-4B`, `MindGuard-testset` | C2 | `CC-BY-NC-SA-4.0` (8B and testset Hub API, 30 Nov; 4B per PLAN) | Hub API, 30 Nov | **Non-commercial**; attribution; **share-alike on adaptations** (keep the license header on derived files) | Does share-alike cover our derived outputs? Not automatically every output: decide per file. Non-commercial vs cash/credit prizes: see "Prize eligibility" | Prize question only |
| 8 | `SWORDHealth/neurips2026-mindguard` code @ `07e9a979fd` | C2 | `Apache-2.0` | GitHub API, 30 Nov | Keep notice | — | No |
| 9 | `Qwen/Qwen3Guard-Gen-8B` / `-4B` | C2 | `Apache-2.0` (verified in repo `LICENSE` files) | Hub API + `track_c_claims_licenses.md` (30 Nov) | Keep notice | — | No |
| 10 | `MedARC-AI/medmarks` code @ `154710b74e` | C1 | `MIT` (`Copyright (c) 2025 Sophont`) | GitHub raw `LICENSE` + `track_c_claims_licenses.md` (30 Nov) | Keep notice | — | No |
| 11 | Medmarks benchmark data: `GBaker/MedQA-USMLE-4-options`, `openlifescienceai/medmcqa`, `qiaojin/PubMedQA` | C1 | `cc-by-4.0`, `apache-2.0`, `mit` (all `gated=False`) | Hub API + `track_c_claims_licenses.md` (30 Nov) | Attribution / notice | — | No |
| 12 | Learn2Reg Abdomen CT-CT (30 train volumes) | C4 | `CC-BY-4.0` (derived from Xu et al. 2016) | `learn2reg.grand-challenge.org/Datasets/` (`paper4_prior_code_search.md`, 30 Nov) | Attribution (Learn2Reg + Xu et al. 2016) + link + state changes | Stream/download at runtime rather than re-hosting raw CT volumes; derived plots/metrics allowed under CC-BY-4.0; inspect zip LICENSE if bundled `[VERIFY ON DOWNLOAD]` | No (once raw volumes not re-hosted) |
| 13 | `uncbiag/uniGradICON` @ `7678cebe39` (backbone + pretrained weights) | C4 | **Confirmed mismatch:** `LICENSE` = `Apache-2.0` vs `setup.cfg` classifier = `MIT` | GitHub raw `LICENSE` + `setup.cfg` (`paper4_prior_code_search.md`, 30 Nov) | Both permissive; comply with stricter (`Apache-2.0`: keep LICENSE + NOTICE, document mismatch) | Install unmodified via dependency (`unigradicon==1.0.6`) | No |
| 14 | `PKUDigitalHealth/ECG-R1-8B-RL` (C3 baseline candidate) | C3-B | `Apache-2.0`, ungated | Hub API + `track_a_ecg_verification.md` (30 Nov) | Keep notice | **Scientific overlap warning:** `2603.14326v2` §5.3 notes it was instruction-tuned on **PTB-XL and MIMIC-IV-ECG** (exposure to test dataset family) | Only if locked |
| 15 | Antigravity Science outputs (Gemini 4 family via `agy`) | Audits, plan reviews, drafts | **Non-commercial use only** (science tier, to 31 May 2027) | MASTER_PLAN §2 | No commercial use of outputs | Prize eligibility (`TBD` in org card v17) | Prize question only |
| 16 | Our own code, Spaces and sanitized traces | All | **To choose** (master plan §10) | — | Must be compatible with rows 1–15; NC-SA (row 7) and ODbL (row 2) files keep their own license inside our repo/datasets | Pick the license for our code (`Apache-2.0` or `MIT`) and per-dataset licenses `[PI LOCK IN LAB MEETING #1]` | Yes, before the first public upload |

## Prize eligibility & live Org Card v17 rules (checked 30 Nov 2026)

Verified on `https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/README/raw/main/README.md` (`track_c_claims_licenses.md` §4):
- **Non-commercial / `CC-BY-NC-SA-4.0`:** Org Card v17 contains **no** exclusion rule regarding non-commercial weights/datasets (rows 7, 15).
- **Terms & Conditions / Submission:** Literally reads `Terms and conditions: TBD`, `Submission form ... Link: TBD`, `Best RL environment ... Format: Harbor or OpenEnv. Details TBD`, and `$1000 in LLM credits on Maritime (valid for 1 year), judged with the Maritime team`.
- **Action:** Monitor org card for T&C publication before final submission; never fabricate claims about prize eligibility until T&Cs finalize.

## Data-safety lines (unchanged)

- No real patient-identifying data in any repo, Space or dataset. PTB-XL and MindGuard-testset are de-identified public benchmarks (DATA_CARD.md).
- Brain MRI (Paper 4): DUA-gated, out of scope; never downloaded.
- ER-Reason (former slot 5): PhysioNet credentialed ("Do not share or redistribute"); slot 5 is dropped.
