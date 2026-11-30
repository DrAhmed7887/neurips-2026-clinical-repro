# Track A Verification: ECG-Reasoning-Benchmark (`arXiv:2603.14326v2` & `Jwoo5/ecg-reasoning-benchmark`)

**Verified:** 2026-11-30  
**Primary Sources:**
- arXiv Abstract: https://arxiv.org/abs/2603.14326
- arXiv HTML (v2): https://arxiv.org/html/2603.14326v2
- GitHub Repo (Release 1.0.0): https://github.com/Jwoo5/ecg-reasoning-benchmark/tree/81ed55b79df852ed3a4cacfe5c029478079974f8
- Hugging Face Dataset: https://huggingface.co/datasets/Jwoo5/ECG-Reasoning-Benchmark (raw `README.md`: https://huggingface.co/datasets/Jwoo5/ECG-Reasoning-Benchmark/raw/main/README.md)

---

## 1. Paper Metadata, Revision, & `Qwen3-VL-8B-Instruct` Table 1 Numbers

- **arXiv ID & Revisions:** `arXiv:2603.14326`
  - `[v1]`: `Sun, 15 Mar 2026 11:09:38 UTC (4,770 KB)`
  - `[v2]` (current): `Wed, 28 Oct 2026 08:34:51 UTC (4,878 KB)` (`arXiv:2603.14326v2 [cs.LG] 28 Oct 2026`)
- **Paper License:** `CC BY 4.0` (arXiv HTML header)
- **Venue Status (from Repo `README.md` Release 1.0.0):** Accepted at the **NeurIPS 2026 Evaluations and Datasets Track**.
- **Title:** `ECG-Reasoning-Benchmark: A Benchmark for Evaluating Clinical Reasoning Capabilities in ECG Interpretation`
- **Authors:** Jungwoo Oh, Hyunseung Chung, Junhee Lee, Min-Gyu Kim, Hangyul Yoon, Ki Seong Lee, Youngchae Lee, Muhan Yeo, Edward Choi (KAIST)

### Exact Table 1 Numbers for `Qwen3-VL (8B)` (`Qwen/Qwen3-VL-8B-Instruct`, Appendix C.3)

| Source Dataset | Model | HF Repo (Appendix C.3) | IDA (%) | Completion Hard (%) | Completion Soft (%) | Depth (0-4) | GT-RDA (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **PTB-XL** | Qwen3-VL (8B) | `Qwen/Qwen3-VL-8B-Instruct` | **53.70** | **5.80** | **6.23** | **1.52** | **87.48** |
| **MIMIC-IV-ECG** | Qwen3-VL (8B) | `Qwen/Qwen3-VL-8B-Instruct` | **53.50** | **5.39** | **6.07** | **1.54** | **86.90** |

**Compute note (Appendix C.3):**
> "For Qwen3-VL (8B), it resulted in a test time of 13 hours and 15 hours with a single A6000 GPU, respectively for each source dataset."

---

## 2. Critical Scientific Check (Astras #5): Denominators, Rubric, & Chaining Protocol

### 2.1 Exact Sample Counts & Denominators (Table 3 & `data/ptbxl.jsonl`)
- Verified `data/ptbxl.jsonl` line count at commit `81ed55b79df852ed3a4cacfe5c029478079974f8`: **3,084** JSONL lines (cases), matching Table 3:
  - `# of Unique ECGs`: **2,871** (PTB-XL) / **3,317** (MIMIC-IV-ECG)
  - `# of Cases (Multi-turn)`: **1,377 (+)** + **1,707 (−)** = **3,084** (PTB-XL) / **1,655 (+)** + **1,704 (−)** = **3,359** (MIMIC-IV-ECG)
  - `# of Total QA pairs`: **34,145** (PTB-XL) / **38,296** (MIMIC-IV-ECG)
  - `Avg. reasoning turns`: **11.07** (PTB-XL) / **11.40** (MIMIC-IV-ECG)

### 2.2 Do `87.48%` (GT-RDA), `5.80%` (Completion Hard), and `53.70%` (IDA) Share the Exact Same Cases, Denominator, and Grading Rubric?
- **YES for `IDA`, `Completion (Hard/Soft)`, and `GT-RDA`:**
  In `ecg_reasoning_benchmark/evaluators/evaluator.py`, every non-error sample increments the denominator of all three metrics by `+1` simultaneously (`total = 3,084` on PTB-XL assuming 0 sample-level `error`s):
  - `initial_diagnostic_question.total += 1` (L385) -> `IDA` (`L179–184`)
  - `reasoning.total += 1` (L404) -> `Completion (Hard)` & `Completion (Soft)` (`L228–237`)
  - `gt_reasoning_based_diagnosis.total += 1` (L539) -> `GT-RDA` (`L187–192`)
  - `self_reasoning_based_diagnosis.total += 1` (L546) -> `Self-RDA` (`L198–203`; computed in v1.0.0 code, not in Table 1)
- **NO for `Depth (0-4)`:**
  `Depth` does **not** use 3,084 as its denominator. In `evaluator.py` (L143, L240–245, L524–528), `depth` is averaged across **finding loops that contain at least one `ecg_grounding` step** (`per_loop.depth_sum / per_loop.depth_total`):
  > "These finding-level depths are then pooled across all samples to calculate the global average..." (Section 5.1)
  > `# we only count depth for those having grounding steps so that the depth metric is ranged from 0 to 4` (`evaluator.py` L522–524)
- **Same Grading Rubric (LLM Judge):**
  - Verbatim from paper Section 5.1:
    > "Rather than relying on rigid string matching, we employ Gemini-3-Flash Team et al. (2023) to match each response to the predefined answer options and compare the selected answer with the ground truth. This validator performs answer matching rather than judging the clinical quality of free-form reasoning."
  - Verified in `ecg_reasoning_benchmark/evaluators/gemini.py`: `GeminiEvaluator` uses `gemini-3-flash-preview` with `temperature=0.0` (L727, L836). `evaluate()` validates `initial_diagnostic_question`, all intermediate steps, and the final `diagnostic_decision` (`GT-RDA`, L531 `self._validate_decision(...)` -> `_validate_step(..., question_type="diagnostic_decision")`) using the same `GeminiEvaluator.validate()` prompt. (Note: `GeminiEvaluator` caches by `(gt, model_response)` at L877.)

### 2.3 Exact Definitions: `IDA` vs `default` Mode (Teacher-Forced History) vs Autonomous Multi-Step Chaining
- **`inference.py` ONLY implements two modes (`choices=["default", "forced-commit"]`, L726). There is NO autonomous (non-teacher-forced) multi-turn chaining mode in `inference.py`.**
- **`IDA` (Turn 1, no reasoning):**
  - The model sees the system prompt, the 12-lead ECG image/signal (+ calibration note for image modality), and `initial_diagnostic_question` (`"Does this ECG suggest the presence of <dx>?"`, options `["Yes", "No"]`).
  - **Exception for IDQ (`inference.py` L894–905 & `README.md` L356):** Unlike all reasoning steps, the GT answer is **NOT** injected after IDQ; `conversation.add_model_turn(response or "")` appends the model's actual response. *(Note minor documentation nuance: `README.md` L356 states IDQ's actual response stays in history so subsequent steps unfold on top of it, whereas `README.md` L471 says `conversation.get_turns_for_prompt()` "ensures the initial diagnostic Q&A is properly excluded from subsequent reasoning turns"; `utils.py` was not inspected in this pass.)*
- **`default` mode (`inference.py` L938–1027):**
  - Single-pass **teacher-forced chain** across all reasoning loops (`criterion_selection`, `finding_identification`, `ecg_grounding`, `diagnostic_decision`).
  - Verbatim from `inference.py` L729:
    > `'default' runs the standard single-pass teacher-forced chain.`
  - Verbatim from `README.md` L352–354:
    > "When we process a sample in `inference.py`, we record the model response for each question step in the sample, and then proceed with the next question step by appending the current question and the ***GT answer*** to the prompt history regardless of the correctness of the model response for the current question step."
- **How `Completion (Hard)` (`5.80%`) and `GT-RDA` (`87.48%`) both come from that SAME `default` teacher-forced run:**
  - **`Completion (Hard)`** (`evaluator.py` L424–565): Evaluates the curated `default`-mode JSON post-hoc and requires **every** reasoning step across all loops to be answered correctly (`terminated_early_hard` becomes `True` on the first wrong `model_response`). Because `default` inference still feeds GT answers after any error, `Completion (Hard)` measures error-free traversal *given GT history up to each step*, NOT a free-running un-teacher-forced rollout (where errors would also pollute future context).
  - **`GT-RDA`** (`evaluator.py` L530–543): Evaluates only the **final loop's `diagnostic_decision`** (`loop_idx == len(result["data"]["reasoning"]) - 1`) in that same `default`-mode run—at which point the prompt already contains the full GT reasoning history for all preceding steps.
  - Verbatim paper definition (Section 5.1):
    > "**GT-Reasoning-Based Diagnosis Accuracy (GT-RDA) (%)**: Assesses the model’s diagnostic accuracy when, regardless of any prior failures, the complete ground-truth reasoning history up to the final Diagnostic Decision step is explicitly provided in the prompt. By comparing this accuracy with the Initial Diagnosis Accuracy, we measure the model’s capacity to comprehend and leverage the provided reasoning process."
- **Note on `forced-commit` mode (`inference.py` L1038–1147):** Used only for Section 5.3 / Figure 3 (progressive finding coverage), teacher-forcing all non-decision steps and restricting `diagnostic_decision` options to `["Yes", "No"]` (omitting `"Further findings are required to confirm the diagnosis"`).

---

## 3. Repository Commit, Licenses, & Per-Diagnosis Breakdown Check

- **Exact Commit SHA:** `81ed55b79df852ed3a4cacfe5c029478079974f8` (short: `81ed55b79d`)
- **Commit Date & Message:** `2026-11-18T09:47:26Z` — `Merge pull request #16 from Jwoo5/dev` / `Release 1.0.0`
- **Licenses:**
  - **Code (`Jwoo5/ecg-reasoning-benchmark/LICENSE`):** **MIT License** (`Copyright (c) 2025 Jungwoo Oh`)
  - **Benchmark QA Dataset (`Jwoo5/ECG-Reasoning-Benchmark` HF `README.md` covering `data/ptbxl.jsonl` & `data/mimic_iv_ecg.jsonl`):** **`odbl`** (`license: odbl`)
  - **Paper (`arXiv:2603.14326v2`):** **`CC BY 4.0`**
  - **Raw ECG Waveforms (PhysioNet PTB-XL v1.0.3):** `README.md` L402 links to `https://physionet.org/content/ptb-xl/1.0.3/` (`records100/` & `records500/` are NOT bundled in the repo; `CC-BY-4.0` status on PhysioNet was not fetched directly in this verification pass).
- **Per-Diagnosis (17-class) Breakdown for `Qwen3-VL-8B-Instruct`:**
  - **NOT reported** in `arXiv:2603.14326v2` or `Jwoo5/ecg-reasoning-benchmark` (commit `81ed55b79d`).
  - Table 1 reports only aggregate totals across PTB-XL and MIMIC-IV-ECG.
  - Table 4 (Appendix B.1) lists per-diagnosis case/path counts (not model accuracies).
  - Tables 7–12 (Appendix D) report subsets/ablations only for `GEM`, `ECG-R1-RL`, `Gemini-3-Flash`, and `Physician A/B`.
  - No precomputed model outputs or CSVs are committed to the GitHub repo; running `ecg-reasoning-benchmark-evaluate` locally outputs per-diagnosis CSVs (`<dx>.csv` alongside `total.csv`).

---

## 4. Table 1 Comparison: `PKUDigitalHealth/ECG-R1-8B-RL` vs `google/medgemma-4b-it`

| Model | HF Repo (Appendix C.3) | Dataset | IDA (%) | Comp. Hard (%) | Comp. Soft (%) | Depth (0-4) | GT-RDA (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **ECG-R1-RL (8B)** | `PKUDigitalHealth/ECG-R1-8B-RL` | PTB-XL | **85.86** | 6.42 | 6.68 | 1.79 | 22.60 |
| **ECG-R1-RL (8B)** | `PKUDigitalHealth/ECG-R1-8B-RL` | MIMIC-IV-ECG | **80.41** | **6.07** | 6.28 | 1.72 | 23.01 |
| **MedGemma (4B)** | `google/medgemma-4b-it` | PTB-XL | 51.43 | 0.58 | 0.75 | 0.80 | 32.85 |
| **MedGemma (4B)** | `google/medgemma-4b-it` | MIMIC-IV-ECG | 49.57 | 0.83 | 0.92 | 0.80 | 30.37 |
| *(Ref: MedGemma-1.5 4B)* | `google/medgemma-1.5-4b-it` | PTB-XL | 43.09 | 0.62 | 0.78 | 0.92 | 84.40 |
| *(Ref: MedGemma-1.5 4B)* | `google/medgemma-1.5-4b-it` | MIMIC-IV-ECG | 47.66 | 1.01 | 1.25 | 0.78 | 81.81 |

### Verbatim Evidence on Why They Behave Differently (Section 5.2 & 5.3)
- **Why `MedGemma (4B)` collapses everywhere:**
  > "Notably, despite being explicitly tailored to the medical or ECG domains, smaller models such as OpenTSLM (3B), MedGemma (4B), and MedGemma-1.5 (4B) rarely succeed, with completion rates around or below 1% under both variants. A qualitative review of their responses reveals that these compact models frequently generate irrelevant or repetitive responses during the verification loops." (Section 5.2)
- **Why `ECG-R1-RL (8B)` has highest `IDA` (`85.86%`) yet collapses on `GT-RDA` (`22.60%`):**
  > "For instance, ECG-R1-RL achieves a high IDA (85.86% on PTB-XL and 80.41% on MIMIC-IV-ECG), yet its accuracy drops significantly under the GT-RDA evaluation (22.60% and 23.01%, respectively). Manual inspection of their responses revealed that these ECG-specific MLLMs are highly sensitive to changes in instruction format. Their fine-tuning on narrow instruction formats appears to limit their abilit[y] to interpret the unfamiliar 'further findings are required' option, contributing to the observed performance degradation under GT-RDA." (Section 5.2)
  > "ECG-R1-RL exhibits a notably higher initial diagnosis accuracy (the dashed IDA baseline) than the other models, which we attribute to the fact that it has been instruction-tuned on PTB-XL and MIMIC-IV-ECG and therefore benefits from direct exposure to these datasets during training... Another point worth noting is the stark contrast between ECG-R1-RL’s rightmost-bin accuracy ($\approx 90\%$) and its low GT-RDA ($\approx 23\%$). This gap is caused by the answer-choice restriction... Ultimately, this reveals that ECG-R1-RL frequently selects 'further findings are required to confirm the diagnosis' at the final Diagnostic Decision, even when the complete ground-truth reasoning history is already provided." (Section 5.3)

**PI Lab Meeting #1 Baseline Lock Recommendation:** Select **`PKUDigitalHealth/ECG-R1-8B-RL`** as the single extra baseline alongside `Qwen/Qwen3-VL-8B-Instruct`—it achieves the highest Table 1 `IDA` (`85.86%`) and open-weight `Completion (Hard)` (`6.42%`) while exhibiting the exact inverse `IDA` vs `GT-RDA` profile (`85.86% -> 22.60%` vs Qwen3-VL-8B's `53.70% -> 87.48%`).
