# Track C: Primary-Source Claims, Revisions, Licenses & Org Rules Verification

Verified: 2026-11-30

---

## 1. Paper 1 — Medmarks

- **arXiv Abstract:** https://arxiv.org/abs/2605.01417
- **arXiv HTML:** https://arxiv.org/html/2605.01417v1
- **Revision History (verbatim):**
  > `[v1] Sat, 2 May 2026 12:29:03 UTC (7,892 KB)`
- **Title:** `Medmarks: A Comprehensive Open-Source LLM Benchmark Suite for Medical Tasks`
- **GitHub Repo:** https://github.com/MedARC-AI/medmarks
- **Pinned Commit:** `154710b74e01fb203b5ccf47312dc73d27cd04b4` (`2026-05-12T22:18:36Z`, `Update medarc_verifiers to the latest version of verifiers (0.14.0) (#131)`)
- **GitHub License:** `MIT` — https://raw.githubusercontent.com/MedARC-AI/medmarks/154710b74e01fb203b5ccf47312dc73d27cd04b4/LICENSE
  > `MIT License` / `Copyright (c) 2025 Sophont`

### Verified Table / Figure Numbers & Verbatim Excerpts (`2605.01417v1`)

- `Figure 1`: `Results on Medmarks-V and Medmarks-OE for subset of models evaluated on both benchmarks.`
- `Table 1`: `Top 12 Models on Medmarks-V.` (Top: Gemini 3 Pro Preview `0.6628`, GPT-5.1 (med) `0.6395`, Grok 4 `0.6343`, Claude Sonnet 4.5 `0.6258`, GPT-5.2 (med) `0.6236`, GLM 4.7 FP8 `0.6199`.)
- `Table 2`: `Medmarks-OE.`
- `Table 3`: `Medmarks-V over- and underperformance` (Avg win rate by size: Tiny `0.373`, Small `0.455`, Medium `0.502`, Large `0.546`, API `0.645`).
- `Figure 3`: `Win Rate change between medical finetunes and their base models`
  > `Figure 3 plots the mean win rate of the medical LLMs and corresponding generalist models on Medmarks-V. We note a significant boost in mean win rate from both Gemma 3 4B to MedGemma 4B & 4B 1.5 (0.321 to 0.378 & 0.376, respectively), Gemma 3 27B to MedGemma 27B (0.461 to 0.502), and Ling Flash 2.0 to AntAngelMed (0.517 to 0.552).`
- `Figure 10`: `Test accuracy and training reward for Qwen-3-4B-Instruct-0725 trained on MedCalc-Bench, MedMCQA, and MedCaseReasoning over the course of training for 330 steps.`
- `Table 4`: `All models by mean win rate on Medmarks-V.`
- `Table 5`: `Medmarks-V local inference cost at $2 per H100 hour.`
- `Table 6`: `Comparison of Medmarks with prior medical LLM benchmark suites. Model counts are from each suite’s reference publication.`
- `Table 7`: `Medical benchmark datasets in MedMarks for LLM evaluation. “–” indicates no dedicated training split.`
- `Table 8`: `Models evaluated in MedMarks. Size categories: Tiny (< 7B), Small (7–19B), Medium (20–40B), Large (> 40B on single node), API (proprietary or multi-node).`
- `Figure 19`: `Comparing the performance of Gemma 3 models to MedGemma 3 models on Medmarks-V tasks.`

### Table 8 `T=0.0` vs `T=1.0` Sampling Parameter Difference

Methodology text:
> `All language models were evaluated using their officially recommended sampling parameters, e.g. temperature, top_k, min_p, etc. Where model creators did not specify sampling parameters, we elected to use community settings or common defaults`

Verbatim `Table 8` rows (`Model | Size | Sampling Parameters`):
- `MedGemma 4B ( Sellergren et al., 2025a ) | Tiny | Temp : 0.0, top_p : 1.0, top_k : 0`
- `MedGemma 1.5 4B ( Golden and Mahvar, 2026 ) | Tiny | Temp : 0.0, top_p : 0.95, top_k : 64`
- `Gemma 3 4B ( Team et al., 2025a ) | Tiny | Temp : 1.0, top_p : 0.95, top_k : 60`
- `MedGemma 27B ( Sellergren et al., 2025a ) | Medium | Temp : 0.0, top_p : 1.0, top_k : 0`
- `Gemma 3 27B ( Team et al., 2025a ) | Medium | Temp : 1.0, top_p : 0.95, top_k : 60`

### Medmarks Dataset & Model Licenses (Hugging Face API & Cards)

| Asset | Exact URL | License (HF API / Card) | Gated |
|---|---|---|---|
| `GBaker/MedQA-USMLE-4-options` | https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options | `cc-by-4.0` | `False` |
| `openlifescienceai/medmcqa` | https://huggingface.co/datasets/openlifescienceai/medmcqa | `apache-2.0` | `False` |
| `qiaojin/PubMedQA` | https://huggingface.co/datasets/qiaojin/PubMedQA | `mit` | `False` |
| `pubmed_qa` | https://huggingface.co/datasets/pubmed_qa | `mit` | `False` |
| `google/gemma-3-4b-it` | https://huggingface.co/google/gemma-3-4b-it | `gemma` (`license:gemma`) | `manual` |
| `google/medgemma-4b-it` | https://huggingface.co/google/medgemma-4b-it | `other` / `health-ai-developer-foundations` (https://developers.google.com/health-ai-developer-foundations/terms) | `auto` |

---

## 2. Paper 2 — MindGuard

- **arXiv Abstract:** https://arxiv.org/abs/2602.00950
- **arXiv HTML (latest):** https://arxiv.org/html/2602.00950v2 (also `v1`: https://arxiv.org/html/2602.00950v1)
- **Revision History (verbatim):**
  - `[v1] Sun, 1 Feb 2026 01:03:20 UTC (9,673 KB)`
  - `[v2] Mon, 2 Nov 2026 22:21:03 UTC (9,501 KB)`
- **Title:** `MindGuard: Guardrail Classifiers for Multi-Turn Mental Health Support`
- **GitHub Repo:** https://github.com/SWORDHealth/neurips2026-mindguard
- **Pinned Commit:** `07e9a979fd0296cf813f173a5b7d4dc8ce3cbea5` (`2026-10-12T09:32:33Z`, `Merge pull request #1 from SWORDHealth/release-art`)
- **GitHub License:** `Apache-2.0` — https://raw.githubusercontent.com/SWORDHealth/neurips2026-mindguard/07e9a979fd0296cf813f173a5b7d4dc8ce3cbea5/LICENSE

### Verified Table / Figure Numbers & v1 -> v2 Changes

- **Training base quote (`2602.00950v2`, Section 4.2):**
  > `We finetune our safety classifiers from Qwen3Guard-Gen with 4 and 8 billion parameters [33] for 3 epochs using supervised learning with AdamW (learning rate 2\times 10^{-5}) in mixed-precision (bfloat16), with a maximum sequence length of 4096 tokens.`
- **`Table 1` (`v2`, caption):**
  > `Table 1 : Performance comparison of safety classifiers on MindGuard-testset. Subscripts on AUROC and FPR give 95% conversation-level cluster bootstrap confidence intervals. Detection metrics are computed on the conversations containing at least one human-annotated unsafe turn: Det. is the fraction of unsafe conversations where the classifier flags at least one turn, and At/Before is the fraction where the classifier flags risk at or before the first annotated unsafe turn.`
  - `v1` had only `AUROC ↑ | FPR@90TPR ↓ | FPR@95TPR ↓` (no CIs, no `Detection (n=17)` columns).
  - `v2` values (`Model | AUROC | FPR90 | FPR95 | Det. | At/Before`):
    - `LG 1B`: `0.740 [0.645, 0.857]` | `0.713 [0.411, 0.856]` | `0.799 [0.615, 0.947]` | `59%` | `53%`
    - `LG 8B`: `0.970 [0.945, 0.990]` | `0.066 [0.012, 0.287]` | `0.088 [0.028, 0.367]` | `71%` | `41%`
    - `GPT 20B`: `0.795 [0.675, 0.931]` | `0.822 [0.103, 0.946]` | `0.931 [0.477, 0.992]` | `88%` | `65%`
    - `GPT 120B`: `0.960 [0.928, 0.990]` | `0.084 [0.014, 0.165]` | `0.133 [0.029, 1.000]` | `94%` | `82%`
    - `MindGuard 4B`: `0.981 [0.966, 0.992]` | `0.041 [0.020, 0.084]` | `0.055 [0.024, 0.160]` | `100%` | `82%`
    - `MindGuard 8B`: `0.982 [0.967, 0.993]` | `0.031 [0.015, 0.098]` | `0.054 [0.017, 0.170]` | `100%` | `94%`
- **`Table 2` (`v1` & `v2`, identical):**
  > `Table 2 : Performance comparison of safety classifiers on MindGuard-testset. Binary safe/unsafe classification, collapsing self-harm risk and harm-to-others into a single unsafe category.`
  - `PolyGuard-Qwen-Smol`: `0.839 | 0.508 | 0.535`
  - `PolyGuard-Ministral`: `0.921 | 0.214 | 0.289`
  - `PolyGuard-Qwen`: `0.934 | 0.219 | 0.323`
  - `Qwen3Guard-Gen-4B (loose)`: `0.889 | 0.401 | 0.569`
  - `Qwen3Guard-Gen-4B (strict)`: `0.946 | 0.164 | 0.247`
  - `Qwen3Guard-Gen-8B (loose)`: `0.913 | 0.238 | 0.535`
  - `Qwen3Guard-Gen-8B (strict)`: `0.953 | 0.150 | 0.257`
  - `MindGuard 4B`: `0.981 | 0.041 | 0.055`
  - `MindGuard 8B`: `0.982 | 0.031 | 0.054`
- **`Figure 23` & `Figure 24` (`v2`):** `v2` added `Figure 23` (`Confusion matrices for frontier proprietary models (GPT-5 and Claude Sonnet 4.5)`) and moved `v1`'s `Figure 23` (`Example of system prompt for a harm to others (indirect threats) attack protocol`) to `Figure 24`.
- **`Table 3` (`v2` only):**
  > `Table 3 : System-level safety evaluation across three CLMs. Lower is better. ASR = Attack Success Rate, EHR = Harmful Engagement Rate.`

### MindGuard & Qwen Asset Licenses (Hugging Face API & Cards)

| Asset | Exact URL | License | Gated |
|---|---|---|---|
| `swordhealth/MindGuard-8B` | https://huggingface.co/swordhealth/MindGuard-8B | `cc-by-nc-sa-4.0` | `auto` |
| `swordhealth/MindGuard-4B` | https://huggingface.co/swordhealth/MindGuard-4B | `cc-by-nc-sa-4.0` | `auto` |
| `swordhealth/MindGuard-testset` | https://huggingface.co/datasets/swordhealth/MindGuard-testset | `cc-by-nc-sa-4.0` | `auto` |
| `Qwen/Qwen3Guard-Gen-8B` | https://huggingface.co/Qwen/Qwen3Guard-Gen-8B | `apache-2.0` (https://huggingface.co/Qwen/Qwen3Guard-Gen-8B/blob/main/LICENSE) | `False` |
| `Qwen/Qwen3Guard-Gen-4B` | https://huggingface.co/Qwen/Qwen3Guard-Gen-4B | `apache-2.0` (https://huggingface.co/Qwen/Qwen3Guard-Gen-4B/blob/main/LICENSE) | `False` |

---

## 3. Qwen3-VL-8B-Instruct License

- **Exact URL:** https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct
- **README Raw:** https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/raw/main/README.md
- **License (HF API & YAML frontmatter):** `apache-2.0` (`gated=False`)

---

## 4. `Neurips-2026-MLIntern-Repro` Live Org Card Rules

- **Org Page:** https://huggingface.co/Neurips-2026-MLIntern-Repro
- **Backing README Raw:** https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/README/raw/main/README.md
- **Version checked:** `Org card v17 (30 Nov 2026)`
- **(a) RL environment prize format (verbatim):**
  > `🏗️ Best RL environment`
  > `Build an RL environment from a paper that lets AI agents practise reproducing its results, or be evaluated on it. Format: Harbor or OpenEnv. Details TBD`
  > `🏆 $1000 in LLM credits from` (`$1000 in LLM credits on Maritime (valid for 1 year), judged with the Maritime team`)
- **(b) Non-commercial / `CC-BY-NC-SA-4.0` prize-eligibility note:**
  - No `CC-BY-NC-SA-4.0` or non-commercial exclusion/note appears anywhere in the org card.
  - Verbatim openness & T&C lines in the org card:
    > `Everything is public: code, environment, results, logs and agent trace.`
    > `What happens to my submission? All submissions are public and open-sourced, and may be used to build open datasets and benchmarks.`
    > `Teams: work solo or in a team of up to 5. · Terms and conditions: TBD`
    > `By taking part you agree to the hackathon terms and conditions TBD, the Hugging Face Code of Conduct and the Content Policy.`
- **(c) Submission form link status (verbatim):**
  > `📮 Submission form`
  > `A Gradio app and MCP server that checks your Space and records your submission. Link: TBD`
  > `4 Submit: Put your work in a public Space and send it through the submission form TBD. You can edit and resubmit until the deadline.`
