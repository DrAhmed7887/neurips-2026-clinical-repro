# PLAN: Medmarks: MedGemma 4B vs Gemma 3 4B (arXiv 2605.01417), claim order 1
Prepared 18 Nov 2026. Nothing has been run. Notebook: `01-medmarks/*.ipynb` (skeleton, not executed).

## Paper and code
- Title: Medmarks: A Comprehensive Open-Source LLM Benchmark Suite for Medical Tasks
- Links: arXiv https://arxiv.org/abs/2605.01417 | OpenReview https://openreview.net/forum?id=QnhGNjR3s2
- Code: https://github.com/MedARC-AI/medmarks, MIT (GitHub API), commit 154710b74e (12 May 2026; repo pushed 28 Sep 2026), tag v0.1.0

## Headline claim to reproduce (Fig. 19 top panel p.36 (summary Fig. 3 p.6))
> Under the Medmarks-V harness, MedGemma 4B scores higher than its base model Gemma 3 4B on MedQA (about 0.65 vs. 0.52), MedMCQA (0.55 vs. 0.46) and PubMedQA (0.73 vs. 0.64), with the three rollouts of each model not overlapping on any of the three benchmarks.

## Falsification criterion (from the hackathon claim list)
> Re-running both models through the Medmarks environments (three rollouts with shuffled answer orders), MedGemma 4B's MedQA, MedMCQA or PubMedQA accuracy is not higher than Gemma 3 4B's by more than the spread of the rollouts, e.g. the MedQA gap is under about 0.05.

## Data
| Dataset | Licence | Size | Download today? |
|---|---|---|---|
| GBaker/MedQA-USMLE-4-options | CC-BY-4.0 | 1,273 test Qs (plan figure) | yes, no login |
| openlifescienceai/medmcqa | Apache-2.0 | ~55 MB parquet | yes |
| PubMedQA (qiaojin / bigbio) | MIT | 500 test Qs (plan figure) | yes |
Models: google/gemma-3-4b-it (Hub gating is `manual`, checked via API 18 Nov: accept early, approval may not be instant), google/medgemma-4b-it (`auto`).

## Minimum compute
2 models x 3 benchmarks x 3 variants (base + shuffle_seed 1618 + 9331, copied from the repo's own config) via vLLM bf16 on one L4 24 GB. ~17.9k generations per model.
- Colab units: ~1.5-2 h on L4 = ~8-10 units (L4 rate ~5 units/h is an estimate, unverified; check Colab > View resources)
- Ahmed + agent time: 1.5-2.5 h hands-on (agent plan figure) (estimate)

## Steps
1. Accept the two Google model terms (Ahmed, 2 clicks); add HF_TOKEN to Colab Secrets.
2. Smoke: 25-question run on one model (`medarc-eval medqa -m <alias> -n 25`).
3. Full run of both models; `medarc-eval process`.
4. Fill the metric cell; verdict; write Space README with paper-vs-repro table.
5. Stretch: the T=0.0 vs T=1.0 sampling ablation (Table 8 shows MedGemma uses greedy, Gemma 3 uses T=1.0).

## Success / failure
verified: MedGemma > Gemma 3 on all three benchmarks with gaps beyond rollout spread (MedQA gap >= ~0.05) and means within ~0.03 of the quoted values. falsified: any gap not above rollout spread. inconclusive: runs fail or counts differ from the paper's splits.

## Risks
- Gemma 3 gate manual approval delays start.
- Env id is `med_mcqa` (folder name), not `medmcqa`: use the repo's.
- Per-environment split and example counts are plan figures, unverified until the first run.
- vLLM version is not pinned by the repo: record it; numerical drift is possible.
- Three 'rollouts' = base order + two shuffled seeds; the paper's own seeds are the config's 1618 and 9331 (confirmed in repo).

## Rules that bind this run
Public HF Space per paper with code, exact versions, paper number and our number, full logs (failed runs too), verdict (verified / falsified / inconclusive), agent trace uploaded to a Hub dataset (redact secrets and paths first). State any scale reduction. Submit by Sun 13 Dec 2026, hour TBD (not published); our own submit-by is Fri 11 Dec. Source: HF org README raw, read 2026-11-21. No paid APIs; Colab units only after Ahmed's yes.
