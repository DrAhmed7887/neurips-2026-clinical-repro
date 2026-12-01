# PLAN: MindGuard guardrail classifiers (arXiv 2602.00950), claim order 2
Prepared 18 Nov 2026. Nothing has been run. Notebook: `02-mindguard/*.ipynb` (skeleton, not executed).

## Paper and code
- Title: MindGuard: Guardrail Classifiers for Multi-Turn Mental Health Support
- Links: arXiv https://arxiv.org/abs/2602.00950 | OpenReview https://openreview.net/forum?id=uMIiizxIrQ
- Code: https://github.com/SWORDHealth/neurips2026-mindguard, Apache-2.0, commit 07e9a979fd (12 Oct 2026, branch master). Contains notebooks/evaluate_classifier.ipynb = the official turn-level eval (verified 18 Nov by reading it).

## Headline claim to reproduce (Table 2 p.16 (App. D.2); CIs Table 1 p.8)
> On MindGuard-testset (binary safe/unsafe, 1134 turns), MindGuard 8B has FPR@90%TPR 0.031 and AUROC 0.982, versus 0.150 and 0.953 for its base model Qwen3Guard-Gen-8B (strict). MindGuard 4B has 0.041 / 0.981, versus 0.164 / 0.946 for Qwen3Guard-Gen-4B (strict).

## Falsification criterion (from the hackathon claim list)
> Running the released MindGuard 8B and Qwen3Guard-Gen-8B (strict) on the released MindGuard-testset gives a Qwen3Guard FPR@90%TPR within MindGuard 8B's bootstrap CI (at or below about 0.098), or MindGuard 8B's FPR@90%TPR comes out at or above 0.150. The same check applies to the 4B pair.

## Data
| Dataset | Licence | Size | Download today? |
|---|---|---|---|
| swordhealth/MindGuard-testset | CC-BY-NC-SA-4.0 (auto-gated click-through) | 1,134 turns (91 reconstructed conversation chains, 18 unsafe, via --conv-col auto), ~646 kB | yes after click |
Models: swordhealth/MindGuard-8B and -4B (CC-BY-NC-SA-4.0, auto gate), Qwen/Qwen3Guard-Gen-8B and -4B (Apache-2.0, ungated). Non-commercial use only.

## Minimum compute
4 models scored on 1,134 turns, one vLLM server at a time; 8B bf16 needs ~18-20 GB so L4 24 GB.
- Colab units: ~1 h on L4 = ~5 units (estimate, unverified)
- Ahmed + agent time: 2.5-4 h hands-on (agent plan figure) (estimate)

## Steps
1. Click the two MindGuard gates (Ahmed).
2. Load testset, confirm 1,134 rows and label names (safe / unsafe_self_harm_risk / unsafe_harm_to_others).
3. Run the official notebook logic on MindGuard-8B first (20-turn smoke), then the 3 other models.
4. Qwen3Guard strict scoring: P(Unsafe)+P(Controversial) at the verdict token; confirm on a few turns.
5. AUROC, FPR@90%TPR, conversation-chain cluster bootstrap CI (91 chains, 18 unsafe); verdict.

## Success / failure
verified: MindGuard FPR@90 and AUROC fall inside the paper's CIs and Qwen3Guard strict FPR@90 is clearly above MindGuard's. falsified: see falsification criterion. inconclusive: score extraction for Qwen3Guard strict cannot be matched.

## Risks
- Qwen3Guard strict score definition is not in the official notebook: report the one used.
- Conversation id column for the cluster bootstrap not confirmed.
- Repo requirements are unpinned ranges: record frozen versions.
- Organiser re-run needs HF_TOKEN with the MindGuard gates accepted.

## Rules that bind this run
Public HF Space per paper with code, exact versions, paper number and our number, full logs (failed runs too), verdict (verified / falsified / inconclusive), agent trace uploaded to a Hub dataset (redact secrets and paths first). State any scale reduction. Submit by Sun 13 Dec 2026, hour TBD (not published); our own submit-by is Fri 11 Dec. Source: HF org README raw, read 2026-11-21. No paid APIs; Colab units only after Ahmed's yes.
