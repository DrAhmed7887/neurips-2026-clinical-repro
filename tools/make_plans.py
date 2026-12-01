import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
papers = {p["arxiv_id"]: p for p in json.load(open(pathlib.Path.home()/"Projects/hack-neurips-repro/inputs/papers.json"))}

PLANS = {
"01-medmarks/PLAN-medmarks.md": dict(
 id="2605.01417", name="Medmarks: MedGemma 4B vs Gemma 3 4B", order=1,
 links="arXiv https://arxiv.org/abs/2605.01417 | OpenReview https://openreview.net/forum?id=QnhGNjR3s2",
 code="https://github.com/MedARC-AI/medmarks, MIT (GitHub API), commit 154710b74e (12 May 2026; repo pushed 28 Sep 2026), tag v0.1.0",
 where="Fig. 19 top panel p.36 (summary Fig. 3 p.6)",
 data="""| Dataset | Licence | Size | Download today? |
|---|---|---|---|
| GBaker/MedQA-USMLE-4-options | CC-BY-4.0 | 1,273 test Qs (plan figure) | yes, no login |
| openlifescienceai/medmcqa | Apache-2.0 | ~55 MB parquet | yes |
| PubMedQA (qiaojin / bigbio) | MIT | 500 test Qs (plan figure) | yes |
Models: google/gemma-3-4b-it (Hub gating is `manual`, checked via API 18 Nov: accept early, approval may not be instant), google/medgemma-4b-it (`auto`).""",
 compute="2 models x 3 benchmarks x 3 variants (base + shuffle_seed 1618 + 9331, copied from the repo's own config) via vLLM bf16 on one L4 24 GB. ~17.9k generations per model.",
 units="~1.5-2 h on L4 = ~8-10 units (L4 rate ~5 units/h is an estimate, unverified; check Colab > View resources)",
 hours="1.5-2.5 h hands-on (agent plan figure)",
 steps=["Accept the two Google model terms (Ahmed, 2 clicks); add HF_TOKEN to Colab Secrets.",
        "Smoke: 25-question run on one model (`medarc-eval medqa -m <alias> -n 25`).",
        "Full run of both models; `medarc-eval process`.",
        "Fill the metric cell; verdict; write Space README with paper-vs-repro table.",
        "Stretch: the T=0.0 vs T=1.0 sampling ablation (Table 8 shows MedGemma uses greedy, Gemma 3 uses T=1.0)."],
 success="verified: MedGemma > Gemma 3 on all three benchmarks with gaps beyond rollout spread (MedQA gap >= ~0.05) and means within ~0.03 of the quoted values. falsified: any gap not above rollout spread. inconclusive: runs fail or counts differ from the paper's splits.",
 risks=["Gemma 3 gate manual approval delays start.",
        "Env id is `med_mcqa` (folder name), not `medmcqa`: use the repo's.",
        "Per-environment split and example counts are plan figures, unverified until the first run.",
        "vLLM version is not pinned by the repo: record it; numerical drift is possible.",
        "Three 'rollouts' = base order + two shuffled seeds; the paper's own seeds are the config's 1618 and 9331 (confirmed in repo)."]),
"02-mindguard/PLAN-mindguard.md": dict(
 id="2602.00950", name="MindGuard guardrail classifiers", order=2,
 links="arXiv https://arxiv.org/abs/2602.00950 | OpenReview https://openreview.net/forum?id=uMIiizxIrQ",
 code="https://github.com/SWORDHealth/neurips2026-mindguard, Apache-2.0, commit 07e9a979fd (12 Oct 2026, branch master). Contains notebooks/evaluate_classifier.ipynb = the official turn-level eval (verified 18 Nov by reading it).",
 where="Table 2 p.16 (App. D.2); CIs Table 1 p.8",
 data="""| Dataset | Licence | Size | Download today? |
|---|---|---|---|
| swordhealth/MindGuard-testset | CC-BY-NC-SA-4.0 (auto-gated click-through) | 1,134 turns (91 reconstructed conversation chains, 18 unsafe, via --conv-col auto), ~646 kB | yes after click |
Models: swordhealth/MindGuard-8B and -4B (CC-BY-NC-SA-4.0, auto gate), Qwen/Qwen3Guard-Gen-8B and -4B (Apache-2.0, ungated). Non-commercial use only.""",
 compute="4 models scored on 1,134 turns, one vLLM server at a time; 8B bf16 needs ~18-20 GB so L4 24 GB.",
 units="~1 h on L4 = ~5 units (estimate, unverified)",
 hours="2.5-4 h hands-on (agent plan figure)",
 steps=["Click the two MindGuard gates (Ahmed).",
        "Load testset, confirm 1,134 rows and label names (safe / unsafe_self_harm_risk / unsafe_harm_to_others).",
        "Run the official notebook logic on MindGuard-8B first (20-turn smoke), then the 3 other models.",
        "Qwen3Guard strict scoring: P(Unsafe)+P(Controversial) at the verdict token; confirm on a few turns.",
        "AUROC, FPR@90%TPR, conversation-chain cluster bootstrap CI (91 chains, 18 unsafe); verdict."],
 success="verified: MindGuard FPR@90 and AUROC fall inside the paper's CIs and Qwen3Guard strict FPR@90 is clearly above MindGuard's. falsified: see falsification criterion. inconclusive: score extraction for Qwen3Guard strict cannot be matched.",
 risks=["Qwen3Guard strict score definition is not in the official notebook: report the one used.",
        "Conversation id column for the cluster bootstrap not confirmed.",
        "Repo requirements are unpinned ranges: record frozen versions.",
        "Organiser re-run needs HF_TOKEN with the MindGuard gates accepted."]),
"03-ecg-reasoning/PLAN-ecg-reasoning.md": dict(
 id="2603.14326", name="ECG-Reasoning-Benchmark (Qwen3-VL-8B on PTB-XL)", order=3,
 links="arXiv https://arxiv.org/abs/2603.14326 | OpenReview https://openreview.net/forum?id=GQObdYuYZB",
 code="https://github.com/Jwoo5/ecg-reasoning-benchmark, MIT, HEAD 81ed55b79d (18 Nov 2026), release 1.0.0 (18 Nov). CLIs `ecg-reasoning-benchmark-inference` / `-evaluate`; model flag `qwen3-vl-hf --model-variant 8B-Instruct` (verified in README).",
 where="Table 1 p.7",
 data="""| Dataset | Licence | Size | Download today? |
|---|---|---|---|
| Jwoo5/ECG-Reasoning-Benchmark (data/ptbxl.jsonl, in the repo) | ODbL | 13.66 MB, 3,084 samples | yes, ungated |
| PTB-XL v1.0.3 waveforms (PhysioNet) | CC BY 4.0 | ~1.7 GB zip, ~3 GB unpacked | yes, no login |
Model: Qwen/Qwen3-VL-8B-Instruct, Apache-2.0, ungated, ~17 GB bf16. Not needed: MIMIC-IV-ECG (credentialed).""",
 compute="~27k turns. Sequential transformers ~3.5-4.5 h on L4 (plan estimate); batching per sample ~1-1.5 h. Stage 1 gate (340 samples) ~0.5 h.",
 units="Stage 1 ~3 units; full run ~8-23 units depending on batching (estimates, unverified)",
 hours="1.5-2.5 h hands-on (agent plan figure)",
 steps=["Download PTB-XL (verify the zip URL; fall back to wget of the files/ tree).",
        "Stage 1: 340 stratified samples; check pipeline and throughput.",
        "Stage 2: resume to all 3,084 samples.",
        "Evaluate with `--evaluator heuristic`; note the unmapped-answer rate.",
        "Stretch: per-step breakdown (paper gives none for Qwen3-VL), local-LLM option mapper to test evaluator sensitivity."],
 success="verified: Completion(Hard) ~5.8%, Depth ~1.5, IDA ~54%, GT-RDA ~87% within a few points. falsified: see criterion. inconclusive: heuristic evaluator maps too few answers.",
 risks=["Heuristic evaluator differs from the paper's Gemini-3-Flash mapper (deviation, must be stated).",
        "Colab torch/CUDA differs from the repo's torch 2.6.0 note.",
        "Runtime: if sequential speed is >0.65 s/turn the full run exceeds one session; the CLI resumes, so use Drive/bucket output.",
        "Sample-subset flag for Stage 1 not confirmed (check --help)."]),
"04-reg-uncertainty/PLAN-reg-uncertainty.md": dict(
 id="2509.23355", name="Registration uncertainty via transformation equivariance (uniGradICON, Abdomen CT)", order=4,
 links="arXiv https://arxiv.org/abs/2509.23355 | OpenReview https://openreview.net/forum?id=vcFcWZeEEC",
 code="NO official code for the method found. Backbone only: https://github.com/uncbiag/uniGradICON, GitHub says Apache-2.0 (setup.cfg classifier says MIT: check), commit 7678cebe39 (15 Oct 2026), version 1.0.6 in setup.cfg, release v1.0.4.",
 where="Fig. 5 p.7",
 data="""| Dataset | Licence | Size | Download today? |
|---|---|---|---|
| Learn2Reg Abdomen CT-CT (30 train volumes) | CC BY 4.0 | 1.12 GB zip | yes, no login (Luebeck Nextcloud link) |
| Brain MRI (11 repos incl. ADNI, OASIS3, HCP) | DUA | n/a | NO: out of scope |
Weights come with the unigradicon package.""",
 compute="Peak ~2.7 GB VRAM (paper Table 2); 12.09 s per pair for 50 translation perturbations on an RTX 4500 Ada; ANTs SyN ground truth for 30 pairs ~35-45 min CPU.",
 units="Core claim ~0.4 h GPU; full 16-cell Abdomen grid ~2.2 h GPU => ~12-15 units on L4 (estimate); T4 works too",
 hours="1.5-2.5 h hands-on (agent plan figure) but the hardest of the four: we implement the method ourselves",
 steps=["Write the synthetic equivariance unit test and the coordinate-frame composition; it must pass first.",
        "Download Abdomen CT; build the 4 GT types (translation, affine, B-spline, ANTs real, cache to Drive).",
        "Core run: 120 pairs, N=50 translation perturbations; Pearson r per GT type.",
        "Compute both ROI definitions (organ union, body mask).",
        "Stretch: remaining 3 perturbation families (full 16 cells)."],
 success="verified: Pearson r near 0.70/0.71/0.64/0.39 (within ~0.1) on the Abdomen cells. falsified: see criterion (only if the unit test passes, else it is our bug). inconclusive: Brain MRI cells blocked, so the 32-setting statement can only be half tested.",
 risks=["No released code: our implementation may differ (ROI, B-spline parametrisation, ANTs flags). A mismatch is not a falsification unless the unit test passes.",
        "Brain MRI half of the claim cannot be tested (DUA).",
        "Coordinate frames of icon_registration ([0,1]^3 at 175^3) vs image-percent perturbations.",
        "Licence ambiguity of uniGradICON (Apache vs MIT)."]),
}

for rel, d in PLANS.items():
    p = papers[d["id"]]
    t = f"""# PLAN: {d['name']} (arXiv {d['id']}), claim order {d['order']}
Prepared 18 Nov 2026. Nothing has been run. Notebook: `{pathlib.Path(rel).parent.name}/*.ipynb` (skeleton, not executed).

## Paper and code
- Title: {p['title']}
- Links: {d['links']}
- Code: {d['code']}

## Headline claim to reproduce ({d['where']})
> {p['claim']}

## Falsification criterion (from the hackathon claim list)
> {p['falsification_criterion']}

## Data
{d['data']}

## Minimum compute
{d['compute']}
- Colab units: {d['units']}
- Ahmed + agent time: {d['hours']} (estimate)

## Steps
""" + "\n".join(f"{i}. {s}" for i, s in enumerate(d["steps"], 1)) + f"""

## Success / failure
{d['success']}

## Risks
""" + "\n".join(f"- {r}" for r in d["risks"]) + """

## Rules that bind this run
Public HF Space per paper with code, exact versions, paper number and our number, full logs (failed runs too), verdict (verified / falsified / inconclusive), agent trace uploaded to a Hub dataset (redact secrets and paths first). State any scale reduction. Submit by Sun 13 Dec 2026, hour TBD (not published); our own submit-by is Fri 11 Dec. Source: HF org README raw, read 2026-11-21. No paid APIs; Colab units only after Ahmed's yes.
"""
    out = ROOT / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(t)
    print("wrote", out)
