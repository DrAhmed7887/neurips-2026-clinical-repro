# PLAN: ECG-Reasoning-Benchmark (Qwen3-VL-8B on PTB-XL) (arXiv 2603.14326), claim order 3
Prepared 18 Nov 2026. Nothing has been run. Notebook: `03-ecg-reasoning/*.ipynb` (skeleton, not executed).

## Paper and code
- Title: ECG-Reasoning-Benchmark: A Benchmark for Evaluating Clinical Reasoning Capabilities in ECG Interpretation
- Links: arXiv https://arxiv.org/abs/2603.14326 | OpenReview https://openreview.net/forum?id=GQObdYuYZB
- Code: https://github.com/Jwoo5/ecg-reasoning-benchmark, MIT, HEAD 81ed55b79d (18 Nov 2026), release 1.0.0 (18 Nov). CLIs `ecg-reasoning-benchmark-inference` / `-evaluate`; model flag `qwen3-vl-hf --model-variant 8B-Instruct` (verified in README).

## Headline claim to reproduce (Table 1 p.7)
> On the PTB-XL split, Qwen3-VL-8B-Instruct reaches only 5.80% Completion (Hard) and an average Depth of 1.52 out of 4 (which the authors read as passing criterion selection but stalling at finding identification/ECG grounding; no per-step breakdown is reported for Qwen3-VL), while its diagnosis accuracy rises from 53.70% (IDA, no reasoning) to 87.48% when the ground-truth reasoning history is supplied (GT-RDA); no model in Table 1 exceeds 6.84% Hard completion or 2.08 Depth on PTB-XL.

## Falsification criterion (from the hackathon claim list)
> Running Qwen3-VL-8B-Instruct on the released PTB-XL split with the authors' protocol gives Completion (Hard) well above ~10%, Depth at or above 2.5, or a GT-RDA that is not clearly (e.g. 20+ points) above IDA.

## Data
| Dataset | Licence | Size | Download today? |
|---|---|---|---|
| Jwoo5/ECG-Reasoning-Benchmark (data/ptbxl.jsonl, in the repo) | ODbL | 13.66 MB, 3,084 samples | yes, ungated |
| PTB-XL v1.0.3 waveforms (PhysioNet) | CC BY 4.0 | ~1.7 GB zip, ~3 GB unpacked | yes, no login |
Model: Qwen/Qwen3-VL-8B-Instruct, Apache-2.0, ungated, ~17 GB bf16. Not needed: MIMIC-IV-ECG (credentialed).

## Minimum compute
~27k turns. Sequential transformers ~3.5-4.5 h on L4 (plan estimate); batching per sample ~1-1.5 h. Stage 1 gate (340 samples) ~0.5 h.
- Colab units: Stage 1 ~3 units; full run ~8-23 units depending on batching (estimates, unverified)
- Ahmed + agent time: 1.5-2.5 h hands-on (agent plan figure) (estimate)

## Steps
1. Download PTB-XL (verify the zip URL; fall back to wget of the files/ tree).
2. Stage 1: 340 stratified samples; check pipeline and throughput.
3. Stage 2: resume to all 3,084 samples.
4. Evaluate with `--evaluator heuristic`; note the unmapped-answer rate.
5. Stretch: per-step breakdown (paper gives none for Qwen3-VL), local-LLM option mapper to test evaluator sensitivity.

## Success / failure
verified: Completion(Hard) ~5.8%, Depth ~1.5, IDA ~54%, GT-RDA ~87% within a few points. falsified: see criterion. inconclusive: heuristic evaluator maps too few answers.

## Risks
- Heuristic evaluator differs from the paper's Gemini-3-Flash mapper (deviation, must be stated).
- Colab torch/CUDA differs from the repo's torch 2.6.0 note.
- Runtime: if sequential speed is >0.65 s/turn the full run exceeds one session; the CLI resumes, so use Drive/bucket output.
- Sample-subset flag for Stage 1 not confirmed (check --help).

## Rules that bind this run
Public HF Space per paper with code, exact versions, paper number and our number, full logs (failed runs too), verdict (verified / falsified / inconclusive), agent trace uploaded to a Hub dataset (redact secrets and paths first). State any scale reduction. Submit by Sun 13 Dec 2026, hour TBD (not published); our own submit-by is Fri 11 Dec. Source: HF org README raw, read 2026-11-21. No paid APIs; Colab units only after Ahmed's yes.
