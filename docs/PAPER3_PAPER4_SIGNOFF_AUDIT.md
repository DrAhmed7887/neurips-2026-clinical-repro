# Paper 3 & Paper 4 sign-off audit (prepared 26 Nov 2026)

Purpose: everything Ahmed needs to tick off in 1 minute before running Paper 3 (ECG-Reasoning-Benchmark, arXiv 2603.14326) and Paper 4 (registration uncertainty, arXiv 2509.23355). All upstream facts below were read live on 26 Nov 2026 from https://github.com/Jwoo5/ecg-reasoning-benchmark at commit `81ed55b` (files `ecg_reasoning_benchmark/inference.py`, `evaluation.py`, `evaluators/evaluator.py`, `evaluators/heuristic.py`, `README.md`, `pyproject.toml`) and from our own `scripts/run_03_ecg_reasoning.py`, `scripts/run_04_reg_uncertainty.py`, `tests/test_equivariance.py`, and the two PLAN files. Nothing has been run. No GPU was used for this audit.

## 1-minute sign-off table

| # | Decision Ahmed must tick | Paper | Status today | Blocking? |
|---|---|---|---|---|
| 1 | Metric map below is correct (IDA = `idq_accuracy`, GT_RDA = `gt_reasoning_based_diagnosis_accuracy`) | 3 | proposed from upstream code/README; confirm on first total.csv | yes (stage 2 verdict) |
| 2 | total.csv accuracies are fractions (0-1) but `run_03` compares to paper percentages -> approve a one-line x100 fix (outside Worker-B scope) or accept an inconclusive verdict | 3 | verified in `evaluator.py::reduce_metrics` (lines 171-215: `accuracy = correct / total`) | yes (stage 2 verdict) |
| 3 | `--stage1-args "--verbose"` + a pre-made 340-sample subset of `data/ptbxl.jsonl` (no subset flag exists upstream) | 3 | verified: `inference.py::get_parser` (lines 46-119) has NO limit/subset flag | yes (stage 1 gate) |
| 4 | Unmapped gate: use `--unmapped-col error_samples --unmapped-max 0` if the column exists; the heuristic evaluator has NO unmapped-answer column (it only prints "Unable to parse model response:"; `heuristic.py` line ~58) | 3 | verified | yes (stage 2 gate) |
| 5 | Tolerances: `--tol-points 5.0`, `--tol-depth 0.5` | 3 | PLAN says "within a few points"; tests use these | Ahmed's judgement |
| 6 | GPU yes for stage 1 (340 samples, ~3 units) and stage 2 (3,084, ~8-23 units) | 3 | not requested yet | yes |
| 7 | Paper-4 method definitions: ROI, B-spline parametrisation, ANTs flags, coordinate frames | 4 | `run_04_reg_uncertainty.py::run_core` raises `NotImplementedError` by design | yes (all of Paper 4) |
| 8 | GPU yes for Paper 4 (T4/L4, ~12-15 units est.) after the equivariance unit test passes on CPU | 4 | not requested yet | yes |

## Paper 3: exact upstream facts (commit 81ed55b, MIT)

### Inference CLI flags (verified, `ecg_reasoning_benchmark/inference.py::get_parser`, lines 46-119)
Positional `root` DIR (default "data"), then: `--dataset`, `--model`, `--model-variant`, `--ecg-base-dir`, `--enable-condensed-chat` (store_true), `--output-dir` (default "results"), `--rebase`, `--seed`, `--debug`, `--verbose`, `--do-not-skip-empty-output`, `--inference-mode {default,forced-commit}`.
There is NO sample-subset/limit flag. `run_03` stage 1 requires `--stage1-args` to be non-empty (it dies otherwise), so pass the harmless `--verbose` and make the 340-sample gate by subsetting the data file itself.

### Stage 1 gate (copy-pasteable)
```bash
# 1) Inspect the sample schema first (field name holding the dx list is UNVERIFIED):
head -c 2000 data/ptbxl.jsonl
# 2) Deterministic stratified subset, 17 dx x 20 = 340 samples (adjust the dx field name after step 1):
python3 - <<'EOF'
import json, collections
rows = [json.loads(l) for l in open("data/ptbxl.jsonl")]
by_dx = collections.defaultdict(list)
for r in rows:
    by_dx[str(r.get("dx", r.get("dx_label", "?")))].append(r)   # <-- confirm field
sub = [r for k in sorted(by_dx) for r in by_dx[k][:20]][:340]
assert len(sub) == 340
with open("data/ptbxl.jsonl.stage1", "w") as f:
    for r in sub: f.write(json.dumps(r) + "\n")
EOF
cp data/ptbxl.jsonl data/ptbxl.jsonl.full && cp data/ptbxl.jsonl.stage1 data/ptbxl.jsonl
# 3) Run the gate (PTB-XL v1.0.3 unpacked at --ptbxl-dir with records100/ and records500/):
python3 scripts/run_03_ecg_reasoning.py --stage 1 \
  --ptbxl-dir /path/to/ptb-xl-1.0.3 --stage1-args "--verbose" \
  --scale-reduction "stage 1: 340-sample stratified gate"
# 4) Before stage 2, restore the full file:
cp data/ptbxl.jsonl.full data/ptbxl.jsonl
```

### Evaluation output (verified, `evaluation.py::main` lines 119-165 + `evaluator.py`)
`ecg-reasoning-benchmark-evaluate` writes `$save_dir/$evaluator_name/$dataset/total.csv` (overall) plus one `<dx>.csv` per diagnosis; one row per model, pooled across models. `total.csv` columns (from `Evaluator.CSV_LEADING_COLUMNS`, `evaluator.py` lines 6-24, and `to_csv_row`, line 580): `model`, `idq_accuracy`, `completion_hard`, `completion_soft`, `depth`, `gt_reasoning_based_diagnosis_accuracy`, `self_reasoning_based_diagnosis_accuracy`, `early_commit_rate`, `early_commit_accuracy`, `criterion_selection_accuracy_w_gt`, `finding_identification_accuracy_w_gt`, `lead_grounding_accuracy_w_gt`, `wave_grounding_accuracy_w_gt`, `measurement_grounding_accuracy_w_gt`, `diagnostic_decision_accuracy_w_gt`, `error_samples`, plus the long-form `*_total` / `*_correct` columns, `correct_early_commit_rate`, `reasoning_total`, per-loop step columns and `per_loop_total`, `per_loop_depth_total`, `per_loop_depth_sum`.

### Metric map for `run_03` (copy-pasteable)
```bash
--metric-map '{"Completion_Hard": "completion_hard", "Depth": "depth", "IDA": "idq_accuracy", "GT_RDA": "gt_reasoning_based_diagnosis_accuracy"}'
```
Why: the README calls the IDQ accuracy the "no-reasoning baseline" (matching the paper's "IDA, no reasoning" 53.70%) and names `gt_reasoning_based_diagnosis_accuracy` the "GT-Reasoning-Based Diagnosis Accuracy reported in the paper" (README, re-evaluation guidance section). `completion_hard` is the paper's Completion (Hard) and `depth` the 0-4 Depth.

### Stage 2 command (copy-pasteable)
```bash
python3 scripts/run_03_ecg_reasoning.py --stage 2 \
  --ptbxl-dir /path/to/ptb-xl-1.0.3 \
  --metric-map '{"Completion_Hard": "completion_hard", "Depth": "depth", "IDA": "idq_accuracy", "GT_RDA": "gt_reasoning_based_diagnosis_accuracy"}' \
  --tol-points 5.0 --tol-depth 0.5 \
  --unmapped-col error_samples --unmapped-max 0 \
  --scale-reduction none
```

### Two stage-2 traps (must be resolved before the run)
1. UNITS: `reduce_metrics` (evaluator.py lines 171-215) computes `accuracy = correct / total`, i.e. total.csv values are fractions (0-1). `run_03`'s `PAPER` targets are percentages (5.80, 53.70, 87.48). With fractions the verdict can never be "verified" (it will be inconclusive, and Completion_Hard 0.058 also cannot trigger the falsify threshold of 10.0). Fix = one line in `run_03` (x100 on the three accuracy keys) - outside Worker-B scope; Ahmed approves or we accept inconclusive.
2. UNMAPPED GATE: at 81ed55b the heuristic evaluator keeps NO unmapped-answer column; it prints "Unable to parse model response: ..." per unparsed answer (captured in `logs/ecg_evaluate.log`). `error_samples` counts samples that never ran (a different concept) and is only written when present (`to_csv_row`: `if "error_samples" in reduced_metrics`). If the column is absent from the first total.csv, `run_03` dies after the (cheap, CPU) evaluation step and needs a one-line change - also outside Worker-B scope. Manual check regardless: `grep -c "Unable to parse" logs/ecg_evaluate.log`.

## Paper 4: audit of `scripts/run_04_reg_uncertainty.py`

Scope check (verified by reading the file): Abdomen CT ONLY. `run_04` references Learn2Reg AbdomenCTCT (`imagesTr`/`labelsTr`, 30 volumes), seed 42, N=50 translation perturbations, and the four Pearson r targets (translation 0.70, affine 0.71, ANTs real 0.64, B-spline 0.39; Fig. 5 p.7). Brain MRI does not appear in `run_04`, `requirements-reg-uncertainty.txt`, `tests/test_equivariance.py` or `PLAN-reg-uncertainty.md` (which explicitly marks the Brain MRI cells out of scope, DUA).

Gates that already work (verified by reading): `require_cuda(4)` (paper peak ~2.7 GB), the CPU equivariance unit test `tests/test_equivariance.py` runs first, `imagesTr` must hold >= 30 volumes and `labelsTr` must exist, `pip freeze` is logged. The script is NOT COMPLETE by design: `run_core` raises `NotImplementedError` because the paper has no released code and the PLAN leaves these open. Ahmed must sign off these definitions (paper Sec. 3.3 / App. C.1-C.2) before anyone fills `run_core`:

| Definition | Open choice | Where it is acknowledged |
|---|---|---|
| `compose_field(tau, phi)` | coordinate frames: uniGradICON/icon_registration use [0,1]^3 maps at 175^3 vs image-percent perturbations | module docstring item 1; PLAN risk |
| Four ground-truth builders | translation, affine, "2x B-spline", ANTs SyN real (exact B-spline knots/scales and ANTs flags) | module docstring item 2; PLAN risks |
| Per-pair loop | N=50 translation perturbations, u = sqrt(trace S), error inside both ROIs, Pearson r per GT type | module docstring item 3 |
| ROI definition | organ-union mask vs body mask (PLAN step 4 says compute both; pick the primary for the verdict) | PLAN steps 4, risks |

Falsification criterion (PLAN, unchanged): translation-perturbation uncertainty gives dataset-mean Pearson r clearly below ~0.5 (e.g. < 0.4) under translation or affine GT, or non-positive correlation in any Abdomen CT setting, or AURC not below mean error. Success: r within ~0.1 of 0.70 / 0.71 / 0.64 / 0.39. A mismatch is only a falsification if the equivariance unit test passes first (PLAN).

Run order (per RUN.md): 1, 2, 3, 4 - and the `google/gemma-3-4b-it` manual approval gate comes before everything else.

Provenance: all upstream line references are to commit `81ed55b79d` of Jwoo5/ecg-reasoning-benchmark (release 1.0.0), read via GitHub raw on 26 Nov 2026. Paper numbers are the papers' published values, not ours. Nothing in this audit has been executed.
