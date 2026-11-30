# CLAIMS.md

Claims audit. Every number in README.md and RUN.md, and later in the Space READMEs and the submission, must map to a file and a command. Nothing has been run yet, so the "Measured output" column is empty on purpose and no result may be quoted until it is filled.

| Claim (location) | Exact metric | Source file | Reproduce command | Measured output | Verified date |
|---|---|---|---|---|---|
| README.md, row 1 | MedQA ~0.65 vs ~0.52; MedMCQA 0.55 vs 0.46; PubMedQA 0.73 vs 0.64 (MedGemma 4B vs Gemma 3 4B) | 01-medmarks/medmarks_repro.ipynb | Smoke: `python3 scripts/run_01_medmarks.py --smoke --scale-reduction <what was reduced>`, which runs `uv run medarc-eval medqa -m medgemma-4b-it -n 25 --endpoints-path configs/medmarks-endpoints.toml --api-base-url http://127.0.0.1:8000/v1 --api-key-var VLLM_API_KEY` against a local vLLM server. Full (Colab L4, Ahmed's yes first): run all cells of the notebook, then per model `medarc-eval <env> -m <alias>`, then `medarc-eval process` | not run | n/a |
| README.md, row 2 | MindGuard-8B FPR@90%TPR 0.031, AUROC 0.982 | 02-mindguard/mindguard_repro.ipynb | Colab L4 (Ahmed's yes first): run all cells of the notebook; smoke = the 20-turn run on MindGuard-8B described in RUN.md row 2 | not run | n/a |
| README.md, row 3 | Qwen3-VL-8B on PTB-XL: Completion(Hard) 5.80%, Depth 1.52, IDA 53.70%, GT-RDA 87.48% | 03-ecg-reasoning/ecg_reasoning_repro.ipynb | Colab L4 (Ahmed's yes first): run all cells of the notebook, Stage 1 (340 samples) first, then Stage 2 (3,084) | not run | n/a |
| README.md, row 4 | Abdomen CT, translation perturbation: Pearson r 0.70 (translation GT), 0.71 (affine), 0.64 (ANTs), 0.39 (B-spline) | 04-reg-uncertainty/reg_uncertainty_repro.ipynb | First, on CPU: `python3 -m pytest tests/test_equivariance.py`. Then Colab T4 or L4 (Ahmed's yes first): run all cells of the notebook | not run | n/a |

The figures in the "Claim" column are the papers' published numbers, not our results.
