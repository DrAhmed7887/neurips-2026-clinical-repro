# Reproduction: Medmarks (arXiv 2605.01417)

STUB. Nothing has been run. Proposed Space name: `repro-medmarks-medgemma-vs-gemma3`.

- Paper number: arXiv 2605.01417. Claim: MedGemma 4B beats Gemma 3 4B. MedQA ~0.65 vs ~0.52, MedMCQA 0.55 vs 0.46, PubMedQA 0.73 vs 0.64.
- Our number: NOT RUN
- Verdict: NOT RUN (verified, falsified or inconclusive, with a short reason, only after a run)
- Code: `01-medmarks/medmarks_repro.ipynb`, to be exported as one script. Exact versions: requirements file to be added at run time.
- Logs: `logs/` (all runs, failed runs included), to be added.
- Scale reduction: NOT DECIDED. The planned smallest run is 3 benchmarks x 3 variants (base order plus shuffle seeds 1618 and 9331). State here any reduction in samples or steps once known.
- Gate: `google/gemma-3-4b-it` needs manual approval.
