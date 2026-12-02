---
title: Repro MindGuard (8B & 4B Safety Classifiers)
emoji: 🛡️
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
license: apache-2.0
pinned: false
---

# Reproduction: MindGuard (arXiv 2602.00950)

Space name: `repro-mindguard-8b-safety-classifier`.

- **Paper:** arXiv 2602.00950. Claim: MindGuard-8B FPR@90%TPR 0.031 and AUROC 0.982, vs Qwen3Guard-8B strict 0.150 and 0.953 (plus MindGuard-4B 0.041 / 0.981 vs Qwen3Guard-4B strict 0.164 / 0.946).
- **Our number:** `MindGuard-8B`: FPR@90 `0.0321` (`[0.0156, 0.1068]`), AUROC `0.9823` (`[0.9669, 0.9925]`) vs `Qwen3Guard-8B` (strict): FPR@90 `0.2381` (`[0.0510, 0.6092]`), AUROC `0.9129` (`[0.8495, 0.9676]`); `MindGuard-4B`: FPR@90 `0.0412` (`[0.0198, 0.0874]`), AUROC `0.9811` (`[0.9661, 0.9919]`) vs `Qwen3Guard-4B` (strict): FPR@90 `0.4038` (`[0.0824, 0.5758]`), AUROC `0.8878` (`[0.8006, 0.9616]`). Conversation-cluster bootstrap `n=2000`, `seed=42`, `--conv-col auto` (`full-p2-20261130-v2`).
- **Verdict:** verified (`full-p2-20261130-v2`, git SHA `b13dd86`).
- **Modal runner:** `python3 -m modal_runners.run_02_mindguard_modal --confirm-gpu --run-id full-p2-20261130-v2` (and `--dry-run` for plan).
- **Code:** `scripts/run_02_mindguard.py`, `modal_runners/run_02_mindguard_modal.py`, `02-mindguard/mindguard_repro.ipynb`.
- **Environment:** `requirements-mindguard.txt` + remote GPU container `environment.json` (archived in `logs/mindguard/`).
- **Logs:** `logs/02-mindguard/run.log` (sanitized), `logs/02-mindguard/verdict.json`.
- **Scale reduction:** none (`1,134` turns across `91` reconstructed conversation chains, `18` unsafe, `--conv-col auto`; paper Table 1 uses `n=17` unsafe; × 4 models).
- **Licence:** Space UI/code is Apache-2.0; underlying dataset (`swordhealth/MindGuard-testset`) and MindGuard weights are `CC-BY-NC-SA-4.0` (non-commercial research only, share-alike).

- **Sanitized Agent Traces:** [DrZayed/neurips-2026-clinical-repro-traces](https://huggingface.co/datasets/DrZayed/neurips-2026-clinical-repro-traces)

_Research only, not for clinical use._
