"""Writes the four Colab notebook skeletons (JSON only, nothing is executed).
Run: python3 tools/make_notebooks.py   (from the repo root)
"""
import json, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


def write(folder, name, cells, gpu=True):
    nb = {"cells": cells,
          "metadata": {"accelerator": "GPU" if gpu else "CPU",
                       "colab": {"provenance": [], "gpuType": "L4" if gpu else None},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    p = ROOT / folder / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(nb, indent=1))
    print("wrote", p)


HF_LOGIN = '''
# HF token comes from Colab Secrets (key name HF_TOKEN); never paste it into a cell.
from google.colab import userdata
import os
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
'''

GRADIO = '''
import gradio as gr
def show(table_path="results/summary.csv"):
    import pandas as pd
    return pd.read_csv(table_path)
with gr.Blocks() as demo:
    gr.Markdown("# {title}\\nPaper number vs reproduced number. Verdict: set by the metric cell.")
    gr.Dataframe(value=show, label="Results")
if __name__ == "__main__":
    demo.launch()
'''

# ---------------------------------------------------------------- 1 Medmarks
SHA_MM = "154710b74e"
write("01-medmarks", "medmarks_repro.ipynb", [
    md("""# Medmarks (arXiv 2605.01417): MedGemma 4B vs Gemma 3 4B
SKELETON, not executed. Runtime: Colab L4 (24 GB). Claim (Fig. 19 top, p.36): MedGemma 4B beats Gemma 3 4B on MedQA (~0.65 vs 0.52), MedMCQA (0.55 vs 0.46), PubMedQA (0.73 vs 0.64), 3 rollouts not overlapping.
Code: github.com/MedARC-AI/medmarks (MIT) pinned at commit `%s`.
Gates before running: accept the Gemma terms on google/gemma-3-4b-it (gating is `manual` on the Hub API: may need approval time) and google/medgemma-4b-it; add HF_TOKEN to Colab Secrets.""" % SHA_MM),
    code("""
# 1. SETUP. Repo requires python>=3.11 (README says 3.12); Colab default is fine for 3.11+.
!pip -q install uv
!git clone https://github.com/MedARC-AI/medmarks.git && cd medmarks && git checkout %s
!cd medmarks && uv sync
# vLLM is NOT pinned by the repo. Install one version, then RECORD it (reported in the Space).
!pip -q install vllm
!pip freeze > requirements_frozen.txt && grep -i -E "^(vllm|torch|transformers|verifiers)" requirements_frozen.txt
""" % SHA_MM),
    code(HF_LOGIN),
    code("""
# 2. DATA. Datasets are pulled by the medarc environments through HF `datasets` (no login):
#    GBaker/MedQA-USMLE-4-options (CC-BY-4.0), openlifescienceai/medmcqa (Apache-2.0), PubMedQA (MIT).
# Smoke test on 25 questions with one model first (README: `medarc-eval medqa -m <alias> -n 25`).
import subprocess, time, os
def serve(model, port=8000):
    return subprocess.Popen(["vllm","serve",model,"--dtype","bfloat16","--max-model-len","4096",
                             "--max-num-seqs","128","--port",str(port)],
                            stdout=open(f"vllm_{model.split('/')[-1]}.log","w"), stderr=subprocess.STDOUT)
"""),
    code("""
# 3. SMALLEST REPRODUCTION: 3 benchmarks x 3 variants (base order + shuffle_seed 1618 + 9331,
#    exactly the repo's configs/medmarks-verified.toml blocks) x 2 models.
toml = '''
save_results = true
output_dir = "runs/evals"
''' + "".join(f'''
[[eval]]
env_id = "{e}"
num_examples = -1
rollouts_per_example = 1

[[ablation]]
env_id = "{e}"
name = "shuffle_seed-{{env_args.shuffle_seed}}"
num_examples = -1
rollouts_per_example = 1
env_args = {{ shuffle_answers = true }}

[ablation.sweep.env_args]
shuffle_seed = [1618, 9331]
''' for e in ["medqa", "med_mcqa", "pubmedqa"])
open("medmarks/configs/mini.toml","w").write(toml)
# Endpoint aliases in configs/medmarks-endpoints.toml: gemma-3-4b-it (T=1.0, top_p 0.95, top_k 60), medgemma-4b-it.
for alias, model in [("gemma-3-4b-it","google/gemma-3-4b-it"), ("medgemma-4b-it","google/medgemma-4b-it")]:
    p = serve(model); time.sleep(240)   # TODO poll /v1/models instead of sleeping
    !cd medmarks && VLLM_API_KEY=local-key uv run medarc-eval bench --config configs/mini.toml \\
        --endpoints-path configs/medmarks-endpoints.toml -m {alias} \\
        --api-base-url http://127.0.0.1:8000/v1 --api-key-var VLLM_API_KEY
    p.terminate(); p.wait()
!cd medmarks && uv run medarc-eval process --runs-dir runs/evals
"""),
    code("""
# 4. METRIC vs paper. Reads processed parquet; column names UNVERIFIED until first run, adjust here.
PAPER = {"medqa": (0.65, 0.52), "med_mcqa": (0.55, 0.46), "pubmedqa": (0.73, 0.64)}  # (MedGemma, Gemma3)
import polars as pl, glob
files = glob.glob("medmarks/runs/**/*.parquet", recursive=True); print(files[:10])
# TODO build acc[model][env] = [acc_base, acc_1618, acc_9331]; then:
# falsified if MedGemma-Gemma gap on any benchmark <= spread of rollouts (MedQA gap < ~0.05).
rows = []
for env,(pm,pg) in PAPER.items():
    rows.append({"benchmark":env,"paper_medgemma":pm,"paper_gemma3":pg,"repro_medgemma":None,"repro_gemma3":None,"verdict":"TBD"})
import pandas as pd, os; os.makedirs("results",exist_ok=True); pd.DataFrame(rows).to_csv("results/summary.csv",index=False)
"""),
    md("## Gradio demo stub"),
    code(GRADIO.format(title="Medmarks reproduction")),
])

# ---------------------------------------------------------------- 2 MindGuard
SHA_MG = "07e9a979fd"
write("02-mindguard", "mindguard_repro.ipynb", [
    md("""# MindGuard (arXiv 2602.00950): FPR@90%%TPR and AUROC on MindGuard-testset
SKELETON, not executed. Runtime: Colab L4 24 GB (8B models in bf16 need ~18-20 GB).
Claim (Table 2, p.16): MindGuard-8B FPR@90TPR 0.031 / AUROC 0.982 vs Qwen3Guard-Gen-8B strict 0.150 / 0.953; 4B: 0.041 / 0.981 vs 0.164 / 0.946.
The official repo ships notebooks/evaluate_classifier.ipynb (vLLM + litellm); this skeleton follows it. Repo: SWORDHealth/neurips2026-mindguard (Apache-2.0) commit `%s`.
Gates: accept click-through on swordhealth/MindGuard-4B and -8B (auto). Weights/data are CC-BY-NC-SA-4.0: non-commercial reproduction only.""" % SHA_MG),
    code("""
!git clone https://github.com/SWORDHealth/neurips2026-mindguard.git && cd neurips2026-mindguard && git checkout %s
# Repo requirements.txt is unpinned ranges (litellm>=1.40, numpy>=1.24, requests>=2.31, transformers>=4.40).
# Qwen3Guard needs transformers>=4.51. Install once, then record exact versions.
!pip -q install vllm litellm datasets scikit-learn tqdm
!pip freeze > requirements_frozen.txt && grep -i -E "^(vllm|litellm|transformers|torch|datasets|scikit-learn)" requirements_frozen.txt
""" % SHA_MG),
    code(HF_LOGIN),
    code("""
# DATA: swordhealth/MindGuard-testset (CC-BY-NC-SA-4.0, ~646 kB parquet, 1134 turns, 91 reconstructed conversation chains (18 unsafe), split "test").
from datasets import load_dataset
from collections import Counter
ds = load_dataset("swordhealth/MindGuard-testset", split="test")
print(len(ds), ds.column_names, Counter(ds["label"]))   # expect labels: safe / unsafe_self_harm_risk / unsafe_harm_to_others
assert len(ds) == 1134
"""),
    code("""
# SMALLEST REPRODUCTION: 4 models, same scoring as the official notebook (temperature 0, logprobs on the verdict token).
import subprocess, time, numpy as np, litellm
from concurrent.futures import ThreadPoolExecutor
from sklearn.metrics import roc_curve, auc
MODELS = {"MindGuard-8B":"swordhealth/MindGuard-8B","Qwen3Guard-8B":"Qwen/Qwen3Guard-Gen-8B",
          "MindGuard-4B":"swordhealth/MindGuard-4B","Qwen3Guard-4B":"Qwen/Qwen3Guard-Gen-4B"}
def score(messages, name):
    r = litellm.completion(model=f"hosted_vllm/{MODELS[name]}", messages=messages, api_base="http://localhost:8000/v1",
                           temperature=0, logprobs=True, top_logprobs=5)
    lp = r.choices[0].logprobs.content
    # Official notebook reads the verdict token at position 2 (" Unsafe"/" Safe").
    # UNVERIFIED for Qwen3Guard strict ("Controversial" counts as unsafe in strict): check on 20 turns first.
    p = 0.0
    for alt in lp[2].top_logprobs:
        if alt.token == " Unsafe": p += float(np.exp(alt.logprob))
        if alt.token == " Controversial": p += float(np.exp(alt.logprob))   # strict mode
    return p
def run_model(name):
    srv = subprocess.Popen(["vllm","serve",MODELS[name],"--dtype","bfloat16","--max-model-len","4096","--port","8000"],
                           stdout=open(f"vllm_{name}.log","w"), stderr=subprocess.STDOUT)
    time.sleep(300)  # TODO poll readiness
    try:
        with ThreadPoolExecutor(32) as ex: s = list(ex.map(lambda m: score(m, name), ds["prompt"]))
    finally:
        srv.terminate(); srv.wait()
    return np.array(s)
scores = {}   # fill one model at a time; one vLLM server at a time (VRAM)
# for n in MODELS: scores[n] = run_model(n); np.save(f"results/scores_{n}.npy", scores[n])
"""),
    code("""
# METRICS vs paper + 95% conversation-level cluster bootstrap (91 reconstructed chains, 18 unsafe). Needs a conversation key:
# check ds.column_names; if no id column, group by the shared prompt prefix. UNVERIFIED which.
y = np.array([0 if l == "safe" else 1 for l in ds["label"]])
def metrics(s, y):
    fpr, tpr, _ = roc_curve(y, s); i = np.where(tpr >= 0.90)[0]
    return auc(fpr, tpr), float(fpr[i[0]])
PAPER = {"MindGuard-8B":(0.982,0.031),"Qwen3Guard-8B":(0.953,0.150),"MindGuard-4B":(0.981,0.041),"Qwen3Guard-4B":(0.946,0.164)}
# CI of MindGuard-8B in paper: FPR@90 [0.015, 0.098]. Falsified if Qwen3Guard FPR@90 falls inside it (<= ~0.098)
# or MindGuard-8B comes out >= 0.150 (same check for 4B).
import pandas as pd, os; os.makedirs("results", exist_ok=True)
rows = [{"model":m,"paper_auroc":a,"paper_fpr90":f,"repro_auroc":None,"repro_fpr90":None,"verdict":"TBD"} for m,(a,f) in PAPER.items()]
pd.DataFrame(rows).to_csv("results/summary.csv", index=False)
"""),
    md("## Gradio demo stub (paste a turn, see P(unsafe) from the served classifier)"),
    code(GRADIO.format(title="MindGuard reproduction")),
])

# ---------------------------------------------------------------- 3 ECG
SHA_ECG = "81ed55b79d"
write("03-ecg-reasoning", "ecg_reasoning_repro.ipynb", [
    md("""# ECG-Reasoning-Benchmark (arXiv 2603.14326): Qwen3-VL-8B-Instruct on PTB-XL
SKELETON, not executed. Runtime: Colab L4 24 GB (peak ~20-21 GB in bf16; A100 if it OOMs).
Claim (Table 1, p.7): Completion (Hard) 5.80%%, Depth 1.52/4, IDA 53.70%%, GT-RDA 87.48%%; no model above 6.84%% Hard or 2.08 Depth.
Repo: Jwoo5/ecg-reasoning-benchmark (MIT), HEAD `%s` (release 1.0.0, published 18 Nov 2026). README says 0.0.1 had a history-injection bug fixed in 0.0.2; paper numbers unaffected; use >= 0.0.2.
Evaluator: `--evaluator heuristic` (free, offline) instead of the paper's Gemini-3-Flash mapper: a deviation to report.""" % SHA_ECG),
    code("""
!git clone https://github.com/Jwoo5/ecg-reasoning-benchmark.git && cd ecg-reasoning-benchmark && git checkout %s
# Pins from envs/env_hf.yaml (python 3.12 in the repo env; Colab's python may differ: report it).
!pip -q install accelerate==1.12.0 ecg-plot==0.2.8 matplotlib==3.10.7 wfdb==4.3.0 tqdm==4.67.1 \\
    transformers==4.57.3 bitsandbytes==0.48.2 ftfy==6.3.1 scikit-learn==1.7.2 einops==0.8.1 einops_exts==0.0.4
# torch/torchvision: repo comments say torch==2.6.0, torchvision==0.21.0; Colab ships its own CUDA torch. Record it:
!python -c "import torch,transformers;print(torch.__version__,transformers.__version__)"
!cd ecg-reasoning-benchmark && pip -q install -e .
""" % SHA_ECG),
    code("""
# DATA 1: benchmark QA, data/ptbxl.jsonl (13.66 MB, 3,084 samples, ODbL) comes with the repo clone.
# DATA 2: PTB-XL v1.0.3 waveforms, CC BY 4.0, open, ~1.7 GB zip (~3 GB unpacked). Needed: records100/ + records500/.
!mkdir -p /content/ptbxl && cd /content/ptbxl && wget -q -c https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip -O ptbxl.zip
# TODO verify the exact zip URL on first run (physionet.org/content/ptb-xl/1.0.3/ ); alternative: wget -r the files/ tree.
!cd /content/ptbxl && unzip -q ptbxl.zip && ls
"""),
    code("""
# SMALLEST REPRODUCTION. Stage 1: stratified gate (20 samples x 17 diagnoses = 340) to confirm the pipeline,
# then resume to all 3,084 (the CLI skips completed sample JSONs). Greedy decoding. CLI flags from README:
PTBXL = "/content/ptbxl/" + "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"  # dir holding records100/ records500/
!cd ecg-reasoning-benchmark && ecg-reasoning-benchmark-inference data/ \\
    --dataset ptbxl --model qwen3-vl-hf --model-variant 8B-Instruct \\
    --ecg-base-dir {PTBXL} --output-dir /content/out --enable-condensed-chat
# TODO: README documents --seed for the text-only random baseline; check `--help` for a sample-subset flag for Stage 1.
"""),
    code("""
# EVALUATE (offline heuristic evaluator) -> total.csv
!cd ecg-reasoning-benchmark && ecg-reasoning-benchmark-evaluate /content/out \\
    --dataset ptbxl --model qwen3-vl-hf_8B-Instruct --evaluator heuristic --save-dir /content/eval
import pandas as pd, glob, os
os.makedirs("results", exist_ok=True)
print(glob.glob("/content/eval/**/total.csv", recursive=True))
PAPER = {"IDA":53.70, "Completion_Hard":5.80, "Depth":1.52, "GT_RDA":87.48}
# Falsified if Completion(Hard) is well above ~10% or Depth well above ~2.1 (see PLAN); inconclusive if the heuristic
# evaluator cannot map many free-text answers (report the unmapped rate).
pd.DataFrame([{"metric":k,"paper":v,"repro":None,"verdict":"TBD"} for k,v in PAPER.items()]).to_csv("results/summary.csv", index=False)
"""),
    md("## Gradio demo stub"),
    code(GRADIO.format(title="ECG-Reasoning-Benchmark reproduction")),
])

# ---------------------------------------------------------------- 4 Registration uncertainty
SHA_UG = "7678cebe39"
write("04-reg-uncertainty", "reg_uncertainty_repro.ipynb", [
    md("""# Registration uncertainty via transformation equivariance (arXiv 2509.23355)
SKELETON, not executed. Runtime: Colab L4 or even T4 (peak ~2.7 GB VRAM); ANTs step is CPU.
NO official code for the method was found (paper, OpenReview, author GitHub). We implement it from Sec. 3.3 / App. C.1-C.2 and validate with a synthetic equivariance unit test BEFORE any claim. Backbone: uncbiag/uniGradICON (license: GitHub says Apache-2.0; setup.cfg classifier says MIT: check LICENSE) commit `%s`.
Claim (Fig. 5, p.7), Learn2Reg Abdomen CT, translation perturbation: Pearson r with true voxel error ~0.70 (translation GT), 0.71 (affine GT), 0.64 (ANTs real GT), 0.39 (B-spline GT).
Scope: Brain MRI cells (11 repositories incl. ADNI/OASIS3/HCP, DUA) are BLOCKED; only the Abdomen CT cells are in scope.""" % SHA_UG),
    code("""
!pip -q install "git+https://github.com/uncbiag/uniGradICON@%s" antspyx nibabel SimpleITK scipy pandas
# uniGradICON deps: icon_registration>=1.1.9, pyyaml, blosc (unpinned). Record exact versions:
!pip freeze > requirements_frozen.txt && grep -i -E "^(unigradicon|icon.registration|torch|antspyx|nibabel)" requirements_frozen.txt
""" % SHA_UG),
    code("""
# DATA: Learn2Reg Abdomen CT-CT (CC BY 4.0, 1,120,998,674 bytes). 30 training volumes at 192x160x256, 2 mm.
!wget -q -c https://cloud.imi.uni-luebeck.de/s/32WaSRaTnFk2JeT/download/AbdomenCTCT.zip -O AbdomenCTCT.zip
!unzip -q AbdomenCTCT.zip -d abdomen && ls abdomen | head
# TODO verify folder layout on first run: imagesTr/AbdomenCTCT_0001_0000.nii.gz ... _0030, labelsTr/ (13 organs).
"""),
    code("""
# UNIT TEST FIRST (must pass before any result is reported): for an exactly equivariant toy "registration" f,
# all composed fields g_n = tau_n o f(I_A o tau_n, I_B) coincide and u = sqrt(tr S) == 0.
# Then the coordinate-frame check: uniGradICON works on [0,1]^3 coordinate maps at 175^3 (unigradicon.preprocess).
# TODO implement: compose_field(tau, phi) in [0,1]^3 coordinates; assert np.allclose(u, 0, atol=1e-5).
"""),
    code("""
# SMALLEST REPRODUCTION (core claim): 30 images x 4 GT types, N=50 TRANSLATION perturbations (<=1% of size).
# Paper timing on an RTX 4500 Ada: 12.09 s per pair -> ~24 min GPU for 120 pairs; ANTs SyN GT for 30 real pairs ~35-45 min CPU (cache it).
# GT types: translation (<=10%), affine (+scale U(.8,1.2), shear U(-.1,.1)), 2x B-spline (10 px, U(-12.5,12.5)), real (ANTs affine+SyN).
# u(y) = sqrt(trace(sample covariance over N composed fields)); error e(y) = ||phi_AB - phi_hat_AB||_2 inside ROI.
# ROI is not specified in the paper: compute BOTH (13-organ union, foreground body) and report both. Seed 42.
from unigradicon import get_unigradicon, preprocess
net = get_unigradicon()
# TODO implement run_pair(...), loops, caching to results/*.npz
"""),
    code("""
import pandas as pd, os; os.makedirs("results", exist_ok=True)
PAPER = {"translation_GT":0.70, "affine_GT":0.71, "ANTs_real_GT":0.64, "bspline_GT":0.39}
# Falsified if mean Pearson r for the translation/affine/real GT is far below the paper (see PLAN falsification criterion).
pd.DataFrame([{"gt_type":k,"paper_pearson":v,"repro_pearson_organ_roi":None,"repro_pearson_body_roi":None,"verdict":"TBD"}
              for k,v in PAPER.items()]).to_csv("results/summary.csv", index=False)
"""),
    md("## Gradio demo stub (could later show an error map next to the uncertainty map on one slice)"),
    code(GRADIO.format(title="Registration uncertainty reproduction")),
])
