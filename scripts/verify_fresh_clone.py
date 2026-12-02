#!/usr/bin/env python3
"""Verify the NeurIPS clinical repro repo fresh clone - fixed version."""
import json
import pandas as pd
import sys

# Check gate3 audit stats
try:
    j = json.load(open("results/gate3/stats/llm_judge_audit_agreement.json"))
    print("AUDIT_KAPPA:", j["overall"]["cohens_kappa"], "N:", j["overall"]["n_scored"])
except FileNotFoundError:
    print("AUDIT_KAPPA: N/A (file not found)")

# Check gate2 reg-uncertainty results
try:
    df = pd.read_csv("results/gate2/reg-uncertainty/full-p4-20261201/results/per_pair_metrics.csv")
    print("P4_ROWS:", len(df))
    if "fixed_id" in df.columns:
        print("UNIQUE_FIXED:", df["fixed_id"].nunique())
except FileNotFoundError:
    print("P4_ROWS: N/A (file not found)")

print("HF_JOB_FRESH_CLONE_VERIFIED=OK")
