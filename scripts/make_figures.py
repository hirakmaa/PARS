#!/usr/bin/env python3
"""Fig. 4 of the paper (ROUGE-L on test reports with a normal impression and with findings)
and a forest plot of ROUGE-L with 95% bootstrap CIs for every Task-1 model.

RUN (after rouge_bootstrap_ci.py has written results/task1_rouge/):
  python scripts/make_figures.py --split data/openi_split_seed42.csv --rouge results/task1_rouge --out figures
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from explain_eval import is_normal_impression  # same rule as the Table 6 evaluation

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True)
ap.add_argument("--rouge", default="results/task1_rouge")
ap.add_argument("--out", default="figures")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

sp = pd.read_csv(a.split, dtype={"uid": str}, keep_default_na=False)
test = sp[sp.split == "test"].copy()
test["normal"] = test.impression.map(is_normal_impression)
flag = test.rename(columns={"uid": "report_id"})[["report_id", "normal"]]
pr = pd.read_csv(f"{a.rouge}/rouge_per_report.csv", dtype={"report_id": str})
summ = pd.read_csv(f"{a.rouge}/rouge_summary.csv")
INK, MUTED = "#1a1a1a", "#555555"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})

# Fig. 4: dumbbell, sorted by the score on reports with findings
m = pr.merge(flag, on="report_id").groupby(["model", "normal"]).rougeL.mean().unstack().sort_values(False).reset_index()
NC, FC = "#257de0", "#f47230"
fig, ax = plt.subplots(figsize=(3.45, 2.35), dpi=300)
for i, r in m.iterrows():
    ax.plot([r[False], r[True]], [i, i], color="#d0d0d0", lw=1.6, zorder=1)
    ax.scatter(r[True], i, s=22, color=NC, edgecolor="white", lw=0.6, zorder=3)
    ax.scatter(r[False], i, s=22, color=FC, edgecolor="white", lw=0.6, zorder=3)
    left = r[False] < r[True]
    ax.text(r[False] + (-0.02 if left else 0.02), i, f"{r[False]:.2f}", va="center",
            ha="right" if left else "left", fontsize=6.5, color=INK)
ax.set_yticks(range(len(m)))
ax.set_yticklabels(m.model, fontsize=7.2)
ax.set_xlim(-0.08, 0.92)
ax.set_ylim(-0.6, len(m) - 0.4)
ax.set_xlabel("ROUGE-L F1 (mean over reports)", fontsize=7.5, color=INK)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#999999")
ax.tick_params(axis="y", length=0, colors=INK)
ax.tick_params(axis="x", labelsize=7, colors=MUTED)
ax.grid(axis="x", color="#e6e6e6", lw=0.6)
ax.set_axisbelow(True)
nn, nf = int(flag.normal.sum()), int((~flag.normal).sum())
fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=4.5, color=NC, label=f"Normal impression (n = {nn})"),
                    Line2D([], [], marker="o", ls="", ms=4.5, color=FC, label=f"With findings (n = {nf})")],
           loc="upper center", bbox_to_anchor=(0.55, 1.0), ncol=2, frameon=False, fontsize=6.8,
           handletextpad=0.3, columnspacing=1.0)
fig.subplots_adjust(left=0.36, right=0.98, top=0.91, bottom=0.155)
fig.savefig(f"{a.out}/fig4_normal_findings.png")

# Forest plot of ROUGE-L with 95% CIs
d = summ.sort_values("rougeL").reset_index(drop=True)
fig, ax = plt.subplots(figsize=(3.45, 2.6), dpi=300)
for i, r in d.iterrows():
    ax.plot([r.rougeL_lo, r.rougeL_hi], [i, i], color="#257de0", lw=1.6)
    ax.scatter(r.rougeL, i, s=18, color="#257de0", edgecolor="white", lw=0.6, zorder=3)
ax.set_yticks(range(len(d)))
ax.set_yticklabels(d.model, fontsize=7)
ax.set_xlabel("ROUGE-L F1 (mean and 95% bootstrap CI)", fontsize=7.5)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
ax.grid(axis="x", color="#e6e6e6", lw=0.6)
fig.subplots_adjust(left=0.36, right=0.98, top=0.97, bottom=0.15)
fig.savefig(f"{a.out}/rougeL_forest.png")
print(f"normal {nn}, with findings {nf}; figures written to {a.out}/")
