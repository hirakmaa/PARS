#!/usr/bin/env python3
"""Build the report-level train/dev/test split used in the paper.

Input : indiana_reports.csv (Kaggle "Chest X-rays (Indiana University)",
        raddar; a redistribution of the OpenI collection)
Rules : 1. keep reports whose findings AND impression are both non-empty;
        2. reports with identical findings text (after lower-casing and
           collapsing white space) form one group, and a group is never split
           across partitions, so no test report has a training twin;
        3. groups are shuffled with a fixed seed and assigned 80/10/10.
Output: openi_split_seed42.csv  (uid, split, indication, comparison,
        findings, impression)
Usage : python prepare_split.py indiana_reports.csv [--seed 42]
"""
import argparse
import re

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("reports_csv")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default="openi_split_seed42.csv")
a = ap.parse_args()

r = pd.read_csv(a.reports_csv, dtype=str, keep_default_na=False)
for c in ["indication", "comparison", "findings", "impression"]:
    r[c] = r[c].str.strip()
keep = (r.findings != "") & (r.impression != "")
print(f"reports: {len(r)}; with findings and impression: {keep.sum()}; "
      f"excluded: {(~keep).sum()}")
k = r[keep].copy()
k["group"] = k.findings.str.lower().map(lambda s: re.sub(r"\s+", " ", s))

groups = np.array(sorted(k.group.unique()))
rng = np.random.default_rng(a.seed)
rng.shuffle(groups)
n = len(groups)
n_train, n_dev = int(round(0.8 * n)), int(round(0.1 * n))
assign = {g: "train" for g in groups[:n_train]}
assign.update({g: "dev" for g in groups[n_train:n_train + n_dev]})
assign.update({g: "test" for g in groups[n_train + n_dev:]})
k["split"] = k.group.map(assign)

out = k[["uid", "split", "indication", "comparison", "findings", "impression"]]
out = out.assign(uid_num=out.uid.astype(int)).sort_values("uid_num").drop(columns="uid_num")
out.to_csv(a.out, index=False)
print(f"distinct findings groups: {n}")
print(out.split.value_counts().reindex(["train", "dev", "test"]).to_string())
