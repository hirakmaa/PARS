#!/usr/bin/env python3
"""Reference baselines for Task 1 that need no GPU.

  majority  : the most frequent training impression, for every test report
  retrieval : impression of the most similar training report
              (TF-IDF over indication + findings, word 1-2 grams, cosine)
  lexrank   : most central findings sentence (continuous LexRank,
              TF-IDF cosine graph, damping 0.85; Erkan and Radev, 2004)

Writes one prediction CSV per baseline (report_id, reference, prediction)
for rouge_bootstrap_ci.py.
Usage: python cpu_baselines.py openi_split_seed42.csv --outdir preds
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ap = argparse.ArgumentParser()
ap.add_argument("split_csv")
ap.add_argument("--outdir", default="preds")
ap.add_argument("--eval-split", default="test", choices=["dev", "test"])
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)

d = pd.read_csv(a.split_csv, dtype=str, keep_default_na=False)
train, test = d[d.split == "train"], d[d.split == a.eval_split]


def save(name, preds):
    pd.DataFrame({"report_id": test.uid.values, "reference": test.impression.values,
                  "prediction": preds}).to_csv(f"{a.outdir}/{name}.csv", index=False)
    print(f"{name}: {len(preds)} predictions -> {a.outdir}/{name}.csv")


# 1. majority impression
majority = train.impression.str.strip().value_counts().idxmax()
save("majority", [majority] * len(test))
print(f"   majority impression: {majority!r}")

# 2. nearest-neighbour retrieval
src = lambda df: (df.indication + " " + df.findings).str.lower()
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
Xtr = vec.fit_transform(src(train))
sim = cosine_similarity(vec.transform(src(test)), Xtr)
save("retrieval", train.impression.values[sim.argmax(axis=1)].tolist())

# 3. LexRank over findings sentences
split_sents = lambda t: [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if re.search(r"[A-Za-z]", s)]
svec = TfidfVectorizer(sublinear_tf=True).fit(
    [s for t in train.findings for s in split_sents(t)])


def lexrank(text, damping=0.85, iters=100):
    sents = split_sents(text)
    if len(sents) <= 1:
        return sents[0] if sents else text
    S = cosine_similarity(svec.transform(sents))
    rows = S.sum(axis=1, keepdims=True)
    M = np.divide(S, rows, out=np.full_like(S, 1.0 / len(sents)), where=rows > 0)
    p = np.full(len(sents), 1.0 / len(sents))
    for _ in range(iters):
        p = (1 - damping) / len(sents) + damping * M.T @ p
    return sents[int(np.argmax(p))]


save("lexrank", [lexrank(t) for t in test.findings])
