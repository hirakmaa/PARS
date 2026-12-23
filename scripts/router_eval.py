#!/usr/bin/env python3
"""Confidence router and deployment profiles (Table 7, eq. 1).

Features phi(x) of the de-identified input (indication + findings):
  1. report length in tokens,
  2. number of distinct medical-vocabulary terms (the MeSH descriptor and
     qualifier terms used to index the TRAINING reports of OpenI; matched as
     whole words in the text, longest term first),
  3. number of negation phrases (NegEx-style triggers).
Target on the dev split: 1 when the cloud impression's ROUGE-L exceeds the
edge impression's ROUGE-L by more than delta (per report, mean of 3 runs).
Logistic regression (standardised features) trained on dev only.

ROUTE(x) = CLOUD if PHI_conf(x) < tau_p and s(x) > tau_c, else EDGE.
Sensitivity-only routing = CLOUD if PHI_conf(x) < tau_p.

delta (grid 0, 0.02, 0.05, 0.10) and tau_c are chosen jointly on dev as the
pair that maximises dev ROUGE-L of the hybrid profile; ties go to the lower
egress. Results for every delta are written to delta_sensitivity.csv. Everything is then applied unchanged to
the test split. CIs: 1,000 bootstrap resamples of test reports (seed 42).

RUN:
  python router_eval.py --split data/openi_split_seed42.csv --raw data/indiana_reports.csv \
     --dev-cloud out_dev/rouge_per_report.csv --test-scores out_l/rouge_per_report.csv \
     --cloud-name Qwen3-14B --edge-name Llama-3-8B [--phi-conf phi/phi_conf.csv \
     --phi-resid phi/phi_residual_test.csv] --outdir router
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

NEG = [r"\bno\b", r"\bnot\b", r"\bwithout\b", r"\bnegative for\b", r"\bfree of\b",
       r"\babsence of\b", r"\babsent\b", r"\bno evidence of\b", r"\bresolved\b",
       r"\bunremarkable\b", r"\bclear\b", r"\bnormal\b"]
NEG_RE = [re.compile(p) for p in NEG]
TOK = re.compile(r"[a-z0-9]+")


def mesh_vocab(raw, train_ids):
    terms = set()
    for m in raw.loc[raw.uid.isin(train_ids), "MeSH"].fillna(""):
        for item in m.split(";"):
            for part in item.split("/"):
                for piece in part.split(","):
                    t = " ".join(TOK.findall(piece.lower()))
                    if len(t) >= 3 and t not in {"normal", "technical quality of image unsatisfactory"}:
                        terms.add(t)
    return sorted(terms, key=lambda s: (-len(s.split()), s))


def features(text, vocab_re):
    low = str(text).lower()
    toks = TOK.findall(low)
    norm = " " + " ".join(toks) + " "
    found = set()
    for term, rx in vocab_re:
        if rx.search(norm):
            found.add(term)
            norm = rx.sub(" ", norm)
    neg = sum(len(r.findall(low)) for r in NEG_RE)
    return [len(toks), len(found), neg]


def per_report(path, name):
    d = pd.read_csv(path)
    d = d[d.model == name].set_index("report_id").rougeL
    if d.empty:
        raise SystemExit(f"model {name!r} not found in {path}")
    return d


def boot(fn, n, rng, B=1000):
    idx = [rng.integers(0, n, n) for _ in range(B)]
    v = np.array([fn(i) for i in idx])
    return np.percentile(v, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--dev-cloud", required=True, help="per-report ROUGE on dev (both models)")
    ap.add_argument("--test-scores", required=True, help="per-report ROUGE on test (both models)")
    ap.add_argument("--cloud-name", default="Qwen3-14B")
    ap.add_argument("--edge-name", default="Llama-3-8B")
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.0, 0.02, 0.05, 0.10])
    ap.add_argument("--tau-p", type=float, default=0.02)
    ap.add_argument("--phi-conf")
    ap.add_argument("--phi-resid")
    ap.add_argument("--outdir", default="router")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    sp = pd.read_csv(a.split, dtype={"uid": int}, keep_default_na=False)
    raw = pd.read_csv(a.raw)
    vocab = mesh_vocab(raw, set(sp.uid[sp.split == "train"]))
    vocab_re = [(t, re.compile(r" " + re.escape(t) + r"s? ")) for t in vocab]
    sp["text"] = sp.indication + " " + sp.findings
    X = pd.DataFrame([features(t, vocab_re) for t in sp.text], index=sp.uid,
                     columns=["length", "vocab_terms", "negations"])

    dc, de = per_report(a.dev_cloud, a.cloud_name), per_report(a.dev_cloud, a.edge_name)
    tc, te = per_report(a.test_scores, a.cloud_name), per_report(a.test_scores, a.edge_name)
    dev_ids, test_ids = list(dc.index), list(tc.index)
    de = de.loc[dev_ids]

    # PHI gate: PHI_conf < tau_p. Test reports use the surrogate version when available.
    gate_dev = np.ones(len(dev_ids), bool)
    gate_test = np.ones(len(test_ids), bool)
    resid = pd.Series(0, index=test_ids)
    phi_note = "no PHI_conf file: gate assumed open for every report (upper bound on egress)"
    if a.phi_conf:
        pc = pd.read_csv(a.phi_conf)
        pdv = pc[pc.split == "dev"].set_index("report_id").phi_conf
        key = "test_surrogate" if (pc.split == "test_surrogate").any() else "test"
        ptt = pc[pc.split == key].set_index("report_id").phi_conf
        gate_dev = (pdv.loc[dev_ids] < a.tau_p).values
        gate_test = (ptt.loc[test_ids] < a.tau_p).values
        phi_note = f"PHI_conf from {a.phi_conf} (test: {key})"
    if a.phi_resid:
        resid = pd.read_csv(a.phi_resid).set_index("report_id").residual.reindex(test_ids).fillna(0)

    Xd = X.loc[dev_ids]
    sens, best = [], None
    for delta in a.deltas:
        y_d = ((dc - de) > delta).astype(int)
        sc_d = StandardScaler().fit(Xd)
        lr_d = LogisticRegression(max_iter=1000).fit(sc_d.transform(Xd), y_d)
        s_d = lr_d.predict_proba(sc_d.transform(Xd))[:, 1]
        s_t = lr_d.predict_proba(sc_d.transform(X.loc[test_ids]))[:, 1]
        cand = np.unique(np.round(np.concatenate([[0.0, 1.01], s_d]), 6))
        b = None
        for t_ in cand:
            cloud = gate_dev & (s_d > t_)
            rl = np.where(cloud, dc.values, de.values).mean()
            k = (round(rl, 6), -cloud.mean())
            if b is None or k > b[0]:
                b = (k, float(t_), rl, cloud.mean())
        hyb_t = gate_test & (s_t > b[1])
        sens.append({"delta": delta, "tau_c": b[1], "dev_rougeL": b[2], "dev_egress_pct": 100 * b[3],
                     "dev_auc": roc_auc_score(y_d, s_d) if 0 < y_d.mean() < 1 else np.nan,
                     "test_egress_pct": 100 * hyb_t.mean(),
                     "test_rougeL": np.where(hyb_t, tc.values, te.loc[test_ids].values).mean()})
        if best is None or b[0] > best[0]:
            best = (b[0], delta, b[1], b[2], b[3], lr_d, sc_d, s_d, s_t, y_d)
    pd.DataFrame(sens).to_csv(f"{a.outdir}/delta_sensitivity.csv", index=False)
    _, delta, tau_c, dev_rl, dev_eg, lr, sc, s_dev, s_test, y = best
    a.delta = delta
    best = (None, tau_c, dev_rl, dev_eg)

    tcv, tev, rv = tc.values, te.loc[test_ids].values, resid.values
    n, rng = len(test_ids), np.random.default_rng(42)
    profiles = {
        "All-edge (offline)": np.zeros(n, bool),
        "All-cloud": np.ones(n, bool),
        "Sensitivity-only routing": gate_test.copy(),
        "Confidence router (hybrid)": gate_test & (s_test > tau_c),
    }
    rows = []
    for name, cl in profiles.items():
        sc_ = np.where(cl, tcv, tev)
        lo, hi = boot(lambda i: sc_[i].mean(), n, np.random.default_rng(42))
        rows.append({"profile": name, "egress_pct": 100 * cl.mean(), "rougeL": sc_.mean(),
                     "rougeL_lo": lo, "rougeL_hi": hi, "resid": int(rv[cl].sum()),
                     "reports_with_resid": int((rv[cl] > 0).sum())})
    tab = pd.DataFrame(rows)
    tab.to_csv(f"{a.outdir}/table7.csv", index=False)

    hyb = profiles["Confidence router (hybrid)"]
    hyb_sc = np.where(hyb, tcv, tev)
    d_lo, d_hi = boot(lambda i: hyb_sc[i].mean() - tcv[i].mean(), n, np.random.default_rng(42))
    e_lo, e_hi = boot(lambda i: hyb_sc[i].mean() - tev[i].mean(), n, np.random.default_rng(42))
    info = {
        "vocab_size": len(vocab), "delta": a.delta, "tau_p": a.tau_p, "tau_c": tau_c,
        "dev_positive_rate": float(y.mean()), "dev_hybrid_rougeL": best[2], "dev_egress": best[3],
        "dev_auc": float(roc_auc_score(y, s_dev)) if 0 < y.mean() < 1 else None,
        "dev_brier": float(brier_score_loss(y, s_dev)),
        "test_auc": float(roc_auc_score(((tc - te.loc[test_ids]) > a.delta).astype(int), s_test)),
        "coef": dict(zip(X.columns, lr.coef_[0].round(3).tolist())), "intercept": float(lr.intercept_[0]),
        "hybrid_minus_allcloud": float(hyb_sc.mean() - tcv.mean()), "diff_ci": [float(d_lo), float(d_hi)],
        "hybrid_minus_alledge": float(hyb_sc.mean() - tev.mean()), "diff_edge_ci": [float(e_lo), float(e_hi)],
        "hybrid_reports_with_resid_pct": float(100 * (rv[hyb] > 0).sum() / n),
        "edge_rougeL_on_kept": float(tev[~hyb].mean()) if (~hyb).any() else None,
        "edge_rougeL_on_sent": float(tev[hyb].mean()) if hyb.any() else None,
        "cloud_rougeL_on_sent": float(tcv[hyb].mean()) if hyb.any() else None,
        "gate_open_test_pct": float(100 * gate_test.mean()), "phi_note": phi_note,
        "feature_means_test": X.loc[test_ids].mean().round(2).to_dict(),
    }
    json.dump(info, open(f"{a.outdir}/router_info.json", "w"), indent=1)
    print(tab.round(3).to_string(index=False))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
