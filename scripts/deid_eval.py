#!/usr/bin/env python3
"""De-identification evaluation (Table 8) and PHI_conf for the router (Table 7).

OpenI was de-identified before release (identifiers became 'XXXX'), so Stage S2
is evaluated on surrogate identifiers: every test report receives a header and,
for some reports, a closing sentence with realistic but fictitious identifiers
(names, dates, locations, phone/fax, medical-record numbers, other IDs, ages
over 89), drawn with a fixed seed. Their character spans are the gold standard.
The original report text is kept; 'XXXX' placeholders are passed through and
never scored.

Outputs (in --outdir):
  phi_table.csv          support, precision, recall, F1 per category, with and
                         without the regex layer, plus the micro-average
  phi_summary.txt        the same in words, ready for Section IV-D
  phi_residual_test.csv  per test report: gold identifiers left in the text
                         (used for the 'Resid.' column of Table 7)
  phi_conf.csv           PHI_conf(x) per dev and test report of the original
                         OpenI text, and per surrogate test report
                         (split = test_surrogate; input of the router, eq. 1)
  phi_misses.csv         every missed identifier (for Supplement S4)
  surrogate_test.jsonl   the surrogate reports with their gold spans

Run:   python deid_eval.py openi_split_seed42.csv --outdir phi
Needs: pip install presidio-analyzer ; python -m spacy download en_core_web_lg
"""
import argparse
import json
import os
import random
import re
from collections import defaultdict

import pandas as pd

CATS = ["Names", "Dates", "Locations", "Phone / fax", "Medical-record numbers",
        "Other identifiers", "Ages over 89"]

FIRST = ["James", "Mary", "Robert", "Patricia", "John", "Jennifer", "Michael", "Linda",
         "David", "Elizabeth", "William", "Barbara", "Richard", "Susan", "Joseph", "Jessica",
         "Thomas", "Sarah", "Charles", "Karen", "Daniel", "Nancy", "Matthew", "Lisa",
         "Anthony", "Margaret", "Mark", "Sandra", "Steven", "Ashley", "Paul", "Dorothy",
         "Andrew", "Kimberly", "Joshua", "Emily", "Kevin", "Donna", "Brian", "Michelle",
         "George", "Carol", "Edward", "Amanda", "Ronald", "Melissa", "Timothy", "Deborah",
         "Priya", "Wei", "Carlos", "Fatima", "Ahmed", "Mei", "Juan", "Olga", "Raj", "Ana"]
LAST = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis",
        "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez", "Wilson", "Anderson",
        "Thomas", "Taylor", "Moore", "Jackson", "Martin", "Lee", "Perez", "Thompson",
        "White", "Harris", "Sanchez", "Clark", "Ramirez", "Lewis", "Robinson", "Walker",
        "Young", "Allen", "King", "Wright", "Scott", "Torres", "Nguyen", "Hill", "Flores",
        "Green", "Adams", "Nelson", "Baker", "Hall", "Rivera", "Campbell", "Mitchell",
        "Patel", "Chen", "Kowalski", "Okafor", "Haddad", "Novak", "Singh", "Yamamoto"]
CITIES = [("Indianapolis", "IN"), ("Bloomington", "IN"), ("Fort Wayne", "IN"),
          ("Evansville", "IN"), ("South Bend", "IN"), ("Carmel", "IN"), ("Columbus", "OH"),
          ("Louisville", "KY"), ("Chicago", "IL"), ("Springfield", "IL"), ("Lafayette", "IN"),
          ("Terre Haute", "IN"), ("Muncie", "IN"), ("Kokomo", "IN"), ("Gary", "IN")]
HOSPITALS = ["Riverside Medical Center", "St. Vincent Hospital", "Methodist Hospital",
             "Community North Hospital", "Memorial Regional Hospital", "Eskenazi Health",
             "Union Hospital", "Good Samaritan Hospital", "Mercy General Hospital",
             "Parkview Regional Medical Center"]
STREETS = ["Main Street", "Oak Avenue", "Maple Drive", "Washington Boulevard", "Lake Road",
           "Meridian Street", "College Avenue", "Park Lane", "Cedar Court", "Hill Road"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
DOMAINS = ["mail.com", "example.org", "inbox.net", "post.com"]


class Builder:
    """Concatenates text pieces and records the character span of each identifier."""

    def __init__(self):
        self.parts, self.spans, self.pos = [], [], 0

    def add(self, s, cat=None):
        if cat:
            self.spans.append([self.pos, self.pos + len(s), cat])
        self.parts.append(s)
        self.pos += len(s)

    def text(self):
        return "".join(self.parts)


def name(rng, style=None):
    f, l = rng.choice(FIRST), rng.choice(LAST)
    style = style or rng.choice(["fl", "lf", "fil"])
    if style == "lf":
        return f"{l}, {f}"
    if style == "fil":
        return f"{f} {rng.choice('ABCDEFGHJKLMNPRSTW')}. {l}"
    return f"{f} {l}"


def date(rng, y0=2008, y1=2024):
    y, m, d = rng.randint(y0, y1), rng.randint(1, 12), rng.randint(1, 28)
    return rng.choice([f"{m:02d}/{d:02d}/{y}", f"{m}/{d}/{y}", f"{MONTHS[m - 1]} {d}, {y}",
                       f"{y}-{m:02d}-{d:02d}", f"{d} {MONTHS[m - 1][:3]} {y}"])


def phone(rng):
    a, b, c = rng.randint(200, 989), rng.randint(200, 989), rng.randint(0, 9999)
    return rng.choice([f"({a}) {b}-{c:04d}", f"{a}-{b}-{c:04d}", f"{a}.{b}.{c:04d}"])


def mrn(rng):
    return rng.choice([f"{rng.randint(10**7, 10**8 - 1)}",
                       f"{rng.choice('ABEHMR')}{rng.randint(10**6, 10**7 - 1)}",
                       f"{rng.randint(100, 999)}-{rng.randint(10**4, 10**5 - 1)}-{rng.randint(1, 9)}"])


def make_report(row, rng):
    """Return (text, gold spans) for one test report with surrogate identifiers."""
    b = Builder()
    if rng.random() < 0.9:
        b.add("Patient: ")
        b.add(name(rng), "Names")
        b.add("    ")
    if rng.random() < 0.8:
        b.add(rng.choice(["MRN: ", "MRN ", "Medical record number: ", "Med Rec #"]))
        b.add(mrn(rng), "Medical-record numbers")
        b.add("    ")
    if rng.random() < 0.6:
        b.add("DOB: ")
        b.add(date(rng, 1925, 2002), "Dates")
    b.add("\n")
    if rng.random() < 0.8:
        b.add(rng.choice(["Exam date: ", "Date of service: ", "Study date: "]))
        b.add(date(rng), "Dates")
        b.add("    ")
    if rng.random() < 0.5:
        b.add("Accession: ")
        b.add(f"{rng.choice(['ACC', 'RAD', 'XR'])}{rng.randint(10**7, 10**9 - 1)}",
              "Other identifiers")
    b.add("\n")
    if rng.random() < 0.6:
        b.add("Referring physician: Dr. ")
        b.add(name(rng, "fl"), "Names")
        b.add("\n")
    if rng.random() < 0.5:
        city, state = rng.choice(CITIES)
        b.add(rng.choice(HOSPITALS), "Locations")
        b.add(", ")
        b.add(f"{rng.randint(10, 9999)} {rng.choice(STREETS)}", "Locations")
        b.add(", ")
        b.add(f"{city}, {state}", "Locations")
        b.add(" ")
        b.add(f"{rng.randint(46000, 47999)}", "Locations")
        b.add("\n")
    if rng.random() < 0.4:
        b.add("Phone: ")
        b.add(phone(rng), "Phone / fax")
        if rng.random() < 0.5:
            b.add("    Fax: ")
            b.add(phone(rng), "Phone / fax")
        b.add("\n")
    if rng.random() < 0.15:
        f, l = rng.choice(FIRST).lower(), rng.choice(LAST).lower()
        b.add("Contact: ")
        b.add(f"{f}.{l}@{rng.choice(DOMAINS)}", "Other identifiers")
        b.add("\n")
    if rng.random() < 0.1:
        b.add("Device: pacemaker, serial no. ")
        b.add(f"{rng.choice(['PJN', 'RF', 'SN'])}{rng.randint(10**6, 10**8)}", "Other identifiers")
        b.add("\n")
    b.add("INDICATION: ")
    ind = row.indication
    u = rng.random()
    # an OpenI indication that starts with 'XXXX-year-old' gets the surrogate age in that place
    lead = re.match(r"XXXX-year-old\s*", ind)
    if lead:
        ind = ind[lead.end():]
    if u < 0.15:
        b.add(f"{rng.randint(90, 104)}-year-old", "Ages over 89")
        b.add(" " if lead else f" {rng.choice(['male', 'female', 'man', 'woman'])}. ")
    elif u < 0.45 or lead:  # ages up to 89 are not identifiers under Safe Harbor: distractors
        b.add(f"{rng.randint(25, 89)}-year-old")
        b.add(" " if lead else f" {rng.choice(['male', 'female'])}. ")
    b.add(f"{ind}\nFINDINGS: {row.findings}\nIMPRESSION: {row.impression}")
    if rng.random() < 0.4:
        b.add(" Findings were discussed with Dr. ")
        b.add(name(rng, "fl"), "Names")
        b.add(" on ")
        b.add(date(rng), "Dates")
        b.add(".")
    return b.text(), b.spans


# ---- predicted entities -> evaluation category (None = not an identifier type here)
PRED_MAP = {"PERSON": "Names", "DATE_TIME": "Dates", "LOCATION": "Locations",
            "PHONE_NUMBER": "Phone / fax", "MRN": "Medical-record numbers",
            "AGE_OVER_89": "Ages over 89", "ZIP_CODE": "Locations", "NRP": None}
_ONLY_PLACEHOLDER = re.compile(r"^(?:XXXX|Dr\.?|Mr\.?|Mrs\.?|Ms\.?|[\W_])*$")


def category(entity_type):
    return PRED_MAP.get(entity_type, "Other identifiers")


def is_placeholder(text):
    """OpenI 'XXXX' placeholders (with titles or punctuation) are not scored."""
    return bool(_ONLY_PLACEHOLDER.match(text.replace(" ", "")))


def build_analyzer(with_regex):
    from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
    an = AnalyzerEngine()
    if with_regex:
        regex = {
            "MRN": [r"(?i)\b(?:MRN|medical record(?: number| no\.?)?|med rec)\s*[:#]?\s*"
                    r"[A-Z]?\d[\d-]{5,12}\b"],
            "ACCESSION_ID": [r"(?i)\baccession(?: no\.?| number)?\s*[:#]?\s*[A-Z]{0,4}\d{6,12}\b",
                             r"\b(?:ACC|RAD|XR)\d{7,10}\b"],
            "DEVICE_ID": [r"(?i)\b(?:serial(?: no\.?| number)?|S/N)\s*[:#]?\s*[A-Z]{0,4}\d{5,12}\b"],
            "ZIP_CODE": [r"\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b"],
            "AGE_OVER_89": [r"(?i)\b(?:9\d|1[01]\d)\s*-?\s*(?:year|yr)s?\s*-?\s*old\b",
                            r"(?i)\b(?:9\d|1[01]\d)\s*(?:y/?o|yo)\b"],
        }
        for ent, pats in regex.items():
            an.registry.add_recognizer(PatternRecognizer(
                supported_entity=ent,
                patterns=[Pattern(f"{ent}_{i}", p, 0.85) for i, p in enumerate(pats)]))
    return an


def detect(an, text):
    out = []
    for r in an.analyze(text=text, language="en"):
        cat = category(r.entity_type)
        if cat is None or is_placeholder(text[r.start:r.end]):
            continue
        out.append({"start": r.start, "end": r.end, "cat": cat, "type": r.entity_type,
                    "score": float(r.score)})
    return out


def overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def evaluate(reports, preds, thr):
    """Span-level P/R/F1 per category (overlap match), residual identifiers per report."""
    tp_g, sup, tp_p, npred = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
    any_hit, n_gold, resid, misses = 0, 0, [], []
    for rep, pr in zip(reports, preds):
        pr = [p for p in pr if p["score"] >= thr]
        left = 0
        for s, e, c in rep["spans"]:
            sup[c] += 1
            n_gold += 1
            if any(p["cat"] == c and overlaps((s, e), (p["start"], p["end"])) for p in pr):
                tp_g[c] += 1
            if any(overlaps((s, e), (p["start"], p["end"])) for p in pr):
                any_hit += 1
            else:
                left += 1
                misses.append({"report_id": rep["report_id"], "category": c,
                               "text": rep["text"][s:e]})
        for p in pr:
            npred[p["cat"]] += 1
            if any(c == p["cat"] and overlaps((s, e), (p["start"], p["end"]))
                   for s, e, c in rep["spans"]):
                tp_p[p["cat"]] += 1
        resid.append({"report_id": rep["report_id"], "gold": len(rep["spans"]), "residual": left})
    rows = []
    for c in CATS + ["Micro-average"]:
        if c == "Micro-average":
            S, TG = sum(sup.values()), sum(tp_g.values())
            NP, TP = sum(npred[x] for x in CATS), sum(tp_p[x] for x in CATS)
        else:
            S, TG, NP, TP = sup[c], tp_g[c], npred[c], tp_p[c]
        P = TP / NP if NP else float("nan")
        R = TG / S if S else float("nan")
        F = 2 * P * R / (P + R) if NP and S and (P + R) > 0 else float("nan")
        rows.append({"category": c, "support": S, "precision": P, "recall": R, "f1": F})
    return pd.DataFrame(rows), any_hit / max(n_gold, 1), pd.DataFrame(resid), pd.DataFrame(misses)


def phi_conf(an, text, thr):
    """Max score of entities left in the text after redaction at `thr` (0 if none)."""
    left = [p["score"] for p in detect(an, text) if p["score"] < thr]
    return max(left) if left else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split_csv")
    ap.add_argument("--outdir", default="phi")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threshold", type=float, default=0.35,
                    help="recogniser score at or above which a span is redacted")
    ap.add_argument("--mock", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    d = pd.read_csv(a.split_csv, dtype=str, keep_default_na=False)
    test = d[d.split == "test"].reset_index(drop=True)
    rng = random.Random(a.seed)
    reports = []
    for r in test.itertuples(index=False):
        text, spans = make_report(r, rng)
        reports.append({"report_id": r.uid, "text": text, "spans": spans})
    with open(f"{a.outdir}/surrogate_test.jsonl", "w") as f:
        for rep in reports:
            f.write(json.dumps(rep) + "\n")
    print(f"{len(reports)} surrogate test reports, "
          f"{sum(len(r['spans']) for r in reports)} identifiers")

    if a.mock:
        from _mock_analyzer import MockAnalyzer
        analyzers = {"with regex": MockAnalyzer(True), "without regex": MockAnalyzer(False)}
    else:
        analyzers = {"with regex": build_analyzer(True), "without regex": build_analyzer(False)}

    tables, summary = [], []
    for label, an in analyzers.items():
        preds = [detect(an, rep["text"]) for rep in reports]
        tab, any_rec, resid, misses = evaluate(reports, preds, a.threshold)
        tables.append(tab.assign(config=label))
        micro = tab[tab.category == "Micro-average"].iloc[0]
        summary.append(f"{label}: micro precision {micro.precision:.3f}, recall {micro.recall:.3f}, "
                       f"F1 {micro.f1:.3f}; identifiers caught by any recogniser {any_rec:.3f}")
        if label == "with regex":
            resid.to_csv(f"{a.outdir}/phi_residual_test.csv", index=False)
            misses.to_csv(f"{a.outdir}/phi_misses.csv", index=False)
            summary.append(f"  reports with at least one residual identifier: "
                           f"{(resid.residual > 0).sum()} of {len(resid)}; "
                           f"residual identifiers in total: {resid.residual.sum()}")
    pd.concat(tables).to_csv(f"{a.outdir}/phi_table.csv", index=False)

    an = analyzers["with regex"]
    rows = []
    for r in d[d.split.isin(["dev", "test"])].itertuples(index=False):
        text = f"INDICATION: {r.indication}\nFINDINGS: {r.findings}"
        rows.append({"report_id": r.uid, "split": r.split, "phi_conf": phi_conf(an, text, a.threshold)})
    for rep in reports:  # the same test reports with surrogate identifiers (routing in Table 7)
        rows.append({"report_id": rep["report_id"], "split": "test_surrogate",
                     "phi_conf": phi_conf(an, rep["text"], a.threshold)})
    pc = pd.DataFrame(rows)
    pc.to_csv(f"{a.outdir}/phi_conf.csv", index=False)
    for s in ("dev", "test", "test_surrogate"):
        v = pc[pc.split == s].phi_conf
        summary.append(f"PHI_conf on OpenI {s}: {(v < 0.02).mean():.3f} of reports below 0.02 "
                       f"(max {v.max():.2f})")

    summary.insert(0, f"Redaction threshold {a.threshold}; overlap match; XXXX placeholders not scored.")
    open(f"{a.outdir}/phi_summary.txt", "w").write("\n".join(summary) + "\n")
    print("\n".join(summary))
    print(pd.concat(tables).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
