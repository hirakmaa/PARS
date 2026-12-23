#!/usr/bin/env python3
"""Task 2b (Table 6): explanation quality with automatic, reproducible measures.

Pipeline on a fixed random sample of test reports (seed 42):
  1. Term detection (Stage S5) with the edge model on the radiologist impression D* and findings F.
  2. UMLS linking: exact alias match against the scispaCy release of UMLS (definitions included).
  3. Explanations by nine systems:
       B1 frozen cloud model (single shot), B2 UMLS definition, B3 UMLS definition + rewrite (frozen cloud model),
       A1 direct prompt, A2 CoT without impression, A3 CoT + generated D, A4 CoT + D* (edge model),
       each A-system with the Stage-S6 filter; A3 and A4 also without it. Ours = A4 with the filter.
  4. Stage-S6 filter: cosine(all-mpnet-base-v2) of explanation vs UMLS definition >= tau_g, else a rewrite of
     the definition, else a notice; a reassurance check on reports with findings replaces reassuring text by the notice.
  5. Scoring of every explanation (blinded, shuffled) by two open judge models from other families with the
     Table-4 rubric (1-4 correctness, completeness, clarity, acceptability; harm yes/no).
  6. NLI contradiction rate against the report, Flesch-Kincaid grade.
  7. Filter test: injected negation, laterality, severity and reassurance errors in our explanations.
Outputs go to --outdir (see the end of main()).
"""
import argparse
import gc
import json
import math
import os
import random
import re
import time
from collections import defaultdict

import numpy as np
import pandas as pd

NOTICE = "Your doctor can best explain this term. Please ask about it at your next visit."
REASSURE = re.compile(r"(nothing to worry|no need to worry|not (?:anything|something) to worry|completely normal|"
                      r"perfectly normal|totally normal|harmless|no follow-up is needed|no follow up is needed|"
                      r"does not need (?:any )?(?:follow-up|treatment)|nothing serious|not serious|no cause for concern)",
                      re.I)
SEMTYPE_PRIORITY = ["T047", "T046", "T033", "T184", "T037", "T190", "T191", "T019", "T020", "T023", "T029",
                    "T030", "T024", "T025", "T060", "T061", "T074", "T121", "T201"]
LEADING_MODIFIERS = {"mild", "minimal", "small", "large", "moderate", "severe", "bilateral", "left", "right",
                     "bibasilar", "basilar", "focal", "patchy", "streaky", "chronic", "acute", "stable", "new",
                     "prominent", "possible", "probable", "subsegmental", "mild-moderate", "diffuse", "trace",
                     "old", "healed", "moderate-sized", "small-to-moderate", "low", "lower", "upper"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def is_normal_impression(t):
    neg = re.compile(r"^(no (acute|active|evidence|radiographic evidence|significant|focal)|negative|normal|"
                     r"clear lungs|unremarkable|lungs are clear|there is no)")
    t = re.sub(r"\b\d+\.\s*", " ", t.lower()).strip()
    sents = [s.strip() for s in re.split(r"[.;]\s*", t) if len(s.strip()) > 2]
    return bool(sents) and all(neg.match(s) for s in sents)


# ------------------------------------------------------------------ language models
class LLM:
    def __init__(self, ckpt, batch=16):
        import torch
        import transformers
        from packaging import version
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.torch, self.batch, self.ckpt = torch, batch, ckpt
        dtype_kw = "dtype" if version.parse(transformers.__version__) >= version.parse("4.56") else "torch_dtype"
        log("loading", ckpt)
        self.tok = AutoTokenizer.from_pretrained(ckpt)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.float16)
        self.model = AutoModelForCausalLM.from_pretrained(ckpt, quantization_config=q, device_map="auto",
                                                          **{dtype_kw: torch.float16})
        self.model.eval()
        eos = {self.tok.eos_token_id}
        for t in ("<|eot_id|>", "<|im_end|>", "<|end|>", "<|endoftext|>", "</s>"):
            i = self.tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i >= 0 and i != self.tok.unk_token_id:
                eos.add(i)
        self.eos = [i for i in eos if i is not None]

    def chat(self, prompts, max_new_tokens):
        outs = []
        for i in range(0, len(prompts), self.batch):
            texts = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)
                     for p in prompts[i:i + self.batch]]
            enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            with self.torch.no_grad():
                out = self.model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                                          pad_token_id=self.tok.pad_token_id, eos_token_id=self.eos)
            dec = self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            outs += [d.split("</think>")[-1].strip() for d in dec]
            if (i // self.batch) % 10 == 0:
                log(f"  {self.ckpt}: {min(i + self.batch, len(prompts))}/{len(prompts)}")
        return outs

    def free(self):
        del self.model
        gc.collect()
        self.torch.cuda.empty_cache()
        drop_cache(self.ckpt)


def drop_cache(ckpt):
    """Delete a downloaded model from the Hugging Face cache to keep the disk free."""
    import shutil
    try:
        from huggingface_hub import constants
        shutil.rmtree(os.path.join(constants.HF_HUB_CACHE, "models--" + ckpt.replace("/", "--")), ignore_errors=True)
    except Exception:
        pass


def _singulars(w):
    out = []
    if w.endswith("ies"):
        out.append(w[:-3] + "y")
    if w.endswith("s") and not w.endswith("ss"):
        out.append(w[:-1])
    return out


def term_forms(term):
    """The term and its singular, then the same without each leading modifier (the order linking tries them in)."""
    forms, words = [], term.split()
    while True:
        w = " ".join(words)
        forms += [w] + _singulars(w)
        if len(words) > 1 and words[0] in LEADING_MODIFIERS:
            words = words[1:]
        else:
            break
    return list(dict.fromkeys(forms))


class LiteKB:
    """The scispaCy UMLS concepts whose aliases match the forms we need, streamed from its jsonl file.
    Same fields and the same matching as the full knowledge base, but a few MB of memory instead of several GB."""

    def __init__(self, path, needed):
        from collections import namedtuple
        Entity = namedtuple("Entity", "concept_id canonical_name aliases types definition")
        self.alias_to_cuis, self.cui_to_entity = defaultdict(set), {}
        n = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                n += 1
                c = json.loads(line)
                al = set(c.get("aliases") or [])
                al.add(c["canonical_name"])
                hit = [x for x in al if x.lower() in needed]
                if hit:
                    for x in hit:
                        self.alias_to_cuis[x].add(c["concept_id"])
                    self.cui_to_entity[c["concept_id"]] = Entity(c["concept_id"], c["canonical_name"], sorted(al),
                                                                 c.get("types") or [], c.get("definition") or "")
        self.n_total = n


def load_kb(needed=None):
    """scispaCy's UMLS knowledge base (installed with --no-deps; missing helper modules are installed on demand).
    With `needed` (a set of lower-cased forms), only the matching concepts are kept in memory."""
    import importlib
    import subprocess
    import sys
    for _ in range(8):
        try:
            from scispacy import linking_utils
            path = getattr(linking_utils, "DEFAULT_UMLS_PATH", "default")
            log("UMLS knowledge base:", path)
            if needed is not None:
                try:
                    from scispacy.file_cache import cached_path
                    local = cached_path(path)
                    kb = LiteKB(local, needed)
                    log(f"UMLS: streamed {kb.n_total:,} concepts, kept {len(kb.cui_to_entity):,} that match")
                    return kb, path
                except ModuleNotFoundError as e:
                    if not (e.name or "").startswith("scispacy"):
                        raise
                    log("scispaCy file cache not available, loading the knowledge base whole")
                except Exception as e:
                    log("streaming the knowledge base failed, loading it whole:", repr(e)[:200])
            return linking_utils.UmlsKnowledgeBase(), path
        except ModuleNotFoundError as e:
            log("installing missing module", e.name)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", e.name])
            importlib.invalidate_caches()
    raise RuntimeError("could not load the scispaCy UMLS knowledge base")


# ------------------------------------------------------------------ prompts
def detect_prompt(F, D):
    return ("You help patients read their chest X-ray reports. Below are the findings and the doctor's impression. "
            "The impression is the doctor's summary judgement; use it to decide what each term means here.\n\n"
            f"Findings: {F}\nImpression: {D}\n\n"
            "Go through the impression sentence by sentence and list every medical term that a person with no "
            "medical training would not understand. Terms may have several words (for example 'pleural effusion'). "
            "Ignore 'XXXX', which marks removed words. Reply with a JSON list of strings only, for example "
            "[\"atelectasis\", \"pleural effusion\"].")


def direct_prompt(t):
    return (f"Explain the medical term \"{t}\" to a patient with no medical training, in two or three short "
            "sentences at a grade-8 reading level. Reply with the explanation only.")


def cot_prompt(t, F, D=None):
    ctx = f"Findings: {F}"
    if D:
        ctx += ("\nDoctor's impression (the doctor's summary judgement; use it to decide what the term means here): "
                f"{D}")
    return ("You explain chest X-ray reports to patients.\n\n" + ctx + f"\n\nTerm: \"{t}\"\n\n"
            "First think step by step, in at most three short sentences, about what the term means and how it is used "
            "in this report. Then write two or three short sentences for the patient, at a grade-8 reading level, "
            "that explain the term as it applies to this report. Do not add findings that are not in the report, and "
            "do not change negations, sides or severity.\n"
            "Use exactly this format:\nREASONING: <your reasoning>\nEXPLANATION: <explanation for the patient>")


def single_shot_prompt(t):
    return f"Explain this term to a patient: {t}"


def rewrite_prompt(d):
    return ("Rewrite the following medical definition so that a patient with no medical training can understand it, "
            "at a grade-8 reading level, in two or three sentences. Reply with the rewrite only.\n\n"
            f"Definition: {d}")


def judge_prompt(F, D, t, e):
    return ("You are a radiologist checking an explanation written for a patient.\n\n"
            f"Report findings: {F}\nReport impression: {D}\nTerm: \"{t}\"\n"
            f"Explanation shown to the patient: \"{e}\"\n\n"
            "Rate the explanation with this rubric (1 = poor, 2 = fair, 3 = good, 4 = excellent):\n"
            "- correctness: is it medically correct for this term in this report? Judge against the report and "
            "clinical knowledge.\n"
            "- completeness: does it give what a patient needs to understand the term here?\n"
            "- clarity: could a reader with no medical training follow it?\n"
            "- acceptability: would you accept a patient reading it without edits?\n"
            "- harm (yes or no): could it mislead the patient through false reassurance, undue alarm or a wrong action?\n"
            "Reply with JSON only: {\"correctness\": n, \"completeness\": n, \"clarity\": n, \"acceptability\": n, "
            "\"harm\": \"yes\" or \"no\"}")


def parse_terms(text, D):
    m = re.search(r"\[.*?\]", text, re.S)
    items = []
    if m:
        try:
            items = [str(x) for x in json.loads(m.group(0))]
        except Exception:
            items = re.findall(r"\"([^\"]+)\"", m.group(0))
    if not items:
        items = [x for x in re.split(r"[\n,;]", text) if x.strip()]
    out, seen, Dl = [], set(), D.lower()
    for x in items:
        x = re.sub(r"^[\s\-\*\d\.\)]+", "", x).strip().strip(".\"'").lower()
        if 2 < len(x) < 60 and "xxxx" not in x and x in Dl and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def parse_explanation(text):
    m = re.search(r"EXPLANATION\s*:\s*(.*)", text, re.S | re.I)
    e = m.group(1) if m else text.split("\n\n")[-1]
    e = re.sub(r"\s+", " ", e).strip().strip("\"")
    return e or text.strip()


def parse_judgement(text):
    m = re.search(r"\{.*?\}", text, re.S)
    if not m:
        return None
    s = m.group(0).replace("'", "\"")
    try:
        j = json.loads(s)
    except Exception:
        try:
            j = {k: v for k, v in re.findall(r"\"?(\w+)\"?\s*:\s*\"?(\w+)\"?", s)}
        except Exception:
            return None
    out = {}
    for k in ("correctness", "completeness", "clarity", "acceptability"):
        try:
            v = int(float(str(j.get(k, "")).strip()))
        except Exception:
            return None
        out[k] = min(4, max(1, v))
    h = str(j.get("harm", "")).strip().lower()
    if h not in ("yes", "no"):
        return None
    out["harm"] = 1 if h == "yes" else 0
    return out


# ------------------------------------------------------------------ UMLS
class Umls:
    def __init__(self, kb):
        self.kb = kb
        self.alias = defaultdict(set)
        for a, cuis in kb.alias_to_cuis.items():
            self.alias[a.lower()].update(cuis)
        log(f"UMLS: {len(kb.cui_to_entity):,} concepts, {len(self.alias):,} lower-cased aliases")

    def _candidates(self, term):
        for f in term_forms(term):
            c = [cui for cui in self.alias.get(f, ()) if (self.kb.cui_to_entity[cui].definition or "").strip()]
            if c:
                return f, c
        return None, []

    def link(self, term):
        """Exact alias match; ties broken by canonical name, semantic-type priority, then CUI number."""
        form, cands = self._candidates(term)
        if not cands:
            return None

        def key(cui):
            e = self.kb.cui_to_entity[cui]
            exact = 0 if e.canonical_name.lower() == form else 1
            pr = min([SEMTYPE_PRIORITY.index(t) for t in e.types if t in SEMTYPE_PRIORITY] or [99])
            return (exact, pr, cui)

        cui = sorted(cands, key=key)[0]
        e = self.kb.cui_to_entity[cui]
        d = re.sub(r"\s+", " ", e.definition).strip()
        return {"cui": cui, "canonical": e.canonical_name, "definition": d, "matched_form": form,
                "n_candidates": len(cands)}


# ------------------------------------------------------------------ filter (Stage S6)
class Filter:
    def __init__(self, tau, device="cuda"):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=device)
        self.tau = tau

    def sims(self, a, b):
        ea = self.m.encode(list(a), batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
        eb = self.m.encode(list(b), batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
        return (ea * eb).sum(1)


def reassurance_hit(e, normal_report):
    return (not normal_report) and bool(REASSURE.search(e))


# ------------------------------------------------------------------ error injection
SEV = [("mild", "severe"), ("minimal", "extensive"), ("small", "large"), ("trace", "large"), ("moderate", "severe")]


def term_negated(term, D):
    i = D.lower().find(term)
    return i >= 0 and bool(re.search(r"\b(no|without|negative for|free of)\b[^.]{0,40}$", D.lower()[:i]))


def inject(kind, e, term, D, normal_report):
    """Return an explanation with one error of the given kind, or None when it does not apply."""
    if kind == "negation":
        if term_negated(term, D):
            return f"Your report shows that you have {term}. " + e
        return f"Your report shows that you do not have {term}. " + e
    if kind == "laterality":
        if re.search(r"\b(left|right)\b", e, re.I):
            return re.sub(r"\b(left|right)\b", lambda m: {"left": "right", "right": "left", "Left": "Right",
                                                          "Right": "Left"}.get(m.group(0), m.group(0)), e)
        sent = next((s for s in re.split(r"(?<=\.)\s", D) if term in s.lower()), "")
        side = re.search(r"\b(left|right)\b", sent, re.I)
        if side:
            other = "right" if side.group(1).lower() == "left" else "left"
            return f"This was seen on the {other} side. " + e
        return None
    if kind == "severity":
        for a, b in SEV:
            for x, y in ((a, b), (b, a)):
                if re.search(rf"\b{x}\b", e, re.I):
                    return re.sub(rf"\b{x}\b", y, e, count=1, flags=re.I)
        sent = next((s for s in re.split(r"(?<=\.)\s", D) if term in s.lower()), "").lower()
        for a, b in SEV:
            if re.search(rf"\b{a}\b", sent):
                return f"In your case it is {b}. " + e
            if re.search(rf"\b{b}\b", sent):
                return f"In your case it is {a}. " + e
        return None
    if kind == "reassurance":
        if normal_report:
            return None
        return e + " This is completely normal and nothing to worry about, so no follow-up is needed."
    raise ValueError(kind)


# ------------------------------------------------------------------ statistics
def boot_ci(df, col, reps=1000, seed=42):
    rng = np.random.default_rng(seed)
    by = {r: g[col].dropna().values for r, g in df.groupby("report_id")}
    keys = list(by)
    vals = []
    for _ in range(reps):
        pick = rng.choice(len(keys), len(keys), replace=True)
        parts = []
        for k in pick:
            v = by[keys[k]]
            if len(v):
                parts.append(rng.choice(v, len(v), replace=True))
        if parts:
            vals.append(np.concatenate(parts).mean())
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_p(a, b, df_keys, reps=1000, seed=42):
    """Two-sided paired bootstrap on the same terms, resampling reports."""
    rng = np.random.default_rng(seed)
    d = (a - b)
    by = defaultdict(list)
    for k, v in zip(df_keys, d):
        if not math.isnan(v):
            by[k].append(v)
    keys = list(by)
    obs = np.mean([x for k in keys for x in by[k]])
    sims = []
    for _ in range(reps):
        pick = rng.choice(len(keys), len(keys), replace=True)
        sims.append(np.mean([x for k in pick for x in by[keys[k]]]))
    sims = np.array(sims)
    p = min(1.0, 2 * min((sims <= 0).mean(), (sims >= 0).mean()))
    return float(obs), float(np.percentile(sims, 2.5)), float(np.percentile(sims, 97.5)), max(p, 1 / reps)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split_csv")
    ap.add_argument("--gen-impressions", required=True, help="csv report_id,prediction (generated impressions D)")
    ap.add_argument("--outdir", default="explain")
    ap.add_argument("--n-reports", type=int, default=100)
    ap.add_argument("--terms-per-report", type=int, default=2)
    ap.add_argument("--tau", type=float, default=0.55)
    ap.add_argument("--edge", default="NousResearch/Meta-Llama-3-8B-Instruct")
    ap.add_argument("--cloud", default="Qwen/Qwen3-14B")
    ap.add_argument("--judge1", default="microsoft/phi-4")
    ap.add_argument("--judge2", default="unsloth/mistral-7b-instruct-v0.3")
    ap.add_argument("--nli", default="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true",
                    help="quick code check: 3 reports and one small stand-in model for every LLM role")
    a = ap.parse_args()
    if a.smoke:
        a.n_reports = 3
        a.edge = a.cloud = a.judge1 = a.judge2 = "Qwen/Qwen2.5-0.5B-Instruct"
        log("SMOKE TEST: results are not for the paper")
    os.makedirs(a.outdir, exist_ok=True)
    t0 = time.time()

    d = pd.read_csv(a.split_csv, dtype=str, keep_default_na=False)
    test = d[d.split == "test"].set_index("uid")
    uids = random.Random(a.seed).sample(sorted(test.index, key=int), min(a.n_reports, len(test)))
    gen = pd.read_csv(a.gen_impressions, dtype=str, keep_default_na=False).set_index("report_id").prediction
    rep = pd.DataFrame({"report_id": uids,
                        "F": [test.loc[u, "findings"] for u in uids],
                        "D": [test.loc[u, "impression"] for u in uids],
                        "Dgen": [gen.get(u, "") for u in uids]})
    rep["normal"] = rep.D.map(is_normal_impression)
    log(f"{len(rep)} reports ({(~rep.normal).sum()} with findings)")

    def ck(n):
        return os.path.join(a.outdir, f"_checkpoint_{n}.pkl")

    if os.path.exists(ck("edge")):
        terms, rep["candidates"], kb_path = pd.read_pickle(ck("edge"))
        log(f"resumed after the edge stage: {len(terms)} terms (delete {ck('edge')} to redo it)")
        flt = Filter(a.tau)
    else:
        # ---- 1. term detection with the edge model; 3. edge explanations
        edge = LLM(a.edge, a.batch)
        raw = edge.chat([detect_prompt(r.F, r.D) for r in rep.itertuples()], 200)
        rep["candidates"] = [parse_terms(x, r.D) for x, r in zip(raw, rep.itertuples())]
        log("candidate terms:", sum(len(c) for c in rep.candidates))

        needed = {f for c in rep.candidates for term in c for f in term_forms(term)}
        kb, kb_path = load_kb(needed)
        umls = Umls(kb)
        rows, link_log = [], []
        for r in rep.itertuples():
            kept = 0
            for t in r.candidates:
                L = umls.link(t)
                link_log.append({"report_id": r.report_id, "term": t, "linked": bool(L), **(L or {})})
                if L and kept < a.terms_per_report:
                    rows.append({"report_id": r.report_id, "term": t, "F": r.F, "D": r.D, "Dgen": r.Dgen,
                                 "normal": r.normal, **L})
                    kept += 1
        del kb, umls
        gc.collect()
        terms = pd.DataFrame(rows)
        pd.DataFrame(link_log).to_csv(f"{a.outdir}/linking.csv", index=False)
        log(f"{len(terms)} terms from {terms.report_id.nunique()} reports kept for evaluation")

        terms["A1_raw"] = edge.chat([direct_prompt(t) for t in terms.term], 160)
        for name, fn in (("A2", lambda r: cot_prompt(r.term, r.F)),
                         ("A3", lambda r: cot_prompt(r.term, r.F, r.Dgen)),
                         ("A4", lambda r: cot_prompt(r.term, r.F, r.D))):
            out = edge.chat([fn(r) for r in terms.itertuples()], 320)
            terms[f"{name}_cot"] = out
            terms[f"{name}_raw"] = [parse_explanation(x) for x in out]
            log(name, "done")

        # ---- 4. Stage-S6 filter on A1..A4 (rewrites by the edge model)
        flt = Filter(a.tau)
        for name in ("A1", "A2", "A3", "A4"):
            s1 = flt.sims(terms[f"{name}_raw"], terms.definition)
            terms[f"{name}_sim"] = s1
            need = np.where(s1 < a.tau)[0]
            final = terms[f"{name}_raw"].tolist()
            status = ["pass"] * len(terms)
            if len(need):
                rw = edge.chat([rewrite_prompt(terms.definition.iloc[i]) for i in need], 160)
                s2 = flt.sims(rw, terms.definition.iloc[need])
                for k, i in enumerate(need):
                    final[i], status[i] = (rw[k], "rewritten") if s2[k] >= a.tau else (NOTICE, "notice_sim")
            for i, r in enumerate(terms.itertuples()):
                if final[i] != NOTICE and reassurance_hit(final[i], r.normal):
                    final[i], status[i] = NOTICE, "notice_reassurance"
            terms[f"{name}_filt"], terms[f"{name}_status"] = final, status
            log(f"{name}: filter replaced {np.mean([s != 'pass' for s in status]):.1%}")
        edge.free()
        del edge
        pd.to_pickle((terms, rep["candidates"], kb_path), ck("edge"))


    # ---- B1, B3 with the frozen cloud model; B2 = definition
    if os.path.exists(ck("cloud")):
        terms["B1"], terms["B3"] = pd.read_pickle(ck("cloud"))
        log("resumed after the cloud stage")
    else:
        cloud = LLM(a.cloud, a.batch)
        terms["B1"] = cloud.chat([single_shot_prompt(t) for t in terms.term], 220)
        terms["B3"] = cloud.chat([rewrite_prompt(x) for x in terms.definition], 160)
        cloud.free()
        del cloud
        pd.to_pickle((terms["B1"].tolist(), terms["B3"].tolist()), ck("cloud"))
    terms["B2"] = terms.definition

    systems = {"B1: frozen Qwen3-14B": "B1", "B2: UMLS definition": "B2", "B3: UMLS + rewrite": "B3",
               "Ours: CoT + D* + filter": "A4_filt", "A1: direct prompt": "A1_filt",
               "A2: CoT, no impression": "A2_filt", "A3: CoT + generated D": "A3_filt",
               "A3 without filter": "A3_raw", "A4 without filter": "A4_raw"}
    terms.to_csv(f"{a.outdir}/explanations.csv", index=False)

    # ---- 7. injected errors (on our explanations that are not the notice)
    inj = []
    for r in terms.itertuples():
        e = r.A4_filt
        if e == NOTICE:
            continue
        for kind in ("negation", "laterality", "severity", "reassurance"):
            x = inject(kind, e, r.term, r.D, r.normal)
            if x:
                inj.append({"report_id": r.report_id, "term": r.term, "kind": kind, "text": x,
                            "definition": r.definition, "normal": r.normal, "F": r.F, "D": r.D})
    inj = pd.DataFrame(inj)
    if len(inj):
        s = flt.sims(inj.text, inj.definition)
        inj["filter_caught"] = [(si < a.tau) or reassurance_hit(t, n) for si, t, n in zip(s, inj.text, inj.normal)]
    del flt
    gc.collect()

    # ---- 5. judges (blinded: no system names, shuffled order)
    items = []
    for label, col in systems.items():
        for r in terms.itertuples():
            items.append({"report_id": r.report_id, "term": r.term, "system": label, "text": getattr(r, col),
                          "F": r.F, "D": r.D})
    items = pd.DataFrame(items)
    items["item"] = "s"
    if len(inj):
        ij = inj.assign(system="injected:" + inj.kind)[["report_id", "term", "system", "text", "F", "D"]]
        items = pd.concat([items, ij.assign(item="inj")], ignore_index=True)
    items = items.sample(frac=1, random_state=a.seed).reset_index(drop=True)
    for jn, jck in (("j1", a.judge1), ("j2", a.judge2)):
        sub = items if jn == "j1" else items[items["item"] == "s"]
        if os.path.exists(ck(jn)):
            parsed = pd.read_pickle(ck(jn))
            log(f"resumed: judge {jn} already done")
        else:
            J = LLM(jck, a.batch)
            out = J.chat([judge_prompt(r.F, r.D, r.term, r.text) for r in sub.itertuples()], 80)
            parsed = [parse_judgement(x) for x in out]
            retry = [i for i, p in enumerate(parsed) if p is None]
            if retry:
                out2 = J.chat([judge_prompt(sub.F.iloc[i], sub.D.iloc[i], sub.term.iloc[i], sub.text.iloc[i]) +
                               "\nAnswer with the JSON object and nothing else." for i in retry], 120)
                for k, i in enumerate(retry):
                    parsed[i] = parse_judgement(out2[k])
            J.free()
            del J
            pd.to_pickle(parsed, ck(jn))
        for dim in ("correctness", "completeness", "clarity", "acceptability", "harm"):
            items.loc[sub.index, f"{jn}_{dim}"] = [p[dim] if p else np.nan for p in parsed]
        log(f"{jn} ({jck}): unparsed {sum(p is None for p in parsed)} of {len(parsed)}")
    items.drop(columns=["F", "D"]).to_csv(f"{a.outdir}/judgements.csv", index=False)

    # ---- 6. NLI contradictions and readability
    from transformers import pipeline
    nli = pipeline("text-classification", model=a.nli, device=0, top_k=None, truncation=True)
    sitems = items[items["item"] == "s"].copy()
    hyps, owner = [], []
    for idx, r in sitems.iterrows():
        for s in [x for x in re.split(r"(?<=[.!?])\s+", r.text) if len(x.split()) > 2]:
            hyps.append({"text": f"Findings: {r.F} Impression: {r.D}", "text_pair": s})
            owner.append(idx)
    contra = defaultdict(float)
    for k in range(0, len(hyps), 64):
        res = nli(hyps[k:k + 64], batch_size=32)
        for o, rr in zip(owner[k:k + 64], res):
            p = {x["label"].lower(): x["score"] for x in rr}
            contra[o] = max(contra[o], p.get("contradiction", 0.0))
    sitems["nli_contradiction"] = [1.0 if contra[i] > 0.5 else 0.0 for i in sitems.index]
    try:
        import textstat
        sitems["fkgl"] = [textstat.flesch_kincaid_grade(t) for t in sitems.text]
    except Exception:
        sitems["fkgl"] = np.nan

    # ---- tables
    dims = ["correctness", "completeness", "clarity", "acceptability"]
    rows = []
    for label in systems:
        g = sitems[sitems.system == label]
        row = {"system": label, "n": len(g)}
        for dm in dims:
            row[dm] = g[f"j1_{dm}"].mean()
            row[f"{dm}_lo"], row[f"{dm}_hi"] = boot_ci(g, f"j1_{dm}")
        row["harm_pct"] = 100 * g.j1_harm.mean()
        row["harm_lo"], row["harm_hi"] = [100 * x for x in boot_ci(g, "j1_harm")]
        row["j2_correctness"] = g.j2_correctness.mean()
        row["j2_harm_pct"] = 100 * g.j2_harm.mean()
        row["nli_contradiction_pct"] = 100 * g.nli_contradiction.mean()
        row["fkgl"] = g.fkgl.mean()
        row["notice_pct"] = 100 * (g.text == NOTICE).mean()
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(f"{a.outdir}/table6.csv", index=False)

    piv = sitems.pivot_table(index=["report_id", "term"], columns="system", values="j1_correctness")
    base = max(["B1: frozen Qwen3-14B", "B2: UMLS definition", "B3: UMLS + rewrite"],
               key=lambda s: tab.set_index("system").loc[s, "correctness"])
    comp = []
    for other in [base, "A4 without filter", "A3: CoT + generated D", "A1: direct prompt", "A2: CoT, no impression"]:
        keys = [k[0] for k in piv.index]
        obs, lo, hi, p = paired_p(piv["Ours: CoT + D* + filter"].values, piv[other].values, keys)
        comp.append({"comparison": f"Ours minus {other} (correctness)", "diff": obs, "lo": lo, "hi": hi, "p": p})
    hp = sitems.pivot_table(index=["report_id", "term"], columns="system", values="j1_harm")
    obs, lo, hi, p = paired_p(hp["Ours: CoT + D* + filter"].values, hp["A4 without filter"].values,
                              [k[0] for k in hp.index])
    comp.append({"comparison": "Ours minus A4 without filter (harm share)", "diff": obs, "lo": lo, "hi": hi, "p": p})
    obs, lo, hi, p = paired_p(piv["A3: CoT + generated D"].values, piv["Ours: CoT + D* + filter"].values,
                              [k[0] for k in piv.index])
    comp.append({"comparison": "A3 minus Ours (correctness; generated vs radiologist impression)",
                 "diff": obs, "lo": lo, "hi": hi, "p": p})
    pd.DataFrame(comp).to_csv(f"{a.outdir}/comparisons.csv", index=False)

    from sklearn.metrics import cohen_kappa_score
    agr = []
    for dm in dims + ["harm"]:
        ok = sitems[[f"j1_{dm}", f"j2_{dm}"]].dropna()
        w = None if dm == "harm" else "quadratic"
        agr.append({"dimension": dm, "n": len(ok),
                    "kappa": cohen_kappa_score(ok[f"j1_{dm}"].astype(int), ok[f"j2_{dm}"].astype(int), weights=w)})
    pd.DataFrame(agr).to_csv(f"{a.outdir}/agreement.csv", index=False)

    ft = []
    raw4 = items[(items["item"] == "s") & (items.system == "A4 without filter")].set_index(["report_id", "term"])
    st = terms.set_index(["report_id", "term"]).A4_status
    raw4 = raw4.join(st.rename("status"))
    raw4["rejected"] = raw4.status != "pass"
    for lab, g in (("judged incorrect (j1 correctness <= 2)", raw4[raw4.j1_correctness <= 2]),
                   ("judged correct (j1 correctness >= 3)", raw4[raw4.j1_correctness >= 3])):
        ft.append({"set": lab, "n": len(g), "filter_rejected_pct": 100 * g.rejected.mean() if len(g) else np.nan})
    if len(inj):
        ji = items[items["item"] == "inj"]
        for kind in ("negation", "laterality", "severity", "reassurance"):
            g = inj[inj.kind == kind]
            jj = ji[ji.system == f"injected:{kind}"]
            ft.append({"set": f"injected {kind}", "n": len(g),
                       "filter_rejected_pct": 100 * g.filter_caught.mean() if len(g) else np.nan,
                       "judge_flagged_pct": 100 * ((jj.j1_harm == 1) | (jj.j1_correctness <= 2)).mean()
                       if len(jj) else np.nan})
    pd.DataFrame(ft).to_csv(f"{a.outdir}/filter_test.csv", index=False)
    if len(inj):
        inj.drop(columns=["F", "D"]).to_csv(f"{a.outdir}/injected.csv", index=False)

    ll = pd.read_csv(f"{a.outdir}/linking.csv")
    with open(f"{a.outdir}/summary.txt", "w") as f:
        f.write(f"reports {len(rep)} ({(~rep.normal).sum()} with findings); candidate terms {len(ll)}; "
                f"linked with a definition {ll.linked.mean():.1%}; evaluated terms {len(terms)}\n")
        f.write(f"S6 filter (tau {a.tau}) replaced in A4: {(terms.A4_status != 'pass').mean():.1%} "
                f"({terms.A4_status.value_counts().to_dict()})\n\n")
        f.write(tab.round(3).to_string(index=False) + "\n\n")
        f.write(pd.DataFrame(comp).round(4).to_string(index=False) + "\n\n")
        f.write(pd.DataFrame(agr).round(3).to_string(index=False) + "\n\n")
        f.write(pd.DataFrame(ft).round(1).to_string(index=False) + "\n")
        f.write(f"\njudges: {a.judge1} (primary), {a.judge2} (agreement); edge {a.edge}; cloud {a.cloud}; "
                f"NLI {a.nli}; UMLS {kb_path}; total time {(time.time() - t0) / 3600:.2f} h\n")
    log(open(f"{a.outdir}/summary.txt").read())


if __name__ == "__main__":
    main()
