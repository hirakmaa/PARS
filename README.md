# PARS: Privacy-Aware Radiology Simplification

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25667491.svg)](https://doi.org/10.5281/zenodo.25667491)

Edge–cloud simplification of radiology reports for patients.

Code, prediction files and result tables for the paper

> H. Mazumdar and S. K. Singh, "Privacy-Aware Edge–Cloud Simplification of Radiology Reports for Patients Using
> Fine-Tuned Language Models," *IEEE Open Journal of the Computer Society*, under review, 2026.

**Authors.** Hirak Mazumdar, Department of Computer Engineering–AI & BigData. Director of HIRAK Lab
(hirakm.tech.ece@gmail.com); Sunil Kumar Singh, Manipal Institute of Technology Bengaluru, Manipal
Academy of Higher Education, Bengaluru, India (sunil.singh@manipal.edu).

The pipeline de-identifies a chest X-ray report on an on-premise gateway, routes it to an on-premise (edge) or
institution-controlled (cloud) language model, generates the impression, detects complex terms and explains
them for patients. Every number in the paper can be recomputed from this repository and the public OpenI reports.

## Contents

| Path | What it is |
|---|---|
| `scripts/` | all code: split, baselines, fine-tuning, scoring, router, de-identification, explanation evaluation, figures |
| `notebooks/` | Kaggle and Google Colab notebooks that clone this repository and run each experiment |
| `data/` | report IDs of the split (`split_ids_seed42.csv`) and the generated impressions used in Table 6; no report text |
| `results/task1_predictions/` | impressions predicted by every Task-1 model for the 300 test reports (and dev reports for the router) |
| `results/task1_rouge/` | ROUGE with 95% bootstrap CIs, per-report scores and paired tests (Table 5, Section III-A) |
| `results/table6/` | judge, NLI and injected-error results (Table 6) and the CUI linking log |
| `results/table7/` | deployment profiles and router details (Table 7) |
| `results/table8/` | de-identification by category, PHI_conf and residual identifiers (Table 8) |
| `figures/` | Fig. 4 and a ROUGE-L forest plot, produced by `scripts/make_figures.py` |
| `requirements/` | pinned package lists for each part (see *Software versions*) |
| `docs/PARS_Supplement.pdf` | supplementary material of the paper (S1–S6): prompts, rubric, detailed results with CIs, error lists, run settings, router calibration |

The LoRA adapters of the two fine-tuned models (Qwen3-14B cloud model, 240 MB; Llama-3-8B edge model, 158 MB) are
attached to the GitHub release **v1.0** of this repository, because they exceed the GitHub file-size limit.

## Quick check without a GPU (Table 5, Fig. 4, Table 7)

```bash
pip install -r requirements/requirements-cpu.txt
python scripts/prepare_split.py indiana_reports.csv --out data/openi_split_seed42.csv   # see data/README.md
P=results/task1_predictions
python scripts/rouge_bootstrap_ci.py --split data/openi_split_seed42.csv --outdir out/task1 \
  --model "TF-IDF retrieval=$P/retrieval.csv" --model "Bert2Bert=$P/bert2bert.csv" \
  --model "Mistral-7B=$P/mistral.csv" --model "Qwen3-14B=$P/qwen3.csv" --model "Llama-3-8B=$P/llama3.csv" \
  --compare "Qwen3-14B" "Llama-3-8B" --compare "Llama-3-8B" "TF-IDF retrieval"
python scripts/make_figures.py --split data/openi_split_seed42.csv --rouge out/task1 --out out/figures
```

`notebooks/kaggle_cpu_baselines_and_scoring.ipynb` runs the same steps for all twelve Task-1 models, the reference
baselines and the router (Table 7) on a free Kaggle CPU session.

## Full reproduction

| Result | Notebook | Hardware used | Time |
|---|---|---|---|
| Table 5: encoder–decoder baselines (BART, T5, Pegasus, Bert2Bert, ClinicalBERT) | `notebooks/kaggle_task1_training.ipynb` | Kaggle, 1 × T4 16 GB | 10–60 min each |
| Table 5: BioGPT, Mistral-7B, Llama-3-8B (edge) with LoRA / QLoRA | same notebook, `MODEL = biogpt / mistral / llama3` | Kaggle, 1 × T4 | 1 h; 3–4 h; 3–4 h |
| Table 5: Qwen3-14B (cloud) with QLoRA | same notebook, `MODEL = qwen3` | Kaggle, 2 × T4 | 6–8 h |
| Table 5, Fig. 4, Table 7 | `notebooks/kaggle_cpu_baselines_and_scoring.ipynb` | CPU | a few minutes |
| Table 6 (explanations) | `notebooks/colab_table6_explanations.ipynb` | Google Colab, 1 × T4 | 2.3 h |
| Table 8 (de-identification) and PHI_conf for Table 7 | `notebooks/colab_table8_deidentification.ipynb` | Colab CPU | 20–40 min |

Command-line equivalents:

```bash
# Task 1 (Table 5)
python scripts/cpu_baselines.py data/openi_split_seed42.csv --outdir preds                 # majority, TF-IDF retrieval, LexRank
python scripts/train_seq2seq.py data/openi_split_seed42.csv --model bart                   # also t5, pegasus, bert2bert, clinicalbert
python scripts/train_lora_causal.py data/openi_split_seed42.csv --model biogpt
python scripts/train_lora_causal.py data/openi_split_seed42.csv --model mistral --load-in-4bit
python scripts/train_lora_causal.py data/openi_split_seed42.csv --model llama3 --load-in-4bit --predict-splits dev test
python scripts/train_lora_causal.py data/openi_split_seed42.csv --model qwen3 --load-in-4bit --predict-splits dev test

# Table 8 and PHI_conf
python -m spacy download en_core_web_lg
python scripts/deid_eval.py data/openi_split_seed42.csv --outdir phi

# Table 7 (needs the dev and test ROUGE of the cloud and edge models)
python scripts/rouge_bootstrap_ci.py --split data/openi_split_seed42.csv --outdir out/dev \
  --model "Qwen3-14B=preds/qwen3_dev.csv" --model "Llama-3-8B=preds/llama3_dev.csv"
python scripts/router_eval.py --split data/openi_split_seed42.csv --raw indiana_reports.csv \
  --dev-cloud out/dev/rouge_per_report.csv --test-scores out/task1/rouge_per_report.csv \
  --phi-conf phi/phi_conf.csv --phi-resid phi/phi_residual_test.csv --outdir out/table7

# Table 6
python scripts/explain_eval.py data/openi_split_seed42.csv --gen-impressions data/gen_impressions_qwen3.csv --outdir explain --batch 8
```

Settings (Table 3 of the paper): LoRA r = 16, α = 32, dropout 0.05 on the q, k, v, o, gate, up and down projections;
4-bit NF4 base weights; peak learning rate 2 × 10⁻⁴, cosine schedule, 100 warm-up steps, 3 epochs; decoding with
top-p 0.9, temperature 0.3, at most 96 new tokens and seeds 1–3 (the mean over the three runs is reported).
Encoder–decoders: 10 epochs, learning rate 5 × 10⁻⁵, beam 4. All bootstrap intervals use 1,000 resamples (seed 42).

## Main results (300 test reports)

| | Result |
|---|---|
| Task 1, ROUGE-1 / ROUGE-L | Qwen3-14B 0.654 / 0.635; Llama-3-8B 0.646 / 0.629; Mistral-7B 0.648 / 0.633; TF-IDF retrieval 0.574 / 0.567 |
| Cloud vs edge | ROUGE-1 difference +0.009 (95% CI −0.012 to +0.032), p = 0.46 |
| Table 6, correctness (1–4) | CoT with the radiologist's impression (edge) 3.80; frozen Qwen3-14B 3.78; with the cosine filter 2.95 |
| Table 7, hybrid router | 8.0% of reports sent to the cloud; ROUGE-L 0.637; 22 surrogate identifiers reach the cloud |
| Table 8, de-identification | micro recall 0.887, precision 0.859 (2,434 surrogate identifiers) |

## Models

| Role | Hugging Face repository | Licence | Reference |
|---|---|---|---|
| Cloud model (Tier 3) | `Qwen/Qwen3-14B` (non-thinking mode) | Apache 2.0 | Qwen Team, "Qwen3 technical report," arXiv:2505.09388, 2025 |
| Edge model (Tier 2) | `NousResearch/Meta-Llama-3-8B-Instruct` (ungated copy of `meta-llama/Meta-Llama-3-8B-Instruct`) | Llama 3 Community License | A. Grattafiori et al., "The Llama 3 herd of models," arXiv:2407.21783, 2024 |
| Baseline / judge 2 | `unsloth/mistral-7b-instruct-v0.3` (copy of `mistralai/Mistral-7B-Instruct-v0.3`) | Apache 2.0 | A. Q. Jiang et al., "Mistral 7B," arXiv:2310.06825, 2023 |
| Judge 1 (Table 6) | `microsoft/phi-4` | MIT | M. Abdin et al., "Phi-4 technical report," arXiv:2412.08905, 2024 |
| NLI check (Table 6) | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | MIT | P. He et al., DeBERTaV3, ICLR 2023; M. Laurer et al., *Political Analysis*, 2024 |
| Filter encoder (Stage S6) | `sentence-transformers/all-mpnet-base-v2` | Apache 2.0 | N. Reimers and I. Gurevych, EMNLP-IJCNLP 2019 |
| Baseline | `facebook/bart-base` | Apache 2.0 | M. Lewis et al., ACL 2020 |
| Baseline | `t5-base` | Apache 2.0 | C. Raffel et al., *JMLR*, 2020 |
| Baseline | `google/pegasus-large` | Apache 2.0 | J. Zhang et al., ICML 2020 |
| Baseline (Bert2Bert) | `bert-base-uncased`, warm-started encoder–decoder | Apache 2.0 | S. Rothe et al., *TACL*, 2020 |
| Baseline | `emilyalsentzer/Bio_ClinicalBERT` | MIT | E. Alsentzer et al., ClinicalNLP 2019 |
| Baseline | `microsoft/biogpt` | MIT | R. Luo et al., *Brief. Bioinform.*, 2022 |
| Smoke tests only | `Qwen/Qwen2.5-0.5B-Instruct` | Apache 2.0 | — |

Other resources: the OpenI Indiana University chest X-ray collection (D. Demner-Fushman et al., *JAMIA*, 2016) via the
Kaggle release `raddar/chest-xrays-indiana-university`; the scispaCy UMLS knowledge base `umls_2022_ab_cat0129.jsonl`
(UMLS 2022AB; M. Neumann et al., BioNLP 2019; O. Bodenreider, *Nucleic Acids Res.*, 2004). Use of UMLS content is
subject to the UMLS Metathesaurus licence; UMLS definitions are therefore not included in `results/table6/`.

## Software versions

The versions below are those recorded for each run. "Image" means the version preinstalled in the Kaggle or Colab
image on the run date, which the run did not log.

| Part | Platform | Versions |
|---|---|---|
| Task 1 fine-tuning (Table 5) | Kaggle, NVIDIA T4, Python 3.13, December 2026 | transformers 5.20.2 and peft 0.21.2 (logged); torch, accelerate and bitsandbytes from the image (not logged) |
| Table 6 | Google Colab, NVIDIA T4, Python 3.13.18, 23 December 2026 | torch 2.14.1 (image), transformers 5.27.1, tokenizers 0.23.3, accelerate 1.16.0, bitsandbytes 0.51.0, sentence-transformers 6.3.0, textstat 0.7.13, sentencepiece 0.2.3, scispacy 0.5.5 |
| Table 8 | Google Colab, CPU, Python 3.13.18, 23 December 2026 | presidio-analyzer 2.2.366, spacy 3.8.21, en_core_web_lg 3.8.0 |
| Scoring, reference baselines, router, figures | Linux, CPU, Python 3.13.18 | numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, scipy 1.18.1, matplotlib 3.11.2 |

ROUGE is computed by `scripts/rouge_bootstrap_ci.py`, which reimplements the scoring of the `rouge-score` package
(lower-casing, alphanumeric tokens, no stemming); `--check` compares both when `rouge-score` is installed.

Library references: PyTorch (Paszke et al., NeurIPS 2019); Transformers (Wolf et al., EMNLP Demos 2020); PEFT
(Mangrulkar et al., 2022, https://github.com/huggingface/peft); Accelerate (Gugger et al., 2022,
https://github.com/huggingface/accelerate); bitsandbytes (https://github.com/bitsandbytes-foundation/bitsandbytes)
with QLoRA (Dettmers et al., NeurIPS 2023); sentence-transformers (Reimers and Gurevych, 2019); scispaCy
(Neumann et al., 2019); Presidio (https://github.com/microsoft/presidio); spaCy (Honnibal et al., 2020,
doi:10.5281/zenodo.1212303); textstat (https://github.com/textstat/textstat); scikit-learn (Pedregosa et al., JMLR 2011);
ROUGE (Lin, 2004); LexRank (Erkan and Radev, JAIR 2004).

## Licence and citation

Code: MIT licence (`LICENSE`). Model weights and the adapters follow the licences of their base models (the Llama-3-8B
adapter is distributed under the Llama 3 Community License). Please cite the paper (see `CITATION.cff`). The code and results of release v1.1 are archived on Zenodo: H. Mazumdar and S. K. Singh,
"PARS: Privacy-Aware Radiology Simplification (code, predictions and results)," v1.1, Zenodo, 2026,
doi: [10.5281/zenodo.25667491](https://doi.org/10.5281/zenodo.25667491).
