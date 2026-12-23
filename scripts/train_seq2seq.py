#!/usr/bin/env python3
"""Fine-tune an encoder-decoder baseline on the split and write predictions.

Models (Table 5): bart, t5, pegasus, bert2bert, clinicalbert (Bio_ClinicalBERT
used as both encoder and decoder). Checkpoints can be changed with --checkpoint;
whatever is used must be named in the paper.

Input  : openi_split_seed42.csv from prepare_split.py
Output : preds/<name>.csv  (report_id, reference, prediction) for
         rouge_bootstrap_ci.py, plus the fine-tuned model in runs/<name>/

Example: python train_seq2seq.py openi_split_seed42.csv --model bart
Needs  : pip install "transformers>=4.40" datasets accelerate sentencepiece torch pandas
"""
import argparse
import inspect
import os
import sys

import pandas as pd
import torch
from datasets import Dataset
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          EncoderDecoderModel, Seq2SeqTrainer, Seq2SeqTrainingArguments,
                          set_seed)

DEFAULTS = {
    "bart": "facebook/bart-base",
    "t5": "t5-base",
    "pegasus": "google/pegasus-large",
    "bert2bert": "bert-base-uncased",
    "clinicalbert": "emilyalsentzer/Bio_ClinicalBERT",
}

ap = argparse.ArgumentParser()
ap.add_argument("split_csv")
ap.add_argument("--model", required=True, choices=sorted(DEFAULTS))
ap.add_argument("--checkpoint", default=None)
ap.add_argument("--epochs", type=float, default=10)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--max-src", type=int, default=256)
ap.add_argument("--max-tgt", type=int, default=96)
ap.add_argument("--beams", type=int, default=4)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--outdir", default="preds")
ap.add_argument("--rundir", default="runs")
a = ap.parse_args()

set_seed(a.seed)
ckpt = a.checkpoint or DEFAULTS[a.model]
name = a.model
os.makedirs(a.outdir, exist_ok=True)
run_dir = f"{a.rundir}/{name}"

d = pd.read_csv(a.split_csv, dtype=str, keep_default_na=False)
prefix = "summarize: " if a.model == "t5" else ""
d["src"] = prefix + "indication: " + d.indication + " findings: " + d.findings

try:
    tok = AutoTokenizer.from_pretrained(ckpt)
except Exception as e:
    import google.protobuf
    sys.exit(f"Could not load the tokenizer of {ckpt} ({e.__class__.__name__}). "
             f"protobuf here is {google.protobuf.__version__}; Pegasus and T5 need protobuf >= 7.36.1 "
             "with the new transformers. In Colab run:  !pip install -q -U \"protobuf>=7.36.1\"  "
             "and then this cell again (Colab forgets installed packages in every new session).")
if a.model in ("bert2bert", "clinicalbert"):
    model = EncoderDecoderModel.from_encoder_decoder_pretrained(ckpt, ckpt)
    model.config.decoder_start_token_id = tok.cls_token_id
    model.config.eos_token_id = tok.sep_token_id
    model.config.pad_token_id = tok.pad_token_id
    model.config.vocab_size = model.config.encoder.vocab_size
    model.generation_config.decoder_start_token_id = tok.cls_token_id
    model.generation_config.eos_token_id = tok.sep_token_id
    model.generation_config.pad_token_id = tok.pad_token_id
else:
    model = AutoModelForSeq2SeqLM.from_pretrained(ckpt)


def encode(batch):
    enc = tok(batch["src"], max_length=a.max_src, truncation=True)
    enc["labels"] = tok(text_target=batch["impression"], max_length=a.max_tgt,
                        truncation=True)["input_ids"]
    return enc


cols = ["src", "impression"]
ds = {s: Dataset.from_pandas(d[d.split == s][cols].reset_index(drop=True)).map(
    encode, batched=True, remove_columns=cols) for s in ("train", "dev")}

bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
fp16 = torch.cuda.is_available() and not bf16 and a.model != "pegasus"
kw = dict(output_dir=run_dir, learning_rate=a.lr, per_device_train_batch_size=a.batch,
          per_device_eval_batch_size=a.batch, num_train_epochs=a.epochs, weight_decay=0.01,
          save_strategy="epoch", load_best_model_at_end=True,
          metric_for_best_model="eval_loss", save_total_limit=1, logging_steps=50,
          seed=a.seed, bf16=bf16, fp16=fp16, report_to="none")
sig = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
kw["eval_strategy" if "eval_strategy" in sig else "evaluation_strategy"] = "epoch"
args = Seq2SeqTrainingArguments(**kw)

trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=ds["train"],
                         eval_dataset=ds["dev"],
                         data_collator=DataCollatorForSeq2Seq(tok, model=model))
trainer.train()
trainer.save_model(run_dir)

test = d[d.split == "test"].reset_index(drop=True)
model = trainer.model.eval()
device = next(model.parameters()).device
preds = []
for i in range(0, len(test), a.batch):
    enc = tok(test.src[i:i + a.batch].tolist(), max_length=a.max_src, truncation=True,
              padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**enc, num_beams=a.beams, max_new_tokens=a.max_tgt)
    preds += [p.strip() for p in tok.batch_decode(out, skip_special_tokens=True)]

pd.DataFrame({"report_id": test.uid, "reference": test.impression,
              "prediction": preds}).to_csv(f"{a.outdir}/{name}.csv", index=False)
print(f"{name} ({ckpt}): {len(preds)} predictions -> {a.outdir}/{name}.csv")
