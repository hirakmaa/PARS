#!/usr/bin/env python3
"""LoRA fine-tuning of a decoder-only model on the split, then prediction.

Models (Table 5): qwen3 (cloud model, Qwen3-14B), llama3 (edge model,
Llama-3-8B), mistral, biogpt. Settings follow Table 3 of the paper: LoRA r=16,
alpha=32, dropout 0.05 on all attention and MLP projections; peak learning
rate 2e-4, cosine schedule, 100 warm-up steps; batch 4 x 4 gradient
accumulation (qwen3: 2 x 8, the same effective batch); 3 epochs. Decoding:
top-p 0.9, temperature 0.3, at most 96 new tokens, one run per seed (default
seeds 1, 2, 3). Qwen3 is used in non-thinking mode (enable_thinking=False).

--load-in-4bit trains on 4-bit NF4 base weights (QLoRA). On a T4 (16 GB, no
bf16) use it for mistral, llama3 and qwen3; training then runs in fp16 mixed
precision automatically.

Quick test before a long run: --limit 32 --epochs 1 --seeds 1 trains and
predicts on 32 reports per split in about 10 minutes (use another --outdir).

Long runs: the adapter is saved after every epoch in runs/<name>/. If a
session stops, run the same command with --resume to continue from the last
saved epoch. --predict-only --adapter DIR skips training and only predicts
with a saved adapter.

Output : preds/<name>.csv (test) and preds/<name>_dev.csv (dev, with
         --predict-splits dev test), columns report_id, reference, prediction, run
         runs/<name>/adapter  (final LoRA weights)
         runs/<name>/merged   (with --merge; input for the GGUF conversion)

Example: python train_lora_causal.py openi_split_seed42.csv --model qwen3 --load-in-4bit --predict-splits dev test
Needs  : pip install "transformers>=4.51" peft accelerate bitsandbytes torch pandas
"""
import argparse
import glob
import os

import pandas as pd
import torch
import transformers
from packaging import version
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer,
                          TrainingArguments, set_seed)

PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
# name: (checkpoint, LoRA target modules, per-device batch, gradient accumulation)
DEFAULTS = {
    "qwen3": ("Qwen/Qwen3-14B", PROJ, 2, 8),
    # the runs in the paper used these ungated copies of meta-llama/Meta-Llama-3-8B-Instruct
    # and mistralai/Mistral-7B-Instruct-v0.3
    "llama3": ("NousResearch/Meta-Llama-3-8B-Instruct", PROJ, 4, 4),
    "mistral": ("unsloth/mistral-7b-instruct-v0.3", PROJ, 4, 4),
    "biogpt": ("microsoft/biogpt", ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"], 4, 4),
}
INSTRUCTION = ("Write the impression section of this chest X-ray report. "
               "Reply with the impression only.")

ap = argparse.ArgumentParser()
ap.add_argument("split_csv")
ap.add_argument("--model", required=True, choices=sorted(DEFAULTS))
ap.add_argument("--checkpoint", default=None)
ap.add_argument("--load-in-4bit", action="store_true")
ap.add_argument("--epochs", type=float, default=3)
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
ap.add_argument("--train-seed", type=int, default=42)
ap.add_argument("--batch", type=int, default=None)
ap.add_argument("--grad-accum", type=int, default=None)
ap.add_argument("--max-len", type=int, default=512)
ap.add_argument("--gen-batch", type=int, default=8)
ap.add_argument("--limit", type=int, default=None,
                help="quick test: use only the first N reports of each split")
ap.add_argument("--merge", action="store_true")
ap.add_argument("--resume", action="store_true", help="continue from the last saved epoch")
ap.add_argument("--predict-only", action="store_true", help="no training; needs --adapter")
ap.add_argument("--adapter", default=None, help="saved adapter directory for --predict-only")
ap.add_argument("--outdir", default="preds")
ap.add_argument("--rundir", default="runs")
ap.add_argument("--predict-splits", nargs="+", default=["test"], choices=["dev", "test"],
                help="add 'dev' for the router (Section II-C.3, Table 7)")
a = ap.parse_args()

set_seed(a.train_seed)
ckpt, targets, d_batch, d_accum = DEFAULTS[a.model]
ckpt = a.checkpoint or ckpt
batch, accum = a.batch or d_batch, a.grad_accum or d_accum
run_dir = f"{a.rundir}/{a.model}"
os.makedirs(a.outdir, exist_ok=True)
# bf16 needs an Ampere-or-newer GPU (A100, L4); the T4 falls back to fp16
bf16_ok = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
compute_dtype = torch.bfloat16 if bf16_ok else torch.float16
load_dtype = compute_dtype if (bf16_ok or a.load_in_4bit) else torch.float32
print(f"model {ckpt}; precision: {'bf16' if bf16_ok else 'fp16 mixed'}; "
      f"base weights {'4-bit NF4' if a.load_in_4bit else str(load_dtype)}; batch {batch} x {accum}")

tok = AutoTokenizer.from_pretrained(ckpt)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
use_chat = tok.chat_template is not None


def prompt(row):
    user = f"{INSTRUCTION}\n\nIndication: {row.indication}\nFindings: {row.findings}"
    if use_chat:
        # enable_thinking=False switches Qwen3 to non-thinking mode; other templates ignore it
        return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    return user + "\nImpression:"


def encode(row):
    p = tok(prompt(row), add_special_tokens=not use_chat)["input_ids"]
    lead = "" if use_chat else " "
    t = tok(lead + row.impression.strip() + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids = (p + t)[:a.max_len]
    labels = ([-100] * len(p) + t)[:a.max_len]
    return {"input_ids": ids, "labels": labels}


def collate(b):
    n = max(len(x["input_ids"]) for x in b)
    pad = lambda x, v: x + [v] * (n - len(x))
    return {"input_ids": torch.tensor([pad(x["input_ids"], tok.pad_token_id) for x in b]),
            "labels": torch.tensor([pad(x["labels"], -100) for x in b]),
            "attention_mask": torch.tensor([pad([1] * len(x["input_ids"]), 0) for x in b])}


d = pd.read_csv(a.split_csv, dtype=str, keep_default_na=False)
if a.limit:
    d = d.groupby("split", group_keys=False).head(a.limit)
    print(f"QUICK TEST: {a.limit} reports per split; these predictions are not for the paper")
# transformers 4.56+ renamed torch_dtype to dtype
DTYPE = "dtype" if version.parse(transformers.__version__) >= version.parse("4.56") else "torch_dtype"
print("transformers", transformers.__version__)
qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                          bnb_4bit_use_double_quant=True,
                          bnb_4bit_compute_dtype=compute_dtype) if a.load_in_4bit else None
model = AutoModelForCausalLM.from_pretrained(ckpt, **{DTYPE: load_dtype},
                                             quantization_config=qcfg, device_map="auto")

if a.predict_only:
    if not a.adapter:
        ap.error("--predict-only needs --adapter")
    model = PeftModel.from_pretrained(model, a.adapter)
else:
    train = [encode(r) for r in d[d.split == "train"].itertuples(index=False)]
    dev = [encode(r) for r in d[d.split == "dev"].itertuples(index=False)]
    if a.load_in_4bit:
        model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                             target_modules=targets, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    args = TrainingArguments(output_dir=run_dir, learning_rate=2e-4, lr_scheduler_type="cosine",
                             warmup_steps=100, per_device_train_batch_size=batch,
                             per_device_eval_batch_size=batch, gradient_accumulation_steps=accum,
                             num_train_epochs=a.epochs, bf16=bf16_ok,
                             fp16=torch.cuda.is_available() and not bf16_ok,
                             logging_steps=25, save_strategy="epoch", save_total_limit=1,
                             seed=a.train_seed, report_to="none")
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=dev,
                      data_collator=collate)
    resume = a.resume and bool(glob.glob(f"{run_dir}/checkpoint-*"))
    if a.resume and not resume:
        print("no saved epoch found in", run_dir, "- training from the start")
    trainer.train(resume_from_checkpoint=True if resume else None)
    model.save_pretrained(f"{run_dir}/adapter")
    tok.save_pretrained(f"{run_dir}/adapter")
    print("dev loss:", trainer.evaluate()["eval_loss"])

# ---- prediction, one run per seed; test -> <model>.csv, dev -> <model>_dev.csv
model.eval()
model.config.use_cache = True
tok.padding_side = "left"
for split in a.predict_splits:
    part = d[d.split == split].reset_index(drop=True)
    prompts = [prompt(r) for r in part.itertuples(index=False)]
    rows = []
    for seed in a.seeds:
        set_seed(seed)
        for i in range(0, len(prompts), a.gen_batch):
            enc = tok(prompts[i:i + a.gen_batch], return_tensors="pt", padding=True,
                      add_special_tokens=not use_chat).to(model.device)
            with torch.no_grad():
                out = model.generate(**enc, do_sample=True, temperature=0.3, top_p=0.9,
                                     max_new_tokens=96, pad_token_id=tok.pad_token_id)
            texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for j, t in enumerate(texts):
                t = t.split("</think>")[-1].strip()  # safety: drop an empty think block if echoed
                rows.append({"report_id": part.uid[i + j], "reference": part.impression[i + j],
                             "prediction": t, "run": seed})
        print(f"{split}: seed {seed} done")
    out_csv = f"{a.outdir}/{a.model}{'' if split == 'test' else '_' + split}.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"{a.model} {split}: {len(rows)} predictions ({len(a.seeds)} runs) -> {out_csv}")

# ---- optional: merge the adapter into 16-bit base weights for GGUF conversion.
# Loads the full model in CPU memory (about 16 GB for Llama-3-8B): use a
# high-RAM machine; the free Colab runtime does not have enough memory.
if a.merge:
    del model
    torch.cuda.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(ckpt, **{DTYPE: compute_dtype})
    merged = PeftModel.from_pretrained(base, a.adapter or f"{run_dir}/adapter").merge_and_unload()
    merged.save_pretrained(f"{run_dir}/merged")
    tok.save_pretrained(f"{run_dir}/merged")
    print(f"merged model -> {run_dir}/merged (convert with llama.cpp, see README)")
