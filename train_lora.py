import os

import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from trl import SFTTrainer, SFTConfig

BASE_MODEL = os.environ.get("BASE_MODEL", "google/gemma-3-4b-it")
TRAIN_FILE = os.environ.get("TRAIN_FILE", "sft_train.jsonl")
OUT_DIR = os.environ.get("OUT_DIR", "out_lora")
# Start smaller on 8 GiB
MAX_LEN = int(os.environ.get("MAX_LEN", "256"))
HF_TOKEN = os.getenv("HUGGING_FACE_ACCESS_TOKEN") or os.getenv("HF_TOKEN")

if "/" not in BASE_MODEL:
    raise ValueError(f"BASE_MODEL looks wrong: {BASE_MODEL!r}. Use 'google/gemma-3-4b-it'.")

# QLoRA (4-bit)
compute_dtype = (
    torch.bfloat16
    if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8)
    else torch.float16
)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=compute_dtype,
)

# Tokenizer & model
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True, token=HF_TOKEN)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
    token=HF_TOKEN,
    low_cpu_mem_usage=True,
)
# Important for training memory
model.config.use_cache = False
model = prepare_model_for_kbit_training(model)
if hasattr(model, "gradient_checkpointing_enable"):
    model.gradient_checkpointing_enable()

# LoRA config (reduced footprint)
peft_cfg = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)

ds = load_dataset("json", data_files=TRAIN_FILE)["train"]

sft_args = SFTConfig(
    output_dir=OUT_DIR,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=32,
    learning_rate=2e-4,
    num_train_epochs=2,
    logging_steps=10,
    save_steps=200,
    save_total_limit=2,
    lr_scheduler_type="cosine",
    bf16=(compute_dtype == torch.bfloat16),
    fp16=(compute_dtype == torch.float16),
    max_length=MAX_LEN,
    packing=False,
    gradient_checkpointing=True,
    optim="paged_adamw_8bit",
    dataloader_num_workers=0,
)

trainer = SFTTrainer(
    model=model,
    args=sft_args,
    train_dataset=ds,
    peft_config=peft_cfg,
    processing_class=tokenizer,
)

trainer.train()
trainer.model.save_pretrained(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
print(f"Saved LoRA adapter to: {OUT_DIR}")
