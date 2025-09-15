import os

import torch
from peft import PeftModel, PeftConfig
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, LogitsProcessorList, \
    InfNanRemoveLogitsProcessor

BASE = os.getenv("BASE_MODEL", "google/gemma-3-4b-it")
ADAPTER_DIR = os.getenv("ADAPTER_DIR", "/tmp/pycharm_project_820/out_lora_company_v1")
HF_TOKEN = os.getenv("HUGGING_FACE_ACCESS_TOKEN")

# Load tokenizer from the adapter dir to guarantee exact match
tok = AutoTokenizer.from_pretrained(ADAPTER_DIR, use_fast=True)
if tok.pad_token_id is None: tok.pad_token = tok.eos_token
if tok.chat_template is None:
    tok.chat_template = "<start_of_turn>user\n{{- message -}}<end_of_turn>\n<start_of_turn>model\n"

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)

base = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="auto", token=HF_TOKEN)
cfg = PeftConfig.from_pretrained(ADAPTER_DIR)
assert cfg.base_model_name_or_path in (BASE, cfg.base_model_name_or_path), "Adapter/Base mismatch"

m = PeftModel.from_pretrained(base, ADAPTER_DIR, is_trainable=False)
m.eval()

messages = [{"role": "user", "content": "In two sentences, explain what our Code of Conduct is and why it matters."}]
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tok([text], return_tensors="pt", padding=True).to(m.device)

processors = LogitsProcessorList([InfNanRemoveLogitsProcessor()])
with torch.inference_mode():
    out = m.generate(**inputs, max_new_tokens=128, do_sample=False,
                     logits_processor=processors,
                     eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
print(tok.decode(out[0], skip_special_tokens=True))
