"""Thin wrapper around a Hugging Face chat model (optionally + a PEFT LoRA adapter).

Default generator: Qwen/Qwen2.5-1.5B-Instruct (open weights, fits a free T4 in fp16).
Greedy decoding (temperature 0) keeps answers deterministic for evaluation.
"""
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def dtype_kwargs(dtype):
    """transformers v5 renamed `torch_dtype` to `dtype`."""
    major = int(transformers.__version__.split(".")[0])
    return {"dtype": dtype} if major >= 5 else {"torch_dtype": dtype}


def default_dtype():
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8 \
        else torch.float16          # T4 / P100 have no native bf16


class ChatLLM:
    def __init__(self, model_name="Qwen/Qwen2.5-1.5B-Instruct", adapter_path=None, load_in_4bit=False,
                 device_map=None, dtype=None, merge_adapter=True):
        dtype = dtype or default_dtype()
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"                       # left-pad for batched generation
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = dict(dtype_kwargs(dtype))
        if torch.cuda.is_available():
            kw["device_map"] = device_map or {"": 0}
        if load_in_4bit:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kw)
        if adapter_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(adapter_path))
            if merge_adapter and not load_in_4bit:
                self.model = self.model.merge_and_unload()   # W' = W + (alpha/r) * B @ A, no extra latency
        self.model.eval()
        self.name = model_name + (f" + LoRA({Path(adapter_path).name})" if adapter_path else "")

    @property
    def device(self):
        return next(self.model.parameters()).device

    @torch.no_grad()
    def generate(self, conversations, max_new_tokens=256, batch_size=8, temperature=0.0, repetition_penalty=1.05):
        """conversations: list of chat message lists -> list of generated strings."""
        outputs = [None] * len(conversations)
        prompts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in conversations]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))  # similar lengths per batch
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(self.device)
            gen = dict(max_new_tokens=max_new_tokens, repetition_penalty=repetition_penalty,
                       pad_token_id=self.tok.pad_token_id)
            if temperature > 0:
                gen.update(do_sample=True, temperature=temperature, top_p=0.9)
            else:
                gen.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            out = self.model.generate(**enc, **gen)
            for j, i in enumerate(idx):
                outputs[i] = self.tok.decode(out[j, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return outputs
