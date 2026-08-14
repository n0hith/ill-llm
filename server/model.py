import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-3B-Instruct")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class ModelRunner:
    def __init__(self, model_id: str = MODEL_ID, dtype: torch.dtype = torch.float16):
        self.model_id = model_id
        self.dtype = dtype
        self.tokenizer = None
        self.model = None

    def load(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=self.dtype,
            device_map=DEVICE,
        )
        self.model.eval()

    def generate(self, prompt: str, max_new_tokens: int = 128) -> dict:
        messages = [{"role": "user", "content": prompt}]
        input_ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(DEVICE)
        input_len = input_ids.shape[1]

        start = time.perf_counter()
        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        elapsed = time.perf_counter() - start

        new_tokens = output_ids.shape[1] - input_len
        text = self.tokenizer.decode(
            output_ids[0][input_len:], skip_special_tokens=True
        )
        return {
            "text": text,
            "input_tokens": input_len,
            "output_tokens": new_tokens,
            "latency_s": elapsed,
            "tokens_per_s": new_tokens / elapsed if elapsed > 0 else 0.0,
        }
