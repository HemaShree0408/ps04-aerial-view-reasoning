"""Local vision-language model (default Qwen/Qwen3.5-4B) with the same call() contract as vlm.call().

Select it with VLM_BACKEND=qwen_local. Needs a GPU in practice (~9 GB in 16-bit; a Colab T4 is enough).
Thinking mode is switched off and decoding is greedy, so answers are short and repeatable.
"""
import json
import re
import threading

import torch
from PIL import Image

from . import config

_lock = threading.Lock()
_model = _proc = None
IMAGE_SIDE = 768     # same downscaling as the Nemotron path


def load():
    global _model, _proc
    with _lock:
        if _model is None:
            from transformers import AutoModelForImageTextToText, AutoProcessor
            cuda = torch.cuda.is_available()
            dtype = (torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16) if cuda else torch.float32
            _proc = AutoProcessor.from_pretrained(config.LOCAL_VLM_MODEL)
            _model = AutoModelForImageTextToText.from_pretrained(
                config.LOCAL_VLM_MODEL, dtype=dtype, device_map="auto" if cuda else None).eval()
    return _model, _proc


def _img(p):
    im = p.convert("RGB") if isinstance(p, Image.Image) else Image.open(p).convert("RGB")
    im.thumbnail((IMAGE_SIDE, IMAGE_SIDE))
    return im


@torch.no_grad()
def generate(system, user_text, images=(), max_tokens=300):
    model, proc = load()
    content = [{"type": "image", "image": _img(p)} for p in images] + [{"type": "text", "text": user_text}]
    messages = [{"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": content}]
    inputs = proc.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True,
                                      return_tensors="pt", enable_thinking=False).to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
    return proc.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def call(system, user_text, images=(), max_tokens=300):
    """-> parsed JSON dict, like vlm.call(). Raises ValueError when the reply has no valid JSON."""
    text = generate(system, user_text, images, max_tokens)
    text = text.split("</think>")[-1]
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON in reply: {text[:200]!r}")
    return json.loads(m.group(0))
