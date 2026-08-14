#!/usr/bin/env python3
"""Generate one evidence-bounded report from one or more ultrasound views."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, LlavaForConditionalGeneration


DEFAULT_PROMPT = "Generate a concise ultrasound report using only visible evidence."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Merged CAMEO checkpoint or compatible Hugging Face model ID.")
    parser.add_argument("--images", nargs="+", required=True, help="One or more ultrasound image paths.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_paths = [Path(value).expanduser() for value in args.images]
    missing = [str(path) for path in image_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Image files not found: {missing}")

    images = [Image.open(path).convert("RGB") for path in image_paths]
    processor = AutoProcessor.from_pretrained(args.model)

    if args.device.startswith("cuda"):
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32

    model = LlavaForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(args.device)
    model.eval()

    content = [{"type": "image"} for _ in images]
    content.append({"type": "text", "text": args.prompt})
    messages = [{"role": "user", "content": content}]
    text = processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = processor(images=images, text=text, return_tensors="pt")
    inputs = {name: value.to(args.device) for name, value in inputs.items()}
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype=dtype)

    do_sample = args.temperature > 0
    generation_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": do_sample,
        "use_cache": True,
    }
    if do_sample:
        generation_kwargs["temperature"] = args.temperature

    with torch.inference_mode():
        generated = model.generate(**inputs, **generation_kwargs)

    prompt_tokens = inputs["input_ids"].shape[1]
    continuation = generated[:, prompt_tokens:]
    report = processor.batch_decode(continuation, skip_special_tokens=True)[0].strip()
    print(report)


if __name__ == "__main__":
    main()

