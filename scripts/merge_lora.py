#!/usr/bin/env python3
"""Merge a CAMEO LoRA adapter into its exact base checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoProcessor, LlavaForConditionalGeneration


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True, help="Base model/checkpoint used to train the adapter.")
    parser.add_argument("--adapter", required=True, help="Directory containing adapter_config.json.")
    parser.add_argument("--output", required=True, help="Destination for the merged checkpoint.")
    parser.add_argument(
        "--processor",
        default=None,
        help="Optional processor source. Defaults to the adapter when available, otherwise the base model.",
    )
    parser.add_argument("--safe-serialization", action="store_true", help="Save weights as safetensors.")
    return parser.parse_args()


def has_processor_files(path_or_id: str) -> bool:
    path = Path(path_or_id).expanduser()
    if not path.is_dir():
        return False
    names = {p.name for p in path.iterdir()}
    return bool({"processor_config.json", "preprocessor_config.json", "tokenizer_config.json"} & names)


def main() -> None:
    args = parse_args()
    adapter_path = Path(args.adapter).expanduser()
    if not (adapter_path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {adapter_path}")

    output = Path(args.output).expanduser()
    output.mkdir(parents=True, exist_ok=True)

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    print(f"Loading base model: {args.base_model}")
    base = LlavaForConditionalGeneration.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    print(f"Loading adapter: {adapter_path}")
    model = PeftModel.from_pretrained(base, str(adapter_path))
    model = model.merge_and_unload()

    print(f"Saving merged model: {output}")
    model.save_pretrained(output, safe_serialization=args.safe_serialization)

    processor_source = args.processor
    if processor_source is None:
        processor_source = str(adapter_path) if has_processor_files(str(adapter_path)) else args.base_model
    processor = AutoProcessor.from_pretrained(processor_source)
    processor.save_pretrained(output)
    print("Merge complete.")


if __name__ == "__main__":
    main()

