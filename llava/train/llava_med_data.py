#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import copy
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image
from torch.utils.data import Dataset

IGNORE_INDEX = -100


def _read_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    if p.suffix.lower() == ".jsonl":
        records: List[Dict[str, Any]] = []
        with p.open("r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at {path}:{line_idx}") from exc
        return records

    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if "data" in data and isinstance(data["data"], list):
            return data["data"]
        raise ValueError(f"JSON root must be a list or contain a 'data' list: {path}")
    raise ValueError(f"Unsupported JSON structure: {path}")


@dataclass
class SourceConfig:
    name: str
    data_path: str
    image_root: str
    sample_ratio: float = 1.0
    max_samples: Optional[int] = None
    shuffle: bool = True
    split: Optional[str] = None
    seed_offset: int = 0


def load_source_configs(
    data_config: Optional[str] = None,
    train_data: Optional[str] = None,
    image_root: str = "",
    pbv_image_root: str = "",
    default_image_root: str = "",
) -> List[SourceConfig]:
    if data_config:
        raw = _read_json_or_jsonl(data_config)
        configs: List[SourceConfig] = []
        for idx, item in enumerate(raw):
            source_image_root = item.get("image_root") or image_root or pbv_image_root or default_image_root or ""
            configs.append(
                SourceConfig(
                    name=item.get("name", f"source_{idx}"),
                    data_path=item["data_path"],
                    image_root=source_image_root,
                    sample_ratio=float(item.get("sample_ratio", 1.0)),
                    max_samples=item.get("max_samples"),
                    shuffle=bool(item.get("shuffle", True)),
                    split=item.get("split"),
                    seed_offset=int(item.get("seed_offset", idx)),
                )
            )
        return configs

    if train_data:
        root = image_root or pbv_image_root or default_image_root or ""
        return [SourceConfig(name="train", data_path=train_data, image_root=root)]

    raise ValueError("You must provide either --data_config or --train_data.")


def _normalize_relative_image_paths(sample: Dict[str, Any]) -> List[str]:
    if isinstance(sample.get("image"), str) and sample["image"].strip():
        return [sample["image"]]

    if isinstance(sample.get("images"), list):
        values = [str(x) for x in sample["images"] if str(x).strip()]
        if values:
            return values

    if isinstance(sample.get("image"), list):
        values = [str(x) for x in sample["image"] if str(x).strip()]
        if values:
            return values

    raise ValueError("Sample has no usable 'image' or 'images' field.")


def _join_image_path(image_root: str, image_path: str) -> str:
    p = Path(image_path)
    if p.is_absolute():
        return str(p)
    return str(Path(image_root) / image_path)


def _sample_records(
    records: List[Dict[str, Any]],
    *,
    ratio: float,
    max_samples: Optional[int],
    shuffle: bool,
    seed: int,
) -> List[Dict[str, Any]]:
    items = list(records)
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(items)

    if ratio < 1.0:
        keep = max(1, int(len(items) * ratio)) if items else 0
        items = items[:keep]

    if max_samples is not None:
        items = items[: int(max_samples)]

    return items


def load_mixed_samples(source_configs: Sequence[SourceConfig], seed: int = 42) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []

    for src_idx, src in enumerate(source_configs):
        records = _read_json_or_jsonl(src.data_path)

        if src.split is not None:
            records = [x for x in records if x.get("split") == src.split]

        records = _sample_records(
            records,
            ratio=src.sample_ratio,
            max_samples=src.max_samples,
            shuffle=src.shuffle,
            seed=seed + src.seed_offset + src_idx,
        )

        for rec_idx, item in enumerate(records):
            norm = copy.deepcopy(item)
            rel_paths = _normalize_relative_image_paths(norm)
            abs_paths = [_join_image_path(src.image_root, p) for p in rel_paths]
            norm["_image_paths"] = abs_paths
            norm["_source_name"] = src.name
            norm["_source_index"] = src_idx
            norm["_record_index"] = rec_idx
            merged.append(norm)

    random.Random(seed).shuffle(merged)
    return merged


def summarize_sources(samples: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for sample in samples:
        name = sample.get("_source_name", "unknown")
        out[name] = out.get(name, 0) + 1
    return out


def open_single_or_multi_image(
    image_paths: Sequence[str],
    *,
    single_image_strategy: str = "stitch",
    stitch_mode: str = "horizontal",
    pad: int = 8,
    background: Tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    if not image_paths:
        raise ValueError("image_paths is empty")

    images = [Image.open(p).convert("RGB") for p in image_paths]
    if len(images) == 1:
        return images[0]

    if single_image_strategy == "first":
        return images[0]

    if single_image_strategy != "stitch":
        raise ValueError(f"Unsupported single_image_strategy: {single_image_strategy}")

    if stitch_mode == "horizontal":
        total_w = sum(im.width for im in images) + pad * (len(images) - 1)
        max_h = max(im.height for im in images)
        canvas = Image.new("RGB", (total_w, max_h), background)
        x = 0
        for im in images:
            y = (max_h - im.height) // 2
            canvas.paste(im, (x, y))
            x += im.width + pad
        return canvas

    if stitch_mode == "vertical":
        max_w = max(im.width for im in images)
        total_h = sum(im.height for im in images) + pad * (len(images) - 1)
        canvas = Image.new("RGB", (max_w, total_h), background)
        y = 0
        for im in images:
            x = (max_w - im.width) // 2
            canvas.paste(im, (x, y))
            y += im.height + pad
        return canvas

    if stitch_mode == "grid":
        cols = math.ceil(math.sqrt(len(images)))
        rows = math.ceil(len(images) / cols)
        cell_w = max(im.width for im in images)
        cell_h = max(im.height for im in images)
        canvas_w = cols * cell_w + pad * (cols - 1)
        canvas_h = rows * cell_h + pad * (rows - 1)
        canvas = Image.new("RGB", (canvas_w, canvas_h), background)
        for idx, im in enumerate(images):
            r = idx // cols
            c = idx % cols
            x = c * (cell_w + pad) + (cell_w - im.width) // 2
            y = r * (cell_h + pad) + (cell_h - im.height) // 2
            canvas.paste(im, (x, y))
        return canvas

    raise ValueError(f"Unsupported stitch_mode: {stitch_mode}")


def ensure_tokenizer_chat_template(tokenizer: Any, model_name_or_path: str, chat_template_path: Optional[str] = None) -> None:
    if getattr(tokenizer, "chat_template", None):
        return

    if chat_template_path:
        with open(chat_template_path, "r", encoding="utf-8") as f:
            tokenizer.chat_template = f.read()
        return

    tokenizer.chat_template = (
        "{% for message in messages %}"
        "{% if message['role'] == 'system' %}{{ message['content'][0]['text'] + '\\n' }}{% endif %}"
        "{% if message['role'] == 'user' %}[INST] "
        "{% for item in message['content'] %}"
        "{% if item['type'] == 'image' %}<image>\\n{% elif item['type'] == 'text' %}{{ item['text'] }}{% endif %}"
        "{% endfor %} [/INST]"
        "{% elif message['role'] == 'assistant' %} {{ message['content'][0]['text'] }}</s>{% endif %}"
        "{% endfor %}"
    )


def _to_chat_messages(
    conversations: Sequence[Dict[str, str]],
    *,
    system_prompt: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], str]:
    if not conversations:
        raise ValueError("conversations is empty")

    role_map = {
        "human": "user",
        "user": "user",
        "gpt": "assistant",
        "assistant": "assistant",
        "system": "system",
    }

    messages: List[Dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})

    convs = list(conversations)
    last = convs[-1]
    if role_map.get(last.get("from", "")) != "assistant":
        raise ValueError("Last conversation turn must be from assistant/gpt for supervised training.")

    for turn in convs[:-1]:
        role = role_map.get(turn.get("from", ""))
        if role is None:
            raise ValueError(f"Unsupported conversation role: {turn.get('from')}")

        value = str(turn.get("value", "")).strip()

        if role == "user":
            value = value.replace("<image>", "").strip()
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": value},
                    ],
                }
            )
        elif role == "assistant":
            messages.append({"role": "assistant", "content": [{"type": "text", "text": value}]})
        elif role == "system":
            messages.append({"role": "system", "content": [{"type": "text", "text": value}]})

    assistant_target = str(last.get("value", "")).strip()
    return messages, assistant_target


def build_training_texts_from_conversations(
    tokenizer: Any,
    conversations: Sequence[Dict[str, str]],
    *,
    system_prompt: Optional[str] = None,
) -> Tuple[str, str, str]:
    prefix_messages, assistant_target = _to_chat_messages(
        conversations,
        system_prompt=system_prompt,
    )
    full_messages = copy.deepcopy(prefix_messages)
    full_messages.append({"role": "assistant", "content": [{"type": "text", "text": assistant_target}]})

    prefix_text = tokenizer.apply_chat_template(
        prefix_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = tokenizer.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    return prefix_text, full_text, assistant_target


class Stage1AlignmentDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Dict[str, Any]],
        system_prompt: Optional[str] = None,
        single_image_strategy: str = "stitch",
        stitch_mode: str = "horizontal",
        pad: int = 8,
    ) -> None:
        self.samples = list(samples)
        self.system_prompt = system_prompt
        self.single_image_strategy = single_image_strategy
        self.stitch_mode = stitch_mode
        self.pad = pad

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        image = open_single_or_multi_image(
            sample["_image_paths"],
            single_image_strategy=self.single_image_strategy,
            stitch_mode=self.stitch_mode,
            pad=self.pad,
        )

        conv = sample.get("conversations")
        if not isinstance(conv, list) or len(conv) < 2:
            raise ValueError("Stage1 sample must contain at least one human turn and one gpt turn.")

        return {
            "image": image,
            "conversations": conv,
            "system_prompt": self.system_prompt,
            "meta": {
                "source": sample.get("_source_name", "unknown"),
                "image_paths": sample.get("_image_paths", []),
            },
        }


class Stage2SFTDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Dict[str, Any]],
        system_prompt: Optional[str] = None,
        single_image_strategy: str = "stitch",
        stitch_mode: str = "horizontal",
        pad: int = 8,
    ) -> None:
        self.samples = list(samples)
        self.system_prompt = system_prompt
        self.single_image_strategy = single_image_strategy
        self.stitch_mode = stitch_mode
        self.pad = pad

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        image = open_single_or_multi_image(
            sample["_image_paths"],
            single_image_strategy=self.single_image_strategy,
            stitch_mode=self.stitch_mode,
            pad=self.pad,
        )
        conv = sample.get("conversations")
        if not isinstance(conv, list) or len(conv) < 2:
            raise ValueError("Stage2 sample must contain at least one human turn and one gpt turn.")

        return {
            "image": image,
            "conversations": conv,
            "system_prompt": self.system_prompt,
            "meta": {
                "source": sample.get("_source_name", "unknown"),
                "image_paths": sample.get("_image_paths", []),
            },
        }


class LlavaMedDataCollator:
    def __init__(self, processor: Any, max_length: int = 2048, debug_first_batch: bool = False) -> None:
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.max_length = max_length
        self.debug_first_batch = debug_first_batch
        self._debug_done = False

    def _encode_one(self, item: Dict[str, Any]) -> Dict[str, Any]:
        prefix_text, full_text, _ = build_training_texts_from_conversations(
            self.tokenizer,
            item["conversations"],
            system_prompt=item.get("system_prompt"),
        )

        full = self.processor(
            images=item["image"],
            text=full_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )
        prefix = self.processor(
            images=item["image"],
            text=prefix_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )

        input_ids = full["input_ids"][0]
        attention_mask = full["attention_mask"][0]
        pixel_values = full["pixel_values"][0]
        labels = input_ids.clone()

        prefix_len = int(prefix["input_ids"].shape[1])
        prefix_len = min(prefix_len, labels.shape[0])
        labels[:prefix_len] = IGNORE_INDEX
        labels[attention_mask == 0] = IGNORE_INDEX

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "labels": labels,
            "meta": item.get("meta", {}),
            "full_text": full_text,
            "prefix_text": prefix_text,
        }

    def __call__(self, features: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        import torch

        encoded = [self._encode_one(x) for x in features]
        batch = self.tokenizer.pad(
            [
                {
                    "input_ids": x["input_ids"],
                    "attention_mask": x["attention_mask"],
                }
                for x in encoded
            ],
            padding=True,
            return_tensors="pt",
        )
        batch["labels"] = self.tokenizer.pad(
            [{"input_ids": x["labels"]} for x in encoded],
            padding=True,
            return_tensors="pt",
        )["input_ids"]
        batch["pixel_values"] = torch.stack([x["pixel_values"] for x in encoded], dim=0)

        if self.debug_first_batch and not self._debug_done:
            self._debug_done = True
            print("[DEBUG] first prefix_text:")
            print(encoded[0]["prefix_text"])
            print("[DEBUG] first full_text:")
            print(encoded[0]["full_text"])
            print("[DEBUG] first meta:", encoded[0]["meta"])

        return batch
