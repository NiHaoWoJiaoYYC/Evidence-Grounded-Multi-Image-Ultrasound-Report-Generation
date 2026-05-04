#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import copy
import random
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image
from torch.utils.data import Dataset

from llava_med_data import (
    IGNORE_INDEX,
    ensure_tokenizer_chat_template,
    load_mixed_samples,
    load_source_configs,
    open_single_or_multi_image,
    summarize_sources,
)

_IMAGE_TOKEN_RE = re.compile(r"<image>")


def count_image_placeholders(text: str) -> int:
    return len(_IMAGE_TOKEN_RE.findall(text or ""))


def strip_image_placeholders(text: str) -> str:
    text = _IMAGE_TOKEN_RE.sub("", text or "")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _infer_num_images(conversations: Sequence[Dict[str, str]], fallback_num_images: int) -> int:
    for turn in conversations:
        role = str(turn.get("from", "")).lower()
        if role in {"human", "user"}:
            count = count_image_placeholders(str(turn.get("value", "")))
            if count > 0:
                return count
    return max(1, int(fallback_num_images))


def _to_chat_messages_multi(
    conversations: Sequence[Dict[str, str]],
    *,
    system_prompt: Optional[str] = None,
    num_images: int = 2,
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
            count = count_image_placeholders(value)
            use_num_images = count if count > 0 else max(1, int(num_images))
            text_only = strip_image_placeholders(value)
            content: List[Dict[str, Any]] = [{"type": "image"} for _ in range(use_num_images)]
            if text_only:
                content.append({"type": "text", "text": text_only})
            messages.append({"role": "user", "content": content})
        elif role == "assistant":
            messages.append({"role": "assistant", "content": [{"type": "text", "text": value}]})
        elif role == "system":
            messages.append({"role": "system", "content": [{"type": "text", "text": value}]})

    assistant_target = str(last.get("value", "")).strip()
    return messages, assistant_target


def build_training_texts_from_conversations_multi(
    tokenizer: Any,
    conversations: Sequence[Dict[str, str]],
    *,
    system_prompt: Optional[str] = None,
    num_images: int = 2,
) -> Tuple[str, str, str]:
    prefix_messages, assistant_target = _to_chat_messages_multi(
        conversations,
        system_prompt=system_prompt,
        num_images=num_images,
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


def limit_samples_per_study(
    samples: Sequence[Dict[str, Any]],
    *,
    max_per_study: int = 0,
    seed: int = 42,
    qa_type_priority: Optional[Sequence[str]] = None,
    aggregated_vqa_max_samples: int = 0,
    aggregated_vqa_name: str = "aggregated_vqa",
) -> List[Dict[str, Any]]:
    """
    Limit the number of samples per study for VQA-style data.

    Compatibility behavior:
    - If a sample has neither `study_id` nor `qa_type`, treat it as a generic SFT sample
      and DO NOT apply per-study truncation.
    - If a sample has VQA-related fields but missing study_id, treat it as a unique sample
      to avoid collapsing many samples into the same empty study.

    Sampling behavior:
    - First apply per-study selection with qa_type priority.
    - Optionally apply a global cap on `aggregated_vqa`.
    - When the aggregated_vqa quota is exhausted, fall back to sampling other qa_types.
    - Study traversal order is randomized to avoid source-order bias
      (e.g. liver -> mammary -> thyroid ordering in the input file).
    """
    if max_per_study <= 0:
        return list(samples)

    priority_map = {name: idx for idx, name in enumerate(qa_type_priority or [])}
    default_priority = len(priority_map) if priority_map else 10_000

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    passthrough: List[Dict[str, Any]] = []

    for idx, sample in enumerate(samples):
        raw_study_id = sample.get("study_id")
        raw_id = sample.get("id")
        raw_qa_type = sample.get("qa_type")

        has_study = raw_study_id is not None and str(raw_study_id).strip() != ""
        has_id = raw_id is not None and str(raw_id).strip() != ""
        has_qa_type = raw_qa_type is not None and str(raw_qa_type).strip() != ""

        # Generic SFT sample: no study_id and no qa_type -> do not truncate
        if not has_study and not has_qa_type:
            passthrough.append(sample)
            continue

        # VQA-like sample:
        # 1) prefer study_id
        # 2) fallback to id
        # 3) if still missing, assign a unique key so samples won't collapse into one group
        if has_study:
            study_key = str(raw_study_id)
        elif has_id:
            study_key = str(raw_id)
        else:
            study_key = f"__unique_sample_{idx}"

        grouped[study_key].append(sample)

    rng = random.Random(seed)
    limited: List[Dict[str, Any]] = []
    aggregated_used = 0

    # Important: randomize study traversal to avoid source-order bias
    study_keys = list(grouped.keys())
    rng.shuffle(study_keys)

    for study_id in study_keys:
        items = list(grouped[study_id])
        rng.shuffle(items)

        # Stable sort: shuffle first, then sort by qa_type priority.
        # Same-priority samples remain random.
        items.sort(
            key=lambda x: priority_map.get(str(x.get("qa_type", "")), default_priority)
        )

        selected: List[Dict[str, Any]] = []

        for item in items:
            if len(selected) >= max_per_study:
                break

            qa_type = str(item.get("qa_type", ""))

            # Apply global cap for aggregated_vqa.
            # Once quota is full, skip aggregated_vqa and continue trying other qa_types.
            if (
                aggregated_vqa_max_samples > 0
                and qa_type == aggregated_vqa_name
                and aggregated_used >= aggregated_vqa_max_samples
            ):
                continue

            selected.append(item)
            if qa_type == aggregated_vqa_name:
                aggregated_used += 1

        limited.extend(selected)

    merged = passthrough + limited
    rng.shuffle(merged)
    return merged

class Stage2MultiImageSFTDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Dict[str, Any]],
        system_prompt: Optional[str] = None,
        image_handling: str = "native",
        stitch_mode: str = "horizontal",
        pad: int = 8,
        expected_num_images: int = 2,
        strict_image_count: bool = True,
    ) -> None:
        self.samples = list(samples)
        self.system_prompt = system_prompt
        self.image_handling = image_handling
        self.stitch_mode = stitch_mode
        self.pad = pad
        self.expected_num_images = expected_num_images
        self.strict_image_count = strict_image_count

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        image_paths = list(sample.get("_image_paths", []))
        if not image_paths:
            raise ValueError("Sample is missing _image_paths.")

        if self.strict_image_count and len(image_paths) != self.expected_num_images:
            raise ValueError(
                f"Expected exactly {self.expected_num_images} images, got {len(image_paths)} for sample {sample.get('id')}"
            )

        conv = sample.get("conversations")
        if not isinstance(conv, list) or len(conv) < 2:
            raise ValueError("Stage2 multi-image sample must contain at least one human turn and one gpt turn.")

        if self.image_handling == "native":
            images = [Image.open(p).convert("RGB") for p in image_paths]
            num_images = len(images)
            image_payload: Dict[str, Any] = {"images": images}
        elif self.image_handling in {"stitch", "first"}:
            strategy = "stitch" if self.image_handling == "stitch" else "first"
            image = open_single_or_multi_image(
                image_paths,
                single_image_strategy=strategy,
                stitch_mode=self.stitch_mode,
                pad=self.pad,
            )
            num_images = 1
            image_payload = {"image": image}
        else:
            raise ValueError(f"Unsupported image_handling: {self.image_handling}")

        return {
            **image_payload,
            "num_images": num_images,
            "original_num_images": len(image_paths),
            "conversations": conv,
            "system_prompt": self.system_prompt,
            "meta": {
                "source": sample.get("_source_name", "unknown"),
                "image_paths": image_paths,
                "study_id": sample.get("study_id"),
                "qa_type": sample.get("qa_type"),
            },
        }


class LlavaMedMultiImageDataCollator:
    def __init__(
        self,
        processor: Any,
        max_length: int = 2048,
        debug_first_batch: bool = False,
        image_handling: str = "native",
    ) -> None:
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.max_length = max_length
        self.debug_first_batch = debug_first_batch
        self.image_handling = image_handling
        self._debug_done = False

    def _normalize_pixel_values(self, pixel_values: Any, *, native_multi_image: bool):
        import torch

        if not isinstance(pixel_values, torch.Tensor):
            raise TypeError("processor output pixel_values must be a torch.Tensor")

        if native_multi_image:
            if pixel_values.ndim == 5 and pixel_values.shape[0] == 1:
                pixel_values = pixel_values[0]
            elif pixel_values.ndim == 3:
                pixel_values = pixel_values.unsqueeze(0)
            elif pixel_values.ndim == 4:
                pass
            else:
                raise ValueError(f"Unexpected native multi-image pixel_values shape: {tuple(pixel_values.shape)}")
        else:
            if pixel_values.ndim == 5 and pixel_values.shape[0] == 1 and pixel_values.shape[1] == 1:
                pixel_values = pixel_values[0, 0]
            elif pixel_values.ndim == 4 and pixel_values.shape[0] == 1:
                pixel_values = pixel_values[0]
            elif pixel_values.ndim == 3:
                pass
            else:
                raise ValueError(f"Unexpected single-image pixel_values shape: {tuple(pixel_values.shape)}")
        return pixel_values

    def _encode_one(self, item: Dict[str, Any]) -> Dict[str, Any]:
        native_multi_image = self.image_handling == "native"
        num_images_for_prompt = item["num_images"] if native_multi_image else 1
        prefix_text, full_text, _ = build_training_texts_from_conversations_multi(
            self.tokenizer,
            item["conversations"],
            system_prompt=item.get("system_prompt"),
            num_images=num_images_for_prompt,
        )

        images_arg = item["images"] if native_multi_image else item["image"]

        full = self.processor(
            images=images_arg,
            text=full_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )
        prefix = self.processor(
            images=images_arg,
            text=prefix_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )

        input_ids = full["input_ids"][0]
        attention_mask = full["attention_mask"][0]
        pixel_values = self._normalize_pixel_values(full["pixel_values"], native_multi_image=native_multi_image)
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

        if self.image_handling == "native":
            batch["pixel_values"] = torch.cat([x["pixel_values"] for x in encoded], dim=0)
        else:
            batch["pixel_values"] = torch.stack([x["pixel_values"] for x in encoded], dim=0)

        if self.debug_first_batch and not self._debug_done:
            self._debug_done = True
            print("[DEBUG] first prefix_text:")
            print(encoded[0]["prefix_text"])
            print("[DEBUG] first full_text:")
            print(encoded[0]["full_text"])
            print("[DEBUG] first meta:", encoded[0]["meta"])
            print("[DEBUG] first pixel_values shape:", tuple(encoded[0]["pixel_values"].shape))
            print("[DEBUG] batch pixel_values shape:", tuple(batch["pixel_values"].shape))

        return batch


__all__ = [
    "ensure_tokenizer_chat_template",
    "load_source_configs",
    "load_mixed_samples",
    "summarize_sources",
    "limit_samples_per_study",
    "Stage2MultiImageSFTDataset",
    "LlavaMedMultiImageDataCollator",
]
