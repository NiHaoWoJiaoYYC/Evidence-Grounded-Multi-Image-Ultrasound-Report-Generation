#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import math
import os
import random
from datetime import datetime
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from accelerate import Accelerator, DistributedDataParallelKwargs
from transformers import AutoProcessor, AutoModelForImageTextToText, get_cosine_schedule_with_warmup

from llava_med_data import IGNORE_INDEX, ensure_tokenizer_chat_template, open_single_or_multi_image
from llava_med_multi_data import build_training_texts_from_conversations_multi
from llava_med_train_utils import (
    enable_gc_non_reentrant,
    enable_input_require_grads_for_checkpointing,
    print_trainable_summary,
    set_stage2_train_mode,
)


# ============================================================
# Utilities
# ============================================================


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def maybe_init_wandb(args, run_config: Dict[str, Any], is_main_process: bool):
    if not getattr(args, "use_wandb", False):
        return None
    if not is_main_process:
        return None
    try:
        import wandb
    except Exception as exc:
        raise ImportError("wandb is not installed. Please `pip install wandb` in your env.") from exc

    tags = [x.strip() for x in str(args.wandb_tags or "").split(",") if x.strip()]
    run_name = args.wandb_name.strip() if str(args.wandb_name or "").strip() else None
    if run_name is None:
        run_name = f"dpo_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity or None,
        group=args.wandb_group or None,
        name=run_name,
        tags=tags,
        mode=args.wandb_mode,
        config=run_config,
    )
    return wandb


def count_parameters(model) -> Tuple[int, int]:
    total = 0
    trainable = 0
    for _, p in model.named_parameters():
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
    return total, trainable



def load_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8-sig") as f:
        txt = f.read().strip()
    if not txt:
        return []
    if txt[0] == "[":
        data = json.loads(txt)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list: {path}")
        return data
    rows: List[Dict[str, Any]] = []
    for line in txt.splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows



def ensure_two_image_tokens(prompt: str) -> str:
    prompt = str(prompt or "").strip().replace("<image>", "").strip()
    return f"{prompt}\n<image>\n<image>"



def _to_study_id(sample: Dict[str, Any], idx: int) -> str:
    sid = str(sample.get("study_id") or "").strip()
    if sid:
        return sid
    rid = str(sample.get("id") or "").strip()
    if rid:
        return rid
    return f"__row_{idx}"



def _split_csv_arg(x: str) -> List[str]:
    return [s.strip() for s in str(x or "").split(",") if s.strip()]


# ============================================================
# Weak-pair filtering / study-level split & sampling
# ============================================================


def keep_pair_by_filter(sample: Dict[str, Any], pair_filter_mode: str) -> bool:
    if pair_filter_mode == "none":
        return True

    neg_type = str(sample.get("neg_type") or "").strip()
    pref = float(sample.get("preference_strength", 1.0) or 1.0)
    affected = sample.get("affected_point_ids") or []
    if not isinstance(affected, list):
        affected = []
    n_aff = len(affected)

    if pair_filter_mode == "recommended":
        # Drop weak omissions: often only shorter / simpler, not truly wrong.
        if neg_type == "omission" and (pref < 0.85 or n_aff < 2):
            return False
        # Drop weak template overcompletion: keep only cases with more explicit unsupported additions.
        if neg_type == "template_overcompletion" and (pref < 0.90 and n_aff < 2):
            return False
        # Drop weak image-condition mismatch: keep only clearer two-image mismatches.
        if neg_type == "image_condition_mismatch" and (pref < 0.95 or n_aff < 2):
            return False
        return True

    if pair_filter_mode == "strict":
        if neg_type in {"diagnostic_overreach", "polarity_flip"}:
            return True
        if neg_type == "unsupported_visibility":
            return pref >= 0.90 and n_aff >= 1
        if neg_type == "template_overcompletion":
            return pref >= 0.90 and n_aff >= 2
        return False

    raise ValueError(f"Unsupported pair_filter_mode: {pair_filter_mode}")



def filter_pref_rows(rows: Sequence[Dict[str, Any]], pair_filter_mode: str) -> List[Dict[str, Any]]:
    return [r for r in rows if keep_pair_by_filter(r, pair_filter_mode)]



def split_rows_by_unit(
    rows: Sequence[Dict[str, Any]],
    *,
    val_ratio: float,
    seed: int,
    split_unit: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows = list(rows)
    if val_ratio <= 0 or len(rows) < 20:
        return rows, []

    rng = random.Random(seed)

    if split_unit == "row":
        indices = list(range(len(rows)))
        rng.shuffle(indices)
        n_val = max(1, int(len(rows) * val_ratio))
        val_idx = set(indices[:n_val])
        train_rows = [rows[i] for i in range(len(rows)) if i not in val_idx]
        val_rows = [rows[i] for i in range(len(rows)) if i in val_idx]
        return train_rows, val_rows

    if split_unit == "study":
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for idx, row in enumerate(rows):
            grouped[_to_study_id(row, idx)].append(row)

        study_ids = list(grouped.keys())
        rng.shuffle(study_ids)
        n_val_studies = max(1, int(len(study_ids) * val_ratio))
        val_studies = set(study_ids[:n_val_studies])

        train_rows: List[Dict[str, Any]] = []
        val_rows: List[Dict[str, Any]] = []
        for sid, items in grouped.items():
            if sid in val_studies:
                val_rows.extend(items)
            else:
                train_rows.extend(items)
        rng.shuffle(train_rows)
        rng.shuffle(val_rows)
        return train_rows, val_rows

    raise ValueError(f"Unsupported split_unit: {split_unit}")



def limit_pairs_per_study(
    rows: Sequence[Dict[str, Any]],
    *,
    max_pairs_per_study: int,
    strategy: str,
    neg_type_priority: Sequence[str],
    seed: int,
) -> List[Dict[str, Any]]:
    if max_pairs_per_study <= 0:
        return list(rows)

    rng = random.Random(seed)
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        grouped[_to_study_id(row, idx)].append(row)

    priority_map = {name: i for i, name in enumerate(neg_type_priority)}
    default_priority = len(priority_map) + 100

    limited: List[Dict[str, Any]] = []
    study_ids = list(grouped.keys())
    rng.shuffle(study_ids)

    for sid in study_ids:
        items = list(grouped[sid])
        if strategy == "random":
            rng.shuffle(items)
            limited.extend(items[:max_pairs_per_study])
            continue

        # topk: prioritize stronger / riskier negatives first
        def score(x: Dict[str, Any]) -> Tuple[int, float, int, str]:
            neg_type = str(x.get("neg_type") or "")
            pref = float(x.get("preference_strength", 1.0) or 1.0)
            affected = x.get("affected_point_ids") or []
            if not isinstance(affected, list):
                affected = []
            return (
                priority_map.get(neg_type, default_priority),
                -pref,
                -len(affected),
                str(x.get("id") or ""),
            )

        rng.shuffle(items)
        items.sort(key=score)
        limited.extend(items[:max_pairs_per_study])

    rng.shuffle(limited)
    return limited


# ============================================================
# DPO dataset
# ============================================================


class Stage2MultiImageDPODataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Dict[str, Any]],
        *,
        image_root: str,
        system_prompt: Optional[str] = None,
        image_handling: str = "native",
        stitch_mode: str = "horizontal",
        pad: int = 8,
        expected_num_images: int = 2,
        strict_image_count: bool = True,
        use_pair_weights: bool = False,
    ) -> None:
        self.samples = list(samples)
        self.image_root = image_root
        self.system_prompt = system_prompt
        self.image_handling = image_handling
        self.stitch_mode = stitch_mode
        self.pad = pad
        self.expected_num_images = expected_num_images
        self.strict_image_count = strict_image_count
        self.use_pair_weights = use_pair_weights

    def __len__(self) -> int:
        return len(self.samples)

    def _load_images(self, rel_paths: Sequence[str]) -> Tuple[Dict[str, Any], int]:
        image_paths = [os.path.join(self.image_root, p.replace("\\", "/")) for p in rel_paths]
        if self.strict_image_count and len(image_paths) != self.expected_num_images:
            raise ValueError(
                f"Expected exactly {self.expected_num_images} images, got {len(image_paths)}"
            )

        if self.image_handling == "native":
            images = [Image.open(p).convert("RGB") for p in image_paths]
            return {"images": images}, len(images)
        if self.image_handling in {"stitch", "first"}:
            strategy = "stitch" if self.image_handling == "stitch" else "first"
            image = open_single_or_multi_image(
                image_paths,
                single_image_strategy=strategy,
                stitch_mode=self.stitch_mode,
                pad=self.pad,
            )
            return {"image": image}, 1
        raise ValueError(f"Unsupported image_handling: {self.image_handling}")

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        rel_imgs = list(sample.get("image", []))
        if not rel_imgs:
            raise ValueError(f"Missing image field for sample: {sample.get('id', idx)}")

        prompt = ensure_two_image_tokens(sample.get("prompt", ""))
        chosen = str(sample.get("chosen", "")).strip()
        rejected = str(sample.get("rejected", "")).strip()
        if not prompt or not chosen or not rejected:
            raise ValueError(f"Invalid DPO sample: missing prompt/chosen/rejected for {sample.get('id', idx)}")

        image_payload, num_images = self._load_images(rel_imgs)
        chosen_conv = [
            {"from": "human", "value": prompt},
            {"from": "gpt", "value": chosen},
        ]
        rejected_conv = [
            {"from": "human", "value": prompt},
            {"from": "gpt", "value": rejected},
        ]

        if self.use_pair_weights:
            pair_weight = float(sample.get("preference_strength", 1.0)) * float(sample.get("difficulty_weight", 1.0))
        else:
            pair_weight = 1.0

        return {
            **image_payload,
            "num_images": num_images,
            "original_num_images": len(rel_imgs),
            "chosen_conversations": chosen_conv,
            "rejected_conversations": rejected_conv,
            "system_prompt": self.system_prompt,
            "pair_weight": pair_weight,
            "meta": {
                "id": sample.get("id", idx),
                "study_id": sample.get("study_id"),
                "source": sample.get("source", "unknown"),
                "neg_type": sample.get("neg_type"),
                "affected_point_ids": sample.get("affected_point_ids", []),
                "image_paths": rel_imgs,
            },
        }


# ============================================================
# DPO collator
# ============================================================


@dataclass
class DPOBatch:
    chosen_input_ids: torch.Tensor
    chosen_attention_mask: torch.Tensor
    chosen_labels: torch.Tensor
    chosen_pixel_values: torch.Tensor
    rejected_input_ids: torch.Tensor
    rejected_attention_mask: torch.Tensor
    rejected_labels: torch.Tensor
    rejected_pixel_values: torch.Tensor
    pair_weights: torch.Tensor
    metas: List[Dict[str, Any]]


class LlavaMedMultiImageDPOCollator:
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

    def _encode_one(self, conversations: Sequence[Dict[str, str]], *, item: Dict[str, Any]) -> Dict[str, Any]:
        native_multi_image = self.image_handling == "native"
        num_images_for_prompt = item["num_images"] if native_multi_image else 1
        prefix_text, full_text, _ = build_training_texts_from_conversations_multi(
            self.tokenizer,
            conversations,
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
            "full_text": full_text,
            "prefix_text": prefix_text,
        }

    def __call__(self, features: Sequence[Dict[str, Any]]) -> DPOBatch:
        chosen_encoded = [self._encode_one(x["chosen_conversations"], item=x) for x in features]
        rejected_encoded = [self._encode_one(x["rejected_conversations"], item=x) for x in features]

        chosen_batch = self.tokenizer.pad(
            [{"input_ids": x["input_ids"], "attention_mask": x["attention_mask"]} for x in chosen_encoded],
            padding=True,
            return_tensors="pt",
        )
        chosen_labels = self.tokenizer.pad(
            [{"input_ids": x["labels"]} for x in chosen_encoded],
            padding=True,
            return_tensors="pt",
        )["input_ids"]

        rejected_batch = self.tokenizer.pad(
            [{"input_ids": x["input_ids"], "attention_mask": x["attention_mask"]} for x in rejected_encoded],
            padding=True,
            return_tensors="pt",
        )
        rejected_labels = self.tokenizer.pad(
            [{"input_ids": x["labels"]} for x in rejected_encoded],
            padding=True,
            return_tensors="pt",
        )["input_ids"]

        if self.image_handling == "native":
            chosen_pixel_values = torch.cat([x["pixel_values"] for x in chosen_encoded], dim=0)
            rejected_pixel_values = torch.cat([x["pixel_values"] for x in rejected_encoded], dim=0)
        else:
            chosen_pixel_values = torch.stack([x["pixel_values"] for x in chosen_encoded], dim=0)
            rejected_pixel_values = torch.stack([x["pixel_values"] for x in rejected_encoded], dim=0)

        if self.debug_first_batch and not self._debug_done:
            self._debug_done = True
            print("[DPO DEBUG] first chosen prefix_text:")
            print(chosen_encoded[0]["prefix_text"])
            print("[DPO DEBUG] first chosen full_text:")
            print(chosen_encoded[0]["full_text"])
            print("[DPO DEBUG] first rejected full_text:")
            print(rejected_encoded[0]["full_text"])
            print("[DPO DEBUG] first chosen pixel_values shape:", tuple(chosen_encoded[0]["pixel_values"].shape))
            print("[DPO DEBUG] batch chosen pixel_values shape:", tuple(chosen_pixel_values.shape))

        return DPOBatch(
            chosen_input_ids=chosen_batch["input_ids"],
            chosen_attention_mask=chosen_batch["attention_mask"],
            chosen_labels=chosen_labels,
            chosen_pixel_values=chosen_pixel_values,
            rejected_input_ids=rejected_batch["input_ids"],
            rejected_attention_mask=rejected_batch["attention_mask"],
            rejected_labels=rejected_labels,
            rejected_pixel_values=rejected_pixel_values,
            pair_weights=torch.tensor([float(x.get("pair_weight", 1.0)) for x in features], dtype=torch.float32),
            metas=[x.get("meta", {}) for x in features],
        )


# ============================================================
# DPO core
# ============================================================


def gather_log_probs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    labels = labels.to(logits.device)
    log_probs = F.log_softmax(logits, dim=-1)
    safe_labels = labels.clone()
    safe_labels[safe_labels == IGNORE_INDEX] = 0
    token_logp = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    token_logp = token_logp * (labels != IGNORE_INDEX)
    return token_logp



def sequence_logprob(model, input_ids, attention_mask, pixel_values, labels) -> torch.Tensor:
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    pixel_values = pixel_values.to(device)
    labels = labels.to(device)

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        use_cache=False,
    )
    logits = outputs.logits[:, :-1, :]
    shifted_labels = labels[:, 1:]
    token_logp = gather_log_probs(logits, shifted_labels)
    seq_logp = token_logp.sum(dim=-1)
    return seq_logp



def dpo_loss(
    policy_chosen_logp: torch.Tensor,
    policy_rejected_logp: torch.Tensor,
    ref_chosen_logp: torch.Tensor,
    ref_rejected_logp: torch.Tensor,
    beta: float,
    pair_weights: Optional[torch.Tensor] = None,
    normalize_weights: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    pi_logratios = policy_chosen_logp - policy_rejected_logp
    ref_logratios = ref_chosen_logp - ref_rejected_logp
    logits = beta * (pi_logratios - ref_logratios)
    losses = -F.logsigmoid(logits)

    if pair_weights is not None:
        w = pair_weights.to(losses.device)
        if normalize_weights:
            loss = (losses * w).sum() / (w.sum() + 1e-8)
        else:
            loss = (losses * w).mean()
    else:
        loss = losses.mean()

    with torch.no_grad():
        reward_margin = (pi_logratios - ref_logratios).mean().item()
        chosen_reward = (beta * (policy_chosen_logp - ref_chosen_logp)).mean().item()
        rejected_reward = (beta * (policy_rejected_logp - ref_rejected_logp)).mean().item()
        accuracy = (logits > 0).float().mean().item()

    stats = {
        "loss": float(loss.item()),
        "reward_margin": reward_margin,
        "chosen_reward": chosen_reward,
        "rejected_reward": rejected_reward,
        "preference_acc": accuracy,
    }
    return loss, stats


# ============================================================
# Evaluation
# ============================================================


@torch.no_grad()
def run_eval(accelerator: Accelerator, policy_model, ref_model, val_loader, beta: float, use_pair_weights: bool) -> Dict[str, float]:
    policy_model.eval()
    ref_model.eval()
    agg = {"loss": 0.0, "reward_margin": 0.0, "chosen_reward": 0.0, "rejected_reward": 0.0, "preference_acc": 0.0}
    n = 0
    for batch in tqdm(val_loader, disable=not accelerator.is_local_main_process, desc="eval"):
        pc = sequence_logprob(policy_model, batch.chosen_input_ids, batch.chosen_attention_mask, batch.chosen_pixel_values, batch.chosen_labels)
        pr = sequence_logprob(policy_model, batch.rejected_input_ids, batch.rejected_attention_mask, batch.rejected_pixel_values, batch.rejected_labels)
        rc = sequence_logprob(ref_model, batch.chosen_input_ids, batch.chosen_attention_mask, batch.chosen_pixel_values, batch.chosen_labels)
        rr = sequence_logprob(ref_model, batch.rejected_input_ids, batch.rejected_attention_mask, batch.rejected_pixel_values, batch.rejected_labels)
        _, stats = dpo_loss(
            pc,
            pr,
            rc,
            rr,
            beta=beta,
            pair_weights=batch.pair_weights if use_pair_weights else None,
            normalize_weights=True,
        )
        for k in agg:
            agg[k] += stats[k]
        n += 1
    if n == 0:
        return {k: 0.0 for k in agg}
    return {k: v / n for k, v in agg.items()}


# ============================================================
# Projector control
# ============================================================


def set_projector_trainable(model, freeze_projector: bool) -> None:
    projector_keys = ["multi_modal_projector", "mm_projector", "projector"]
    for name, p in model.named_parameters():
        if any(k in name for k in projector_keys):
            p.requires_grad = not freeze_projector


# ============================================================
# Main
# ============================================================


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pref_json", required=True)
    parser.add_argument("--image_root", required=True)
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--processor_name_or_path", default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--system_prompt", default=None)
    parser.add_argument("--image_handling", choices=["native", "stitch", "first"], default="native")
    parser.add_argument("--stitch_mode", default="horizontal")
    parser.add_argument("--pad", type=int, default=8)
    parser.add_argument("--expected_num_images", type=int, default=2)
    parser.add_argument("--strict_image_count", action="store_true")
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--eval_batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--val_ratio", type=float, default=0.05)
    parser.add_argument("--split_unit", choices=["row", "study"], default="study", help="Validation split unit")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--train_mode", choices=["projector_only", "full", "lora"], default="lora")
    parser.add_argument("--freeze_projector", choices=["auto", "true", "false"], default="auto", help="Projector trainability after set_stage2_train_mode; auto keeps original behavior")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--save_every_steps", type=int, default=500)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--debug_first_batch", action="store_true")
    parser.add_argument("--use_pair_weights", action="store_true")

    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="llava-med-dpo")
    parser.add_argument("--wandb_entity", type=str, default="")
    parser.add_argument("--wandb_group", type=str, default="")
    parser.add_argument("--wandb_name", type=str, default="")
    parser.add_argument("--wandb_tags", type=str, default="")
    parser.add_argument("--wandb_mode", choices=["online", "offline", "disabled"], default="online")
    parser.add_argument("--pair_filter_mode", choices=["none", "recommended", "strict"], default="recommended")
    parser.add_argument("--max_pairs_per_study", type=int, default=0, help="0 means no cap")
    parser.add_argument("--study_sampling_strategy", choices=["topk", "random"], default="topk")
    parser.add_argument("--neg_type_priority", default="diagnostic_overreach,polarity_flip,unsupported_visibility,template_overcompletion,image_condition_mismatch,omission")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.grad_accum,
        kwargs_handlers=[ddp_kwargs],
    )
    dtype = torch.bfloat16 if args.bf16 else torch.float16

    processor_name = args.processor_name_or_path or args.model_name_or_path
    processor = AutoProcessor.from_pretrained(processor_name, trust_remote_code=True)
    ensure_tokenizer_chat_template(processor.tokenizer, args.model_name_or_path)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    rows = load_json_or_jsonl(args.pref_json)
    n_raw = len(rows)
    rows = filter_pref_rows(rows, args.pair_filter_mode)
    n_after_filter = len(rows)

    train_rows, val_rows = split_rows_by_unit(
        rows,
        val_ratio=args.val_ratio,
        seed=args.seed,
        split_unit=args.split_unit,
    )

    neg_priority = _split_csv_arg(args.neg_type_priority)
    train_rows = limit_pairs_per_study(
        train_rows,
        max_pairs_per_study=args.max_pairs_per_study,
        strategy=args.study_sampling_strategy,
        neg_type_priority=neg_priority,
        seed=args.seed,
    )
    def _n_studies(xs: Sequence[Dict[str, Any]]) -> int:
        return len({_to_study_id(x, i) for i, x in enumerate(xs)})

    train_study_count = _n_studies(train_rows)
    val_study_count = _n_studies(val_rows)
    if accelerator.is_main_process:
        print(
            f"[DATA] raw_pairs={n_raw} after_filter={n_after_filter} "
            f"train_pairs={len(train_rows)} val_pairs={len(val_rows)} "
            f"train_studies={train_study_count} val_studies={val_study_count}"
        )

    train_dataset = Stage2MultiImageDPODataset(
        train_rows,
        image_root=args.image_root,
        system_prompt=args.system_prompt,
        image_handling=args.image_handling,
        stitch_mode=args.stitch_mode,
        pad=args.pad,
        expected_num_images=args.expected_num_images,
        strict_image_count=args.strict_image_count,
        use_pair_weights=args.use_pair_weights,
    )
    val_dataset = Stage2MultiImageDPODataset(
        val_rows,
        image_root=args.image_root,
        system_prompt=args.system_prompt,
        image_handling=args.image_handling,
        stitch_mode=args.stitch_mode,
        pad=args.pad,
        expected_num_images=args.expected_num_images,
        strict_image_count=args.strict_image_count,
        use_pair_weights=args.use_pair_weights,
    ) if val_rows else None

    collator = LlavaMedMultiImageDPOCollator(
        processor=processor,
        max_length=args.max_length,
        debug_first_batch=args.debug_first_batch,
        image_handling=args.image_handling,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=2,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=collator,
    ) if val_dataset is not None else None

    policy_model = AutoModelForImageTextToText.from_pretrained(
        args.model_name_or_path,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    policy_model = set_stage2_train_mode(
        policy_model,
        train_mode=args.train_mode,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )

    if args.freeze_projector == "true":
        set_projector_trainable(policy_model, freeze_projector=True)
    elif args.freeze_projector == "false":
        set_projector_trainable(policy_model, freeze_projector=False)
    # auto: keep current train_mode behavior

    enable_input_require_grads_for_checkpointing(policy_model)
    enable_gc_non_reentrant(policy_model)
    print_trainable_summary(policy_model)

    total_params, trainable_params = count_parameters(policy_model)

    run_config = {
        "pref_json": args.pref_json,
        "image_root": args.image_root,
        "model_name_or_path": args.model_name_or_path,
        "processor_name_or_path": processor_name,
        "output_dir": args.output_dir,
        "image_handling": args.image_handling,
        "expected_num_images": args.expected_num_images,
        "strict_image_count": args.strict_image_count,
        "max_length": args.max_length,
        "train_batch_size": args.train_batch_size,
        "eval_batch_size": args.eval_batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "epochs": args.epochs,
        "warmup_ratio": args.warmup_ratio,
        "beta": args.beta,
        "val_ratio": args.val_ratio,
        "split_unit": args.split_unit,
        "seed": args.seed,
        "bf16": args.bf16,
        "train_mode": args.train_mode,
        "freeze_projector": args.freeze_projector,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "use_pair_weights": args.use_pair_weights,
        "pair_filter_mode": args.pair_filter_mode,
        "max_pairs_per_study": args.max_pairs_per_study,
        "study_sampling_strategy": args.study_sampling_strategy,
        "neg_type_priority": args.neg_type_priority,
        "raw_pairs": n_raw,
        "after_filter_pairs": n_after_filter,
        "train_pairs": len(train_rows),
        "val_pairs": len(val_rows),
        "train_studies": train_study_count,
        "val_studies": val_study_count,
        "total_params": total_params,
        "trainable_params": trainable_params,
    }

    wandb = maybe_init_wandb(args, run_config, accelerator.is_main_process)

    ref_model = AutoModelForImageTextToText.from_pretrained(
        args.model_name_or_path,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    optimizer = torch.optim.AdamW(
        [p for p in policy_model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    steps_per_epoch = math.ceil(len(train_loader) / max(1, args.grad_accum))
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    if val_loader is not None:
        policy_model, ref_model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
            policy_model, ref_model, optimizer, train_loader, val_loader, scheduler
        )
    else:
        policy_model, ref_model, optimizer, train_loader, scheduler = accelerator.prepare(
            policy_model, ref_model, optimizer, train_loader, scheduler
        )

    global_step = 0
    best_val = float("inf")
    global_step = 0
    best_val = float("inf")

    if wandb is not None:
        wandb.log({
            "data/raw_pairs": n_raw,
            "data/after_filter_pairs": n_after_filter,
            "data/train_pairs": len(train_rows),
            "data/val_pairs": len(val_rows),
            "data/train_studies": train_study_count,
            "data/val_studies": val_study_count,
            "model/total_params": total_params,
            "model/trainable_params": trainable_params,
        }, step=0)

    for epoch in range(args.epochs):
        policy_model.train()
        prog = tqdm(train_loader, disable=not accelerator.is_local_main_process, desc=f"train epoch {epoch}")
        for batch in prog:
            with accelerator.accumulate(policy_model):
                pc = sequence_logprob(policy_model, batch.chosen_input_ids, batch.chosen_attention_mask, batch.chosen_pixel_values, batch.chosen_labels)
                pr = sequence_logprob(policy_model, batch.rejected_input_ids, batch.rejected_attention_mask, batch.rejected_pixel_values, batch.rejected_labels)
                with torch.no_grad():
                    rc = sequence_logprob(ref_model, batch.chosen_input_ids, batch.chosen_attention_mask, batch.chosen_pixel_values, batch.chosen_labels)
                    rr = sequence_logprob(ref_model, batch.rejected_input_ids, batch.rejected_attention_mask, batch.rejected_pixel_values, batch.rejected_labels)

                loss, stats = dpo_loss(
                    pc,
                    pr,
                    rc,
                    rr,
                    beta=args.beta,
                    pair_weights=batch.pair_weights if args.use_pair_weights else None,
                    normalize_weights=True,
                )
                accelerator.backward(loss)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            global_step += 1
            lr = scheduler.get_last_lr()[0]

            if wandb is not None and (global_step % args.logging_steps == 0):
                wandb.log({
                    "train/loss": stats["loss"],
                    "train/preference_acc": stats["preference_acc"],
                    "train/reward_margin": stats["reward_margin"],
                    "train/chosen_reward": stats["chosen_reward"],
                    "train/rejected_reward": stats["rejected_reward"],
                    "train/lr": lr,
                    "train/epoch": epoch,
                    "train/global_step": global_step,
                }, step=global_step)
            prog.set_postfix(
                loss=f"{stats['loss']:.4f}",
                acc=f"{stats['preference_acc']:.3f}",
                margin=f"{stats['reward_margin']:.3f}",
                lr=f"{lr:.2e}",
            )

            if accelerator.is_main_process and global_step % args.save_every_steps == 0:
                save_dir = os.path.join(args.output_dir, f"step_{global_step}")
                accelerator.unwrap_model(policy_model).save_pretrained(save_dir)
                processor.save_pretrained(save_dir)

        if val_loader is not None:
            val_stats = run_eval(accelerator, policy_model, ref_model, val_loader, beta=args.beta, use_pair_weights=args.use_pair_weights)
            if accelerator.is_main_process:
                print("[Eval] epoch=%d %s" % (epoch, " ".join(f"{k}={v:.4f}" for k, v in val_stats.items())))

                if wandb is not None:
                    wandb.log({
                        "eval/loss": val_stats["loss"],
                        "eval/preference_acc": val_stats["preference_acc"],
                        "eval/reward_margin": val_stats["reward_margin"],
                        "eval/chosen_reward": val_stats["chosen_reward"],
                        "eval/rejected_reward": val_stats["rejected_reward"],
                        "eval/epoch": epoch,
                    }, step=global_step)
                if val_stats["loss"] < best_val:
                    best_val = val_stats["loss"]
                    save_dir = os.path.join(args.output_dir, "best")
                    accelerator.unwrap_model(policy_model).save_pretrained(save_dir)
                    processor.save_pretrained(save_dir)
                    if wandb is not None:
                        wandb.log({"eval/best_loss": best_val, "eval/best_epoch": epoch}, step=global_step)

    if accelerator.is_main_process:
        final_dir = os.path.join(args.output_dir, "final")
        accelerator.unwrap_model(policy_model).save_pretrained(final_dir)
        processor.save_pretrained(final_dir)
        print(f"Saved final checkpoint to: {final_dir}")
        if wandb is not None:
            wandb.log({"run/final_step": global_step}, step=global_step)
            wandb.finish()


if __name__ == "__main__":
    main()
