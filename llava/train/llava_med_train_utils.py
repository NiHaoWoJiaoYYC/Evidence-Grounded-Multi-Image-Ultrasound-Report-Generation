#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from typing import Iterable, List


def _iter_named_parameters(model):
    for name, param in model.named_parameters():
        yield name, param


def print_trainable_summary(model) -> None:
    total = 0
    trainable = 0
    for _, p in model.named_parameters():
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
    pct = 100.0 * trainable / max(total, 1)
    print(f"[PARAM] trainable={trainable:,} total={total:,} ({pct:.4f}%)")


def enable_input_require_grads_for_checkpointing(model) -> None:
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()


def enable_gc_non_reentrant(model) -> None:
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


def _freeze_all(model) -> None:
    for _, p in _iter_named_parameters(model):
        p.requires_grad = False


def _unfreeze_if_name_contains(model, keys: List[str]) -> None:
    for name, p in _iter_named_parameters(model):
        if any(k in name for k in keys):
            p.requires_grad = True


def set_stage1_projector_only(model):
    _freeze_all(model)
    _unfreeze_if_name_contains(model, ["multi_modal_projector", "mm_projector", "projector"])
    return model


def set_stage2_train_mode(model, train_mode: str, lora_r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05):
    train_mode = train_mode.lower()

    if train_mode == "projector_only":
        return set_stage1_projector_only(model)

    if train_mode == "full":
        _freeze_all(model)
        for name, p in _iter_named_parameters(model):
            if "vision_tower" in name or "vision_model" in name:
                p.requires_grad = False
            else:
                p.requires_grad = True
        return model

    if train_mode == "lora":
        try:
            from peft import LoraConfig, get_peft_model
        except Exception as exc:
            raise ImportError("peft is required when --train_mode lora") from exc

        _freeze_all(model)
        _unfreeze_if_name_contains(model, ["multi_modal_projector", "mm_projector", "projector"])

        target_modules = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        )
        model = get_peft_model(model, lora_cfg)
        return model

    raise ValueError(f"Unsupported train_mode: {train_mode}")
