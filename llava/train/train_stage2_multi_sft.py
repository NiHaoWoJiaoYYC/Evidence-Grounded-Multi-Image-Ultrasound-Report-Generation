#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import os

import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration, Trainer, TrainingArguments, set_seed

from llava_med_multi_data import (
    LlavaMedMultiImageDataCollator,
    Stage2MultiImageSFTDataset,
    ensure_tokenizer_chat_template,
    limit_samples_per_study,
    load_mixed_samples,
    load_source_configs,
    summarize_sources,
)
from llava_med_train_utils import (
    enable_gc_non_reentrant,
    enable_input_require_grads_for_checkpointing,
    print_trainable_summary,
    set_stage2_train_mode,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name_or_path", type=str, required=True)
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--chat_template_path", type=str, default=None)
    ap.add_argument("--local_files_only", type=int, default=0)

    ap.add_argument("--train_data", type=str, default=None)
    ap.add_argument("--data_config", type=str, default=None)
    ap.add_argument("--image_root", type=str, default="")
    ap.add_argument("--pbv_image_root", type=str, default="")
    ap.add_argument("--default_image_root", type=str, default="")

    ap.add_argument("--system_prompt", type=str, default=None)
    ap.add_argument("--image_handling", type=str, default="native", choices=["native", "stitch", "first"])
    ap.add_argument("--stitch_mode", type=str, default="horizontal", choices=["horizontal", "vertical", "grid"])
    ap.add_argument("--pad", type=int, default=8)
    ap.add_argument("--expected_num_images", type=int, default=2)
    ap.add_argument("--strict_image_count", type=int, default=1)

    ap.add_argument("--max_per_study", type=int, default=2)
    ap.add_argument(
        "--qa_type_priority",
        type=str,
        default="coref_vqa,comparison_vqa,point_vqa,refusal_vqa,aggregated_vqa",
        help="Comma-separated priority order used when --max_per_study > 0.",
    )

    ap.add_argument("--max_length", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--train_mode", type=str, default="lora", choices=["full", "lora", "projector_only"])
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)

    ap.add_argument("--per_device_train_batch_size", type=int, default=1)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=8)
    ap.add_argument("--learning_rate", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--num_train_epochs", type=float, default=1.0)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--logging_steps", type=int, default=10)
    ap.add_argument("--save_steps", type=int, default=500)
    ap.add_argument("--save_total_limit", type=int, default=2)
    ap.add_argument("--dataloader_num_workers", type=int, default=4)

    ap.add_argument("--bf16", type=int, default=1)
    ap.add_argument("--fp16", type=int, default=0)
    ap.add_argument("--tf32", type=int, default=0)
    ap.add_argument("--gradient_checkpointing", type=int, default=1)
    ap.add_argument("--ddp_find_unused_parameters", type=int, default=0)
    ap.add_argument("--deepspeed", type=str, default=None)
    ap.add_argument("--debug_first_batch", type=int, default=0)
    ap.add_argument(
    "--aggregated_vqa_max_samples",
    type=int,
    default=0,
    help="Global cap for aggregated_vqa samples after per-study selection. "
         "0 means no cap.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.tf32 == 1:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    source_configs = load_source_configs(
        data_config=args.data_config,
        train_data=args.train_data,
        image_root=args.image_root,
        pbv_image_root=args.pbv_image_root,
        default_image_root=args.default_image_root,
    )
    samples = load_mixed_samples(source_configs, seed=args.seed)
    if int(os.environ.get("RANK", "0")) == 0:
        print("[DATA] raw mixed sample count =", len(samples))
        print("[DATA] raw source breakdown =", summarize_sources(samples))

    qa_type_priority = [x.strip() for x in args.qa_type_priority.split(",") if x.strip()]
    samples = limit_samples_per_study(
        samples,
        max_per_study=args.max_per_study,
        seed=args.seed,
        qa_type_priority=qa_type_priority,
        aggregated_vqa_max_samples=args.aggregated_vqa_max_samples,
    )
    if int(os.environ.get("RANK", "0")) == 0:
        print("[DATA] after per-study cap =", len(samples))
        print("[DATA] after-cap source breakdown =", summarize_sources(samples))

    processor = AutoProcessor.from_pretrained(
        args.model_name_or_path,
        local_files_only=(args.local_files_only == 1),
    )
    ensure_tokenizer_chat_template(processor.tokenizer, args.model_name_or_path, args.chat_template_path)

    dtype = torch.bfloat16 if args.bf16 == 1 else (torch.float16 if args.fp16 == 1 else None)
    model = LlavaForConditionalGeneration.from_pretrained(
        args.model_name_or_path,
        local_files_only=(args.local_files_only == 1),
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    model = set_stage2_train_mode(
        model,
        train_mode=args.train_mode,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
    enable_input_require_grads_for_checkpointing(model)
    if args.gradient_checkpointing == 1:
        enable_gc_non_reentrant(model)
        model.config.use_cache = False
    print_trainable_summary(model)

    train_ds = Stage2MultiImageSFTDataset(
        samples=samples,
        system_prompt=args.system_prompt,
        image_handling=args.image_handling,
        stitch_mode=args.stitch_mode,
        pad=args.pad,
        expected_num_images=args.expected_num_images,
        strict_image_count=(args.strict_image_count == 1),
    )
    collator = LlavaMedMultiImageDataCollator(
        processor=processor,
        max_length=args.max_length,
        debug_first_batch=(args.debug_first_batch == 1),
        image_handling=args.image_handling,
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_train_epochs=args.num_train_epochs,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=(args.bf16 == 1),
        fp16=(args.fp16 == 1),
        gradient_checkpointing=(args.gradient_checkpointing == 1),
        report_to="none",
        remove_unused_columns=False,
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        dataloader_num_workers=args.dataloader_num_workers,
        ddp_find_unused_parameters=(args.ddp_find_unused_parameters == 1),
        deepspeed=args.deepspeed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=collator,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print(f"Saved: {args.output_dir}")


if __name__ == "__main__":
    main()
