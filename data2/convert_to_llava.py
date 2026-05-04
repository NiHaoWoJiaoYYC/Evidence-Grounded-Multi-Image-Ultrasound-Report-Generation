#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
from typing import Any, Dict, List, Optional


DEFAULT_INSTRUCTION_ZH = "请根据该超声图像，生成检查所见的文字描述。\n<image>"
DEFAULT_INSTRUCTION_EN = "Describe the ultrasound image.\n<image>"


def load_json(path: str) -> Dict[str, Any]:
    # handle possible BOM with utf-8-sig
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def save_jsonl_or_json(data: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def resolve_existing_images(image_root: str, names: List[str]) -> List[str]:
    """
    Keep only images that exist on disk. Also try a few common fallbacks.
    """
    existing = []
    for n in names:
        cand = [n]

        base, ext = os.path.splitext(n)
        if ext:
            cand += [base + ext.lower(), base + ext.upper()]
        else:
            cand += [n + ".jpg", n + ".jpeg", n + ".png", n + ".JPG", n + ".JPEG", n + ".PNG"]

        # some datasets may mix .jpg/.jpeg
        cand += [base + ".jpg", base + ".jpeg", base + ".png", base + ".JPG", base + ".JPEG", base + ".PNG"]

        found = None
        for c in cand:
            p = os.path.join(image_root, c)
            if os.path.isfile(p):
                found = c
                break
        if found is not None:
            existing.append(found)
    return existing


def to_llava_samples(
    raw: Dict[str, Any],
    split: str,
    image_root: str,
    mode: str,
    instruction: str,
    skip_missing: bool,
    add_label_field: bool,
) -> List[Dict[str, Any]]:
    assert split in raw, f"Split '{split}' not found in input json."
    items = raw[split]
    out: List[Dict[str, Any]] = []

    for ex in items:
        uid = ex.get("uid")
        finding = ex.get("finding", "")
        image_list = ex.get("image_path", [])

        if not isinstance(image_list, list):
            image_list = [image_list]

        existing = resolve_existing_images(image_root, image_list) if image_root else image_list

        if skip_missing and (not existing):
            continue

        label = ex.get("labels", None)

        if mode == "first":
            img = existing[0] if existing else image_list[0]
            sample = {
                "id": str(uid),
                "image": img,
                "conversations": [
                    {"from": "human", "value": instruction},
                    {"from": "gpt", "value": finding},
                ],
            }
            if add_label_field:
                sample["label"] = label
                sample["split"] = split
            out.append(sample)

        elif mode == "explode":
            # one sample per image, stable for llava-med-v1.5 single-image pipelines
            imgs = existing if existing else image_list
            for i, img in enumerate(imgs):
                sample = {
                    "id": f"{uid}_{i}",
                    "image": img,
                    "conversations": [
                        {"from": "human", "value": instruction},
                        {"from": "gpt", "value": finding},
                    ],
                }
                if add_label_field:
                    sample["label"] = label
                    sample["split"] = split
                out.append(sample)

        elif mode == "multi":
            # keep multiple images in one sample (requires your training code to support image=list and multiple <image>)
            imgs = existing if existing else image_list
            if skip_missing and (not imgs):
                continue
            prompt = instruction.replace("<image>", "") + ("\n" + "<image>" * len(imgs))
            sample = {
                "id": str(uid),
                "image": imgs,  # list
                "conversations": [
                    {"from": "human", "value": prompt},
                    {"from": "gpt", "value": finding},
                ],
            }
            if add_label_field:
                sample["label"] = label
                sample["split"] = split
            out.append(sample)

        else:
            raise ValueError(f"Unknown mode: {mode}")

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to your raw json.")
    ap.add_argument("--output", required=True, help="Path to output llava-style json.")
    ap.add_argument("--image_root", default="", help="Folder containing images referenced by image_path.")
    ap.add_argument("--split", default="train", choices=["train", "val", "test", "all"], help="Which split to convert.")
    ap.add_argument("--mode", default="explode", choices=["first", "explode", "multi"],
                    help="first=use first image only; explode=one sample per image; multi=keep list of images.")
    ap.add_argument("--lang", default="zh", choices=["zh", "en"], help="Instruction language.")
    ap.add_argument("--instruction", default="", help="Override instruction (must include <image> for single-image modes).")
    ap.add_argument("--skip_missing", action="store_true", help="Skip samples whose images are missing on disk.")
    ap.add_argument("--add_label_field", action="store_true", help="Keep label/split fields in output.")
    args = ap.parse_args()

    raw = load_json(args.input)

    if args.instruction:
        instruction = args.instruction
    else:
        instruction = DEFAULT_INSTRUCTION_ZH if args.lang == "zh" else DEFAULT_INSTRUCTION_EN

    splits = ["train", "val", "test"] if args.split == "all" else [args.split]

    all_out: List[Dict[str, Any]] = []
    for sp in splits:
        all_out.extend(
            to_llava_samples(
                raw=raw,
                split=sp,
                image_root=args.image_root,
                mode=args.mode,
                instruction=instruction,
                skip_missing=args.skip_missing,
                add_label_field=args.add_label_field,
            )
        )

    save_jsonl_or_json(all_out, args.output)
    print(f"Saved {len(all_out)} samples to: {args.output}")


if __name__ == "__main__":
    main()
