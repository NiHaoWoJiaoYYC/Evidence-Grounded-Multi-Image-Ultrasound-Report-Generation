#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
count_llava_stats.py
Count:
1) number of samples in each JSON file (4 jsons)
2) total number of merged images in a folder (jpg/jpeg)

Also prints:
- total referenced images (sum of len(item["image"]))
- unique referenced image files (by basename)
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Set


def load_json(p: Path) -> Any:
    with p.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def normalize_samples(obj: Any) -> List[Dict[str, Any]]:
    # Expect list for LLaVA; but support dict {train/val/test: [...]}
    if isinstance(obj, list):
        return [x for x in obj if isinstance(x, dict)]
    if isinstance(obj, dict):
        out: List[Dict[str, Any]] = []
        for v in obj.values():
            if isinstance(v, list):
                out.extend([x for x in v if isinstance(x, dict)])
        return out
    return []


def count_images_in_dir(image_dir: Path) -> int:
    exts = {".jpg", ".jpeg"}
    n = 0
    for p in image_dir.iterdir():
        if p.is_file() and p.suffix.lower() in exts:
            n += 1
    return n


def referenced_images(samples: List[Dict[str, Any]]) -> (int, Set[str]):
    total_refs = 0
    uniq: Set[str] = set()
    for s in samples:
        imgs = s.get("image", [])
        if isinstance(imgs, str):
            imgs = [imgs]
        if not isinstance(imgs, list):
            continue
        total_refs += len(imgs)
        for x in imgs:
            try:
                uniq.add(Path(str(x)).name)  # basename only
            except Exception:
                pass
    return total_refs, uniq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--jsons",
        nargs="+",
        default=["llava_merged.json", "US_train.json", "US_val.json", "US_test.json"],
        help="Four JSON files to count (default: merged/train/val/test)",
    )
    ap.add_argument("--image_dir", type=str, default="US_image", help="Merged image folder")
    args = ap.parse_args()

    image_dir = Path(args.image_dir).resolve()
    if not image_dir.exists():
        raise FileNotFoundError(f"image_dir not found: {image_dir}")

    print(f"[Images] folder = {image_dir}")
    print(f"[Images] total jpg/jpeg files = {count_images_in_dir(image_dir)}\n")

    for jp in args.jsons:
        p = Path(jp).resolve()
        if not p.exists():
            print(f"[JSON] {p.name}: NOT FOUND")
            continue

        obj = load_json(p)
        samples = normalize_samples(obj)
        n_samples = len(samples)
        total_refs, uniq = referenced_images(samples)

        print(f"[JSON] {p.name}")
        print(f"  samples = {n_samples}")
        print(f"  referenced_images_total = {total_refs}")
        print(f"  referenced_images_unique = {len(uniq)}\n")


if __name__ == "__main__":
    main()
