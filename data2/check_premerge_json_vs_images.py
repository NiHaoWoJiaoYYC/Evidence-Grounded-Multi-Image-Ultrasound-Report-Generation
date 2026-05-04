#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_premerge_json_vs_images.py

Purpose:
- For each *pre-merge* dataset JSON (e.g., new_Liver2.json / new_Mammary2.json / new_Thyroid2.json),
  verify that its image_path entries exist in the corresponding dataset image folder.
- Report stats in the SAME style as your merged check:
  - images folder total jpg/jpeg
  - samples
  - referenced_images_total (sum of len(image_path))
  - referenced_images_unique (unique basenames)
Plus:
  - missing_image_refs_total
  - samples_with_missing_images

Assumptions:
- Pre-merge JSON uses structure: {"train":[...], "val":[...], "test":[...]} (or similar).
- Each record has "image_path": ["xxx_1.jpeg","xxx_2.jpeg"] (list or string).
- Images are in folders like Liver_report / Mammary_report / Thyroid_report (or liver/mammary/thyroid).
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple


JPEG_EXTS = {".jpg", ".jpeg"}


def load_json(p: Path) -> Any:
    with p.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def extract_records(obj: Any) -> List[Dict[str, Any]]:
    """
    Support:
    - list of records
    - dict of splits -> list of records
    """
    if isinstance(obj, list):
        return [x for x in obj if isinstance(x, dict)]

    if isinstance(obj, dict):
        out: List[Dict[str, Any]] = []
        for k, v in obj.items():
            if isinstance(v, list):
                for r in v:
                    if not isinstance(r, dict):
                        continue
                    if "split" not in r:
                        r = dict(r)
                        r["split"] = k
                    out.append(r)
        return out

    return []


def normalize_image_list(x: Any) -> List[str]:
    if x is None:
        return []
    if isinstance(x, str):
        return [x]
    if isinstance(x, list):
        return [str(i) for i in x]
    return [str(x)]


def guess_dataset_key(json_path: Path) -> str:
    s = json_path.stem.lower()
    # remove common prefix
    s = s.replace("new_", "")
    # remove trailing digits
    while s and s[-1].isdigit():
        s = s[:-1]
    s = s.strip("_")
    # liver/mammary/thyroid likely appears in stem
    if "liver" in s:
        return "liver"
    if "mammary" in s:
        return "mammary"
    if "thyroid" in s:
        return "thyroid"
    return s or "unknown"


def resolve_image_dir(root: Path, key: str) -> Path:
    """
    Try common folder naming conventions.
    """
    candidates = [
        root / f"{key}_report",
        root / f"{key.capitalize()}_report",
        root / f"{key.capitalize()}_Report",
        root / f"{key.upper()}_report",
        root / key,
        root / key.capitalize(),
    ]
    # special-cased from your screenshot
    if key == "liver":
        candidates = [root / "Liver_report", root / "liver", *candidates]
    if key == "mammary":
        candidates = [root / "Mammary_report", root / "mammary", *candidates]
    if key == "thyroid":
        candidates = [root / "Thyroid_report", root / "thyroid", *candidates]

    for c in candidates:
        if c.exists() and c.is_dir():
            return c
    # fallback: return first (even if missing) for clearer error
    return candidates[0]


def index_images(image_dir: Path, recursive: bool) -> Tuple[Set[str], int]:
    """
    Return:
    - set of basenames for jpg/jpeg
    - total number of jpg/jpeg files (including potential duplicates in subfolders)
    """
    files = image_dir.rglob("*") if recursive else image_dir.glob("*")
    names: Set[str] = set()
    total = 0
    for p in files:
        if not p.is_file():
            continue
        if p.suffix.lower() not in JPEG_EXTS:
            continue
        total += 1
        names.add(p.name)
    return names, total


def compute_stats(records: List[Dict[str, Any]], image_names: Set[str]) -> Dict[str, Any]:
    samples = len(records)
    ref_total = 0
    ref_unique: Set[str] = set()
    missing_total = 0
    samples_with_missing = 0
    missing_examples: List[str] = []

    for r in records:
        imgs = normalize_image_list(r.get("image_path"))
        ref_total += len(imgs)
        any_missing = False
        for im in imgs:
            bn = Path(im).name
            ref_unique.add(bn)
            if bn not in image_names:
                missing_total += 1
                any_missing = True
                if len(missing_examples) < 30:
                    missing_examples.append(bn)
        if any_missing:
            samples_with_missing += 1

    return {
        "samples": samples,
        "referenced_images_total": ref_total,
        "referenced_images_unique": len(ref_unique),
        "missing_image_refs_total": missing_total,
        "samples_with_missing_images": samples_with_missing,
        "missing_examples": missing_examples,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--jsons",
        nargs="+",
        required=True,
        help="Pre-merge json files, e.g. new_Liver2.json new_Mammary2.json new_Thyroid2.json",
    )
    ap.add_argument(
        "--root",
        type=str,
        default=".",
        help="Project root (folders like Liver_report/Mammary_report/Thyroid_report are under this)",
    )
    ap.add_argument(
        "--recursive",
        action="store_true",
        help="Search images recursively under each dataset folder",
    )
    ap.add_argument(
        "--show_split",
        action="store_true",
        help="Also print per-split stats (train/val/test) if split field exists",
    )
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()

    for jp in args.jsons:
        json_path = Path(jp).expanduser().resolve()
        if not json_path.exists():
            print(f"[JSON] {json_path.name}: NOT FOUND")
            continue

        key = guess_dataset_key(json_path)
        image_dir = resolve_image_dir(root, key)

        if not image_dir.exists():
            print(f"[JSON] {json_path.name}")
            print(f"[Images] folder (guessed) = {image_dir}  -> NOT FOUND\n")
            continue

        image_names, img_total = index_images(image_dir, args.recursive)

        obj = load_json(json_path)
        records = extract_records(obj)

        # overall stats
        st = compute_stats(records, image_names)

        print(f"[Images] folder = {image_dir}")
        print(f"[Images] total jpg/jpeg files = {img_total}")
        print(f"[Images] unique basenames = {len(image_names)}\n")

        print(f"[JSON] {json_path.name}")
        print(f"  samples = {st['samples']}")
        print(f"  referenced_images_total = {st['referenced_images_total']}")
        print(f"  referenced_images_unique = {st['referenced_images_unique']}")
        print(f"  missing_image_refs_total = {st['missing_image_refs_total']}")
        print(f"  samples_with_missing_images = {st['samples_with_missing_images']}")

        if st["missing_examples"]:
            print("  missing_examples(first_30) =")
            for m in st["missing_examples"]:
                print(f"    - {m}")

        print()

        # per-split stats (optional)
        if args.show_split:
            by_split: Dict[str, List[Dict[str, Any]]] = {}
            for r in records:
                sp = str(r.get("split", "unknown")).lower()
                by_split.setdefault(sp, []).append(r)

            for sp, recs in sorted(by_split.items(), key=lambda x: x[0]):
                sps = compute_stats(recs, image_names)
                print(f"  [Split: {sp}] samples={sps['samples']}, "
                      f"ref_total={sps['referenced_images_total']}, "
                      f"ref_unique={sps['referenced_images_unique']}, "
                      f"missing_refs={sps['missing_image_refs_total']}, "
                      f"samples_missing={sps['samples_with_missing_images']}")
            print()


if __name__ == "__main__":
    main()
