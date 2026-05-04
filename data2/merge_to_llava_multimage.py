#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
merge_to_llava_multimage.py

Goal:
1) Merge new_Liver2.json / new_Mammary2.json / new_Thyroid2.json
2) Resolve each sample's image_path so filenames match the images already in the merged folder (e.g., US_image/)
3) Export LLaVA-compatible training format, keeping multi-image (image is a LIST)

Input JSON example:
{
  "train": [
    {"uid": 220987, "finding": "...", "image_path": ["220987_1.jpeg","220987_2.jpeg"], "labels": 1, "split":"train"},
    ...
  ],
  "val": [...],
  "test": [...]
}

Output (LLaVA style, list of dict):
{
  "id": "liver_220987",
  "image": ["US_image/xxx.jpeg", "US_image/yyy.jpeg"],
  "conversations": [
    {"from":"human","value":"...\\n<image>\\n<image>"},
    {"from":"gpt","value":"...finding..."}
  ],
  "source": "liver",
  "labels": 1,
  "split": "train"
}
"""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def index_images(image_dir: Path) -> Dict[str, str]:
    """
    Build filename -> relative path (posix) mapping under image_dir.
    Only index .jpg/.jpeg (case-insensitive).
    """
    exts = {".jpg", ".jpeg"}
    mapping: Dict[str, str] = {}
    for p in image_dir.iterdir():
        if not p.is_file():
            continue
        if p.suffix.lower() not in exts:
            continue
        mapping[p.name] = p.as_posix()
    return mapping


def possible_prefixed_names(ds: str, name: str) -> List[str]:
    """
    Try to match different naming conventions produced by your image-merge script.
    Example: Liver_report__220987_1.jpeg, liver__220987_1.jpeg, etc.
    """
    ds_variants = [
        ds,
        ds.lower(),
        ds.upper(),
        f"{ds}_report",
        f"{ds.lower()}_report",
        f"{ds.capitalize()}_report",
        f"{ds.capitalize()}_Report",
    ]
    out = []
    for v in ds_variants:
        out.append(f"{v}__{name}")
    return out


def resolve_one_image_name(
    raw_name: str,
    ds: str,
    img_index: Dict[str, str],
    image_dir_name_in_json: str,
) -> Optional[str]:
    """
    Return the path that should be written into LLaVA json, e.g. "US_image/xxx.jpeg".
    If not found, return None.
    """
    # 1) exact match
    if raw_name in img_index:
        return f"{image_dir_name_in_json}/{raw_name}"

    # 2) try prefixed variants (if you previously merged images with prefix)
    for cand in possible_prefixed_names(ds, raw_name):
        if cand in img_index:
            return f"{image_dir_name_in_json}/{cand}"

    return None


def normalize_dataset_name_from_json_filename(p: Path) -> str:
    """
    new_Liver2.json -> liver
    new_Mammary2.json -> mammary
    new_Thyroid2.json -> thyroid
    """
    stem = p.stem  # new_Liver2
    s = stem.replace("new_", "")
    # remove trailing digits
    while s and s[-1].isdigit():
        s = s[:-1]
    return s.strip("_").lower()


def extract_records(data: Any) -> List[Dict[str, Any]]:
    """
    Accept either:
    - dict with keys train/val/test -> lists
    - list -> records
    Return a flat list; keep record['split'] if present, else infer key name.
    """
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        out: List[Dict[str, Any]] = []
        for k, v in data.items():
            if isinstance(v, list):
                for r in v:
                    if isinstance(r, dict) and "split" not in r:
                        r = dict(r)
                        r["split"] = k
                    out.append(r)
        return out
    raise TypeError(f"Unsupported JSON top-level type: {type(data)}")


def build_prompt(instruction: str, n_images: int) -> str:
    # Use one <image> token per image to preserve multi-image alignment in LLaVA-style training.
    tokens = "\n".join(["<image>"] * max(1, n_images))
    if instruction.endswith("<image>"):
        # If user gives an instruction ending with <image>, replace it with repeated tokens
        base = instruction[:-len("<image>")].rstrip()
        return f"{base}\n{tokens}"
    return f"{instruction.rstrip()}\n{tokens}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--jsons",
        nargs="+",
        required=True,
        help="Input json files, e.g. new_Liver2.json new_Mammary2.json new_Thyroid2.json",
    )
    ap.add_argument(
        "--image_dir",
        type=str,
        default="US_image",
        help="Merged images folder (contains jpg/jpeg)",
    )
    ap.add_argument(
        "--out",
        type=str,
        default="llava_merged.json",
        help="Output merged LLaVA json path",
    )
    ap.add_argument(
        "--instruction",
        type=str,
        default="请根据以下超声图像，生成检查所见的文字描述。",
        help="Human prompt (will append <image> tokens automatically).",
    )
    ap.add_argument(
        "--write_by_split",
        action="store_true",
        help="Also write llava_train.json / llava_val.json / llava_test.json alongside --out",
    )
    args = ap.parse_args()

    image_dir = Path(args.image_dir).resolve()
    if not image_dir.exists():
        raise FileNotFoundError(f"image_dir not found: {image_dir}")

    # Use folder name in json paths (relative), not absolute disk path.
    image_dir_name_in_json = Path(args.image_dir).name

    img_index = index_images(image_dir)

    merged: List[Dict[str, Any]] = []
    missing: List[Tuple[str, str, str]] = []  # (dataset, uid, raw_image_name)

    for jp in args.jsons:
        json_path = Path(jp).resolve()
        data = load_json(json_path)
        ds = normalize_dataset_name_from_json_filename(json_path)  # liver/mammary/thyroid
        records = extract_records(data)

        for r in records:
            if not isinstance(r, dict):
                continue
            uid = str(r.get("uid", "unknown"))
            finding = r.get("finding", "")
            raw_imgs = r.get("image_path", [])
            if not isinstance(raw_imgs, list):
                raw_imgs = [raw_imgs]

            resolved_imgs: List[str] = []
            for raw_name in raw_imgs:
                raw_name = str(raw_name)
                resolved = resolve_one_image_name(raw_name, ds, img_index, image_dir_name_in_json)
                if resolved is None:
                    missing.append((ds, uid, raw_name))
                else:
                    resolved_imgs.append(resolved)

            if missing and len(resolved_imgs) != len(raw_imgs):
                # Skip incomplete sample (avoid crashing training later)
                continue

            prompt = build_prompt(args.instruction, len(resolved_imgs))

            # Ensure unique id across datasets
            sample_id = f"{ds}_{uid}"

            item = {
                "id": sample_id,
                "image": resolved_imgs,  # keep multi-image list
                "conversations": [
                    {"from": "human", "value": prompt},
                    {"from": "gpt", "value": str(finding)},
                ],
                # keep extra metadata (optional; harmless for most loaders)
                "source": ds,
                "labels": r.get("labels", None),
                "split": r.get("split", None),
            }
            merged.append(item)

    out_path = Path(args.out).resolve()
    save_json(merged, out_path)

    # Optional: write split files
    if args.write_by_split:
        by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
        for x in merged:
            sp = (x.get("split") or "train").lower()
            if sp not in by_split:
                by_split[sp] = []
            by_split[sp].append(x)

        base_dir = out_path.parent
        save_json(by_split.get("train", []), base_dir / "llava_train.json")
        save_json(by_split.get("val", []), base_dir / "llava_val.json")
        save_json(by_split.get("test", []), base_dir / "llava_test.json")

    # Print missing report
    if missing:
        print(f"[WARN] Missing {len(missing)} image references. Skipped those samples.")
        # Print first few to help debug
        for ds, uid, img in missing[:30]:
            print(f"  - dataset={ds} uid={uid} image={img}")
        print("Tip: If your merged images were renamed with prefixes, this script already tries ds__name patterns.")
    else:
        print(f"Done. Wrote {len(merged)} samples to: {out_path}")


if __name__ == "__main__":
    main()
