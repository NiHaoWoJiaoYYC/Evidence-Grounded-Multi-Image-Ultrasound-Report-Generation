#!/usr/bin/env python3
# merge_us_images.py
# Collect JPEG/JPG images from liver/mammary/thyroid folders into one folder: US_image

from __future__ import annotations
import argparse
import shutil
from pathlib import Path


def is_jpeg(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in {".jpeg", ".jpg"}


def unique_target_path(out_dir: Path, base_name: str) -> Path:
    """
    Avoid overwriting if different sources have same filename.
    """
    candidate = out_dir / base_name
    if not candidate.exists():
        return candidate

    stem = Path(base_name).stem
    suffix = Path(base_name).suffix
    i = 1
    while True:
        cand = out_dir / f"{stem}__{i}{suffix}"
        if not cand.exists():
            return cand
        i += 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default=".", help="Project root directory")
    ap.add_argument(
        "--src",
        nargs="+",
        default=["Liver_report", "Mammary_report", "Thyroid_report", "liver", "mammary", "thyroid"],
        help="Source folders (under root). Non-existing ones will be skipped.",
    )
    ap.add_argument("--out", type=str, default="US_image", help="Output folder name (under root)")
    ap.add_argument("--move", action="store_true", help="Move instead of copy")
    ap.add_argument("--recursive", action="store_true", help="Search recursively in each source folder")
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    out_dir = root / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for src_name in args.src:
        src_dir = root / src_name
        if not src_dir.exists() or not src_dir.is_dir():
            continue

        iterator = src_dir.rglob("*") if args.recursive else src_dir.glob("*")
        for p in iterator:
            if not is_jpeg(p):
                continue

            # keep original filename, but prefix with source folder to reduce collisions
            prefixed_name = f"{src_dir.name}__{p.name}"
            dst = unique_target_path(out_dir, prefixed_name)

            if args.move:
                shutil.move(str(p), str(dst))
            else:
                shutil.copy2(p, dst)

            total += 1

    print(f"Done. Collected {total} JPEG/JPG images into: {out_dir}")


if __name__ == "__main__":
    main()
