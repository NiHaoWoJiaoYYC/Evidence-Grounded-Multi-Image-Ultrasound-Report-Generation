#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dedup_llava_merged.py

对合并后的 LLaVA 多图数据做去重（保留 multi-image list 不变）。
默认去重键：同一组图片(按 basename 归一化，可选是否考虑顺序) + 相同 gpt 输出文本。
并支持跨 split 去重，默认优先保留 train，其次 val，再次 test，避免数据泄漏。

输入: llava_merged.json (list[dict])
可选: 同时生成 llava_train.json / llava_val.json / llava_test.json（去重后）

用法示例：
  python dedup_llava_merged.py \
    --in llava_merged.json \
    --out llava_merged_dedup.json \
    --write_by_split

更强/更弱的去重：
  --mode image            仅按图片集合去重（更激进）
  --mode image+answer     图片集合 + answer 去重（默认）
  --mode exact            对整个样本（去掉 id 后）做“完全一致”去重（最保守）
  --order_sensitive       图片顺序敏感（默认不敏感，能抓住 [a,b] 与 [b,a] 的重复）
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional


def load_json(p: Path) -> Any:
    with p.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def save_json(obj: Any, p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def norm_text(s: Any) -> str:
    if s is None:
        return ""
    t = str(s)
    # 轻量归一：去掉首尾空白，把连续空白压缩为单个空格
    return " ".join(t.strip().split())


def get_answer(item: Dict[str, Any]) -> str:
    conv = item.get("conversations", [])
    if isinstance(conv, list):
        for m in conv:
            if isinstance(m, dict) and m.get("from") == "gpt":
                return norm_text(m.get("value", ""))
    return ""


def get_images(item: Dict[str, Any]) -> List[str]:
    imgs = item.get("image", [])
    if isinstance(imgs, str):
        return [imgs]
    if isinstance(imgs, list):
        return [str(x) for x in imgs]
    return []


def images_key(images: List[str], order_sensitive: bool) -> Tuple[str, ...]:
    # 用 basename 做归一化，避免不同相对路径导致 key 不一致
    bases = [Path(x).name for x in images]
    if order_sensitive:
        return tuple(bases)
    return tuple(sorted(bases))


def item_key(
    item: Dict[str, Any],
    mode: str,
    order_sensitive: bool,
) -> Tuple[Any, ...]:
    imgs = images_key(get_images(item), order_sensitive)
    if mode == "image":
        return (imgs,)
    if mode == "image+answer":
        return (imgs, get_answer(item))
    if mode == "image+answer+label":
        return (imgs, get_answer(item), item.get("labels", None))
    if mode == "id":
        return (str(item.get("id", "")),)
    if mode == "exact":
        # 去掉 id 后做全字段一致性去重（保守）
        x = dict(item)
        x.pop("id", None)
        # JSON 序列化成稳定字符串作为 key
        return (json.dumps(x, ensure_ascii=False, sort_keys=True),)
    raise ValueError(f"Unknown mode: {mode}")


def split_rank(split: Any, priority: List[str]) -> int:
    s = str(split or "").lower()
    if s in priority:
        return priority.index(s)
    return len(priority)  # 未知 split 放最后


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Input merged json, e.g. llava_merged.json")
    ap.add_argument("--out", required=True, help="Output dedup json, e.g. llava_merged_dedup.json")
    ap.add_argument(
        "--mode",
        default="image+answer",
        choices=["image", "image+answer", "image+answer+label", "id", "exact"],
        help="Dedup key mode",
    )
    ap.add_argument("--order_sensitive", action="store_true", help="Treat image order as significant")
    ap.add_argument(
        "--priority",
        nargs="+",
        default=["train", "val", "test"],
        help="When duplicates across splits exist, keep earlier split by this priority list",
    )
    ap.add_argument("--write_by_split", action="store_true", help="Also write llava_train/val/test after dedup")
    ap.add_argument(
        "--removed_log",
        default="",
        help="Optional path to save removed items (json list). Example: removed.json",
    )
    args = ap.parse_args()

    in_path = Path(args.inp).resolve()
    data = load_json(in_path)
    if not isinstance(data, list):
        raise TypeError("Expected input to be a list (LLaVA-style).")

    kept_by_key: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    removed: List[Dict[str, Any]] = []
    dup_cross_split = 0

    for item in data:
        if not isinstance(item, dict):
            continue

        k = item_key(item, args.mode, args.order_sensitive)
        if k not in kept_by_key:
            kept_by_key[k] = item
            continue

        # 已有同 key：按 split 优先级决定保留哪个
        prev = kept_by_key[k]
        prev_rank = split_rank(prev.get("split"), args.priority)
        curr_rank = split_rank(item.get("split"), args.priority)

        if prev.get("split") != item.get("split"):
            dup_cross_split += 1

        if curr_rank < prev_rank:
            # 当前更优：替换
            removed.append(prev)
            kept_by_key[k] = item
        else:
            removed.append(item)

    deduped = list(kept_by_key.values())

    out_path = Path(args.out).resolve()
    save_json(deduped, out_path)

    if args.write_by_split:
        by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
        for x in deduped:
            sp = str(x.get("split") or "train").lower()
            by_split.setdefault(sp, []).append(x)

        base = out_path.parent
        save_json(by_split.get("train", []), base / "llava_train_dedup.json")
        save_json(by_split.get("val", []), base / "llava_val_dedup.json")
        save_json(by_split.get("test", []), base / "llava_test_dedup.json")

    if args.removed_log:
        save_json(removed, Path(args.removed_log).resolve())

    # summary
    print(f"Input samples:  {len(data)}")
    print(f"Output samples: {len(deduped)}")
    print(f"Removed:        {len(removed)}")
    print(f"Mode:           {args.mode}")
    print(f"OrderSensitive: {args.order_sensitive}")
    print(f"Cross-split dups encountered: {dup_cross_split}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
