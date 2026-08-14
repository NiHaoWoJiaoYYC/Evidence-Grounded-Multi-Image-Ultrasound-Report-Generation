#!/usr/bin/env python3
"""Lightweight preflight checks for a CAMEO environment."""

from __future__ import annotations

import importlib.util
import os
import platform
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"").strip("'")
        os.environ.setdefault(key, value)


def path_from_env(name: str, default: str) -> Path:
    value = Path(os.environ.get(name, default)).expanduser()
    return value if value.is_absolute() else ROOT / value


def main() -> int:
    load_dotenv(ROOT / ".env")

    print("CAMEO preflight")
    print(f"  repository : {ROOT}")
    print(f"  python     : {platform.python_version()} ({sys.executable})")
    print(f"  platform   : {platform.platform()}")

    errors: list[str] = []
    warnings: list[str] = []

    if sys.version_info < (3, 10):
        errors.append("Python 3.10 or newer is required by the public environment.")

    packages = ["torch", "transformers", "peft", "accelerate", "PIL"]
    for package in packages:
        found = importlib.util.find_spec(package) is not None
        print(f"  package    : {package:<14} {'ok' if found else 'missing'}")
        if not found:
            errors.append(f"Missing Python package: {package}")

    if importlib.util.find_spec("torch") is not None:
        import torch

        print(f"  torch      : {torch.__version__}")
        print(f"  cuda       : {'available' if torch.cuda.is_available() else 'not available'}")
        if torch.cuda.is_available():
            print(f"  gpu count  : {torch.cuda.device_count()}")
        else:
            warnings.append("CUDA is unavailable; 7B training will not be practical on CPU.")

    configs = {
        "STAGE1_DATA_CONFIG": "configs/data/stage1_sources.json",
        "STAGE2_DATA_CONFIG": "configs/data/stage2_sources.json",
        "STAGE2_WARMUP_DATA_CONFIG": "configs/data/stage2_multi_warmup_sources.json",
        "STAGE2_MULTI_DATA_CONFIG": "configs/data/stage2_multi_sources.json",
    }
    for name, default in configs.items():
        path = path_from_env(name, default)
        exists = path.is_file()
        print(f"  config     : {name:<32} {'ok' if exists else 'missing'}")
        if not exists:
            try:
                shown = path.relative_to(ROOT)
            except ValueError:
                shown = path
            warnings.append(f"Create {shown} from its .example.json template.")

    if not (ROOT / ".env").exists():
        warnings.append(".env is missing; copy .env.example to .env and edit local paths.")

    if warnings:
        print("\nWarnings:")
        for item in warnings:
            print(f"  - {item}")

    if errors:
        print("\nErrors:")
        for item in errors:
            print(f"  - {item}")
        return 1

    print("\nPreflight completed without blocking errors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

