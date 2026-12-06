"""Shared utilities: determinism, Colab GPU/AMP detection, YAML configs, and checkpoint I/O."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch seeds for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def load_config(path: str | Path, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Load YAML configuration and optionally merge dotted key overrides."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if overrides:
        for dotted_key, value in overrides.items():
            if value is None:
                continue
            keys = dotted_key.split(".")
            node = cfg
            for k in keys[:-1]:
                node = node.setdefault(k, {})
            node[keys[-1]] = value
    return cfg


def resolve_device_and_amp(amp_dtype: str = "auto") -> tuple[torch.device, Optional[torch.dtype]]:
    """Detect best available device and mixed-precision dtype (bf16 on A100/L4, fp16 on T4)."""
    if not torch.cuda.is_available():
        return torch.device("cpu"), None

    device = torch.device("cuda")
    if amp_dtype == "none":
        return device, None
    if amp_dtype == "bf16":
        return device, torch.bfloat16
    if amp_dtype == "fp16":
        return device, torch.float16

    # Auto mode: prefer bfloat16 on Ampere/Ada/Hopper GPUs (A100, L4, H100) for numerical stability
    if torch.cuda.is_bf16_supported():
        return device, torch.bfloat16
    return device, torch.float16


def describe_hardware() -> Dict[str, Any]:
    """Return hardware summary (useful for Colab logs & reproducibility)."""
    info: Dict[str, Any] = {
        "cuda_available": torch.cuda.is_available(),
        "torch_version": torch.__version__,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            {
                "gpu_name": props.name,
                "vram_gb": round(props.total_memory / (1024**3), 2),
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            }
        )
    return info


def ensure_dir(path: str | Path) -> Path:
    """Create directory if missing and return Path object."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(data: Any, path: str | Path) -> None:
    """Write JSON atomically so Colab disconnects never leave half-written files."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, p)


def save_checkpoint(state: Dict[str, Any], path: str | Path) -> None:
    """Save PyTorch checkpoint atomically (safe for Google Drive mounts)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, p)
