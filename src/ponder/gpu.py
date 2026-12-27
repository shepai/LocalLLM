"""How much GPU memory there is, and whether a set of models fits in it.

When models don't fit together, Ollama keeps swapping them in and out of VRAM, or runs part of a
model on the CPU. Both are slow. SHEP uses these estimates to share one model between roles when
two wouldn't fit, and to warn when a model is spilling onto the CPU.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from functools import lru_cache
from typing import Dict, Iterable, Optional

GB = 1024 ** 3

# Download sizes (≈ VRAM for the weights) of the default models, for estimates before they're pulled.
KNOWN_SIZES_GB: Dict[str, float] = {
    "qwen3:1.7b": 1.4, "qwen3:4b": 2.5, "qwen3:8b": 5.2, "qwen3:14b": 9.3, "qwen3:30b": 19.0,
    "qwen3-coder:30b": 19.0, "qwen2.5-coder:7b": 4.7, "qwen3-vl:4b": 3.3, "qwen3-vl:8b": 6.1,
    "nomic-embed-text": 0.3,
    "qwen4:35b-a3b": 37.0, "qwen3.8:27b": 19.0, "qwen3.5:9b": 7.6, "qwen3.5:4b": 4.0, "qwen3.5:2b": 3.1,
    "gemma4:12b": 8.0, "mimo-v2.6:9b": 6.6, "qwen2.5-coder:14b": 9.0,
}


@lru_cache(maxsize=1)
def detect_vram_gb() -> Optional[float]:
    """Total VRAM of the biggest NVIDIA GPU, in GB. None if there's no NVIDIA GPU or no nvidia-smi.
    Override with SHEP_VRAM_GB (e.g. for AMD or Apple machines)."""
    env = os.environ.get("SHEP_VRAM_GB")
    if env:
        try:
            return float(env)
        except ValueError:
            pass
    exe = shutil.which("nvidia-smi")
    if not exe and sys.platform.startswith("win"):
        candidate = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe")
        exe = candidate if os.path.exists(candidate) else None
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5)
        values = [float(v) for v in out.stdout.split() if v.replace(".", "", 1).isdigit()]
        return max(values) / 1024 if values else None   # MiB -> GiB
    except Exception:
        return None


def model_gb(name: str, sizes: Optional[Dict[str, int]] = None) -> Optional[float]:
    if sizes:
        for key in (name, f"{name}:latest"):
            if key in sizes and sizes[key]:
                return sizes[key] / GB
    return KNOWN_SIZES_GB.get(name)


def context_gb(weights_gb: float, num_ctx: int) -> float:
    """Rough (generous) KV-cache size for a model of this size at this context length (f16 cache)."""
    return weights_gb * num_ctx / 36_000


def need_gb(models: Iterable[str], num_ctx: int, sizes: Optional[Dict[str, int]] = None) -> Optional[float]:
    """VRAM needed to keep all these models loaded at once (None if any size is unknown)."""
    total = 0.0
    for name in dict.fromkeys(m for m in models if m):
        w = model_gb(name, sizes)
        if w is None:
            return None
        total += w + context_gb(w, num_ctx) + 0.4   # + runtime overhead
    return total


def fits(models: Iterable[str], num_ctx: int, vram_gb: Optional[float],
         sizes: Optional[Dict[str, int]] = None) -> Optional[bool]:
    if vram_gb is None:
        return None
    need = need_gb(models, num_ctx, sizes)
    return None if need is None else need <= vram_gb * 0.95
