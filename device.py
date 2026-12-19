"""Device selection for the optional PyTorch (GPU) path.

The original model is numpy-only and remains the CPU reference path.
This module is deliberately importable without PyTorch installed:
torch is imported lazily, only when a device actually has to be
resolved.  That keeps `python3 predict.py` / `train.py` working on a
numpy-only machine exactly as before.

Device names:
    auto  single NVIDIA CUDA GPU (cuda:0) if PyTorch with CUDA is
          available, otherwise CPU (the numpy path in the CLIs)
    cpu   CPU (in the CLIs: the original numpy path)
    torch-cpu  PyTorch on CPU (same equations/weights; mainly for
          testing the GPU code path on a machine without a GPU)
    cuda  a single NVIDIA CUDA GPU (cuda:0); an error, never a silent
          CPU fallback, when no CUDA GPU / CUDA PyTorch is present
    cuda:N  that specific GPU (still single-GPU; no data parallel)
"""

import glob
import os
import sys

__all__ = ["cuda_available", "resolve_device", "use_torch_path"]


def _import_torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on env
        raise RuntimeError(
            "PyTorch is not installed, so the GPU path is unavailable. "
            "Install a CUDA build of PyTorch (see requirements-gpu.txt), "
            "or use --device cpu for the original numpy path."
        ) from exc
    return torch


def cuda_available():
    """True only if PyTorch is installed and sees a CUDA GPU."""
    # Fast negative, so the default `--device auto` on a CPU-only
    # machine does not pay a PyTorch import before falling back to
    # the original numpy path: no visible CUDA device means no CUDA.
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() in ("", "-1") \
            and "CUDA_VISIBLE_DEVICES" in os.environ:
        return False
    if sys.platform.startswith("linux") and not glob.glob("/dev/nvidia[0-9]*"):
        return False
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def resolve_device(name="auto"):
    """Resolve 'auto'/'cpu'/'cuda'/'cuda:N' to a torch.device.

    Requesting CUDA explicitly on a machine without it raises
    RuntimeError rather than silently falling back to CPU.
    """
    torch = _import_torch()
    name = str(name).lower()
    if name == "torch-cpu":
        return torch.device("cpu")
    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested (--device cuda) but no NVIDIA CUDA "
                "GPU is available to PyTorch on this machine "
                f"(torch {torch.__version__}, "
                "torch.cuda.is_available() = False). "
                "Use --device auto or --device cpu instead."
            )
        if device.index is None:
            device = torch.device("cuda:0")
        elif device.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA device cuda:{device.index} was requested but only "
                f"{torch.cuda.device_count()} GPU(s) are visible."
            )
    elif device.type != "cpu":
        raise ValueError(f"unsupported device: {name!r} (use auto/cpu/cuda)")
    return device


def use_torch_path(name="auto"):
    """Whether a CLI should take the PyTorch path for `name`.

    auto -> torch only when a CUDA GPU is actually present, so the
            default behaviour (and exact numerics) on CPU-only
            machines stays the original numpy path.
    cpu  -> False (original numpy path, bit-for-bit the old results)
    cuda -> True (resolve_device then errors if CUDA is unavailable)
    """
    name = str(name).lower()
    if name == "cpu":
        return False
    if name == "auto":
        return cuda_available()
    if name in ("cuda", "torch-cpu") or name.startswith("cuda:"):
        return True
    raise ValueError(
        f"unsupported device: {name!r} (use auto/cpu/torch-cpu/cuda)")
