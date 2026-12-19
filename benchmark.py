"""Batch-wise benchmark + GPU memory measurement (PyTorch path).

Run on an NVIDIA GPU machine for real GPU numbers:
    python benchmark.py --device cuda
On a CPU-only machine `--device auto` benchmarks the CPU (PyTorch CPU
path) and reports gpu_memory as null; it never fabricates GPU
figures.  FP32 throughout (no autocast / half precision).

Default mode is inference (forward pass over a `--seq-len` window,
input already resident on the device).  `--mode train` measures a
full training step per batch (forward + backward + Adam step) and,
on CUDA, the correspondingly larger peak GPU memory.

Weights default to the published `weights.npz`; the same .npz file
the numpy model uses.
"""

import argparse
import json
import time

import torch

from device import resolve_device
from model_torch import TorchPhysicalGRU, ensure_fp32


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def gpu_memory(device):
    """GPU memory in MiB, or None on CPU (never estimated here)."""
    if device.type != "cuda":
        return None
    return {
        "allocated_mib": torch.cuda.memory_allocated(device) / 2**20,
        "reserved_mib": torch.cuda.memory_reserved(device) / 2**20,
        "max_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "device_name": torch.cuda.get_device_name(device),
    }


def benchmark(model, device, batch_sizes=(1, 8, 32, 128, 512),
              warmup=3, repeats=20, seq_len=32, mode="inference"):
    """Time `repeats` batches at each batch size; return a list of rows."""
    if mode not in ("inference", "train"):
        raise ValueError(f"unknown mode: {mode!r}")
    state_dim = model.config["state_dim"]
    optimizer = None
    if mode == "train":
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    else:
        model.eval()
    rows = []
    for bs in batch_sizes:
        x = torch.randn(bs, seq_len, state_dim,
                        dtype=torch.float32, device=device)
        y = torch.randn_like(x)

        def run_once():
            if mode == "train":
                optimizer.zero_grad(set_to_none=True)
                loss = torch.mean((model(x) - y) ** 2)
                loss.backward()
                optimizer.step()
            else:
                with torch.no_grad():
                    model(x)

        for _ in range(warmup):
            run_once()
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        for _ in range(repeats):
            run_once()
        sync(device)
        elapsed = time.perf_counter() - t0
        rows.append({
            "batch_size": bs,
            "ms_per_batch": elapsed / repeats * 1000,
            "samples_per_second": bs * repeats / elapsed,
            "gpu_memory": gpu_memory(device),
        })
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default="weights.npz")
    ap.add_argument("--device", default="auto",
                    help="auto (single CUDA GPU if available, else CPU), "
                         "cpu, torch-cpu, or cuda")
    ap.add_argument("--mode", choices=("inference", "train"),
                    default="inference")
    ap.add_argument("--seq-len", type=int, default=32,
                    help="window length per sample (default 32, the "
                         "usual rollout context)")
    ap.add_argument("--batch-sizes", default="1,8,32,128,512")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out", default=None, help="optional JSON output path")
    args = ap.parse_args()

    device = resolve_device(args.device)
    model = ensure_fp32(TorchPhysicalGRU.load(args.weights, device=device))
    assert all(p.dtype == torch.float32 for p in model.parameters())
    result = {
        "device": str(device),
        "dtype": "float32",
        "mode": args.mode,
        "seq_len": args.seq_len,
        "parameters": model.count_params(),
        "cuda_available": torch.cuda.is_available(),
        "rows": benchmark(
            model, device,
            batch_sizes=[int(b) for b in args.batch_sizes.split(",")],
            warmup=args.warmup, repeats=args.repeats,
            seq_len=args.seq_len, mode=args.mode),
    }
    print(json.dumps(result, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
