"""Quantum RNN on CPU / single NVIDIA CUDA GPU (PyTorch path).

This is the device version of ``quantum_rnn.py``: exactly the same
8-qubit statevector recurrence (Ry encoding of the 4-D physical
state, CNOT ring, window 16, Z/ZZ expectations, ridge readout),
implemented with PyTorch tensors so it runs on CPU or on a single
NVIDIA CUDA GPU (``cuda:0``).

The original ``quantum_rnn.py`` (numpy, CPU) is unchanged and
remains the reference implementation; this module reproduces its
features and predictions (complex64/FP32 here vs complex128 in
numpy, so agreement is to FP32 tolerance, not bit-for-bit) and
reads the same ``quantum_rnn_weights.npz``.

Device selection is automatic by default: ``--device auto`` uses
CUDA when PyTorch sees a GPU, otherwise CPU.  ``--device cuda``
errors rather than silently falling back when no GPU is present.
Exact statevector simulation only; no quantum hardware is claimed.

Usage:
    python quantum_rnn_device.py                 # auto CPU/GPU smoke
    python quantum_rnn_device.py --device cuda   # force single GPU
    python quantum_rnn_device.py --benchmark     # batch speed + GPU mem
"""

import argparse
import json
import time

import numpy as np
import torch

from device import resolve_device
from quantum_rnn import DIM, N_QUBITS, PERM, SIGN, WINDOW

__all__ = ["qrnn_features_torch", "augment_torch", "predict_delta",
           "benchmark_quantum", "gpu_memory"]


def _perm_tensors(device):
    return [torch.as_tensor(PERM[q], dtype=torch.long, device=device)
            for q in range(N_QUBITS)]


def _sign_tensor(device):
    return torch.as_tensor(SIGN, dtype=torch.float32, device=device)


def qrnn_features_torch(windows, scale, device=None):
    """windows (N, WINDOW, 4) -> (N, 16) Z/ZZ expectations.

    Mirrors ``quantum_rnn.qrnn_features`` step for step.  Accepts a
    numpy array or torch tensor; returns a torch float32 tensor on
    ``device`` (default: the input tensor's device, else CPU).
    """
    if device is None:
        device = windows.device if torch.is_tensor(windows) \
            else torch.device("cpu")
    device = torch.device(device)
    x = torch.as_tensor(windows, dtype=torch.float32, device=device)
    scale_t = torch.as_tensor(scale, dtype=torch.float32, device=device)
    n = x.shape[0]
    perms = _perm_tensors(device)
    psi = torch.zeros((DIM, n), dtype=torch.complex64, device=device)
    psi[0] = 1.0
    for t in range(WINDOW):
        ang = torch.tanh(x[:, t] / scale_t) * np.pi  # (N,4) float32
        for q in range(4):
            a = ang[:, q]
            p = psi.reshape([2] * N_QUBITS + [n])
            p = p.movedim(q, 0).reshape(2, -1, n)
            c = torch.cos(a / 2).to(torch.complex64)
            s = torch.sin(a / 2).to(torch.complex64)
            top = c[None, :] * p[0] - s[None, :] * p[1]
            bot = s[None, :] * p[0] + c[None, :] * p[1]
            p2 = torch.stack([top, bot]).reshape(
                [2] + [2] * (N_QUBITS - 1) + [n])
            psi = p2.movedim(0, q).reshape(DIM, n)
        for q in range(N_QUBITS):
            psi = psi[perms[q]]
    prob = psi.abs() ** 2  # float32
    return (_sign_tensor(device) @ prob).T


def augment_torch(features, windows):
    """Torch version of ``quantum_rnn.augment`` (same feature layout)."""
    x = torch.as_tensor(windows, dtype=torch.float32,
                        device=features.device)
    last = x[:, -2:].reshape(len(x), 8)
    ones = torch.ones((len(x), 1), dtype=torch.float32,
                      device=features.device)
    return torch.cat([features, last, last ** 2, features ** 2, ones],
                     dim=1)


def predict_delta(windows, weights_path="quantum_rnn_weights.npz",
                  device="auto"):
    """Predict next-state delta (N,4) with the published ridge weights."""
    dev = resolve_device(device) if isinstance(device, str) else device
    with np.load(weights_path) as z:
        W, scale = z["W"], z["scale"]
    with torch.no_grad():
        feats = qrnn_features_torch(windows, scale, device=dev)
        aug = augment_torch(feats, windows)
        w = torch.as_tensor(W, dtype=torch.float32, device=dev)
        return aug @ w


def gpu_memory(device):
    """GPU memory in MiB, or None on CPU (never estimated here)."""
    device = torch.device(device)
    if device.type != "cuda":
        return None
    return {
        "allocated_mib": torch.cuda.memory_allocated(device) / 2**20,
        "reserved_mib": torch.cuda.memory_reserved(device) / 2**20,
        "max_allocated_mib":
            torch.cuda.max_memory_allocated(device) / 2**20,
        "device_name": torch.cuda.get_device_name(device),
    }


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_quantum(device, batch_sizes=(1, 8, 32, 128, 512),
                      warmup=3, repeats=20):
    """Per-batch feature+readout speed; GPU memory on CUDA."""
    device = torch.device(device)
    scale = np.ones(4)
    rows = []
    for bs in batch_sizes:
        x = torch.randn(bs, WINDOW, 4, dtype=torch.float32, device=device)

        def run_once():
            with torch.no_grad():
                feats = qrnn_features_torch(x, scale, device=device)
                augment_torch(feats, x)

        for _ in range(warmup):
            run_once()
        _sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        for _ in range(repeats):
            run_once()
        _sync(device)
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
    ap.add_argument("--device", default="auto",
                    help="auto (single CUDA GPU if available, else "
                         "CPU), cpu, torch-cpu, or cuda")
    ap.add_argument("--weights", default="quantum_rnn_weights.npz")
    ap.add_argument("--benchmark", action="store_true",
                    help="per-batch speed + GPU memory as JSON")
    ap.add_argument("--batch-sizes", default="1,8,32,128,512")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = resolve_device(args.device)
    if args.benchmark:
        result = {
            "model": "quantum RNN (8-qubit statevector, window 16)",
            "device": str(device),
            "dtype": "complex64/float32",
            "cuda_available": torch.cuda.is_available(),
            "rows": benchmark_quantum(
                device,
                batch_sizes=[int(b) for b in args.batch_sizes.split(",")],
                warmup=args.warmup, repeats=args.repeats),
        }
    else:
        rng = np.random.default_rng(0)
        windows = rng.standard_normal((4, WINDOW, 4))
        # numpy reference features, for an in-CLI sanity check
        from quantum_rnn import qrnn_features
        with np.load(args.weights) as z:
            scale = z["scale"]
        ref = qrnn_features(windows, scale)
        feats = qrnn_features_torch(windows, scale, device=device)
        delta = predict_delta(windows, args.weights, device=device)
        result = {
            "model": "quantum RNN (8-qubit statevector, window 16)",
            "device": str(device),
            "dtype": "complex64/float32",
            "cuda_available": torch.cuda.is_available(),
            "max_abs_feature_diff_vs_numpy":
                float(np.abs(feats.cpu().numpy() - ref).max()),
            "predicted_delta_first": delta[0].cpu().tolist(),
        }
    print(json.dumps(result, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
