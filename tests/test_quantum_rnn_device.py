"""Quantum RNN CPU/GPU device tests.

    python -m pytest -q tests/test_quantum_rnn_device.py
or standalone: python tests/test_quantum_rnn_device.py

CPU/GPU comparison skips gracefully without a CUDA GPU.  The torch
path (complex64/FP32) is checked against the original numpy
reference (complex128) to FP32 tolerance.
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import pytest
except ImportError:
    class _Skip(Exception):
        pass

    class _Pytest:
        Skip = _Skip

        @staticmethod
        def skip(reason=""):
            raise _Skip(reason)

    pytest = _Pytest()

from quantum_rnn import WINDOW, augment, qrnn_features  # noqa: E402
from quantum_rnn_device import (  # noqa: E402
    augment_torch, benchmark_quantum, gpu_memory, predict_delta,
    qrnn_features_torch)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _windows(n=8, seed=0):
    return np.random.default_rng(seed).standard_normal((n, WINDOW, 4))


def test_torch_cpu_matches_numpy_reference():
    x, scale = _windows(), np.ones(4)
    ref = qrnn_features(x, scale)
    got = qrnn_features_torch(x, scale, device="cpu").numpy()
    assert got.shape == ref.shape == (8, 16)
    assert np.allclose(got, ref, rtol=1e-4, atol=1e-5), \
        np.abs(got - ref).max()
    aug_ref = augment(ref, x)
    aug_got = augment_torch(
        qrnn_features_torch(x, scale, device="cpu"), x).numpy()
    assert np.allclose(aug_got, aug_ref, rtol=1e-4, atol=1e-5)


def test_predict_delta_cpu_with_published_weights():
    path = os.path.join(ROOT, "quantum_rnn_weights.npz")
    if not os.path.exists(path):
        pytest.skip("quantum_rnn_weights.npz not present")
    x = _windows(4, seed=1)
    with np.load(path) as z:
        W, scale = z["W"], z["scale"]
    ref = augment(qrnn_features(x, scale), x) @ W
    got = predict_delta(x, path, device="cpu").numpy()
    assert got.shape == (4, 4)
    assert np.allclose(got, ref, rtol=1e-4, atol=1e-5), \
        np.abs(got - ref).max()


def test_cpu_gpu_output_match():
    if not torch.cuda.is_available():
        pytest.skip("no NVIDIA CUDA GPU on this machine")
    x, scale = _windows(16, seed=2), np.ones(4)
    cpu = qrnn_features_torch(x, scale, device="cpu")
    gpu = qrnn_features_torch(x, scale, device="cuda:0").cpu()
    assert torch.allclose(cpu, gpu, rtol=1e-4, atol=1e-5), \
        (cpu - gpu).abs().max().item()
    path = os.path.join(ROOT, "quantum_rnn_weights.npz")
    if os.path.exists(path):
        d_cpu = predict_delta(x, path, device="cpu")
        d_gpu = predict_delta(x, path, device="cuda:0").cpu()
        assert torch.allclose(d_cpu, d_gpu, rtol=1e-4, atol=1e-5)


def test_benchmark_smoke_cpu():
    rows = benchmark_quantum(torch.device("cpu"), batch_sizes=(1, 4),
                             warmup=1, repeats=2)
    assert [r["batch_size"] for r in rows] == [1, 4]
    assert all(r["samples_per_second"] > 0 for r in rows)
    assert all(r["gpu_memory"] is None for r in rows)
    assert gpu_memory(torch.device("cpu")) is None


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(list(globals().items())):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            if exc.__class__.__name__ in ("Skipped", "_Skip"):
                print(f"SKIP {name}: {exc}")
            else:
                failures += 1
                print(f"FAIL {name}: {exc!r}")
    sys.exit(1 if failures else 0)
