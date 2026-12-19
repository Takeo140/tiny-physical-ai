"""Device / GPU-path tests for tiny-physical-ai.

Run with pytest (GPU machine or CPU-only alike):
    python -m pytest -q tests/
or without pytest installed:
    python tests/test_device.py

The CPU-vs-GPU output comparison skips gracefully when no NVIDIA
CUDA GPU is present; everything else runs on CPU and checks that the
PyTorch path reproduces the original numpy model (same weights,
same equations, FP32) and that .npz weights round-trip between the
two implementations.
"""

import copy
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import pytest
except ImportError:  # minimal shim so the file also runs standalone
    class _Skip(Exception):
        pass

    class _Raises:
        def __init__(self, exc):
            self.exc = exc

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return exc_type is not None and issubclass(exc_type, self.exc)

    class _Pytest:
        Skip = _Skip

        @staticmethod
        def skip(reason=""):
            raise _Skip(reason)

        @staticmethod
        def raises(exc):
            return _Raises(exc)

    pytest = _Pytest()

from benchmark import benchmark, gpu_memory  # noqa: E402
from device import resolve_device, use_torch_path  # noqa: E402
from model import PhysicalGRU  # noqa: E402
from model_torch import TorchPhysicalGRU, ensure_fp32  # noqa: E402

SMALL = {"state_dim": 4, "proj_dim": 16, "hidden_dim": 32, "layers": 2}


def test_resolve_device_auto_and_cpu():
    assert resolve_device("cpu").type == "cpu"
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert resolve_device("auto").type == expected
    if torch.cuda.is_available():
        assert resolve_device("auto").index == 0  # single GPU


def test_resolve_device_cuda_unavailable_raises():
    if torch.cuda.is_available():
        pytest.skip("CUDA available on this machine")
    with pytest.raises(RuntimeError):
        resolve_device("cuda")


def test_cli_backend_selection():
    # cpu always keeps the original numpy path; auto only switches
    # when a CUDA GPU is really present; cuda always takes torch
    # (and then errors loudly if CUDA is unavailable).
    assert use_torch_path("cpu") is False
    assert use_torch_path("cuda") is True
    assert use_torch_path("torch-cpu") is True
    assert resolve_device("torch-cpu").type == "cpu"
    assert use_torch_path("auto") is torch.cuda.is_available()


def test_fp32_baseline():
    m = ensure_fp32(TorchPhysicalGRU(SMALL))
    assert all(p.dtype == torch.float32 for p in m.parameters())
    out = m(torch.randn(2, 8, 4, dtype=torch.float64))
    assert out.dtype == torch.float32


def test_torch_matches_numpy_model():
    """Same weights in, (nearly) same predictions out: the torch
    model is the numpy model, not a re-approximation of it."""
    rng = np.random.default_rng(0)
    numpy_model = PhysicalGRU(SMALL, seed=1)
    torch_model = TorchPhysicalGRU.from_numpy(numpy_model, device="cpu").eval()
    assert torch_model.count_params() == numpy_model.count_params()
    x = rng.standard_normal((3, 12, 4)).astype(np.float32)
    with torch.no_grad():
        y_torch = torch_model(torch.from_numpy(x)).numpy()
        rolled_torch = torch_model.rollout_batch(
            torch.from_numpy(x), 8).numpy()
    y_numpy = numpy_model.forward(x)
    rolled_numpy = numpy_model.rollout_batch(x, 8)
    assert np.allclose(y_torch, y_numpy, rtol=1e-4, atol=1e-5), \
        np.abs(y_torch - y_numpy).max()
    assert np.allclose(rolled_torch, rolled_numpy, rtol=1e-4, atol=1e-5), \
        np.abs(rolled_torch - rolled_numpy).max()


def test_npz_weights_round_trip():
    """GPU-trained weights must load in the original numpy code."""
    numpy_model = PhysicalGRU(SMALL, seed=2)
    torch_model = TorchPhysicalGRU.from_numpy(numpy_model, device="cpu")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "w.npz")
        torch_model.save(path)
        back = PhysicalGRU.load(path)  # original numpy loader
        torch_back = TorchPhysicalGRU.load(path, device="cpu")
    for key, value in numpy_model.params.items():
        assert np.array_equal(back.params[key], value), key
        assert np.array_equal(
            torch_back.params[key].detach().numpy(), value), key


def test_published_weights_load_on_torch_cpu():
    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "weights.npz")
    if not os.path.exists(path):
        pytest.skip("weights.npz not present")
    numpy_model = PhysicalGRU.load(path)
    torch_model = TorchPhysicalGRU.load(path, device="cpu").eval()
    assert torch_model.count_params() == numpy_model.count_params() == 691_844
    x = np.random.default_rng(3).standard_normal((2, 16, 4)).astype(np.float32)
    with torch.no_grad():
        y_torch = torch_model(torch.from_numpy(x)).numpy()
    assert np.allclose(y_torch, numpy_model.forward(x),
                       rtol=1e-4, atol=1e-5)


def test_training_step_reduces_loss_cpu():
    torch.manual_seed(0)
    model = ensure_fp32(TorchPhysicalGRU(SMALL))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    x = torch.randn(16, 12, 4, dtype=torch.float32)
    y = torch.randn(16, 12, 4, dtype=torch.float32)
    losses = []
    for _ in range(30):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.mean((model(x) - y) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_cpu_gpu_output_match():
    if not torch.cuda.is_available():
        pytest.skip("no NVIDIA CUDA GPU on this machine")
    torch.manual_seed(0)
    cpu = ensure_fp32(TorchPhysicalGRU()).eval()  # published size
    gpu = copy.deepcopy(cpu).to("cuda:0").eval()
    x = torch.randn(8, 32, 4, dtype=torch.float32)
    with torch.no_grad():
        y_cpu = cpu(x)
        y_gpu = gpu(x.to("cuda:0")).cpu()
        roll_cpu = cpu.rollout_batch(x, 16)
        roll_gpu = gpu.rollout_batch(x.to("cuda:0"), 16).cpu()
    # FP32 on both; only floating-point reduction order may differ.
    assert torch.allclose(y_cpu, y_gpu, rtol=1e-4, atol=1e-5), \
        (y_cpu - y_gpu).abs().max().item()
    assert torch.allclose(roll_cpu, roll_gpu, rtol=1e-4, atol=1e-5), \
        (roll_cpu - roll_gpu).abs().max().item()


def test_benchmark_smoke_cpu():
    m = ensure_fp32(TorchPhysicalGRU(SMALL)).eval()
    rows = benchmark(m, torch.device("cpu"), batch_sizes=(1, 4),
                     warmup=1, repeats=2, seq_len=8)
    assert [r["batch_size"] for r in rows] == [1, 4]
    assert all(r["samples_per_second"] > 0 for r in rows)
    assert all(r["gpu_memory"] is None for r in rows)
    assert gpu_memory(torch.device("cpu")) is None
    train_rows = benchmark(m, torch.device("cpu"), batch_sizes=(4,),
                           warmup=1, repeats=2, seq_len=8, mode="train")
    assert train_rows[0]["samples_per_second"] > 0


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
