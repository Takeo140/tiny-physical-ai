# tiny-physical-ai — VIRTUAL GPU Benchmark (estimated, NOT measured)

> **⚠️ This is a virtual / estimated benchmark. No NVIDIA GPU was
> available in the environment where this was produced
> (`torch.cuda.is_available() = False`, torch 2.15.0+cpu, no
> `nvidia-smi`), and none of the GPU numbers below were measured.**
> They are order-of-magnitude estimates derived from the CPU
> measurement below, the model's FLOP count, a CPU-profiler op
> count, and typical eager-PyTorch kernel-launch overhead. Real
> numbers require running, on an actual NVIDIA GPU machine:
>
> ```
> python benchmark.py --device cuda --batch-sizes 1,8,32,128,512
> ```
>
> Do not cite the GPU figures below as measurements.

Date of estimate: 2026-12-20 (JST). Model: the published GRU/RNN
(proj 128, hidden 256, 2 layers, 691,844 params), FP32, window
(seq_len) 32 — the usual rollout context and `benchmark.py`'s
default. Inference only (`no_grad`), input already resident on the
device (host→device copy of a 32×4 FP32 window is negligible).
Training-step estimates are given separately in §4.

This model is dual CPU/GPU with automatic switching
(`--device auto|cpu|cuda` in `train.py` / `predict.py` /
`evaluate.py`); this document only estimates how fast the GPU side
of that switch would run. It says nothing about accuracy, which is
device-independent up to FP32 rounding (CPU/GPU agreement is covered
by `tests/test_device.py`, skipping without CUDA).

## 1. CPU baseline (actually measured, this environment)

`benchmark.py --device cpu --warmup 3 --repeats 10` (PyTorch CPU
path, `OMP_NUM_THREADS=2`), shared VM (~1.5 vCPU), so absolute
values are environment-specific and slower than a typical desktop
CPU; a repeat run agreed within ~10% except batch 32. Included only
as the anchor for the estimate. `gpu_memory` was `null`, as it must
be on CPU.

| Batch | ms/batch (measured) | samples/sec (measured) |
|------:|--------------------:|-----------------------:|
| 1     | 4.74  | 211 |
| 8     | 18.0  | 444 |
| 32    | 58.5  | 547 |
| 128   | 162.6 | 787 |
| 512   | 586.1 | 874 |

## 2. Why the GPU estimate is launch-bound at small batch

Arithmetic per sample: per time step the multiply–accumulates are
proj 4×128 + layer 0 (128×768 + 256×768) + layer 1 (2×256×768) +
head 256×4 = **689,664 MACs ≈ 1.38 MFLOP/step**, so a 32-step
window is ≈ **44 MFLOP/sample**. Even batch 512 is ≈ 22.6 GFLOP —
about 1.5 ms of math at RTX 4060 FP32 peak (~15 TFLOPS) and ~0.3 ms
on an RTX 4090 (~83 TFLOPS), *if* the GPU were kept busy. The
256×768 GEMMs are wide enough to use a GPU better than a tiny
64-wide model would, but the recurrence is sequential: 32 steps ×
2 layers cannot be parallelised over time.

In eager PyTorch one forward pass issues roughly **700–850 CUDA
kernel launches** (CPU profiler, batch 32: 68 matmuls, ~260 adds,
~190 muls, 65 tanh, 64 sigmoid, ~130 other elementwise; views and
slices excluded). Each eager launch costs roughly 3–8 µs of CPU
dispatch that the GPU cannot hide when kernels themselves run for a
few µs. Hence:

```
t_batch ≈ max(t_dispatch, t_compute, t_memory) + t_sync
t_dispatch ≈ N_launch × 3–8 µs          ≈ 2–7 ms   (batch-independent)
t_compute  ≈ 44 MFLOP × B / (peak × eff),  eff ≈ 5–30% for 256×768 GEMMs
t_memory   ≈ negligible (weights ≈ 2.6 MiB, activations ≤ ~100 MiB)
```

Consequence: small batches gain little from a bigger GPU;
throughput climbs once batch ≥ 128 amortises the fixed launch cost.
`torch.compile` or CUDA Graphs (not in the current code) could cut
the dispatch term several-fold — that is a code change, not assumed
here.

## 3. Virtual GPU estimates — inference (ranges, NOT measured)

Single consumer GPU, FP32, eager PyTorch, warm, input resident on
GPU, window 32.

### RTX 4060 class (~15 TFLOPS FP32, 8 GB)

| Batch | est. ms/batch | est. samples/sec |
|------:|--------------:|-----------------:|
| 1     | 2–7   | 140–500 |
| 8     | 2.5–7.5 | 1,100–3,200 |
| 32    | 3–9   | 3,600–11,000 |
| 128   | 4–12  | 11,000–32,000 |
| 512   | 9–25  | 20,000–57,000 |

### RTX 4090 class (~83 TFLOPS FP32, 24 GB)

| Batch | est. ms/batch | est. samples/sec |
|------:|--------------:|-----------------:|
| 1     | 2–7   | 140–500 |
| 8     | 2.5–7.5 | 1,100–3,200 |
| 32    | 3–8   | 4,000–11,000 |
| 128   | 3.5–10 | 13,000–37,000 |
| 512   | 6–17  | 30,000–85,000 |

Reading: at batch 1 the virtual GPU latency (≈2–7 ms) is barely
better than this VM's measured PyTorch-CPU latency (4.7 ms) — a
single 32-step rollout is launch-bound on either device, and a fast
desktop CPU could match or beat the GPU there. The win from one GPU
is **batched throughput**: an estimated tens of thousands of
windows/sec at batch 512, roughly 25–100× this VM's measured CPU
throughput. The 4060 vs 4090 gap is small until large batches,
because both are launch-bound first and compute-bound only later.

## 4. Virtual GPU estimates — training step (NOT measured)

`benchmark.py --mode train` measures forward + backward + Adam per
batch (default training window is seq_len 24, batch 32). Backward
through the 64 recurrent steps roughly triples the launch count
(~2,000–2,500) and the arithmetic (~3× forward), so, very roughly:

| Batch (seq_len 24) | RTX 4060-class est. ms/step | est. samples/sec |
|------:|----------------------------:|-----------------:|
| 32    | 8–25  | 1,300–4,000 |
| 128   | 12–35 | 3,700–11,000 |
| 512   | 30–80 | 6,400–17,000 |

These training ranges are wider (±3×) than the inference ones:
autograd overhead and host-side optimizer dispatch are harder to
predict without hardware. The default 600-step training run is
small either way; the GPU matters when enlarging the model
(`--hidden-dim` / `--layers`) or fine-tuning on much more data.

## 5. Virtual GPU memory estimate (NOT measured)

| Component | Estimate |
|---|---|
| Weights, FP32 (691,844 × 4 B) | ≈ 2.6 MiB |
| Input batch 512 (512×32×4 FP32) | ≈ 0.25 MiB |
| Peak activations, inference batch 512 (largest tensor: precomputed input projections 512×32×768 FP32 ≈ 48 MiB per layer) | ~80–150 MiB allocated |
| PyTorch caching-allocator reserved (rounded blocks) | ~100–300 MiB |
| CUDA context + cuBLAS/cuDNN workspaces | ~300–600 MiB |
| **Total process GPU memory, inference** | **≈ 0.5–0.9 GiB** (small batches ≈ 0.35–0.7 GiB) |
| Training add-on (grads ≈2.6 MiB + Adam states ≈5.3 MiB + activations retained for backward) | batch 128, seq 24: total ≈ 0.6–1.2 GiB; batch 512: ≈ 1.5–2.5 GiB |

So the model fits comfortably on any single consumer GPU, including
4 GB cards; memory is dominated by the CUDA runtime, not the model.
`benchmark.py` reports the real allocated/reserved/peak figures on
CUDA hardware.

## 6. Assumptions and uncertainty

- Eager PyTorch as-is (no `torch.compile`, no CUDA Graphs, no AMP —
  FP32 baseline per spec). Host CPU of typical desktop speed; a slow
  host widens the small-batch ranges upward.
- Launch count 700–850 (inference) from the CPU profiler op mix, and
  3–8 µs/launch, are typical eager values, not profiled on GPU.
  GEMM efficiency 5–30% of FP32 peak assumed for 256×768 matrices
  at these batch sizes.
- Ranges are deliberately wide (roughly ±2–3×). The true values
  could fall outside them, especially batch-1 latency.
- Accuracy/RMSE is unaffected by device in exact arithmetic; FP32
  CPU/GPU outputs are expected to agree to ~1e-4 relative (covered
  by `tests/test_device.py`, which skips the comparison without
  CUDA; the PyTorch-CPU vs numpy equivalence was verified here).

## 7. How to replace this with real numbers

On any machine with one NVIDIA GPU and a CUDA build of PyTorch:

```
python benchmark.py --device cuda --batch-sizes 1,8,32,128,512 --out benchmark.json
python benchmark.py --device cuda --mode train --seq-len 24 --out benchmark-train.json
python -m pytest -q tests/   # includes CPU/GPU output comparison
```

`benchmark.py` reports measured ms/batch, samples/sec, and GPU
memory (allocated / reserved / peak + device name) as JSON. Until
that is run, all GPU figures for this model remain virtual.
