"""Predict / roll a physical process forward with tiny-physical-ai.

Demo on a simulated system (compares against the true continuation):
    python3 predict.py --system pendulum --steps 32

Roll forward from your own context (CSV, one state vector per row):
    python3 predict.py --input context.csv --steps 32

Device: --device auto (default) uses a single NVIDIA CUDA GPU when
PyTorch with CUDA is available, and otherwise the original numpy
CPU path unchanged. --device cpu forces numpy; --device cuda
forces the GPU and errors if none is available. FP32 on both.
"""

import argparse

import numpy as np

from device import use_torch_path
from generate_data import SYSTEMS, simulate
from model import PhysicalGRU


def load_rollout(weights, device_name):
    """Return (rollout_fn, device_label). rollout_fn(context, steps)
    takes/returns numpy arrays on either path."""
    if use_torch_path(device_name):
        import torch

        from device import resolve_device
        from model_torch import TorchPhysicalGRU, ensure_fp32

        device = resolve_device(device_name)
        model = ensure_fp32(
            TorchPhysicalGRU.load(weights, device=device)).eval()

        def rollout(context, steps):
            with torch.no_grad():
                return model.rollout(context, steps).cpu().numpy()

        return rollout, str(device)
    model = PhysicalGRU.load(weights)
    return model.rollout, "cpu (numpy)"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default="weights.npz")
    ap.add_argument("--system", choices=SYSTEMS, default=None)
    ap.add_argument("--input", default=None, help="CSV context file")
    ap.add_argument("--context", type=int, default=32)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="auto",
                    help="auto (single CUDA GPU if available, else the "
                         "original numpy CPU path), cpu, torch-cpu, or cuda")
    args = ap.parse_args()

    rollout, device_label = load_rollout(args.weights, args.device)

    if args.input:
        context = np.loadtxt(args.input, delimiter=",", dtype=np.float32)
        if context.ndim == 1:
            context = context[None, :]
        rolled = rollout(context, args.steps)
        for row in rolled:
            print(",".join(f"{v:.4f}" for v in row))
        return

    system = args.system or "pendulum"
    rng = np.random.default_rng(args.seed)
    traj = simulate(system, 1, args.context + args.steps, rng)[0]
    context, truth = traj[: args.context], traj[args.context :]
    rolled = rollout(context, args.steps)
    rmse = float(np.sqrt(((rolled - truth) ** 2).mean()))
    persist = np.repeat(context[-1:], args.steps, axis=0)
    rmse_p = float(np.sqrt(((persist - truth) ** 2).mean()))
    print(f"system: {system}  context: {args.context}  steps: {args.steps}  "
          f"device: {device_label}")
    print(f"rollout RMSE: {rmse:.4f}  (persistence baseline: {rmse_p:.4f})")
    print("first predicted states:")
    for row in rolled[:5]:
        print("  " + ",".join(f"{v:.4f}" for v in row))


if __name__ == "__main__":
    main()
