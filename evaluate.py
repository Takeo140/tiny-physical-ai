"""Measure prediction error per system on the held-out test set.

One-step RMSE: feed the true sequence, predict each next state.
Rollout RMSE: from a 32-step context, roll 32 steps feeding predictions
back in, compare with the true continuation.
Persistence baseline: predict the state never changes.

Device: --device auto (default) uses a single NVIDIA CUDA GPU when
PyTorch with CUDA is available, and otherwise the original numpy
CPU path unchanged. --device cpu forces numpy; --device cuda
forces the GPU and errors if none is available. FP32 on both.
"""

import argparse
import json

import numpy as np

from device import use_torch_path
from model import PhysicalGRU


def load_forward_rollout(weights, device_name, chunk=128):
    """Return (forward_fn, rollout_batch_fn, device_label), numpy
    arrays in/out on either path. The torch path chunks batches so
    GPU memory stays bounded on the full test set."""
    if use_torch_path(device_name):
        import torch

        from device import resolve_device
        from model_torch import TorchPhysicalGRU, ensure_fp32

        device = resolve_device(device_name)
        model = ensure_fp32(
            TorchPhysicalGRU.load(weights, device=device)).eval()

        def forward(x):
            outs = []
            with torch.no_grad():
                for i in range(0, len(x), chunk):
                    outs.append(model(x[i:i + chunk]).cpu().numpy())
            return np.concatenate(outs, axis=0)

        def rollout_batch(contexts, steps):
            outs = []
            with torch.no_grad():
                for i in range(0, len(contexts), chunk):
                    outs.append(model.rollout_batch(
                        contexts[i:i + chunk], steps).cpu().numpy())
            return np.concatenate(outs, axis=0)

        return forward, rollout_batch, str(device)
    model = PhysicalGRU.load(weights)
    return model.forward, model.rollout_batch, "cpu (numpy)"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default="weights.npz")
    ap.add_argument("--data", default="data.npz")
    ap.add_argument("--context", type=int, default=32)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="trajectories per system")
    ap.add_argument("--device", default="auto",
                    help="auto (single CUDA GPU if available, else the "
                         "original numpy CPU path), cpu, torch-cpu, or cuda")
    args = ap.parse_args()

    forward, rollout_batch, device_label = load_forward_rollout(
        args.weights, args.device)
    print(f"device: {device_label}")
    data = np.load(args.data, allow_pickle=False)
    test, labels = data["test"], data["test_labels"]
    systems = json.loads(str(data["meta"]))["systems"]

    print(f"{'system':<12} {'one-step':>9} {'persist':>9} "
          f"{'rollout32':>10} {'persist32':>10}")
    overall = []
    for i, system in enumerate(systems):
        traj = test[labels == i][: args.limit]
        # one-step, after a warm-up of `context` steps
        pred = forward(traj[:, :-1])
        err = pred[:, args.context - 1 :] - traj[:, args.context :]
        one = float(np.sqrt((err ** 2).mean()))
        per = float(np.sqrt(((traj[:, args.context - 1 : -1]
                               - traj[:, args.context :]) ** 2).mean()))
        # rollout (batched)
        rolled = rollout_batch(traj[:, : args.context], args.horizon)
        truth = traj[:, args.context : args.context + args.horizon]
        roll = float(np.sqrt(((rolled - truth) ** 2).mean()))
        persist = np.repeat(traj[:, args.context - 1 : args.context],
                              args.horizon, axis=1)
        roll_p = float(np.sqrt(((persist - truth) ** 2).mean()))
        overall.append((one, per, roll, roll_p))
        print(f"{system:<12} {one:>9.4f} {per:>9.4f} {roll:>10.4f} {roll_p:>10.4f}")
    o = np.sqrt((np.array(overall) ** 2).mean(axis=0))
    print(f"{'overall':<12} {o[0]:>9.4f} {o[1]:>9.4f} {o[2]:>10.4f} {o[3]:>10.4f}")


if __name__ == "__main__":
    main()
