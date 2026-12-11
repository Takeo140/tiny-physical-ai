"""Train or fine-tune tiny-physical-ai.

From scratch on the simulated dataset:
    python3 train.py --data data.npz --out weights.npz

Fine-tune the published weights on your own data (the intended use).
Real data is a CSV with one state vector per row, columns = state_dim:
    python3 train.py --data my_machine.csv --init weights.npz \
        --out my_weights.npz --epochs 20

A .npz with a 'train' array of shape (trajectories, time, state_dim)
also works as --data.
"""

import argparse
import math
import time

import numpy as np

from model import PhysicalGRU


def load_series(path):
    """Returns list of (time, state_dim) float32 arrays."""
    if path.endswith(".csv"):
        try:
            data = np.loadtxt(path, delimiter=",", dtype=np.float32)
        except ValueError:
            data = np.loadtxt(path, delimiter=",", dtype=np.float32, skiprows=1)
        if data.ndim == 1:
            data = data[None, :]
        return [data]
    data = np.load(path, allow_pickle=False)
    arr = data["train"] if "train" in data else data[data.files[0]]
    return [arr[i] for i in range(arr.shape[0])]


def sample_batch(series, batch, seq_len, rng):
    """Random windows of seq_len+1 states -> (inputs, targets)."""
    weights = np.array([max(0, len(s) - seq_len) for s in series], dtype=float)
    if weights.sum() == 0:
        raise ValueError("data series too short for seq_len")
    weights /= weights.sum()
    idx = rng.choice(len(series), size=batch, p=weights)
    x = np.empty((batch, seq_len, series[0].shape[1]), dtype=np.float32)
    y = np.empty_like(x)
    for i, j in enumerate(idx):
        s = series[j]
        start = rng.integers(0, len(s) - seq_len)
        window = s[start : start + seq_len + 1]
        x[i] = window[:-1]
        y[i] = window[1:]
    return x, y


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data.npz")
    ap.add_argument("--init", default=None, help="weights to fine-tune from")
    ap.add_argument("--out", default="weights.npz")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=8,
                    help="initial steps excluded from loss (law inference)")
    ap.add_argument("--seq-len", type=int, default=24)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--proj-dim", type=int, default=128)
    ap.add_argument("--hidden-dim", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    args = ap.parse_args()

    series = load_series(args.data)
    state_dim = series[0].shape[1]
    if args.init:
        model = PhysicalGRU.load(args.init)
        if model.config["state_dim"] != state_dim:
            raise SystemExit(
                f"data has state_dim={state_dim} but weights expect "
                f"{model.config['state_dim']}"
            )
    else:
        model = PhysicalGRU(
            {
                "state_dim": state_dim,
                "proj_dim": args.proj_dim,
                "hidden_dim": args.hidden_dim,
                "layers": args.layers,
            },
            seed=args.seed,
        )
    print(f"parameters: {model.count_params():,}  config: {model.config}")

    n_windows = sum(max(0, len(s) - args.seq_len) for s in series)
    steps_per_epoch = max(1, math.ceil(n_windows / args.batch))
    if args.steps is not None:
        total_steps = args.steps
    elif args.epochs is not None:
        total_steps = args.epochs * steps_per_epoch
    else:
        total_steps = 600
    print(f"training {total_steps} steps, batch {args.batch}, "
          f"seq_len {args.seq_len}")

    rng = np.random.default_rng(args.seed)
    m_adam = {k: np.zeros_like(v) for k, v in model.params.items()}
    v_adam = {k: np.zeros_like(v) for k, v in model.params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    recent = []
    start = time.time()
    for step in range(1, total_steps + 1):
        x, y = sample_batch(series, args.batch, args.seq_len, rng)
        pred, cache = model.forward(x, train=True)
        diff = pred - y
        if args.warmup:
            diff[:, : args.warmup] = 0.0
        denom = diff[:, args.warmup :].size if args.warmup else diff.size
        loss = float((diff * diff).sum() / denom)
        recent.append(loss)
        grads = model.backward(cache, (2.0 * diff / denom).astype(np.float32))

        norm = math.sqrt(sum(float((g * g).sum()) for g in grads.values()))
        if norm > 5.0:
            scale = 5.0 / norm
            grads = {k: g * scale for k, g in grads.items()}

        lr = args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / total_steps)))
        for k, param in model.params.items():
            g = grads[k]
            m_adam[k] = beta1 * m_adam[k] + (1 - beta1) * g
            v_adam[k] = beta2 * v_adam[k] + (1 - beta2) * g * g
            m_hat = m_adam[k] / (1 - beta1 ** step)
            v_hat = v_adam[k] / (1 - beta2 ** step)
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)

        if step % 50 == 0 or step == total_steps:
            print(f"step {step}/{total_steps}  "
                  f"loss(last {len(recent)}): {np.mean(recent):.6f}  "
                  f"rmse: {math.sqrt(np.mean(recent)):.4f}  "
                  f"({time.time() - start:.0f}s)")
            recent = []

    model.save(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
