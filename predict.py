"""Predict / roll a physical process forward with tiny-physical-ai.

Demo on a simulated system (compares against the true continuation):
    python3 predict.py --system pendulum --steps 32

Roll forward from your own context (CSV, one state vector per row):
    python3 predict.py --input context.csv --steps 32
"""

import argparse

import numpy as np

from generate_data import SYSTEMS, simulate
from model import PhysicalGRU


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default="weights.npz")
    ap.add_argument("--system", choices=SYSTEMS, default=None)
    ap.add_argument("--input", default=None, help="CSV context file")
    ap.add_argument("--context", type=int, default=32)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    model = PhysicalGRU.load(args.weights)

    if args.input:
        context = np.loadtxt(args.input, delimiter=",", dtype=np.float32)
        if context.ndim == 1:
            context = context[None, :]
        rolled = model.rollout(context, args.steps)
        for row in rolled:
            print(",".join(f"{v:.4f}" for v in row))
        return

    system = args.system or "pendulum"
    rng = np.random.default_rng(args.seed)
    traj = simulate(system, 1, args.context + args.steps, rng)[0]
    context, truth = traj[: args.context], traj[args.context :]
    rolled = model.rollout(context, args.steps)
    rmse = float(np.sqrt(((rolled - truth) ** 2).mean()))
    persist = np.repeat(context[-1:], args.steps, axis=0)
    rmse_p = float(np.sqrt(((persist - truth) ** 2).mean()))
    print(f"system: {system}  context: {args.context}  steps: {args.steps}")
    print(f"rollout RMSE: {rmse:.4f}  (persistence baseline: {rmse_p:.4f})")
    print("first predicted states:")
    for row in rolled[:5]:
        print("  " + ",".join(f"{v:.4f}" for v in row))


if __name__ == "__main__":
    main()
