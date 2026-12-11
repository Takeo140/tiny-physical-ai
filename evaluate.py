"""Measure prediction error per system on the held-out test set.

One-step RMSE: feed the true sequence, predict each next state.
Rollout RMSE: from a 32-step context, roll 32 steps feeding predictions
back in, compare with the true continuation.
Persistence baseline: predict the state never changes.
"""

import argparse
import json

import numpy as np

from model import PhysicalGRU


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default="weights.npz")
    ap.add_argument("--data", default="data.npz")
    ap.add_argument("--context", type=int, default=32)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="trajectories per system")
    args = ap.parse_args()

    model = PhysicalGRU.load(args.weights)
    data = np.load(args.data, allow_pickle=False)
    test, labels = data["test"], data["test_labels"]
    systems = json.loads(str(data["meta"]))["systems"]

    print(f"{'system':<12} {'one-step':>9} {'persist':>9} "
          f"{'rollout32':>10} {'persist32':>10}")
    overall = []
    for i, system in enumerate(systems):
        traj = test[labels == i][: args.limit]
        # one-step, after a warm-up of `context` steps
        pred = model.forward(traj[:, :-1])
        err = pred[:, args.context - 1 :] - traj[:, args.context :]
        one = float(np.sqrt((err ** 2).mean()))
        per = float(np.sqrt(((traj[:, args.context - 1 : -1]
                               - traj[:, args.context :]) ** 2).mean()))
        # rollout (batched)
        rolled = model.rollout_batch(traj[:, : args.context], args.horizon)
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
