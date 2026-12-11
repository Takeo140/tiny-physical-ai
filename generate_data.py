"""Generate training data by simulating five physical systems.

Each trajectory is a sequence of 4-dimensional state vectors, scaled to
roughly unit range. The systems share one state space on purpose: the
model must infer which law is at work from the context of the sequence,
the way grammar is inferred from language.

Systems:
  pendulum    [sin(theta), cos(theta), omega/4, 0]
  oscillator  [x, y, vx/3, vy/3]        damped 2-D spring
  projectile  [x/1.2, y/2, vx/4, vy/8]    gravity, bouncing in a box
  orbit       [x/1.5, y/1.5, vx/1.2, vy/1.2]  central gravity
  lorenz      [x/20, y/25, z/25 - 1, 0] chaotic convection model

Physical parameters (gravity, damping, restitution, ...) are sampled
per trajectory, so the model learns a family of laws, not one curve.
No sensors, no real machine: this is the seed stage. Fine-tune on real
data with train.py.
"""

import argparse
import json

import numpy as np

SYSTEMS = ["pendulum", "oscillator", "projectile", "orbit", "lorenz"]
DT = {
    "pendulum": 0.03,
    "oscillator": 0.04,
    "projectile": 0.015,
    "orbit": 0.03,
    "lorenz": 0.01,
}


def rk4(f, s, dt):
    k1 = f(s)
    k2 = f(s + 0.5 * dt * k1)
    k3 = f(s + 0.5 * dt * k2)
    k4 = f(s + dt * k3)
    return s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def simulate(system, n_traj, length, rng):
    """Returns (n_traj, length, 4) float32 encoded states."""
    dt = DT[system]
    out = np.empty((n_traj, length, 4), dtype=np.float64)

    if system == "pendulum":
        gl = rng.uniform(4.0, 12.0, n_traj)
        damp = rng.uniform(0.0, 0.05, n_traj)
        s = np.stack(
            [rng.uniform(-2.4, 2.4, n_traj), rng.uniform(-2.0, 2.0, n_traj)],
            axis=1,
        )  # theta, omega

        def f(s):
            return np.stack(
                [s[:, 1], -gl * np.sin(s[:, 0]) - damp * s[:, 1]], axis=1
            )

        for t in range(length):
            out[:, t] = np.stack(
                [np.sin(s[:, 0]), np.cos(s[:, 0]), s[:, 1] / 4.0,
                 np.zeros(n_traj)],
                axis=1,
            )
            s = rk4(f, s, dt)

    elif system == "oscillator":
        kx = rng.uniform(2.0, 9.0, n_traj)
        ky = rng.uniform(2.0, 9.0, n_traj)
        damp = rng.uniform(0.05, 0.4, n_traj)
        ang = rng.uniform(0, 2 * np.pi, n_traj)
        rad = rng.uniform(0.5, 1.0, n_traj)
        s = np.stack(
            [rad * np.cos(ang), rad * np.sin(ang),
             rng.uniform(-1, 1, n_traj), rng.uniform(-1, 1, n_traj)],
            axis=1,
        )

        def f(s):
            return np.stack(
                [s[:, 2], s[:, 3],
                 -kx * s[:, 0] - damp * s[:, 2],
                 -ky * s[:, 1] - damp * s[:, 3]],
                axis=1,
            )

        for t in range(length):
            out[:, t] = s * np.array([1.0, 1.0, 1 / 3, 1 / 3])
            s = rk4(f, s, dt)

    elif system == "projectile":
        g = rng.uniform(4.0, 10.0, n_traj)
        rest = rng.uniform(0.7, 0.95, n_traj)
        s = np.stack(
            [rng.uniform(-1.0, 1.0, n_traj), rng.uniform(-0.5, 0.9, n_traj),
             rng.uniform(-2.0, 2.0, n_traj), rng.uniform(-1.0, 2.5, n_traj)],
            axis=1,
        )

        def f(s):
            return np.stack(
                [s[:, 2], s[:, 3], np.zeros(n_traj), -g], axis=1
            )

        for t in range(length):
            out[:, t] = s * np.array([1 / 1.2, 1 / 2, 1 / 4, 1 / 8])
            s = rk4(f, s, dt)
            # floor y=-1, ceiling y=1.2, walls x=+-1.2 (reflect)
            hit = s[:, 1] < -1.0
            s[hit, 1] = -2.0 - s[hit, 1]
            s[hit, 3] = -rest[hit] * s[hit, 3]
            hit = s[:, 1] > 1.2
            s[hit, 1] = 2.4 - s[hit, 1]
            s[hit, 3] = -rest[hit] * s[hit, 3]
            for sign in (1.0, -1.0):
                hit = sign * s[:, 0] > 1.2
                s[hit, 0] = sign * 2.4 - s[hit, 0]
                s[hit, 2] = -rest[hit] * s[hit, 2]

    elif system == "orbit":
        mu = rng.uniform(0.8, 1.5, n_traj)
        r0 = rng.uniform(0.7, 1.3, n_traj)
        ang = rng.uniform(0, 2 * np.pi, n_traj)
        vfac = rng.uniform(0.75, 1.15, n_traj)
        vc = np.sqrt(mu / r0) * vfac
        s = np.stack(
            [r0 * np.cos(ang), r0 * np.sin(ang),
             -vc * np.sin(ang), vc * np.cos(ang)],
            axis=1,
        )

        def f(s):
            r = np.sqrt(s[:, 0] ** 2 + s[:, 1] ** 2)
            a = -mu / np.maximum(r, 0.05) ** 3
            return np.stack(
                [s[:, 2], s[:, 3], a * s[:, 0], a * s[:, 1]], axis=1
            )

        for t in range(length):
            out[:, t] = s * np.array([1 / 1.5, 1 / 1.5, 1 / 1.2, 1 / 1.2])
            s = rk4(f, s, dt)

    elif system == "lorenz":
        sigma = rng.uniform(9.0, 11.0, n_traj)
        rho = rng.uniform(24.0, 32.0, n_traj)
        beta = rng.uniform(2.4, 2.9, n_traj)
        s = np.stack(
            [rng.uniform(-10, 10, n_traj), rng.uniform(-10, 10, n_traj),
             rng.uniform(5, 35, n_traj)],
            axis=1,
        )
        # warm up onto the attractor
        def f(s):
            return np.stack(
                [sigma * (s[:, 1] - s[:, 0]),
                 s[:, 0] * (rho - s[:, 2]) - s[:, 1],
                 s[:, 0] * s[:, 1] - beta * s[:, 2]],
                axis=1,
            )

        for _ in range(200):
            s = rk4(f, s, dt)
        for t in range(length):
            out[:, t] = np.stack(
                [s[:, 0] / 20.0, s[:, 1] / 25.0, s[:, 2] / 25.0 - 1.0,
                 np.zeros(n_traj)],
                axis=1,
            )
            s = rk4(f, s, dt)

    else:
        raise ValueError(f"unknown system: {system}")

    return out.astype(np.float32)


def make_dataset(n_per_system, length, seed):
    rng = np.random.default_rng(seed)
    trajs, labels = [], []
    for i, system in enumerate(SYSTEMS):
        trajs.append(simulate(system, n_per_system, length, rng))
        labels.extend([i] * n_per_system)
    return np.concatenate(trajs), np.array(labels)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data.npz")
    ap.add_argument("--train-per-system", type=int, default=1200)
    ap.add_argument("--test-per-system", type=int, default=200)
    ap.add_argument("--length", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    train_x, train_y = make_dataset(
        args.train_per_system, args.length, args.seed
    )
    test_x, test_y = make_dataset(
        args.test_per_system, args.length, args.seed + 1000
    )
    meta = {
        "systems": SYSTEMS,
        "dt": DT,
        "state_dim": 4,
        "length": args.length,
        "seed": args.seed,
    }
    np.savez_compressed(
        args.out,
        train=train_x,
        train_labels=train_y,
        test=test_x,
        test_labels=test_y,
        meta=np.array(json.dumps(meta)),
    )
    print(f"wrote {args.out}: train {train_x.shape}, test {test_x.shape}")


if __name__ == "__main__":
    main()
