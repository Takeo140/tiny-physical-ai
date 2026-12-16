"""Quantum RNN for physical state sequences.

The recurrent hidden state is a quantum statevector (8 qubits).
Each time step encodes the 4-D physical state as Ry rotations,
entangles with a CNOT ring, and carries the statevector forward —
recurrence in Hilbert space, the quantum counterpart of the GRU
seed in this repository.  Z-basis expectations at the final step,
with the last states, feed a ridge readout predicting the next
state delta.  Exact statevector simulation; no quantum hardware
is claimed.
"""
import json
import numpy as np

rng = np.random.default_rng(7)
N_QUBITS = 8
DIM = 2 ** N_QUBITS
WINDOW = 16


def gen_data(n_traj=7000, T=128):
    out = np.zeros((n_traj, T, 4), dtype=np.float64)
    for i in range(n_traj):
        kind = i % 5
        x = rng.normal(scale=0.7, size=4)
        dt = 0.02
        for t in range(T):
            out[i, t] = x
            if kind == 0:
                dx = np.array([x[1], -np.sin(x[0]), x[3], -0.1 * x[2]])
            elif kind == 1:
                dx = np.array([x[1], -x[0] - 0.1 * x[1], x[3], -2 * x[2] - 0.1 * x[3]])
            elif kind == 2:
                dx = np.array([x[2], x[3], 0.0, -1.0])
                x = x + dt * dx
                if x[1] < -1:
                    x[1] = -1; x[3] = abs(x[3]) * 0.8
                continue
            elif kind == 3:
                r = max(np.hypot(x[0], x[1]), 0.3)
                dx = np.array([x[2], x[3], -x[0] / r ** 3, -x[1] / r ** 3])
            else:
                s, r_, b = 10.0, 28.0, 8 / 3
                y = x * np.array([10, 10, 10, 1.0])
                dy = np.array([s * (y[1] - y[0]), y[0] * (r_ - y[2]) - y[1],
                               y[0] * y[1] - b * y[2], 0.0]) / 10.0
                dx = dy * np.array([0.1, 0.1, 0.1, 0.0])
                dx[3] = -0.1 * x[3]
            x = x + dt * dx
    return out


PERM = {}
for q in range(N_QUBITS):
    t = (q + 1) % N_QUBITS
    perm = np.arange(DIM)
    for basis in range(DIM):
        if (basis >> (N_QUBITS - 1 - q)) & 1:
            perm[basis ^ (1 << (N_QUBITS - 1 - t))] = basis
    PERM[q] = perm

SIGN = []
for q in range(N_QUBITS):
    SIGN.append(np.array([1.0 if not ((b >> (N_QUBITS - 1 - q)) & 1) else -1.0
                          for b in range(DIM)]))
for q in range(N_QUBITS):
    SIGN.append(SIGN[q] * SIGN[(q + 1) % N_QUBITS])
SIGN = np.stack(SIGN)


def qrnn_features(windows, scale):
    """windows (N, WINDOW, 4) -> (N, 16) Z/ZZ expectations."""
    N = windows.shape[0]
    psi = np.zeros((DIM, N), dtype=complex)
    psi[0] = 1.0
    for t in range(WINDOW):
        ang = np.tanh(windows[:, t] / scale) * np.pi  # (N,4)
        for q in range(4):
            a = ang[:, q]
            p = psi.reshape([2] * N_QUBITS + [N])
            p = np.moveaxis(p, q, 0).reshape(2, -1, N)
            c, s = np.cos(a / 2), np.sin(a / 2)
            top = c[None, :] * p[0] - s[None, :] * p[1]
            bot = s[None, :] * p[0] + c[None, :] * p[1]
            p2 = np.stack([top, bot]).reshape([2] + [2] * (N_QUBITS - 1) + [N])
            psi = np.moveaxis(p2, 0, q).reshape(DIM, N)
        for q in range(N_QUBITS):
            psi = psi[PERM[q]]
    prob = np.abs(psi) ** 2
    return (SIGN @ prob).T


def make_xy(data):
    # windows ending at t, predict delta t -> t+1; sample starts
    starts = rng.integers(0, data.shape[1] - WINDOW - 1, size=len(data) * 10)
    traj = np.repeat(np.arange(len(data)), 10)
    X = np.stack([data[traj[i], starts[i]:starts[i] + WINDOW]
                  for i in range(len(traj))])
    Y = np.stack([data[traj[i], starts[i] + WINDOW] -
                  data[traj[i], starts[i] + WINDOW - 1]
                  for i in range(len(traj))])
    return X, Y


def augment(F, X):
    last = X[:, -2:].reshape(len(X), 8)
    return np.concatenate([F, last, last ** 2, F ** 2,
                           np.ones((len(X), 1))], axis=1)


def main():
    data = gen_data(7000)
    train, test = data[:6000], data[6000:]
    Xtr, Ytr = make_xy(train)
    Xte, Yte = make_xy(test)
    scale = np.std(Xtr.reshape(-1, 4), axis=0) + 1e-9
    Ftr = np.concatenate([qrnn_features(Xtr[i:i+4096], scale)
                          for i in range(0, len(Xtr), 4096)])
    Fte = np.concatenate([qrnn_features(Xte[i:i+4096], scale)
                          for i in range(0, len(Xte), 4096)])
    Atr, Ate = augment(Ftr, Xtr), augment(Fte, Xte)
    W = np.linalg.solve(Atr.T @ Atr + 1e-3 * np.eye(Atr.shape[1]), Atr.T @ Ytr)
    pred = Ate @ W
    rmse = float(np.sqrt(np.mean((pred - Yte) ** 2)))
    persist = float(np.sqrt(np.mean(Yte ** 2)))
    print(json.dumps({"quantum_rnn_rmse": rmse, "persistence_rmse": persist}, indent=2))
    np.savez("quantum_rnn_weights.npz", W=W, scale=scale)
    with open("quantum_rnn_metrics.json", "w") as f:
        json.dump({"model": "quantum RNN (8-qubit statevector recurrence, "
                            "Ry encoding, CNOT ring, window 16) + ridge readout",
                   "test_one_step_rmse": rmse,
                   "persistence_rmse": persist}, f, indent=2)


if __name__ == "__main__":
    main()
