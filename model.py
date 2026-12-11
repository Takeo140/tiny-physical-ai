"""tiny-physical-ai: a small open-weight GRU model of physical processes.

The viewpoint: language -> information, grammar -> process or law.
A trajectory is a sequence of states (information); the dynamics that
generate it are the law. This model reads a sequence of state vectors
and predicts the next state, inferring which law is at work from the
context of the sequence itself.

numpy only. Dimensions are configuration, so the model can be enlarged
and retrained, or fine-tuned from the published weights on real data.
"""

import json

import numpy as np

DEFAULT_CONFIG = {
    "state_dim": 4,
    "proj_dim": 128,
    "hidden_dim": 256,
    "layers": 2,
}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class PhysicalGRU:
    """GRU sequence model: state sequence in, next-state prediction out."""

    def __init__(self, config=None, seed=0):
        self.config = dict(DEFAULT_CONFIG)
        if config:
            self.config.update(config)
        cfg = self.config
        rng = np.random.default_rng(seed)
        d, p, h, layers = (
            cfg["state_dim"],
            cfg["proj_dim"],
            cfg["hidden_dim"],
            cfg["layers"],
        )

        def w(fan_in, fan_out):
            return (
                rng.standard_normal((fan_in, fan_out), dtype=np.float64)
                * np.sqrt(1.0 / fan_in)
            ).astype(np.float32)

        self.params = {}
        self.params["proj_w"] = w(d, p)
        self.params["proj_b"] = np.zeros(p, dtype=np.float32)
        in_dim = p
        for layer in range(layers):
            self.params[f"l{layer}_w"] = w(in_dim, 3 * h)
            self.params[f"l{layer}_u"] = w(h, 3 * h)
            self.params[f"l{layer}_b"] = np.zeros(3 * h, dtype=np.float32)
            self.params[f"l{layer}_bh"] = np.zeros(h, dtype=np.float32)
            in_dim = h
        self.params["head_w"] = w(h, d) * np.float32(0.05)  # start near persistence
        self.params["head_b"] = np.zeros(d, dtype=np.float32)

    def count_params(self):
        return int(sum(v.size for v in self.params.values()))

    # -- forward ---------------------------------------------------------
    def forward(self, x, train=False):
        """x: (batch, time, state_dim). Returns (batch, time, state_dim)
        next-state predictions for each input step."""
        cfg = self.config
        h_dim, layers = cfg["hidden_dim"], cfg["layers"]
        batch, steps, _ = x.shape
        proj = np.tanh(x @ self.params["proj_w"] + self.params["proj_b"])
        layer_in = proj
        caches = []
        for layer in range(layers):
            w = self.params[f"l{layer}_w"]
            u = self.params[f"l{layer}_u"]
            b = self.params[f"l{layer}_b"]
            bh = self.params[f"l{layer}_bh"]
            xw = layer_in @ w + b  # (batch, time, 3h)
            h = np.zeros((batch, h_dim), dtype=layer_in.dtype)
            outs = np.empty((batch, steps, h_dim), dtype=layer_in.dtype)
            cache = []
            for t in range(steps):
                hu = h @ u
                z = sigmoid(xw[:, t, :h_dim] + hu[:, :h_dim])
                r = sigmoid(xw[:, t, h_dim : 2 * h_dim] + hu[:, h_dim : 2 * h_dim])
                u_n = hu[:, 2 * h_dim :] + bh
                n = np.tanh(xw[:, t, 2 * h_dim :] + r * u_n)
                h_new = z * h + (1.0 - z) * n
                if train:
                    cache.append((layer_in[:, t], h, z, r, n, u_n))
                h = h_new
                outs[:, t] = h
            if train:
                caches.append(cache)
            layer_in = outs
        # Residual prediction: the model predicts the change of state,
        # pred = state + delta. At initialization this is the persistence
        # baseline; learning refines the law that moves the state.
        pred = x + layer_in @ self.params["head_w"] + self.params["head_b"]
        if train:
            return pred, (x, proj, layer_in, caches)
        return pred

    # -- backward --------------------------------------------------------
    def backward(self, cache, dpred):
        x, proj, top_out, caches = cache
        cfg = self.config
        h_dim, layers = cfg["hidden_dim"], cfg["layers"]
        batch, steps, _ = x.shape
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}

        grads["head_w"] = np.einsum("bth,btd->hd", top_out, dpred)
        grads["head_b"] = dpred.sum(axis=(0, 1))
        d_layer = dpred @ self.params["head_w"].T

        for layer in reversed(range(layers)):
            w = self.params[f"l{layer}_w"]
            u = self.params[f"l{layer}_u"]
            cache_l = caches[layer]
            in_dim = w.shape[0]
            d_in = np.empty((batch, steps, in_dim), dtype=d_layer.dtype)
            dh_next = np.zeros((batch, h_dim), dtype=d_layer.dtype)
            for t in reversed(range(steps)):
                x_in, h_prev, z, r, n, u_n = cache_l[t]
                dh = d_layer[:, t] + dh_next
                dz = dh * (h_prev - n)
                dn = dh * (1.0 - z)
                dh_prev = dh * z
                dpre_n = dn * (1.0 - n * n)
                dr = dpre_n * u_n
                du_n = dpre_n * r
                dpre_r = dr * r * (1.0 - r)
                dpre_z = dz * z * (1.0 - z)
                dpre = np.concatenate([dpre_z, dpre_r, dpre_n], axis=1)
                du = np.concatenate([dpre_z, dpre_r, du_n], axis=1)
                grads[f"l{layer}_w"] += x_in.T @ dpre
                grads[f"l{layer}_u"] += h_prev.T @ du
                grads[f"l{layer}_b"] += dpre.sum(axis=0)
                grads[f"l{layer}_bh"] += du_n.sum(axis=0)
                d_in[:, t] = dpre @ w.T
                dh_next = dh_prev + du @ u.T
            d_layer = d_in

        dproj = d_layer * (1.0 - proj * proj)
        grads["proj_w"] = np.einsum("btd,btp->dp", x, dproj)
        grads["proj_b"] = dproj.sum(axis=(0, 1))
        return grads

    def forward_step(self, x_t, hs=None):
        """One time step. x_t: (batch, state_dim), hs: list of hidden
        states per layer (or None). Returns (pred, hs)."""
        cfg = self.config
        h_dim, layers = cfg["hidden_dim"], cfg["layers"]
        batch = x_t.shape[0]
        layer_in = np.tanh(x_t @ self.params["proj_w"] + self.params["proj_b"])
        if hs is None:
            hs = [np.zeros((batch, h_dim), dtype=layer_in.dtype)
                  for _ in range(layers)]
        new_hs = []
        for layer in range(layers):
            w = self.params[f"l{layer}_w"]
            u = self.params[f"l{layer}_u"]
            b = self.params[f"l{layer}_b"]
            bh = self.params[f"l{layer}_bh"]
            h = hs[layer]
            xw = layer_in @ w + b
            hu = h @ u
            z = sigmoid(xw[:, :h_dim] + hu[:, :h_dim])
            r = sigmoid(xw[:, h_dim : 2 * h_dim] + hu[:, h_dim : 2 * h_dim])
            n = np.tanh(xw[:, 2 * h_dim :] + r * (hu[:, 2 * h_dim :] + bh))
            h = z * h + (1.0 - z) * n
            new_hs.append(h)
            layer_in = h
        pred = x_t + layer_in @ self.params["head_w"] + self.params["head_b"]
        return pred, new_hs

    # -- inference -------------------------------------------------------
    def predict_next(self, context):
        """context: (time, state_dim) or (batch, time, state_dim).
        Returns the predicted next state(s)."""
        single = context.ndim == 2
        if single:
            context = context[None]
        pred = self.forward(context.astype(np.float32))
        out = pred[:, -1]
        return out[0] if single else out

    def rollout(self, context, steps):
        """Feed predictions back in and roll the process forward.
        context: (time, state_dim). Returns (steps, state_dim)."""
        return self.rollout_batch(context[None], steps)[0]

    def rollout_batch(self, contexts, steps):
        """contexts: (batch, time, state_dim).
        Returns (batch, steps, state_dim)."""
        seq = contexts.astype(np.float32)
        hs = None
        pred = None
        for t in range(seq.shape[1]):
            pred, hs = self.forward_step(seq[:, t], hs)
        out = [pred]
        for _ in range(steps - 1):
            pred, hs = self.forward_step(pred, hs)
            out.append(pred)
        return np.stack(out, axis=1)

    # -- persistence -----------------------------------------------------
    def save(self, path):
        np.savez(
            path,
            config=np.array(json.dumps(self.config)),
            **self.params,
        )

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=False)
        config = json.loads(str(data["config"]))
        model = cls(config)
        for key in model.params:
            model.params[key] = data[key].astype(np.float32)
        return model
