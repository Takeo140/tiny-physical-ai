"""PyTorch version of the tiny-physical-ai GRU, for CPU / single
NVIDIA CUDA GPU training and inference.

This is the same model as `model.py` (numpy), not a new architecture:

- identical equations, including this model's GRU gate order
  (z, r, n), the extra recurrent bias `bh` on the candidate term
  only, and `h_new = z * h + (1 - z) * n`;
- identical parameter names, shapes and layout (fan_in, fan_out),
  so weights convert exactly between the two implementations and
  both read/write the same `.npz` format (`weights.npz` included);
- FP32 is the baseline precision on CPU and GPU alike (no autocast,
  no half precision), so CPU and GPU outputs are directly
  comparable and differ only by floating-point reduction order.

Device handling: `--device auto` in the CLIs selects a single CUDA
GPU (`cuda:0`) when one is available and otherwise keeps the
original numpy CPU path.  See `device.py`.

License: Apache-2.0 (see LICENSE and NOTICE), same as the rest of
this repository.  The quantum variant (`quantum_rnn.py`) is a
separate model and is not touched by this module.
"""

import json

import numpy as np
import torch
from torch import nn

from device import cuda_available, resolve_device  # noqa: F401  (re-exported)
from model import DEFAULT_CONFIG, PhysicalGRU

__all__ = [
    "TorchPhysicalGRU",
    "cuda_available",
    "ensure_fp32",
    "resolve_device",
]


def ensure_fp32(model):
    """Cast a model to FP32 (the baseline precision) and return it."""
    return model.to(dtype=torch.float32)


class TorchPhysicalGRU(nn.Module):
    """GRU sequence model: state sequence in, next-state prediction out.

    Input  x: (batch, time, state_dim) float tensor (cast to FP32 and
              moved to the model's device if needed).
    Output:   (batch, time, state_dim) next-state prediction per step,
              residual form pred = state + delta, as in `model.py`.
    """

    def __init__(self, config=None):
        super().__init__()
        self.config = dict(DEFAULT_CONFIG)
        if config:
            self.config.update(config)
        cfg = self.config
        d, p, h, layers = (
            cfg["state_dim"],
            cfg["proj_dim"],
            cfg["hidden_dim"],
            cfg["layers"],
        )

        def w(fan_in, fan_out):
            # Same scale as model.py; exact values only matter when
            # converting from numpy (from_numpy / load), which copies.
            return nn.Parameter(
                torch.randn(fan_in, fan_out, dtype=torch.float32)
                * (1.0 / fan_in) ** 0.5
            )

        params = {
            "proj_w": w(d, p),
            "proj_b": nn.Parameter(torch.zeros(p, dtype=torch.float32)),
        }
        in_dim = p
        for layer in range(layers):
            params[f"l{layer}_w"] = w(in_dim, 3 * h)
            params[f"l{layer}_u"] = w(h, 3 * h)
            params[f"l{layer}_b"] = nn.Parameter(
                torch.zeros(3 * h, dtype=torch.float32))
            params[f"l{layer}_bh"] = nn.Parameter(
                torch.zeros(h, dtype=torch.float32))
            in_dim = h
        params["head_w"] = nn.Parameter(w(h, d).detach() * 0.05)
        params["head_b"] = nn.Parameter(torch.zeros(d, dtype=torch.float32))
        self.params = nn.ParameterDict(params)

    # -- basics ----------------------------------------------------------
    @property
    def device(self):
        return self.params["proj_w"].device

    def count_params(self):
        return int(sum(v.numel() for v in self.params.values()))

    def _as_fp32_on_device(self, x):
        if not torch.is_tensor(x):
            x = torch.as_tensor(np.asarray(x))
        return x.to(device=self.device, dtype=torch.float32)

    # -- forward ---------------------------------------------------------
    def forward(self, x):
        x = self._as_fp32_on_device(x)
        cfg = self.config
        h_dim, layers = cfg["hidden_dim"], cfg["layers"]
        batch, steps, _ = x.shape
        layer_in = torch.tanh(x @ self.params["proj_w"] + self.params["proj_b"])
        for layer in range(layers):
            w = self.params[f"l{layer}_w"]
            u = self.params[f"l{layer}_u"]
            b = self.params[f"l{layer}_b"]
            bh = self.params[f"l{layer}_bh"]
            xw = layer_in @ w + b  # (batch, time, 3h), one GEMM for all steps
            h = torch.zeros(batch, h_dim, dtype=torch.float32,
                            device=x.device)
            outs = []
            for t in range(steps):
                hu = h @ u
                # z and r in one sigmoid over the first 2h columns.
                gates = torch.sigmoid(xw[:, t, : 2 * h_dim] + hu[:, : 2 * h_dim])
                z, r = gates[:, :h_dim], gates[:, h_dim:]
                n = torch.tanh(xw[:, t, 2 * h_dim:]
                               + r * (hu[:, 2 * h_dim:] + bh))
                h = z * h + (1.0 - z) * n
                outs.append(h)
            layer_in = torch.stack(outs, dim=1)
        # Residual prediction, as in model.py.
        return x + layer_in @ self.params["head_w"] + self.params["head_b"]

    def forward_step(self, x_t, hs=None):
        """One time step. x_t: (batch, state_dim), hs: list of hidden
        states per layer (or None). Returns (pred, hs), all tensors."""
        cfg = self.config
        h_dim, layers = cfg["hidden_dim"], cfg["layers"]
        x_t = self._as_fp32_on_device(x_t)
        batch = x_t.shape[0]
        layer_in = torch.tanh(x_t @ self.params["proj_w"]
                              + self.params["proj_b"])
        if hs is None:
            hs = [torch.zeros(batch, h_dim, dtype=torch.float32,
                              device=x_t.device)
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
            gates = torch.sigmoid(xw[:, : 2 * h_dim] + hu[:, : 2 * h_dim])
            z, r = gates[:, :h_dim], gates[:, h_dim:]
            n = torch.tanh(xw[:, 2 * h_dim:] + r * (hu[:, 2 * h_dim:] + bh))
            h = z * h + (1.0 - z) * n
            new_hs.append(h)
            layer_in = h
        pred = x_t + layer_in @ self.params["head_w"] + self.params["head_b"]
        return pred, new_hs

    # -- inference -------------------------------------------------------
    def predict_next(self, context):
        """context: (time, state_dim) or (batch, time, state_dim).
        Returns the predicted next state(s) as a tensor."""
        single = context.ndim == 2 if hasattr(context, "ndim") else False
        x = self._as_fp32_on_device(context)
        if x.ndim == 2:
            x = x[None]
            single = True
        pred = self.forward(x)[:, -1]
        return pred[0] if single else pred

    def rollout(self, context, steps):
        """context: (time, state_dim). Returns (steps, state_dim) tensor."""
        return self.rollout_batch(
            self._as_fp32_on_device(context)[None], steps)[0]

    def rollout_batch(self, contexts, steps):
        """contexts: (batch, time, state_dim).
        Returns (batch, steps, state_dim) tensor."""
        seq = self._as_fp32_on_device(contexts)
        hs = None
        pred = None
        for t in range(seq.shape[1]):
            pred, hs = self.forward_step(seq[:, t], hs)
        out = [pred]
        for _ in range(steps - 1):
            pred, hs = self.forward_step(pred, hs)
            out.append(pred)
        return torch.stack(out, dim=1)

    # -- conversion / persistence (same .npz format as model.py) ----------
    @classmethod
    def from_numpy(cls, numpy_model, device="cpu"):
        """Exact copy of a model.PhysicalGRU (same names/shapes/FP32)."""
        model = cls(numpy_model.config)
        with torch.no_grad():
            for key, param in model.params.items():
                param.copy_(
                    torch.from_numpy(
                        np.ascontiguousarray(
                            numpy_model.params[key], dtype=np.float32)))
        return ensure_fp32(model).to(resolve_device(device))

    def to_numpy(self):
        """Exact copy back as a model.PhysicalGRU (CPU numpy weights)."""
        model = PhysicalGRU(self.config)
        for key in model.params:
            model.params[key] = (
                self.params[key].detach().cpu().numpy().astype(np.float32))
        return model

    def save(self, path):
        """Save in the same .npz format as model.PhysicalGRU.save, so
        GPU-trained weights load in the original numpy code and back."""
        np.savez(
            path,
            config=np.array(json.dumps(self.config)),
            **{k: v.detach().cpu().numpy().astype(np.float32)
               for k, v in self.params.items()},
        )

    @classmethod
    def load(cls, path, device="auto"):
        """Load a .npz weights file (e.g. weights.npz) onto a device."""
        return cls.from_numpy(PhysicalGRU.load(path), device=device)
