"""Minimal dependency-free MLP with backprop and Adam, for B-track policies.

This exists so the ACT-like and Diffusion-like policies can be trained and
evaluated on this Windows host without PyTorch/numpy. The numerical core is
standard fully-connected layers + tanh + MSE, which is sufficient to exercise
the action-chunking and conditional-denoising interfaces end to end.
"""
from __future__ import annotations

import math
import random


def tanh(x: float) -> float:
    return math.tanh(x)


def dtanh(y: float) -> float:
    return 1.0 - y * y


class MLP:
    """Fully connected network: tanh hidden layers + linear output."""

    def __init__(self, dims: list[int], seed: int = 0) -> None:
        if len(dims) < 2:
            raise ValueError('dims must have input and output')
        rng = random.Random(seed)
        self.dims = dims
        self.W: list[list[list[float]]] = []
        self.b: list[list[float]] = []
        self.mW: list[list[list[float]]] = []
        self.vW: list[list[list[float]]] = []
        self.mb: list[list[float]] = []
        self.vb: list[list[float]] = []
        for i in range(len(dims) - 1):
            fin, fout = dims[i], dims[i + 1]
            scale = math.sqrt(2.0 / (fin + fout))
            self.W.append([[rng.gauss(0.0, scale) for _ in range(fin)]
                           for _ in range(fout)])
            self.b.append([0.0] * fout)
            self.mW.append([[0.0] * fin for _ in range(fout)])
            self.vW.append([[0.0] * fin for _ in range(fout)])
            self.mb.append([0.0] * fout)
            self.vb.append([0.0] * fout)
        self._cache: list[list[float]] = []
        self._pre: list[list[float]] = []

    def forward(self, x: list[float]) -> list[float]:
        self._cache = [x]
        self._pre = []
        h = x
        last = len(self.W) - 1
        for li, (W, b) in enumerate(zip(self.W, self.b)):
            pre = [sum(w * v for w, v in zip(row, h)) + bi for row, bi in zip(W, b)]
            self._pre.append(pre)
            h = [tanh(v) for v in pre] if li < last else pre
            self._cache.append(h)
        return h

    def backward(self, grad_out: list[float], lr: float = 1e-3,
                 step: int = 1, beta1: float = 0.9, beta2: float = 0.999,
                 clip: float = 2.0) -> None:
        """Backpropagate MSE-style gradient and take one Adam step."""
        grads_w: list[list[list[float]]] = []
        grads_b: list[list[float]] = []
        g = grad_out
        for li in range(len(self.W) - 1, -1, -1):
            h_prev = self._cache[li]
            nout, nin = len(self.W[li]), len(h_prev)
            gw = [[g[o] * h_prev[i] for i in range(nin)] for o in range(nout)]
            gb = list(g)
            if li > 0:
                # tanh derivative w.r.t. previous hidden layer pre-activations
                pre = self._pre[li - 1]
                g_prev = [0.0] * len(pre)
                for o in range(nout):
                    go = g[o]
                    if go == 0.0:
                        continue
                    row = self.W[li][o]
                    for i in range(len(pre)):
                        g_prev[i] += go * row[i] * dtanh(tanh(pre[i]))
                g = g_prev
            else:
                g = None  # type: ignore[assignment]
            grads_w.append(gw)
            grads_b.append(gb)
        grads_w.reverse()
        grads_b.reverse()

        bc1 = 1.0 - beta1 ** step
        bc2 = 1.0 - beta2 ** step
        for li, (gw, gb) in enumerate(zip(grads_w, grads_b)):
            for o in range(len(self.W[li])):
                self.b[li][o] = _adam_update(
                    self.b[li][o], gb[o], self.mb[li][o], self.vb[li][o],
                    self.mb[li], self.vb[li], o, lr, bc1, bc2, beta1, beta2, clip)
                for i in range(len(self.W[li][o])):
                    self.W[li][o][i] = _adam_update(
                        self.W[li][o][i], gw[o][i], self.mW[li][o][i],
                        self.vW[li][o][i], self.mW[li], self.vW[li],
                        (o, i), lr, bc1, bc2, beta1, beta2, clip)


def _adam_update(param: float, grad: float, m: float, v: float,
                 m_ref: list, v_ref: list, idx, lr: float,
                 bc1: float, bc2: float, beta1: float, beta2: float,
                 clip: float) -> float:
    grad = max(-clip, min(clip, grad))
    m = beta1 * m + (1.0 - beta1) * grad
    v = beta2 * v + (1.0 - beta2) * grad * grad
    if isinstance(idx, tuple):
        o, i = idx
        m_ref[o][i], v_ref[o][i] = m, v
    else:
        m_ref[idx], v_ref[idx] = m, v
    return param - lr * (m / bc1) / (math.sqrt(v / bc2) + 1e-8)


def mse_grad(pred: list[float], target: list[float],
             weights: list[float] | None = None) -> tuple[float, list[float]]:
    """Return 0.5 * weighted-mean((pred-target)^2) and dLoss/dpred."""
    n = len(pred)
    w = weights or [1.0] * n
    sw = sum(w)
    g = [w[i] * (pred[i] - target[i]) / sw for i in range(n)]
    loss = 0.5 * sum(w[i] * (pred[i] - target[i]) ** 2 for i in range(n)) / sw
    return loss, g
