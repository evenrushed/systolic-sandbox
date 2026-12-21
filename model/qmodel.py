"""MNIST loading, symmetric per-tensor int8 quantization, and NumPy reference models.

x @ W.T ~= (s_x * s_w) * (q_x @ q_w.T), so the matmul itself is pure integer.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FLOAT_WEIGHTS = ROOT / "model" / "mlp_float.npz"
INT8_WEIGHTS = ROOT / "model" / "mlp_int8.npz"
QMAX = 127  # symmetric range, -127..127


def load_mnist(train=False):
    from torchvision import datasets
    ds = datasets.MNIST(DATA_DIR, train=train, download=True)
    x = ds.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
    return x, ds.targets.numpy()


def scale_for(t):
    return float(np.abs(t).max()) / QMAX


def quantize(t, scale):
    return np.clip(np.round(t / scale), -QMAX, QMAX).astype(np.int64)


def float_forward(x, w):
    h = np.maximum(0, x @ w["w1"].T + w["b1"])
    return h @ w["w2"].T + w["b2"]


# The int8 model is split at the two matmuls, which run on the hardware.

def quantize_input(x, q):
    return quantize(x, q["s_x"])


def hidden_from_acc(acc1, q):
    h = acc1 * (q["s_x"] * q["s_w1"]) + q["b1"]
    return quantize(np.maximum(h, 0), q["s_h"])


def logits_from_acc(acc2, q):
    return acc2 * (q["s_h"] * q["s_w2"]) + q["b2"]


def int8_forward(x, q):
    acc1 = quantize_input(x, q) @ q["qw1"].astype(np.int64).T
    acc2 = hidden_from_acc(acc1, q) @ q["qw2"].astype(np.int64).T
    return logits_from_acc(acc2, q)
