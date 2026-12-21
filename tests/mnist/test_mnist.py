"""MNIST (784 -> 64 -> 10) with both matmuls on the engine.

Needs model/mlp_float.npz and model/mlp_int8.npz (run model/train.py, then
model/quantize.py). The two tests separate quantization error from RTL bugs.
"""
import os
import sys
from pathlib import Path

import cocotb
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "tests" / "common"))
import qmodel  # noqa: E402
from engine import Engine  # noqa: E402

N = int(os.environ.get("N", "8"))
MAX = int(os.environ.get("MAX_DIM", "1024"))
IMAGES = int(os.environ.get("IMAGES", "256"))


def load_weights():
    for path in (qmodel.FLOAT_WEIGHTS, qmodel.INT8_WEIGHTS):
        assert path.exists(), f"{path.name} missing: run model/train.py and model/quantize.py"
    return dict(np.load(qmodel.FLOAT_WEIGHTS)), dict(np.load(qmodel.INT8_WEIGHTS))


@cocotb.test()
async def int8_accuracy_close_to_float(dut):
    w, q = load_weights()
    x, y = qmodel.load_mnist(train=False)
    float_acc = (qmodel.float_forward(x, w).argmax(1) == y).mean()
    int8_acc = (qmodel.int8_forward(x, q).argmax(1) == y).mean()
    dut._log.info(f"float {float_acc:.2%}, int8 {int8_acc:.2%} (10k test images)")
    assert int8_acc >= float_acc - 0.01


@cocotb.test()
async def hardware_matches_int8_model(dut):
    assert IMAGES <= MAX
    _, q = load_weights()
    x, y = qmodel.load_mnist(train=False)
    x, y = x[:IMAGES], y[:IMAGES]
    eng = Engine(dut, N, MAX)
    await eng.reset()

    acc1, c1 = await eng.matmul(qmodel.quantize_input(x, q), q["qw1"].T, "fc1")
    qh = qmodel.hidden_from_acc(acc1, q)
    acc2, c2 = await eng.matmul(qh, q["qw2"].T, "fc2")
    preds = qmodel.logits_from_acc(acc2, q).argmax(1)

    for name, (m, k, p), cycles in (("fc1", (IMAGES, 784, q["qw1"].shape[0]), c1),
                                    ("fc2", (IMAGES, qh.shape[1], 10), c2)):
        dut._log.info(f"{name}: {cycles:,} cycles, {m * k * p / (cycles * N * N):.1%} utilization")
    assert np.array_equal(preds, qmodel.int8_forward(x, q).argmax(1))
    dut._log.info(f"accuracy on {IMAGES} images: {(preds == y).mean():.2%}")
