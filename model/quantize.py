"""Quantize the trained weights to int8 and compare accuracy against float.

The hidden-activation scale is calibrated on training images. Biases stay float.
"""
import numpy as np

from qmodel import (FLOAT_WEIGHTS, INT8_WEIGHTS, QMAX, float_forward, int8_forward,
                    load_mnist, quantize, scale_for)

CALIBRATION_IMAGES = 5000


def main():
    w = dict(np.load(FLOAT_WEIGHTS))
    x_train, _ = load_mnist(train=True)
    x_test, y_test = load_mnist(train=False)

    s_x = 1.0 / QMAX  # pixels are in [0, 1]
    s_w1 = scale_for(w["w1"])
    s_w2 = scale_for(w["w2"])
    hidden = np.maximum(0, x_train[:CALIBRATION_IMAGES] @ w["w1"].T + w["b1"])
    s_h = float(hidden.max()) / QMAX

    q = {
        "qw1": quantize(w["w1"], s_w1).astype(np.int8),
        "qw2": quantize(w["w2"], s_w2).astype(np.int8),
        "b1": w["b1"], "b2": w["b2"],
        "s_x": s_x, "s_w1": s_w1, "s_w2": s_w2, "s_h": s_h,
    }
    np.savez(INT8_WEIGHTS, **q)

    print(f"scales: s_x={s_x:.5f}  s_w1={s_w1:.5f}  s_w2={s_w2:.5f}  s_h={s_h:.5f}")
    float_acc = (float_forward(x_test, w).argmax(1) == y_test).mean()
    int8_acc = (int8_forward(x_test, q).argmax(1) == y_test).mean()
    print(f"float accuracy: {float_acc:.2%}")
    print(f"int8 accuracy:  {int8_acc:.2%}   (change: {100 * (int8_acc - float_acc):+.2f} points)")
    print(f"saved {INT8_WEIGHTS}")


if __name__ == "__main__":
    main()
