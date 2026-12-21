import os
import sys
from pathlib import Path

import cocotb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from engine import Engine  # noqa: E402

N = int(os.environ.get("N", "8"))
MAX = int(os.environ.get("MAX_DIM", "64"))
rng = np.random.default_rng(6)


def rand_int8(rows, cols):
    return rng.integers(-128, 128, size=(rows, cols))


async def new_engine(dut):
    eng = Engine(dut, N, MAX)
    await eng.reset()
    return eng


@cocotb.test()
async def single_tile(dut):
    eng = await new_engine(dut)
    await eng.matmul(rand_int8(N, N), rand_int8(N, N), "single tile")


@cocotb.test()
async def full_size(dut):
    eng = await new_engine(dut)
    await eng.matmul(rand_int8(MAX, MAX), rand_int8(MAX, MAX), "full size")


@cocotb.test()
async def ragged_sizes(dut):
    eng = await new_engine(dut)
    for m, k, p in ((13, 7, 10), (N + 1, 3, 2 * N - 1), (MAX - 1, MAX - 3, MAX - 5)):
        await eng.matmul(rand_int8(m, k), rand_int8(k, p), "ragged")


@cocotb.test()
async def smallest_sizes(dut):
    eng = await new_engine(dut)
    await eng.matmul(rand_int8(1, 1), rand_int8(1, 1), "1x1x1")
    await eng.matmul(rand_int8(N + 1, 1), rand_int8(1, N + 1), "k = 1")


@cocotb.test()
async def tall_and_wide(dut):
    eng = await new_engine(dut)
    await eng.matmul(rand_int8(MAX, 5), rand_int8(5, 3), "tall")
    await eng.matmul(rand_int8(2, MAX), rand_int8(MAX, MAX), "wide")


@cocotb.test()
async def worst_case_values(dut):
    eng = await new_engine(dut)
    await eng.matmul(np.full((N + 3, MAX), -128), np.full((MAX, N + 3), -128), "all -128")


@cocotb.test()
async def back_to_back_runs(dut):
    """A small second job must only overwrite its own corner of C."""
    eng = await new_engine(dut)
    first, _ = await eng.matmul(rand_int8(MAX, MAX), rand_int8(MAX, MAX), "run 1")
    second, _ = await eng.matmul(rand_int8(5, 4), rand_int8(4, 6), "run 2")
    want = first.copy()
    want[:5, :6] = second
    assert np.array_equal(await eng.read_c(MAX, MAX), want), "run 2 wrote outside its area"
