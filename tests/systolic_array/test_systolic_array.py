"""Array tests. Data is fed unskewed: a_in[i] = A[i][t], b_in[j] = B[t][j] on cycle t."""
import os

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge

N = int(os.environ.get("N", "4"))
rng = np.random.default_rng(5)


def pack8(values):
    word = 0
    for i, v in enumerate(values):
        word |= (int(v) & 0xFF) << (8 * i)
    return word


def read_c(dut):
    flat = int(dut.c_out.value)
    c = np.zeros((N, N), dtype=np.int64)
    for i in range(N):
        for j in range(N):
            x = (flat >> (32 * (i * N + j))) & 0xFFFFFFFF
            c[i, j] = x - (1 << 32) if x & 0x80000000 else x
    return c


def expected(a, b):
    return a.astype(np.int64) @ b.astype(np.int64)


def rand_int8(rows, cols):
    return rng.integers(-128, 128, size=(rows, cols))


async def setup(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst.value = 1
    dut.clear.value = 0
    dut.a_in.value = 0
    dut.b_in.value = 0
    await FallingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst.value = 0


async def feed(dut, a, b):
    k = a.shape[1]
    for t in range(k):
        dut.a_in.value = pack8(a[:, t])
        dut.b_in.value = pack8(b[t, :])
        await FallingEdge(dut.clk)
    dut.a_in.value = 0
    dut.b_in.value = 0


async def drain(dut, edges):
    for _ in range(edges):
        await FallingEdge(dut.clk)


async def matmul(dut, a, b):
    await feed(dut, a, b)
    await drain(dut, 2 * N - 2)
    return read_c(dut)


async def clear(dut):
    dut.clear.value = 1
    await FallingEdge(dut.clk)
    dut.clear.value = 0


def check(got, a, b, label):
    want = expected(a, b)
    assert np.array_equal(got, want), f"{label}\nA=\n{a}\nB=\n{b}\nexpected=\n{want}\ngot=\n{got}"


@cocotb.test()
async def identity(dut):
    await setup(dut)
    a = rand_int8(N, N)
    b = np.eye(N, dtype=np.int64)
    check(await matmul(dut, a, b), a, b, "A x I should equal A")


@cocotb.test()
async def counting_matrices(dut):
    await setup(dut)
    a = np.arange(1, N * N + 1).reshape(N, N)
    b = np.arange(N * N, 0, -1).reshape(N, N)
    check(await matmul(dut, a, b), a, b, "counting matrices")


@cocotb.test()
async def random_square(dut):
    await setup(dut)
    for trial in range(10):
        a, b = rand_int8(N, N), rand_int8(N, N)
        check(await matmul(dut, a, b), a, b, f"random trial {trial}")
        await clear(dut)


@cocotb.test()
async def all_minus_128(dut):
    await setup(dut)
    a = np.full((N, N), -128)
    b = np.full((N, N), -128)
    check(await matmul(dut, a, b), a, b, "all -128")


@cocotb.test()
async def rectangular_k(dut):
    await setup(dut)
    for k in (1, 3 * N + 1):
        a, b = rand_int8(N, k), rand_int8(k, N)
        check(await matmul(dut, a, b), a, b, f"K = {k}")
        await clear(dut)


@cocotb.test()
async def latency_is_exactly_k_plus_2n_minus_2(dut):
    """One edge early, only PE(N-1, N-1) should be missing its last product.
    Not meaningful for N = 1 (that edge is still inside the feed)."""
    if N == 1:
        return
    await setup(dut)
    k = N
    a, b = rand_int8(N, k), rand_int8(k, N)
    a[N - 1, k - 1] = b[k - 1, N - 1] = 5
    want = expected(a, b)

    await feed(dut, a, b)
    await drain(dut, 2 * N - 3)
    early = read_c(dut)
    partial = want.copy()
    partial[N - 1, N - 1] -= 25
    assert np.array_equal(early, partial), f"expected=\n{partial}\ngot=\n{early}"

    await drain(dut, 1)
    assert np.array_equal(read_c(dut), want), "result not ready at K + 2N - 2 edges"


@cocotb.test()
async def result_holds_after_done(dut):
    await setup(dut)
    a, b = rand_int8(N, N), rand_int8(N, N)
    await matmul(dut, a, b)
    await drain(dut, 20)
    check(read_c(dut), a, b, "result changed while idle")
