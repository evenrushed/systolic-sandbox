"""PE tests. Inputs are driven on the falling edge and checked on the next one."""
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge


def wrap32(x):
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x & 0x80000000 else x


class PEModel:
    def __init__(self):
        self.acc = self.a_out = self.b_out = 0

    def step(self, a, b, clear=0, rst=0):
        if rst:
            self.acc = self.a_out = self.b_out = 0
            return
        self.acc = 0 if clear else wrap32(self.acc + a * b)
        self.a_out, self.b_out = a, b


async def setup(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst.value = 1
    dut.clear.value = 0
    dut.a_in.value = 0
    dut.b_in.value = 0
    await FallingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst.value = 0


async def step(dut, a, b, clear=0, rst=0):
    dut.a_in.value = a
    dut.b_in.value = b
    dut.clear.value = clear
    dut.rst.value = rst
    await FallingEdge(dut.clk)


def read(dut):
    return (dut.acc.value.to_signed(), dut.a_out.value.to_signed(), dut.b_out.value.to_signed())


@cocotb.test()
async def dot_product(dut):
    await setup(dut)
    a_row = [3, -7, 120, -128]
    b_col = [5, 2, -1, -128]
    for a, b in zip(a_row, b_col):
        await step(dut, a, b)
    expected = sum(a * b for a, b in zip(a_row, b_col))
    assert read(dut)[0] == expected, f"expected {expected}, got {read(dut)[0]}"


@cocotb.test()
async def pass_through_is_one_cycle(dut):
    await setup(dut)
    for a, b in [(1, -1), (-128, 127), (127, -128), (0, 0)]:
        await step(dut, a, b)
        _, a_out, b_out = read(dut)
        assert (a_out, b_out) == (a, b), f"sent ({a}, {b}), got ({a_out}, {b_out})"


@cocotb.test()
async def zeros_do_not_change_acc(dut):
    await setup(dut)
    await step(dut, 10, 10)
    for _ in range(5):
        await step(dut, 0, 0)
    await step(dut, 0, 99)
    assert read(dut)[0] == 100


@cocotb.test()
async def clear_zeroes_only_acc(dut):
    await setup(dut)
    await step(dut, 50, 50)
    await step(dut, 4, -9, clear=1)
    acc, a_out, b_out = read(dut)
    assert acc == 0, f"clear should zero acc, got {acc}"
    assert (a_out, b_out) == (4, -9)
    await step(dut, 2, 3)
    assert read(dut)[0] == 6


@cocotb.test()
async def reset_clears_everything(dut):
    await setup(dut)
    await step(dut, -100, 100)
    await step(dut, 7, 7, rst=1)
    assert read(dut) == (0, 0, 0), f"after reset got {read(dut)}"


@cocotb.test()
async def random_against_model(dut):
    await setup(dut)
    random.seed(4)
    model = PEModel()
    edges = [-128, -1, 0, 1, 127]
    for cycle in range(5000):
        pick = lambda: random.choice(edges) if random.random() < 0.2 else random.randint(-128, 127)
        a, b = pick(), pick()
        clear = int(random.random() < 0.02)
        await step(dut, a, b, clear)
        model.step(a, b, clear)
        got = read(dut)
        want = (model.acc, model.a_out, model.b_out)
        assert got == want, f"cycle {cycle}: a={a} b={b} clear={clear} expected {want}, got {got}"


@cocotb.test()
async def accumulator_wraps_at_32_bits(dut):
    """2^17 products of 2^14 sum to 2^31, which wraps to -2^31. Slow (~4 s)."""
    await setup(dut)
    for _ in range(131071):
        await step(dut, -128, -128)
    assert read(dut)[0] == 2**31 - 16384, f"before wrap: got {read(dut)[0]}"
    await step(dut, -128, -128)
    assert read(dut)[0] == -(2**31), f"after wrap: got {read(dut)[0]}"
