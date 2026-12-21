import os
import random
from collections import deque

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge

DEPTH = int(os.environ.get("DEPTH", "4"))


async def setup(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst.value = 1
    dut.d.value = 0
    await FallingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst.value = 0


@cocotb.test()
async def single_value_latency(dut):
    await setup(dut)
    dut.d.value = 0xAB
    for edge in range(1, DEPTH + 3):
        await FallingEdge(dut.clk)
        dut.d.value = 0
        got = int(dut.q.value)
        expected = 0xAB if edge == DEPTH else 0
        assert got == expected, f"after {edge} edges: expected {expected:#x}, got {got:#x}"


@cocotb.test()
async def stream_against_model(dut):
    await setup(dut)
    random.seed(3)
    chain = deque([0] * DEPTH)
    for cycle in range(500):
        value = random.randint(0, 255)
        dut.d.value = value
        await FallingEdge(dut.clk)
        chain.appendleft(value)
        chain.pop()
        assert int(dut.q.value) == chain[-1], f"cycle {cycle}: expected {chain[-1]}, got {int(dut.q.value)}"


@cocotb.test()
async def reset_clears_all_stages(dut):
    await setup(dut)
    for _ in range(DEPTH):
        dut.d.value = 0xFF
        await FallingEdge(dut.clk)
    dut.rst.value = 1
    dut.d.value = 0
    await FallingEdge(dut.clk)
    dut.rst.value = 0
    for _ in range(DEPTH + 1):
        assert int(dut.q.value) == 0
        await FallingEdge(dut.clk)
