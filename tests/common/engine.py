"""Helpers for driving matmul_engine from cocotb."""
import math

import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge, Timer


class Engine:
    def __init__(self, dut, n, max_dim):
        self.dut, self.n, self.max = dut, n, max_dim

    async def reset(self):
        d = self.dut
        Clock(d.clk, 10, unit="ns").start()
        for sig in (d.a_we, d.b_we, d.start, d.a_waddr, d.b_waddr,
                    d.a_wdata, d.b_wdata, d.c_raddr, d.m, d.k, d.p):
            sig.value = 0
        d.rst.value = 1
        await FallingEdge(d.clk)
        await FallingEdge(d.clk)
        d.rst.value = 0

    def expected_cycles(self, m, k, p):
        return math.ceil(m / self.n) * math.ceil(p / self.n) * (k + 2 * self.n)

    async def load(self, a, b):
        d = self.dut
        a_items = [(r * self.max + c, int(v) & 0xFF) for (r, c), v in np.ndenumerate(a)]
        b_items = [(r * self.max + c, int(v) & 0xFF) for (r, c), v in np.ndenumerate(b)]
        for i in range(max(len(a_items), len(b_items))):
            for items, we, addr, data in ((a_items, d.a_we, d.a_waddr, d.a_wdata),
                                          (b_items, d.b_we, d.b_waddr, d.b_wdata)):
                we.value = int(i < len(items))
                if i < len(items):
                    addr.value, data.value = items[i]
            await FallingEdge(d.clk)
        d.a_we.value = 0
        d.b_we.value = 0

    async def run(self, m, k, p):
        """Start a job and wait for done. Returns cycle_count."""
        d = self.dut
        d.m.value, d.k.value, d.p.value = m, k, p
        d.start.value = 1
        await FallingEdge(d.clk)
        d.start.value = 0
        limit = self.expected_cycles(m, k, p) + 100
        for _ in range(limit):
            if d.done.value:
                return int(d.cycle_count.value)
            assert d.busy.value, "busy dropped before done"
            await FallingEdge(d.clk)
        raise AssertionError(f"no done after {limit} cycles")

    async def read_c(self, rows, cols):
        d = self.dut
        c = np.zeros((rows, cols), dtype=np.int64)
        for r in range(rows):
            for col in range(cols):
                d.c_raddr.value = r * self.max + col
                await Timer(1, unit="ns")
                c[r, col] = d.c_rdata.value.to_signed()
        # The 1 ns reads drift off the clock grid; get back onto a falling edge
        # or the next load() can land its first write exactly on a rising edge.
        await RisingEdge(d.clk)
        await FallingEdge(d.clk)
        return c

    async def matmul(self, a, b, label=""):
        """Load, run and read back. Checks the result and cycle count against NumPy."""
        m, k = a.shape
        p = b.shape[1]
        await self.load(a, b)
        cycles = await self.run(m, k, p)
        got = await self.read_c(m, p)
        want = a.astype(np.int64) @ b.astype(np.int64)
        bad = np.argwhere(got != want)
        assert len(bad) == 0, (
            f"{label} ({m}x{k} @ {k}x{p}): {len(bad)} wrong, first at {tuple(bad[0])}: "
            f"expected {want[tuple(bad[0])]}, got {got[tuple(bad[0])]}"
        )
        assert cycles == self.expected_cycles(m, k, p), (
            f"{label}: {cycles} cycles, expected {self.expected_cycles(m, k, p)}"
        )
        return got, cycles
