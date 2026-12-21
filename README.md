# systolic-sandbox

An int8 matrix-multiply accelerator in SystemVerilog built around an output-stationary
systolic array, simulated with Icarus Verilog and tested with cocotb. To test it on a real
workload, it runs a quantized MNIST classifier.

- Parameterized N×N array of int8 MACs with 32-bit accumulators; input skew is handled inside the array
- Tiling controller for any `m×k @ k×p` up to `MAX_DIM`, including sizes that aren't multiples of N
- 784→64→10 MLP trained in PyTorch and quantized to int8 (96.48% → 96.44% on the MNIST test set);
  both layers run on the simulated hardware and match a NumPy reference bit for bit

## Design

```
host ──► A mem ─┐
host ──► B mem ─┼─► controller ──► N×N array
host ◄── C mem ◄┘
```

**`pe.sv`**: each cycle, `acc += a_in * b_in` and the inputs are registered out to the right
and below. The 16-bit product is sign-extended into a 32-bit accumulator.

**`systolic_array.sv`**: an N×N grid of PEs. Row *i* of A and column *j* of B are delayed
*i* and *j* cycles (`shift_reg.sv`) so that `A[i][k]` and `B[k][j]` meet in PE(i,j). The
result is ready `K + 2N − 2` cycles after the first input.

**`matmul_engine.sv`**: splits C into N×N tiles and runs each one through
`CLEAR → FEED (k) → DRAIN (2N−2) → WRITE`, which is `k + 2N` cycles per tile. Edge tiles are
padded with zeros and the padding isn't written back.

## Results

MNIST on an 8×8 array, batch of 256:

| Layer | Shape | MACs | Cycles | Utilization |
|---|---|---|---|---|
| fc1 | 256×784 @ 784×64 | 12.8M | 204,800 | 98.0% |
| fc2 | 256×64 @ 64×10 | 164K | 5,120 | 50.0% |

fc2 is limited by fixed per-tile overhead (k = 64) and by only 10 output columns across two
8-wide tiles.

Quantization is symmetric and per-tensor. The hidden-layer scale is calibrated on training
data. Bias, ReLU and rescaling run in Python between the two hardware matmuls.

## Running

Requires Icarus Verilog 12+ and Python 3.10+.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install cocotb numpy
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu  # MNIST only

cd tests/systolic_array && make N=8      # each tests/<module> has a Makefile
make N=2 WAVES=1                          # dump waveforms

python model/train.py && python model/quantize.py
cd tests/mnist && make
```

## Testing

Each module is checked against a Python model:

- **pe**: random inputs weighted toward −128/−1/0/1/127, `clear`/reset, and the exact
  32-bit wrap point
- **systolic_array**: identity, all −128, K ≠ N, and an exact latency check; run at N = 1, 2, 3, 4, 8
- **matmul_engine**: 64×64 on 8×8, ragged and degenerate shapes, back-to-back jobs, and
  exact cycle counts
- **mnist**: int8 accuracy within 1% of float, and every hardware accumulator equal to NumPy

## Limitations

- Memories are idealized: FEED reads N words from A and N from B per cycle, and WRITE stores
  N² words at once. Real SRAMs would need banking.
- Tiles don't overlap, so CLEAR/DRAIN/WRITE are idle time. Double-buffered accumulators
  would hide most of it.
- Bias, ReLU and requantization aren't in hardware yet.
- Simulation only: no synthesis or timing results.
