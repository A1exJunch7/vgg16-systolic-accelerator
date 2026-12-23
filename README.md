# 8×8 Weight-Stationary Systolic Array for VGG16

A 4-bit, weight-stationary 2D systolic array that runs a quantized VGG16 convolution layer, extended with **differential video-frame processing**, zero-skip PE gating, pipelined control, and tiling. Written in Verilog/SystemVerilog, simulated with Icarus Verilog, and mapped to a Cyclone IV GX FPGA with Quartus 19.1.

> **Team project.** This was built by a team of six for ECE 284 at UC San Diego. This repository is a showcase version: the results below are the team's, and my own part is described in the next section.

## My contribution: RTL and verification for differential frame processing (Part 2)

I worked on Part 2 with a teammate. My work moved it from a small random-data setup to the full 8-channel, 16×16 input frames:

- **RTL scaling** ([`core.v`](part2/rtl/core.v), [`corelet.sv`](part2/rtl/corelet.sv)): extended the Part 2 RTL from 6×6 to 18×18 padded frames (324 positions), with larger activation and partial-sum memories and a wider address and instruction format.
- **Stimulus, golden model and analysis** ([`part2/tb/gen_real_p2.py`](part2/tb/gen_real_p2.py)): splits the 8-bit base frame into nibbles, computes saturated 4-bit frame deltas, writes the bit-exact expected outputs, and measures the error caused by saturation.
- **Testbench and one-command flow**: updated the testbench to stream each frame in 9 chunks of 36 positions, and updated the run script.

**Result:** 1024 / 1024 outputs match the golden model, using 45 activation passes instead of 72.

### How it works

The array multiplies 4-bit activations, so an 8-bit frame normally needs two passes (high and low nibble). Consecutive video frames are similar, so only the first frame needs full precision:

```
Y0 = 16 · (W ∗ X0_high) + (W ∗ X0_low)       2 passes
Yi = Y0 + W ∗ sat4(Xi − X0),  i = 1..3       1 pass each
```

Four frames take 5 passes per kernel position instead of 8, a 37.5% reduction. In simulation the execution phase takes 56,394 cycles, against an estimated 89,955 for the conventional method. The test frames differ from the base frame by at most 7, so saturation never triggers and the results are exact. Larger motion between frames would introduce some error.

## Architecture

```
activation / weight SRAM
        │
        ▼
   L0 (one FIFO per row) ──► 8×8 MAC array ──► OFIFO (one FIFO per column)
                                                       │
                                                       ▼
        output ◄── SFU (accumulate, scale, ReLU) ◄── partial-sum SRAM
```

## Team results

| | Result |
|---|---|
| VGG16 8→8 layer | 16 / 16 output pixels match |
| Differential frames X0–X3 | 1024 / 1024 outputs match, 45 vs. 72 passes |
| Pipelined control | 2037 → 729 cycles (2.8× fewer); 7.10 → 3.09 µJ per layer (−56%) |
| Zero-skip PE gating | 83% of MACs skipped in Part 1, 33% in Part 2; −4.6% core dynamic power, for +2.2% logic elements and −8.5% Fmax |
| Tiled 32×32 layer | 64 / 64 output pixels match; 31,007 cycles, 102.74 µJ per layer |
| FPGA mapping (baseline) | 114.05 MHz Fmax (slow, 100 °C), 17,163 logic elements |
| Model accuracy (4-bit weights and activations) | 92.27% on CIFAR-10 |

Energy and zero-skip power figures come from gate-level simulation at 100 MHz. Full reports and logs are in [`results/`](results/).

## What's in this repository

| Path | Contents |
|---|---|
| `part1/rtl/` | Top level (`core`), datapath (`corelet`), SFU, clock gater |
| `part1/tb/` | Gate-level wrapper, timing constraint, random stimulus generator |
| `part2/rtl/` | Part 2 versions, with 20-bit SFU lanes and ×16 scaling |
| `part2/tb/` | Stimulus, golden-output and analysis scripts |
| `results/` | Timing, power and utilization summaries, and simulation logs |

**Not included:** the MAC array, FIFO and SRAM modules, the testbenches, the model training code and the input frames. These are, or build on, course-provided material that I can't redistribute. As a result, the RTL here is for reading and **won't simulate on its own**. File names mentioned in the reports and comments may refer to files that aren't here.

The Part 2 random-stimulus generator runs on its own with Python 3 and NumPy:

```bash
python3 part2/tb/gen_dummy_p2.py sim
```
