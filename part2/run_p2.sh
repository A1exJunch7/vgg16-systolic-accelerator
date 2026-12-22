#!/bin/bash
# Part 2 verification with the course inputs (inputs/X0..X3.txt, 8 x 16x16).
#   1. tb/gen_real_p2.py: stimulus (X0 nibbles, dX) + golden Y0..Y3 + Step 6 analysis -> sim/
#   2. compile + run core_tb_p2.v; the log is saved to sim_result.txt
# Usage:  ./run_p2.sh          (add +vcd to also dump the waveform: ./run_p2.sh +vcd)
set -e
cd "$(dirname "$0")"
"${PYTHON:-python3}" tb/gen_real_p2.py sim --x-dir inputs
cd sim
iverilog -g2012 -o p2 ../tb/core_tb_p2.v ../rtl/*.v ../rtl/*.sv
echo "Running simulation (takes a few minutes)..."
{ cat analysis_p2.txt; echo; vvp p2 "$@" | grep -v VCD; } | tee ../sim_result.txt
