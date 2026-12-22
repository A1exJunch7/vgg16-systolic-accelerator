"""Dummy stimulus + golden files for the Part 2 testbench (core_tb_p2.v).

Random 4-bit signed weights and four correlated 8-bit unsigned frames X0..X3
(8 input channels x 6x6), so the RTL can be checked before the real files exist.
Swap in the real weights / X0..X3 later; the file formats stay the same.

Usage:  python3 gen_dummy_p2.py [out_dir] [seed] [stress]
"""
import os
import sys
import numpy as np

out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
stress = len(sys.argv) > 3 and sys.argv[3] == "stress"   # worst-case magnitudes (|Y| > 2^15)
os.makedirs(out_dir, exist_ok=True)
rng = np.random.default_rng(seed)

ROW = COL = 8          # input / output channels
NIJ, ONIJ, KIJ = 36, 16, 9
ACC_BW = 20

# ---- data -------------------------------------------------------------------
W = rng.integers(-8, 8, size=(KIJ, ROW, COL))            # W[kij][in_ch][out_ch]
X0 = rng.integers(0, 256, size=(ROW, NIJ))
if stress:
    W = np.where(rng.random(W.shape) < 0.9, -8, 7)
    X0 = rng.integers(240, 256, size=(ROW, NIJ))
frames = [X0]
for _ in range(3):  # small frame-to-frame changes, a few large ones to hit saturation
    d = rng.integers(-6, 7, size=(ROW, NIJ))
    big = rng.random((ROW, NIJ)) < 0.05
    d[big] = rng.integers(-60, 61, size=big.sum())
    frames.append(np.clip(X0 + d, 0, 255))

x_hi, x_lo = X0 >> 4, X0 & 0xF
dX = [np.clip(frames[i] - X0, -8, 7) for i in (1, 2, 3)]   # saturated to 4-bit signed
passes = [x_hi, x_lo] + dX                                   # pass 0..4


def nij_of(o, kij):
    oy, ox = divmod(o, 4)
    ky, kx = divmod(kij, 3)
    return (oy + ky) * 6 + (ox + kx)


def conv(x):  # x[in_ch][nij] -> y[o][out_ch], 3x3 valid conv as the array computes it
    return np.array([sum(W[k].T @ x[:, nij_of(o, k)] for k in range(KIJ)) for o in range(ONIJ)])


Y0 = 16 * conv(x_hi) + conv(x_lo)
assert np.array_equal(Y0, conv(X0))
Yi = [Y0 + conv(d) for d in dX]

# ---- file writers -----------------------------------------------------------
HDR = "#comment_line_1\n#comment_line_2\n#comment_line_3\n"


def word(vals, bits):  # lane 0 in the LSBs, printed MSB first
    return "".join(format(int(v) & ((1 << bits) - 1), f"0{bits}b") for v in reversed(vals))


with open(os.path.join(out_dir, "act_p2.txt"), "w") as f:
    f.write(HDR)
    for x in passes:
        for t in range(NIJ):
            f.write(word(x[:, t], 4) + "\n")

for k in range(KIJ):
    with open(os.path.join(out_dir, f"weight_kij{k}.txt"), "w") as f:
        f.write(HDR)
        for c in range(COL):            # line c -> array column c; position r -> row r
            f.write(word(W[k][:, c], 4) + "\n")

with open(os.path.join(out_dir, "acc_address.txt"), "w") as f:
    for o in range(ONIJ):
        for k in range(KIJ):
            f.write(format(k * NIJ + nij_of(o, k), "011b") + "\n")

for name, Y in [("y0.txt", Y0)] + [(f"y{i+1}.txt", Yi[i]) for i in range(3)]:
    with open(os.path.join(out_dir, name), "w") as f:
        f.write(HDR)
        for o in range(ONIJ):
            f.write(word(Y[o], ACC_BW) + "\n")

sat = np.mean([np.mean((frames[i] - X0 < -8) | (frames[i] - X0 > 7)) for i in (1, 2, 3)])
print(f"wrote files to {out_dir}; |Y| max = {max(abs(Y0).max(), *(abs(y).max() for y in Yi))}, "
      f"dX saturated fraction = {sat:.3f}")
