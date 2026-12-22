#!/usr/bin/env python3
"""Real-data stimulus + golden files for the Part 2 testbench (core_tb_p2.v).

Same file formats as gen_dummy_p2.py, but the weights and frames come from
the team's trained VGG16_quant model (part1/model), i.e. the same 8->8 layer as Part 1:

  * W      : 4-bit signed weights of the 8->8 QuantConv2d layer
  * X0..X3 : 8-bit unsigned input feature maps of that layer for 4 "video frames".
             The frames are one CIFAR-10 test image plus small frame-to-frame changes,
             pushed through the network up to the layer and quantized to 8 bits with
             the layer's act_alpha (4x4 map, zero-padded to 6x6 like Part 1).
               --mode noise : sensor noise + slow brightness drift   (default)
               --mode shift : camera pans 1 px per frame (edge pixels replicated)

Golden files follow the hardware (see gen_dummy_p2.py):
  Y0 = 16*conv(X0_hi) + conv(X0_lo)                 (== conv(X0))
  Yi = Y0 + conv(sat4(Xi - X0)),  i = 1..3          dX taken against X0, saturated to [-8, 7]
  pre-ReLU by default (the tb keeps the ReLU bypass high); --relu writes ReLU(Yi)
  instead, in case the tb is switched to post-ReLU outputs. 20-bit signed lanes.

For the Step 6 analysis it also computes the exact reference conv(Xi) from the
full 8-bit frame and reports the error caused by the 4-bit dX saturation.
That goes to analysis_p2.txt; y{i}_ref.txt and frames_p2.npz are extra (the tb
does not read them).

Two ways to get X0..X3:
  --x-dir DIR : the course-provided X0.txt..X3.txt (8-bit unsigned, updated Nov 23).
                W comes from part1/model/text/weight_itile0_otile0_kij*.txt.
                Only numpy needed. THIS is what the Part 2 spec asks for.
  (default)   : synthetic frames from the model + a CIFAR image (needs torch and
                `git lfs pull`); only for experiments.
Delta generation: dX = sat4(Xi - X0) is computed here in Python, i.e. by the
testbench side emulating the host/DRAM (state this in the report).

Usage (from part2/):
  python3 tb/gen_real_p2.py sim --x-dir path/to/X_files
  python3 tb/gen_real_p2.py [out_dir] [--mode noise|shift] [--image N] [--seed S]
  then compile/run the tb in out_dir exactly like run_p2.sh does (without regenerating).
"""
import argparse
import os
import sys

import numpy as np

ROW = COL = 8          # input / output channels
PAD, KIJ = 1, 9        # 3x3 kernel, padding 1, stride 1 -> output is NI x NI
ACC_BW = 20
HDR = "#comment_line_1\n#comment_line_2\n#comment_line_3\n"


def set_size(ni):
    """NI x NI input map, zero-padded to (NI+2) x (NI+2) = NIJ positions, NI*NI outputs.
    NI = 4 is the old 6x6 testbench / Part 1 layer; NI = 16 is the course X0..X3."""
    global NI, NP, NIJ, ONIJ, INTERIOR, ADDR_BITS
    NI = ni
    NP = ni + 2 * PAD
    NIJ, ONIJ = NP * NP, ni * ni
    p = np.zeros((NP, NP), dtype=bool)
    p[PAD:PAD + NI, PAD:PAD + NI] = True
    INTERIOR = p.reshape(-1)                       # real (non-padding) pixels
    ADDR_BITS = max(11, int(np.ceil(np.log2(KIJ * NIJ))))   # acc_address.txt width


set_size(4)


# ---- hardware-equivalent math (identical to gen_dummy_p2.py for NI = 4) -------
def nij_of(o, kij):
    oy, ox = divmod(o, NI)
    ky, kx = divmod(kij, 3)
    return (oy + ky) * NP + (ox + kx)


def conv(W, x):  # x[in_ch][nij] -> y[o][out_ch], 3x3 valid conv as the array computes it
    return np.array([sum(W[k].T @ x[:, nij_of(o, k)] for k in range(KIJ)) for o in range(ONIJ)])


def golden(W, frames):
    """W[kij][in][out] (4-bit signed), frames: 4 x [in][nij] (8-bit unsigned)."""
    X0 = frames[0]
    x_hi, x_lo = X0 >> 4, X0 & 0xF
    dX_raw = [f - X0 for f in frames[1:]]
    dX = [np.clip(d, -8, 7) for d in dX_raw]          # saturated to 4-bit signed
    passes = [x_hi, x_lo] + dX                         # pass 0..4

    Y0 = 16 * conv(W, x_hi) + conv(W, x_lo)
    assert np.array_equal(Y0, conv(W, X0))
    Ys = [Y0] + [Y0 + conv(W, d) for d in dX]          # what the hardware must produce
    Yref = [conv(W, f) for f in frames]                # exact, from the full 8-bit frames

    lim = 1 << (ACC_BW - 1)
    big = max(np.abs(y).max() for y in Ys + Yref)
    assert big < lim, f"|Y| = {big} does not fit in {ACC_BW}-bit signed lanes"
    return passes, Ys, Yref, dX_raw


# ---- file writers (formats read by core_tb_p2.v) ---------------------------
def word(vals, bits):  # lane 0 in the LSBs, printed MSB first
    return "".join(format(int(v) & ((1 << bits) - 1), f"0{bits}b") for v in reversed(vals))


def write_outputs(Y, path):
    with open(path, "w") as f:
        f.write(HDR)
        for o in range(ONIJ):
            f.write(word(Y[o], ACC_BW) + "\n")


def write_files(out_dir, W, passes, Ys, Yref=None, relu=False):
    os.makedirs(out_dir, exist_ok=True)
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
                f.write(format(k * NIJ + nij_of(o, k), f"0{ADDR_BITS}b") + "\n")

    # relu=True: golden = ReLU(Yi). The accumulation Yi = Y0 + conv(dX) still uses the raw
    # (pre-ReLU) Y0; ReLU is only applied to what the SFU finally outputs.
    act = (lambda y: np.maximum(y, 0)) if relu else (lambda y: y)
    for i, Y in enumerate(Ys):
        write_outputs(act(Y), os.path.join(out_dir, f"y{i}.txt"))
    if Yref is not None:
        for i, Y in enumerate(Yref):
            write_outputs(act(Y), os.path.join(out_dir, f"y{i}_ref.txt"))


# ---- reading the course-provided X0..X3.txt and the weight txt files ------
def _read_lanes(path, lanes=8):
    """Each non-comment line holds `lanes` values: either one binary string
    (lane lanes-1 first / MSB-first, lane 0 in the LSBs, like every txt in this
    project) or `lanes` decimal numbers in lane order. Returns ([lines][lanes], bits)."""
    rows, bits = [], None
    with open(path) as f:
        for ln in f:
            s = ln.strip()
            if not s or s.startswith("#") or s.startswith("//"):
                continue
            if set(s) <= {"0", "1"}:
                if len(s) % lanes:
                    sys.exit(f"{path}: line of {len(s)} bits is not {lanes} lanes")
                b = len(s) // lanes
                bits = bits or b
                rows.append([int(s[(lanes - 1 - r) * b:(lanes - r) * b], 2) for r in range(lanes)])
            else:
                v = [int(t) for t in s.replace(",", " ").split()]
                if len(v) != lanes:
                    sys.exit(f"{path}: expected {lanes} numbers per line, got {len(v)}: {s!r}")
                rows.append(v)
    return np.array(rows, dtype=np.int64), bits


def _find(d, name):
    for n in os.listdir(d):
        if n.lower() == name.lower():
            return os.path.join(d, n)
    sys.exit(f"{name} not found in {d}")


def _read_channel_first(path):
    """Course format (README.txt): one decimal per line, shape [8, H, W], channel-first,
    row-major. Returns [8][H][W] or None if the file is not in that format."""
    with open(path) as f:
        toks = [ln.split() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    if not toks or any(len(t) != 1 for t in toks):
        return None
    v = np.array([int(t[0]) for t in toks], dtype=np.int64)
    ni = int(round(np.sqrt(len(v) / ROW)))
    if ROW * ni * ni != len(v):
        sys.exit(f"{path}: {len(v)} values is not {ROW} x H x H")
    return v.reshape(ROW, ni, ni)


def load_x_txt(x_dir):
    """X0..X3.txt -> 4 frames [in_ch][nij] on the zero-padded grid (8-bit unsigned).
    Sets the map size (NI) from the files."""
    cf = [_read_channel_first(_find(x_dir, f"X{t}.txt")) for t in range(4)]
    if all(c is not None for c in cf):
        if len({c.shape for c in cf}) != 1:
            sys.exit("X0..X3 have different shapes")
        set_size(cf[0].shape[1])
        frames = []
        for t, c in enumerate(cf):
            if c.min() < 0 or c.max() > 255:
                sys.exit(f"X{t}.txt: values outside 0..255")
            p = np.zeros((ROW, NP, NP), dtype=np.int64)
            p[:, PAD:PAD + NI, PAD:PAD + NI] = c
            frames.append(p.reshape(ROW, NIJ))
        return frames

    frames = []                                    # older per-line-8-lanes format, 4x4 map
    for t in range(4):
        path = _find(x_dir, f"X{t}.txt")
        v, bits = _read_lanes(path, ROW)
        if bits is not None and bits != 8:
            sys.exit(f"{path}: {bits}-bit lanes, expected 8-bit unsigned activations")
        if v.min() < 0 or v.max() > 255:
            sys.exit(f"{path}: values outside 0..255")
        if len(v) == NI * NI:                       # 4x4 unpadded -> zero-pad to 6x6
            p = np.zeros((NI + 2 * PAD, NI + 2 * PAD, ROW), dtype=np.int64)
            p[PAD:PAD + NI, PAD:PAD + NI] = v.reshape(NI, NI, ROW)
            v = p.reshape(NIJ, ROW)
        elif len(v) != NIJ:
            sys.exit(f"{path}: {len(v)} lines; expected {NI * NI} (4x4) or {NIJ} (padded 6x6). "
                     f"Check the real size so the tb / SRAM depths can be updated.")
        frames.append(v.T.copy())
    return frames


def load_w_txt(w_dir):
    """Part 1 weight_itile0_otile0_kij{k}.txt -> W[kij][in][out] (4-bit signed)."""
    W = np.zeros((KIJ, ROW, COL), dtype=np.int64)
    for k in range(KIJ):
        v, bits = _read_lanes(os.path.join(w_dir, f"weight_itile0_otile0_kij{k}.txt"), ROW)
        if bits not in (None, 4) or len(v) != COL:
            sys.exit(f"weight kij{k}: expected {COL} lines of 8 x 4-bit")
        if bits:                                     # two's complement
            v = np.where(v >= 8, v - 16, v)
        W[k] = v.T                                   # line c = column c, lane r = row r
    return W


# ---- Step 6 numbers ---------------------------------------------------------
def report(Ys, Yref, dX_raw, extra=""):
    relu = lambda y: np.maximum(y, 0)
    lines = [extra] if extra else []
    lines.append("frame | dX saturated | max|Xi-X0| | max|err| |      MSE | SQNR (dB) | rel err | exact | "
                 "exact after ReLU")
    for i in range(1, 4):
        d = dX_raw[i - 1][:, INTERIOR]
        err = Ys[i] - Yref[i]
        rel = np.abs(err).sum() / max(np.abs(Yref[i]).sum(), 1)
        mse = np.mean(err.astype(float) ** 2)
        sqnr = 10 * np.log10(np.sum(Yref[i].astype(float) ** 2) / np.sum(err.astype(float) ** 2)) \
            if mse > 0 else float("inf")
        lines.append(
            f"  Y{i}  |    {np.mean((d < -8) | (d > 7)):6.1%}    |    {np.abs(d).max():4d}    | "
            f"{np.abs(err).max():8d} | {mse:8.1f} | {sqnr:9.2f} | {rel:7.2%} | "
            f"{np.mean(err == 0):5.1%} | {np.mean(relu(Ys[i]) == relu(Yref[i])):5.1%}")
    lines.append(f"Y0 is exact by construction (16*hi + lo). |Y| max = "
                 f"{max(np.abs(y).max() for y in Ys + Yref)} (limit {(1 << (ACC_BW - 1)) - 1}).")
    lines.append("Passes per kij: differential = 5 (2 for X0 + 3 deltas), conventional = 8 (2 per frame x 4).")
    return "\n".join(lines)


# ---- real data from the trained model --------------------------------------
def _is_lfs_pointer(path):
    with open(path, "rb") as f:
        return f.read(40).startswith(b"version https://git-lfs")


def load_real(args):
    import torch
    import torch.nn.functional as F
    import torchvision
    import torchvision.transforms as T

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    mdir = os.path.join(root, "part1", "model")
    ckpt = os.path.join(mdir, "result", "VGG16_quant", "model_best.pth.tar")
    for p in (ckpt, os.path.join(mdir, "data", "cifar-10-batches-py", "test_batch")):
        if not os.path.exists(p) or _is_lfs_pointer(p):
            sys.exit(f"{p} is missing or still a git-lfs pointer. Run `git lfs pull` in the repo first.")

    sys.path.insert(0, mdir)
    from models import VGG16_quant
    from models.quant_layer import QuantConv2d

    model = VGG16_quant()
    try:
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    except TypeError:  # older torch
        ck = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(ck["state_dict"])
    model.eval()
    layer = next(m for m in model.features
                 if isinstance(m, QuantConv2d) and m.in_channels == ROW and m.out_channels == COL)

    # 4 frames in pixel space [0, 1]
    ds = torchvision.datasets.CIFAR10(root=os.path.join(mdir, "data"), train=False,
                                      download=False, transform=T.ToTensor())
    img, label = ds[args.image]
    g = torch.Generator().manual_seed(args.seed)
    frames_px = [img]
    for t in range(1, 4):
        if args.mode == "noise":
            f = (img + args.drift * t + args.sigma * torch.randn(img.shape, generator=g)).clamp(0, 1)
        else:  # shift: pan t px to the right, replicate the left edge
            f = F.pad(img[None], (t, 0, 0, 0), mode="replicate")[0, :, :, :img.shape[2]]
        frames_px.append(f)

    mean = torch.tensor([0.491, 0.482, 0.447]).view(3, 1, 1)
    std = torch.tensor([0.247, 0.243, 0.262]).view(3, 1, 1)
    batch = torch.stack([(f - mean) / std for f in frames_px])

    captured = {}
    hook = layer.register_forward_hook(lambda m, i, o: captured.__setitem__("x", i[0].detach()))
    with torch.no_grad():
        pred = model(batch).argmax(1).tolist()
    hook.remove()

    # layer input -> 8-bit unsigned with the layer's own clipping threshold
    act = captured["x"]                                   # [4, 8, 4, 4]
    alpha = layer.act_alpha.detach()
    x8 = torch.round((act / alpha).clamp(0, 1) * 255).to(torch.int64).numpy()
    assert x8.shape == (4, ROW, NI, NI), f"layer input is {tuple(x8.shape)}, tb expects (4, 8, 4, 4)"

    # 4-bit signed weights, same extraction as the Part 1 notebook
    w_delta = layer.weight_quant.wgt_alpha.detach() / (2 ** (layer.bit - 1) - 1)
    w_int = torch.round(layer.weight_q.detach() / w_delta).to(torch.int64).numpy()   # [out, in, 3, 3]
    assert w_int.min() >= -8 and w_int.max() <= 7, "weights do not fit in 4-bit signed"
    W = w_int.reshape(COL, ROW, KIJ).transpose(2, 1, 0)                              # W[kij][in][out]

    frames = []
    for t in range(4):
        p = np.zeros((ROW, NI + 2 * PAD, NI + 2 * PAD), dtype=np.int64)
        p[:, PAD:PAD + NI, PAD:PAD + NI] = x8[t]
        frames.append(p.reshape(ROW, NIJ))

    info = (f"image #{args.image} (label {label}), mode={args.mode}, seed={args.seed}, "
            f"act_alpha={alpha.item():.4f}, predicted class per frame = {pred}")
    return W, frames, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", nargs="?", default="sim")
    ap.add_argument("--mode", choices=["noise", "shift"], default="noise")
    ap.add_argument("--image", type=int, default=0, help="CIFAR-10 test image index")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sigma", type=float, default=0.01, help="noise std (pixel scale 0..1)")
    ap.add_argument("--drift", type=float, default=0.005, help="brightness change per frame")
    ap.add_argument("--relu", action="store_true",
                    help="write post-ReLU golden y0..y3 (default: pre-ReLU = raw partial sums, as the "
                         "Part 2 spec and core_tb_p2.v require)")
    ap.add_argument("--x-dir", help="folder with the course-provided X0.txt..X3.txt "
                                    "(8-bit unsigned). Use this for the real deliverable; no torch needed.")
    ap.add_argument("--w-dir", default=None,
                    help="folder with weight_itile0_otile0_kij*.txt (default: part1/model/text)")
    args = ap.parse_args()

    if args.x_dir:
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        w_dir = args.w_dir or os.path.join(root, "part1", "model", "text")
        W = load_w_txt(w_dir)
        frames = load_x_txt(args.x_dir)
        info = (f"X0..X3 from {os.path.abspath(args.x_dir)} ({ROW}x{NI}x{NI}, padded to {NP}x{NP}), "
                f"W from {os.path.abspath(w_dir)}")
    else:
        W, frames, info = load_real(args)
        info = "SYNTHETIC frames (CIFAR image + perturbation, not the course X0..X3): " + info
    info += f", golden = {'post' if args.relu else 'pre'}-ReLU"
    passes, Ys, Yref, dX_raw = golden(W, frames)
    write_files(args.out_dir, W, passes, Ys, Yref, relu=args.relu)
    np.savez(os.path.join(args.out_dir, "frames_p2.npz"), W=W, X=np.array(frames),
             Y=np.array(Ys), Yref=np.array(Yref))

    text = report(Ys, Yref, dX_raw, info)
    with open(os.path.join(args.out_dir, "analysis_p2.txt"), "w") as f:
        f.write(text + "\n")
    print(f"wrote files to {args.out_dir}\n{text}")


if __name__ == "__main__":
    main()
