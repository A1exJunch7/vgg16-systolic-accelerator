import numpy as np
np.random.seed(0)

IN_CH, OUT_CH, K, H = 8, 8, 3, 6   # 8 层, 8 个 filter, 3x3 kernel, input 6x6
O = H - K + 1                      # output 4x4

# 随机生成 input 和 weight
x = np.random.randint(0, 16, size=(IN_CH, H, H))           # activation: 0~15
w = np.random.randint(-8, 8, size=(OUT_CH, IN_CH, K, K))   # weight: -8~7

# 用最直接的 conv 算正确答案，再做 ReLU
out = np.zeros((OUT_CH, O, O), dtype=int)
for f in range(OUT_CH):
    for r in range(O):
        for s in range(O):
            out[f, r, s] = np.sum(w[f] * x[:, r:r+K, s:s+K])
out = np.maximum(out, 0)

def to_bin(v, bits):
    return format(int(v) & ((1 << bits) - 1), f'0{bits}b')

def word(vals, bits):   # vals[0] 放最右边 (LSB), vals[7] 放最左边 (MSB)
    return ''.join(to_bin(v, bits) for v in reversed(vals))

# activation: 36 行, 每行 = 一个位置的 8 层值
with open('activation_tile0.txt', 'w') as fp:
    fp.write('#activation#\n#row7_to_row0#\n#.....#\n')
    for i in range(H):
        for j in range(H):
            fp.write(word(x[:, i, j], 4) + '\n')

# weight: 9 个文件, 每个 8 行, 每行 = 一个 filter 的 8 层在这一格的值
for ki in range(K):
    for kj in range(K):
        kij = ki * K + kj
        with open(f'weight_itile0_otile0_kij{kij}.txt', 'w') as fp:
            fp.write('#weight#\n#row7_to_row0#\n#.....#\n')
            for f in range(OUT_CH):
                fp.write(word(w[f, :, ki, kj], 4) + '\n')

# 正确答案: 16 行, 每行 = 一个 output 位置的 8 个 filter 结果, 各 16 bit
with open('out.txt', 'w') as fp:
    fp.write('#output#\n#col7_to_col0#\n#.....#\n')
    for r in range(O):
        for s in range(O):
            fp.write(word(out[:, r, s], 16) + '\n')

# acc 地址: 每个 output 位置要加的 9 个 pmem 地址
with open('acc_address.txt', 'w') as fp:
    for r in range(O):
        for s in range(O):
            for ki in range(K):
                for kj in range(K):
                    kij = ki * K + kj
                    nij = (r + ki) * H + (s + kj)
                    fp.write(to_bin(kij * H * H + nij, 11) + '\n')

print('done')