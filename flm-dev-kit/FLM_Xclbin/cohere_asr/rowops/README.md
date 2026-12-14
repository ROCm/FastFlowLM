<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# cohere_asr/rowops

Everything the encoder does to activation rows between two matrix products, in one xclbin; a call runs one operation over
`n` rows. bf16 in and out, 768 channels. `rbf` rounds to the nearest even bf16; every op output is rounded and sums are
fp32, as in the engine's host code, so most outputs are bit-identical to it.

| operation | input row `[a \| b]` | output rows | parameters |
|---|---|---|---|
| `CONV` | pointwise_conv1's output | `y[t] = SiLU(BatchNorm(conv9(GLU(a, b))[t]))`: GLU `rbf(a sigmoid(b))`, depthwise conv k = 9 with zero padding and bias, `v = rbf(c bn_a + bn_b)`, `rbf(v sigmoid(v))` | 9 taps, bias, bn_a, bn_b (fp32) |
| `GATE` `SWIGLU` | gate, up (3 chunks of 768 per token) | `rbf(rbf(a sigmoid(a)) b)` | none |
| `GATE` `GLU`, `SILU` | | `rbf(a sigmoid(b))`, `rbf(a sigmoid(a))` | none |
| `QKNORM` | q, k (8 heads x 96 each) | per head `rbf(rbf(x r) w)` with `r = rsqrt(mean(x^2) + eps)`, then RoPE `rbf(rbf(x cos) + rbf(rotate_half(x) sin))`; rows q', k'. `rope = false` leaves RoPE out | q / k norm weights, cos / sin per row |
| `RESNORM` | residual stream x, branch output t | `x' = rbf(x + s t)` and `xn = rbf(rbf(x' r) w)`, r over all 768 channels; `has_branch = false`: the norm alone | norm weight |

## Design

The dataflow is `../../Gemma4/conv1d_prefill`'s: a column takes a segment of rows (ceil(n / 8) each), its memtile hands
core i the two 192-channel runs `[a_i | b_i]` of every row, and joins the cores' 192-channel outputs into 768-wide rows.
A parameter block of 14 x 768 bf16 slots is broadcast to the four cores per call. What is new:

* **Edges in the kernel.** Per column the RTPs give the rows to produce, and for the conv the zero rows to assume before
  the first input row and the number of input rows. No guard rows, and a GEMM's padding rows (its bias, not zero) are
  never read.
* **Addressing in the host sequence.** Parts a and b, outputs y and y2 have their own offsets in buffers with any row
  pitch, so the operations read GEMM outputs in place and write where the next call reads.
* **A sum over the column.** The RMSNorm of 768 channels needs all four cores' sums of squares. Each core has a
  two-float exchange buffer the core above it also maps: the partial sums go up the column, the total comes back down,
  two locks per hop (`column_sum` in `kernel/rowops.cc`).
* **fp32 exp2** (`exp2_f32` in `kernel/rowops_kernel.h`) for the sigmoids: see `../README.md`.
* **1 / sqrt** is the hardware `invsqrt` plus a Newton step; `x * r` is three exact native products with r split into
  three bf16 parts.

## API (`host/seq_gen.hpp`, namespace `cohere_asr_rowops`)

```cpp
call_t c;  c.n = n;  c.rtp_address = 35456;        // rtp_rowops_* in build/xclbins/rtp_addresses.txt
c.mode = RESNORM;  c.s = 0.5f;                     // x' = x + 0.5 t, xn = norm(x')
c.in_pitch = 2048;  c.a_offset = 0;  c.b_offset = 1024;       // bf16 elements; a, b in the `in` buffer
c.out_pitch = 2048; c.y_offset = 0;  c.y2_offset = 1024;      // x' -> y, xn -> y2 in the `out` buffer
gen_seq(app.seq(), c);                             // once per shape
app.create_run(out, in, w).start();                // run arguments: out, in, w (in and out may be one buffer)
```

* Parameter blocks (`W_SLOTS` = 10752 bf16 slots at `w_offset`): `pack_conv`, `pack_resnorm`, and `pack_qknorm`, which
  writes 8 blocks (`w_per_column`: the RoPE rows differ per column and depend on `n`). The gates take none.
* `chunks = 3` for the FFN's SwiGLU: gate at `a_offset + r in_pitch + 768 j`, up at `b_offset + ...`, output chunk j at
  `y_offset + r out_pitch + 768 j`.
* `b_offset > a_offset` and `y2_offset > y_offset` always; an unused b is read and ignored.
* Limits: n <= 8120; QKNORM n <= 832 (RoPE rows per block); chunks > 1: n <= 2016 (a descriptor repeats 63 times and a
  shim channel takes 4 of them; 6 hang the call).
* 8 columns once n >= 8, 32 cores, all shims. `call_t::skip` (CONV, test only) leaves stages out.

## Test

```bash
make bitstream && make host CXX="g++ -include climits" XRT_ROOT=/usr   # bitstream: see ../README.md
./run.exe --op conv|swiglu|glu|silu|qknorm|qknorm_norope|resnorm|norm [--n 438] [--pitch 1]
./run.exe --op resnorm --refs ../refs/fl35/L11     # a block's own tensors and parameters (../tools/dump_refs.py)
```

Random operands include outliers (-800, 300, 700) and, for the norms, rows a thousand times quieter. PASSED: within 0.2 %
relative L2 of the host reference, every row written, nothing written outside the output columns, two runs
bit-identical. All eight operations pass at n = 1, 7, 9, 64, 300, 438, 512, 832 and (but QKNORM) 3000 / 2016, with and
without padded rows. Ryzen AI 7 PRO 350 (Krackan), n = 438, median of 30 calls:

| operation | time | bit-exact vs host code | vs transformers' tensors, blocks 0 / 5 / 11 / 17 / 23 of `fl35` |
|---|---|---|---|
| conv | 270 us | 99.8 % | 1.9e-4 ... 3.2e-4 rel L2 |
| swiglu [438][2 x 2304] | 295 us | 99.9 % | |
| glu / silu | 195 / 210 us | 99.9 % | |
| qknorm (q and k) | 275 us | 100 % | 6e-5 ... 1e-4 (the host code: the same) |
| resnorm (x' and xn) | 125 us | 100 % | 0 ... 3e-5 |
| norm | 170 us | 100 % | 0 ... 3e-5 |

A call has about 110 us of fixed cost; a sigmoid over 438 x 768 values costs about 95 us.
