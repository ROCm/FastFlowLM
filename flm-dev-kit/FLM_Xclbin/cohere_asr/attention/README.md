<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# cohere_asr/attention

The encoder's self-attention core: 8 heads x 96, bidirectional, bf16 in and out.
`o[t][h] = softmax_j(q[t][h] . k[j][h] / sqrt(96)) . v[j][h]` over the `n` valid tokens; q and k arrive after the per-head
QK RMSNorm and RoPE.

Derived from `../../MiniCPM_V_BF16/vision_attn_kv` (16 heads x 72): same tiles, flows, locks and kernel. What changed:

* head_dim 96 (`iron/attn_aie.py` `d`, `kernel/common.h` `dh`, `scale`); 12 blocks of 8 along head_dim, so no odd tail.
* The core's q buffer has the size of the bfp16 blocks it stores (6912 B, not 12288) and the stack is 6 KB (the kernel's
  frame is 1.5 KB): with the 24.6 KB fp32 accumulator of 64 rows x 96 the bf16-sized buffer and an 8 KB stack overflow the
  core's 64 KB.
* `host/seq_gen.hpp` takes a row pitch and a column offset per operand, so q, k, v can be the three thirds of the engine's
  `[n][2304]` qkv rows in one buffer.
* The build writes the L RTP's address to `build/xclbins/rtp_addresses.txt` (60672 today; it moves with the buffers).

## API (`host/seq_gen.hpp`, namespace `cohere_asr_attn`)

```cpp
call_t c;  c.n = n;  c.rtp_address = 60672;           // from rtp_addresses.txt
c.q = {2304, 0};  c.k = {2304, 768};  c.v = {2304, 1536};   // {row pitch, column offset} in bf16 elements; default {768, 0}
gen_attn_seq(app.seq(), c);                           // once per n
app.create_run(o, q, k, v).start();                   // run arguments: o, q, k, v (may be one buffer three times)
```

* q, o: `padded_rows(n)` = ceil512(n) rows are read / written. Any finite q past `n`; the o rows past `n` are meaningless.
* k, v: ceil128(n) rows are read. Rows at or past `n` get no weight, but must be finite and small (zero): the cores
  multiply block float, where a huge padding v costs the valid rows of its 8-row block their mantissa bits.
* One pass runs 4 heads (a pair of columns per head, 8 cores x 64 query rows each); a call is 2 passes per 512-row round.
  All 32 cores, all 8 shims. Any `n` works (rounds of 512 query rows); the encoder never exceeds 438.

## Numerics

Q K^T and P V are block-float products (each operand converted to bfp16 once: 8 values share an exponent, 7 mantissa bits),
sums in fp32; scores are rounded to bf16; exp2 on the core without a table, fp32 normalisation, round to nearest even.
The reference (`host/host.cpp`) is the engine's host attention, i.e. PyTorch's CPU flash kernel for bf16.

## Test

```bash
make bitstream && make host CXX="g++ -include climits" XRT_ROOT=/usr   # bitstream: see ../README.md
./run.exe --n 438                       # random correlated q / k; --mode 1: q = 0, --mode 2: constant v; --layout 1: one qkv buffer
./run.exe --refs ../refs/fl35/L11       # the encoder's own q, k, v (../tools/dump_refs.py)
```

PASSED means: every head within 6 % relative L2 of the reference, far from the reference computed with the next head's
k / v, nothing unwritten, two runs bit-identical. Ryzen AI 7 PRO 350 (Krackan), median of 20 calls, all 8 heads:

| n | time | rel L2, random | |
|---|---|---|---|
| 1 ... 129 | 310-370 us | 0.4-2.9 % | n = 1, 16, 17, 127, 128, 129 |
| 300 | 455 us | 2.8 % | |
| 438 | 450 us | 2.7 % | host (AVX-512 bf16, 8 threads): about 1 ms |
| 512 | 512 us | 2.7 % | |
| 1500 | 1680 us | 2.7 % | 3 rounds |

On the encoder's own operands (35 s clip `fl35`, 438 tokens) against transformers' attention output: 0.86 % (block 0),
1.17 % (5), 1.57 % (11), 1.43 % (17), 1.15 % (23) relative L2, cosine >= 0.99988; the host attention is at 0.06 %.
