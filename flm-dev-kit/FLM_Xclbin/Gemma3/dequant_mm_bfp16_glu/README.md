<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Gemma3/dequant_mm_bfp16_glu (gemma3:4b block-float GEMM with a GLU pair)

A copy of `Gemma3/dequant_mm_bfp16` (that folder stays as it is) that adds one activation mode: **`rtp_act` 3 = GLU pair**,
which computes the gemma3 MLP product `gelu(x Wg^T) * (x Wu^T)` on the cores, bit for bit what the engine's host computes today
from the up and gate outputs. Modes 0 / 1 / 2 are unchanged, so q, k, v, o and down can run on the same xclbin. Only the
`_M32` and `_M64` builds exist (section "GLU pair" says why). The section "GLU pair" at the end describes the new mode; the text
between here and it is the original folder's, unchanged except where it says so.

An 8-column prefill GEMM for the FLM q4nx **Q4_1** weights: `Y[L, Dout] = act(X[L, Din] @ W[Dout, Din]^T)`, bf16 out, with the
weights read in their packed form (no bf16 copy in DDR) and both operands multiplied as native block float (`bfp16ebs8`).
It builds on the structure of `dequant_mm_Q4_1_512x512x512` (same weight layout, same core pairs, same host call), with
these differences:

| | `dequant_mm_Q4_1_512x512x512` | this kernel |
|---|---|---|
| weight tile for the mmul | bf16, converted to block float inside every multiply | converted **once** by the dequant core, stored as `bfp16ebs8` |
| X (activations) | bf16 rows, re-tiled by DMA descriptors, converted in the multiply loop | `bfp16ebs8` tiles packed by the host in consumption order, every copy is linear |
| n slices per X tile | 1 (X is sent twice per k slice) | 2 (each X tile feeds both 32-wide slices of the core's 64 outputs) |
| multiply loop | 17 bundles per 4 mmuls (Peano) | 5 bundles per 4 mmuls (`AIE_TRY_INITIATION_INTERVAL`) |
| 4096 x 2560 x 10240 (gate GEMM), Peano | 26.3 ms, 8.2 TFLOPS | 14.1 ms, 15.2 TFLOPS |

Measured on a Ryzen AI Max+ 395 (warm: 30 warm-up calls, median of 100). Accuracy against an fp32 reference of the same
quantized weights: cosine 0.99983 (0.999956 against a reference that also truncates X to block float).

## Constraints

* `Din % 512 == 0`, `Dout % 512 == 0`, `L % 512 == 0` (pad the batch; padding rows are computed and ignored).
* Q4_1 weights in the FLM layout: 64-row slabs, each slab 32 x 256 blocks (see `host/weights_desc.hpp`), reordered with `reorder_cpy`.
* The activation (`rtp_act`) is 0 = none, 1 = SiLU, 2 = GELU, applied to the bf16 output tile.
* Built with Peano (`ENABLE_CHESSCC=0`, the default here); the result was measured with llvm-aie `22.0.0.2026090201+a36c62b9`.
  A different compiler version can change the multiply loop's schedule (check with the loop bundle count in the assembly).

## Layouts the host must produce

**X** (one `Din`-wide row block per core row): the matrix is cut into blocks of 128 rows; for each block, `Din / 512` slabs of
128 rows x 512 k follow each other. A slab is 1024 tiles of 8 rows x 8 k, 72 bytes each (8 blocks of `[shared exponent][8 mantissas]`,
one block per row of the tile), ordered

    [k slice of 256 (2)] [16-row group (8)] [k half of 128 (2)] [k tile (16)] [row tile in the group (2)]

so the core eats each 2304-byte packet front to back. `host/host.cpp` has the reference packer (`pack_x_bfp`). The converter
truncates (the core's own conversion does too).

**W**: the FLM q4nx Q4_1 blocks (as for `dequant_mm_Q4_1_512x512x512`). Inside the odd core of a pair the dequantized tiles are stored
`[n slice (2)][n pair (2)][k tile (32)][low n block, high n block]` so one stream pops both tiles of a pair.

**Y**: bf16, row-major `[L, Dout]`.

## Things learned while building it (Peano / AIE2P)

* Block-float vectors (576 bit) can only be read through the core's two load FIFOs (`aie::block_vector_input_buffer_stream`),
  so a loop can pop from at most **two** streams without spilling; that is why X and W are one stream each and why W is stored pair-interleaved.
* `seek()` on a block stream is **relative** to the current position, and resets the FIFO.
* Only five accumulator registers (`dm0`..`dm4`) are usable: a 2 x 4 mmul blocking (8 accumulators) spills and is slower than 2 x 2.
* `aie::mmul<8,8,8,bfp16ebs8,bfp16ebs8>::mac(a, aie::op_transpose(b))` expects B already transposed ([n][k], k fastest).
* The runtime parameters (`K_div_k`, `rtp_act`) sit at core-local addresses that move whenever a core's buffers change; re-read
  them from `build/<MODEL_TYPE>/bitstream/from_iron/dequant_mm.mlir.prj/input_with_addresses.mlir` after every build and
  update `host/seq_gen.hpp`. A stale address shows up as a hang.

## Build and test

    make -j4 bitstream MODEL_TYPE=GEMMA3_4B_M64   # or GEMMA3_4B_M32; Peano; there is no 128-row build here
    make host MODEL_TYPE=GEMMA3_4B_M64
    KT_M=64 KT_XCLBIN=build/GEMMA3_4B_M64/xclbins/dequant_mm.xclbin KT_DIN=2560 KT_DOUT=10240 KT_L=1024 ./run.exe

`KT_DIN`, `KT_DOUT`, `KT_L`, `KT_M`, `KT_ITERS`, `KT_WARMUP` override the shape and the timing loop; `KT_MODE` picks the test
(section "GLU pair").

## gemma3 copy

### What differs from `dequant_mm_Q4_1_bfp16`

* The ping / pong flags of both cores are in `.data` (`__attribute__((section(".data")))`): the Peano loader does not zero
  `.bss`, so a flag left at `true` by an earlier program would start the core on the wrong buffer.
* **Stub build** for the data floor: `make bitstream MODEL_TYPE=<name>_STUB` adds `-DKERNEL_STUB`, which skips the dequant,
  the mmul and the output conversion (`#ifndef KERNEL_STUB` in `kernel/*.cc`); every lock, DMA and loop stays. The output is
  garbage; only the time counts.
* The bitstream rule writes `build/<MODEL_TYPE>/xclbins/rtp_addresses.txt` (the `K_div_k_*` and `rtp_act_*` buffers, for the
  CI RTP lock) and stops if a core program is over 16 KB (AIE2P program memory).
* `makefiles/host.mk`: `HOST_COMMON_DIR` is `../../host_common` (one folder deeper than the original).
* `host/host.cpp` also prints `BIAS mean_err=... mean_abs_err=... ratio=...`: a rounding bias shows as a ratio far from 0
  (noise gives about 0).
* MODEL_TYPE `GEMMA3_4B` only names the build folder; the kernel itself does not depend on the shape.

### Results at gemma3:4b's shapes (2026-11-30)

Peano llvm-aie `22.0.0.2026090201+a36c62b9`, mlir-aie 4143812c, Strix Halo, Performance mode; `run.exe` with `KT_DIN`,
`KT_DOUT`, `KT_L`, 30 warm-up calls, median of 100. Random weights (normal, sigma 0.02, Q4_1-quantized on the CPU) and
activations (normal, sigma 1); the CPU reference covers the first 64 rows, so the accuracy does not depend on L.

| shape (Din x Dout) | L | time | TFLOP/s | stub (floor) | time / stub | cos vs fp32 | mean err / mean abs err |
|---|---|---|---|---|---|---|---|
| q (2560 x 2048) | 512 / 1024 / 4096 | 417 / 728 / 2617 us | 12.9 / 14.7 / 16.4 | 282 / 473 / 1606 us | 1.48-1.63 | 0.999881 | 0.092 |
| k, v (2560 x 1024) | 512 / 1024 / 4096 | 267 / 417 / 1375 us | 10.1 / 12.9 / 15.6 | 182 / 277 / 832 us | 1.47-1.65 | 0.999892 | 0.069 |
| q k v in one (2560 x 4096) | 512 / 1024 / 4096 | 733 / 1358 / 5147 us | 14.6 / 15.8 / 16.7 | 472 / 859 / 3160 us | 1.55-1.63 | 0.999865 | 0.081 |
| o (2048 x 2560) | 512 / 1024 / 4096 | 426 / 741 / 2671 us | 12.6 / 14.5 / 16.1 | 278 / 473 / 1580 us | 1.53-1.69 | 0.999878 | 0.103 |
| up, gate (2560 x 10240) | 512 / 1024 / 4096 | 1687 / 3259 / 13149 us | 15.9 / 16.5 / 16.3 | 1059 / 2025 / 8133 us | 1.59-1.62 | 0.999830 | 0.096 |
| down (10240 x 2560) | 512 / 1024 / 4096 | 1565 / 3039 / 12237 us | 17.2 / 17.7 / 17.5 | 1000 / 1904 / 7257 us | 1.56-1.69 | 0.999869 | 0.324 |

* One layer (q k v in one, o, up, gate, down) is 6.10 / 11.66 / 46.35 ms at 512 / 1024 / 4096 rows, so 34 layers take
  ~207 / ~396 / ~1576 ms. Today's prefill spends 343 / 883 / 3078 ms on dequant + mm for 256 / 1024 / 4096 rows.
* The real build takes 1.5-1.7x its stub: the math, not the data, sets the time.
* **Bias** (this table is with the original rounding): mean(err) / mean(|err|) is 0.07-0.10, and 0.32 for down (k = 10240):
  the error is one-sided and grows with k. Fixed by the rounding below.
* Core programs: 3952-3984 bytes (stub 2736) of 16 KB. RTP addresses: `K_div_k` 53760 (even rows) / 61952 (odd rows),
  `rtp_act` 53824 / 62016, the same as the original's `seq_gen.hpp`.

### Kernel contract (plan section 3)

| # | item | state |
|---|---|---|
| 1 | Peano, program <= 16 KB, conv_even | yes; 3984 bytes max; conv_even (section "Rounding") |
| 2 | own folder, standalone test vs CPU, stub build | yes (`run.exe`, `MODEL_TYPE=<name>_STUB`) |
| 3 | `--aie-generate-txn` + `make_package.py` | not yet: only needed by the switch workflow (plan Phase 4) |
| 4 | at most 5 buffer arguments, same order each call | 3: Y, X, W (W at an offset inside the layer buffer) |
| 5 | runs on today's engine path first | yes: the gemma3 engine's prefill (FLM_DLL `gemma_npu` README, "Prefill on the block-float kernel (P2)") |
| 6 | no reliance on zeroed `.bss` or data left in the tile | flags in `.data`; `y_acc` zeroed at each call; `w_buffer` written before read |
| 7 | locks acquire >= n only, no cross-column chain | yes; the pair's shared locks are in one column (`_down_lock_*` = the tile below) |
| 8 | every runtime sequence waits for every shim task it starts | every Y task issues a token and every token is waited (8 a pass); the X and W reads issue none, so none is left with the shim, and they finish before the last Y (the cores consume them first) |
| 9 | RTP addresses in `rtp_addresses.txt` | yes (new rule above); the lock gets the stanza when a model uses the kernel |

### Rounding: round half to even (2026-11-30)

Both cores now start with `aie::set_rounding(aie::rounding_mode::conv_even)`. The core's default is floor, and four conversions
follow the mode: the dequantized weight (fp32 accumulator -> bf16), the bf16 -> bfp16 weight tiles, the fp32 -> bf16 output and
the bf16 math of GELU. The test's X packer (`bfp16_block8` in `host/host.cpp`) rounds half to even too: a mantissa step is
2^(e - 133) for the block's largest exponent e, and when the largest value rounds up to 128 the block takes the next
exponent and is rounded again. **The engine's X packer must do the same** (the original's floor packer gives the same bias).

Same test as above (same random data), floor vs round half to even:

| shape (Din x Dout) | time 512 / 1024 / 4096 rows | cos vs fp32 | mean err / mean abs err | cos vs fp32 on the bfp16 grid (RNE) |
|---|---|---|---|---|
| q (2560 x 2048) | 418 / 724 / 2624 us (was 417 / 728 / 2617) | 0.999881 -> 0.999939 | 0.092 -> -0.001 | 0.999979 |
| k, v (2560 x 1024) | 277 / 409 / 1353 us (was 267 / 417 / 1375) | 0.999892 -> 0.999949 | 0.069 -> 0.001 | 0.999985 |
| q k v in one (2560 x 4096) | 732 / 1357 / 5169 us (was 733 / 1358 / 5147) | 0.999865 -> 0.999927 | 0.081 -> 0.001 | 0.999973 |
| o (2048 x 2560) | 417 / 754 / 2669 us (was 426 / 741 / 2671) | 0.999878 -> 0.999937 | 0.103 -> -0.011 | 0.999976 |
| up, gate (2560 x 10240) | 1666 / 3283 / 13281 us (was 1687 / 3259 / 13149) | 0.999830 -> 0.999897 | 0.096 -> -0.000 | 0.999949 |
| down (10240 x 2560) | 1556 / 3032 / 12370 us (was 1565 / 3039 / 12237) | 0.999869 -> 0.999934 | 0.324 -> 0.011 | 0.999975 |

The bias is gone (ratio near 0 on every shape), the error against fp32 about halves (1 - cos 1.2e-4 -> 0.6e-4 for q),
and the time does not change (one register write per call). Program size unchanged (3952 / 3984 bytes).

### 256-row passes: the `_M64` build (2026-11-30)

The original needs `L % 512 == 0`, so a prompt of up to 256 tokens (the engine pads to 256) pays for 512 rows. A build
whose `MODEL_TYPE` contains `_M64` gives each core row 64 batch rows instead of 128 (`-DNPU_M_TILE_ROWS=64` for the cores,
`m = 64` in `iron/`): a pass is 256 rows x 512 outputs and the host pads to 256. What changes with m: the cores' y
accumulator and their row loop (`NPU_M_TILE`), the memtile x buffer (m rows x 512 k) and its two halves, the memtile y
buffers (they already used m), and on the host the X packing (blocks of m rows, `m / 16` row groups per slab) and the
sequence (`gen_dequant_mm_512(..., desired_m)`). Everything else is the same code; the 128-row build's MLIR is
byte-identical to before. `make bitstream MODEL_TYPE=GEMMA3_4B_M64` (and `GEMMA3_4B_M64_STUB`); test with `KT_M=64`.

The smaller y accumulator moves the RTP buffers: `K_div_k` 40192 (even rows) / 45568 (odd rows), `rtp_act` 55296 / 45632
(the 128-row build: 53760 / 61952 and 53824 / 62016). `host/seq_gen.hpp` picks them by `desired_m`. Programs 3952 / 3984
bytes (stub 1872).

Same test as above (round half to even, same data), time in us:

| shape (Din x Dout) | 64-row build at 256 / 512 / 1024 rows | its stub at 256 rows | 128-row build at 512 / 1024 rows |
|---|---|---|---|
| q (2560 x 2048) | 301 / 464 / 854 | 217 | 414 / 724 |
| k, v (2560 x 1024) | 210 / 281 / 469 | 197 | 257 / 409 |
| q k v in one (2560 x 4096) | 460 / 842 / 1897 | 332 | 727 / 1357 |
| o (2048 x 2560) | 278 / 464 / 866 | 207 | 425 / 754 |
| up, gate (2560 x 10240) | 1035 / 1975 / 4152 | 685 | 1672 / 3283 |
| down (10240 x 2560) | 991 / 1867 / 4007 | 663 | 1556 / 3032 |

Accuracy is the same as the 128-row build (cos 0.99990-0.99995 vs fp32, bias ratio <= 0.011). One layer (q k v in one, o,
up, gate, down) at 256 rows: 3.80 ms with this build vs 6.05 ms for the 128-row build at 512 rows, so ~76 ms less per
prompt of up to 256 tokens. From 512 rows on, the 128-row build is faster (more rows share each dequantized weight tile);
at 768 rows the 64-row build is still a little ahead (~10.7 vs ~11.7 ms a layer, estimated from the 512-row numbers).

### 128-row passes: the `_M32` build

`MODEL_TYPE` containing `_M32` gives each core row 32 batch rows (`-DNPU_M_TILE_ROWS=32`, `m = 32` in `iron/`): a pass is 128
rows, two 16-row groups per core. Same code as the `_M64` build otherwise; the 128- and 64-row builds' MLIR does not change.
RTP addresses: `K_div_k` 51456 (even rows) / 37376 (odd rows), `rtp_act` 14592 / 37440 (`rtp_addresses_for` in
`host/seq_gen.hpp`). `make bitstream MODEL_TYPE=GEMMA3_4B_M32` (and `GEMMA3_4B_M32_STUB`); test with `KT_M=32`.

Rows are independent, so a row's output does not depend on the build: `KT_DUMP=<file>` writes the `KT_L` valid output rows
(raw bf16), and the `_M32` and `_M64` builds at `KT_L=128` give the same bytes.

### Test reference: round half to even (2026-11-30)

`host/cpu_q4_1.hpp` built the reference weights with the floor rounding the dequant core used to have. Since the cores run
with conv_even it rounds the dequantized weight (d q + m) half to even to bf16 as well. Re-run of the whole table with that
reference (time in us; the cos and bias do not depend on L):

| shape (Din x Dout) | 128-row build at 512 / 1024 / 4096 rows | 64-row build at 256 / 512 / 1024 rows | cos vs fp32 | mean err / mean abs err |
|---|---|---|---|---|
| q (2560 x 2048) | 409 / 733 / 2614 | 272 / 461 / 835 | 0.999942 | 0.0017 |
| k, v (2560 x 1024) | 250 / 418 / 2164 | 177 / 276 / 459 | 0.999954 | 0.0008 |
| q k v in one (2560 x 4096) | 732 / 1372 / 5149 | 460 / 834 / 1597 | 0.999932 | 0.0025 |
| o (2048 x 2560) | 422 / 747 / 2751 | 273 / 467 / 849 | 0.999940 | -0.0026 |
| up, gate (2560 x 10240) | 1682 / 3311 / 13127 | 1020 / 1972 / 3917 | 0.999901 | 0.0011 |
| down (10240 x 2560) | 1577 / 3020 / 12227 | 967 / 1863 / 3676 | 0.999938 | 0.0046 |

Against the reference that also puts x and the weights on the bfp16 grid (round half to even, `bfp16_rne_k`) every shape
scores cos 1.000000: the host packer's model of the block format and the cores' conversions agree. (k, v at 4096 rows took
2164 us in this run against 1353 us before, a one-off; every other number repeats within ~3%.)

## GLU pair

### What `rtp_act` 3 does

One kernel call consumes **two passes** of a column: pass A gets the up and gate weight blocks of the column's channels
`512 j + 64 c + [0, 32)`, pass B those of `[32, 64)`. In each pass the core's two n slices (normally the 64 output channels)
hold up (slot 0) and gate (slot 1) of the same 32 channels, so after the k loop `y_acc` holds, per 8-row tile,
`[up (4 n tiles) | gate (4 n tiles)]`.

* After pass A's k loop the core reads `rtp_act` (where it always reads it). With 3 it computes the pass A product of every
  8-row tile into `glu_a` (m x 32 bf16, its own buffer), runs the k loop again for pass B, and then sends the usual y chunks:
  chunk t = `[pass A product tile t | pass B product tile t]`, i.e. exactly the 64 channels `512 j + 64 c + [0, 64)` a plain
  up pass would send. The memtile and shim y path is the plain one, and Y is the bf16 product `[L, I]`, row-major.
* Why one call and not "act 3 = pass A, act 4 = pass B": pass A sends no Y, so a control sequence has nothing to wait on before
  it could switch the RTP from 3 to 4, and the core might read it too early. With both passes in one call the RTP is written
  once, before any data, and the core keeps nothing from one call to the next.
* Why the product has to be kept on the core (and not sent as half chunks): the memtile joins its four cores' y blocks one
  after the other (a lock chain), and X is one broadcast to all eight columns. A core that sent pass A's half would block once
  its two y buffers are full, stop taking pass B's X, and so stop the column the memtile waits for.

### Epilogue (`glu_tile`), the same arithmetic as today's host path

* up = `y_acc` -> bf16 (`to_vector`, as `passThrough_aie`), gate = `y_acc` -> bf16 -> `getGeluBf16_nonLUT` (as `gelu_aie`,
  64 values at a time; the GELU is elementwise). These are the bits today's up (act 0) and gate (act 2) outputs have.
* product = `aie::mul(gate, up)` into `accfloat`, then `to_vector<bf16>` with `conv_even`: a bf16 x bf16 product is exact in
  fp32, so this is the host's `fp32(gelu) * fp32(up)` rounded half to even.
* The core's multiply returns +0 where IEEE gives -0 (a zero times a negative). The epilogue ORs the sign bit
  `sign(up) xor sign(gate)` into every product: zeros get the IEEE sign, and every other product has that sign already.
  (The bfp16 packer maps both zeros to the same bytes, but the product buffer is now bit-identical too.)
* A product below 2^-126 may flush to zero on the core; none occurred on real gemma3 layers.

### Weights: read in place

The engine stores up and gate interleaved by 512-row bands (`[up 0][gate 0][up 1] ...`, `band_bytes(2560)` = 819,200 B
each), each band as 64-row groups of `[k block (Din / 256)][32-row half (2)]` blocks of 5,120 B. A GLU pass reads, per column,
`[k block, stride 10,240 B][up / gate, stride 819,200 B][4 x 1,280 B]` from the half's first block (shim BD with an iteration
dimension). The 5,120 B block is split into 4 x 1,280 B because a dimension holds at most 1,023 words. The order matches what
the memtile and the core expect: per 512-k tile, `[k slice (2)][slot (2)]`. No repacked weight copy.

### Control sequence (`gen_glu_512` in `host/seq_gen.hpp`)

RTPs once (`K_div_k`, act 3). Then per row pass and 512-channel band (one pair): pass A (W and X reads) -> wait for the
previous pair's 8 Y tokens -> pass B (W, X reads and the 8 Y writes). Each pass uses BD set `pass number % 4` (ids
`4 s + {0 y, 1 x, 2 w}`): a set is written again two passes later, after its pair's Y was waited, so no BD is rewritten while
in use, and no shim channel has more than two tasks queued (as in the plain sequence). Waiting for the previous pair's Y
between A and B costs nothing: the cores are busy with pass A by then, and pass B's reads are queued long before they need them.

### No 128-row build

The saved product is m x 32 bf16: 2 KB (`_M32`), 4 KB (`_M64`), 8 KB at m = 128. In the 128-row build the odd core's tile
has 3,456 B free (32 KB `y_acc`, 18 KB `w_buffer`) and the pair 15,104 B, so the 128-row build has no room for it.
`kernel/common.hpp` and `iron/dequant_mm_aie.py` stop a build without `_M32` / `_M64`. Prompts above 768 padded rows stay on
`Gemma3/dequant_mm_bfp16`'s 128-row build.

### Builds

The `glu_a` buffers move the RTP buffers (`build/<MODEL_TYPE>/xclbins/rtp_addresses.txt`, also in `host/seq_gen.hpp`):

| build | `K_div_k` even / odd rows | `rtp_act` even / odd rows | core programs |
|---|---|---|---|
| `GEMMA3_4B_M32` | 14592 / 39424 | 23552 / 39488 | 5408 / 5424 bytes |
| `GEMMA3_4B_M64` | 56576 / 49664 | 9216 / 49728 | 5424 / 5456 bytes |

### Tests (`host/host.cpp`)

* `KT_MODE=glu`: up (act 0) and gate (act 2) as two plain runs, then the GLU pair run, on the engine's interleaved layout and
  the same xclbin; every product must equal `bf16_rne(fp32(gate) * fp32(up))` bit for bit (prints PASSED / FAILED and the
  first mismatches). Real data: `KT_UP_FILE`, `KT_GATE_FILE` (raw q4nx Q4_1 blobs of one layer), `KT_X_FILE` (bf16 rows of the
  MLP input); random otherwise. `KT_DUMP_DIR` writes up, gate and the product.
* `KT_MODE=plain`: one projection (`KT_ACT`, `KT_W_FILE`, `KT_X_FILE`) dumped to `KT_DUMP`. With `KT_XCLBIN` and
  `KT_RTP=ct_even,act_even,ct_odd,act_odd` it runs another build (e.g. `Gemma3/dequant_mm_bfp16`'s) through the same sequence,
  so the two dumps can be compared byte for byte (modes 0 / 1 / 2 must not change).
* No `KT_MODE`: the original random-data accuracy and timing test.
