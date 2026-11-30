<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Gemma3/dequant_mm_bfp16 (gemma3:4b copy of dequant_mm_Q4_1_bfp16)

The gemma3:4b prefill's own copy of `FLM_Xclbin/dequant_mm_Q4_1_bfp16` (the gemma4e kernel; that folder stays as it is). The
section "gemma3 copy" at the end lists what differs from the original and the results at gemma3's shapes; everything above it
is the original's text.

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

    make -j4 bitstream MODEL_TYPE=<name>          # Peano, ~90 s
    make host MODEL_TYPE=<name> && mkdir -p build/xclbins && cp build/<name>/xclbins/dequant_mm.xclbin build/xclbins/
    KT_DIN=2560 KT_DOUT=10240 KT_L=4096 ./run.exe  # prints the median call time and the accuracy

`KT_DIN`, `KT_DOUT`, `KT_L`, `KT_ITERS`, `KT_WARMUP` override the shape and the timing loop.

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
* **Bias**: mean(err) / mean(|err|) is 0.07-0.10, and 0.32 for down (k = 10240): the error is one-sided and grows with k.
  Neither the core nor the host packer sets round-to-nearest-even (the bfp16 conversions and the fp32 -> bf16 output use the
  core's default rounding; `pack_x_bfp` truncates). In a chain of 34 layers such a bias adds up (see the plan's accuracy
  rule 1), so the next step changes the rounding.
* Core programs: 3952-3984 bytes (stub 2736) of 16 KB. RTP addresses: `K_div_k` 53760 (even rows) / 61952 (odd rows),
  `rtp_act` 53824 / 62016, the same as the original's `seq_gen.hpp`.

### Kernel contract (plan section 3)

| # | item | state |
|---|---|---|
| 1 | Peano, program <= 16 KB, conv_even | Peano yes; 3984 bytes max; **rounding not conv_even yet** |
| 2 | own folder, standalone test vs CPU, stub build | yes (`run.exe`, `MODEL_TYPE=<name>_STUB`) |
| 3 | `--aie-generate-txn` + `make_package.py` | not yet: only needed by the switch workflow (plan Phase 4) |
| 4 | at most 5 buffer arguments, same order each call | 3: Y, X, W (W at an offset inside the layer buffer) |
| 5 | runs on today's engine path first | to do (engine step) |
| 6 | no reliance on zeroed `.bss` or data left in the tile | flags in `.data`; `y_acc` zeroed at each call; `w_buffer` written before read |
| 7 | locks acquire >= n only, no cross-column chain | yes; the pair's shared locks are in one column (`_down_lock_*` = the tile below) |
| 8 | every runtime sequence waits for every shim task it starts | the host sequence (`seq_gen.hpp`, gemma4e's `generate_sequence`) waits on the Y channels only; the engine step adds the waits on the X and W channels |
| 9 | RTP addresses in `rtp_addresses.txt` | yes (new rule above); the lock gets the stanza when a model uses the kernel |
