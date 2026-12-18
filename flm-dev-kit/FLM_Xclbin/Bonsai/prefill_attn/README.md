<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# prefill_attn (Bonsai-8B prefill attention)

Causal prefill attention for 32 q heads / 8 kv heads of 128 (GQA 4:1), native bfp16. Copied from
`../../MiniCPM_V_Q80/gated_attention_prefill_chunked` (that one has no gate in the kernel either) and ported to head dim
128. RoPE and q / k norm stay on the host.

* 32 cores. One pass per kv head: its 4 q heads go to the 4 column pairs (256 query rows per round, 32 per core), its K
  and V^T blocks (128 keys) are broadcast to every core from mem tile 3.
* The host packs q, K and V^T as bfp16 tiles, round to nearest even (`host/pack.hpp`). q is packed from
  `q * log2(e) / sqrt(128)` in fp32, so the kernel's scores are already in base-2 units.
* Kernel: lazy running max (moves only when a block max passes it by 7.875), softmax `2^(s - m)` with `x = s - m` in
  fp32 and a degree-3 polynomial exp2 (`exp2_bf16` in `kernel/attn_kernel.h`), P converted to bfp16 once per block,
  rescale of y / l only when a row's max moved, y and l in fp32. Output bf16 `[rows][32 * 128]`.
* `iron/attn_tile.py`: the K / V mem tile keeps separate locks for the K half and the V half of each buffer.
* Query rows: a multiple of 256 per call; any start row `-B` (keys before it are read from the same K / V buffers).
* `--kv-layout decode`: K / V are read straight from the decode cache's bfp16 copy (`FLM_DLL/detail/bonsai_npu`: two
  columns of 4 kv heads, `[16-key chunk][head][2304 B]`) with strided shim BDs (`gen_mha_engine_seq(..., decode_kv)`);
  same output as the kernel's own layout. That copy must be packed round-to-nearest-even (`pack_kv_decode`).

## Build / test

```shell
make bitstream                 # build/bonsai/xclbins/attn.xclbin
make bitstream EXP2=native     # build/bonsai_exp2native: native exp2 instead of the polynomial
make host                      # run.exe
./run.exe -L 2048 -B 0 -x build/bonsai/xclbins/attn.xclbin
```

`run.exe` checks rows against an fp64 CPU reference (all heads): `--qk-w` makes the softmax sharper, `--round floor`
packs like the old truncating packers, `--hash-reps N` repeats the call and counts distinct outputs, `--rtp-mlir
<build>/bitstream/from_iron/*.prj/input_with_addresses.mlir` takes the RTP addresses of that build. Timing probes:
`make bitstream MODEL_TYPE=<name> EXTRA_KERNEL_ARGS=-DABL_NO_QK` (also `ABL_NO_PV`, `ABL_NO_SOFTMAX`, `ABL_NO_MASKMAX`,
`ABL_DMA_ONLY`) skip that part of the math (wrong output, time only). The core stack is
6 KB (the polynomial exp2 needs more than 3 KB). After a rebuild, check the RTP addresses in `host/seq_gen.hpp`.
