<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->
# moe_combine / moe_combine_mxint8 — prefill MoE weighted sum (one pool round per call)

```
out[t] = start[t] + sum_{k=0..n_t-1} bf16(w_tk * deq(y[row_tk]))   (fp32, table order)
start  = bf16(sw_t * deq(sy[t]))  (mode kShared)   or fp32 acc[t]
out    = bf16 moe_out[t]          (mode kBf16)     or fp32 acc[t] (in place)
```

- **Designs**: `bf16` (package `moe_combine`, `y`/`sy` bf16 `4096 B/row`) and `mxint8` (package `moe_combine_mxint8`, `y`/`sy` MX36 `2304 B/row`, dequantized via identity MX MMAC staged once in `*_init`).
- **Mode-specialized programs**: `<stem>_0..3` selected by `mode & 3` (`kShared = 1`, `kBf16 = 2`). Each program transfers exact 1D `start` and `out` row sizes (`1.00x` DDR bytes, any `L >= 1`) with `rerun = true`.
- **`kSwDev` (`mode = 4`, with `kShared`)**: shim loopback (`MM2S 3 -> S2MM 1`) scatters device `sw[t]` (`bf16 << 16`) into `tab` word `TAB_IDX_SW` before token streaming.
- **Dataflow**: 3 columns x 4 cores (`512` lanes per core). Core 0 steers token `i` expert rows into Shim `MM2S 2` (`2 x 8` BDs) while all 4 cores accumulate token `i - 1`. MemTile `S2MM 4 -> MM2S 4..7` slices each steered `y` row 4x so each core receives only its quarter (`576 B` MX36 or `1024 B` bf16).
- **Build & test**: `make -C moe_combine test DESIGN=mxint8` and `make -C moe_combine test DESIGN=bf16`. Benchmarks and lineage: [NOTES.md](NOTES.md).
