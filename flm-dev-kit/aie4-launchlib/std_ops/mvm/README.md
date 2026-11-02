# mvm — Q4_K matrix-vector product on 12 cores

`iron/mvm_design.py` has the floorplan and the mem tile channel rules. It
writes `gen/mvm_params.hpp`, which the kernel and the host use. `config.toml`
has the sizes (D, K_MAX, EPS).

## Norm mode (`mvm::sequence_norm`, added 2026-10-29 by the rms agent)

```cpp
mvm::sequence_norm(rt, 2048, h, r, norm_w, xh_out, segs);
```

The rms_add app with L = 1 folded into the projection after it: h'
= h + r, x = rmsnorm(h') norm_w, `xh_out` = `[x | h']` (2 x 2048 bf16, as rms
writes it), then every segment against x. One call instead of two.

- The x slot (core L1 and mem tile) is 3 x 1024 words: norm mode sends h, r,
  w there (MM2S 0 BDs 0..2, W from BD 3: at most 3 segments); plain mode sends
  x repeated (K = 4096: x, then its first third again, BDs 0..1: at most 4
  segments; K <= 2048: at most 5).
- rtp[RTP_IDX_NORM] = 1; every core makes x in place (`add_norm` in
  `mvm.cc`, the rms_add kernel's code: x and h' bit-identical to the rms_add app).
- Core 0_0 sends `[x | h']` once, ahead of its y: mem 0 S2MM y_in(0) ->
  `mv_mt_xh` -> MM2S 9 -> shim 0 S2MM 1 (BD 27). MM2S 9 waits for its lock at
  2: the core's write and the sequence's `lock_release`. Plain mode leaves it
  in the mem tile: sent, it would sit in the shim S2MM 1 path, which no launch
  resets (warm kernels keep equal switch settings), and lead the next norm
  call's output (seen: a plain call then a norm call gave a shifted `[x | h']`).

`test/test_mvm_norm.cpp` (`make run_mvm_norm ARGS="--segs 8192,4096"`): against
rms_add + mvm (bit-identical `[x | h']` and y) and cpux; after one call, 16 norm
calls, and plain / norm calls in turn. us per norm + projection (best of 10
runlists of 16), 2026-10-29:

| segments (K = 2048) | sequence_norm | rms_add + mvm | saved |
|---|---:|---:|---:|
| 256 | 19.8-20.3 | 33.4-34.0 | 13.6 |
| 2048, 256, 512 | 50.3-52.9 | 60.3-64.7 | 10-12 |
| 9216 (attn qkv) | 103.2-106.4 | 116.1-117.5 | 11-13 |
| 8192, 4096 (lin qkv + z) | 132.0-133.3 | 146.0-147.7 | 13-15 |
| 248320 (lm_head) | 2463 | 2410 | noise (DDR-bound) |
