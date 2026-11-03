# mvm — Q4_K matrix-vector product on 12 cores

`iron/mvm_design.py` has the floorplan and the mem tile channel rules. It
writes `gen/<program>_params.hpp`, which the kernel (`kernel/mvm_core.hpp`)
and the host use. `config.toml` has the sizes (D, K_MAX, EPS).

Programs: `mvm`, and `mvm_glu` (`iron/mvm_glu_design.py`, knob GLU). In
mvm_glu, each 64-row panel of W is [32 gate | 32 up] rows and its y is the
32 values h = bf16(bf16(silu(gate)) up) (dqmm's glu_tile arithmetic). The
Qwen3.5-4B engine uses it for the MLP's gate | up:
`mvm::norm_metadata(D, h, r, norm_w, xh, {{gate_up, mlp_h, 2 * 9216}}, true)`.

## Norm mode (`mvm::sequence_norm`, added 2026-10-29 by the rms agent)

```cpp
mvm::sequence_norm(rt, 2048, h, r, norm_w, xh_out, segs);
```

The rms_add app with L = 1 folded into the projection after it: h'
= h + r, x = rmsnorm(h') norm_w, `xh_out` = `[x | h']` (2 x 2048 bf16, as rms
writes it), then every segment against x. One call instead of two.

- The x slot (core L1 and mem tile) is X_WORDS = max(3 D / 2, K_MAX / 2)
  words, and the host fills it whole. Norm mode sends h, r, w (MM2S 0 BDs
  0..2), then the first X_WORDS - 3 D / 2 words of h if the slot is larger
  (BD 3). Plain mode sends x `reps` times (one BD), then its first `rest`
  words (one more BD). So K of a call is any multiple of 256 up to K_MAX.
  W starts after the x BDs: at most 6 - (x BDs) segments, and at most 5.
- rtp[RTP_IDX_NORM] = 1; every core makes x in place (`add_norm` in
  `mvm_core.hpp`, the rms_add kernel's code: x and h' bit-identical to the rms_add app).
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

## Qwen3.5-4B config (2026-11-02)

`FLM_DLL/detail/aie_next/qwen3_5vl_npu/config/mvm.toml`: D = 2560, K_MAX =
9216, so X_WORDS = 4608 (18 KiB in core bank 3). Norm mode sends h, r, w, then
768 words of h. us/call, best of 10 runlists of 16 (one run):

| call | us |
|---|---:|
| 2560 x 9216 (MLP down) | 257-269 |
| 2560 x 4096 (out_proj) | 125 |
| 9216 x 2560 | 120 |
| norm, 8192 + 4096 at K 2560 | 155.5 |
| norm mvm_glu, 2 x 9216 (gate \| up) | 224 |
| norm, 248320 (lm_head) | 2839 |

M = 2560 gives only 10 rounds for 3 columns (4 / 3 / 3), so the K = 9216 call
gets ~53 GB/s.
