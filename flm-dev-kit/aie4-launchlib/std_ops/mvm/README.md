# mvm — Q4_K matrix-vector product on 12 cores

`iron/mvm_design.py` has the floorplan and the mem tile channel rules. It
writes `gen/<program>_params.hpp`, which the kernel (`kernel/mvm_core.hpp`)
and the host use. `config.toml` has the sizes (D, X_K, EPS).
The design uses only the raw IRON APIs: each buffer, lock (explicit id),
flow and DMA BD chain is written out (`chain()` = one channel's BD ring).

`make trace`: the design gets `--trace-size`, adds the trace units and a
runtime sequence for one plain call of `TRACE_M` x `TRACE_K` rows (8192 x `X_K`).
`host/trace_mvm.cpp` runs it once and checks y; `trace.toml` sets the trace
buffer (argument 3, after x, w, y). Without `--trace-size` the MLIR has no
trace and an empty sequence (the host builds the real one, `host/mvm_seq.hpp`).
The kernel marks each call with `event0()` / `event1()` (noinline wrappers).

Programs: `mvm`, and `mvm_glu` (`iron/mvm_glu_design.py`, knob GLU). In
mvm_glu, each 64-row panel of W is [32 gate | 32 up] rows and its y is the
32 values h = bf16(bf16(act(gate)) up) (dqmm's glu_tile arithmetic; act: silu by default in the dense MLP, see `ACT` below). It is the
GLU variant for the dense MLP's gate | up of other models (the Qwen3.6 engine does not call it):
`mvm::norm_metadata(D, h, r, norm_w, xh, {{gate_up, mlp_h, 2 * 9216}}, true)`.

## Launch sequence and numbers (2026-11-11)

A launch of a column: 4 register writes (one packed RTP word a core: chunks of a panel, panels of the core, act, norm,
xh), the x BDs, then for each round 4 W BDs (no token) and one y BD (with a token; the y token of round g - 2
frees the BD ids of round g). A core starts when x is there (the core body takes the x lock, then calls the kernel, which reads the RTP word).
A column with no round gets no write and no BD.
`make trace` and its analysis work (the x lock is in the core body since 2026-11-12).
2026-11-12 (interleaved A/B, 100 reruns, bit-exact): the x lock in the core body costs nothing; the y BD after the
W BDs of its round gives 256 x 2048 10.8 -> 10.4 us, 2048 x 2048 29.8 -> 29.0, 2048 x 4096 49.3 -> 48.7,
8192 x 2048 89.9 -> 88.1, 24576 x 2048 244.1 -> 242.4, norm 8192 + 4096 128.4 -> 127.8 (NOTES.md has the rounds).
At 256 x 2048 the rest is the core: one panel = 8 chunks x about 545 cycles (4.4 us), not the launch.
Sizes: all in `config.toml` (D, X_K; K of a call a multiple of 256 up to X_K, M a multiple of 256, any number
of segments). There is one kernel variant (it is general); no size is hard-wired.
The programs and `mvm_seq.hpp` / `*_params.hpp` must be from the same build (the RTP layout changed on 2026-11-11 and on 2026-11-12 night).
Activation: the 2-bit RTP field `ACT` (`RTP_ACT_OFFSET`): `ACT_NONE` 0, `ACT_GELU` 1 (tanh form), `ACT_SILU` 2 (the codes of `mm`; one file defines them: `common/act_codes.py`; `python3 common/check_act_codes.py` checks the generated headers). It is one value for a call
(all segments). `mvm`: y = act(y). `mvm_glu`: h = act(gate) x up. Host: the `act` argument; tests: `--act N`.

measured (HW, 2026-11-11, rerun, 100 calls, 5 interleaved rounds in one session, machine load 6-10), us a call:

| shape M x K | 2026-11-09 sequence | now | floor (launch + bytes / 137 GB/s) |
|---|---:|---:|---:|
| 256 x 2048 | 14.7 | 10.8 | 7.5 - 8.4 |
| 2048 x 2048 | 31.8 | 30.3 | 24.7 |
| 2048 x 4096 | 51.5 | 50.4 | 42.4 |
| norm 9216 x 2048 | 102.8 | 99.1 | 86.6 |
| norm 8192 + 4096 x 2048 | 133.1 | 130.6 | 113.2 |
| 248320 x 2048 (lm_head, 20 calls, 4 rounds) | 2389 | 2251 | 2153 |

Outputs are bit-exact (FNV hash of y, printed by the tests, equal in all builds). The numbers move with the machine
load (7 agents shared the machine): only the difference inside a session counts.

## Norm mode (`mvm::sequence_norm`, added 2026-10-29 by the rms agent)

```cpp
mvm::sequence_norm(seq, 2048, h, r, norm_w, xh_out, segs); // or mvm::norm_metadata(...) as an app
```

The rms_add app with L = 1 folded into the projection after it: h'
= h + r, x = rmsnorm(h') norm_w, `xh_out` = `[x | h']` (2 x 2048 bf16, as rms
writes it), then every segment against x. One call instead of two.

- The x slot (core L1) is X_LEN = 3 D bf16 (X_K <= 3 D), and
  the host fills it whole. Norm mode sends h, r, w (MM2S 0 BDs 0..2), then
  X_LEN - 3 D bf16 of padding (the first ones of h) if the slot is larger
  (BD 3). Plain mode sends x `reps` = X_LEN / K times (one BD), then
  `pad_len` = X_LEN % K bf16 of padding (the first ones of x, one more BD).
  The core does not read the padding. The sequence gives `Dtype::bf16` and element counts;
  `shim_copy`/`shim_linear` convert to words. So K of a call is any multiple of 256 up to X_K.
  `sequence` does not check the number of segments (it reuses the shim BDs round by round); NOTES.md says at most 5
  (more than 5 were not run).
- The norm bit of the RTP word (`RTP_NORM_OFFSET`) is 1; every core makes x in place (`add_norm` in
  `mvm_core.hpp`, the rms_add kernel's code: x and h' bit-identical to the rms_add app).
- Core 0_0 sends `[x | h']` once, at the end of its launch, with `put_ms` on its core stream
  (packet `PKT_XH`) straight to shim 0 S2MM `SHIM_XH` (shim BD `SHIM_BD_XH`). Plain mode sends nothing
  on it (the core has no xh bit).

`host/test_mvm_norm.cpp` (`make test ARGS="--segs 8192,4096"`): against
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

## Qwen3.5-4B config (2026-11-02, history: that engine is not in this tree)

D = 2560, X_K = 9216, so X_LEN was 9216 bf16 (18 KiB in core bank 3; X_LEN is 3 D now). Norm mode sent h, r, w,
then 1536 bf16 of h. us/call, best of 10 runlists of 16 (one run):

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
