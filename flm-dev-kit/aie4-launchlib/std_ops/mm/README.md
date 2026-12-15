<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# mm: y = act(x W^T + b) with bf16 W, on 12 cores, run-time shapes

`mm` is the matrix multiply of the AIE4 op library for bf16 weights. One op serves the LLM projections (qkv, z, out, router,
down, GLU) and the vision tower (patch, qkv, proj, fc1, fc2, merger). L, K, N, the bias and the activation are numbers of each
call. On 2026-11-13 it replaced 26 static programs (removed in 01b1d046a; git history: `01b1d046a^`, `qwen3_6_moe_launch/deprecated/mm_static/`). Design, numbers, open items: [NOTES.md](NOTES.md).

| item | value |
|---|---|
| computes | y[L x N] = act(x[L x K] W^T + b); x, W, b, y bf16 |
| cores | 12 (3 columns x 4); one uC a column; `rerun` works |
| L | any L >= 1; no limit. The last segment repeats its rows, y gets exactly L rows |
| K | any even K. Up to `X_K` of the config (4608 by default) a resident image serves it; `plan()` takes a split of `mm` only if it holds K. A K above every resident image goes to `mm_k` / `mm_glu_k` (streamed K) without a force. An image that cannot hold `X_K` stops the build. The host pads K to `K_PAD` (128) with zeros |
| N | rounded up to 64 (`N_PAD`); at least 256 (one y group of 4 panels) |
| bias | a step of the K loop; a number of the call |
| activation | none or GELU (the GLU image also silu) |
| images | 6 (2026-11-16): resident `mm_t8 mm_h6 mm mm_glu` (`mm` has the splits s, m, b) and streamed-K `mm_k mm_glu_k`. `mm::plan` picks one (the least modelled time among the resident images that hold K; streamed K when K is above all of them) |
| program memory | 13956 B of 16128 B (`mm_t8 mm_h6 mm mm_k`), 10180 B (`mm_glu`, `mm_glu_k`) |

## API (`host/mm_seq.hpp`, namespace `mm`)

```cpp
enum class Act : int { none = 0, gelu = 1, silu = 2 };    // values from the params header (common/act_codes.py); silu: only with glu

// an app op: image mm/<plan(...).img->name>
struct metadata : npu_utils::npu_metadata {
  metadata(int k, int L, int N, Act act, Bind x, Bind wb, Bind y, int x_stride = 0, int y_stride = 0, bool bias = false,
           int force = -1, int force_group = 0, int force_wbufs = 0, bool glu = false);   // the last three + force: for tests
};
struct glu_metadata : metadata { glu_metadata(int k, int L, int N, Bind x, Bind wb, Bind y, Act act = Act::silu, int x_stride = 0, int y_stride = 0, bool bias = false); };
Plan plan(int k, int L, int N, Act act = Act::none, bool bias = false, int force = -1, int force_group = 0, int force_wbufs = 0, bool glu = false,
          int force_split = -1, int force_ybufs = 0); // pure; a K above the resident images: p.streamed (mm_k); a forced image that cannot hold K throws
size_t weight_bytes(int k, int N, bool bias = false);
void pack_weights(int k, uint8_t *dst, const uint16_t *w_blocks, const uint16_t *bias, int n_bias, int N, int tile_k = 256);   // vision_weight.q4nx layout
void pack_rows(int k, uint8_t *dst, const uint16_t *w, const uint16_t *bias, int n_bias, int N);                              // W [N][K]
void pack_from_dequant(int k, uint8_t *dst, const uint16_t *wb, const uint16_t *bias, int n_bias, int N);                      // the "wb" of dequant
void pack_glu_rows(int k, uint8_t *dst, const uint16_t *gate, const uint16_t *up, const uint16_t *bias_gate, const uint16_t *bias_up, int n_half);
```

- `k` is the real K. `x_stride`, `y_stride` are in bf16 elements; 0 = K / the y width. Strides are even, at least K / the y width, below 2^23.
- The argument order of `metadata` up to `bias` is the one of the old `mm_xr::metadata`. The act codes differ from the old op (`mm_xr`: GLU 1):
  none 0, gelu 1, silu 2, the same as `mvm` (2026-11-14; `common/act_codes.py` defines them, the `Act` enum reads the params header).
- GLU: N is the gate and up rows together (a multiple of 64); y is `[L][N / 2]`; a panel of W is 32 gate rows over 32 up rows.
- The engine's vision tower calls `mm::metadata(k, rows, columns, act, x, matrix, y, x_row, y_row, true)` (`engine/qwen3_6_moe_vision.hpp`).

## Buffers and weight layout

| buffer | layout |
|---|---|
| x | `[L][K]` bf16, rows `x_stride` apart; exactly L rows are read. x is not copied or padded: the zeros of K_PAD come from the head columns |
| wb | `[head block: HEAD_ROWS (512) x HEAD_LEN bf16][N / 64 panels][STEPS steps][64 n][32 k]` bf16 |
| y | `[L][N]` bf16 (`[L][N / 2]` with GLU), rows `y_stride` apart; exactly L rows are written |

- HEAD_LEN = 32 (the bias step, if any) + K padded to K_PAD - K. The k order of the steps: HEAD_LEN zeros, then the K of W. With a bias, k 0 of step 0 holds the bias.
- `weight_bytes(k, N, bias)` gives the size. A buffer packed for an old static program works only when there is no bias and K is a multiple of 128.

## Config (`config.toml`)

Only granules and the x store: `M_PAD` (64), `K_PAD` (128), `N_PAD` (64), `X_K` (4608: K of the x store, the largest K), `X_ROWS` (512: the rows of x in the largest block of any image, the head block of the weight buffer). An image that cannot hold `X_K`, or has a block larger than `X_ROWS`, stops the build. An old key `K_MAX` stops with "K_MAX is now X_K". No model size. An engine gives its own file: `make -C mm/bf16 package CONFIG=PATH`.

## Build and test

```
source ~/setup.sh                 # the AIE4 toolchain (../MLIR_AIE_SETUP.md)
make -C mm/bf16 package                # build/pkg/mm/<image>/ and include/  (about 2 minutes)
make -C mm/bf16 host                   # build/test_mm.exe, build/test_mm_k.exe, ...
make -C mm/bf16 test                   # package + host + both tests on the NPU (ARGS="..." goes to both)
make -C mm/bf16 dataflow               # build/trace/<image>/dataflow.html (TRACE_PROGRAM=<image>); make trace is not built (NOTES.md section 6)
```

`test_mm.exe --package DIR`: each image, each y group and 2 / 3 W buffers, against the CPU, with cold call, 100 reruns, guard rows, strides and one
mixed runlist for each image. Options are at the top of `host/test_mm.cpp` (`--shapes`, `--L`, `--cases K:N:bias:act:glu`, `--all-images 1`, `--only-image`, `--wbufs`, `--mixed 0`, `--def 0`, `--extras-L LIST`).
`test_mm_limits.exe [--package DIR]`: the host refuses K above `X_K`, odd K, L 0, N below 256, silu without GLU, bad strides with a message (no NPU launch).
The vision-tower test (`test_vision`) needs the Qwen3.6 engine's tower and is not in the dev kit.

## Files

| file | what |
|---|---|
| `iron/mm_design.py` | the array and all the numbers of the images (`PROGRAMS`, `COSTS`); `iron/<image>_design.py`: one wrapper for each image |
| `kernel/mm.cc`, `mm_glu.cc`, `kernel/asm/` | the core kernels, the asm leaves and their generators (`gen_mm_xr*_asm.py`) |
| `host/mm_seq.hpp` | `plan`, `metadata`, the packs, `mem_tile_writes`, `emit` (the sequence of a call) |
| `host/test_mm*.cpp` | the tests |
| `NOTES.md` | what the op does, the images, run-time numbers, open items (the mixed-runlist hang) |

## Small-(K, N) dot designs (`dot_bf16`, `dot_mxint8`, `dot_q8_1`)

Config-selected L1-resident-`W` designs (`mm_dot`, `mm_dot_mxint8`, `mm_dot_q8_1`; `config_dot.toml`, `config_dot_k8192_n4.toml`) compute `out[t, n] = act(dot(x[t], w[n]))` over `L` rows (`act`: 0 none, 1 GELU, 2 silu, 3 sigmoid; `[io] out = "bf16_word|bf16"`).
