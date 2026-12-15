<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# Op usage: vision_mm

> How the engine calls this op at Qwen3.5-4B's numbers, and how it was tested. Made by the workflow run qwen3_5_4b_r2 (derived from qwen3_5_2b_r2), 2026-11-13.

- Op / program: `vision_mm/vision_mm_k1536`, `vision_mm/vision_mm_k4352`, `vision_mm/vision_mm_k4608` (single-buffered; `vision_mm/vision_mm` built, not used)   (reuse)
- Header: `pkg/vision_mm/include/vision_mm_seq.hpp` (the engine includes it but never reads it: this page is all it gets)
- Status: 5/5 PASS, all 7 projections at R 256 and 1024 with the 4B's merger fc2 N 2560 (bias, GELU, tile_k 512 packing); times below
- Derived run: the 2B's package as built (config `../Qwen3.5-2B/op_configs/vision_mm.toml`): one package
  serves both sizes; N is a run-time argument. Only the merger fc2 N changes (2048 -> 2560); re-tested here.

## config/vision_mm.toml for this model

```toml
K_HIDDEN = 1280   # program vision_mm (double-buffered, hangs now and then): not used; left at a value that builds
K_PATCH = 1536    # program vision_mm_k1536, Shape kK1536
K_FC2 = 4096      # program vision_mm_k4352, Shape kK4352
K_MERGER = 1024   # program vision_mm_k4608, Shape kK4608
```

The Shape and program names are fixed names from Qwen3.6 (`kK4352`, `vision_mm_k4352`); their K is this file's
value. Static_assert `vision_mm::kK1536.k == 1536`, `kK4352.k == 4096`, `kK4608.k == 1024`.

## Call

```cpp
#include "vision_mm_seq.hpp"
// at load, per projection: pack the q4nx blocks (tile_k 512) with the bias and the GELU flag
vision_mm::pack_weights(vision_mm::kK4608, dst, w_blocks, bias, N, N, /*gelu*/ true, 512);   // fc1
// one sequence per (Shape, R, N)
auto app = npu.create_app(std::make_unique<vision_mm::metadata>(vision_mm::kK4608, R, N, x, w, y));
npu.runlist("vision_R").add(app, {vision_weights, vision_activations});
```

| call | K | N | GELU | Shape (program) |
|---|---|---|---|---|
| patch embed | 1536 | 1024 | no | `kK1536` (vision_mm_k1536) |
| qkv | 1024 | 3072 | no | `kK4608` (vision_mm_k4608) |
| proj | 1024 | 1024 | no | `kK4608` |
| fc1 | 1024 | 4096 | yes | `kK4608` |
| fc2 | 4096 | 1024 | no | `kK4352` (vision_mm_k4352) |
| merger fc1 | 4096 | 4096 | yes | `kK4352` |
| merger fc2 | 4096 | 2560 (2B: 2048) | no | `kK4352` |

| metadata / packer argument | request tensor | Bind | layout / alignment |
|---|---|---|---|
| `s` | the call's K | - | Shape from the table above |
| `L` | R (rows) | sequence parameter | any; padded to `padded_rows(s, L)` = L rounded up to 256 |
| `N` | output features | - | multiple of 256 (all N here are) |
| `x` | x | vision activations | bf16 [L_pad][K]; rows past L read (keep them finite) |
| `w` | packed weights | vision weights | `pack_weights` output, `weight_bytes(s, N)` bytes |
| `y` | y | vision activations | bf16 [L_pad][N]; rows past L written |
| pack `w_blocks` | the q4nx tensor | host | bf16 [N/64][K/512][64 n][512 k] (`vision_weight.q4nx`, tile_k 512) |
| pack `bias` | bias | host | bf16 [n_bias] (= N here), zeros past it |
| pack `tile_k` | - | - | 512 |

## Limits

- K fixed per program (above); one activation: GELU or none; bias always (zeros when the layer has none).
- `pack_weights` needs N % 256 == 0, K % tile_k == 0 (true for all K here).

## Notes for the engine

- GELU is the tanh form (the test's reference is tanh): exact for the blocks' fc1; the merger's erf-GELU differs
  by < 1e-3 absolute (accepted by the request).
- Times (5 runs, us per call, runlist of 8): at R 256 / R 1024: patch 135 - 138 / 411 - 485; qkv 191 - 194 / 736 - 801;
  proj 93 - 96 / 268 - 272; fc1 315 - 379 / 1117 - 1175; fc2 382 - 445 / 1158 - 1225; merger fc1 1157 - 1175 / 4316 - 4408;
  merger fc2 at N 2560 768 - 774 / 2727 - 2749 (2B's N 2048: 580 - 622 / 2145 - 2209).
- Tower of 1024 patches, from these and vision_attn (3.86 - 3.96 ms at R 1024): 24 x (qkv 0.74 + proj 0.27 + fc1 1.12 +
  fc2 1.16 + attn 3.90) + patch 0.41 + merger (R 256, N 2560) 1.93 = about 174 ms of NPU time; target <= 150 ms not met.
  vision_attn is 94 ms of it (see vision_attn's page). Not tuned: reuse ops are not changed here.

## Test

```bash
# from the flm-dev-kit root; B is any build folder (the 2B's build: one package serves both sizes)
C=$PWD/aie4-launchlib/qwen3_5vl_npu/docs/Qwen3.5-2B/op_configs; B=$PWD/FLM_DLL/build/qwen3_5vl_npu/op_tests
AIECC_J=4 make -C aie4-launchlib/std_ops/vision_mm package host CONFIG=$C/vision_mm.toml OP_BLD=$B/vision_mm TEST_INCLUDES=
$B/vision_mm/test_vision.exe --package $B/vision_mm/pkg --mm 256,1024 --tile-k 512 \
  --cases patch:1024:1536:1024:k1536:0,qkv:3072:1024:3072:k4608:0,proj:1024:1024:1024:k4608:0,fc1:4096:1024:4096:k4608:1,fc2:1024:4096:1024:k4352:0,m_fc1:4096:4096:4096:k4352:1,m_fc2:2560:4096:2560:k4352:0
```

5/5 PASS (this run): every projection at R 256 and 1024, y rel L2 <= 5.6e-4 (max/rms <= 0.042) vs fp32 CPU over rows 0..23 and the
last 8, all N columns (so the last panel's bias and the GELU flag at both ends of N). `TEST_INCLUDES=` leaves out
the Qwen3.6 tower part of the test; `--cases` / `--tile-k` are new in the test (test change only).

<!-- op_api: generated by workflow/tools/op_api.py; do not edit by hand -->
## Engine interface (from the header; the engine reads this, not the header)

- Include: `#include "vision_mm_seq.hpp"` (package `pkg/vision_mm/include/`, on the engine Makefile's -I list)
- Namespace: `vision_mm::`
- Generated headers: `vision_mm_params.hpp`, `vision_mm_k1536_params.hpp`, `vision_mm_k4352_params.hpp`, `vision_mm_k4608_params.hpp` (same build as the programs)

### Metadata classes (one app each: `npu.create_app(std::make_unique<...>(...))`)

```cpp
// sequence as an op of an app (program vision_mm/s.app).
vision_mm::metadata(const Shape &s, int L, int N, Bind x, Bind w, Bind y);   // program std::string("vision_mm/") + s.app
```

### Argument types

```cpp
struct vision_mm::Shape { int k, group, replays; };
constexpr Shape vision_mm::kK1280, vision_mm::kK1536, vision_mm::kK4352, vision_mm::kK4608;   // the shapes the package builds
```

### Host helpers

```cpp
int vision_mm::padded_rows(const Shape &s, int L);
size_t vision_mm::weight_bytes(const Shape &s, int N);   // Bytes of w for N outputs.
void vision_mm::pack_weights(const Shape &s, uint8_t *dst, const uint16_t *w_blocks, const uint16_t *bias, int n_bias, int N, bool gelu, int tile_k = K_CHUNK);   // W as vision_weight.q4nx holds it ([N / 64][K / tile_k][64 n][tile_k k] bf16, both padded to tile_k: 256 for Qwen3.6, 512 for Qwen3.5-4B), bias[n_bias] (zeros past it), GELU or not -> dst in stream order: [round][core][chunk] chunks of [KB][N_TILE][K_INNER] and a tail (the bias in the first chunk of a panel, the flags in its last).
constexpr int vision_mm::kRoundCols = ROUND_COLS;   // output features per round
```

### Generated numbers (values of the build this was read from; yours come from your `config/<op>.toml`)

Static_assert every config key against the engine's spec.

| name | value | kind | meaning |
|---|---|---|---|
| `vision_mm::K_HIDDEN` | 1280 | config key | K of vision_mm: the hidden size padded. |
| `vision_mm::K_PATCH` | 1536 | config key | K of vision_mm_k1536: the patch embedding, and the hidden size padded. |
| `vision_mm::K_FC2` | 4096 | config key | K of vision_mm_k4352: the MLP intermediate size padded. |
| `vision_mm::K_MERGER` | 1024 | config key | K of vision_mm_k4608: the merger. |
| `vision_mm::PROGRAM` | "vision_mm" | generated | The name of this program in the package. |
| `vision_mm::L_BLOCK` | 64 | generated | L rows of a panel call. |
| `vision_mm::ROUND_COLS` | 256 | generated | Output features of a round. |
| `vision_mm::GROUP_ROWS` | 256 | generated | L rows of an item: the host pads L to a multiple. |
| `vision_mm_k1536::PROGRAM` | "vision_mm_k1536" | generated | The name of this program in the package. |
| `vision_mm_k4352::PROGRAM` | "vision_mm_k4352" | generated | The name of this program in the package. |
| `vision_mm_k4608::PROGRAM` | "vision_mm_k4608" | generated | The name of this program in the package. |

(96 more design numbers in the generated headers: tiling, BDs, RTP slots. An engine needs none of them; if it does, the page is incomplete: file an issue to the kernel stage.)

### Header comment (the op's own documentation)

> y[L x N] = act(x[L x K] W^T + b) on all 12 cores (iron/vision_mm_design.py).
>
>   x  [L_pad][K] bf16, L_pad = padded_rows(s, L); rows past L are read (any finite values)
>   w  pack_weights: [N / 256 rounds][4 cores][K / 256 chunks][QW_BYTES] (bias, GELU flag inside)
>   y  [L_pad][N] bf16; rows past L are written
>
> An item is one W group (W_GROUP rounds) against REPLAYS consecutive 64-row
> L blocks. The items go to the columns in turn, SLOTS in flight in a column
> (3 shim BDs each). When the rounds do not divide by W_GROUP, the last group
> starts early and computes again rounds of the group before it.
>
> The generated headers (gen/<app>_params.hpp) give the numbers; the numbers
> that all apps share come from namespace vision_mm.

<!-- op_api end -->
