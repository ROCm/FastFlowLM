<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# Op usage: mvm_decode

> How the engine calls this op at Qwen3.5-2B's numbers, and how it was tested. Made by the workflow run qwen3_5_2b_r2, 2026-11-12.

- Op / program: `mvm/mvm` (plain and norm mode), `mvm/mvm_glu` (norm mode + SwiGLU)   (reuse)
- Header: `pkg/mvm/include/mvm_seq.hpp` (the engine includes it but never reads it: this page is all it gets)
- Status: 5/5 PASS at D 2048, K_MAX 6144 for every call shape of the request (2026-11-12); times below

## config/mvm.toml for this model

```toml
D = 2048
K_MAX = 6144
EPS = 1e-6
```

Build: `AIECC_J=4 make -C aie4-launchlib/std_ops/mvm package CONFIG=<abs>/config/mvm.toml OP_BLD=<abs>/mvm`.
The test also needs `config/rms_add.toml` beside it (`D = 2048`, `EPS = 1e-6`): the norm test compares against rms_add.

## Call

```cpp
#include "mvm_seq.hpp"
// norm mode, linear layer: [x | h'] -> xh_in, y -> qkvz (2 segments)
auto app = npu.create_app(std::make_unique<mvm::norm_metadata>(2048, h, r, norm_w, xh_out,
    std::vector<mvm::Segment>{{w_qkv, y_qkv, 6144}, {w_z, y_z, 2048}}));          // glu: last arg true
// plain: out_proj / o_proj / down
auto app2 = npu.create_app(std::make_unique<mvm::metadata>(K, x, std::vector<mvm::Segment>{{w, y, M}}));
npu.runlist("decode").add(app, {weights, activations, tables, params, cache});
```

| call (graph node) | class | K | segments {w, y, M} | x / h, r, norm_w, xh_out |
|---|---|---|---|---|
| linear qkv + z (4a #1) | `norm_metadata` | 2048 | {weights.lin_qkv, act.qkvz, 6144}, {weights.lin_z, act.qkvz + 6144 el, 2048} | h act.xh_post.h, r act.mlp_r, tables.input_norm, act.xh_in |
| full q/gate/k/v (4b #1) | `norm_metadata` | 2048 | {weights.att_qkv, act.qkvz, 5120} | as above |
| out_proj / o_proj (4a #3, 4b #3) | `metadata` | 2048 | {weights.lin_out or att_o, act.attn_r, 2048} | x act.mix |
| gate_up + SiLU-mul (4a #4, 4b #4) | `norm_metadata(..., glu = true)` | 2048 | {weights.gate_up, act.act, 12288} (y gets 6144 values) | h act.xh_in.h, r act.attn_r, tables.post_norm, act.xh_post |
| down (4a #5, 4b #5) | `metadata` | 6144 | {weights.down, act.mlp_r, 2048} | x act.act |
| head (4c #1, 5c #1) | `norm_metadata` | 2048 | {head.lm_head, act.logits, 248320} | h xh_post.h (prefill: row L-1), r mlp_r (row L-1), head.final_norm, act.xh_final |

| metadata argument | request tensor | layout / alignment |
|---|---|---|
| `K` | input length | norm mode: must be D = 2048; plain: multiple of 256, <= 6144 |
| `x` | input vector | bf16 [K] contiguous |
| `h`, `r` | residual, sublayer output | bf16 [2048] each |
| `norm_w` | input / post / final norm | bf16 [2048], as q4nx stores it (1 + w) |
| `xh_out` | `[x \| h + r]` | bf16 [2][2048] |
| `Segment.w` | Q4_K weight | chunks [M/64][K/256][9472 B]; glu: each 64-row panel [32 gate \| 32 up] |
| `Segment.y` | output | bf16 [M] (glu: [M/2]) |
| `Segment.M` | rows | multiple of 256 |

The `y` of the qkv and z segments may be adjacent (qkvz [6144 | 2048]); they stay two segments because their
weights are two tensors. Adjacent W and y can be one segment.

## Limits

- M a multiple of 256; K a multiple of 256 and <= 6144; norm mode K = 2048.
- Norm mode at most 3 segments at this config (K_MAX / 2 = 3072 <= 3 D / 2 = 3072); plain at most 5.
- Q4_K only, no bias. Nothing outside the tensors is read or written. At most 3 BOs a call.

## Notes for the engine

- `mvm::check(M, K)` throws on a bad shape (host helper).
- Times (5 runs, best of 5 runlists of 16 each; us per call):

| call | us |
|---|---:|
| plain 2048 x 2048 (out_proj, o_proj) | 35.1 - 37.4 |
| plain 2048 x 6144 (down) | 74.7 - 76.0 |
| plain 248320 x 2048 | 2276 - 2321 |
| norm + qkv 6144 + z 2048 | 95.3 - 124.4 |
| norm + q/gate/k/v 5120 | 65.5 - 83.7 |
| norm + glu 12288 | 129.6 - 151.3 |
| norm + lm_head 248320 | 2186 - 2193 |

  Targets of the request: norm + glu <= 160 met; down <= 80 met; lm_head <= 2500 met; norm + 8192 rows
  <= 100: best 95.3, worst 124.4 (the first of the 5 runs; the other four 95.3 - 104.8). Not tuned (reuse).

## Test

```bash
# from the flm-dev-kit root; B is any build folder
C=$PWD/aie4-launchlib/qwen3_5vl_npu/docs/Qwen3.5-2B/op_configs; B=$PWD/FLM_DLL/build/qwen3_5vl_npu/op_tests
AIECC_J=4 make -C aie4-launchlib/std_ops/mvm test CONFIG=$C/mvm.toml OP_BLD=$B/mvm ARGS="--shapes 2048x2048,2048x6144,248320x2048 --segs 6144,2048"
# or the binaries one by one (as run here, 5 times each):
P=$B/mvm/pkg   # holds mvm/ and a link rms_add -> $B/rms_add/pkg/rms_add
$B/mvm/test_mvm.exe      --package $P --shapes 2048x2048,2048x6144,248320x2048
$B/mvm/test_mvm_norm.exe --package $P --segs 6144,2048
$B/mvm/test_mvm_norm.exe --package $P --segs 5120
$B/mvm/test_mvm_norm.exe --package $P --segs 248320
$B/mvm/test_mvm_norm.exe --package $P --segs 12288 --glu 1
```

5/5 PASS each: plain y rel L2 1.66e-3 - 1.71e-3 vs CPU; norm mode [x | h'] 0 elements differ from rms_add
and 0 > 1 ulp from the CPU, y 0 differ from rms_add + mvm and rel L2 <= 1.6e-5 vs CPU; glu the same
checks (rel L2 2.1e-6).

<!-- op_api: generated by workflow/tools/op_api.py; do not edit by hand -->
## Engine interface (from the header; the engine reads this, not the header)

- Include: `#include "mvm_seq.hpp"` (package `pkg/mvm/include/`, on the engine Makefile's -I list)
- Namespace: `mvm::`
- Generated headers: `mvm_glu_params.hpp`, `mvm_params.hpp` (same build as the programs)

### Metadata classes (one app each: `npu.create_app(std::make_unique<...>(...))`)

```cpp
// sequence (all segments against x) as an op of an app (program mvm/mvm).
mvm::metadata(int K, Bind x, std::vector<Segment> segs);   // program "mvm/mvm"
// sequence_norm as an op of an app (program mvm/mvm; glu: mvm/mvm_glu).
mvm::norm_metadata(int K, Bind h, Bind r, Bind norm_w, Bind xh_out, std::vector<Segment> segs, bool glu = false);   // program glu ? "mvm/mvm_glu" : "mvm/mvm"
```

### Argument types

```cpp
struct mvm::Segment { Bind w, y; int M; };
```

### Host helpers

```cpp
void mvm::check(int M, int K);
```

### Generated numbers (values of the build this was read from; yours come from your `config/<op>.toml`)

Static_assert every config key against the engine's spec.

| name | value | kind | meaning |
|---|---|---|---|
| `mvm_glu::D` | 2048 | config key | Hidden size: K of norm mode. |
| `mvm_glu::K_MAX` | 6144 | config key | The largest K. K of a call is a multiple of CHUNK_K, at most K_MAX. |
| `mvm_glu::EPS` | 1e-06f | config key | Epsilon of the RMS norm in norm mode. |
| `mvm_glu::PROGRAM` | "mvm_glu" | generated | The name of this program in the package. |
| `mvm_glu::CHUNK_K` | 256 | generated | k of a chunk (one super-block). |
| `mvm_glu::MAX_SEGS` | 5 | generated | Most segments in a call (the BDs of a channel, less the x BDs). |
| `mvm::PROGRAM` | "mvm" | generated | The name of this program in the package. |

(66 more design numbers in the generated headers: tiling, BDs, RTP slots. An engine needs none of them; if it does, the page is incomplete: file an issue to the kernel stage.)

### Header comment (the op's own documentation)

> y[M] = W[M x K] x[K] on all the cores (mvm/iron/mvm_design.py): M /
> PANEL_ROWS panels in rounds of ROWS. The rounds go to the columns as evenly
> as possible. W is [panel][K / CHUNK_K chunk][CHUNK_WORDS int32]; x and y
> are bf16.
> sequence_norm: the cores make x = rmsnorm(h + r) w (rms_add, L = 1, bit for
> bit), and write [x | h + r] as rms_add writes it. With glu (program
> mvm_glu), a panel of W is [32 gate | 32 up] rows and y gets M / 2 values
> h = silu(gate) up.

<!-- op_api end -->
