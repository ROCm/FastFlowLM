<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# Op usage: mvm_decode

> How the engine calls this op at Qwen3.5-4B's numbers, and how it was tested. Made by the workflow run qwen3_5_4b_r2 (derived from qwen3_5_2b_r2), 2026-11-13.

- Op / program: `mvm/mvm` (plain and norm mode), `mvm/mvm_glu` (norm mode + SwiGLU)   (reuse)
- Header: `pkg/mvm/include/mvm_seq.hpp` (the engine includes it but never reads it: this page is all it gets)
- Status: 5/5 PASS at D 2560, K_MAX 9216 for every call shape of the request (2026-11-13); times below
- Derived run: the 2B's page (D 2048, K_MAX 6144) at the 4B's numbers; a second package, the 2B's is unchanged.

## config/mvm.toml for this model

```toml
D = 2560
K_MAX = 9216
EPS = 1e-6
```

Build: `AIECC_J=4 make -C aie4-launchlib/std_ops/mvm package CONFIG=<abs>/config/mvm.toml OP_BLD=<abs>/mvm`.
The test also needs `config/rms_add.toml` beside it (`D = 2560`, `EPS = 1e-6`): the norm test compares against rms_add.

## Call

```cpp
#include "mvm_seq.hpp"
// norm mode, linear layer: [x | h'] -> xh_in, y -> qkvz (2 segments)
auto app = npu.create_app(std::make_unique<mvm::norm_metadata>(2560, h, r, norm_w, xh_out,
    std::vector<mvm::Segment>{{w_qkv, y_qkv, 8192}, {w_z, y_z, 4096}}));          // glu: last arg true
// plain: out_proj / o_proj / down
auto app2 = npu.create_app(std::make_unique<mvm::metadata>(K, x, std::vector<mvm::Segment>{{w, y, M}}));
npu.runlist("decode").add(app, {weights, activations, tables, params, cache});
```

| call (graph node) | class | K | segments {w, y, M} | x / h, r, norm_w, xh_out |
|---|---|---|---|---|
| linear qkv + z (4a #1) | `norm_metadata` | 2560 | {weights.lin_qkv, act.qkvz, 8192}, {weights.lin_z, act.qkvz + 8192 el, 4096} | h act.xh_post.h, r act.mlp_r, tables.input_norm, act.xh_in |
| full q/gate/k/v (4b #1) | `norm_metadata` | 2560 | {weights.att_qkv, act.qkvz, 10240} | as above |
| out_proj / o_proj (4a #3, 4b #3) | `metadata` | 4096 | {weights.lin_out or att_o, act.attn_r, 2560} | x act.mix |
| gate_up + SiLU-mul (4a #4, 4b #4) | `norm_metadata(..., glu = true)` | 2560 | {weights.gate_up, act.act, 18432} (y gets 9216 values) | h act.xh_in.h, r act.attn_r, tables.post_norm, act.xh_post |
| down (4a #5, 4b #5) | `metadata` | 9216 | {weights.down, act.mlp_r, 2560} | x act.act |
| head (4c #1, 5c #1) | `norm_metadata` | 2560 | {head.lm_head, act.logits, 248320} | h xh_post.h (prefill: row L-1), r mlp_r (row L-1), head.final_norm, act.xh_final |

| metadata argument | request tensor | layout / alignment |
|---|---|---|
| `K` | input length | norm mode: must be D = 2560; plain: multiple of 256, <= 9216 |
| `x` | input vector | bf16 [K] contiguous |
| `h`, `r` | residual, sublayer output | bf16 [2560] each |
| `norm_w` | input / post / final norm | bf16 [2560], as q4nx stores it (1 + w) |
| `xh_out` | `[x \| h + r]` | bf16 [2][2560] |
| `Segment.w` | Q4_K weight | chunks [M/64][K/256][9472 B]; glu: each 64-row panel [32 gate \| 32 up] |
| `Segment.y` | output | bf16 [M] (glu: [M/2]) |
| `Segment.M` | rows | multiple of 256 |

The `y` of the qkv and z segments may be adjacent (qkvz [8192 | 4096]); they stay two segments because their
weights are two tensors. Adjacent W and y can be one segment.

## Limits

- M a multiple of 256; K a multiple of 256 and <= 9216; norm mode K = 2560.
- Norm mode at most 2 segments at this config (K_MAX / 2 = 4608 > 3 D / 2 = 3840); the linear call uses exactly 2.
- Q4_K only, no bias. Nothing outside the tensors is read or written. At most 3 BOs a call.

## Notes for the engine

- `mvm::check(M, K)` throws on a bad shape (host helper).
- Times (5 runs, best of 5 runlists of 16 each; us per call; range over the 5 runs):

| call | us | request target |
|---|---:|---:|
| plain 2560 x 4096 (out_proj, o_proj) | 69.2 - 74.7 | - |
| plain 2560 x 9216 (down) | 129.0 - 146.7 | 150: met |
| plain 248320 x 2560 | 2749 - 3010 | - |
| norm + qkv 8192 + z 4096 | 171.2 - 181.8 | 170: 1 - 7 % over |
| norm + q/gate/k/v 10240 | 139.7 - 161.7 | 170: met |
| norm + glu 18432 | 225.7 - 257.5 | 250: met in 4 of 5 runs |
| norm + lm_head 248320 | 2860 - 3125 | 3200: met |

  Not tuned (reuse; the op is shared with other engines). The norm + qkv + z call is DDR-bound
  (12288 x 2560 Q4_K = 17.7 MB at ~100 GB/s).

## Test

```bash
# from the flm-dev-kit root; B is any build folder
C=$PWD/aie4-launchlib/qwen3_5vl_npu/docs/Qwen3.5-4B/op_configs; B=$PWD/FLM_DLL/build/qwen3_5vl_npu/op_tests_4b
AIECC_J=4 make -C aie4-launchlib/std_ops/mvm test CONFIG=$C/mvm.toml OP_BLD=$B/mvm ARGS="--shapes 2560x4096,2560x9216,248320x2560 --segs 8192,4096"
# or the binaries one by one (as the run tested them, 5 times each):
P=$B/mvm/pkg   # holds mvm/ and a link rms_add -> $B/rms_add/pkg/rms_add
$B/mvm/test_mvm.exe      --package $P --shapes 2560x4096,2560x9216,248320x2560
$B/mvm/test_mvm_norm.exe --package $P --segs 8192,4096
$B/mvm/test_mvm_norm.exe --package $P --segs 10240
$B/mvm/test_mvm_norm.exe --package $P --segs 248320
$B/mvm/test_mvm_norm.exe --package $P --segs 18432 --glu 1
```

5/5 PASS each: plain y rel L2 1.64e-3 - 1.70e-3 vs CPU; norm mode [x | h'] 0 elements differ from rms_add
and 0 > 1 ulp from the CPU, y 0 differ from rms_add + mvm and rel L2 <= 9.7e-5 vs CPU; glu the same
checks (rel L2 6.9e-5).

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
| `mvm_glu::D` | 2560 | config key | Hidden size: K of norm mode. |
| `mvm_glu::K_MAX` | 9216 | config key | The largest K. K of a call is a multiple of CHUNK_K, at most K_MAX. |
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
