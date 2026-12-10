<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# FLM Decoding Layer generator

> **Status:** copy of `MiniCPM_V_BF16/decoding` (the MiniCPM-V 4.7 1B decode layer, hidden 1024, the 0.8B Qwen3.5 layout, with the
> lm_head as a phase of the layer design) for the Q8_0 model `MiniCPM-V-4.7-1B-Q80-NPU2`. It adds `MODEL_TYPE=QWEN3_5_08B_Q80` (below);
> every other type builds the same MLIR and kernels as in `MiniCPM_V_BF16/decoding`. `MODEL_TYPE=QWEN3_5_08B_Q80_SL` is the variant
> for the engine (every run takes x from and returns it to DDR); `run.exe --stateless` drives it, `QWEN3_5_08B_Q80` is the stateful
> variant. See `FLM_Xclbin/kernel_assignment.md` for the built variants and where the artifacts go.

## Q8_0 weights (`MODEL_TYPE=QWEN3_5_08B_Q80`, `QWEN3_5_08B_Q80_SL`)

- `models/qwen3.5-08b-q80.h`: the 0.8B shape with `QUANT_TYPE __Q8_0__` (every projection and the lm_head) and
  `AB_QUANT_TYPE __BF16__` (`ssm_alpha/beta` stay bf16, the bf16 path below).
- Weight block (`q80_block_t`, `kernels/model_spec.h`): 32 rows x 256 columns, 8,704 bytes: 256 bf16 scales `scales[g * 32 + r]`,
  then the int8 values column major `qs[c * 32 + r]`; the converter's `keep_block_in_2D` layout, read as stored (no device re-layout).
  `kernels/q8_core.h` (`_Q80_x_bf16`) does the math.
- lm_head (mode 2): a whole q80 block fills the cores' weight buffer, so `proj_main.cc` runs it through the normal `mvm()` (the Q4
  types keep `mvm_q80_half`, which this type does not build). Host layout `reorder_cpy_lm_head_in_layer_q80`: 8 weight streams one after
  another; stream s holds, per 512-row round r, row-block pair `r * 8 + s`: for each 256-column chunk, the pair's two row blocks
  (8,704 bytes each, zero past the last stored row block). 485 rounds x 4 chunks x 2 blocks x 8 streams = 270.2 MB for 248,320 x 1,024.
- The two 8,704-byte weight buffers push `RTP_proj_mode` out of bank 2, so `iron/proj_tile.py` pins it at 33280 for this type and
  makes it 16 words long: the weight buffer after it must start on a 64-byte boundary (the kernel's 512-bit scale loads; at a
  32-byte boundary every second block read wrong scales).
- `KERNEL_RNE_MASK` defaults to 1512 for this type, as for bf16.

```bash
make bitstream MODEL_TYPE=QWEN3_5_08B_Q80_SL   # engine variant
make bitstream MODEL_TYPE=QWEN3_5_08B_Q80      # stateful variant
make host
./run.exe --stateless --xclbin build/QWEN3_5_08B_Q80_SL/xclbins/layer.xclbin --model-path <models>/MiniCPM-V-4.7-1B-Q80-NPU2 --check
./run.exe --stateless --xclbin build/QWEN3_5_08B_Q80_SL/xclbins/layer.xclbin --model-path <models>/MiniCPM-V-4.7-1B-Q80-NPU2 --lm-head-in-layer
```

## bf16 weights (`MODEL_TYPE=QWEN3_5_08B_BF16`, `QWEN3_5_08B_BF16_SL`)

- `models/qwen3.5-08b-bf16.h`: the 0.8B shape with `QUANT_TYPE` and `AB_QUANT_TYPE` = `__BF16__`. The projections, `ssm_alpha/beta`
  and the lm_head are plain bf16.
- Weight block (`bf16_block_t`, `kernels/model_spec.h`): 32 rows x 64 columns, column major, 4 KB. Each 256-wide x slice is read
  against 4 blocks. The weight buffers are smaller than a Q4_K block, so every L1 and RTP address stays where it is.
- `kernels/bf16_core.h` (`_BF16_x_bf16`): one MAC per column, bf16 x bf16 summed in fp32. `proj_main.cc` uses it for every phase
  including the lm_head (mode 2, no half blocks), `ab_proj.cc` for alpha/beta (16 heads padded to 32 rows each).
- `KERNEL_RNE_MASK` is 1512 for these types: `proj_main` rounds its fp32 output to bf16 to nearest even (the Q4 types keep 1504).
- Host layout (`host/qwen3_5vl_model_def.hpp`): `reorder_cpy_bf16` (pairs of row blocks, 64-column blocks, as `reorder_cpy`'s
  order), `reorder_cpy_lm_head_in_layer_bf16` (8 weight streams, 508.6 MB for 248,320 x 1,024).

```bash
make link MODEL_TYPE=QWEN3_5_08B_BF16          # IRON -> build/QWEN3_5_08B_BF16/mlir/layer.mlir
make bitstream MODEL_TYPE=QWEN3_5_08B_BF16     # stateful variant, for run.exe
make bitstream MODEL_TYPE=QWEN3_5_08B_BF16_SL  # engine variant (not driven by run.exe)
make test MODEL_TYPE=QWEN3_5_08B_BF16 ARGS="--model-path <models>/MiniCPM-V-4.7-1B-BF16-NPU2 --check"
make test MODEL_TYPE=QWEN3_5_08B_BF16 ARGS="--model-path <models>/MiniCPM-V-4.7-1B-BF16-NPU2 --lm-head-in-layer"
```

`run.exe` takes the weight format from the package (bf16 if `lm_head.weight` is BF16, Q8_0 if layer 0's `qkv_proj` holds 8,704-byte
blocks, else Q4_K), so the same binary tests every package with the matching build. Peano only.

Only for generateing decoding layers on AMD Ryzen AI Strix+ chips.


## Constraints

- Must be traditional layer, sliding window is allowed

## Models

| Model Series | Head Dim | Num Heads | Num KV Heads | Num Heads per group | Num heads per CU | KV Bias | QK Norm | intrinsic mm | Pad Q | Note                       |
|--------------|----------|-----------|--------------|---------------------|------------------|---------|---------|--------------|-------|----------------------------|
| Llama        | 64, 128  | 32        | 8            | 8                   | 2 x (4 -> 1)     | No      | No      | 8x8x8        | No    | single 8x8 q, different k  |
| Llama-3B     | 256      | 24        | 8            | 8                   | 2 x (3 -> 1)     | No      | No      | 8x8x8        | Yes   | row 3, 7 are removed       |
| Qwen-small   | 128      | 16        | 8            | 2                   | 2 x (2 -> 1)     | No      | Yes     | 8x8x8        | Yes   | row 2,3,6,7 are removed    |
| Qwen-large   | 128      | 32        | 8            | 8                   | 2 x (4 -> 1)     | No      | Yes     | 8x8x8        | No    | single 8x8 q, different k  |
| *Gemma-small | 256      | 4         | 1            | 4                   | 4 -> 1           | No      | Yes     | 4x8x8        | No    | Only one CU is used        |
| Gemma-large  | 256      | 8         | 4            | 2                   | 2 -> 1           | No      | Yes     | 4x8x8        | Yes   | zero pad to 4x8 in kernel  |


## Attention implements

For kernels

| Type | Kernel spec  | intrinsic mm |
|------|--------------|--------------| 
| 1    | 2 x (4 -> 1) | 8x8x8        |
| 2    | 4 -> 1       | 4x8x8        |

Dataflow of Q:

- Always from (NH, DH) -> 4 x (NH // 4, DH)
- NH always pads to multiple of 4
- DIM: ((DH // 8, 8), (NH // 4, DH),(8, 1))

Inside Kernel:

- Requires process padding and remove useless data according to parameters

## Compiler (2026-11-03): Peano 22

Already Peano. Rebuilt with the CI pin (Peano = `llvm-aie 22.0.0.2026090201+a36c62b9`; the June 21.0 used before is older.): prefill logits bit-identical to the June build; decode not bit-identical
but as close to the CPU reference (`--check`: worst cos 0.998865 both, 0.998100 vs 0.997611 at `--kv-scale 8`), and
10K decode 31.4-31.5 vs 31.2 tok/s. The shipped layer.xclbin is this build.

## Other shapes: `MODEL_TYPE=QWEN3_5_08B` (MiniCPM-V-4.7 1B, `layer_lm.xclbin`)

The design is not tied to the 2B: `make bitstream MODEL_TYPE=QWEN3_5_08B` builds it for hidden 1024 / ffn 3584 (the Qwen3.5-0.8B shape that
`minicpm-v-4.7:1b` uses). The stateful result is `layer_lm.xclbin` (not shipped; the shipped variant is `layer_lm_sl.xclbin` of `MiniCPM-V-4.7-1B-NPU2`): the FLM_DLL engine
`minicpm_v_4_7_npu` runs the Q8_0 lm_head as a run of this design (mode 2), so a decode token stays in one xclbin / hw context (the old layer.xclbin +
lm_head.xclbin pair switched twice per token, ~2 x 2.4 ms). The engine uses it when the folder has it (`FLM_MINICPM_LM_IN_LAYER=0` forces the
two-xclbin path); the old `layer.xclbin` stays untouched because an engine that does not write the mode RTPs would wait on lock 6 forever.

* `RTP_rms_mode` is pinned (`iron/rms_residual.py`, `use_address`): with hidden 1024 the rms core's buffers are smaller and the RTP would land below
  36864, where the host writes it for every model size. The allocator adds 32 to a pinned address, so the pin is 36832; the build checks the final address.
* Needs the runners' mlir-aie (`aie.helpers.dialects.ext.scf` API); the newer mlir-aie moved several modules and `aie.core(link_with=...)`.
* The lm_head weights are re-laid for the projection engine (`reorder_cpy_lm_head_in_layer`, 8 streams, Q8_0 half chunks padded to Q4_K chunks, 294 MB
  for 248,320 x 1024 instead of 271 MB).

### `MODEL_TYPE=QWEN3_5_08B_SL`: every run self-contained (`layer_lm_sl.xclbin`)

`make bitstream MODEL_TYPE=QWEN3_5_08B_SL` builds the same design with `-DSTATELESS_X`. In the plain design the residual stream stays on the array across
the runs of a layer group and the gate core counts the layers of a period itself, so a firmware design reload between two runs (any other process's
command) silently changes the attention run. In the `_SL` build every run takes x from DDR and returns it, and the gate core reads the kind of layer from an
RTP (`RTP_gate_mode`, 36864; the build checks the address). The host (FLM_DLL `minicpm_v_4_7_npu`) must send x with, and receive x from, every run and write
the gate RTP; this folder's own `host/` (run.exe) does not, so `_SL` builds are for the engine only. The cause: the gate core counts the layer period, so a design reload in the middle of a layer group breaks the attention run.
