<!-- Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved. -->

# FastFlowLM LoRA Packages

Convert a Hugging Face PEFT LoRA adapter into the FastFlowLM NPU package format
(`adapter.json` + `adapter.bin`):

```bash
python3 flm-dev-kit/FLM_Q4NX_Converter/convert_lora.py \
  --base-model /path/to/Gemma4-E4B-IT-NPU2 \
  --adapter /path/to/peft-adapter \
  --output /path/to/converted-adapter
```

The converter inspects `<base-model>/config.json` and dispatches to the matching
registered `LoraModelSpec` in `q4nx/lora_converter.py`.

## Supported Model Profiles

- **`gemma4-e4b`** (`arch = gemma4_text`, `hidden_size = 2560`,
  `num_hidden_layers = 42`, `24` regular KV layers + `18` shared-KV skip layers
  `24..41`):
  - **Tower:** Language tower (`q_proj`, `k_proj`, `v_proj`, `o_proj`,
    `gate_proj`, `up_proj`, `down_proj`, or any non-empty subset).
  - **Zero multimodal placeholders:** Unsloth / PEFT text-only runs often attach
    untrained zero `lora_B` tensors to `vision_tower` / `audio_tower`. All-zero
    multimodal placeholders are skipped automatically; any non-zero vision/audio
    `lora_B` fails conversion so trained multimodal weights are never silently
    dropped.
  - **Shared-KV skip layers:** Layers `24..41` reuse KV caches and do not run
    `k_proj` / `v_proj`; if present in a PEFT checkpoint, those entries are
    marked `active: false` and excluded from `enable_mask`.

## Common Adapter Rules

- **Rank & scaling:** Uniform `r ∈ {8, 16, 32, 64}` with standard
  `lora_alpha / r` or rsLoRA (`use_rslora: true`, `lora_alpha / sqrt(r)`).
  The scale factor is fused into `B` offline in FP32 before BF16 conversion.
- **Rejected features:** DoRA, QALoRA, `bias != "none"`, `lora_bias`,
  `rank_pattern`, `alpha_pattern`, `modules_to_save`, `layer_replication`, and
  non-finite tensors.

## Package Format (`fastflowlm_lora`, Version 1)

- `adapter.json`: Model-agnostic manifest containing `format`
  (`fastflowlm_lora`), `version` (`1`), `arch`, `base_model`, `projections`
  (bit order of `enable_mask`), `rank`, `alpha`, `use_rslora`, `scale`,
  `components`, per-layer byte ranges and `enable_mask`, per-tensor offsets,
  byte lengths, and layouts, plus total `adapter_bytes`.
- `adapter.bin`: 4096-byte-aligned canonical BF16 tensors:
  - `A`: `[rank_blocks, K/k_tile, k_tile, rank_block]` (default `k_tile=256`,
    `rank_block=8`)
  - `B_scaled`: `[N/n_tile, rank_blocks, rank_block, n_tile]` (default
    `n_tile=32`, `rank_block=8`)

## Extending to Additional Models

Add a new `LoraModelSpec` subclass in `q4nx/lora_converter.py` (with `profile`,
`arch`, `matches()`, `num_layers()`, `projection_dims()`, and
`parse_tensor_key()`) only alongside verified NPU runtime support and a
corresponding `lora: true` entry in `src/model_list.json`.
