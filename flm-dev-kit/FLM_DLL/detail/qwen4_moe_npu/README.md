# Qwen4-35B-A3B NPU Engine Port (`qwen4_moe_npu`)

Work-in-progress port of `Qwen/Qwen4-35B-A3B` (`qwen4_moe` / GGUF `qwen4exp`) to AMD Ryzen AI XDNA2 NPUs via FastFlowLM.

## Backbone Compatibility vs `qwen3_6_moe_npu`

Every heavy compute dimension matches `Qwen3.6-35B-A3B` (`Qwen3.6-35B-A3B-NPU2`):

- 40 layers (`3 × Gated DeltaNet + 1 × Full Attention`, repeating 10×)
- `D = 2048`, `DH = 256`, `16` Q heads / `2` KV heads, `RoPE_DIM = 64`, `rope_theta = 10M`
- Linear attention: `16` K heads, `32` V heads, `head_dim = 128`, `conv1d kernel = 4`
- MoE: `256` experts (`8` active + `1` shared), `intermediate_size = 512`
- `vocab_size = 248320`
- Vision tower: identical (`depth = 27`, `hidden = 1152`, `intermediate = 4304`, `heads = 16`, `out = 2048`)

### Reusable Existing `.xclbin` Kernels (from `Qwen3.6-35B-A3B-NPU2`)

- `dequant_mm.xclbin` & `mm.xclbin` (all prefill projections + MoE routed/shared experts)
- `conv.xclbin` & `GateDeltaNet_prefill.xclbin` (linear attention prefill)
- `attn.xclbin` (full attention prefill for `seq_len <= 2048` or gathered top-k KV)
- `lm_head.xclbin` (248,320-vocab LM head)
- `vision_attn.xclbin` & `vision_mm.xclbin` (multimodal vision tower)

## Architectural Deltas Implemented / Planned

1. **4-stream Hyper-Connections (`hc_count=4`, `hc_lowrank=256`)** — replaces `input_layernorm`, `post_attention_layernorm`, `model.norm`, and single-stream residual add. Implemented in `qwen4_moe_ops.hpp` (`gated_residual_mix` / `gated_residual_inject`).
2. **PLE / Hashed N-gram Embeddings** (`ple_layer_ids = [2]` → `layer_idx == 1`) — SplitMix64 hashing + prime head vocabularies implemented in `qwen4_moe_ops.hpp` (`NgramHasher`). The ~20B n-gram table must be accessed row-wise via `mapped_file` (`mmap`) to stay within host RAM limits.
3. **QSA Indexer** (`indexer_budget = 2048`, `indexer_compress_ratio = 4`) — causal compressed-block top-k selection implemented in `qwen4_moe_ops.hpp` (`qsa_select_kv_indices`).
4. **Decode path (`layer.xclbin`)** — `Qwen3.6`'s `layer.xclbin` fuses RMSNorm + single-stream residual; Qwen4 decode can first run via host Hyper-Connections + `dequant_mm.xclbin` (CPU-verified reference per `ADDING_A_NEW_MODEL.md` §5), then move to a dedicated Qwen4 decode overlay in `FLM_Xclbin/`.

## Milestones

- [x] Converter config & arch (`FLM_Q4NX_Converter/configs/qwen4_a3b.json`, `q4nx/models/qwen4_moe.py`)
- [x] Config parser & descriptors (`qwen4_moe_model_def.hpp`)
- [x] Unit-tested Qwen4 ops (`qwen4_moe_ops.hpp`, `test_qwen4_ops.cpp`)
- [ ] Full CPU-reference `qwen4_moe_npu.cpp` + logits parity test vs HF `Qwen4MoeForCausalLM`
- [ ] NPU prefill bring-up reusing `Qwen3.6-35B-A3B-NPU2` xclbins (`dequant_mm`, `GateDeltaNet_prefill`, `conv`, `attn`, `lm_head`)
- [ ] `AutoModel` wrapper (`modeling_qwen4_moe.{hpp,cpp}`), `model_list.json`, and `flm` integration
- [ ] Dedicated NPU decode `.xclbin` (optional, for max tokens/s)
