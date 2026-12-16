# bonsai_npu

Engine for Bonsai-8B: the Qwen3-8B shape with every linear weight, the embedding and the lm_head in
1 bit (GGUF Q1_0 groups, a 16-bit scale per 128 weights), and YaRN rope (factor 4, original 16,384).

- **Decode** runs on the NPU: `layer.xclbin` from `FLM_Xclbin/Bonsai/decoding` (`MODEL_TYPE=BONSAI_8B`),
  36 layer runs plus the final norm + lm_head in one runlist, two slots so the next token's
  sequences are built while this token is on the array (as `hunyuan_npu`). KV is kept in bf16 plus
  a bfp16 copy of every finished 16-key chunk, which is what the decode attention reads.
- **Prefill** runs on the NPU (`bonsai_npu_prefill.cpp`) in pieces of 2048 tokens: the 1-bit matmul
  `prefill_mm.xclbin` (`FLM_Xclbin/Bonsai/prefill_mm`) and the attention `prefill_attn.xclbin`
  (`FLM_Xclbin/Bonsai/prefill_attn`), which reads K/V straight from the decode cache's bfp16 copy. The
  host does the norms, q/k norm + YaRN RoPE, the residual adds and packs every array input as bfp16
  (round to nearest even). The last token's logits come from the decode lm_head.
- Every Q1_0 scale must be a bf16 number (the prefill matmul's default build); load refuses others.
- Environment: `BONSAI_HOST=1` runs everything on the host (no xclbin is loaded); `BONSAI_PREFILL=host`
  only the prefill (`bonsai_host.hpp`, pieces of 512); `BONSAI_PREFILL_ATTN=host` only the prefill
  attention (also used past 16K keys, where the attention's K/V descriptors end);
  `BONSAI_PREFILL_PIECE` (multiple of 512); `BONSAI_PROFILE=1` prints the prefill stage times;
  `BONSAI_PF_CHECK=1` checks every prefill stage against a host reference (slow).

Files

| File | What |
|---|---|
| `bonsai_model_def.hpp` | shapes, YaRN table, 1-bit block layout, weight loading (no reorder: the package is already in kernel order) |
| `bonsai_cpu.hpp` | host kernels: RMSNorm, q/k norm + rope, SwiGLU, 1-bit matmul, attention |
| `bonsai_host.hpp` | one decoder layer on the host over L tokens |
| `bonsai_npu_sequence.*` | decode layer and lm_head instruction sequences |
| `bonsai_bfp16.hpp` | bfp16 packing of the finished KV chunks and of the prefill q |
| `bonsai_prefill.hpp`, `bonsai_npu_prefill.cpp` | NPU prefill: buffers, x tile packing, the layer loop, profile |
| `bonsai_prefill_seq.hpp` | prefill_mm / prefill_attn run sequences (generated, see its header) |
| `bonsai_npu.cpp` | the engine |

Package: `model.q4nx` from FLM_Q4NX_Converter (`-f bonsai-8b`): linears and lm_head in 32 x 256
blocks of 1152 bytes, lm_head padded to 155,648 rows (pad rows give logits of exactly 0; only the
first 151,669 are returned), embedding `model.embed_tokens.q1_0` decoded one row per token.

Test harness: `src/test/bonsai_npu/bonsai_run` (token ids in, logits / timings out).
