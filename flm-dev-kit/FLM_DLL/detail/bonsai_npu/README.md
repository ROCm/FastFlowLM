<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# bonsai_npu

Engine for Bonsai-8B: the Qwen3-8B shape with every linear weight, the embedding and the lm_head in
1 bit (GGUF Q1_0 groups, a 16-bit scale per 128 weights), and YaRN rope (factor 4, original 16,384).

- **Decode** runs on the NPU: `layer.xclbin` from `FLM_Xclbin/Bonsai/decoding` (`MODEL_TYPE=BONSAI_8B`),
  36 layer runs plus the final norm + lm_head in one runlist, two slots so the next token's
  sequences are built while this token is on the array (as `hunyuan_npu`). KV is kept in bf16 plus
  a bfp16 copy of every finished 16-key chunk, which is what the decode attention reads.
- **Prefill** runs on the NPU (`bonsai_npu_prefill.cpp`) in pieces of 2048 tokens: the 1-bit matmul
  (`FLM_Xclbin/Bonsai/prefill_mm`) and the attention (`FLM_Xclbin/Bonsai/prefill_attn`), which reads K/V
  straight from the decode cache's bfp16 copy (its run sequence keeps at most 4 tasks queued on a shim channel, the
  hardware's queue depth: past 8K keys a round's V needs several descriptors). By default both run from `prefill_overlay.xclbin`
  (`FLM_Xclbin/Bonsai/prefill_overlay`): the host switches the array between them with register writes, and
  every run leaves the array as the xclbin loads. `BONSAI_PREFILL_OVERLAY=0` runs `prefill_mm.xclbin` and
  `prefill_attn.xclbin` instead (same output, byte for byte); so does the rest of the process after the overlay
  cannot load or one of its runs fails. The host does the norms, q/k norm + YaRN RoPE, the residual adds and packs
  every array input as bfp16 (round to nearest even). The last token's logits come from the decode lm_head.
- Overlap (default with XRT, `BONSAI_PF_OVERLAP=0` turns it off; off by default in the HRX build): a piece of
  1024+ rows is split into `BONSAI_PF_PARTS` (default 2) row parts at 512-row edges, each with its own matmul
  input / output BOs. One run is on the array at a time; while a matmul runs on one part, the host prepares the
  next part's input. When the piece starts on a 128-row edge the attention also runs per part (its query
  rows only). Same output as the serial path, byte for byte.
- Every Q1_0 scale must be a bf16 number (the prefill matmul's default build); load refuses others.
- Environment: `BONSAI_HOST=1` runs everything on the host (no xclbin is loaded); `BONSAI_PREFILL=host`
  only the prefill (`bonsai_host.hpp`, pieces of 512); `BONSAI_PREFILL_ATTN=host` only the prefill
  attention (also used past 16K keys, where the attention's K/V descriptors end);
  `BONSAI_PREFILL_PIECE` (multiple of 512); `BONSAI_PROFILE=1` prints the prefill stage times;
  `BONSAI_PF_CHECK=1` checks every prefill stage against a host reference (slow). Tests only:
  `BONSAI_PF_REPEAT=N` runs every prefill run N times; `BONSAI_PF_TEST_GAP_MS=ms` sleeps before the qkv run of
  layer `BONSAI_PF_TEST_GAP_LAYER` (default 1) and before the attention of the next layer.
- Host threads: every Bonsai omp loop runs `bonsai::host_threads()` threads: `BONSAI_HOST_THREADS` if set (a
  whole number, at most the OpenMP maximum), else `OMP_NUM_THREADS` if set, else half the logical CPUs. With one thread per SMT thread, one thread that loses
  its CPU to another process stalls each loop (TTFT at 2048 went from ~1.2 s to 2-6 s).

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
| `bonsai_pf_overlay*.hpp` | overlay switch, dispatcher words and tables (copied by `make engine` in `FLM_Xclbin/Bonsai/prefill_overlay`) |
| `bonsai_npu.cpp` | the engine |

Package: `model.q4nx` from FLM_Q4NX_Converter (`-f bonsai-8b`): linears and lm_head in 32 x 256
blocks of 1152 bytes, lm_head padded to 155,648 rows (pad rows give logits of exactly 0; only the
first 151,669 are returned), embedding `model.embed_tokens.q1_0` decoded one row per token.

Test harness: `src/test/bonsai_npu/bonsai_run` (token ids in, logits / timings out).
