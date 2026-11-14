# qwen3_5vl_npu for aie_next (Qwen3.5-2B, text + vision)

FastFlowLM's `qwen3_5vl_npu` class (family `qwen3.5`) on the aie_next NPU:
`libqwen3_5vl_npu_aie_next.so` / `qwen3_5vl_npu_aie_next.dll`. flm loads it on
aie_next silicon and calls `flm_engine_create`. It serves Qwen3.5-2B only: the
ops are built at the 2B's numbers, and the constructor refuses another
config.json.

## The model (config.json, flat; `qwen3_5vl_spec.hpp` holds every number)

- 24 layers. Layer l is full attention when (l + 1) % 4 == 0 (3 7 11 15 19 23),
  else linear attention (Gated DeltaNet). Each layer ends with a SwiGLU MLP (I 6144).
- D 2048, vocab 248320, RMSNorm eps 1e-6, norms stored as 1 + w (the converter's).
- Full attention: 8 q heads, 2 kv heads, head 256, output gate (q_proj rows
  [q | gate]), q / k RMSNorm, M-RoPE on 64 of 256 dims (theta 1e7, interleaved
  t / h / w per frequency).
- Linear attention: 16 qk heads and 16 v heads of 128, conv1d 4 taps, state S fp32.
- Tied embedding: kept on the host as the GGUF's Q6_K blocks (a row dequantized per
  token); lm_head is Q4_K (the converter re-quantized it).
- Vision: 24 ViT blocks (1024, 16 heads of 64, MLP 4096, GELU tanh), 2 x 2 patch
  merger to 2048. `vision_weight.q4nx` beside `model.q4nx`; without it the engine is text only.

## Files

| file | what |
|---|---|
| `qwen3_5vl_spec.hpp` | every model number, `is_full(layer)`, the shortcuts |
| `qwen3_5vl_layout.hpp` | kv rows, rope spare rows, the embedding's Q6_K row |
| `engine/qwen3_5vl_model.hpp` | weights, tables, caches (the device layout), rope table, embedding, npu manager |
| `engine/qwen3_5vl_decode.hpp` | the decode runlist |
| `engine/qwen3_5vl_prefill.hpp` | one runlist per chunk size |
| `engine/qwen3_5vl_vision.hpp` | the vision tower (dynamic calls + host steps) |
| `engine/qwen3_5vl_context.hpp` | length, rope offset, checkpoint / saved states |
| `qwen3_5vl_npu.cpp` | FLM's class, image payload -> tokens + M-RoPE positions, state table, `flm_engine_create` |
| `config/<op>.toml` | each op's numbers (empty for the std ops); `make copy` builds `pkg/` |
| `test/test_flm.cpp`, `test/test_load.cpp` | the tests below (not shipped) |
| `test/*_ids.txt`, `test/tok.py`, `test/make_image.py` | the tests' inputs (see Sources) |
| `tools/` | the CPU reference and the table checks (see Sources) |
| `docs/Qwen3.5-2B/` | the contracts the engine was built to (see Sources) |

## Calls

Decode, one runlist of 121 calls a token:

| linear layer (18) | full layer (6) |
|---|---|
| mvm norm + qkv 6144 \| z 2048 | mvm norm + q \| gate \| k \| v 5120 |
| gdn_decode_group | attn_fused |
| mvm out_proj | mvm o_proj |
| mvm_glu norm + gate \| up + SiLU-mul | same |
| mvm down | same |

then mvm norm + lm_head.

Prefill, one runlist per chunk size L in 2048 1024 512 256 128 64 32 16 (a prompt
runs as the largest chunks that fit; the rest, under 16 tokens, through decode):

| linear layer (17 calls) | full layer (13 calls) |
|---|---|
| rms_norm (+ residual) | rms_norm (+ residual) |
| q4k_dequant + gemm qkv | q4k_dequant + gemm q \| gate \| k \| v |
| q4k_dequant + gemm z | qk_norm_rope (rope_per_chunk) |
| gemm alpha \| beta (bf16 weight [64][2048], made at load) | attn_prefill |
| conv1d | q4k_dequant + gemm o_proj |
| gdn_prefill_group | rms_norm (+ residual) |
| rms_gated | MLP: q4k_dequant + gemm gate \| up, silu_mul (panel 32), q4k_dequant + gemm down |
| q4k_dequant + gemm out_proj | |
| rms_norm (+ residual) | |
| MLP as on the right | |

then mvm norm + lm_head of row L - 1.

Every prefill chunk reads its rope rows from the spare rows after kv_rows (the
host copies them from the table, mixing t / h / w for image tokens): text and
image chunks share one runlist. A decoded image token gets its row at kv_rows.

Vision, per image (S patches, rows R = 256 .. 4096): patch embed (vision_mm), +
pos_embed (host, bilinear), per block LayerNorm (host), qkv (vision_mm), rope +
pack (host), vision_attn, proj (vision_mm), residual + LayerNorm (host), fc1 + GELU,
fc2 (vision_mm), residual (host); merger LayerNorm (host), fc1 + GELU, fc2
(vision_mm). The NPU calls are dynamic apps, one set per R.

## Build

```bash
cd FLM_DLL/detail/aie_next/qwen3_5vl_npu
make copy NPU_PLATFORM=aie_next      # developers: the op packages into pkg/ (AIE toolchain, one aiecc at a time)
make -j8 NPU_PLATFORM=aie_next all   # the .so and build/aie_next/lib/images/Qwen3.5-2B-NPU2-dev04
make NPU_PLATFORM=aie_next install FLM_REPO=<FastFlowLM>
```

Windows: the Makefile's Windows branch (MSVC, from the committed `pkg/`).
`workflow/plugin/skills/engine-assembly/wincheck.sh` passes; the real MSVC build is untested here.

## Tests and numbers (2026-11-12, model folder `qwen3_5_2b_r2-aie_next`)

```bash
M=MODEL_DIR=<model folder>; T=$PWD/test; B=../../../build/qwen3_5vl_npu
make NPU_PLATFORM=aie_next flm_test $M FLM_TEST="gen --tokens 30" PROMPT_IDS=$T/short_ids.txt
make NPU_PLATFORM=aie_next flm_test $M FLM_TEST="gen --prompt 1000 --tokens 60" PROMPT_IDS=$T/long_ids.txt
make NPU_PLATFORM=aie_next flm_test $M FLM_TEST="prefill --prompt 100"   # also "prefill --prompt 2100", state, grow, multiturn
IOUT=$B/pixels python3 -I test/make_image.py                             # 28 28
make NPU_PLATFORM=aie_next flm_test $M FLM_TEST="image --tokens 40" PROMPT_IDS=$T/image_ids.txt PIXELS=$B/pixels.bin GRID="28 28"
make NPU_PLATFORM=aie_next load_test $M PROMPT_IDS=$T/short_ids.txt   # after FastFlowLM's aie2p libqwen3_5vl_npu.so
MODEL_DIR=<model folder> python3 -I test/tok.py dec <ids>             # greedy ids -> text (pip tokenizers)
```

| test | result |
|---|---|
| gen, "What is the capital of France?" | "The capital of France is Paris." |
| gen, 483-token story + "summarize" | a correct two-sentence summary |
| prefill (100 and 2100 random tokens vs decode) | cos 0.99994, same argmax |
| state (read / write / write_kv / checkpoint) | bit-exact |
| grow 4096 -> 8192 mid-conversation | bit-exact, 8 steps |
| multiturn (turn 2 on the live context vs one prefill) | cos 0.99991, same argmax |
| load_test (aie2p library loaded first) | state table bit-exact round trip, same tokens |
| image 448 x 448 (red circle, yellow square on blue) | "A red circle and a yellow square are placed on a blue background." |
| image 320 x 576, "where is the circle" | "The red circle is on the right side of the image, and the yellow square is on the left side." |
| image tokens across a chunk and the decoded tail | coherent colors |
| soak: 5 x prefill + 5 x gen (chunks 64, 32, 16) | 10 / 10 |

| number | value |
|---|---|
| decode | 13.2 - 13.7 ms a token (context 8192 and 32768) |
| prefill 128 / 512 / 2048 | 1305 / 2440 / 2790 tok/s (98 / 210 / 735 ms) |
| load (weights + 558 kernels, ELF) | 8.4 - 13.5 s |
| image 28 x 28 patches + 217-token prompt | 0.6 - 0.8 s prefill (tower included) |

What is not checked: logits against the upstream model (no CPU model of the
whole graph here); the internal checks above and coherent answers stand for it.

## Open

- The image tests above feed the payload directly; through flm, config.json's
  `vision_config` carries the `QWEN3_5_*` preprocessing keys (`make_folder.py`, below).
- An image takes at most 4096 patches (1024 tokens); larger throws in prefill.
- The merger uses vision_mm's tanh GELU (HF: erf; < 1e-3 apart).

## Sources

Everything the engine was made from lives in the repo (2026-11-12, workflow run qwen3_5_2b_r2).

| what | where |
|---|---|
| the contracts: graph, weights, precision, the request | `docs/Qwen3.5-2B/graph.md`, `weights.md`, `precision.md`, `request.md` |
| how each op is called at the 2B's numbers, and its test | `docs/Qwen3.5-2B/ops/*.md` |
| the op configs as the ops were tested | `docs/Qwen3.5-2B/op_configs/*.toml`: the 10 the engine uses equal `config/` (less its 3 comment lines); `attn.toml` and `rms_add.toml` only feed the attn_prefill and mvm tests |
| CPU reference (numpy) and its check against transformers | `tools/reference.py`, `tools/check_reference.py` |
| the weight list and the precision / weights table check | `tools/list_weights.py`, `tools/check_tables.py` |
| test inputs | `test/*_ids.txt` (chat-templated prompts; image ones hold the pad ids), `test/make_image.py` (pixels), `test/tok.py` |
| flm serve requests (after `make install`) | `test/serve_long_req.json` (2783-token prompt), `test/serve_image_req.json` (448 x 448 PNG): `curl -s localhost:52625/v1/chat/completions -H 'Content-Type: application/json' -d @test/serve_long_req.json` |
| the model folder (q4nx, config, tokenizer) and its check | `FLM_Q4NX_Converter/convert.py -p aie_next -f qwen3.5-2B`, `FLM_Q4NX_Converter/tools/qwen35_aie_next/` |

```bash
cd FLM_DLL/detail/aie_next/qwen3_5vl_npu
P=../../../../FLM_Q4NX_Converter/venv/bin/python     # numpy, torch, gguf
# modeling_qwen3_5.py of transformers 46b887d9 (once):
curl -sLo <dir>/modeling_qwen3_5.py https://raw.githubusercontent.com/huggingface/transformers/46b887d9705c6107cec7ed3335cd63cf93f33a23/src/transformers/models/qwen3_5/modeling_qwen3_5.py
$P -I tools/check_reference.py <dir>/modeling_qwen3_5.py        # 33/33 PASS
$P -I tools/list_weights.py --gguf <qwen3.5-2b-q4-k-m.gguf> | grep -c '^| [0-9]'   # 632
python3 -I tools/check_tables.py                                   # 618 rows checked; missing [] precision differs []
```
