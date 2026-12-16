<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# qwen3_5vl_npu for aie4 (Qwen3.5-2B and -4B, text + vision)

FastFlowLM's `qwen3_5vl_npu` class (family `qwen3.5`) on the aie4 NPU:
`libqwen3_5vl_npu_aie4.so` / `qwen3_5vl_npu_aie4.dll`. flm loads it on
aie4 silicon and calls `flm_engine_create`. One library serves two sizes:
the constructor reads config.json's `hidden_size` (2048: 2B, 2560: 4B) and
refuses any other, or a config whose other numbers differ from that size's.

## The models (config.json, flat; `qwen3_5vl_spec.hpp` holds every number)

| | 2B | 4B |
|---|---|---|
| layers (full attention: (l + 1) % 4 == 0) | 24 (6 full) | 32 (8 full) |
| D | 2048 | 2560 |
| MLP I (SwiGLU) | 6144 | 9216 |
| full attention q / kv heads (head 256) | 8 / 2 | 16 / 4 |
| linear attention qk / v heads (128) | 16 / 16 | 16 / 32 (v head h uses qk head h / 2) |
| vision merger out | 2048 | 2560 |
| FLM model folder | Qwen3.5-2B-NPU3 | Qwen3.5-4B-NPU3 |
| images name | Qwen3.5-2B-dev04 | Qwen3.5-4B-dev04 |

Both:
- vocab 248320, RMSNorm eps 1e-6, norms stored as 1 + w (the converter's).
- Full attention: output gate (q_proj rows [q | gate]), q / k RMSNorm, M-RoPE on 64
  of 256 dims (theta 1e7, interleaved t / h / w per frequency).
- Linear attention (Gated DeltaNet): conv1d 4 taps, state S fp32.
- Tied embedding: kept on the host as the GGUF's Q6_K blocks (a row dequantized per
  token); lm_head is Q4_K (the converter re-quantized it).
- Vision: 24 ViT blocks (1024, 16 heads of 64, MLP 4096, GELU tanh), 2 x 2 patch
  merger to D. `vision_weight.q4nx` beside `model.q4nx`; without it the engine is text only.

## One library, two sizes

The ops of a size are built at its numbers, and the two sizes' ops share names
and namespaces. So `qwen3_5vl_size.cpp` (the engine) is compiled once a size, with
`QWEN3_5VL_SIZE` picking the spec's numbers, inside namespace `qwen3_5vl_2b` or
`qwen3_5vl_4b`, against `ops/common` + `ops/<size>`; the two never meet in the link.
`qwen3_5vl_npu.cpp` (FLM's class) holds no model number: it asks each size's
`create()` and forwards every call to the one that took the config.

| ops | packages | built from |
|---|---|---|
| mm, vision_attn | `ops/common` | `config/common` (the same numbers for both) |
| mvm, attn_fused, gdn_decode, qk_norm_rope, attn_prefill, conv1d, gdn_prefill, rms_gated, rms_add, dqmm | `ops/2b`, `ops/4b` | `config/2b`, `config/4b` |

Every op comes from `aie4-launchlib/std_ops`, the op library every engine shares (since 2026-11-16; the
Qwen3.6 engine runs the same ops at its numbers). `gdn_decode` and `gdn_prefill` take 1 or 2 v heads a q, k head (2B: 16 / 16, 4B: 32 / 16).

Each size's images folder (`images/<its name>`) gets `ops/common` + `ops/<size>`.

## Files

| file | what |
|---|---|
| `qwen3_5vl_spec.hpp` | every model number (shared, then per size), `is_full(layer)`, the shortcuts |
| `qwen3_5vl_layout.hpp` | kv rows, rope spare rows, the embedding's Q6_K row |
| `qwen3_5vl_engine.hpp` | what FLM's class sees of a size: the engine interface, the saved state, the two `create()` |
| `qwen3_5vl_size.cpp` | one size's engine (built once a size): config check, image payload -> tokens + M-RoPE positions |
| `engine/qwen3_5vl_model.hpp` | weights, tables, caches (the device layout), rope table, embedding, npu manager |
| `engine/qwen3_5vl_decode.hpp` | the decode runlist |
| `engine/qwen3_5vl_prefill.hpp` | one runlist per chunk size |
| `engine/qwen3_5vl_vision.hpp` | the vision tower (dynamic calls + host steps) |
| `engine/qwen3_5vl_context.hpp` | length, rope offset, checkpoint / saved states |
| `qwen3_5vl_npu.cpp` | FLM's class (picks the size), the state table, `flm_engine_create` |
| `config/<set>/<op>.toml` | each op's numbers (empty for the std ops); `make copy` builds `../build/qwen3_5vl_npu/ops/<set>/` |
| `test/test_flm.cpp`, `test/test_load.cpp` | the tests below (not shipped) |
| `test/*_ids.txt`, `test/tok.py`, `test/make_image.py` | the tests' inputs, for both sizes (one tokenizer) |
| `test/run_tests.sh`, `test/serve_*_req.json` | every test of a size in one run; flm serve requests (see Sources) |
| `tools/` | the CPU reference and the table checks, both sizes (see Sources) |
| `docs/Qwen3.5-2B/`, `docs/Qwen3.5-4B/` | the contracts the engine was built to (see Sources) |

## Calls

Decode, one runlist a token: 5 calls a layer + 1 (2B 121, 4B 161):

| linear layer (2B 18, 4B 24) | full layer (2B 6, 4B 8) |
|---|---|
| mvm norm + qkv \| z (2B 6144 \| 2048, 4B 8192 \| 4096) | mvm norm + q \| gate \| k \| v (2B 5120, 4B 10240) |
| gdn_decode (z in the qkvz row at Z_OFFSET = LIN_QKV) | attn_fused (program attn_fused_s) |
| mvm out_proj | mvm o_proj |
| mvm_glu norm + gate \| up + SiLU-mul | same |
| mvm down | same |

then mvm norm + lm_head.

Prefill, chunk sizes L 2048 1024 512 256 128 64 32 16, one runlist a layer and one of the final norm + lm_head a size
(a host step between the layers: the conv state of a padded chunk). A prompt runs as steps from the front: a chunk, a
decoded token or a padded last chunk (the rest, at least 3 tokens, in a larger size), by a DP over the measured chunk
times (`kChunkMs`, `kDecodeMs` a size in `qwen3_5vl_size.cpp`); a full 2048 chunk first whenever the rest has one (4096
tokens: 2 x 2048). A padded chunk: the rows after `valid` repeat the last token; `gdn_prefill` takes the valid rows
(word `ABW_VALID` of each linear layer's `ab_w`), the host sets the conv state from the last 3 valid qkv rows after
each linear layer, row valid - 1 goes to row L - 1 for the final norm. A layer's calls:

| linear layer (11 calls) | full layer (8 calls) |
|---|---|
| rms_add (+ residual) | rms_add (+ residual) |
| dqmm qkv | dqmm q \| gate \| k \| v |
| dqmm z | qk_norm_rope (rope_per_chunk) |
| dqmm_ab alpha \| beta (bf16 panel [D / 256][8][64][32], made at load) | attn_prefill (program attn_prefill_row; pos and key blocks in a header block) |
| conv1d | dqmm o_proj |
| gdn_prefill | rms_add (+ residual) |
| rms_gated | MLP: dqmm gate \| up with GLU (silu(gate) up), dqmm down |
| dqmm out_proj | |
| rms_add (+ residual) | |
| MLP as on the right | |

A projection is one call `dqmm::linear_metadata(K, L, N, glu, x, w, y)` on the Q4_K weights that decode's mvm
reads too; dqmm picks its program by K, L, N and glu (K above X_K: the streamed-K program).

then mvm norm + lm_head of row L - 1.

Every prefill chunk reads its rope rows from the spare rows after kv_rows (the
host copies them from the table, mixing t / h / w for image tokens): text and
image chunks share one runlist. A decoded image token gets its row at kv_rows.

Vision, per image (S patches, rows R = 256 .. 4096): patch embed (mm), +
pos_embed (host, bilinear), per block LayerNorm (host), qkv (mm), rope +
pack (host), vision_attn (program vision_attn_row), proj (mm), residual + LayerNorm (host), fc1 + GELU,
fc2 (mm), residual (host); merger LayerNorm (host), fc1 + GELU, fc2
(mm). The NPU calls are dynamic apps, one set per R (the attention: one app per key block count).

## Build

The toolchain (Linux only): `../MLIR_AIE_SETUP.md` (public mlir-aie `main` + Peano
wheels, `~/setup.sh`). Nothing compiled is in git: `make copy` makes the op packages
in `../build/qwen3_5vl_npu/ops/` and copies the programs into FastFlowLM (where git
ignores them). The packages get the library and the images from CI, built from this
folder by Build and Test's `devkit-aie4` job (`.github/workflows/devkit-aie4.yml`).

Linux:

```bash
cd flm-dev-kit/aie4-launchlib/qwen3_5vl_npu
make -C ../../FLM_DLL/detail/q4nx      # libq4_npu_eXpress.so (FLM_DLL/build/lib), once
make copy                # the op packages (AIE toolchain, one aiecc at a time), then
                         # src/xclbins/images/Qwen3.5-{2B,4B}-dev04 in this FastFlowLM
                         # CONFIG_SETS=4b: only the 4B's text ops (8 ops, about 7 min)
make -j8 all             # ../build/lib/libqwen3_5vl_npu_aie4.so, against the same packages' headers
make install             # the .so into src/lib/xrt (and the images again)
```

Windows (no AIE toolchain): run `make copy` on Linux, copy its
`build/qwen3_5vl_npu/ops` folder to the same place here (or point at it), then either

```powershell
cmake -S . -B ..\build\qwen3_5vl_npu\msvc -A x64 [-DQWEN3_5VL_OPS_DIR=<ops folder>]
cmake --build ..\build\qwen3_5vl_npu\msvc --config Release --target flm_install
```

or GNU make after `. C:\dev\flm-devenv.ps1`: `make all` / `make install` (`OPS_BUILD=<ops folder>`).
Both write `qwen3_5vl_npu_aie4.dll` + `.lib`. The images come from the Linux `make copy`
(`make images` copies them into FastFlowLM from an ops folder).

The library and images have the names flm looks for (`qwen3_5vl_npu_aie4`,
`Qwen3.5-{2B,4B}-dev04`): the variables at the top of the Makefile and `qwen3_5vl_spec.hpp`'s
`images_name`. The images names keep `-dev04` until every prebuilt engine is rebuilt with
new ones (FastFlowLM's model_list `name`, the model folder, is `Qwen3.5-{2B,4B}-NPU3`).

## Tests and numbers (2026-11-13, model folders `qwen3_5_2b_r2-aie4`, `qwen3_5_4b_r2-aie4`)

`SIZE=2b|4b` picks the size the tests run (default 2b); MODEL_DIR must be that size's folder.

```bash
M="SIZE=4b MODEL_DIR=<model folder>"; T=$PWD/test; B=../build/qwen3_5vl_npu
make flm_test $M FLM_TEST="gen --tokens 30" PROMPT_IDS=$T/short_ids.txt
make flm_test $M FLM_TEST="gen --prompt 1000 --tokens 60" PROMPT_IDS=$T/long_ids.txt
make flm_test $M FLM_TEST="prefill --prompt 100"   # also "prefill --prompt 2100", state, grow, multiturn
IOUT=$B/pixels python3 -I test/make_image.py                             # 28 28
make flm_test $M FLM_TEST="image --tokens 40" PROMPT_IDS=$T/image_ids.txt PIXELS=$B/pixels.bin GRID="28 28"
make load_test $M PROMPT_IDS=$T/short_ids.txt   # after FastFlowLM's aie2p libqwen3_5vl_npu.so
MODEL_DIR=<model folder> python3 -I test/tok.py dec <ids>             # greedy ids -> text (pip tokenizers)
```

Both sizes, the same library:

| test | 2B | 4B |
|---|---|---|
| gen, "What is the capital of France?" | "The capital of France is Paris." | same |
| gen, 483-token story + "summarize" | a correct two-sentence summary | "...an old fisherman named Tomas who lives in a small seaside village. Every morning, he rows his small boat out..." |
| prefill (100 / 2100 random tokens vs decode) | cos 0.99994 / 0.99994, same argmax | cos 0.99995 / 0.99992, same argmax |
| state (read / write / write_kv / checkpoint) | 4 / 4 bit-exact | 4 / 4 bit-exact |
| grow 4096 -> 8192 mid-conversation | 8 / 8 steps bit-exact | 8 / 8 steps bit-exact |
| multiturn (turn 2 on the live context vs one prefill) | cos 0.99991, same argmax | cos 0.99992, same argmax |
| load_test (aie2p library loaded first) | state_estimate_bytes 19,832,832, round trip bit-exact | 52,297,728, round trip bit-exact |
| image 448 x 448 (red circle, yellow square on blue) | "A red circle and a yellow square are placed on a blue background." | same |
| image 320 x 576, "where is the circle" | "The red circle is on the right side of the image, and the yellow square is on the left side." | same |
| image 128 x 128, tokens across a chunk and the decoded tail | "two distinct colors: Blue ..." | same |
| wide image again (soak) | 11 / 12 (one hang, see Open); after the fix 60 / 60 | 9 / 9 |

| number | 2B | 4B |
|---|---|---|
| decode (context 8192; 32768 the same) | 13.2 - 13.7 ms a token | 25.2 - 26.8 ms a token |
| prefill 128 / 512 / 2048 | 1305 / 2440 / 2790 tok/s (98 / 210 / 735 ms) | 454 / 699 - 774 / 848 tok/s (282 / 661 - 732 / 2416 ms) |
| load (weights + 558 kernels, ELF) | 8.3 - 16.1 s | 10.0 - 13.3 s |
| image 28 x 28 patches + 217-token prompt (tower included) | 0.6 - 1.0 s | 1.16 s |

2026-11-19 (padded last chunk, the 2048-first rule, every op rebuilt on the current std_ops: single uC, the mvm fix;
the control ELF from the launch library, no aiebu), `flm bench qwen3.5:<size> -c 4096`, prompts of about 1k / 2k / 4k
tokens:

| | 2B | 4B |
|---|---|---|
| TTFT 1k / 2k / 4k | 0.189 / 0.362 / 0.708 s | 0.479 / 0.930 / 1.853 s |
| prefill 1k / 2k / 4k | 5348 / 5515 / 5627 tok/s | 2075 / 2118 / 2122 tok/s |
| decode | 79 - 81 tok/s | 39 - 40 tok/s |
| load (288 kernels) | 4.9 s | 6.1 s |

Before the padded chunk (2026-11-19, the ladder of sizes): TTFT 2B 0.258 / 0.492 / 0.787 s, 4B 0.612 / 1.189 /
2.012 s.

On the shared std_ops (2026-11-17, `flm_test`, one run each, not a bench): decode 13.1 - 13.4 ms (2B), 24.6 - 26.6 ms
(4B) a token; a 483-token prompt 2479 tok/s (2B), 1120 tok/s (4B) with gdn_prefill (2248 - 2271 / 985 - 993 with the
old gdn_prefill_group); image 28 x 28 + 217 tokens 318 ms (2B), 536 ms (4B); gen, prefill (cos 0.9996 / 0.9998) and image (both sizes: "A red circle and a yellow square
... on a blue background.") PASS.

The 4B decode is the sum of its ops' times (the kernel stage's: about 24.5 ms for
32 layers and the head). What is not checked: logits against the upstream model (no CPU model of the
whole graph here); the internal checks above and coherent answers stand for it.

## Open

- The image tests above feed the payload directly; through flm, config.json's
  `vision_config` carries the `QWEN3_5_*` preprocessing keys (`FLM_Q4NX_Converter/tools/qwen35_aie_next/make_folder.py`).
- An image takes at most 4096 patches (1024 tokens); larger throws in prefill.
- The tower uses mm's tanh GELU (HF: erf; < 1e-3 apart).
- Fixed 2026-11-13: the one ERT_CMD_STATE_TIMEOUT in 21 wide-image runs (2B; uC 0 in
  `wait_tcts tile_0_0, shim_s2mm_1` = the control-packet answers of column 0, in
  `k281_silu_mul..._then_q4k_dequant...`, the p128 runlist's call 32 after the tower) was
  npu_utils' warm call at run 8 of an XRT 24-run chain, the Windows hang of
  `internal notes`, which happens on Linux too. npu_utils now makes
  calls 24k + 8 chain_starts on Linux as well. Tower + p128 in a loop: before 1 hang in
  ~580 loops (same uC report), after 0 in 1000; mix3 on Linux 8 / 8 seeds hung, 0 / 8 with the rule.

## Sources

Everything the engine was made from lives in the repo (2B: 2026-11-12, workflow run qwen3_5_2b_r2;
4B: 2026-11-13, run qwen3_5_4b_r2, derived from the 2B's: same graph, ops and layouts, the 4B's numbers).

| what | where |
|---|---|
| the contracts: graph, weights, precision, the request | `docs/Qwen3.5-<size>/graph.md`, `weights.md`, `precision.md`, `request.md` (the 4B's graph.md section 15: what changed from the 2B) |
| how each op is called at a size's numbers, and its test | `docs/Qwen3.5-<size>/ops/*.md` |
| the op configs as the ops were tested | `docs/Qwen3.5-<size>/op_configs/*.toml`: the ones the engine uses equal `config/common` and `config/<size>` (less the comment lines); `attn.toml` and `rms_add.toml` only feed the attn_prefill and mvm tests |
| CPU reference (numpy) and its check against transformers, one script for both sizes (`QWEN35_SIZE` / the size argument, default 2B) | `tools/reference.py`, `tools/check_reference.py` |
| the weight list and the precision / weights table check | `tools/list_weights.py`, `tools/check_tables.py` |
| test inputs | `test/*_ids.txt` (chat-templated prompts; image ones hold the pad ids), `test/make_image.py` (pixels), `test/tok.py` |
| flm serve requests (after `make install`) | `test/serve_long_req.json` (2783-token prompt), `test/serve_image_req.json` (448 x 448 PNG), `test/serve_turn2_req.json` (a second turn: hits the prefix cache): `curl -s localhost:52625/v1/chat/completions -H 'Content-Type: application/json' -d @test/serve_long_req.json`. They name `qwen3.5:2b`; for the 4B: `sed 's/qwen3.5:2b/qwen3.5:4b/' test/serve_long_req.json \| curl ... -d @-` |
| every engine test of a size, one log each | `MODEL_DIR=<folder> test/run_tests.sh 2b\|4b [test ...]` (makes the three test images with `test/make_image.py`; logs in `../build/qwen3_5vl_npu/test_logs`) |
| the model folder (q4nx, config, tokenizer) and its check (the aie4 converter mode is not in the dev kit's converter yet) | `FLM_Q4NX_Converter/convert.py -p aie_next -f qwen3.5-2B` (or `qwen3.5-4B`), `FLM_Q4NX_Converter/tools/qwen35_aie_next/` (its README: both sizes) |

```bash
cd aie4-launchlib/qwen3_5vl_npu
P=../../FLM_Q4NX_Converter/venv/bin/python     # numpy, torch, gguf
# modeling_qwen3_5.py of transformers 46b887d9 (once):
curl -sLo <dir>/modeling_qwen3_5.py https://raw.githubusercontent.com/huggingface/transformers/46b887d9705c6107cec7ed3335cd63cf93f33a23/src/transformers/models/qwen3_5/modeling_qwen3_5.py
$P -I tools/check_reference.py <dir>/modeling_qwen3_5.py 2B     # Qwen3.5-2B: 33/33 PASS (4B: the same)
$P -I tools/list_weights.py --size 2B --gguf <qwen3.5-2b-q4-k-m.gguf> | grep -c '^| [0-9]'   # 632 (4B: 738)
python3 -I tools/check_tables.py 2B                                # 618 rows checked; missing [] precision differs [] (4B: 724)
```
