# Port worklist: what is left for the aie2p machine

This is the to-do list for finishing the port of the dev kit's kernel builds
to upstream mlir-aie (AIE2P / NPU2). Everything that could be done without an
NPU2 is done. What is left needs either a kernel rework or a test on the NPU.

## Where things stand

The "Dev-kit xclbins" CI run in `all` mode,
[50441735729](https://github.com/ROCm/FastFlowLM/actions/runs/50441735729),
tried all 293 builds and passed.

- **281 builds are ported** (`upstream_ported.json`). They build on upstream
  mlir-aie with Peano main, and all pass `tools/rtp/verify_rtp.py`: in that
  run, 0 RTPs moved and 0 builds were left unchecked. The next section says
  how many of them were compared with an engine.
- **12 builds are not ported.** They are listed below.

An **RTP** (run-time parameter) is a small buffer the host writes at a fixed
address on a core. The engines in `FLM_DLL` hard-code those addresses, so a
kernel change that moves one breaks the model with no error. Check every
build you touch with `verify_rtp.py`, and keep `rtp_addresses.lock.txt` in
step.

To see only what is left, run "Dev-kit xclbins" by hand with mode
`unported`. It skips the 281 ported builds and builds these 12, as report
only. Its report job sorts them into groups.

## How well each ported build is checked

All 281 ported builds are in `upstream_ported.json`. `verify_rtp.py` gave
each one of three verdicts in the final run:

| Verdict | Builds | What it means |
|---|---:|---|
| VERIFIED | 195 | RTP addresses compared with the engine that uses the build: all match |
| NO-ENGINE | 54 | Has RTPs, but no engine in the RTP map loads it, so nothing was compared |
| NO-RTPS-EXPECTED | 32 | Has no RTP buffer, and a written reason says so: nothing to check |

NO-ENGINE and NO-RTPS-EXPECTED builds are ported like the rest. Many
NO-ENGINE builds are leaf designs of a `.switches` file or an overlay whose
parent build is VERIFIED. One known gap: the RTP map does not read
`FLM_Pybind/`, so a SmolVLA piece loaded only from there says NO-ENGINE even
if that engine uses it. If a model starts loading one of these builds,
record its RTPs in the map or in `tools/rtp/pins.override.json` first.

None of the builds ported in this round has run on an NPU yet. CI proves
they build and keep their RTPs, not that they compute the right answer.
Section 5 lists the changes to test first.

<details><summary>The 54 NO-ENGINE builds</summary>

- `Dequant_Q8_0_w128x512_chunk_reorder`
- `Dequant_mix_MM`
- `Dequant_mix_MM_512`
- `Dequant_mix_chunk_reorder`
- `GPTOSS_gpt_prefill_attn_v1_884_npu_bin`
- `GPTOSS_gpt_prefill_attntion_npu_bin`
- `Gemma3_prefill_attention_DH256_GEMMA3_4B`
- `Gemma3_prefill_attention_DH256_GEMMA3_4B_BFP`
- `Gemma3_prefill_attention_DH256_GEMMA3_4B_BFP_RNE`
- `Gemma3_small_gemma_text_prefill_attention`
- `Gemma4_12B_QAT_causal_attention_decoding`
- `Gemma4_12B_QAT_sliding_attention_decoding`
- `Gemma4_attention_decoding`
- `Hy_MT2_1.8B_attention_prefill`
- `LiquidAI_lfm_attn_npu_bin`
- `MiniCPM_V_BF16_vision_mm_c`
- `MiniCPM_V_Q80_bfp16_mm`
- `MiniCPM_V_Q80_gated_attention_prefill_chunked`
- `MiniCPM_V_Q80_vision_attn_kv`
- `MiniCPM_V_Q80_vision_mm_p`
- `MiniCPM_V_Q80_vision_mm_p2`
- `Nanbeige_prefill_attention`
- `Non_linear`
- `Qwen3_6_MM_256_512`
- `Qwen3_6_MM_512_1024`
- `Qwen3_6_attention_decoding`
- `Qwen4_vision_attention`
- `SMOLVLA_expert_attn`
- `SMOLVLA_expert_mm`
- `SMOLVLA_text_884`
- `SMOLVLA_text_attn`
- `SMOLVLA_text_mm`
- `SMOLVLA_vision_attn`
- `SMOLVLA_vision_attn32`
- `SMOLVLA_vision_mm_884`
- `SMOLVLA_vision_mm_888`
- `Whisper_encoder_attention_884`
- `cohere_asr_attention`
- `cohere_asr_bnorm`
- `cohere_asr_dec_rows`
- `cohere_asr_gemm_bf16`
- `cohere_asr_melfe`
- `cohere_asr_rowops`
- `cohere_asr_subsample`
- `conv1d`
- `dequant_mm_Q4_1_256x512x512`
- `dequant_mm_Q4_1_512x512x512`
- `dequant_mm_Q4_1_6col`
- `generic_decoding_layer_HUNYUAN_DENSE_1_8B`
- `generic_decoding_layer_QWEN3_ASR_1_7B`
- `minicpm_ocr_conv1d_prefill`
- `minicpm_ocr_dequant_mm`
- `minicpm_ocr_vision_attn`
- `minicpm_ocr_vision_mm`

</details>

<details><summary>The 32 NO-RTPS-EXPECTED builds</summary>

- `Dequant_Q4_0_w128x512`
- `Dequant_Q4_1_w128x512`
- `Dequant_Q4_1_w128x512_chunk_reorder`
- `Flint_lm_head_npu_bin`
- `GPTOSS_gpt_dequant_q4_1_npu_bin`
- `GPTOSS_gpt_lm_head_npu_bin`
- `Gemma3_small_gemma_text_dequant_npu_bin`
- `Gemma3_small_gemma_text_lm_head_npu_bin`
- `Gemma4_12B_QAT_dequant`
- `Hy_mem_30BA3B_lm_head_npu_bin`
- `Inkling2_lm_head`
- `Inkling2_lm_head8`
- `LiquidAI_lfm3_lm_head_8_LFM3_1_7B`
- `LiquidAI_lfm_lm_head_npu_bin`
- `MiniCPM5_lm_head_npu_bin`
- `Qwen3_5_lm_head8`
- `Qwen3_5_lm_head_npu_bin_QWEN3_5_0_8B`
- `Qwen3_5_lm_head_npu_bin_QWEN3_5_2B`
- `Qwen3_5_lm_head_npu_bin_QWEN3_5_4B`
- `Qwen3_5_lm_head_npu_bin_QWEN3_5_4B_Q4K`
- `Qwen3_5_lm_head_npu_bin_QWEN3_5_9B`
- `Qwen3_8_dequant_q4k`
- `Qwen3_8_gate_delta_net_verify`
- `Qwen3_8_lm_head_8`
- `Qwen3_8_lm_head_npu_bin`
- `VisionAttention_hostWindowAttention_while_array_QWEN2_5-VISION-WINDOW`
- `VisionAttention_hostWindowAttention_while_array_QWEN3_5-OMNI-VISION-WINDOW`
- `Whisper_encoder_dequant`
- `Whisper_whisper_lm_head_npu_bin`
- `Whisper_whisper_medium_lm_head_npu_bin`
- `cohere_asr_align`
- `parakeet_tdt_dec_loop_g1`

</details>

## 1. Stack overflow: 7 builds

`aiecc` measures each core's stack and stops the build when it is too small.
Never use the old Peano to get round it. Read `UPSTREAM_PORT.md` §6.2 to §6.5
first.

| Build | Declares | Needs | Notes |
|---|---:|---:|---|
| `dequant_mm_bfp16_acc16_512x1024_TEXT` | 2048 | 2112 | 2816 bytes free, but the pinned RTPs (5376, 5440) split them. Move the stack above them with `stack_address` (§6.4). |
| `dequant_mm_bfp16_acc16_512x1024_SHARE` | 2048 | 2304 | The tile is full (buffers take 63488 bytes). Make `dq_half2` spill less, or free 256 bytes of buffer (§6.5). |
| `LiquidAI_d1q_switches` | 2048 | 2112 | Same numbers as TEXT. Probably the same dequant kernel: fix that first. |
| `Qwen3_5_prefill_switches_acc16` | 2048 | 2112 | Same as above. |
| `Qwen3_5_prefill_switches_acc16s` | 2048 | 2304 | Same numbers as SHARE. |
| `Gemma4_12B_QAT_attention_DH_256_prefill` | 3072 | 3712 | Its RTP pins are already in place. |
| `Bonsai_prefill_overlay` | 4096 | 4416 | `aiecc` adds up the stacks of both ops on one core; the unit's own `check_stack.py` measures each op alone. The stack cannot simply grow, because `gen_layout` expects the matmul input at 4096. One idea: `--no-measure-stack-size`, and keep `check_stack.py`. |

Raising `stack_size` moves every buffer above the stack, RTPs included
(UPSTREAM_PORT.md Step 15). Only do it if `verify_rtp.py` shows nothing moved.

## 2. Tile memory runs out: 3 overlays

`MiniCPM_V_Q80/prefill_overlay`, `vision_overlay` and `vision_overlay2`.

An overlay packs two standalone designs' buffers into one shared area right
after the stack, the way the old allocator laid them out. Upstream puts some
of those buffers above the pinned RTPs instead, so the shared area grows:

- `prefill_overlay`: it would end at 0x10040, past the 64 KB tile. `m` and
  `o_0` now sit at 0xFB80 to 0x10000; the old area ended at 0xFB60.
- `vision_overlay2`: it ends at 0xFA80 (the old dispatcher words were at
  0xECC0), so the 4160-byte core data section has no room.
- `vision_overlay`: the same, with a 4096-byte data section. The old area
  ended near 0xCC28.

The fix is to pin every core buffer in the standalone designs back to its
old address: `bfp16_mm` (OVL), `gated_attention_prefill_chunked`,
`vision_mm_p`, `vision_mm_p2` and `vision_attn_kv` (OVL, OVL48). The engine's
tables are built on those addresses too. The Makefiles, imports and tools of
these overlays are already ported; CI prints `aiecc`'s exact error.

## 3. Program memory runs out: 1 overlay

`Gemma4_26B_A4B/prefill_overlay`. The program is 336 bytes too big for the
core's program memory, on 12 cores. Building with `-Os` makes it fit (RTP at
64768 is right, stack 2880 of 3072), but `-Os` may be slower. Decide by
measuring on the NPU. After it builds,
`FLM_DLL/detail/gemma4_moe_npu/gemma4_moe_overlay_configs.hpp` may need
`make regs` (but see section 5 first).

## 4. Needs an NPU run: 1 overlay

`minicpm_ocr/vision_overlay` builds as far as `check_engine`, which compares
the tables it generates with the engine's copy in `FLM_DLL`. The layout
header matches exactly. The register tables do not, because the new router
picks other routes:

| Table | Matches the engine | Differs |
|---|---|---|
| Channel list, lock values, channel starts, core BDs | all | none |
| Stream switch registers | mm 339 of 606, attn 244 of 648 | the rest |
| Shim mux/demux writes | none | all (mm 20, attn 24) |
| Memtile BDs | most | mm 28 changed and 8 gone of 336; attn 60 changed and 64 gone of 400 |

To finish it: run `make engine` (it rewrites the engine's tables), then test
the model on the NPU. Section 5 has a warning about the memtile BDs.

## 5. Checks only an NPU can do

These builds are ported and pass CI, but a change in them can only be proven
on hardware:

- **`Qwen3_8/MTP_decoding`: packet id 32 is now 24.** Packet ids only go up
  to 31, and upstream refuses 32. The old build probably cut it to 0, the id
  the code's comment says to avoid. Run the model and check its output.
- **`MiniCPM_V_Q80/decoding_batch` B5 and B8: three bf16 buffers are now
  moved as int32** (same bytes, half the count), to pass upstream's
  255-element limit. The B=1 build is byte-identical, and every byte address
  was checked. Still, run a batched decode once.
- **Flint moe: the engine writes 1 at address 17408** on the 16 moe
  projection cores (`flint_npu_sequence.hpp:80`, `.cpp:123`). That address is
  inside `w_1`, as in the old layout, and `Flint/moe_decoding/iron` declares
  no RTP there. Check this write does not corrupt the weights.
- **Do not regenerate overlay register tables yet** (`make regs`, or
  `make engine`). With this toolchain `--get-txn` output merges neighbouring
  memtile BD writes, and some unit tools read each block as one BD, so BDs go
  missing (Flint `check_memtile_bds` fails). `Qwen4/prefill_overlay` and
  Bonsai have a fixed `extract_txn2.py`; `Hy_MT2_1.8B/prefill_overlay` and
  Flint do not yet. The engines use their saved tables, so nothing is broken
  at run time.

## 6. Small leftovers (no hardware needed)

- `quick_route.py` in the Gemma4_26B_A4B, Flint and Hy_mem moe units imports
  `aie.compiler.aiecc.main`, which upstream removed. The build does not use
  it.
- `Qwen3_6` and `Qwen3_8` `gate_delta_net_prefill` keep old `aiecc.py` calls
  in their `.cmake` files. CI uses `make`, not these.
- `cohere_asr/encoder_switches/README.md` still mentions `--aie-generate-txn`.
- `engine_rtp_map.json` has hand-written entries, because its extractor is
  not in this repo. A rebuilt map should also read the SmolVLA engine in
  `FLM_Pybind/` (it reads only `FLM_DLL/` today).
- The Inkling2 `decode_switches` and `verify_switches` have no stanza in
  `rtp_addresses.lock.txt`; their RTPs are still checked from the MLIR.

## Things learned in this round (for whoever ports next)

- Upstream `aiecc` writes `input_with_addresses.mlir` beside the xclbin, not
  in `<design>.mlir.prj/`. A scrape of the old path gives an empty file.
- Buffers now start on 64-byte boundaries. Hand-made bank plans must round
  padding up.
- The new router can send a packet flow over a plain `aie.connect`. A
  `check_routes.py` must follow those, or it reports "routed to []".
- The 255-element BD limit is counted in elements, not 32-bit words. A bf16
  transfer of 256 can be moved as 128 int32 with the same bytes.
- `verify_rtp.py` cannot check a `build/` with several designs in one go. The
  CI report now checks one design at a time.

## When a build works

1. Check its RTPs: `tools/rtp/verify_rtp.py --unit <unit> --build-dir
   <unit>/build [--model-type <MT>]`. `MISMATCH` means an RTP moved: pin it.
2. Add its artifact name (`xclbins-...`) to `upstream_ported.json`, sorted.
3. If it writes an `rtp_addresses.txt` a shipped model uses, its stanza
   must be in `rtp_addresses.lock.txt`. The assemble job prints the command.
4. Push. CI builds the newly listed artifacts as ported: a failure is a real
   failure.
