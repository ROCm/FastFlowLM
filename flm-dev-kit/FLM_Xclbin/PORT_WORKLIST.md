# Port worklist: what CI says is left to do

This is a to-do list for the agent that ports the remaining kernel builds to
upstream mlir-aie (AIE2P / NPU2). It comes from the "Dev-kit xclbins" CI run
in `all` mode: run
[50422063974](https://github.com/ROCm/FastFlowLM/actions/runs/50422063974),
on commit `80549a48f`. That run tried all 293 builds and passed. Its report
job's summary and its `devkit-xclbins-report` artifact hold the same lists.

How to use it: pick a group below, fix the builds in it, and add each one
that now builds to `upstream_ported.json` (see "When a build works" at the
end). `UPSTREAM_PORT.md` is the full guide. This file only says where to
start and which section to read.

To see what is still left, run "Dev-kit xclbins" by hand (Actions tab, or
`gh workflow run devkit-xclbins.yml --ref <branch> -f mode=unported`). Mode
`unported` skips every build in `upstream_ported.json`, because those are
known good, and builds only the 132 that are left. They are all report only,
so nothing is uploaded or assembled.

## Fixed in this round

- **`adf.h` is fixed in 106 units** (commit `77459ea3e`). Their
  `makefiles/common.mk` now has the `UPSTREAM_PORT.md` Step 3 flags. The
  report lists only each build's first error, so most of them now show the
  next old-API error instead, usually Step 1.
- **`Gemma4/fused_prefill` writes its RTP file again** (commit `2a358bd77`).
  Its Makefile read `*.prj/input_with_addresses.mlir`, but upstream `aiecc`
  writes that file beside the xclbin. The scrape came out empty, so the
  assemble job's lock check failed. The addresses never moved.
- **The report says why an RTP check could not run** (commit `80549a48f`).
  `NO-ADDRESSES` now means "no `input_with_addresses.mlir` at all". Any other
  reason shows as `TOOL-ERROR: <reason>`.
- **The 12 unported builds that already worked are now ported**, and the new
  mode `unported` skips everything ported (see above).

## The groups, in one table

| Group | Builds | Ported | Not ported | What it means |
|---|---:|---:|---:|---|
| RTPs OK | 147 | 135 | 12 (now listed) | Builds, and every RTP is where the engine writes it |
| RTP moved | 0 | 0 | 0 | Builds, but an RTP moved and must be pinned |
| RTPs unchecked | 14 | 14 | 0 | Builds, but nothing compared its RTPs |
| Stack overflow | 5 | 0 | 5 | `aiecc`'s stack check fails: the kernel needs rework |
| Other errors | 127 | 0 | 127 | Fails before that: an old-API error (not ported yet) |

An **RTP** (run-time parameter) is a small buffer that the host writes at a
fixed address on each core. The engines in `FLM_DLL` hard-code those
addresses. So if a new build places an RTP buffer somewhere else, the model
reads garbage, with no error. That is why each build is checked with
`tools/rtp/verify_rtp.py`.

Good news: **no build has a moved RTP**. Every build that compiles put its
RTPs where the engines expect them, or has none.

## 1. Twelve unported builds already work: added to the list

These were not in `upstream_ported.json`, but they built, and their RTPs
check out. They are now in the list, so CI uploads them, counts their
failures, and mode `unported` skips them.

| Build | Unit | verify_rtp said |
|---|---|---|
| `Gemma3_prefill_attention_DH256_GEMMA3_4B` | `Gemma3/prefill_attention_DH256` | NO-ENGINE |
| `Gemma3_prefill_attention_DH256_GEMMA3_4B_BFP` | `Gemma3/prefill_attention_DH256` | NO-ENGINE |
| `Gemma3_prefill_attention_DH256_GEMMA3_4B_BFP_RNE` | `Gemma3/prefill_attention_DH256` | NO-ENGINE |
| `MM_host7_mt_variant_bias_QWEN3_5-OMNI-VISION-MM` | `MM/host7_mt_variant_bias` | VERIFIED |
| `MM_host7_mt_variant_bias_QWEN3_5-OMNI-VISION-MM-HIGH` | `MM/host7_mt_variant_bias` | VERIFIED |
| `Qwen3_5_dflash2_layer` | `Qwen3_5/dflash2_layer` | VERIFIED |
| `Qwen3_5_lm_head8` | `Qwen3_5/lm_head8` | NO-RTPS-EXPECTED |
| `VisionAttention_hostAttention_whoel_array_QWEN3_5_OMNI-VISION-ATTENTION` | `VisionAttention/hostAttention_whoel_array` | VERIFIED |
| `VisionAttention_hostWindowAttention_while_array_QWEN3_5-OMNI-VISION-WINDOW` | `VisionAttention/hostWindowAttention_while_array` | NO-RTPS-EXPECTED |
| `generic_decoding_layer_HUNYUAN_DENSE_1_8B` | `generic_decoding_layer` | NO-ENGINE |
| `generic_decoding_layer_QWEN3_ASR_1_7B` | `generic_decoding_layer` | NO-ENGINE |
| `generic_prefill_attention_attention_DH_256_GQA_1_2` | `generic_prefill_attention/attention_DH_256_GQA_1_2` | VERIFIED |

- `VERIFIED`: an engine uses it, and every RTP address matches.
- `NO-RTPS-EXPECTED`: it has no RTP buffer, and that is on record.
- `NO-ENGINE`: it has RTPs, but no shipped model loads it, so nothing to
  compare. It is safe to add, but nothing proves its RTPs yet.

Building is not the same as being right. The `VERIFIED` ones serve shipped
models, so run them on the NPU before relying on them (`UPSTREAM_PORT.md` §4).

## 2. Fourteen ported builds whose RTPs nobody checked

All of these are already ported and ship. They build. But `verify_rtp.py`
did not compare their RTPs, so a moved RTP here would go unseen.

| Build | Unit | Verdict | Why nothing was checked |
|---|---|---|---|
| `LiquidAI_d1_switches` | `LiquidAI/d1_switches` | UNKNOWN | K_div_k: this build has 32 buffer(s) in family 'K_div_k' |
| `LiquidAI_d1o_switches` | `LiquidAI/d1o_switches` | UNKNOWN | rtp_config_buffer: this build has 32 buffer(s) in family 'rtp_config_buffer' |
| `MiniCPM_V_BF16_vision_mm` | `MiniCPM_V_BF16/vision_mm` | TOOL-ERROR | two built files under this directory disagree about buffer 'rtp_2_0': 7936 and 24576 |
| `Qwen3_5_decode_switches` | `Qwen3_5/decode_switches` | TOOL-ERROR | two built files under this directory disagree about buffer 'w_0_2_0': 32768 and 10240 |
| `Qwen3_5_prefill_switches` | `Qwen3_5/prefill_switches` | TOOL-ERROR | two built files under this directory disagree about buffer 'L_begin_attn_core_2_0': 64256 and 61568 |
| `Qwen3_5_verify_switches` | `Qwen3_5/verify_switches` | TOOL-ERROR | two built files under this directory disagree about buffer 'y_0_3_4': 63936 and 57344 |
| `Qwen3_5_vision_switches` | `Qwen3_5/vision_switches` | TOOL-ERROR | two built files under this directory disagree about buffer '_anonymous0': 262144 and 15488 |
| `Qwen3_5_vision_switches_acc16` | `Qwen3_5/vision_switches_acc16` | UNKNOWN | K_div_k: this build has 32 buffer(s) in family 'K_div_k' |
| `Qwen3_8_vision_mm` | `Qwen3_8/vision_mm` | TOOL-ERROR | two built files under this directory disagree about buffer 'rtp_2_0': 7936 and 24576 |
| `Sweep_Next_Edit_decoding_SWEEP_NEXT_EDIT_1_5B` | `Sweep_Next_Edit/decoding` | UNKNOWN | (whole unit): unit 'Sweep_Next_Edit/decoding' is in no artifact of the map. |
| `Sweep_Next_Edit_prefill_switches` | `Sweep_Next_Edit/prefill_switches` | UNKNOWN | (whole unit): unit 'Sweep_Next_Edit/prefill_switches' is in no artifact of the map. |
| `d3_switches` | `d3_switches` | TOOL-ERROR | two built files under this directory disagree about buffer 'o_0_2_0': 18432 and 16064 |
| `parakeet_tdt_dec_loop_g1` | `parakeet_tdt/dec_loop` | TOOL-ERROR | two built files under this directory disagree about buffer 'w0_0_2': 56192 and 54272 |
| `r2t2_switches` | `r2t2_switches` | UNKNOWN | K_div_k: this build has 32 buffer(s) in family 'K_div_k' |

There are three reasons:

- **Several designs in one `build/` folder (8 builds, `TOOL-ERROR`).** For
  example `VISION_MM_A` and `VISION_MM_B`, or the apps inside a `.switches`
  file. The designs put the same buffer name at different addresses, so
  `verify_rtp.py --build-dir` stops: "two built files under this directory
  disagree".
  - What to do: run `verify_rtp.py` once per design with
    `--mlir <that design's input_with_addresses.mlir>`, plus `--model-type`
    or `--variant` where the map needs one.
- **The unit is not in the RTP map at all (2 builds, `UNKNOWN`).** The two
  Sweep_Next_Edit builds were ported after `engine_rtp_map.json` was last
  built, and `verify_rtp.py` warns that the map is older than the Sweep
  engine source. Rebuild the map first. See
  `notes/13-rtp-pinning-system.md` section 4.
- **A buffer looks like an RTP, but the map says nothing about it (4 builds,
  `UNKNOWN`).** These have 32 buffers named like RTPs elsewhere in the fleet
  (`K_div_k`, `rtp_config_buffer`). Read the engine to see if it writes
  them, then record the answer in the map or in `pins.override.json`.

For the `.switches` units, read `UPSTREAM_PORT.md` §7.5 first. The map only
knows the engines that load an artifact as an `.xclbin` slot. An app that
lives inside a switches file has to be checked against the engine by hand.

The assemble job's lock check (`rtp_addresses.lock.txt`) still guards any of
these that has a lock stanza. So this group is "not proven", not "broken".

## 3. Five builds overflow the stack: rework the kernel

`aiecc` now measures each core's stack. These builds need more than they
declare. They all fail on main's Peano (the AIE compiler), and the plan is
**not** to use the older Peano. Fix the kernel instead.

| Build | Unit | Declared | Needs |
|---|---|---|---|
| `LiquidAI_d1q_switches` | `LiquidAI/d1q_switches` | 2048 | 2112 |
| `Qwen3_5_prefill_switches_acc16` | `Qwen3_5/prefill_switches_acc16` | 2048 | 2112 |
| `Qwen3_5_prefill_switches_acc16s` | `Qwen3_5/prefill_switches_acc16s` | 2048 | 2304 |
| `dequant_mm_bfp16_acc16_512x1024_SHARE` | `dequant_mm_bfp16_acc16_512x1024` | 2048 | 2304 |
| `dequant_mm_bfp16_acc16_512x1024_TEXT` | `dequant_mm_bfp16_acc16_512x1024` | 2048 | 2112 |

Read `UPSTREAM_PORT.md` §6.2 to §6.5 first. In short:

- **Raising `stack_size` is the first thing to try, and it is a trap.** It
  moves every buffer above the stack, RTPs included (Step 15). Only do it if
  `verify_rtp.py` says nothing moved afterwards.
- **`dequant_mm_bfp16_acc16_512x1024_TEXT`** needs 2112 bytes. The tile has
  2816 bytes free, but its two pinned RTPs (5376, 5440) split that space.
  Move the stack above them with `stack_address` (§6.4).
- **`dequant_mm_bfp16_acc16_512x1024_SHARE`** needs 2304. Its buffers fill
  the tile to 63488 bytes, so there is exactly 2048 left. No address change
  can fix it (§6.5). Either make the kernel spill less (the `dq_half2`
  function spills 256 more bytes on main's Peano), or free 256 bytes of
  buffer.
- **`LiquidAI_d1q_switches`, `Qwen3_5_prefill_switches_acc16` and
  `Qwen3_5_prefill_switches_acc16s`** are `.switches` builds. Their needs
  (2112 and 2304) match the `TEXT` and `SHARE` numbers above. That suggests
  they hit the same dequant kernel, so fix the dequant unit first, then
  rebuild these.

## 4. 127 builds fail on old-API errors: port them

These fail before `aiecc` measures anything. The first error says which
`UPSTREAM_PORT.md` step to apply. Each step has a sed-safe recipe or a
script, and §2 is a table of errors and their fixes.

### `dialects.ext`: 98 builds. Fix: Step 1 (import paths)

`Bonsai/decoding`, `Dequant_Q4_1_w128x512_chunk_reorder`, `Dequant_Q8_0_w128x512_chunk_reorder`, `Dequant_mix_MM`, `Dequant_mix_MM_512`, `Dequant_mix_chunk_reorder`, `Flint/dense_decoding`, `Flint/lm_head_npu_bin`, `Flint/moe_decoding`, `Flint/prefill_overlay`, `GPTOSS/gpt_dequant_q4_1_npu_bin`, `GPTOSS/gpt_lm_head_npu_bin`, `GPTOSS/gpt_prefill_attn_v1_884_npu_bin`, `GPTOSS/gpt_prefill_attntion_npu_bin`, `Gemma3_small/gemma_text_prefill_attention`, `Gemma4/attention_decoding`, `Gemma4_12B_QAT/attention_DH_256_prefill`, `Gemma4_12B_QAT/attention_DH_512_prefill`, `Gemma4_12B_QAT/attention_global_image`, `Gemma4_12B_QAT/audio_image_mm`, `Gemma4_12B_QAT/causal_attention_decoding`, `Gemma4_12B_QAT/decoding`, `Gemma4_12B_QAT/dequant`, `Gemma4_12B_QAT/dequant_mm`, `Gemma4_12B_QAT/lm_head_npu_bin`, `Gemma4_12B_QAT/sliding_attention_decoding`, `Gemma4_26B_A4B/decode_switches`, `Gemma4_26B_A4B/lm_head_npu_bin`, `Gemma4_26B_A4B/moe_decoding`, `Gemma4_26B_A4B/prefill_overlay`, `Hy_MT2_1.8B/attention_prefill`, `Hy_mem_30BA3B/dense_decoding`, `Hy_mem_30BA3B/lm_head_npu_bin`, `Hy_mem_30BA3B/moe_decoding`, `Hy_mem_30BA3B/prefill_overlay`, `Inkling2/lm_head`, `Inkling2/lm_head8`, `Inkling2/prefill_attention`, `LiquidAI/lfm_attn_npu_bin`, `LiquidAI/lfm_lm_head_npu_bin`, `MiniCPM5/lm_head_npu_bin`, `MiniCPM5/moe_decoding`, `MiniCPM5/prefill_overlay`, `MiniCPM_V_BF16/vision_mm_c`, `MiniCPM_V_Q80/decoding`, `MiniCPM_V_Q80/decoding_batch`, `MiniCPM_V_Q80/vision_attn_kv`, `MiniCPM_V_Q80/vision_mm_p`, `MiniCPM_V_Q80/vision_mm_p2`, `Nanbeige/prefill_attention`, `Non_linear`, `Qwen3_6/MM_256_512`, `Qwen3_6/MM_512_1024`, `Qwen3_6/attention_decoding`, `Qwen3_8/MTP_decoding`, `Qwen3_8/dequant_mm`, `Qwen3_8/dequant_q4k`, `Qwen3_8/gated_attention_prefill`, `Qwen3_8/lm_head_8`, `Qwen3_8/lm_head_npu_bin`, `Qwen4/prefill_overlay`, `SMOLVLA/expert`, `SMOLVLA/expert_attn`, `SMOLVLA/expert_bf16`, `SMOLVLA/expert_mm`, `SMOLVLA/text`, `SMOLVLA/text_884`, `SMOLVLA/text_attn`, `SMOLVLA/text_mm`, `SMOLVLA/vision`, `SMOLVLA/vision_attn`, `SMOLVLA/vision_attn32`, `SMOLVLA/vision_mm8`, `SMOLVLA/vision_mm_884`, `SMOLVLA/vision_mm_888`, `SMOLVLA/vision_switches`, `Whisper/encoder_attention_884`, `cohere_asr/align`, `cohere_asr/attention`, `cohere_asr/bnorm`, `cohere_asr/dec_rows`, `cohere_asr/melfe`, `cohere_asr/rowops`, `cohere_asr/subsample`, `conv1d`, `dequant_mm_Q4_1_256x512x512`, `dequant_mm_Q4_1_512x512x512`, `dequant_mm_Q4_1_6col`, `minicpm_ocr/conv1d_prefill`, `minicpm_ocr/decoding`, `minicpm_ocr/dequant_mm`, `minicpm_ocr/dequant_mm_prefill`, `minicpm_ocr/gated_attention_prefill`, `minicpm_ocr/vision_attn`, `minicpm_ocr/vision_mm`

### `channel_index`: 20 builds. Fix: Step 4 (`channel_index` → `channel`)

`Bonsai/prefill_attn`, `Bonsai/prefill_mm`, `Embedding_Gemma2/attention_global_mqa`, `Embedding_Gemma2/attention_sliding_chunked`, `Embedding_Gemma2/attention_vision`, `Embedding_Gemma2/eg2_switches`, `Embedding_Gemma2/mm_eg2`, `Inkling2/decode_layer`, `Inkling2/decode_switches`, `Inkling2/prefill_moe`, `Inkling2/switches`, `Inkling2/verify_layer`, `Inkling2/verify_switches`, `MiniCPM_V_Q80/bfp16_mm`, `MiniCPM_V_Q80/gated_attention_prefill_chunked`, `MiniCPM_V_Q80/prefill_overlay`, `Qwen4/decode_layer`, `Qwen4/verify_layer`, `Qwen4/vision_attention`, `cohere_asr/gemm_bf16`

### `adf.h`: 2 builds. Fix: Step 3 (`adf.h`)

`MiniCPM_V_Q80/vision_overlay`, `MiniCPM_V_Q80/vision_overlay2`

### `pyparsing`: 3 builds. Fix: Step 1c (dead imports)

`Qwen3_6/gate_delta_net_prefill`, `Qwen3_8/gate_delta_net_prefill`, `minicpm_ocr/gate_delta_net_prefill`

### No error line found: 4 builds. Fix: read the build log

`Bonsai/prefill_overlay`, `Qwen4/vision_switches`, `cohere_asr/encoder_switches`, `minicpm_ocr/vision_overlay`

Work in this order. It keeps each unit's errors one at a time:

1. Steps 1, 1b, 1c, 1d, 3 and 4 are sed-safe. Apply them across a whole
   group of units at once.
2. Then Step 2 (the `AIECC_FLAGS` stanza), so the build writes
   `input_with_addresses.mlir`. Without it, nobody can check the RTPs.
3. Then the judgement steps (5 to 24) one unit at a time. §3 "The recipe for
   the next unit" is the walk-through.
4. Port a sibling by applying its twin's diff, not by scripting (Step 17).

Two traps this run turned up:

- **The 2 `adf.h` builds above are `_overlay` units with their own
  `Makefile`** and no `makefiles/common.mk`, so commit `77459ea3e` did not
  reach them. Add the Step 3 flags to that `Makefile`.
- **Ten unported `_overlay` units read `*.prj/input_with_addresses.mlir`.**
  Upstream `aiecc` does not write a `.prj` folder there, so their RTP scrape
  would come out empty. `Gemma4/fused_prefill` had the same bug. Fix them the
  way it was fixed: read `${@D}/input_with_addresses.mlir`, and add the
  `[ -s ]` guard so an empty scrape fails the build. The units:
  `Bonsai`, `Flint`, `Gemma4_26B_A4B`, `Hy_mem_30BA3B`, `MiniCPM5`,
  `MiniCPM_V_Q80` and `Qwen4` (`prefill_overlay`), plus
  `MiniCPM_V_Q80/vision_overlay`, `MiniCPM_V_Q80/vision_overlay2` and
  `minicpm_ocr/vision_overlay`.

## When a build works

1. Check its RTPs:
   `tools/rtp/verify_rtp.py --unit <unit> --build-dir <unit>/build`
   (add `--model-type <MT>` for a build with one). `MISMATCH` means an RTP
   moved: pin it (`UPSTREAM_PORT.md` §3 and Step 8).
2. Add its artifact name (`xclbins-...`) to the `"artifacts"` list in
   `upstream_ported.json`, in sorted order.
3. If the build writes an `rtp_addresses.txt` that a shipped model uses, its
   stanza must be in `rtp_addresses.lock.txt`. The assemble job prints the
   command to regenerate it.
4. Push. CI in `changed` mode builds exactly the newly added artifacts as
   ported: uploaded, and a failure is a real failure.

`UPSTREAM_STATUS.md` keeps the overall count. Update it when a batch lands.
