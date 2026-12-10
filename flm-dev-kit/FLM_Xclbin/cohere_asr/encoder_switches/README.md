<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# cohere_asr/encoder_switches

The Cohere ASR engine's NPU kernels, encoder and decoder, in **one hardware context**. `../gemm_bf16` (shared by both),
`../rowops`, `../attention`, `../subsample` and `../bnorm` (the boundary head's norm), `../align` (the word aligner),
`../melfe` (the feature extractor around its STFT gemm) and the decoder's `../dec_one` (gemm_bf16 on the columns 0-3 and
`../dec_rows` on 4-7: a decoding step without switches) become apps of one aie2p-launchlib
package (`../../../aie2p-launchlib`), and the array changes app with a control-packet warm switch (~0.12 ms) instead of a
hardware-context switch (~3.7 ms). This is the scheme of `../../r2t2_switches` and `../../d3_switches`, with eight apps.
A request then never leaves the context: the pass writes the decoder's cross keys / values and the heads' logits into
per-chunk ring slots that the decoder and the aligner read (the engine's README, "One context").

`apps.txt` lists the apps, one per line (`name unit iron-script [aiecc flags] [objs=u,v] [bds=c-d]`), in build order.
The engine finds the decoder's app by name (`dec`): another decoder app goes in by editing its line (`dec dec_rows
dec_rows_aie.py` gives the earlier decoder, whose step switches between `gemm` and `dec`). `make bitstream` (or `./build.sh`;
outside the aie-build image it runs itself in it) builds each app as its unit builds it, plus `--aie-generate-txn`,
packs them, and runs `switch_files.cpp` (host only) over the package; `ONLY=a,b ./build.sh` rebuilds only those apps
and takes the others from the last build (`build/work`), `APPS=file` another table. It writes `build/xclbins/`:

| file | |
|---|---|
| `cohere_enc.switches` | `cold_<app>` for the 8 apps and `<a>_then_<b>` for the 56 ordered pairs: per kernel an instruction stream (an aiebu ELF on the host) and its control packets (XRT argument 7). Format: `switch_files.cpp`, the same as `r2t2.switches`. 5.2 MB (a switch to `dec` carries 221 KB). |
| `cohere_enc.xclbin` | the gemm app's xclbin: the hardware context. A `cold_<app>` kernel loads its app whatever the array holds. |
| `rtp_addresses.txt` | `app.buffer address` of the apps' RTP buffers, for the hosts' runtime sequences (the same as the units' own builds) |
| `cohere_enc.rtp` | `app address`: one RTP address per app (every core of an app has it there), read by the engine beside the switches (without it, the engine's built-in table of the shipped package's, which `FLM_Xclbin/rtp_addresses.lock.txt` locks); `app.family address` per kernel for an app of two (`dec.rtp`, `dec.rtp_dec_rows`) |

## Use

A host makes one `xrt::hw_context` on `cohere_enc.xclbin`. It builds every call's runtime sequence as the unit's
host does (`npu_app` on that context), loads the switch kernels into the same context, and submits a pass as one
`xrt::runlist`: `cold_<first app>`, then each call, with `<prev>_then_<app>` before a call whose app differs from the
last one. The rules are aie2p-launchlib's (`launchlib/README.md` §3.2):

- A window starts cold.
- A warm switch must name the app the array holds.
- No other hardware context may run on the NPU inside a window.

A runlist goes to the device as one chain, so the third rule holds within one runlist. The engine's chain
(`FLM_DLL/detail/cohere_asr_npu/npu/cohere_asr_chain.cpp`) is the example.

## Measured

A standalone block test (not part of this kit), Ryzen AI 7 PRO 350 (Krackan), Linux, load average 7-12 from other jobs, 35 s clip (438 tokens), against
transformers' own block outputs (bf16):

| | time | output vs transformers |
|---|---|---|
| block 11, 18 calls, a hardware context per kernel | 65.3 ms (3.6-4.2 ms per call) | rel L2 3.03e-3 |
| the same, one context, a runlist per call (switch + call) | 9.4 ms | identical |
| the same, one context, one runlist | 8.4 ms | identical |
| the same with exact_a | 9.2 ms | rel L2 2.37e-3 |
| blocks 0-23, 409 calls, 408 switches, one runlist | 144-172 ms, median of 10 ~150 ms (6.0-7.2 ms per block) | rel L2 0.283, cosine 0.9615 |
| the same with exact_a | 146-166 ms (6.1-6.9 ms per block) | rel L2 0.018, cosine 0.99985 |

`--bench 8` takes a block apart. Its calls take 4.0 ms (gu 0.50, down 0.26, qkv 0.33, o 0.15, pw1 0.24, pw2 0.15 ms,
attention 0.37 ms, 8 row operations 1.3 ms). A warm switch takes 115-130 us (any pair), a cold load 0.20-0.27 ms.
A chained block is 17 calls and 17 switches: 4.0 + 2.0 ms.

* **Accuracy:** a chain of plain products drifts in the late blocks. Blocks 0-16 reach cosine 0.9941; through block 22
  it is 0.960, with some rows 30x off. Five to seven blocks from the reference input stay within 1.1 % (blocks 0-4,
  5-10, 11-16, 17-22). With exact_a (`gemm_bf16`: the cores also multiply x's rest) the whole encoder holds cosine
  0.99985, and the chained time does not change. Run the chain with exact_a.
* **Against the engine:** today's engine takes 153 ms per 35 s chunk for the whole encoder, subsampler included
  (unloaded), with its row operations and attention on the host. The chain's ~145-150 ms for the blocks alone is no
  faster yet. It leaves the CPU free, though. At load average 17, the engine took 250-320 ms; the chain at load 10
  took 145-170 ms. Alternating the two at load average 10-13 (3 rounds): the engine's encoder_test took 434-610 ms per encode,
  subsampler included; the chain took 162-168 ms (median of 10).
* **What is left:** a third of a chained block is switches. Two chunks in lockstep would share each switch: a product
  or row operation takes both chunks' rows in one call (rows are independent), and attention runs twice in a row on
  the same app. That gives ~5 ms per block per chunk, ~120 ms per pass. Four chunks give ~4.5 ms.

Not done: the subsampler in the chain (its app is in the package; the transpose before its last product is still
host work), and an engine that runs the chain. FLEURS (17 chunks) is an estimate:

* 17 x (24 x 6.0 ms + the subsampler) ≈ 2.8 s against 3.2 s today;
* ~2.4 s with two chunks in lockstep.
