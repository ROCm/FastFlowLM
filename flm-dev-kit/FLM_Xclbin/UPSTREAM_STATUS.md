<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Upstream mlir-aie migration: what is done and what is not

**This migration is not finished. Do not read this branch as a completed move.**

The kernel toolchain has moved from a fork of mlir-aie
(`github.com/ngdxzy/mlir-aie`, branch `flm_build`) to upstream
`Xilinx/mlir-aie` `main`. Some build units were ported and a few were tested
properly. Many were not. This file says which is which, so nobody has to guess.

`UPSTREAM_PORT.md` beside this file is the how-to for porting one of the rest.

Two words used throughout:

- **unit** — one build folder with a `Makefile`, for example `Gemma4/decoding`.
- **build** — one unit built for one `MODEL_TYPE`. A unit can have several.

---

## 1. The short version

| | |
|---|---|
| Units ported | **97** |
| Builds ported (unit × MODEL_TYPE) | **153** |
| Models with every kernel slot ported | **65 of 76** |
| Models validated end to end on real hardware | **2** |
| Units with numeric evidence from the NPU | **29 of 97** (30%) |
| Units proved only by a static address check | **68 of 97** (70%) |
| Open defects | **1 wrong-output**, plus the smaller items in §6 |

---

## 2. What is still unported

`upstream_ported.json` (in this folder) lists, by artifact name, every build
known to build with upstream mlir-aie. The `devkit-xclbins` CI still builds
every other build, but as report only: its failure does not fail the run and
its kernels are not uploaded. The shard summary lists which still fail and
which now build. Porting a unit includes adding its artifacts to that file;
from then on a failure fails the run.

To check only what is left, run "Dev-kit xclbins" by hand with mode
`unported`. It skips every listed build, since those are known good, and
reports on the rest. `PORT_WORKLIST.md` is the current to-do list.

**Update (CI run 50441735729):** 281 of the 293 builds are now ported. The
12 left, and what each needs, are in `PORT_WORKLIST.md`. The breakdown
below is from before that round.

**112 units are not ported.** They split like this:

| Category | Units |
|---|---|
| Serve at least one shipped model | **51** (54 builds) |
| Live leaves of a `.switches` unit that a model needs | **6**, see the note below |
| Serve no shipped model at all | 55 |

**The real remaining work is about 57 units**, being the 51 plus the 6 live
leaves.

A caution about the "6". The source tally says 6, but its own per-model table
names more leaf designs than that — nine for `cohere-transcribe2:nano` alone,
plus leaves for `inkling-2:mini`, `smolvla:500m` and `qwen4:35b-a3b`. Counted
that way it is 13 or 14, which makes the total 64 or 65. **The 51 is solid.
Treat the leaf count as 6 to 14 and check it before planning around it.**

The 55 units that serve no shipped model are not worth porting unless
something starts using them.

---

## 3. What was validated, and how well

### Two models, end to end, on a real NPU

**`qwen3.5:4b`**

- All **14 of 14** `.xclbin` slots PASS. 15 host runs over 6 units produced
  output byte-identical to the shipped xclbin.
- GSM8K, 50 rows: **bit-exact**. 50 of 50 asked, 98.0% accuracy, 49 correct.
  Every `pred_raw`, `completion_tokens` and `finish_reason` identical to the
  shipped build.
- A second run with `QWEN35_NO_SWITCH=1`, which forces three kernels that the
  default path skips to do real work, is also bit-exact.
- Decode speed 20.04 tok/s against 20.06 for the baseline.
- **Caveat:** that is the 14 xclbin slots. The full 21-slot package also has
  7 `.switches` files, and those are **not** all good — see §5.

**`qwen3.6-moe:35b-a3b`**

- All **9 of 9** slots PASS. All 13 pinned RTP addresses were re-derived from
  the engine by hand; none was wrong.
- GSM8K, 50 rows: **0 of 50 rows differ** on any field except latency. 98.0%
  accuracy, 49 correct.
- Decode speed 18.28 tok/s against 18.19 for the baseline.
- This is the **stronger** of the two tests: this model ships no `.switches`
  files, so all nine kernels are loaded and driven by the same 50 questions.
  The `qwen3.5:4b` default GSM8K path only exercises two of its xclbins.
- Its two vision slots are not under arithmetic test — GSM8K has no images.

### Everything else: an address check, not an answer check

For the other 68 of 97 units the only evidence is a **static read of
`input_with_addresses.mlir`** showing the compiler put every run-time
parameter buffer at the address the engine writes to.

That is worth having. It is **not** "the kernel produced the right numbers on
hardware", and it must never be quoted as if it were. An upstream build
differs from a fork build in core program code, stream-switch routes, buffer
placement and `.bss` contents; the address check looks at exactly one of
those four.

Why those 68 have no numeric test: about 40 need model weights the test does
not have, about 15 need data files that are not shipped, 11 have a broken host
test program (§6), and 4 have no host program at all.

The 29 units that do have hardware numbers are the small shared ones —
matrix multiplies, dequantisers, vision attention. **The big per-model
decoding layers, lm_heads and prefill attentions are all in the untested
70%.**

If you want a build-level figure rather than a unit-level one, roughly 59 of
153 builds have numeric evidence and about 94 are address-only. That is
derived by counting MODEL_TYPEs, not measured directly; prefer the unit
numbers.

---

## 4. The open wrong-output defect: `qwen3_5.switches`

**Status: OPEN. This file is not shippable until it is explained.**

It builds, it loads, it runs, and it produces different text.

| Field | Result over 50 GSM8K rows |
|---|---|
| `pred` (the final answer) | **identical on all 50** |
| `finish_reason` | identical on all 50 |
| `completion_tokens` | differs on **30 of 50**, usually shorter |
| `pred_raw` (the reasoning text) | differs on **34 of 50** |

Accuracy is 98.0% on both sides, and both get the same single question wrong.
So no answer is wrong — but the model is demonstrably doing something
different inside, and nobody knows what.

**Leading hypothesis**, which is a lead and not a diagnosis:

1. **Stream-switch routes.** In two of the apps our file writes 30 core, 9
   memtile and 3 shim routes the shipped file never writes, and the shipped
   file writes 28 core, 8 memtile and 1 shim route we never write.
2. **Core DMA buffer descriptors.** Our side writes 9 core DMA BDs in six of
   the thirteen kernels that the shipped side does not.

Supporting it: the sibling file `qwen3_5_acc16s.switches` **passes** bit-exact
and has a much smaller route gap (23 core, 1 memtile, 0 shim). The size of the
gap tracks the failure.

**Ruled out:** RTP addresses (all apps green), buffer placement in the matrix
multiply (all 368 buffers at identical addresses), the Peano split (this file
used the same compiler as five passing ones), and noise (the shipped package
repeats 0-of-50 differences across two full runs).

**Not ruled out:** the `.bss` write change. The evidence points away from it,
but it is not settled.

**Blast radius:** this file is reached only with `QWEN35_NO_BF16ACC=1`, a
debug switch. The default engine never loads it.

**The lesson worth carrying:** this fault is invisible in short tests.
`17 x 23`, "count to twenty" and a 26,443-token prompt all matched. It took 50
GSM8K rows to see it. For that reason the evidence for three other switches
files — `qwen3_5_acc16.switches`, `qwen3_5_verify.switches` and
`qwen3_5_vision.switches` — is **thin**: one correct reply each. Treat those
as "no fault found", not "proven equivalent".

---

## 5. Two things that bite everywhere

### 5.1 RTP addresses move silently

An engine writes run-time parameters to addresses compiled into it. Nothing
checks the kernel's buffer is still there. A moved buffer means the engine
writes into whatever now sits at that byte: clean build, valid xclbin, wrong
answers, no error.

- **27 of the 102 units** looked at so far had an RTP a clean build put in
  the wrong place.
- `rtp_addresses.lock.txt` covers **58 of the 163** artifacts that declare an
  RTP and are used by a shipped model. **88 of the remaining 105 have no
  build-time check of their own either** (66 units).
- The lock file can only cover a unit that writes an `rtp_addresses*.txt`
  during its build, and only **53 of 221** units do.

**This is not a migration bug.** The migration exposed it; the hole is in this
repository's own build system and it does not close by going back to the fork.
Raising a core's `stack_size` moves unpinned buffers too, because the stack
grows up from address 0 — one unit moved an RTP by exactly the 64 bytes it was
raised by, another sent one from 61440 to 15040. Both silently.

Use `tools/rtp/verify_rtp.py` after any kernel change, and **always** after a
`stack_size` change. `tools/rtp/README.md` explains what it can and cannot
catch.

### 5.2 One Peano is not enough

Two builds **cannot** be made with upstream main's Peano:

- `dequant_mm_bfp16_acc16_512x1024`, `MODEL_TYPE=TEXT` and `MODEL_TYPE=SHARE`.

For `SHARE` this is arithmetic. The core's buffers take 63488 of the tile's
65536 bytes, leaving exactly 2048 for the stack. Main's Peano needs 2304,
because one function spills 256 more bytes of vector registers.
63488 + 2304 = 65792 > 65536. The tile is 100% allocated with no padding, so
there is nothing to recover. `TEXT` has 640 spare bytes but in the wrong
place; it could be fixed alone, but the three MODEL_TYPEs share one source
file and one memory map and `SHARE` cannot be fixed at all.

It cuts the other way too. The **older** Peano cannot build
`Qwen3_5/dflash2_layer` at all (a backend assertion in `gather_tv`), nor
`Gemma4/lm_head_8 GEMMA4_E4B`, `Embedding_Gemma2/attention_vision` or
`Inkling2/prefill_attention`.

So both Peanos are in the build image, and `toolchain.lock` says which build
needs which. Never hide the problem with `--no-measure-stack-size`: the core
really needs the bytes, and the stack would grow into the dequant tables.

Fleet-wide, of 138 units measured: 113 safe, **17 at risk** (under 512 bytes
of margin, two of them at exactly 0), 8 failing. Only 3 of the 8 are the Peano
change's fault, and 7 of the 8 are fixed by raising one number. A further 19
`.switches` units cannot be measured this way.

A warning about rules of thumb: "it needs 256 bytes more everywhere" is wrong.
Across 9929 functions, 96% need the same stack on both compilers, 2% more and
2% less. The largest growth seen was 1920 bytes, so "leave 512 spare" would
not have been safe either.

---

## 6. Other open items

**One output defect:** `qwen3_5.switches`, §4.

**Build hygiene**

- `d3_switches/build.sh` and `r2t2_switches/build.sh` still rebuild their leaf
  units in place with `rm -rf build && make kernel`, destroying the leaf's
  build tree.

**Records that nothing checks**

- Six rows of the RTP map carry two addresses each with no evidence at all and
  no mode. One of them covers a 15-model artifact. A row shaped like that
  would be rejected in `pins.override.json`, but these are in the map itself.
- 15 lock-file rows were confirmed against engine source but their records
  were never updated to say so.
- Two artifact names each cover two different designs, and one covers three.
  The per-variant check makes this correct, but the names stay ambiguous.
- `tools/rtp/audit_units.py --discover` only finds build trees with `build` in
  the path, so it misses kept artifacts. Name units explicitly instead.

**11 broken host test programs** — none fixed. Several write a run-time
parameter to a different address from the one the engine uses; four do not
compile against the shipped `FLM_DLL`; two abort with no output on the
**shipped** xclbin too, so they are not a regression. One,
`Whisper/encoder_MM`, is the trap worth naming: it does not print a wrong
answer and does not fault, it **hangs** and then aborts.

---

## 7. Things a reviewer will otherwise get wrong

- **Two cosine numbers look like failures and are not.**
  `MM/host7_mt_variant_bias GENERIC` prints 0.383112 and
  `GPTOSS/gpt_prefill_mm` prints 0.882183 — identically on the shipped kernel.
  The host's CPU reference does not model that configuration. Do not quote
  them as kernel results.
- **`Hy_MT2_1.8B/prefill_overlay` has no valid A/B.** Its host must be
  compiled against a header generated by the same build, so one binary cannot
  drive both xclbins. Five of seven output hashes are identical and two differ
  in the sixth decimal place. This is not a kernel fault.
- **A unit marked safe can still fail on one small-stacked core.** The stack
  check is per core; the fleet table is per unit.
- **A patch that applies cleanly is not a unit that still builds.** One unit
  was considered ported for two batches and did not build, because nobody
  rebuilt it.
- **Trust a recorded number, re-derive its justification.** The `why` string
  on a pinned address has pointed at the wrong engine line twice. The
  addresses were right both times; the reasoning was not.
- **Batch summary lines are not evidence.** At least one build counted as a
  success in a summary has a log that ends in a build failure. The per-build
  logs are the record.
