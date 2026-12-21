<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# attnx_score: a silent Peano miscompile, and the reshape that avoids it (upstream mlir-aie port, 2026-12-21)

Higher-level write-up: `FLM_Xclbin/UPSTREAM_PORT.md` section 6.6. That section is the one to read while
porting a unit. This file is the long version: the method, the dead ends with their numbers, and what we
still do not know. Nothing here contradicts 6.6.

Peano is the AIE C++ compiler (`llvm-aie`, a fork of LLVM). Two versions are pinned in
`FLM_Xclbin/toolchain.lock`. `LLVM_AIE_VERSION` is the new default; `LLVM_AIE_FLM_VERSION` is the older one
the kernels were written with.

## 1. What happened

The verify layer was rebuilt on upstream mlir-aie with the new default Peano. On hardware the model wrote
**one correct token and then `<pad>` for ever** — for text, audio and image prompts alike. `<pad>` is the
padding token; seeing it in the output means the model is producing nonsense. Decode speed fell from about
29 to about 13 tokens a second, because speculative decoding never accepted a draft token.

One build artifact, `xclbins-Gemma4_verify_decoding_GEMMA4_E4B`, ships as `verify.xclbin` into **two** model
folders and four tags:

| folder | tags |
|---|---|
| `Gemma4-E4B-MTP-NPU2` | `gemma4-mtp:e4b`, `gemma4e-mtp-flash:e4b` |
| `Nemotron-3.5-Bolt-E4B-DFlash-NPU2` | `nemotron3.5-bolt-dflash:e4b`, `nemotron3.5-bolt-dflash-flash:e4b` |

So one bad file caused six CI failures: four `asr/chat-audio` and two `chat/vision-stale`.

**The part a future reader most needs to know: the build said nothing.** The object compiled. It linked. The
core's stack fitted. The RTP addresses — the fixed buffer addresses the engine compiles in, checked against
`rtp_expected/fused8x_GEMMA4_E4B.txt` — matched exactly, so the build's own guard passed. There is no check
anywhere in this repo that would have caught it. The only signal was the model's output.

`attnx_score` computes `q.K^T` and the masked online softmax for global attention, so a wrong result there
poisons every decode step from the second token on.

## 2. What was done

The method, in the order that paid off. Each step is reusable.

**Step 1 — reproduce in your own tree.** Rebuild the unit unchanged and see the failure yourself, so you know
the bug is in the tree and not in the CI image.

**Step 2 — bisect at the object level.** Build the same `fused8.mlir` twice, once with each Peano, and swap
one `.o` at a time between the two builds, re-running `aiecc` each time. Everything else stays byte-identical.
Swapping only `attnx_score.o` flips pass and fail, in both directions. The other kernels do not.

**Step 3 — rule out the boring causes.** Compare the two ELF files. `.data` addresses and sizes, the four
exp lookup-table symbols, `core_data` placement and both linker scripts are identical. Only `.text` differs,
and `getExpBf16` is byte-identical, so the lookup tables are not involved. Check the stack: the declared frames
sum to 7104 bytes of the declared 8192 on the new Peano and 6080 on the old (aiecc's own figure, which includes
the core wrapper, is 7168). Neither overflows. The tile is full to the byte anyway
(stack 8192 + q 32768 + k 16384 + pa 1280 + pb 1280 = 59904, the pinned RTP address), so the stack could not
have been raised even if it had been the cause.

**Step 4 — split the file into translation units and mix compilers.** This is the step that found it. A
translation unit is one `.cc` file compiled on its own. Cut `attnx_score.cc` into pieces, give each piece a
plain `extern "C"` entry point, build each piece with whichever Peano you want, then glue the objects back
into one `attnx_score.o`:

    ld.lld -r -o attnx_score.o part_main.o part_rs.o part_exp.o

`-r` means "relocatable link": it merges objects into one object instead of producing an executable. The
result drops straight into the normal build, so the rest of the design never knows. Four tests pinned it down:

| main | row_softmax | exp64 / exp8 | result |
|---|---|---|---|
| new | new | new | broken |
| new | **old** | new | correct |
| **old** | new | new | broken |
| new | new | **old** | broken |

So the fault is inside `row_softmax`, and only there. Note the warning that goes with this technique: splitting
changes inlining, so it measures *where* the fault lives; it is not itself a fix.

**Step 5 — find out what in `row_softmax` triggers it.** Pull one block at a time out into its own function and
see whether the new Peano then gets it right. Three different blocks were tried, and **each one fixes it on its
own**: the lazy running-max update, the `rowmax8` reduction, and the `exp64`-and-store tail. The trigger is
therefore the **size of the function body**, not any one operation in it.

The fix in the tree is the smallest of those three: the lazy running-max update moved into a `noinline` helper,
`lazy_max`. The maths is unchanged, down to the `LAZY = 8.0f` threshold and the order of the operations.

### Dead ends, with their measurements

These cost real time. None of them helps.

- Every optimisation level. `-O1` and `-O2` give nothing but `<pad>`. `-Os` likewise. `-O0` and `optnone` do
  not build at all. Applying `-O1` or `-O3` to `row_softmax` alone, after the split, does not help either.
- `-mllvm` backend switches: `-aie-enable-alias-analysis=false`, `-aie-alias-analysis-noalias-arg-roots=false`,
  `-aie-address-chaining=false`, `-aie-loop-aware=false`. The first two produce a **byte-identical** object, so
  they were never in play. The other two change the code and still fail.
- `volatile` on the RTP pointer reads. An opaque loop counter (`AIE_LOCK_LOOP_CTR`).
  `#pragma clang loop unroll(disable)` on the `kd` loops. `-fno-strict-aliasing`, `-fno-unroll-loops`.
  Inline-asm barriers do not build.
- **The persistent-statics hypothesis was wrong.** The guess was that the running max in `g_m` is carried across
  kernel calls and across lock acquire/release, and that the new compiler caches it in a register or moves the
  store across the lock. It is not. `g_m` is re-initialised to `NEG` at the top of *each head-group loop* inside
  `attnx_score`, so it never carries state from one kernel invocation to the next. Nothing about the persistent
  statics or the lock boundaries is involved.

### The `-O3` trap

`-O3` is the dangerous one, and it deserves its own heading. It makes short text prompts come back perfectly —
"Count from one to ten" is flawless — and it **passes the test suite**, because the gate is WER (word error
rate) below 50%. The real numbers:

| build | WER | seconds |
|---|---|---|
| known good | **0.0202** | **13.4** |
| `-O3` | 0.32 | 31.8 |

Word error 0.32 means roughly a third of the words are wrong. The transcripts still collapse into `<pad>`, just
later and less often. A PASS hid all of it.

**The rule that follows: judge a candidate against the baseline WER and seconds, never against PASS, and read
the transcripts.** For this unit that means WER 0.0202 and about 13.4 s, clip 00 containing "cultural" and
ending in "Schlegel", and clip 01 complete with no `<pad>`. Anything above about 5% WER, or much slower than
about 14 s, is still broken.

One more caution about judging candidates. Long open-ended generations are **not** a usable oracle here: two
runs of the *same* build diverge after a few hundred tokens, so a diff between two builds proves nothing. The
ASR suite is short and deterministic; that is what the numbers above come from.

## 3. What the real problem could be

This section separates what was measured from what is inferred. The inference is weaker than it first looks.

### Measured

- The wrong code is in `row_softmax`, in both template instantiations, proved in both directions at the object
  level (step 4).
- `exp64`'s LLVM IR is **identical** between the two compilers, yet its machine code differs. So the two Peanos
  can disagree on identical input to the backend.
- `row_softmax`'s IR differs between the compilers only by value renumbering and instruction reordering, as far
  as a normalised diff and a read of the differing blocks could tell.
- Breaking the function body in any of three places fixes it.
- Frame sizes, from the `.stack_sizes` section, on the original one-file source:

  | function | new Peano | old Peano |
  |---|---|---|
  | `attnx_score` | 3904 | 2880 |
  | `row_softmax<1>` | 1152 | 1152 |
  | `row_softmax<2>` | 2688 | 2688 |
  | `exp64` | 512 | 512 |

  The new Peano spills 1024 bytes more — **but in `attnx_score`, not in the function that is miscompiled.**
  Split the file so `row_softmax` lives in its own translation unit and that extra 1024 bytes goes away.

### Inferred, and how confident

1. **The fault is in the backend, not the IR optimiser.** Confidence: high. `exp64` shows identical IR giving
   different machine code; `row_softmax`'s IR looks equivalent; `-O1`, which rearranges the IR pipeline heavily
   while leaving the backend in place, does not help.

2. **The backend mishandles this function body once it passes some size or pressure limit.** Confidence:
   moderate. All three splits fix it, which fits. But the one hard pressure number we have — the extra 1024
   bytes of spill — is in the *caller*, and both `row_softmax` instantiations have identical frames under both
   compilers. So the obvious "register pressure inside `row_softmax`" story is not actually supported by the
   frame sizes. "Size" here is a description of what makes it go away, not a diagnosis.

3. **The guilty instruction was not identified.** The disassembly shows the two schedules differing around
   accumulator reuse: in the new build a `vmov bmll0, x4` sits between a `vsub.f` that writes `dm0` and the
   `vconv.bf16.fp32` that reads `bmll0`. That may be a legitimate pipelined-write pattern the scheduler knows
   about, and without the AIE2P latency model it could not be settled either way. **Treat it as a lead, not a
   finding.**

4. **Caveat on "any split works".** The shipped split was validated properly: three full ASR runs at WER 0.0202
   and 13.4–13.5 s, plus the three-clip transcript probe. The other two splits were screened on **one** audio
   clip only. A fix that merely made the fault rarer would look the same on one clip. So "it does not matter
   where the split falls" is well supported as a pointer to the cause, but only the shipped one is proven.

### What this means for the kernel

- **The `noinline` on `lazy_max` is load-bearing.** It is not style. Remove it, or let a future edit inline the
  helper back into `row_softmax`, and the kernel goes quietly wrong again. The attribute carries a comment
  saying so.
- **The Peano bug is still there.** It has not been identified, reported or fixed. The kernel only keeps out of
  its way.
- **A new kernel can walk into it.** Any function in this family that grows to a similar size is at risk, and
  nothing in the build will say a word.
- **This is the second of its kind in this one unit.** `makefiles/kernel.mk` already pins four attention
  kernels — `attn_kv`, `attn_qk`, `swa_attn_kv`, `swa_attn_qk` — to `-O1` for a different Peano miscompile of
  the attention lock loops (ROCm/FastFlowLM PR#4). So the pattern is established: Peano gets the attention
  kernels wrong in ways only hardware output reveals.

### Filing it upstream against `Xilinx/llvm-aie`

Someone picking this up has most of what they need:

- **Known good:** `22.0.0.2026090201+a36c62b9` (`LLVM_AIE_FLM_VERSION`).
- **Known bad:** `22.0.0.2026121001+ec00ccf6` (`LLVM_AIE_VERSION`).
- **Bisect range:** `a36c62b9..ec00ccf6`, about three months of nightlies. Both wheel URLs are in
  `toolchain.lock`.
- **Target:** `--target=aie2p-none-unknown-elf`, `-O2`, with the flags in `makefiles/common.mk`
  (`PEANOWRAP2P_FLAGS`).
- **Input size:** small. The fault survives in a translation unit of about 50 lines: `attnx_common.h` for
  `rowmax8` and `rows64`, `row_softmax` itself, `extern "C"` declarations for `exp64` and `exp8`, and two
  `extern "C"` wrappers so the two instantiations are emitted. No lookup tables and no `attnx_score` body are
  needed. That file is a genuine reduced input.

**The hard part is the oracle, not the input.** There is no self-contained program that compiles, runs and
reports "wrong". Showing the fault today needs either an aie2p part running the whole verify layer, or a
hand reading of the two objects' semantics. Anyone filing this should budget for building a small standalone
AIE test that feeds `row_softmax` known values and compares the result, because an upstream maintainer will
reasonably ask for one.
