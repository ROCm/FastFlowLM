<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->
# RTP address checking

A short guide to the tools in this folder. They answer one question:

> After this kernel was built, is every run-time parameter buffer at the
> address the engine writes to?

## Why this exists

An RTP (run-time parameter) is a few bytes inside one NPU core's 64 KB of
memory. While the kernel runs, the host engine writes a number into it: a mode
flag, a sequence length, a scale.

The engine does not look that address up. It is a plain integer compiled into
the engine, for example:

```cpp
static constexpr uint32_t l_begin_mha_address = 61568;
```

Nothing checks that the kernel's buffer is actually there. If the compiler put
it somewhere else, the engine writes into whatever now sits at that byte, and
the kernel reads stale data.

**The build is clean. The xclbin is valid. The answers are wrong. There is no
error message anywhere.** That is the whole problem.

## This is not only an upstream problem

The move to upstream mlir-aie is what exposed this, because upstream removed
`--alloc-scheme=basic-sequential` and its allocator walks buffers in a
different order. But the hole is in FastFlowLM's own build system and it does
not close when you go back to the fork:

* `rtp_addresses.lock.txt` looks thorough (1901 buffer lines) and is not. Of
  the 163 artifacts that declare at least one RTP and are used by a shipped
  model, it covers **58**. 105 are not covered, and **88 of those have no
  build-time check of their own either** (66 build units).
* The lock file can only ever cover a unit that writes an `rtp_addresses*.txt`
  during its build, and only **53 of 221 units** do. A unit that does not
  write one can never appear in it, however many RTPs it has.
* **27 of 102** units ported so far had an RTP that a clean build put in the
  wrong place.
* You do not need to change mlir-aie at all to move a buffer. Raising a core's
  `stack_size` does it: the stack grows up from address 0, so every unpinned
  buffer above it slides. One unit was raised by 64 bytes and an RTP moved by
  exactly 64; another was raised by 192 and its RTP went from 61440 to 15040.
  Both silently. **Re-run `verify_rtp.py` after every `stack_size` change.**
* A unit can be right for one model and wrong for another. One conv unit's
  record allowed either 49152 or 49664; only 49664 is legal for three of its
  seven models, and the old checker said VERIFIED anyway. This is why the
  check is per model, not against the union of allowed addresses.

## The tools

| File | What it does |
|---|---|
| `verify_rtp.py` | the check. Reads `input_with_addresses.mlir` from a build and compares every load-bearing RTP with what the engine writes |
| `dump_buffer_addresses.py` | writes `buffer_addresses.json` for one finished build: every buffer, its core tile and the address the compiler gave it. CI runs it for every build it makes, ported or not and passed or failed (when aiecc got as far as placing buffers), and uploads the results with each build's `rtp_addresses.txt` as `devkit-xclbins-addresses-shard-<n>` |
| `rtp_lib.py` | the shared library behind the others. Not run directly |
| `engine_rtp_map.json` | the snapshot: which engine hard-codes which address for which buffer |
| `pins.override.json` | hand-confirmed records, each with a `why` naming the engine line somebody actually read |
| `audit_units.py` | runs `verify_rtp.py` across many units and summarises |
| `build_one.sh` | build one unit for one MODEL_TYPE, verify its RTPs, keep the result |
| `sweep_mt.sh` | `build_one.sh` over several MODEL_TYPEs, then prove each one is still on disk |
| `check_artifacts.py` | proves a recorded build is still there with the bytes recorded |

## Using it

After a build:

```bash
python3 -I tools/rtp/verify_rtp.py --unit Qwen3_5/qwen3_5_decoding \
    --model-type QWEN3_5_4B --build-dir /path/to/unit/build/QWEN3_5_4B
```

Per model, or per build variant, when one artifact serves several:

```bash
... --model qwen3.6-moe:35b-a3b
... --variant <variant label from pins.override.json>
```

Prove the checker itself still works (31 checks, including that it really does
fail on a bad pin):

```bash
python3 -I tools/rtp/verify_rtp.py --self-test
```

### The five outcomes

The important design decision here: "pass" and "nobody checked anything" are
not the same word. An earlier version used one word for both, and that hid a
genuinely moved RTP.

| Outcome | Meaning | Exit |
|---|---|---|
| `VERIFIED` | at least one RTP was compared, and every one matches | 0 |
| `NO-RTPS-EXPECTED` | this design has no RTP, and someone wrote down why | 0 |
| `NO-ENGINE` | it has RTPs, but no shipped model uses this artifact | 0 |
| `UNKNOWN` | nothing was checked. Not a pass | 3 |
| `MISMATCH` | an RTP is at the wrong address, or has vanished | 1 |

Exit 2 means the tool could not run at all. Treat anything but 0 as a failure.

`CONFLICT:` lines go to stderr when two sources disagree about an address.
They are not an outcome on their own; read them, because one of the two is
wrong.

### Sweeping

```bash
FLM_RTP_WORK=/var/tmp/rtp tools/rtp/sweep_mt.sh <unit-dir> <unit-path> TEXT SHARE VISION
```

`sweep_mt.sh` ends by asking `check_artifacts.py` to prove that every
MODEL_TYPE it called a success really has its own kept artifact. That check
exists because it used not to: `build_one.sh` starts each build with
`rm -rf build`, so each MODEL_TYPE deleted the one before it while all of them
were still recorded as kept. 44 of 145 recorded builds were lost that way.

## Environment

Nothing is hard-coded to one machine. These variables change where things are:

| Variable | Default |
|---|---|
| `FLM_RTP_WORK` | `$TMPDIR/flm-rtp-work` — logs and the kept-build record |
| `FLM_AIE_ENV` | unset — a script to source for mlir-aie and Peano. Leave it unset inside the `aie-build` image, where the environment is already right |
| `FLM_DEVKIT_DIR` | three levels up from here, i.e. `flm-dev-kit` |
| `FLM_ENGINES_JSON` | `$FLM_DEVKIT_DIR/FLM_DLL/engines.json` |
| `FLM_XCLBIN_DIR` | two levels up, i.e. `FLM_Xclbin` |

## What these tools still cannot catch

Worth knowing before you trust a green run:

* a build file from the **wrong unit** handed to `--build-dir`
* an RTP the engine writes to a core that has **no such buffer** at all
* a **wrong number in `pins.override.json`**. The record is only as good as
  the person who read the engine line. A `why` string has pointed at the wrong
  line twice. Trust the number, re-derive the justification
* 83 `rtp_write` sites in the engine that the extractor could not resolve to a
  constant, so they are not in the map
* `audit_units.py --discover` only finds build trees with `build` in the path,
  so it misses kept artifacts under `artifacts/<MODEL_TYPE>/`. Give it units
  explicitly rather than relying on discovery

`engine_rtp_map.json` is a snapshot. If someone edits an engine constant, the
tools keep answering from the old snapshot — `rtp_lib.stale_warning()` checks
the timestamps and says so, but only if the engine sources are in the tree.
