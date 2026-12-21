<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Porting a build unit to upstream mlir-aie

## What this document is

This is a checklist for moving one `flm-dev-kit/FLM_Xclbin/<unit>` directory off
the old pinned fork of mlir-aie (`github.com/ngdxzy/mlir-aie`, branch
`flm_build`) and onto upstream `Xilinx/mlir-aie` main, which the dev kit now
installs from the prebuilt `mlir_aie` wheel. The exact versions are in
`toolchain.lock` beside this file.

**Who it is for:** anyone picking up one of the build units that has not been
ported yet. There are many. Work top to bottom; each error below is printed
with the exact text it produces, so you can match it by eye.

**The migration is INCOMPLETE.** Some units are ported and build, some are
ported and unverified, and many are untouched. This document does not say
which is which. `UPSTREAM_STATUS.md` in this same folder is the record of what
is and is not done. Read it first, then come back here.

Two things changed that make a build look clean and compute wrong numbers:
the fork used to add 32 bytes to a requested buffer address, and the fork's
buffer ordering flag is gone. Those are steps 4a and 4b in section 3. Read
them even if you skim everything else.

### Words used here

- **IRON** - the Python package `aie.*`. A unit's `iron/*.py` files use it to
  print an `.mlir` file to standard output.
- **aiecc** - the tool that turns that `.mlir` plus per-tile `.o` files into an
  `.xclbin`. On upstream it is a C++ program called `aiecc`. There is no
  `aiecc.py` any more, and no `aie.compiler.aiecc` Python module.
- **Peano** - `llvm-aie`, the `clang++` that compiles per-tile AIE C++.
- **RTP** - run-time parameter buffer. The host writes a number into it at a
  fixed address while the kernel is running. If the address moves, the host
  writes into the wrong place and the kernel reads stale data. No error, just
  wrong answers.
- **pin** - giving a buffer an explicit `address =` so the compiler must put it
  exactly there.
- **MODEL_TYPE** - a make variable that selects one build variant of a unit.
  One unit can have several, and they are different files.

### Units already ported, and what each one shows

The finished sources are the best reference. Read the ported unit, not a
description of it. These are the ones that were ported first, in order, with
the problem each one is a good example of:

| Unit | What it shows |
|---|---|
| `dequant_mm_512x512x512` | the simplest shape |
| `Qwen3_5/qwen3_5_decoding` | one tile class per kernel |
| `dequant_mm_bfp16_acc16_512x1024` | a unit that already had a compatibility shim |
| `Qwen3_5/lm_head_npu_bin` | one object file, one `external_func` |
| `Qwen3_5/gated_attention_prefill` | an RTP that moved silently |
| `Qwen3_5/conv1d_prefill` | an RTP pinned per build variant |
| `Qwen3_5/gate_delta_net_prefill` | `shim_dma_allocation` plus a symbol clash |
| `dequant_mm_bfp16_rtm2_glu_512x512x512` | already pinned in source |
| `MM/host7_mt_variant_bias` | `allocation_scheme`, `Scalar`, `MemRef` |
| `VisionAttention/hostAttention_whoel_array` | shared parent makefiles |
| `Qwen3_8/gate_delta_net_verify` | the largest edit of the first round |
| `flm-dev-kit/aie2p-launchlib/launchlib/tools/make_package.py` | the switches packer |
| `Qwen3_5/prefill_switches`, `verify_switches`, `vision_switches` | the `build.sh` shape |
| `Qwen3_5/gated_attention_prefill_chunked` | a leaf unit of a switches app |
| `Qwen3_5/lm_head8` | a leaf unit of a switches app |
| `Qwen3_5/dflash2_layer` | needs upstream main's Peano |
| `Qwen3_8/gated_attention_verify` | a leaf unit of a switches app |

The patch files that produced these ports were kept in a separate working
tree and are not in this repository. Use the ported units themselves.

---

## 0. Before you start

### The toolchain

Build inside the CI image, `ghcr.io/rocm/fastflowlm/aie-build`, built from
`docker/aie-build.Dockerfile` at the repository root. Inside that image the
environment is already set up: `aiecc` is on `PATH`, the IRON wheel is the
active virtual environment, and **there is no setup script to source**.

Two Peanos are installed, on purpose:

| Which | How to select it |
|---|---|
| upstream main's pin | the default, `$PEANO_INSTALL_DIR` |
| the older FastFlowLM one | `PEANO_INSTALL_DIR=$FLM_PEANO_INSTALL_DIR make ...` |

**Use the default, main's.** That is the decision for this port, and every
build in the tree now makes with it: nothing selects the older one. Section 6
covers the one thing the newer Peano changes - cores want a bigger stack - and
what to do about it.

If you build outside the image, point `$FLM_AIE_ENV` at a script that sets up
mlir-aie and Peano; `tools/rtp/build_one.sh` and `tools/rtp/sweep_mt.sh` source
it when it is set. Leave it unset inside the image.

### A pristine copy

Keep an untouched copy of the unit, or use version control, so you can diff
the finished port at the end. Several steps below tell you to compare your
unit against a pristine sibling, and you cannot do that once you have edited
both.

### Building one unit

```bash
cd flm-dev-kit/FLM_Xclbin/<unit>
make bitstream [MODEL_TYPE=<T>] 2>&1 | tee "$FLM_RTP_WORK/<unit>.log"
```

`$FLM_RTP_WORK` is where the RTP tools keep their logs and their record of
kept builds; it defaults to `$TMPDIR/flm-rtp-work`. Set it to any directory
outside the checkout.

Work one error at a time.

---

## 0.1 Two rules that cost this project 44 builds. Read them.

Each describes a mistake that was made, not one that might be made.

### Rule 1. One MODEL_TYPE is one artifact. Never let a second build eat it.

A unit built with two MODEL_TYPEs gives two different files. `build_one.sh`
starts every build with `rm -rf build`, so a sweep used to leave only the last
MODEL_TYPE on disk while recording all of them as kept successes. **44 of 145
recorded builds (30%) turned out to have no artifact of their own.** Scoping
the output under `build/<MODEL_TYPE>/` does not save you: the `rm -rf build`
is above it.

Three things wipe a build tree, not one:

1. `build_one.sh`'s own `rm -rf build` (and `rm -rf ../build` for a unit with
   no `makefiles/` of its own);
2. the unit's Makefile, when the compiler flags or IRON arguments change
   (`Compiler flags changed, wiping build/...`);
3. a `.switches` app rebuilding its leaf units **in place**:
   `(cd "$unit" && rm -rf build && make kernel)`. `make kernel` stops at the
   object files, so the leaf is left with no bitstream. This is how four
   single-MODEL_TYPE units lost their builds.

So, always:

```bash
# right: one kept artifact per MODEL_TYPE, and a check that they are all there
tools/rtp/sweep_mt.sh <unit-dir> <unit-path> MT1 MT2 MT3
```

`build_one.sh` copies each finished design to `<unit>/artifacts/<MODEL_TYPE>/`,
which no wipe can reach, and records its sha256 in an `artifacts_manifest.tsv`
under `$FLM_RTP_WORK`. `sweep_mt.sh` ends by proving every MODEL_TYPE it called
a success really has its own kept copy, and fails if one does not. Watch the
`kept_rc=` field on the `SWEEP` line - `ok=13` on its own means nothing.

Before you believe any earlier build:

```bash
python3 -I tools/rtp/check_artifacts.py                     # everything
python3 -I tools/rtp/check_artifacts.py --unit <unit-path>
```

It says which recorded artifacts are missing or have changed since they were
recorded. **A recorded build with no artifact is not a build.**

### Rule 2. An artifact is right or wrong PER MODEL, not per artifact.

One artifact can be loaded by many models. Each model runs on its own engine,
and two engines can hard-code different addresses for the same buffer. An
earlier `verify_rtp.py` compared a build against the union of every consumer's
addresses, so a file that was right for one model passed for a model it was
wrong for. That is how a `CONV_T=16` `conv.xclbin`, pinned at 49152, printed
VERIFIED while three of its seven models write only 49664.

The tool now checks once per model that loads the artifact, so you get this
for free. What you must do is feed it the right facts:

- When a record lists **more than one address**, it must say how to read the
  list, or the tool answers UNKNOWN and that is not a pass. Four ways:

      "mode": "all"        every address is in use in one build at once -
                           an even-row / odd-row pair. All must be present.
      "mode": "base"       the first address is where the buffer starts; the
                           rest are fields the engine writes inside it.
      "by_model": {...}    which model tag needs which address.
      "by_variant": {...}  which design or build flag needs which address;
                           matched against MODEL_TYPE, or --variant.

- When one unit builds **several designs of one artifact** (two vision matmul
  designs mapped to the same artifact name, for example), the artifact name
  cannot say which design a build is. Record `by_variant` and let the
  MODEL_TYPE carry it.

- When the tool prints **CONFLICT**, stop. It means the models that load this
  artifact need different addresses, so one file cannot serve them all. The
  unit needs a build per model, and `kernel_assignment.json` should point each
  model at its own artifact. Report it; do not pick one and move on.

```bash
# the default: check against every model that loads this artifact
python3 -I tools/rtp/verify_rtp.py --unit <unit> [--model-type <T>] --build-dir build

# one model only, when you know which one you are building for
python3 -I tools/rtp/verify_rtp.py --unit <unit> --model qwen3.6-moe:35b-a3b ...

# name the design, when one unit builds several of one artifact
python3 -I tools/rtp/verify_rtp.py --unit <unit> --variant convb ...
```

Re-check everything that is on disk, including batches no hand-written list
ever covered:

```bash
python3 -I tools/rtp/audit_units.py --discover
```

`tools/rtp/README.md` is the guide to these tools, including what they still
cannot catch.

---

## 1. The checklist

There are 24 steps. Steps 1 to 5 are safe to run with `sed` over every unit at
once. Steps 6 to 24 need you to read the file.

**Start with step 17.** It says to look for an already-ported sibling before
you run any of this, and it is usually the fastest route by a long way.

### Step 1 (sed-safe) - Python import paths

Four module paths moved. Upstream dropped the `ext` level in two package
trees, and folded the trace enums into one `events` module.

| Old | New |
|---|---|
| `from aie.helpers.dialects.ext.scf import ...` | `from aie.helpers.dialects.scf import ...` |
| `from aie.extras.dialects.ext.arith import ...` | `from aie.extras.dialects.arith import ...` |
| `from aie.utils.trace_events_enum import ...` | `from aie.utils.trace.events import ...` |
| `from aie.utils.trace import ...` | `from aie.utils.trace.events import ...` |

Note the last row. `import aie.utils.trace as trace_utils` is **still
correct** and must not be touched. Only the `from ... import` form moved.
The sed below anchors on `from `, so it leaves the plain `import` alone.

```bash
sed -i \
  -e 's#from aie\.helpers\.dialects\.ext\.scf import #from aie.helpers.dialects.scf import #' \
  -e 's#from aie\.extras\.dialects\.ext\.#from aie.extras.dialects.#' \
  -e 's#from aie\.utils\.trace_events_enum import #from aie.utils.trace.events import #' \
  -e 's#from aie\.utils\.trace import #from aie.utils.trace.events import #' \
  iron/*.py iron/**/*.py
```

**The sed misses the module-import form.** It anchors on `ext.` with a
trailing dot, so

```python
    from aie.extras.dialects.ext import arith      # imports the MODULE
```

slips through and fails at build time. Seen in `GPTOSS/gpt_npu_bin`
(`iron/attn.py`). Grep for the string rather than trusting the sed:

```bash
grep -rn 'dialects\.ext' iron/
```

`aie.extras.context.mlir_mod_ctx`, `aie.extras.types as T`,
`aie.dialects.aie`, `aie.dialects.aiex`, `aie.dialects.memref` and
`aie.ir` are all unchanged. `aie.extras` is **not** gone: the wheel vendors it.

Scale across the dev kit: 787 files import the `scf` helper, 605 import the
trace enums, 82 import the arith helper.

### Step 1b (sed-safe) - two value classes were renamed

**Errors:**

    ImportError: cannot import name 'MemRef' from 'aie.extras.dialects.memref'
    ImportError: cannot import name 'Scalar' from 'aie.extras.dialects.arith'

The vendored `eudsl-python-extras` renamed them. `MemRef` is now `MemRefValue`
and `Scalar` is now `ScalarValue`. Import under the old name so nothing else in
the file has to change:

```bash
sed -i \
  -e 's/^\(\s*\)MemRef,$/\1MemRefValue as MemRef,/' \
  -e 's/^\(\s*\)Scalar,$/\1ScalarValue as Scalar,/' \
  -e 's/\bimport MemRef$/import MemRefValue as MemRef/' \
  -e 's/\bimport Scalar$/import ScalarValue as Scalar/' \
  iron/*.py
```

Scale: 43 files import `MemRef`, 2 import `Scalar`. In every one checked so
far the name is never actually used - it is a dead auto-import - but the
import itself still fails the script.

### Step 1c (sed-safe) - dead imports that used to come for free

**Errors:**

    ModuleNotFoundError: No module named 'sympy'
    ModuleNotFoundError: No module named 'pyparsing'

The old toolchain installed `python/requirements_extras.txt`, which dragged in
`sympy` and `pyparsing`. Upstream dropped that file, so these imports fail.
They are editor auto-imports: nothing uses `use`, `col` or `C`.

```bash
sed -i \
  -e '/^from sympy import use$/d' \
  -e '/^from sympy import true, use$/d' \
  -e '/^from pyparsing import col$/d' \
  -e '/^from pyparsing import C, col$/d' \
  -e '/^from matplotlib\.pylab import uint$/d' \
  -e '/^from matplotlib\.cbook import ls_mapper$/d' \
  -e '/^from matplotlib\.pyplot import sca$/d' \
  iron/*.py
```

Scale: 43 files across the dev kit (41 `from sympy import use`, 10
`from pyparsing import col`, 8 `from pyparsing import C, col`, 2
`from sympy import true, use`), plus 5 files that import `matplotlib`.

**The list of packages the old environment dragged in is not closed.**
`matplotlib` turned up later than the other two, in
`Qwen3_6/qwen3_6_moe_decoding` (`iron/layer_aie.py` and `iron/router_tile.py`),
and cost a build cycle. One of the five matplotlib lines is indented, so the
anchored sed above misses it. Grep before you build:

```bash
grep -rn '^ *from \(sympy\|pyparsing\|matplotlib\) ' iron/
```

Delete whatever it prints. In every case so far the imported name is never
used.

Do **not** pip-install the two packages instead. Deleting the dead line is the
real fix, and it keeps the environment honest.

### Step 1d (sed-safe) - `aie.tile(allocation_scheme = ...)` is gone

**Error:**

    TypeError: tile() got an unexpected keyword argument 'allocation_scheme'

This is the per-tile twin of `--alloc-scheme` (section 3) and went with it.
Delete it:

```bash
sed -i -e 's/, *allocation_scheme="basic-sequential"//' iron/*.py
```

**That sed only catches the literal string.** A unit may pass a *variable*
instead, which the sed misses and which then fails at build time:

```python
    tile(col, row + 2, allocation_scheme = scheme)
```

So grep for the keyword, not the value:

```bash
grep -rn 'allocation_scheme' iron/
```

**Read the comment next to it before you delete it.** In `Gemma4/decoding` the
scheme was there so Peano's linker script would leave a `.data`/`.bss` tail
above the top buffer. Deleting it was safe only because that unit's
`iron/attn.py` already hand-pins the tile's buffers bottom-up from
`ATTN_KV_STACK_BYTES`, which has the same effect. The finished comment is in
`Gemma4/decoding/iron/utils.py`; read it, it is the worked example. A unit
that sets `allocation_scheme` and does **not** hand-pin its layout could break
silently when you remove it, so check for a hand layout first.

18 files in the dev kit use it. After deleting it, read section 3: the tiles
that carried it are exactly the tiles whose buffer layout you must now check.

**Do not try to put it back.** The question comes up whenever a unit's RTPs
move: "the old build kept them in place with `basic-sequential`, so can we ask
for that again?" No. The keyword does not exist upstream and has no
replacement (section 3). An explicit `address` is strictly better, because
upstream places a pinned buffer **before** the allocator search runs and fails
the build loudly when a pin cannot be met, whereas the old flag only kept pins
by luck of ordering. The pin alone is the correct and sufficient fix.

### Step 2 (sed-safe) - the AIECC_FLAGS stanza

This is the big one. About 193 `bitstream.mk` files and 129
`mlir_bitstream.mk` files hold a near-identical copy, and 346 files call
`aiecc.py`.

**Old, in full:**

```make
AIECC_FLAGS := --aie-generate-cdo --no-compile-host
ENABLE_CHESSCC ?= 0
ifeq ($(ENABLE_CHESSCC),1)
AIECC_FLAGS += --xchesscc --xbridge
else
AIECC_FLAGS += --no-xchesscc --no-xbridge
endif
```

**New, paste this verbatim:**

```make
# Upstream mlir-aie: aiecc is a C++ binary named `aiecc` (no .py).
# Output selectors are --get-<thing>. Host building is opt-in, Peano is the
# default compiler and linker, and --alloc-scheme is gone, so
# --no-compile-host / --no-xchesscc / --no-xbridge / --aie-generate-cdo /
# --alloc-scheme=basic-sequential all simply disappear.
# --get-input-with-addresses is needed: the file is no longer written by default.
AIECC_FLAGS := --no-progress --get-input-with-addresses
ENABLE_CHESSCC ?= 0
ifeq ($(ENABLE_CHESSCC),1)
AIECC_FLAGS += --xchesscc --xbridge
endif
```

Some 25 copies add `--alloc-scheme=basic-sequential` (or
`--alloc-scheme basic-sequential`) in the `else` branch or in the `:=` line.
Delete it. There is no replacement. Section 3 says what to do instead.

If a unit does not read `input_with_addresses.mlir` anywhere, you may drop
`--get-input-with-addresses` and save a file write. Keeping it is harmless.

Then the recipe lines:

```bash
sed -i \
  -e 's#\baiecc\.py\b#aiecc#g' \
  -e 's#--aie-generate-xclbin#--get-xclbin#g' \
  -e 's#--aie-generate-npu-insts#--get-npu-insts#g' \
  -e 's#--aie-generate-txn#--get-txn#g' \
  makefiles/*.mk
```

`--xclbin-name=`, `--npu-insts-name=`, `--txn-name=` and `-n` are unchanged.

The flag table:

| Old flag | What to do |
|---|---|
| `--aie-generate-cdo` | delete (the CDO is an internal step of `--get-xclbin`) |
| `--aie-generate-xclbin` | `--get-xclbin` |
| `--aie-generate-npu-insts` | `--get-npu-insts` |
| `--aie-generate-txn` | `--get-txn` |
| `--no-compile-host` | delete (host building is opt-in, `--get-host`) |
| `--no-xchesscc` | delete (Peano is the default) |
| `--no-xbridge` | delete (Peano's lld is the default) |
| `--alloc-scheme=basic-sequential` | delete, then see section 3 |

There is also a generic form, `--get=<file name>`, for outputs that have no
`--get-<thing>` shorthand. Step 21 needs it.

Passing an old flag is a hard error, never a silent no-op:

    aiecc: Unknown command line argument '--aie-generate-cdo'.

### Step 3 (sed-safe) - the `adf.h` compile error

Every unit's `common.mk` needs one extra define, or no kernel compiles.

**Error:**

    .../mlir_aie/include/aie_api/adf/stream.hpp:12:10: fatal error:
        'adf.h' file not found

**Cause.** `aie_api/aie.hpp` includes `aie_adf.hpp` whenever `__AIENGINE__` is
defined, and Peano always defines it. `aie_adf.hpp` includes `<adf.h>`, which
only ships with Vitis. Upstream's own `programming_examples/makefile-common`
works around this by pre-tripping the include guard.

**Fix**, in `makefiles/common.mk`:

```make
# Upstream mlir-aie port: aie_api's aie_adf.hpp pulls in <adf.h>, a Vitis-only
# header Peano does not have. Pre-tripping its include guard skips it.
# -ffunction-sections -fdata-sections -fstack-size-section let aiecc measure
# each core's stack itself (it now does this check internally).
NO_ADF_FLAGS = -D__AIE_API_AIE_ADF_HPP__
PEANO_SECTION_FLAGS = -ffunction-sections -fdata-sections -fstack-size-section
```

then append `${NO_ADF_FLAGS} ${PEANO_SECTION_FLAGS}` to the end of the
`PEANOWRAP2P_FLAGS` line (and to `PEANOWRAP2_FLAGS` if the unit uses it).

**Define the two variables OUTSIDE any conditional, and patch every branch.**
Some units define `PEANOWRAP2P_FLAGS` more than once, inside an
`ifneq ($(ENABLE_EMULATION_IN_COMPILER),0) ... else ... endif`. If you put the
two variable definitions inside the first branch, the MODEL_TYPEs that take the
`else` branch expand them to **nothing**, and you get the `adf.h` error again -
but only for those MODEL_TYPEs, so a unit can look ported until someone builds
a variant you did not.

This really happened. `MM/host7_mt_variant_bias` was ported and shipped
against `QWEN3_5_4B-VISION-MM`, which sets `ENABLE_EMULATION_IN_COMPILER=1`.
The two `-HIGH` MODEL_TYPEs set it to 0, take the `else` branch, and failed
with `adf.h file not found` the first time anyone built them. The silent half
is worse: `-fstack-size-section` went missing too, so aiecc could not measure
the stack and would only have warned.

So: `grep -c PEANOWRAP2P_FLAGS makefiles/common.mk` before you edit. If it is
more than 1, hoist the definitions above the `ifneq` and append the two
variables to **every** definition.

No kernel in the dev kit uses `adf::` symbols, so this only hides dead code.

The three section flags are not strictly needed to build, but aiecc now adds
up each core's stack itself and warns when it cannot. Without them you get:

    warning: no stack size information for 1 function(s) this core reaches,
    so its requirement is at least 512 bytes and may be higher; compile the
    affected source with -fstack-size-section ...

A leftover warning about `_ZN19__llvm_libc_..._6memcpyEPvPKvj` is normal: that
is Peano's own libc, which you do not compile. Ignore it.

### Step 4 (sed-safe) - `dma_start(channel_index = ...)`

**Error:**

    TypeError: dma_start() got an unexpected keyword argument 'channel_index'

The keyword is now `channel`. 343 files use the old name.

```bash
sed -i '/dma_start(/ s/channel_index\( *\)=/channel\1=/' iron/*.py
```

The `/dma_start(/` address matters. A few files also have a local helper
`def ping_pong(channel_dir, channel_index, bodies)`. Renaming that parameter
would be harmless but pointless, and in a multi-line `dma_start(` call the
keyword sits on its own line. For those, see step 9.

### Step 5 (script) - `dma_bd` lost `dimensions` and renamed `len`

**Error:**

    TypeError: aie.dialects._aie_ops_gen.DMABDOp() got multiple values
        for keyword argument 'len'

or

    TypeError: DMABDOp.__init__() got an unexpected keyword argument 'dimensions'

**What changed.** The old call took one list of `(size, stride)` pairs. The
new one takes two parallel lists, and `len` was renamed to `transfer_len` so
it does not shadow Python's builtin.

Old:

    aie.dma_bd(buf, offset = 0, len = N, dimensions = [(s0, t0), (s1, t1), (s2, t2)])

New:

    aie.dma_bd(buf, offset = 0, transfer_len = N, sizes = [s0, s1, s2], strides = [t0, t1, t2])

**The order is unchanged.** Both lists are outermost dimension first, exactly
as the old pair list was. `aie.dma_bd(buf)` with no other arguments needs no
change at all.

Scale across the dev kit: 2297 literal lists and 515 variables.

This is too much to do by hand, so it was done with a small script. That
script was kept in the porting working tree and is not in this repository. If
you write one, these are the things it has to get right, each of which was a
real bug:

- When `dimensions` is a **variable**, keep the variable instead of expanding
  it:

      dimensions = self.q_in_order
        ->  sizes = [dim[0] for dim in self.q_in_order],
            strides = [dim[1] for dim in self.q_in_order]

- Skip anything inside **quotes**. A docstring that shows the old call is not
  code. `dequant_mm_bfp16_acc16_512x1024/iron/utils.py` has one, and it
  crashed an early version of the script.
- Skip any dimension entry that is not a `(size, stride)` pair.
- **Multi-line calls.** About 75 calls across the dev kit spread over more
  than one line. A line-at-a-time script cannot see the end of the call. Find
  the matching bracket instead, however many lines it takes.

These two regular expressions cover almost all of the multi-line shapes if you
are patching by hand:

```python
import re

# literal list, "len=" and "dimensions=" on their own lines
lit = re.compile(r"dma_bd\((\w+(?:\[\d+\])?), offset=([^,]+), len=([^,]+),\s*\n"
                 r"(\s*)dimensions=\[([^\n]*)\]\)")

# the same, but dimensions is a variable
var = re.compile(r"dma_bd\((\w+(?:\[\d+\])?), offset=([^,]+), len=([^,]+),\s*\n"
                 r"(\s*)dimensions=(\w+)\)")
```

For the variable form the replacement keeps the variable:
`sizes = [dim[0] for dim in VAR], strides = [dim[1] for dim in VAR]`.

`objectfifo`'s `dimensionsToStream` / `dimensionsFromStreamPerConsumer` are
**not** affected. They keep the old pair-list form. No unit in the dev kit
uses them anyway.

Step 24 is the trap this rewrite leaves behind. Read it.

### Step 6 (judgement) - move `link_with` from the core to the function

**Error:**

    TypeError: Core() no longer accepts link_with. Set link_with= on each
    external_func() declaration instead; the aie-assign-core-link-files pass
    aggregates them onto the core.

**What changed.** The object file used to be named on the core. Now it is
named on the `external_func` declaration, and a pass called
`aie-assign-core-link-files` walks the direct call edges from each core to
find which object files that core needs. 344 files name `link_with` on a
core.

**Why this needs judgement.** You must put `link_with` on a function that the
core actually calls. The pass only follows direct `func.call` edges; it does
not follow `func.call_indirect`. If a core calls two external functions from
two different object files, both declarations need their own `link_with`.

Most FastFlowLM units have the simple shape: one tile class, one
`external_func` declaration, one `@aie.core`. Some do not.
`Gemma4/fused_prefill` has three cores and three object files, and two of them
name the object through a variable rather than a literal:

```python
    @aie.core(ct, link_with = cfg.kernel_obj, stack_size = 1024 * 3)   # a dataclass field
    fn = mctx.func(g['func'], [...])                                   # g['obj'] is the object
```

The rule does not change: **pass the same expression that used to go to the
core**, at the `external_func` declaration that this core actually calls.

```python
    fn = mctx.func(g['func'], [...], link_with = g['obj'])
    @aie.core(ct, stack_size = 3136)
```

For the simple shape the edit is:

1. In `iron/utils.py`, let the wrapper pass the argument through:

```python
    def func(self, name: str, inputs: List[Any], link_with: str = None):
        # Upstream mlir-aie moved link_with from aie.core() to external_func().
        this_func = aie.external_func(name, inputs, link_with = link_with)
```

2. At the declaration, add `link_with = link_with`:

```python
        self.attn_qk = ctx.func("attn_qk", [...], link_with = link_with)
```

3. On the core, delete the argument:

```python
        @aie.core(self.ct, stack_size = self.stack_size)
```

Watch out for one trap: some `ctx.func` wrappers de-duplicate by name and
return the already-declared function, silently dropping the second
`link_with`. That is fine when the same name always means the same object
file (the usual case), and wrong if two cores share a function name but need
different object files. Grep the unit for repeated `ctx.func("<name>"` before
you trust it.

`external_func` also gained `stack_size_override=` and `link_with_mode=`.
You will not need either.

### Step 7 (judgement) - `aie.packetflow` takes a `dests` list

**Error:**

    TypeError: packetflow.__init__() got an unexpected keyword argument 'dest'

**What changed.** One destination used to be three keywords. Now every
destination is a dict in one `dests` list, so a packet flow can fan out.

Old signature: `(pkt_id, source, source_port, source_channel, dest, dest_port, dest_channel, keep_pkt_header)`

New signature: `(pkt_id, source, source_port, source_channel, dests, keep_pkt_header, priority_route, vias)`

where each entry of `dests` is `{"dest": tile, "port": bundle, "channel": n}`.

200 files call `aie.packetflow`, almost always through a per-unit helper in
`iron/utils.py`. Change the helper once:

```python
def dma_s2mm_dest(dest_tile, ch: int):
    # Upstream mlir-aie's aie.packetflow takes one `dests` list of dicts in
    # place of the old dest / dest_port / dest_channel keywords.
    return {
        "dests": [{"dest": dest_tile, "port": WireBundle.DMA, "channel": ch}]
    }
```

and at the two call sites replace `dest = X, **dma_s2mm_ch(ch)` with
`**dma_s2mm_dest(X, ch)`.

`aie.flow` (the non-packet path) is **unchanged**: it still takes
`source`, `source_bundle`, `source_channel`, `dest`, `dest_bundle`,
`dest_channel`.

**The raw op changed too, and differently.** A unit that builds a packet flow
out of `aie.PacketFlowOp` and `PacketDestOp` directly - which is what you do
for a multicast with several destinations - hits a **required positional**
operand list that did not exist before:

    PacketFlowOp(ID = pkt_id, vias = [])

Seen in `parakeet_tdt/dec_loop`. An empty list is the right value unless the
design really routes through an intermediate tile. `aie.packetflow`, the
helper, takes `vias` as a keyword with a default, so only the raw-op units
are affected.

### Step 8 (judgement) - buffer addresses, and the checks that read them

Two separate things broke here. Both come from the same file.

#### 8a. `input_with_addresses.mlir` moved and is no longer free

The old aiecc always left this file inside `<design>.mlir.prj/`. Upstream
does **not** write it unless you ask, and then it lands in the output
directory, next to the xclbin.

| What | Old path | New path |
|---|---|---|
| `input_with_addresses.mlir` | `${@D}/*/input_with_addresses.mlir` | `${@D}/input_with_addresses.mlir` |

So in `bitstream.mk`:

```bash
sed -i 's#\${@D}/\*/input_with_addresses.mlir#${@D}/input_with_addresses.mlir#g' makefiles/*.mk
```

and the flag `--get-input-with-addresses` must be in `AIECC_FLAGS` (step 2).
Without it you get a confusing downstream failure, not a missing-file error:

    error: no K_div_k / rtp_act buffers found

137 files mention `input_with_addresses`; 54 of them are `bitstream.mk`.

**The question to ask is NOT "how many `*_aie.py` scripts does this unit
have".** The output file name is fixed, so two aiecc runs in the same working
directory would overwrite each other's copy, and `common.mk` sets
`MAKEFLAGS += -j8`. Two units were suspected of this and **neither** has the
problem:

- `Gemma4/verify_decoding` has `DESIGN ?= fused8` and
  `IRON_BOTH_SRC := iron/$(DESIGN)_aie.py`, so one `make bitstream` builds
  **one** script. There is nothing to race.
- `parakeet_tdt/dec_loop` does build all three designs in one invocation, but
  its recipe is `mkdir -p ${@D}/$*` then `cd ${@D}/$* && aiecc ...`, so each
  design gets **its own working directory**. Upstream writes
  `input_with_addresses.mlir` relative to `--output-dir`, which defaults to
  the current directory, so the three copies cannot collide. This was proved,
  not assumed: a clean `make bitstream MODEL_TYPE=g1 -j4` gives three files
  with three different sizes and md5 sums.

So the real question is **"do two aiecc runs share a working directory?"**,
which is one look at the `cd` in the recipe. If they do, give each its own
`--output-dir=<design>` or build them serially. The count of scripts tells you
nothing.

That said, a multi-design unit does break the **driver**: `build_one.sh`
points `verify_rtp.py` at the whole build directory, and three designs that
legitimately disagree about a buffer make the tool exit 2, so a healthy unit
prints `RTP_FAIL`. Verify each design on its own with `--mlir`, and put that
per-design call into the unit's own xclbin recipe so it runs on every build.

#### 8b. The grep patterns need widening

Upstream prints a `mem_bank` attribute between `address` and `sym_name` in
more cases than the fork did. Some units' greps already allow for it and some
do not. Make every one of them tolerant:

Old:

```
'address = [0-9]+ : i32, sym_name = "(K_div_k|rtp_act)_[0-9]+_[0-9]+"'
```

New:

```
'address = [0-9]+ : i32(, [a-z_]+ = [^,]+)*, sym_name = "(K_div_k|rtp_act)_[0-9]+_[0-9]+"'
```

and bump the `sed -E` capture-group numbers to match. The RTP scrape that
uses awk field positions,

```
grep "%RTP" | grep "aie.buffer" | awk '{print $1, $6}' | sed 's/%//g'
```

still works unchanged: field 6 is still the address.

### Step 9 (judgement, per kernel) - anything the script skipped

- Multi-line `dma_bd(` calls (about 75 across the dev kit). See step 5.
- Multi-line `dma_start(` calls where `channel_index = channel,` is on its own
  line.
- The two `quick_route.py` files (`MiniCPM5/moe_decoding`,
  `Hy_mem_30BA3B/moe_decoding`). They import `aie.compiler.aiecc.main`, which
  is **gone with no replacement**. They must be rewritten, not ported.
- The `*_switches` units' `build.sh`. They hard-code the old core ELF name
  `design.mlir.prj/main_core_<col>_<row>.elf`. The new name is

      <design>.mlir.prj/elfs_main_core_<col>_<row>/elfs_main_core_<col>_<row>.elf

  and `--get-xclbin` already leaves it there. 15 files mention `main_core_`.
  Section 7 has the finished recipe for these units.
- `make instructions` with `--get-npu-insts` writes nothing for a design that
  has no `aiex.runtime_sequence`, because there is no sequence to emit.
  `dequant_mm_512x512x512` is one of these. This is not a regression to chase:
  `make bitstream` does not use that target and neither does CI. `-n` (dry
  run) is still fine and still writes the file when there is a sequence.

### Step 10 (judgement) - `shim_dma_allocation` takes a tile, not a column

**Error:**

    ValueError: Operand 0 of operation "aie.shim_dma_allocation" must be a Value
        (is not a Value)

Old: `shim_dma_allocation(sym_name, channel_dir, channel_index, col)`
New: `shim_dma_allocation(sym_name, tile, channel_dir, channel_index)`

The column number became the shim tile itself, and it moved to second place.
Every design that calls it already has the tile in a variable, because it made
it a line or two earlier:

```python
    shimtile = tile(col = i, row = 0)
    ...
    shim_dma_allocation(name, shimtile, DMAChannelDir.MM2S, 0)
```

### Step 11 (judgement) - a symbol name may be used only once

**Error:**

    error: unknown: redefinition of symbol named 'S_IN_SHIM_0'
     note: see current operation: "aie.shim_dma_allocation"(...) <{... sym_name = "S_IN_SHIM_0"}>

`aie.shim_dma_allocation` is now a symbol, and so is `memref.global`. The old
driver let a design give both the same name; upstream's verifier does not.
Upstream's own object-fifo lowering avoids the clash by suffixing the
allocation (`@in` for the global, `@in__shim_alloc` for the allocation).

In FastFlowLM the pair looks like this:

```python
    memref.global_(name, T.memref(size, T.bf16()), sym_visibility = "public")
    shim_dma_allocation(name, shimtile, DMAChannelDir.MM2S, 0)
```

**Rename the `memref.global`, not the allocation.** The allocation is the
functional op - it configures the shim DMA channel - while the global only
declares a shape. In the three units checked
(`Qwen3_5/gate_delta_net_prefill`, `MM/host7_mt_variant_bias`,
`VisionAttention/hostAttention_whoel_array`) nothing refers to the global at
all: their `aiex.runtime_sequence` is commented out and the host programs the
shim DMAs itself. So:

```python
    memref.global_(name + "_decl", T.memref(size, T.bf16()), sym_visibility = "public")
    shim_dma_allocation(name, shimtile, DMAChannelDir.MM2S, 0)
```

Before you do this, grep the unit for the name. If a live
`aiex.npu.dma_memcpy_nd(metadata = ...)` uses it, the metadata must follow
whichever symbol you keep.

### Step 12 (judgement) - a check that globs `*.elf` now sees probe ELFs

**Error:** a unit's own `check_rtp.py` reports every address as 0:

    error: K_div_k on row 4 col 7 is at 0, the host expects 5376

Upstream aiecc leaves two sets of ELFs in `<design>.mlir.prj/`:

    elfs_<dev>_core_<col>_<row>/elfs_<dev>_core_<col>_<row>.elf    the real one
    probeElfs_<dev>_core_<col>_<row>/probeElfs_...elf              a throw-away

The probe ELFs are what aiecc builds to measure stack and static data size.
Every buffer in them sits at 0. Any check that does
`glob("**/*.elf", recursive=True)` picks them up. Skip them:

```python
        if os.path.basename(elf).startswith("probeElfs"):
            continue
```

The old `core_(\d+)_(\d+)` regex still works on the new name and still gives
(col, row) in that order, so nothing else changes.

Make this edit and the `mem_bank` regex widening (step 8b) together: a unit
that has a `check_rtp.py` almost always needs both.

### Step 13 (judgement) - a unit may keep its kernel objects in its PARENT's `build/`

This is not an API change. It is a way to fool yourself into thinking you did a
clean build, and it bit this project once. Read it before you trust a build time
or a "which Peano built this" answer.

**How to spot it.** Look for a `makefiles/` directory inside the unit:

```bash
ls <unit>/makefiles
```

If the unit has one, `HOME_DIR` is the unit itself and everything it builds
lands in `<unit>/build/`. Nothing to worry about.

If the unit has **no** `makefiles/` directory but its parent does, the unit's
`Makefile` sets `HOME_DIR` to the parent, so `kernel.mk`'s

```make
KERNEL_O_DIR := ${HOME_DIR}/build/kernel
```

puts the per-tile `.o` files in **`<parent>/build/kernel/`**. That is on
purpose: sibling units under one parent share one set of compiled kernels.

**Why it matters.** `rm -rf build` inside the unit does not touch them. make
then sees every `.o` as up to date and only re-runs aiecc. You get:

- a build time that is wrong by an order of magnitude (1 second instead of 40);
- an xclbin whose core code came from **whatever Peano compiled those objects**,
  which may not be the Peano you think you are testing.

The second one is the dangerous half. Section 6 says a Peano change does not
move buffers, so `verify_rtp.py` still passes and the build still looks clean -
it just is not the build you meant to make.

**The fix.** Wipe the parent's `build/` as well:

```bash
cd <unit>
rm -rf build
if [ ! -d makefiles ] && [ -d ../makefiles ]; then rm -rf ../build; fi
```

`tools/rtp/build_one.sh` already does exactly this, so use that script rather
than calling `make` by hand when you want a measured, clean build.

**Who this hits.** `VisionAttention/hostAttention_whoel_array` is the known
one. Every unit ported so far under `generic_prefill_attention/`,
`generic_decoding_layer`, `Dequant_*`, `Gemma4/` and `Qwen3_5/` has its own
`makefiles/` and is unaffected. Check rather than assume: it is one `ls`.

### Step 14 (judgement) - upstream rejects a duplicate `aie.flow`

**Error:**

    error: 'aie.flow' op duplicates an earlier flow;
        (0, 0) DMA : 1 -> (0, 1) DMA : 0 is already declared

**What changed.** The old mlir-aie folded identical flows together without
saying anything. Upstream's verifier refuses the second one.

**The bug is in the source, not the toolchain.** The usual shape is a
`connect_dma` call that sits inside a loop over rows but does not actually
depend on the row, so the same shim-to-memtile flow is declared once per
iteration:

```python
    for col in range(n_cols):
        for row in range(n_rows):
            connect_dma(shim[col], mem[col], ...)   # same flow every `row`
```

**The fix** is to hoist the call out of the inner loop. That has exactly the
same meaning - the old build was discarding the duplicates anyway - so it is a
safe edit, not a behaviour change.

```python
    for col in range(n_cols):
        connect_dma(shim[col], mem[col], ...)
        for row in range(n_rows):
            ...
```

Seen in `LiquidAI/conv1d`. Expect it on any unit that declares a
row-independent flow inside a row loop; that shape is common in this tree. Read
the loop before you move anything: if the call *does* use the loop variable,
you have a real routing conflict, which is a stop-and-report.

**`aie.packet_flow` has the same rule, and a second shape.**

    error: 'aie.packet_flow' op duplicates an earlier packet flow;
        ID 1 under mask 0x1F is already declared between the same sources
        and destinations

Seen in `Gemma3/gemma_npu_lm_bin`. There the route was not in a loop at all:
`iron/flowArch_aie.py` calls `connect_dma(assemble_mt, rms_core, 0, 0, 1, False)`
once for each of the two rms passes, because the author was thinking "this pass
needs this route" rather than "this route exists". A flow declaration is
idempotent, so the second call adds nothing. Delete it.

So the general shape is **the same route declared once per use of the route**,
of which "a row-independent flow inside a row loop" is one case. A cheap
pre-scan before you build:

```bash
grep -ho 'connect_dma([^)]*)' iron/*.py | sort | uniq -d
```

Any line it prints is a duplicate the old toolchain was folding away for you.

### Step 15 (judgement) - raising `stack_size` moves buffers, silently

**This is the one to read twice.** Section 6.1 says that changing Peano does
not move buffers. That is true. But the `stack_size` raise you make *because*
of Peano does move them, and nothing warns you.

The stack sits at the bottom of a core's data memory and grows up. Give it
more bytes and every unpinned buffer above it slides up by the same amount.

Measured twice:

| Unit | stack raise | what moved |
|---|---|---|
| `Gemma4/fused_prefill` | 3072 -> 3136 (+64) | `L_end_attn_*_core` 11392 -> 11456, exactly +64, on all 8 attention cores |
| `Gemma4/lm_head_8` | 4096 -> 4288 (+192) | `RTP_LM8_FINAL_SCALE` 61440 -> 15040, on all 32 cores |

The first one produced no error at all: `verify_rtp.py` was the only thing
that caught it. The second was caught by the unit's own `rtp_expected` check.

**So: after any `stack_size` raise, run `verify_rtp.py` again.** Do not reuse
the result from before the raise. If a buffer moved, pin it (section 3); the
pin is honoured before the allocator runs, so the stack grows into the gap
instead of into the buffer.

If the stack and the pin genuinely collide you get a loud error instead -
`'aie.buffer' op would override allocated address` - and that is section 6.3.

### Step 16 (judgement) - a unit's own checks can glob the OLD core ELF name

Step 12 covers a unit's `check_rtp.py` picking up aiecc's probe ELFs. There is
a second shape: a check inside `makefiles/bitstream.mk` that measures each
core's program size and globs the old ELF path.

**Error:** `llvm-size` is handed a path that does not exist, or the loop runs
once over the unexpanded glob.

`Gemma3/prefill_attention_DH256` has this:

```make
	@for e in ${@D}/*/core_*.elf; do \
	  s=$$(${PEANO_INSTALL_DIR}/bin/llvm-size -A $$e | awk '$$1 == ".text" { print $$2 }'); \
	  ...
```

The new name is `<design>.mlir.prj/elfs_main_core_<col>_<row>/elfs_main_core_<col>_<row>.elf`,
and a throw-away `probeElfs_...` sits beside each real one. So:

```make
	@for e in ${@D}/*/elfs_*_core_*/elfs_*_core_*.elf; do \
	  [ -e "$$e" ] || { echo "error: no core ELF found under ${@D}"; exit 1; }; \
	  ...
```

The `elfs_` prefix in the glob skips the probe ELFs by itself: a probe ELF has
an empty `.text` and would read as 0 bytes. The `[ -e ]` guard turns "the glob
matched nothing" into a failure instead of a confusing `llvm-size` error.

Run this on every unit you port:

```bash
grep -rn 'core_\*\.elf\|main_core_' makefiles/ tools/ *.py
```

Four units in one batch had it, and `Qwen3_8/vision_mm/tools/extract_rtp_addr.sh`
had the step 8b twin: a grep that did not allow for `mem_bank` and so matched
nothing. **Both failures are silent** - the check keeps exiting 0 while
checking nothing. That family of failure has now appeared seven times in this
port; steps 12, 16, 19, 21, 22 and 23 are all members of it.

### Step 17 (judgement) - port a sibling by APPLYING ITS DIFF, not by scripting

This is a method, not a bug, and it is the single biggest time saver found so
far. A **byte-identical** sibling file can just be copied. The stronger
version: a sibling file that is merely *close* usually takes the ported
sibling's diff with nothing worse than line offsets.

`Gemma4/verify_decoding` was once flagged known-hard and left alone. It was
ported in about 35 minutes like this:

```bash
# $PRISTINE is your untouched copy of the tree, from section 0
diff -rq $PRISTINE/Gemma4/decoding $PRISTINE/Gemma4/verify_decoding
```

Ten files were byte-identical and were copied from the ported
`Gemma4/decoding`. Four more (`iron/attn.py`, `constants.py`, `layer_aie.py`,
`proj_tile.py`) were close, and took `Gemma4/decoding`'s whole port diff with
`patch -p0 -l`. Only the rest was hand work.

So before you run a single script on a new unit:

1. find the nearest already-ported unit (same parent directory is the usual
   case, but `Whisper/whisper_lm_head_npu_bin` and its `_medium` twin, and the
   four `generic_prefill_attention` siblings, are the same story);
2. `diff -rq` the two **pristine** trees;
3. copy what matches, `patch -p0 -l` what is close, hand-edit the remainder.

Then still do the RTP step from scratch. The pins are the one thing that does
**not** carry across a sibling: the addresses are per artifact.

#### The one way this method can hurt you

A twin's diff can **silently add a pin table that is in neither pristine
source**, because the twin's own port added it. Nothing looks missing, the
build is clean, and `verify_rtp.py` can still pass if the map does not cover
those families. The kernel then computes wrong numbers.

Measured on `LiquidAI/lfm3_npu_bin`: `patch -p0` from the ported
`LiquidAI/lfm_npu_bin` carried a five-address block across, with the **lfm2**
engine's numbers and an lfm2 citation comment. Three of the five were wrong
for lfm3:

    kv     33792   should be   34816
    rms    36864   should be    5120
    rope   22528   should be   46080

Neither pristine source pins anything at all, so there was no "missing" pin to
notice - the twin's port had invented the block, correctly, for a different
artifact.

**So after a twin-diff port, grep the result for every `address =` and every
`use_address =`, and re-derive each number from YOUR unit's engine.** A number
that appears in neither pristine source is a number somebody chose for some
other artifact.

This is the cost of step 17, and it is worth paying - the method saves hours -
but it is paid in exactly this coin. Spend the ten minutes on the grep.
Step 22 is the rest of this story.

### Step 18 (judgement) - a unit may ship better RTP ground truth than the map

Look for an `rtp_expected/` directory inside the unit before you trust
`verify_rtp.py`'s coverage.

`Gemma4/verify_decoding` has `rtp_expected/fused8x_GEMMA4_E4B.txt`, which
`makefiles/bitstream.mk` diffs against the build, deletes the xclbin and fails
the build on any difference. It caught **five** moved RTP families in one
build, by name, printing both the wanted and the built address.
`verify_rtp.py` checked only 33 of those 40 buffers, in 3 of the 5 families.

The map is a backstop, not a ceiling. Per-unit ground truth, where it exists,
is better: a stanza in `rtp_addresses.lock.txt`, an `rtp_expected/` file, or
the unit's own `check_rtp.py`. Use all of them.

### Step 19 (judgement) - two smaller traps

**A mechanical `input_with_addresses` sed anchored on `${@D}/*/` silently
misses a non-standard project path.** Three different shapes have slipped
past:

    ${@D}/$(DESIGN).mlir.prj/input_with_addresses.mlir    Gemma4/verify_decoding
    ${@D}/$*/*/input_with_addresses.mlir                  parakeet_tdt/dec_loop
    ${@D}/*/input_physical.mlir                           MiniCPM_V_BF16/decoding

The path stays wrong and nothing says so. After any scripted edit, grep for
the string yourself:

```bash
grep -rn 'input_with_addresses' makefiles/ tools/ *.py 2>/dev/null
```

**Pinning a buffer at the address the allocator already chose is not a
no-op.** On `Qwen3VL/fused_prefill` all five RTP families came out of the
unpinned build already correct. Pinning them anyway, for stability, left all
five exactly where they were but moved 32 of aiecc's own
`core_data_<col>_<row>` buffers (53376 / 38016 -> 15392 / 53312 / 8256).
`core_data` is the compiler's `.data`/`.bss` block: it is declared nowhere in
`iron/` and no engine reads it, so it was harmless there. On a unit with a
hand-pinned layout it could collide. A pin changes the search the allocator
runs, not just the one buffer.

### Step 20 (judgement) - upstream checks that a `dma_bd` fits its buffer

**Error:**

    error: 'aie.dma_bd' op transfer of 4096 elements at offset 0 runs past
        the end of the 3136-element buffer

The old fork did not check this. Upstream does, and the check is **per
MODEL_TYPE**, so a unit can build for one variant and fail for another.

**The bug is in the source, not the toolchain.** The usual shape is a length
written as a literal that is only right for one tile shape:

```python
    dma_bd(CT_S_pij_buffer, offset = 0, len = 64 * 64)   # only right if LQ = LK = 64
```

Seen in `VisionAttention/hostWindowAttention_while_array`
(`iron/attention_CT.py`). Its `QWEN2_5-VISION-WINDOW` variant has
`LQ = LK = 64` and builds; its `QWEN3_5-OMNI-VISION-WINDOW` variant has
`LQ = LK = 56`, so the buffer holds 3136 elements and the BD asked for 4096.

**The fix** is to take the length from the variable the buffer was sized
from - and the already-ported sibling usually shows you which one. There,
`VisionAttention/hostAttention_whoel_array` passes a `CT_S_pij_len` parameter,
so adding the same parameter was the whole repair.

That path happens to be dead (its MM2S channel is routed to no flow and its
lock is never released), so this was a latent bug rather than a live one. It
is still a hard build failure upstream, and finding it is a small win for the
port: the old toolchain would have let a real over-read through.

Expect this on any unit with a hard-coded DMA length and more than one
MODEL_TYPE. A cheap pre-scan:

```bash
grep -n 'len *= *[0-9]\+ *\* *[0-9]' iron/*.py
```

### Step 21 (judgement) - `input_physical.mlir` moved AND grew a second device

This is the worst-behaved member of the "a check passes while reading nothing"
family, because it does not go quiet - it reports confident, wrong failures.

Three separate things changed.

**21a. The file is not written unless you ask, and the flag is a different
shape.** Some units parse `${@D}/*/input_physical.mlir` to check their packet
routes. Upstream writes it only on request, beside the xclbin, and the flag is
the **generic** form:

    --get=input_physical.mlir

not a `--get-<name>` shorthand like `--get-xclbin`. It must come from the
**same** aiecc call that builds the xclbin, or you are checking routes you did
not build.

**21b. The file now holds TWO `aie.device` regions.** The design comes first,
then

```mlir
    aie.device(npu2) @ctrl_pkt_overlay { ... }
```

the control-packet overlay. The overlay repeats the shim switchbox names, so
`%switchbox_2_0` appears **twice** in one file. A parser keyed on `(col, row)`
quietly overwrites the real routing rules with the overlay's single
`TileControl` rule, and then every trace through a shim tile fails.

On `MiniCPM_V_BF16/decoding` the checker reported **18 of 65 packet flows
wrong**. With the overlay region cut off before parsing, it reports **0 of 65
wrong**. Nothing was wrong with the routing at all.

**The fix** is to stop at the second `aie.device`:

```python
    # Upstream appends a second aie.device, @ctrl_pkt_overlay, which repeats
    # the shim switchbox names. Parse only the first device region.
    overlay = text.find("aie.device", text.find("aie.device") + 1)
    if overlay != -1:
        text = text[:overlay]
```

The worked version is in
`MiniCPM_V_BF16/decoding/tools/check_packet_routes.py`. Any tool that parses
`input_physical.mlir` needs the same guard.

**21c. A rule can now carry an inline attribute dict, and the usual regex
stops at it.** Upstream prints

    aie.rule(31, 15, %3) {aie.priority_route}

The parser in `check_routes.py` matches a rules block with a non-greedy
`{(.*?)\}`, which stops at that **first** closing brace and therefore **drops
every rule after the first** in each `packet_rules` block. Like 21b it does
not go quiet: it reports a confident, wrong `packet flow ... routed to []`.
Brace-match the body instead of using a non-greedy group.

**Eight units ship a `check_routes.py`**, at the unit's top level:

    Qwen3_5/dflash2_layer        Inkling2/dflash2_layer
    Inkling2/decode_layer        Inkling2/verify_layer
    Qwen4/decode_layer           Qwen4/verify_layer
    MiniCPM5/moe_decoding        Hy_mem_30BA3B/moe_decoding

The first two were repaired as part of this port. Expect every other one to
need 21a, 21b and 21c together. Check `UPSTREAM_STATUS.md` for which are
done before you start.

**One of these units shipped half ported because of 21a, and could not build
at all.** `Qwen3_5/dflash2_layer`'s `check_routes.py` kept pointing at
`${@D}/$(*F).mlir.prj/input_physical.mlir` and the flag was never added. It
went unnoticed for two rounds because nobody rebuilt that unit. **If you touch
a unit that an earlier port already covered, rebuild it** - a patch that
applied cleanly is not a unit that still builds.

### Step 22 (judgement) - a twin's diff can leave a unit HALF ported

Step 17 says to port a sibling by applying its diff. That is the right move,
and it has one failure mode: **the twin only ever fixed the checks the twin
also had.**

`MiniCPM_V_BF16/decoding` carries four RTP address checks in
`makefiles/bitstream.mk`. Its ported twin had one of them, so the twin's patch
fixed one. The other three kept the old `${@D}/*/input_with_addresses.mlir`
path **and** the strict `, mem_bank = [0-9]+ : i32,` pattern, and one of the
three counts non-matching lines - so it passed, with a count of zero, while
matching nothing.

**And the reject list is not the to-do list.** On `MiniCPM_V/vision_mm_c`,
`patch` reported **3** failed hunks and a fresh grep found **14** old-API call
sites. A fuzzy patch applies what it can place and says nothing about what the
twin's diff never covered. So after a fuzzy apply, diff the whole file against
the ported twin; do not just work the `.rej`.

**Pin justifications do not carry across a twin either.** Three units in one
batch inherited a `why` comment citing the wrong engine - the numbers right,
the citation belonging to the twin's engine rather than theirs. An override is
believed without question, so a wrong citation is worse than none: fix the
citation when you carry the pin. `tools/rtp/README.md` lists this under what
the tools cannot catch.

**Step 22 is about pins as well as checks.** See step 17: a twin's diff can
add a whole pin table that belongs to the twin's artifact. Re-read every
`address =` as well as every check.

So after `patch -p0 -l`, read the file again with fresh eyes:

```bash
grep -rn 'core_\*\.elf\|main_core_\|input_with_addresses\|input_physical\|mem_bank' \
     makefiles/ tools/ *.py 2>/dev/null
```

and give every check a "found zero things" guard, so silence becomes a
failure. The same applies to the RTP pins: **they never carry across a twin**,
because the addresses are per artifact. Do the RTP step from scratch every
time.

### Step 23 (judgement) - `write32` now prints SSA operands, not attributes

This one is most likely to be in a unit's own tooling rather than its
makefile.

Upstream prints `aiex.npu.write32` and `aiex.npu.maskwrite32` with **SSA
operands**:

    aiex.npu.write32(%c2224128_i32, %c0_i32)

The fork printed them with attributes:

    aiex.npu.write32 {address = 2224128 : ui32, value = 0 : ui32}

Any tool that parses a `--get-txn` dump by regex matches **zero** of them and
says nothing. `Hy_MT2_1.8B/prefill_overlay/tools/extract_txn2.py` did exactly
this: it reported `0 switch regs, 0 mux writes, 0 locks, 0 channels`, exited
0, and wrote a 1173-line engine header where the shipped one is 5546 lines.

**What made it look like the parser was working** is that `blockwrite` kept
the attribute form, so part of the output was still populated. A partly
working parser is harder to notice than a dead one.

How partly: the **BD count was identical before and after the fix** (296
either way), because BDs come from `blockwrite`. Everything else was zero and
became non-zero: switch registers 0 -> 592, mux writes 0 -> 20, locks
0 -> 304, channels 0 -> 152. A reader skimming the output saw a plausible
number in the first column and stopped there.

After the fix the tool writes 5244 non-blank lines against the shipped 5546,
with the same structure and the same op list in the same order, and the first
25 lines byte-identical. The roughly 300-line shortfall is the stream-switch
register tables, which differ by construction because the router changed - the
same thing section 7.6 says about the `.switches` files.

**The fix** is to resolve the `arith.constant` SSA names first, then accept
both forms:

```python
    # %c2224128_i32 = arith.constant 2224128 : i32
    consts = dict(re.findall(r"(%\w+) = arith\.constant (-?\d+)", text))
```

and look up each operand in `consts`. Grep your unit for the old form before
you trust any tool that reads a txn dump:

```bash
grep -rn 'write32\|address *= *[0-9]\+ *: *ui32' tools/ *.py 2>/dev/null
```

### Step 24 (judgement) - `dimensions = None` has no new-API spelling

The old `dma_bd` read `dimensions = None` as "no reordering". The new two-list
form has no such value: `sizes = [dim[0] for dim in None]` raises
`TypeError: 'NoneType' object is not iterable`.

A mechanical rewrite of the `dimensions = VAR` form (step 5) cannot know
whether `VAR` is ever `None`. **Most units are already safe**, because the
source wraps the call in a guard that only one branch of gets rewritten:

```python
    def bd(arena, off_bytes, length, dims = None):
        if dims is None:
            aie.dma_bd(arena, offset = off_bytes, transfer_len = length)
        else:
            aie.dma_bd(arena, ..., sizes = [dim[0] for dim in dims],
                                   strides = [dim[1] for dim in dims])
```

`Hy_MT2_1.8B/prefill_overlay`, `Qwen3_8/gated_attention_verify` and
`Gemma4/verify_decoding` all have this shape, and all build.

One unit did **not**: `VisionAttention/hostAttention_whoel_array` passes the
list straight through, and `LiquidAI/d1o_switches/attn_prep.py` sets it to
`None`. So that unit built fine for every model that uses it directly and died
only months later, inside one switches build.

**So the thing to look for is not "does the file assign `None`" but "is a
`for dim in VAR` comprehension reachable with `VAR = None`"** - that is, a
rewritten call site that is NOT already inside an `if ... is None:` branch.
Check it even when your build is green: the `None` caller may live in another
unit entirely.

---

## 2. Errors you will hit, in one table

| Message | Cause | Fix |
|---|---|---|
| `fatal error: 'adf.h' file not found` | Peano has no Vitis header | step 3 |
| `aiecc: Unknown command line argument '--aie-generate-cdo'` | old flag | step 2 |
| `aiecc.py: command not found` | tool renamed | step 2 |
| `ModuleNotFoundError: No module named 'aie.helpers.dialects.ext'` | path moved | step 1 |
| `ModuleNotFoundError: No module named 'aie.extras.dialects.ext'` | path moved; the module-import form `from ...ext import arith` needs its own sed | step 1 |
| `ModuleNotFoundError: No module named 'aie.utils.trace_events_enum'` | folded into `trace.events` | step 1 |
| `ImportError: cannot import name 'PortEvent' from 'aie.utils.trace'` | moved to `trace.events` | step 1 |
| `TypeError: Core() no longer accepts link_with` | moved to `external_func` | step 6 |
| `TypeError: dma_start() got an unexpected keyword argument 'channel_index'` | renamed `channel` | step 4 |
| `TypeError: DMABDOp() got multiple values for keyword argument 'len'` | `len` -> `transfer_len` | step 5 |
| `TypeError: DMABDOp.__init__() got an unexpected keyword argument 'dimensions'` | `dimensions` -> `sizes`+`strides` | step 5 |
| `TypeError: packetflow.__init__() got an unexpected keyword argument 'dest'` | `dest*` -> `dests` list | step 7 |
| `PacketFlowOp` missing a positional operand | the raw op gained a required `vias` list | step 7 |
| `error: no K_div_k / rtp_act buffers found` | file not written, or grep too strict | step 8 |
| `error: <name> is at <N>, FLM_DLL expects <M>` | the allocator moved an RTP | section 3 |
| `error: <unit>: N load-bearing RTP(s) are wrong` | `verify_rtp.py` caught a moved RTP | section 3, and `tools/rtp/README.md` |
| `cp: cannot stat '.../<name>.txt'` after `--get-npu-insts` | design has no runtime sequence | step 9 |
| `RuntimeError: module was compiled against NumPy C-API version 0x12` | a system numpy shadows the wheel's. Do not source upstream's `utils/env_setup.sh` inside the build image; see the comment in `docker/aie-build.Dockerfile` | section 0 |
| `ImportError: cannot import name 'MemRef'` / `'Scalar'` | renamed `MemRefValue` / `ScalarValue` | step 1b |
| `ModuleNotFoundError: No module named 'sympy'` / `'pyparsing'` / `'matplotlib'` | dead import the old requirements satisfied | step 1c |
| `TypeError: tile() got an unexpected keyword argument 'allocation_scheme'` | gone with `--alloc-scheme` | step 1d |
| `ValueError: Operand 0 of operation "aie.shim_dma_allocation" must be a Value` | takes a tile, not a column | step 10 |
| `error: redefinition of symbol named '<name>'` | `memref.global` and `shim_dma_allocation` share a name | step 11 |
| `error: <name> on row R col C is at 0, the host expects N` | a check globbed aiecc's probe ELFs | step 12 |
| a build that takes about 1 s and relinks without compiling a kernel | the unit's `.o` files live in its parent's `build/` | step 13 |
| `error: 'aie.flow' op duplicates an earlier flow` | a row-independent flow declared inside a row loop | step 14 |
| `error: 'aie.packet_flow' op duplicates an earlier packet flow` | the same route declared once per use of it | step 14 |
| an RTP moved and the ONLY thing that changed was a `stack_size` raise | the stack grew into the space below an unpinned buffer | step 15 |
| `llvm-size: error: ... No such file or directory` in a unit's own makefile check | the check globs the old `core_<col>_<row>.elf` name | step 16 |
| an RTP is exactly 32 bytes below where the engine writes | the fork added 32 to `use_address`; upstream places `address` exactly | step 4a |
| a pin taken from the unit's own `host/seq_gen.hpp` does not match the engine | that host predates the pinning and is stale | step 4b |
| `'aie.dma_bd' op transfer of N elements ... runs past the end of the M-element buffer` | a hard-coded DMA length that only fits one MODEL_TYPE | step 20 |
| a packet-route checker reports many flows wrong on a design that routes fine | it parsed upstream's second `aie.device`, `@ctrl_pkt_overlay` | step 21b |
| `cp: cannot stat '.../input_physical.mlir'` | upstream writes it only for `--get=input_physical.mlir` | step 21a |
| a check in a unit you ported from a twin passes with a count of zero | the twin's diff only fixed the checks the twin also had | step 22 |
| a tool that reads a `--get-txn` dump reports 0 of everything and exits 0 | `write32` now prints SSA operands, not `{address = N : ui32}` | step 23 |
| `TypeError: 'NoneType' object is not iterable` from a `dma_bd` comprehension | `dimensions = None` has no new-API spelling | step 24 |
| `'bfloat16_t' in namespace 'std' does not name a type` when building a host | `std::bfloat16_t` is C++23; use `-std=c++23` | section 4 |
| `aiecc: --get-cdo requires an NPU or AIE-ML (AIE2) device, but 'main' is neither` | a failed IRON step left a stale one-line `.mlir` that `.PRECIOUS` kept | `rm -rf build` and rebuild |
| `TypeError: tile() got an unexpected keyword argument 'allocation_scheme'` after you ran the step 1d sed | the unit passes it as a **variable**, which the sed does not match | step 1d |
| `fatal error: 'adf.h' file not found` on SOME MODEL_TYPEs only | `NO_ADF_FLAGS` defined inside one branch of a conditional | step 3 |
| `TypeError: mlir_context.buffer() got an unexpected keyword argument 'address'` | the unit's buffer wrapper has no `address` pass-through yet | section 3 |
| `error: stack_size = N is insufficient: this core needs M bytes` | aiecc now measures the stack itself; main's Peano wants more than the old one | section 6 |
| `error: 'aie.buffer' op would override allocated address` | a pinned buffer collides (often with a bigger stack) | section 6.3 |
| `TypeError: mlir_context.func() got an unexpected keyword argument 'link_with'` | the unit's own wrapper, not patched yet | step 6 |

---

## 3. `--alloc-scheme=basic-sequential` is gone. What to do instead.

### What actually changed

The flag does not exist upstream and has no replacement. The buffer allocator
was rewritten as a deterministic backtracking search. The only knob is
`--placement-budget=N`, which is how hard it searches, not what layout it
produces. You cannot ask for the old layout.

What you *can* do is pin a buffer. A buffer that already carries an explicit
`address` attribute is placed first, before the search runs, and an
unsatisfiable pin fails the build loudly. This is strictly better than the old
flag for FastFlowLM's real problem, because the old flag only kept pins by
luck of ordering.

### Do the addresses actually move? Yes.

Measured on the first two units ported. These are the two kinds of mover:

**`dequant_mm_512x512x512`** - the odd tile of each pair was already fully
pinned by hand, and upstream honoured every one of those pins exactly
(`K_div_k_3_0` at 61696, `rtp_act_3_0` at 61760 - unchanged). The even tile
was **not** pinned and relied on basic-sequential ordering. It moved:

    K_div_k_2_*   54784  ->  13056
    rtp_act_2_*   54848  ->  58112

`host/seq_gen.hpp` and `FLM_DLL` both hard-code 54784 / 54848, so this would
have produced wrong numbers with no error.

**`Qwen3_5/qwen3_5_decoding`** - nothing was pinned. All four RTPs moved:

    RTP_L_attn_qk_core_{2,4}_3   53248  ->   6144
    RTP_L_attn_kv_core_{3,5}_3   53536  ->  20768

Both sets are in `rtp_addresses.lock.txt`, so CI would have caught the second
one. The first is caught by that unit's own Makefile check.

### What was done about it

They were pinned back to the old addresses. The build then reproduces
`rtp_addresses.lock.txt` exactly, and no engine or host source has to change.

For `dequant_mm_512x512x512`, in `iron/utils.py` the buffer wrapper was given
an address:

```python
    def buffer(self, name: str, tile: tile_with_location, dtype: Any, use_write_rtp: bool = False, address: int = None):
        # `address` pins the buffer. Upstream mlir-aie honours an explicit
        # address before it runs its buffer search, and fails the build if the
        # pin cannot be met.
        new_buffer = aie.buffer(tile.tile, dtype, name = name, use_write_rtp = use_write_rtp, address = address)
```

and at the declaration site, the number the Makefile already checks for:

```python
            # FLM_DLL and host/seq_gen.hpp write these two RTPs at fixed
            # addresses. The old build kept them in place with
            # --alloc-scheme=basic-sequential, which upstream mlir-aie removed,
            # so pin them explicitly instead. Same numbers the Makefile checks.
            rtp_k_div_k_even_row = 54784
            rtp_act_even_row = 54848
            rtp_odd_row_offset = 6912
            ...
                    odd_row_shift = rtp_odd_row_offset if row % 2 else 0
                    mctx.buffer(f"K_div_k_{row}_{col}", ..., address = rtp_k_div_k_even_row + odd_row_shift)
                    mctx.buffer(f"rtp_act_{row}_{col}", ..., address = rtp_act_even_row + odd_row_shift)
```

For `Qwen3_5/qwen3_5_decoding` the wrapper already had a `use_address`
parameter, so it was two one-line edits in `iron/attn.py`:

```python
        self.L_buffer = ctx.buffer(f"RTP_L_attn_qk_core_{self.ct_row}_{self.ct_col}", self.located_tile, self.L_ty, use_write_rtp = True, use_address = 53248)
        self.L_buffer = ctx.buffer(f"RTP_L_attn_kv_core_{self.ct_row}_{self.ct_col}", self.located_tile, self.L_ty, use_write_rtp = True, use_address = 53536)
```

### The recipe for the next unit

The tools live in `tools/rtp/` in this folder. They need no toolchain and no
NPU. `tools/rtp/README.md` is their guide.

**Step 1. Before you build, ask what this unit needs.**

The porting work used a `gen_pins.py` that read `tools/rtp/engine_rtp_map.json`
and printed three lists for a unit:

    PIN THESE     confirmed. Add `address = N` at the aie.buffer call.
    CHECK THESE   a ranked shortlist. Each line names the engine file and
                  line the number came from. Read it, confirm, then pin.
    LEAVE ALONE   no engine reads these. Let the allocator place them.

**That script is not in this repository.** The map it read is
(`tools/rtp/engine_rtp_map.json`), and so are the hand-confirmed records
(`tools/rtp/pins.override.json`). Until a replacement lands, do the hand
procedure at the end of this section, which is what that script was
shortcutting.

**Step 2. Build.** Nothing special. An unsatisfiable pin fails the build
loudly, which is what you want.

**Step 3. After the build, check it.**

```bash
python3 -I tools/rtp/verify_rtp.py --unit Qwen3_5/gated_attention_prefill \
    --build-dir <unit>/build
```

**The tool has five answers, not two.** It used to have one word for "pass"
and used it for two different things, which let builds through that it had
never looked at.

| it prints | what it means | exit |
|---|---|---|
| `VERIFIED` | it compared at least one RTP, and every one matches | 0 |
| `NO-RTPS-EXPECTED` | this design has no RTP, and a person wrote down why in `pins.override.json` under `_no_rtps` | 0 |
| `NO-ENGINE` | the design has RTPs, but no shipped model uses this artifact, so nothing reads them | 0 |
| `UNKNOWN` | **nothing was checked.** The map has no entry, or only guesses, or the build has an RTP-shaped buffer nobody has accounted for | **3** |
| `MISMATCH` | an RTP is at the wrong address or has vanished | 1 |
| (`error:`) | the tool could not run: no built file, bad map, bad arguments | 2 |

Every line ends with `checked N RTP buffer(s) in M families`, so you can always
see whether it did any work. **`UNKNOWN` is not a pass.** Do not route around
it; read the engine, then record what you read (step 4).

`verify_rtp.py` reads `input_with_addresses.mlir`, so `AIECC_FLAGS` must carry
`--get-input-with-addresses` (step 8a). Add the same command as the last line
of the unit's xclbin recipe in `makefiles/bitstream.mk` and the check runs on
every build. There is no makefile variable for the `FLM_Xclbin` root yet, so
define one in the unit's own makefile. A unit's `Makefile` already computes
`HOME_DIR` as its own directory; the root is one or two levels above that,
depending on how deep the unit sits:

```make
RTP_TOOLS := ${HOME_DIR}/../tools/rtp        # ../../ for a unit one level deeper

	@python3 -I ${RTP_TOOLS}/verify_rtp.py \
	    --unit <unit path> $(if $(MODEL_TYPE),--model-type $(MODEL_TYPE),) \
	    --build-dir build$(if $(MODEL_TYPE),/$(MODEL_TYPE),)
```

Point `--build-dir` at the MODEL_TYPE subdirectory when the unit has one. The
tool does not merge two builds of one unit in silence - it stops with exit 2
and names the two files - but it is still your job to hand it the right tree.

**`tools/rtp/build_one.sh` checks the exit code itself.** It used to record
`rtp_rc=` in its one-line result and then `exit 0` regardless, so a sweep
driven by it kept going after a `MISMATCH` or an `UNKNOWN` and reported
success. It now prints one of three words and exits accordingly:

| word | meaning | exit |
|---|---|---|
| `BUILD_OK` | built, and the RTP check passed | 0 |
| `BUILD_FAIL` | `make` failed | 1 |
| `RTP_FAIL` | built, but `verify_rtp.py` said MISMATCH / UNKNOWN, or could not run | 3 |

`RTP_FAIL` means an xclbin exists that may compute wrong numbers. It is not a
pass. `tools/rtp/sweep_mt.sh` adds the three up per unit and ends with a
`SWEEP ... ok=N build_fail=N rtp_fail=N kept_rc=N` line, and exits non-zero if
either failure count is above zero.

Environment variables these two read:

| Variable | What it does |
|---|---|
| `FLM_RTP_WORK` | where logs and the kept-build manifest go. Default `$TMPDIR/flm-rtp-work` |
| `FLM_AIE_ENV` | an optional script to source for mlir-aie and Peano. Leave unset in the build image |
| `BATCH` | names the log directory under `$FLM_RTP_WORK/logs/` |
| `BUILD_JOBS` | caps `make -j`. Default 12 - a full `-j$(nproc)` sweep once drove a 24-core machine to a load average of 55 |

**Several agents writing `pins.override.json` at once lose entries.** The
porting work used an `add_override.py` that took a file lock:

```bash
add_override.py pin <artifact-or-unit> <family> <address> "<why>"
add_override.py nortp <artifact-or-unit> "<why>"
```

It refused a `why` shorter than 20 characters, because an override is believed
without question. That script is **not** in this repository either. If you
edit `tools/rtp/pins.override.json` by hand, take the same care: one writer at
a time, and never an entry without a `why`.

**An RTP family's address can depend on the core ROW.** `Gemma4/fused_prefill`'s
`K_div_k`, `rtp_act` and `q_type` each have one address for even rows and
another for odd, exactly as `dequant_mm_512x512x512` did. A shortlist that
quotes one engine constant shows only one of the two, under a name that can
read like the other one. **When a unit has a `rtp_addresses.lock.txt` stanza,
read the stanza**: it lists every buffer by name, so the row pattern is
visible at a glance:

```bash
awk '/^\[xclbins-<artifact>/{f=1;next} f&&/^\[/{exit} f' \
    rtp_addresses.lock.txt | sort -u
```

Pinning it is then a one-line parity test at the `mctx.buffer` call:

```python
    odd_row = core.row % 2
    k_div_k_address = k_div_k_odd_row_address if odd_row else k_div_k_even_row_address
```

**Step 4. Write down anything you confirmed by hand.** Add it to
`tools/rtp/pins.override.json` with a `why` that names the engine file and
line. The tools then treat it as proven, so nobody has to redo your reading. A
`why` is not optional: an entry without one is a hard error, because an
override is believed without question.

If what you established is that the design has **no** RTP at all, that goes in
the same file under `_no_rtps`, keyed by artifact name or unit path:

```json
    "_no_rtps": {
      "Qwen3_5/lm_head_npu_bin": {
        "why": "iron/ declares no rtp-shaped buffer. All five serving engines build this slot with gen_lm_head_seq (qwen3_5vl_npu_sequence.cpp and four siblings), which issues only npu_dma_memcpy_nd and npu_dma_wait - no rtp_write. The final scale arrives as DMA data instead (lm_head_aie.py)."
      }
    }
```

Without that record the unit reports `UNKNOWN`, by design. "The map says
nothing" and "there is nothing to say" are different facts.

The pin form:

```json
    "xclbins-Qwen3_5_conv1d_prefill": {
      "L_buffer": {
        "addresses": [49152, 49664],
        "why": "qwen3_5vl_npu_sequence.cpp: l_address = conv_block ? 49152 : 49664"
      }
    }
```

**Step 4a. The old fork ADDED 32 to a requested `use_address`. Upstream does
not.** This is the quietest trap found so far, and it will bite any unit that
pins a buffer in its own IRON.

The fork's `aie-assign-buffer-addresses` treated `use_address` as a hint and
placed the buffer 32 bytes higher. Upstream honours an explicit `address`
**exactly**. So a port that carries the old number across builds cleanly and
lands the buffer 32 bytes below where the engine writes. No error, no warning,
wrong numbers.

Two units say so in their own source, which is how it was caught:

| Unit | its IRON asks for | where it really landed | what to write now |
|---|---|---|---|
| `Gemma4/mtp_assistant` and its two siblings | `use_address = 4096` | 4128 | `address = 4128` |
| `MiniCPM_V_BF16/decoding` (`iron/proj_tile.py`) | `use_address = 36832` | 36864 | `address = 36864` |

`Gemma4/mtp_assistant/iron/mtp_projection_aie.py`'s docstring says the buffer
"is assigned at compute-tile address 4128", the lock file records 4128, and
the engine comment in `flm-dev-kit/FLM_DLL/detail/gemma4e_dflash/mtp_draft.cpp`
spells the mechanism out: `use_address=4096 resolves to 4128 in
aie-assign-buffer-addresses`. `proj_tile.py`'s own comment is "the allocator
adds 32: the RTP lands at 36864".

**The offset is not always 32.** That was the first two cases and it is not
the rule. `LiquidAI/lfm3_verify_decoding` asks for `address = 0xF000` (61440)
and the fork placed it at **61504**, which is +64. That unit's own
`rtp_expected` file caught it.

So the rule is not "add 32". It is: **the number the engine writes to is the
number the buffer ENDED UP at**, which is the lock stanza's or
`rtp_expected`'s number, never the IRON's request. Read it from there,
whatever the difference turns out to be. Any gap at all between a
`use_address` and the lock stanza deserves a second look; 32 and 64 are the
two seen so far.

**Step 4b. The unit's own `host/seq_gen.hpp` can be STALE. The engine wins.**

It was once believed that two sources - the engine's constant and the unit's
own host - could be cross-checked and "agree every time". That was true of the
first seventeen units looked at. It is **not** a rule. Three units in one
family disagree:

| Unit | its IRON pins | its own `host/seq_gen.hpp` says | the engine says |
|---|---|---|---|
| `Whisper/encoder_MM` | 61440 | 46336 | **61440** |
| `Whisper/encoder_attention_888` | 61440 | 10496 | **61440** |
| `Whisper/decoder_mv_dequant_mv` | 61440 / 62464 | 49408 / 3712 **and** 18432 / 32896 | **61440 / 62464** |

**The engine is the authority.** It is the code that actually runs against the
shipped model. A host under `<unit>/host/` is a developer's test harness and
can predate the day someone pinned the buffers.

The giveaway is in the decoder row. Its IRON pins **both** core families to the
same pair of addresses, while its host uses two **different** pairs - which is
exactly what a compiler laying each core out independently would produce. So
the host numbers are a record of where the buffers used to land by luck, not of
where anything writes today.

Two practical consequences:

1. When the two sources disagree, pin to the engine's number and say so in the
   `why`. Do not average them, and do not treat the disagreement as a reason to
   skip the pin.
2. **That unit's own numeric host test is then broken**, and it will stay broken
   on hardware: it writes its RTPs to addresses nothing uses. Catalogue it as
   unusable rather than as a test waiting for an NPU. `Whisper/encoder_MM` is
   the trap here - it is otherwise a perfect self-contained test (`srand(0)`,
   CPU reference in process) and would look like the best validation available.

A smaller twin finding, about any shortlist of engine constants: a bare
constant NAME is not a usable grep key. For `Whisper/encoder_MM` a shortlist
offered `CT_rtp_address = 4096`, read from a line that actually resolves to a
class-private `static constexpr` whose value is 61440. The name
`CT_rtp_address` takes **seven different values** across the dev kit. Always
follow the name to the definition that is in scope.

**Step 5. Only pin what has to be pinned.** A pin costs core data memory, and
some designs have none to spare. A "leave alone" verdict is not advice, it is
the answer: no engine reads those, so the allocator may put them anywhere. The
worked example is `dequant_mm_bfp16_acc16_512x1024`, whose `tab_a` pin at 2048
blocks a stack fix (section 6). No engine writes 2048 at all, so that pin can
move.

### When the tool says it does not know

This is the `UNKNOWN` outcome, and it is the one that used to be dressed up as
a pass. The map is honest about its reach: 239 RTP families can be pinned from
it today; 177 are `CANDIDATE` or `UNKNOWN` and need one engine file read.

Three things put a unit in `UNKNOWN`, and the message says which:

1. **no map entry** - usually a leaf unit built inside a `.switches` app, which
   `build_units.json` does not list;
2. **a CANDIDATE-grade row** - a name matched an engine constant and nothing
   else. A guess is not a check;
3. **an RTP-shaped buffer in the build that the entry says nothing about** -
   the map is incomplete for this artifact.

For all three, this is the hand procedure:

1. Build with no pins.
2. Find out which addresses the engine expects. Four places to look, and
   **most units only have the fourth**:
   - the unit's own Makefile or `check_rtp.py` check, if it has one;
   - its stanza in `rtp_addresses.lock.txt` in this folder, if it has one -
     only 58 of the 163 artifacts that need one do;
   - the unit's own `host/seq_gen.hpp` (or `*RuntimeSequence.hpp`), remembering
     step 4b;
   - **the engine**: `flm-dev-kit/FLM_DLL/detail/<engine>/*_sequence.{hpp,cpp}`
     and `flm-dev-kit/FLM_DLL/include/npu_sequences/`. Grep for `rtp_write(`
     and read the address constant it passes.

   Which engine? `flm-dev-kit/FLM_DLL/engines.json` maps engine to model tag,
   `kernel_assignment.json` in this folder maps model tag to slot to artifact,
   and `build_units.json` maps artifact to unit. `tools/rtp/engine_rtp_map.json`
   is the snapshot of what the extractor already found.
3. Read what your build actually produced:

   ```bash
   grep -oE 'address = [0-9]+ : i32[^>]*sym_name = "[^"]*"' \
        build/*/bitstream/from_iron/input_with_addresses.mlir \
     | sed -E 's/address = ([0-9]+).*sym_name = "([^"]*)"/\2 \1/' \
     | sed -E 's/_[0-9]+_[0-9]+ / /' | sort -u
   ```

4. Compare. For each address that differs, pin the buffer with `address =` at
   its `aie.buffer` call, and leave a comment naming the engine file the
   number came from.
5. Rebuild, then record what you learned in `tools/rtp/pins.override.json`.

If a pin cannot be satisfied, **stop and report**. That is a real behaviour
difference, not an API change.

### Do not skip the check because the build was quiet

This is the most important paragraph in this document.

Of the first eleven units ported, **three had an RTP that moved with no pin,
no build-time check and no lock-file stanza**:

    Qwen3_5/gated_attention_prefill       L_begin 61568 -> 25216, and two more
    Qwen3_5/gate_delta_net_prefill/...    rtp_config 48128 -> 43008
    Qwen3_5/conv1d_prefill (CONV_T=16)    L_buffer 49152 -> 65472

Every one of them built cleanly, produced an xclbin, and would have computed
wrong numbers on hardware.

That was not bad luck, it is the normal state of the tree. Measured across the
whole dev kit: **163 artifacts have an RTP and are used by a shipped model.
The lock file covers 58 of them. 88 have neither a lock stanza nor a check of
their own** - 66 build units where a moved RTP leaves no trace at all. The
same numbers, with the rest of the story, are in `tools/rtp/README.md`.

So: run `verify_rtp.py` on every unit, every build. It is the only thing
standing between a moved RTP and a wrong answer.

And run it **per model**, which is the default. A VERIFIED that did not name
the models it checked is from the old tool and does not mean what it says: it
meant "right for somebody", not "right for the model that loads this". See
rule 2 in section 0.1. The headline line ends with the models, so you can see
at a glance what was actually checked:

    VERIFIED: Qwen3_5/gate_delta_net_prefill/hostDeltaNetPrefill
    (xclbins-...): checked 32 RTP buffer(s) in 1 family, for 7 model(s):
    minicpm-v-4.7-moe:35b-a3b, minicpm-v-4.7:1b, qwen3.5:0.8b, ...

Useful upstream tests if you need to understand the allocator, inside the
build image: `$MLIR_AIE_SRC_DIR/test/assign-buffer-addresses/` -
`bank_aware_prealloc.mlir`, `stack_bank_with_address_pin.mlir`,
`placement_budget.mlir`.

---

## 4. How to prove the port is right

Build is not enough. The repository warns in three places that a different
mlir-aie can build cleanly and compute wrong numbers.

1. **RTP addresses.** Run `tools/rtp/verify_rtp.py` (section 3). It checks
   every load-bearing RTP against what the engine hard-codes, and it works for
   the 105 artifacts the lock file does not cover. If the unit *does* have a
   lock stanza, also compare `build/[<T>/]xclbins/rtp_addresses.txt` with
   `rtp_addresses.lock.txt`; they must match exactly. If either disagrees, pin
   (section 3).
2. **The unit's own Makefile check**, if it has one. It runs automatically.
3. **The per-kernel numeric test**, if the unit has a self-checking host.
   Every `Dequant_*` and `dequant_mm_*` unit does: the host makes random but
   seeded inputs, computes a CPU reference in process, runs the NPU, and
   prints the error. Minutes, no model weights.
4. **Best of all: compare against the shipped xclbin.** The hosts seed their
   random inputs (`srand(0)`, `std::mt19937 rng(0)`), so the whole run is
   deterministic. Run the host once against your new xclbin and once against
   the shipped one under `src/xclbins/<folder>/<slot>` at the repository root,
   and diff the two logs. For `dequant_mm_512x512x512` the two outputs were
   **byte-identical** apart from a CPU timing line.
5. **A full model run** (for example GSM8K) only for units with no usable host
   test. That needs the serving stack, model weights and an NPU, so it is the
   slowest option, not the first one.

Do not use `docker/aie-build.pdi.sha256`. A different toolchain changes the
PDI by construction; the hash can only tell you something changed.

### Building a unit's host test

The host tests need XRT's development headers. On Ubuntu they come from the
`libxrt-dev` package and land in `/usr/include/xrt`. The units' `host.mk`
files hard-code `-I/opt/xilinx/xrt/include` and `-L/opt/xilinx/xrt/lib`, which
is where a full Xilinx XRT install puts them and is **not** where the
distribution package puts them.

Rather than editing `host.mk`, pass the include paths as overrides. `$DEVKIT`
below is your path to `flm-dev-kit`:

```bash
make host HOST_COMMON_DIR=$DEVKIT/FLM_Xclbin/host_common \
  CXX_FLAGS="-std=c++23 -fPIC -Wall -DUSE_AVX2=1 -mavx2 -march=native -mfma \
             -ffast-math -fopenmp -Ihost \
             -I$DEVKIT/FLM_Xclbin/host_common \
             -I$DEVKIT/FLM_DLL/include -MMD -MP"
./run.exe
```

Use `-std=c++23`, not `c++20`. Some hosts use `std::bfloat16_t`, which is a
C++23 type, and they fail with `'bfloat16_t' in namespace 'std' does not name
a type`. The units' own `host.mk` files already say `-std=c++23`.

`make test` exports `LD_LIBRARY_PATH=/opt/xilinx/xrt/lib`. With the
distribution XRT that directory does not exist, which is harmless (the XRT
libraries are already in the default search path), but running `./run.exe`
directly is simpler.

Units whose host needs golden `.safetensors` reference data from
`$FLM_REFERENCE_DIR` can only be tested where that data exists; it is not in
the repository. `Qwen3_5/qwen3_5_decoding` is one of them - it wants
`QWEN3_5_4B_ref.safetensors`, and its own `references/ref_gen.py` has no
Qwen3.5 entry to generate it with. Those units need a full model run instead.

---

## 5. What the first rounds found

**The counts here are a snapshot of the early rounds, not a current status.**
`UPSTREAM_STATUS.md` is the authority on what builds today and what does not.
What is kept below is the part that stays useful: which kinds of change you
will meet, and how often.

### Which units moved an RTP

This table is the mlir-aie port result for the first fifteen units, and it is
independent of which Peano you use: no buffer moved when the compiler changed.

| Unit | Builds | RTPs moved | Pinned back | Numeric test |
|---|---|---|---|---|
| `dequant_mm_512x512x512` | yes | yes, even-row `K_div_k` / `rtp_act` | yes | **output identical to the shipped `mm.xclbin`, on the NPU** |
| `Qwen3_5/qwen3_5_decoding` (`QWEN3_5_4B`) | yes | yes, all four attention RTPs | yes | needs golden data |
| `dequant_mm_bfp16_acc16_512x1024` (`SHARE`/`TEXT`/`VISION`) | yes | no, already pinned in source | n/a | **yes, self-contained** |
| `Qwen3_5/lm_head_npu_bin` (`QWEN3_5_4B`, `_Q4K`) | yes | no RTP buffers at all | n/a | no CPU reference in its host |
| `Qwen3_5/gated_attention_prefill` | yes | **yes, three RTPs, nothing caught it** | yes | needs golden data |
| `Qwen3_5/conv1d_prefill` | yes | **yes, for `CONV_T=16`** | yes | needs golden data |
| `Qwen3_5/gate_delta_net_prefill/hostDeltaNetPrefill` | yes | **yes, `rtp_config`, nothing caught it** | yes | **yes, self-contained** |
| `dequant_mm_bfp16_rtm2_glu_512x512x512` | yes | no, already pinned | n/a | **yes, self-contained** |
| `MM/host7_mt_variant_bias` (`QWEN3_5_4B-VISION-MM`) | yes | no, pinned at `stack_size` | n/a | **yes, self-contained** |
| `VisionAttention/hostAttention_whoel_array` (`QWEN3_5_4B-VISION-ATTENTION`) | yes | no, pinned at `stack_size` | n/a | **yes, self-contained** |
| `Qwen3_8/gate_delta_net_verify` (`QWEN3_5_4B`) | yes | no RTP buffers at all | n/a | needs a `.q4nx` model |
| `Qwen3_5/gated_attention_prefill_chunked` | yes | **yes, three RTPs, nothing caught it** | yes | no host of its own |
| `Qwen3_5/lm_head8` (`QWEN3_5_4B_Q4K`) | yes | no RTP buffers at all | n/a | no |
| `Qwen3_5/dflash2_layer` | yes, on main's Peano only | no engine reads it | n/a | no |
| `Qwen3_8/gated_attention_verify` (`QWEN3_5_4B`) | yes | **yes, both attention RTPs** | yes | no |

Build time from clean on a 24-core machine: 3 to 37 seconds per unit. The C++
aiecc is much faster than the old Python one.

No routing failure and no placement failure was seen. Every pin asked for was
satisfiable.

### Which API changes are universal

Measured over those fifteen units, sorted by how often you will hit them:

| Change | Hit in | Can it be scripted? |
|---|---|---|
| step 1 import paths | every unit | yes, one sed |
| step 2 AIECC_FLAGS and `aiecc.py` -> `aiecc` | every unit | yes |
| step 3 `adf.h` define | every unit | yes |
| step 4 `dma_start(channel_index=)` | every unit with a raw `aie.mem` body | yes, one sed, plus hand work for multi-line calls |
| step 5 `dma_bd` `len` / `dimensions` | every unit with a raw `aie.mem` body | mostly |
| step 6 `link_with` off the core | every unit | mostly |
| step 1c dead `sympy` / `pyparsing` | 43 files | yes, one sed |
| step 1b `MemRef` / `Scalar` rename | 43 files | yes, one sed |
| step 7 `packetflow` `dests` | units with a `connect_dma` helper | yes |
| step 8 `input_with_addresses.mlir` path | every unit with a check | yes, one sed |
| step 1d `allocation_scheme` | 18 files | yes, one sed |
| step 10 `shim_dma_allocation` | units that drive their own shim DMAs | by hand, 3 lines |
| step 11 duplicate symbol | the same units as step 10 | by hand, 3 lines |
| step 12 probe ELFs | units with their own `check_rtp.py` | yes |

**Three of the first eleven units did not need steps 5 to 7 at all**, because
their sources already carry a forward-compatibility shim: they probe
`inspect.signature(aie.external_func.__init__)` and
`inspect.signature(aie.dma_bd)` at import time and pick the old or new call.
`dequant_mm_bfp16_acc16_512x1024` and `dequant_mm_bfp16_rtm2_glu_512x512x512`
are the two to copy from (`iron/utils.py`, `NEW_LINK_API` / `NEW_DMA_BD_API` /
`core_link_kwargs` / `dma_bd_compat`). Check for that shim before you start
editing a unit, or you will make changes it does not need.

### The helper scripts, and why you should check what they did

The porting work used a set of small scripts that did the mechanical steps.
**They were kept in a separate working tree and are not in this repository.**
What is worth keeping is the list of bugs they had, because any replacement
will be tempted into the same ones. Every one of these was **silent**: the
script "worked", and what it left behind was wrong.

1. **A `link_with` fixer stripped the keyword off the cores and added it
   nowhere.** Its regex for the declaration only matched a **single-line**
   `<ctx>.func("name", [...])`. The three `Gemma4/mtp_assistant` units spread
   that call over several lines, so the script removed `link_with` from all
   three cores, matched no declaration, and wrote the files anyway. The MLIR
   still builds, with cores that name no object file. The repair: do the whole
   unit in memory, count both halves, and if you stripped something and added
   nothing, write **nothing** and fail.

2. **The `AIECC_FLAGS` fixer buried the two Peano variables inside a
   conditional.** It inserted `NO_ADF_FLAGS` and `PEANO_SECTION_FLAGS`
   immediately before the *first* `PEANOWRAP2P_FLAGS =` line. On a unit that
   defines that variable twice, inside an
   `ifneq ($(ENABLE_EMULATION_IN_COMPILER),0) ... else ... endif`, they landed
   in the first branch and the other branch expanded them to nothing - the
   exact trap step 3 warns about, reproduced by the tool meant to avoid it.
   `GPTOSS/gpt_prefill_mm` hit it. The repair: put the definitions at the
   **top of the file**, above every conditional, and say so when there is more
   than one definition.

3. **The same fixer broke a multi-line flag line.** It appended
   `${NO_ADF_FLAGS} ${PEANO_SECTION_FLAGS}` after the first physical line, so
   on

   ```make
   PEANOWRAP2P_FLAGS = -O2 \
       --target=aie2p-none-unknown-elf \
       -I${MLIR_AIE_DIR}/include
   ```

   the text landed **before** the backslash and killed the continuation. The
   makefile still parses; it just loses the rest of the flags. All three
   `Gemma4/mtp_assistant` units have this shape. The repair: match the whole
   logical line, continuations included.

4. **The same fixer once ate a recipe line's leading TAB.** It treated any
   line holding both `AIECC_FLAGS` and `=` as an assignment and collapsed all
   its whitespace. A recipe line that starts with a TAB, such as

       cd ${@D} && aiecc ${AIECC_FLAGS} --get-txn --txn-name=${@F} \

   matches, because of the `=` in `--txn-name=`. Turning that tab into a space
   breaks the makefile with `*** missing separator`. That symptom at least is
   loud, and the repair is to put the tab back.

5. **A `ctx.func` fixer decided a call was already done by looking for the
   text `link_with` anywhere in the call.** When the unit names its kernel
   *from* its object file, as `generic_decoding_layer/iron/RoPE.py` does:

   ```python
       ctx.func(link_with[:-2], ...)
   ```

   the guard matches the **argument**, the script skips the edit, and the core
   loses its `link_with` with nothing put in its place. The MLIR still builds,
   so nothing complains. Any unit that derives a kernel name from an object
   file name will hit this.

**After any mechanical edit, check what it did.** That is the standing lesson
of this project: a check that passes because it matched zero things has now
appeared seven times.

```bash
grep -rn 'link_with' iron/ | grep -E 'ctx\.func|aie\.core|external_func'
```

Every `@aie.core` should have no `link_with`, and every `ctx.func` that a core
calls should have one.

**Two gaps no script covered.**

- The `address =` pass-through on the unit's own `mctx.buffer` wrapper, which
  almost every unit then needs in order to pin an RTP (section 3). Without it
  the first pin fails with

      TypeError: mlir_context.buffer() got an unexpected keyword argument 'address'

  `dequant_mm_512x512x512/iron/utils.py` is the one to copy. Since pinning is
  the normal outcome rather than the exception, expect to make this edit on
  most units; it is three lines.

- The `AIECC_FLAGS` **stanza** itself. A sed over the recipe lines
  (`aiecc.py` -> `aiecc`, `--get-*`) does not touch it, and a unit whose
  stanza is unported dies at the first aiecc call with
  `Unknown command line argument '--aie-generate-cdo'`. The stanza does not
  always live in `common.mk`: `Gemma3/prefill_attention_DH256` keeps it in
  `bitstream.mk`, and `mlir_bitstream.mk` usually has a second copy. Walk
  every `.mk` in the unit.

**Reproducing an IRON error by hand? Set `ENABLE_CHESSCC=0` first.** Some
units default the other way when the variable is absent -
`Gemma4/decoding/iron/utils.py` reads
`os.environ.get("ENABLE_CHESSCC", "1") != "0"` - so running
`python3 iron/<design>_aie.py ...` straight from the shell takes the **chess**
path, skips the Peano-only code, and prints a cheerful success. `make` passes
`ENABLE_CHESSCC=0`, so it takes the other branch and fails. Export it yourself
or you will chase a bug that your reproduction cannot see.

---

## 6. Peano: build on upstream main's pin, and watch the stack

The build image installs two Peanos. `toolchain.lock` beside this file pins
both and says why:

| Which | How to select it | What it is |
|---|---|---|
| default | `$PEANO_INSTALL_DIR` | what upstream main pins in its own `utils/peano-requirements.txt`, so the version main is tested against |
| the older one | `PEANO_INSTALL_DIR=$FLM_PEANO_INSTALL_DIR` | the Peano the FastFlowLM kernels were developed with |

**Use the default, main's.** That is the decision for this port, and no build
needs the older one any more (6.5, 6.6). The older Peano is kept as a fallback
only. This section is the part you need while porting a unit; `toolchain.lock`
has the full reasoning and the exact version strings.

### 6.1 What changing Peano does and does not change

It does **not** move buffers. The buffer allocator lives in mlir-aie, not in
Peano. Measured over all 14 slots of one model folder: every buffer landed on
exactly the same address with both compilers. So an RTP pin that is right on
one Peano is right on the other, and section 3's work does not have to be
redone when the compiler moves.

It **does** change how much stack each core wants. Main's Peano spills more
registers. Measured growth on the one unit that cares: +256 bytes on the text
kernels, +64 on the vision kernel. Everything else in that folder had hundreds
or thousands of bytes to spare.

The xclbin always differs between the two compilers. That is expected:
different core code, different PDI. Compare the PDI, never the whole xclbin -
its UUID is fresh on every build.

### 6.2 The stack error, and how to think about it

**Error:**

    error: stack_size = 2048 is insufficient: this core needs 2304 bytes;
    increase stack_size to 2304 (Worker(stack_size=...) in IRON), or pass
    --no-measure-stack-size to skip this check

Upstream aiecc now measures each core's stack itself, from the call graph, and
stops when the declared `stack_size` is too small. This is new and it is a good
thing: the old build had no such check.

Never pass `--no-measure-stack-size`. If a core needs 2304 bytes and only 2048
are reserved, the stack runs into whatever sits above it and corrupts data with
no error at all.

Raising `stack_size` is the obvious fix, and on a unit with slack it just
works. On a unit with a hand-pinned memory map it usually fails next with

    error: 'aie.buffer' op would override allocated address

because the stack grew into a pinned buffer.

Remember step 15: a `stack_size` raise moves every unpinned buffer above the
stack, silently. Re-run `verify_rtp.py` after every raise.

### 6.3 The three questions to ask, in order

1. **Is the buffer in the way an RTP the engine reads?** Usually not. On
   `dequant_mm_bfp16_acc16_512x1024` the buffer sitting right above the stack
   is `tab_a`, an ordinary dequant table. Its RTPs are far away at 5376 / 5440.
   Grep the engine before you assume (section 3).
2. **Does the tile have the bytes at all?** Add up every buffer on one core
   tile and subtract from 65536 (the aie2p core data memory). That number is
   the largest stack the tile can hold, whatever you do with addresses. If it
   is smaller than what aiecc measured, no relayout can help; see 6.5.
3. **If the bytes exist but the hole is in the wrong place**, move the stack
   instead of the buffers. See 6.4.

To get the real requirement without editing a unit's sources, force the stack
tiny and read the error:

```bash
cd <unit>/build/.../bitstream/from_iron
sed -E 's/stack_size = [0-9]+/stack_size = 64/g' ../../mlir/<design>.mlir > probe.mlir
aiecc --no-progress --get-xclbin --xclbin-name=probe.xclbin probe.mlir 2>&1 \
  | grep -oE 'this core needs [0-9]+ bytes' | sort | uniq -c
```

The build is meant to fail; the error text is the answer.

### 6.4 The stack does not have to start at address 0

`aie.core` on upstream takes `stack_address` and `stack_bank` as well as
`stack_size`, and the Python binding accepts both:

```python
    @aie.core(tile, stack_size = 2112, stack_address = 5504)
```

Rules, from upstream's `include/aie/Dialect/AIE/IR/AIEOps.td`:

- The stack grows **up** from `stack_address`, so whatever sits just above it
  is what an overrun reaches.
- An explicitly placed stack must fit **entirely inside one bank**.
- It must sit in **bank 0** (bytes 0 to 16384 on aie2p) while the kernels are
  ordinary precompiled `link_files`. aiecc rejects anything else, because it
  picks one bank's address space for stack accesses and the kernel objects were
  compiled for bank A.
- `stack_address` must be 64-byte aligned on aie2p (32 on aie1 / aie2).
- Omit both attributes to keep the old behaviour: offset 0.

So on a tile whose free space is above the pinned RTPs, the cheapest fix is to
leave every buffer alone and move the stack up into the hole, as long as the
hole is still inside bank 0.

### 6.5 The unit that looked impossible, and was not

This section used to say `dequant_mm_bfp16_acc16_512x1024` `SHARE` could not be
built on main's Peano. That was wrong, and how it was wrong is the useful part.

`SHARE` fails question 2 of 6.3. Its buffers add up to 63488 bytes, leaving
exactly 2048 for the stack, and main's Peano measured 2304. The tile is 100%
allocated, so no address change of any kind can help. That much was right, and
the conclusion drawn from it - "impossible, build it with the older Peano" -
followed only because the question stopped there.

The question to ask next is **why the core wants that much stack**, not where to
put it. One function, `dq_half2`, spilled 256 bytes more than on the older
Peano. In `dq_q_g` the 4-iteration `kt` loop was `#pragma clang loop
unroll(full)`; unrolled, all 16 bfp16 tiles of a group are in flight at once and
the output stream's block registers go to the stack. The loop is now
`unroll(disable)`. `dq_half2` wants 960 bytes again, the arithmetic and the
store order are untouched, and the object code of the two MODEL_TYPEs that do
not reach `dq_q_g` is byte-identical.

| MODEL_TYPE | was | now | declared |
|---|---:|---:|---:|
| `TEXT` | 2112 | **1856** | 2048 |
| `SHARE` | 2304 | **2048** (24 cores), 1984 (8 cores) | 2048 |

No address moved, so no RTP moved, and `TEXT_W16` and `VISION` could not be
disturbed. All four MODEL_TYPEs build on main's Peano and all four verify.

**`SHARE` now has no headroom at all**: 24 of its 32 cores measure exactly 2048
of 2048. It is the first thing a later kernel or Peano change will break.
Rolling the inner `j` loop as well drops `dq_half2` to 192 bytes of stack and
costs about 700 bytes of program memory per core, if margin is ever wanted.

**This reached three switches units**, all now unblocked on main's Peano:

| MODEL_TYPE | used by |
|---|---|
| `TEXT_W16` | `LiquidAI/d1_switches` (`mm`), `d1q_switches` (`mm16`) |
| `TEXT` | `LiquidAI/d1q_switches` (`mmq`), `Qwen3_5/prefill_switches_acc16` |
| `SHARE` | `Qwen3_5/prefill_switches_acc16s` |

A switches unit is still only as portable as its least portable leaf, so check
every app's MODEL_TYPE before deciding which compiler a switches unit uses.
Nothing under `FLM_Xclbin` selects the older Peano any more.

The general lesson, worth more than the fix: **a stack that does not fit has two
sides.** Moving buffers changes the supply; changing the kernel changes the
demand. Question 2 of 6.3 only closes off the supply side. When the tile is
full, go and read what the deepest function is doing.

Keep `-ffunction-sections -fdata-sections -fstack-size-section` (step 3)
whichever Peano you use: without them aiecc cannot measure and only warns,
which means a real overrun would pass silently.

### 6.6 The kernel main's Peano got wrong, and how it was reshaped

A stack error is loud. A miscompile is not, and this port had one:

    Gemma4/verify_decoding, kernels/attnx_score.cc
    DESIGN=fused8 FUSED8_ATTN=x FUSED8_STAGE=full MODEL_TYPE=GEMMA4_E4B
    -> verify.xclbin of gemma4-mtp:e4b

On main's Peano this object built clean, linked clean, and every buffer address
still matched `rtp_expected/`. Nothing in the build said a word. On hardware the
model wrote one correct token and then `<pad>` for ever, for text, audio and
image prompts alike, and decode fell from about 29 to about 13 tokens a second
because no speculation was ever accepted. `attnx_score` computes q.K^T and the
masked online softmax for global attention, so a wrong result there poisons
every decode step.

How it was pinned down, in case the next one needs the same walk:

1. Rebuild the unit unchanged and reproduce the failure, so the bug is in the
   tree and not in the CI image.
2. Swap one object at a time between a main-Peano build and an older-Peano
   build of the **same** `fused8.mlir`, re-running aiecc each time. Replacing
   only `attnx_score.o` fixes it; replacing the other five projection and RoPE
   kernels does not.
3. Check it is not the stack. The core measures 7168 of its declared 8192
   bytes, and the tile is full to the byte (stack 8192 + q 32768 + k 16384 +
   pa 1280 + pb 1280 = 59904, the pinned RTP address), so the stack could not
   be raised anyway.
4. Compare the two ELFs. `.data` addresses and sizes, the four exp LUT symbols,
   `core_data` placement and both linker scripts are identical. Only `.text`
   differs, and `getExpBf16` is byte-identical, so the lookup tables are not it.
5. Narrow inside the file. Split `attnx_score.cc` into translation units, build
   each with a different Peano and `ld -r` them back into one `attnx_score.o`.
   This is the step that found it. The split is a measuring tool, not a fix: it
   changes inlining, so a split that passes proves only where the fault lives.

That walk ends at one function: `row_softmax`. Build it with the older Peano
and everything else with main's, and the layer is correct; the other way round
it is wrong. `exp64`, `exp8` and `attnx_score`'s own body are all fine on main's
Peano, and `exp64`'s LLVM IR is identical between the two compilers.

**The trigger is the size of the function, not any one construct.** Break
`row_softmax` into two smaller functions and main's Peano compiles it
correctly, and it does not matter where the break falls: out-of-lining the
running-max update, or the `rowmax8` reduction, or the `exp64`-and-store tail
each fix it on their own. So this is a codegen fault that one large function
body triggers, not a bad lowering of one operation that could be avoided by
writing that operation differently.

What does **not** fix it: `-O1`, `-O2`, `-Os`, `-O3`, `-fno-strict-aliasing`,
`-fno-unroll-loops`, `volatile` RTP reads, an opaque loop counter,
`#pragma clang loop unroll(disable)`, or the `-mllvm` switches that turn off AIE
alias analysis, pointer chaining and loop-aware scheduling. `-O0` and `optnone`
do not build at all.

`-O3` deserves its own warning, because it is the trap here. It makes the short
text prompts look perfect and the test suite pass. It is still broken: word
error 0.32 against the shipped kernel's 0.02, and the runtime 2.4x. The
transcripts show the same `<pad>` collapse, just later and less often. **A pass
is not the bar; the shipped kernel's accuracy number is.** Read the output, do
not just read PASS.

The fix in the tree is the smallest of those splits: the lazy running-max
update is now a `noinline` helper, `lazy_max`, that `row_softmax` calls. The
maths is unchanged, down to the `LAZY = 8.0f` threshold and the order of the
operations, and the call costs nothing measurable (the ASR suite runs in 13.4 s
either way). Both Peanos build it correctly, with word error 0.0202 and every
RTP address, every other object and both linker scripts unchanged.

Be clear about what that is: **the Peano bug is still there.** It has not been
reported or fixed, and nothing in the build detects it. The kernel only keeps
out of its way, which is why `lazy_max` carries a comment saying the `noinline`
is load-bearing. A later edit that merges it back, or a new kernel that grows a
function of that shape, can walk into the same silence.

So before you call a ported unit done, run it. Building, matching addresses and
passing a threshold are three things a miscompiled kernel can all do.

---

## 7. The `.switches` units

Some of a model folder's files are `.switches`, not kernels. A `build.sh`
rebuilds several *other* units into a scratch tree, runs aiecc on each, and
packs the results with
`flm-dev-kit/aie2p-launchlib/launchlib/tools/make_package.py`. A `.switches`
file holds control packets that move the NPU from one app's configuration to
another's without a full reload.

The seven switches files of the Qwen3.5-4B folder were ported together and all
seven build. None is byte-identical to the shipped file, and every difference
is accounted for. **Nothing has been loaded on an NPU** (section 8). This
section is the recipe; `UPSTREAM_STATUS.md` says which switches units are
done.

None of this needs an NPU or XRT.

### 7.1 Patch `make_package.py` once

Four things it reads changed shape:

| What | Old | New | Fails how |
|---|---|---|---|
| `packet_info` | `<pkt_type = 0, pkt_id = 15>` | `<pkt_id = 15>` | **silently** |
| `shim_dma_allocation` | `@sym(MM2S, 0, 0)` | `@sym(%tile, MM2S, 0)` | **silently** |
| core ELF | `<prj>/core_C_R.elf` | `elfs_main_core_C_R/elfs_main_core_C_R.elf` | loudly |
| addresses MLIR | `<prj>/input_with_addresses.mlir` | beside the xclbin | loudly |

Make the `pkt_type` part optional, add a second `shim_dma_allocation` pattern
that reads the column out of the tile SSA name, glob the new ELF name, and fall
back to the output directory for the MLIR. That work is already in
`flm-dev-kit/aie2p-launchlib/launchlib/tools/make_package.py`; read it there.

### 7.2 Then prove the two silent ones matched

This is the step people will skip. Do not skip it.

A wrong `packet_info` regex does **not** throw. It writes a manifest with no
`tile` lines, launchlib then cannot address any tile by packet, and
`switch_files` happily writes a file with **zero control packets** and
`packet_arg -1`:

    cold_layer    txn 308356 B packets      0 B packet_arg -1     <- broken
    cold_layer    txn  82444 B packets 125160 B packet_arg 4      <- right

Exit code 0 both times. So count, per app, instead of trusting the exit code:

- `controller_id = #aie.packet_info` in the design against `tile` lines in the
  manifest,
- `aie.shim_dma_allocation` against `alloc` lines,
- `= aie.core(` against `core` lines.

Fail on a mismatch, and fail on a design with no `packet_info` at all. `core`
is the control: its pattern did not change, so it still matches when the other
two do not. A healthy run looks like this:

```
layer    tile 55/55   alloc  0/0    core 31/31
mm       tile 56/56   alloc 24/24   core 32/32
```

The porting work had a `check_manifest.py` that did this counting. It is
**not** in this repository; the three counts above are the whole of what it
did.

`launch::build()` also checks itself (`ctrlpkt.check` defaults to true): it
builds every kernel twice, once by packets and once by TXN, replays the
packets through a model of the switch registers and throws unless they land in
the right tile with the same end state. So a build that finishes has passed
that too.

### 7.3 The `build.sh` edits

About ten lines, the same six changes in each script:

```diff
-FLAGS="--aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge"
+FLAGS="--no-progress --get-input-with-addresses"

-    (cd "$out" && aiecc.py $FLAGS $extra --aie-generate-xclbin --xclbin-name="$app.xclbin" \
-        --aie-generate-txn --txn-name="${app}_txn.mlir" design.mlir)
-    for f in "$out"/design.mlir.prj/main_core_*.elf; do ln -sf ... ; done
+    (cd "$out" && aiecc $FLAGS $extra --get-xclbin --xclbin-name="$app.xclbin" \
+        --get-txn --txn-name="${app}_txn.mlir" design.mlir)

-build_one mm   $MM_UNIT dequant_mm_aie.py "--alloc-scheme=basic-sequential" ...
+build_one mm   $MM_UNIT dequant_mm_aie.py "" ...

-    "$WORK"/layer/design.mlir.prj/input_with_addresses.mlir |
+    "$WORK"/layer/input_with_addresses.mlir |

-grep -hoE 'address = [0-9]+ : i32, mem_bank = [0-9]+ : i32, sym_name = "RTP_L_attn_(qk|kv)...' \
+grep -hoE 'address = [0-9]+ : i32(, [a-z_]+ = [^,]+)*, sym_name = "RTP_L_attn_(qk|kv)...' \
```

The ELF symlink loop goes away because the patched `make_package.py` finds the
new name itself.

Only some switches units have a `build.sh` of their own; the rest are Makefile
wrappers that call one of them with an argument and need no change. In the
Qwen3.5-4B folder, four scripts serve seven files:

    prefill_switches_acc16   -> prefill_switches/build.sh acc16
    prefill_switches_acc16s  -> prefill_switches/build.sh share
    vision_switches_acc16    -> vision_switches/build.sh acc16

### 7.4 Where to run it from

`build.sh` finds everything by walking up from itself:

    X  = $HERE/../..                      the FLM_Xclbin tree, for the leaf units
    LL = $X/../aie2p-launchlib/launchlib  for make_package.py and the headers
         $X/../FLM_DLL/include            for switch_files.cpp

That is the shape of a normal checkout, so in the repository it just works. If
you build in a scratch tree instead, reproduce that shape: an `FLM_Xclbin`
root with `aie2p-launchlib` and `FLM_DLL` as siblings. The port changes no
path.

### 7.5 Expect the RTP check to fire

`--alloc-scheme=basic-sequential` went to three apps and has no replacement, so
the usual rule applies: for every leaf unit, run `tools/rtp/verify_rtp.py` and
pin anything that moved (section 3). Two of the four units ported for the
switches had an RTP move:

    Qwen3_5/gated_attention_prefill_chunked   three RTPs, 96 bytes high, nothing caught it
    Qwen3_8/gated_attention_verify            two RTPs, far off, build.sh's own check caught it

The chunked attention one is a trap for any map-driven shortlist: that
artifact's map entry names the `minicpm_v_4_7` and `qwen4_moe` engines,
because those are the engines that load it as an `.xclbin` slot. The Qwen3.5
engine loads it from the **switches** as the app `attnc`, which the map does
not know about. So for a unit that only appears inside a switches file, read
the engine by hand. The three addresses are 64256, 64288 and 64320, from
`flm-dev-kit/FLM_DLL/detail/qwen3_5vl_npu/qwen3_5vl_npu_sequence.hpp`
(`mha_bfp16_l_begin`, `mha_bfp16_l_end`, `mha_bfp16_window_size`).

**Nobody has added that entry to `tools/rtp/pins.override.json`, so today
`verify_rtp.py` passes this unit vacuously.** Adding it is a small, useful
job for whoever picks up this unit next.

### 7.6 Do not expect byte-identical output

A switches file contains each core's compiled program and the whole stream
switch configuration, so a different compiler and a different router change it
by construction, exactly like the xclbin's PDI. Compare by meaning, not by
bytes.

The porting work used a `compare_switches.py` for this. It is **not** in this
repository. What it did: per kernel, compare the TXN word by word after
replaying it into a model of the registers; take the union of everything the
kernel writes through either transport; compare the packets by shape and then
by payload.

**A comparison tool must read the switches header generically.** An earlier
`switches_dump.py` asserted the Qwen3.5 magic (`assert lines[0] == "Q35SW1"`),
so it could not open a `d1`, `d1o`, `d1q`, `d3` or `r2t2` switches file at all
and died with an `AssertionError`.

Over all 59 kernels of the seven Qwen3.5-4B files, the only words one side
writes and the other does not are stream-switch registers, core program
memory, core data memory and three DMA channel start-queue words per core row.
Anything outside that list is a finding.

One difference is worth knowing in advance, because it looks alarming: the
shipped files write **up to eight times more bytes into core data memory** than
upstream does. The fork's mlir-aie filled each core's `.bss` with whatever
followed `.data` in the ELF *file* - the `.comment` string, the symbol table -
instead of zeros. Upstream writes zeros, which is what C and C++ require.

### 7.7 The leaf units, and the Peano catch

The glue is cheap; the leaf units the switches pull in are the real cost. For
the Qwen3.5-4B folder that is 14 leaf units, of which four were ported for
this round:

    Qwen3_5/gated_attention_prefill_chunked
    Qwen3_5/lm_head8
    Qwen3_5/dflash2_layer
    Qwen3_8/gated_attention_verify

**Main's Peano now builds all seven switches files.** It did not when this
section was written, and the way out is worth remembering.

`Qwen3_5/dflash2_layer`'s two glue kernels crash the OLDER Peano with

    fatal error: error in backend: unable to legalize instruction:
        %39:_(p0) = G_PTRMASK %36:_, %38:_(s20)

and that unit is the `draft` app of `verify_switches`. Meanwhile
`dequant_mm_bfp16_acc16_512x1024`, which the two acc16 prefill variants need,
was believed to build only on the older Peano. Those two facts together meant
no single Peano could build the folder, and six of the seven were built with
the older one.

The deadlock was not real. It rested on one half of it being a hard limit, and
section 6.5 shows it was not: a one-line kernel change took the acc16 stack
back under its budget on main's Peano. All seven now build with main's, and
nothing under `FLM_Xclbin` selects the older Peano.

**Still record which compiler you used.** A switches unit is only as portable
as its least portable leaf, and the next one may genuinely split.

---

## 8. What is still unknown

These are open. Do not treat any of them as settled because a build was green.

- Whether a `.switches` file is right **on hardware**. The seven Qwen3.5-4B
  files build, and every difference against the shipped file is accounted for
  (section 7), but nothing has been loaded on an NPU. Whoever does that must
  use the `*_switches_base.xclbin` from the **same build**: the routes moved,
  so the switches and the xclbin are one unit.
- Whether any kernel accidentally depended on the junk the fork wrote into
  `.bss` (section 7.6). Nothing in the dev kit looks like it does, and a kernel
  that did would be reading an uninitialised variable, but only a model run
  would settle it.
- The two `quick_route.py` files (`MiniCPM5/moe_decoding`,
  `Hy_mem_30BA3B/moe_decoding`) need a rewrite, not a port: they import
  `aie.compiler.aiecc.main`, which is gone with no replacement.
- Chess (`ENABLE_CHESSCC=1`) is untested in this port: it needs Vitis and a
  licence, neither of which the build image has.
- Whether any unit with a tighter memory budget cannot take its pins. Every
  unit tried so far had room. One unit has since run out of room for its
  **stack** instead: `dequant_mm_bfp16_acc16_512x1024` on main's Peano
  (section 6.5).
- Whether the extra 256 bytes of stack that the `dq_half2` dequantiser wants
  on main's Peano can be given back by a kernel or compiler change. Nobody has
  tried hard.
- How many more units have an unpinned RTP that the old allocator happened to
  place correctly. This is measured rather than guessed: **163 artifacts have
  an RTP and a shipped model that uses them; the lock file covers 58; 88 have
  no lock stanza and no check of their own**, over 66 build units.
  `tools/rtp/verify_rtp.py` closes that for any unit you build, but 177 RTP
  families still need one engine file read each before they can be pinned.
  `tools/rtp/README.md` has the rest of that story.

When you finish a unit, record it in `UPSTREAM_STATUS.md`. That file, not this
one, is where the project tracks what is done.
