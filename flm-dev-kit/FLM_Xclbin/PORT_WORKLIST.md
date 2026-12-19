# Port worklist: what is left for the aie2p machine

This is the to-do list for finishing the port of the dev kit's kernel builds
to upstream mlir-aie (AIE2P / NPU2).

**Everything that can be done on a build machine is done.** What is left is
five overlays, all stuck on the same thing, and all of it needs an NPU.

## Where things stand

- **288 builds are ported** (`upstream_ported.json`). They build on upstream
  mlir-aie with Peano main, and all pass `tools/rtp/verify_rtp.py`.
- **5 builds are blocked** (`upstream_blocked.json`), all on one cause:
  section 1.
- **0 builds are left to port.** Running "Dev-kit xclbins" by hand with mode
  `unported` now plans nothing at all, which is the point of that mode.

An **RTP** (run-time parameter) is a small buffer the host writes at a fixed
address on a core. The engines in `FLM_DLL` hard-code those addresses, so a
kernel change that moves one breaks the model with no error. Check every
build you touch with `verify_rtp.py`, and keep `rtp_addresses.lock.txt` in
step.

### The two lists CI reads

| File | What it means |
|---|---|
| `upstream_ported.json` | builds and keeps its RTPs. CI **requires** it to build; a failure is a real failure. |
| `upstream_blocked.json` | does not build, we know why, and the reason needs hardware. Report only. Mode `unported` skips these, so that mode lists only what somebody can act on today. Every other mode still builds them, so a change that breaks one is still seen. |

An artifact must never be in both; the plan says so out loud if it is. When a
blocked build starts building again, the report stops hiding it under
`blocked` and reports its RTPs like any other build.

## 1. The only thing left: the router moved, so the engines' tables are stale

Five overlays build their xclbin, place every buffer where the engine expects
it, and then fail the same check, `check_engine`:

| Build | What matches | What differs |
|---|---|---|
| `Bonsai/prefill_overlay` | BDs, lock values, channels, both layout headers | stream switch regs, shim mux/demux |
| `MiniCPM_V_Q80/prefill_overlay` | BDs, locks, channels, layout header | stream switch regs, shim mux/demux |
| `MiniCPM_V_Q80/vision_overlay` | the same | the same |
| `MiniCPM_V_Q80/vision_overlay2` | the same | the same |
| `minicpm_ocr/vision_overlay` | channels, locks, channel starts, core BDs, layout header | stream switch regs, shim mux/demux, some memtile BDs |

One cause: **upstream's router picks different routes through the stream
switches.** Nothing that carries an address has moved. The engines replay
these register writes to switch configurations, so a rebuilt xclbin and the
engine's saved tables genuinely disagree, and `check_engine` is right to stop
the build. Do not switch it off.

Finishing it is one decision, not five:

1. Run `make engine` in each unit. It rewrites the engine's tables from the
   new build.
2. Run each model on an NPU and check its output.

**Read this before step 1.** With this toolchain `--get-txn` merges
neighbouring memtile BD writes, and a unit tool that reads each block as one
BD loses BDs. `Qwen4/prefill_overlay`, `Bonsai` and the three
`MiniCPM_V_Q80` overlays now have the fixed `extract_txn2.py` (an 8-line
split, identical in all five). `Hy_MT2_1.8B/prefill_overlay` and `Flint` do
**not** yet; fix them the same way before regenerating anything there. The
engines use their saved tables, so nothing is broken at run time today.

## 2. Checks only an NPU can do

These builds are ported and pass CI, but a change in them can only be proven
on hardware. The first four are new in this round.

- **`dequant_mm_bfp16_acc16_512x1024`: the `dq_q_g` `kt` loop is now rolled.**
  This is what made `TEXT` and `SHARE` fit (UPSTREAM_PORT.md 6.5). The
  arithmetic, the operand order and the store order are unchanged, and no
  address moved, so the numbers should be identical. Speed is not measured:
  the loop trades 8 vector spill/reload pairs per group for loop control, and
  the code got smaller. Bench qwen3.5:4b prefill.
- **`SHARE` has no headroom: 24 of 32 cores measure exactly 2048 of 2048.**
  It builds today and will be the first casualty of any later kernel or Peano
  change. Rolling the inner `j` loop as well drops `dq_half2` to 192 bytes of
  stack and costs about 700 bytes of program memory per core.
- **`Gemma4_26B_A4B/prefill_overlay` fits without `-Os`.**
  `_Q4_K_bfp16_relaid` is `noinline` and `attn_g_qk`'s key-tile loop is
  rolled. Against a plain `-O2` build exactly two functions change; the hot
  sliding-window `attn` and the whole odd-row program are byte-identical,
  which is why this was taken over `-Os` (which changed every function). Both
  cost something at run time. Bench gemma4-it:26b-a4b prefill.
- **`MiniCPM_V_Q80/vision_attn_kv`: its RTP pin was wrong for the overlay
  variants.** It was pinned flat at 57344, which is the stand-alone (8 KB
  stack) address; the engine's `ATTN_RTP_ADDR` for both vision overlays is
  52224. The pin is now `stack_size + CT_L_OFFSET`, so it is 57344
  stand-alone and 52224 in `OVL` / `OVL48`. The stand-alone artifact is
  unchanged; test the vision path once the overlays are finished.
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
- **The `.switches` files have never been loaded on an NPU.** They build and
  every difference against the shipped file is accounted for, but that is not
  the same thing (UPSTREAM_PORT.md 8).

## 3. Bonsai: the one place `--no-measure-stack-size` is used

`Bonsai/prefill_overlay`'s Makefile passes `--no-measure-stack-size`, for its
base design only. That flag is banned everywhere else in this port, so the
reason is recorded here as well as in the unit.

The earlier note in this file said `aiecc` adds up the stacks of the two ops
on a core. **It does not.** Probed on their own, the matmul needs 1856 bytes
and the attention 4224; the fused core measures 4416, which is the attention
plus a 192-byte dispatcher wrapper. `aiecc` takes the maximum over the call
graph, correctly. What it cannot express is that this core has **two** stack
budgets: 4096 for the matmul (which also anchors `x_0` at 0x1000) and 6144
for the attention, which runs into the part of `x_0` no attention run uses.

The two ops never run at once - one dispatcher branch per go lock
(`kernel/fused.cc`), both ops on all 32 cores (`tools/gen_layout.py`), one
run in flight on the host. So the unit's own `tools/check_stack.py` does the
right check instead, on every build: each op's deepest call chain against its
own budget, failing on an indirect call, on recursion, or on an empty ELF
glob. It measures matmul 1984 of 4096 and attention 4416 of 6144.

**Do not copy this flag to a unit with one op per core.**

## 4. Small leftovers (no hardware needed)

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
- The three `MiniCPM_V_Q80` overlays report `UNKNOWN` from `verify_rtp.py`.
  Their base designs declare only `arena_<row>_<col>` per core, so there is
  no RTP-shaped buffer to look at; the real RTPs are offsets inside the arena
  that `check_engine` compares. A `_no_rtps` stanza in `pins.override.json`
  would make that explicit. It was deliberately **not** written this round:
  "this design has no RTPs" is an assertion that later hides a real problem
  if it is wrong, and these builds are blocked anyway, so it should be made
  by someone who has read the generated layout headers against the engine.
- `tools/rtp/sweep_mt.sh` needs an **absolute** `<unit-dir>`. `build_one.sh`
  does `cd "$UNIT_DIR"` and then builds `KEEP_DIR="$UNIT_DIR/artifacts/..."`,
  so a relative path is applied twice and the kept copies land in a nested
  directory. `check_artifacts.py` catches it (`kept_rc=1`), but the error
  does not say what went wrong.

## Things learned in this round

- **A stack that does not fit has two sides.** Moving buffers changes the
  supply; changing the kernel changes the demand. Three of this round's five
  stack failures were fixed on the demand side, and one of them
  (`dequant ... SHARE`) had been written down as arithmetically impossible on
  the supply side, which it was. Ask what the deepest function is doing
  before you decide a tile is full.
- `aiecc` measures the maximum over a core's call graph, not a sum. A core
  that really has two stacks needs its own checker (section 3).
- A pin that is right can still be wrong: `vision_attn_kv` pinned an RTP at a
  flat address that only matched one of its three variants. Pin relative to
  what actually determines the address.
- The old allocator's layout is recoverable from the engine's saved tables: a
  DMA BD word carries its buffer's base address. That is how the MiniCPM
  overlays' old addresses were read back, and the decoder was validated
  against a design that was already hand-pinned.
- Upstream `aiecc` writes `input_with_addresses.mlir` beside the xclbin, not
  in `<design>.mlir.prj/`. A scrape of the old path gives an empty file.
- Buffers now start on 64-byte boundaries. Hand-made bank plans must round
  padding up.
- The new router can send a packet flow over a plain `aie.connect`. A
  `check_routes.py` must follow those, or it reports "routed to []".
- The 255-element BD limit is counted in elements, not 32-bit words. A bf16
  transfer of 256 can be moved as 128 int32 with the same bytes.
- `verify_rtp.py` cannot check a `build/` with several designs in one go. The
  CI report checks one design at a time, and a `.switches` unit must be
  checked one app at a time, with `--variant`.

## When a build works

1. Check its RTPs: `tools/rtp/verify_rtp.py --unit <unit> --build-dir
   <unit>/build [--model-type <MT>]`. `MISMATCH` means an RTP moved: pin it.
   `UNKNOWN` is **not** a pass.
2. Add its artifact name (`xclbins-...`) to `upstream_ported.json`, sorted,
   and remove it from `upstream_blocked.json` if it was there.
3. If it writes an `rtp_addresses.txt` a shipped model uses, its stanza
   must be in `rtp_addresses.lock.txt`. The assemble job prints the command.
4. Push. CI builds the newly listed artifacts as ported: a failure is a real
   failure.
