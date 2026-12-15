<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# rms_gated — y = rmsnorm_HEAD(o) w silu(z) for each head, over L rows

```cpp
#include "rms_gated_seq.hpp"
rms_gated::sequence(seq, L, o, z, w, y);           // or
std::make_unique<rms_gated::metadata>(L, o, z, w, y);
```

User: the DeltaNet ssm_norm in prefill. An app can set `rerun` (since 2026-11-11): a call after a call of
the same program then runs only its sequence (about 7 us less a call).

## Sizes

| size | support |
|---|---|
| HEAD = 128, HEADS = 32 | tuned (Qwen3.6-35B-A3B): chunks of 16 heads = 64 vectors, the asm gate loop; all the numbers below |
| HEAD a multiple of 32 (32 .. 2048), any HEADS | general: the same design from `config.toml`. The asm gate loop takes any chunk of 4 vectors or more (its vector count is an argument); a smaller chunk uses the C loop. HW state (2026-11-11): HEAD 96 x HEADS 6 ran: L 2 .. 256 PASS; L 1 (576 elements) fails the rel L2 limit of the test (1.97e-3 against 1e-3) with every element within 1 ulp. HEAD 64 x 48 and HEAD 64 x 1 are built but have no HW result yet (the NPU was not free). Test a general size before a model uses it |
| HEAD not a multiple of 32, or HEAD > 2048 | not supported: the design script stops with a message |
| L | any L >= 1 (tested 1 .. 65536; no pass is needed). The x, z and y BDs of a column are linear (no field depends on L). Only the 32-bit byte offsets end it: L about 780000 (`NOTES.md` section 7) |

## Files

| file | what it is |
|---|---|
| `config.toml` | The model numbers: `HEAD` (bf16 in a head, a multiple of 32), `HEADS` (heads in a row), `EPS`. The default is Qwen3.6-35B-A3B. |
| `iron/rms_gated_design.py` | The design (placed style, `common/placed.py`). It reads the config and makes all the other numbers. `--trace-size N` makes the `make trace` build. |
| `kernel/rms_gated.cc` | The core kernel. It is called once for each chunk (`CHUNK_HEADS` heads): the scales in C, then the gate loop (`rg_gate_asm`, or the C loop for a chunk under 4 vectors or with `KERNEL_ARGS=-DRG_GATE_C`). |
| `kernel/asm/rms_gated_gate.s` | The hand asm gate loop `rg_gate_asm` (modulo schedule, 14 cycles a vector). GENERATED and checked in: do not edit, do not regenerate with other options without a HW data check (II 12 and II 16 are wrong on HW). |
| `kernel/asm/gen_rms_gated_asm.py`, `asmgen.py` | The generator of the `.s` (`python3 gen_rms_gated_asm.py out.s`, default `RG_II=14`: it reproduces the `.s` byte for byte) and its timing checker. `latency_micro.cc`: micro compiles of latency facts (not built). |
| `host/rms_gated_seq.hpp` | The runtime sequence (one uC per column) and `rms_gated::metadata`. Program `"rms_gated/rms_gated"`. |
| `host/test_rms_gated.cpp` | The test. It has its own fp64 reference that uses the params header, so it works for each config. |
| `host/trace_rms_gated.cpp`, `trace.toml` | `make trace`: the traced ELF, run by plain XRT (L = `TRACE_L`). |
| `build/gen/rms_gated_params.hpp` | GENERATED, read-only. `make gen` writes it from the config. |
| `NOTES.md` | Agent notes: numbers, tries, assumption audit, review, open items. |

## Data

All bf16, rows packed. Each argument is a `Bind` (buffer, byte offset).

| argument | shape |
|---|---|
| o | `[L][HEADS * HEAD]` |
| z | `[L][HEADS * HEAD]` |
| w | `[HEAD]` |
| y | `[L][HEADS * HEAD]` |

Arithmetic: fp32 sum of squares, w as stored. silu(z) = z / (1 + exp(-z)) with the vector exp2 of the
AIE4 (VEXP2.fp32, bf20 precision, the input is clamped to +-64) and 1 / d from a bit-trick seed and two Newton
steps. y = bf16(o w s z / d). Against the fp64 reference rounded to bf16: cosine 1.0000000, rel L2 1e-4 .. 3e-4
(2 - 5 % of the elements are 1 ulp off). The asm gate loop and the C loop give the same bits (HW, 2026-11-11:
0 words differ at L 1, 36, 256, 2048, rows with |z| up to 1200 among them).

## Units

A chunk is `CHUNK_HEADS` heads (`CHUNK_LEN = CHUNK_HEADS * HEAD` bf16): the largest divisor of `HEADS` with
`CHUNK_LEN <= 2048`. A row is `CHUNKS_PER_ROW` chunks. The chunks of all rows are in a line. They go in groups
of `CORES` (one chunk for each core of a column), and the groups are split over the columns.
L = 1 is 2 chunks and 2 pad chunks on the 4 cores of column 0.

| config | CHUNK_HEADS | CHUNK_LEN | CHUNKS_PER_ROW |
|---|---:|---:|---:|
| HEAD = 128, HEADS = 32 | 16 | 2048 | 2 |
| HEAD = 64, HEADS = 48 | 24 | 1536 | 2 |

## Floorplan

```
per column c (x COLS), core k (x CORES):
  shim MM2S 0: o chunks         -> mem S2MM 0   \
  shim MM2S 1: z chunks         -> mem S2MM 1   -> mem MM2S k (o chunk, z chunk, in turn) -> core k S2MM 0
  shim MM2S 2: w (HEAD bf16)    -> core k S2MM 1, all cores of the column at once (a broadcast)
  core k MM2S 0: y chunk        -> mem S2MM 2+k -> mem MM2S CORES  -> shim S2MM 0
```

A launch of a column is the same sequence each time (no BD that runs only once), so `rerun` works:

1. One RTP word for each core of the column: its chunk count (written before the BDs; no RTP lock).
2. w: one DDR run of HEAD bf16 to the 4 cores (shim BD 16). A core waits for w, copies it for each head of a
   chunk (`rms_gated_take_w`), does its chunks, then frees its w buffer for the next launch.
   (w as a whole chunk in the x stream was 5-9 us slower a column: each 256 B DDR run costs about 0.1 us.)
3. `PAD = (CORES - chunks % CORES) % CORES` pad chunks come first (o, z: the first chunk again; y: to the place
   of the first chunk, the real chunk comes later on the same channel and stays). The mem tile rings deal
   the chunks to the cores in turn and never restart under `rerun`, so each launch must end at core 0.

The sequence runs on one uC for each column (the tokens of shim c go to its own controller).

## Kernel (for each chunk)

1. Scales: for each head, `s = 1 / sqrt(mean(o^2) + EPS)` (fp32, 4 heads a trip).
2. One loop over the 32-lane vectors of the chunk: `e = exp2(bias - z log2e)` (VEXP2, clamped), `d = 1 + e`,
   `r = 1 / d`, `y = bf16(((o w) s) z r)`. The hand asm leaf `rg_gate_asm` does it in 14 cycles a vector (a modulo
   schedule; the V slot bound is 11-12). The C loop takes 20.5 cycles a vector (Peano does not overlap its trips).
   The leaf needs the scratch buffer `tab` (5 constant vectors and a ring of one fp32 vector for each vector of
   the chunk: 8.9 KB for the tuned size).

## Build for another model

```
make -C rms_gated/bf16 package CONFIG=/abs/model.toml OP_BLD=/abs/build_dir
make -C rms_gated/bf16 test    CONFIG=/abs/model.toml OP_BLD=/abs/build_dir
```

Both paths must be absolute.

## Test, trace, dataflow

```
make -C rms_gated/bf16 test [ARGS="--L 1,36,256 --calls 100 --iters 5"]
make -C rms_gated/bf16 trace          # build/trace/rms_gated/studio.html, summary.txt, funcs.txt
make -C rms_gated/bf16 dataflow       # build/trace/rms_gated/dataflow.html (no run)
```

For each L, the test makes one runlist of 1 cold call and `--calls` reruns (`--rerun 0`: warm calls with a reset
each), poisons y, checks the timed output, and prints the cosine, the rel L2 against the bf16-rounded and the
unrounded fp64 reference. `--save FILE` / `--cmp FILE` write / compare the y of all cases (words that differ,
elements more than 1 ulp apart). `RG_DUMP=1` prints 96 outputs of a failing case.

## Numbers

Peano, measured (HW, 2026-11-11): median of 5 runs of a runlist of 1 cold call + 100 reruns, y poisoned before
the timed run and checked after it. All cases PASS. Interleaved A/B against the build of 2026-11-09:

| HEAD = 128, HEADS = 32, L | 2026-11-09 (C loop, no rerun) us/call | `rerun`, C loop | now: `rerun` + asm gate loop |
|---:|---:|---:|---:|
| 1 | 15.8 | 8.1 | 8.1 |
| 36 | 24.4 | 18.0 | 16.9 |
| 256 | 76.0 | 70.0 | 64.0 |
| 2048 | 489-497 | 483 | 433 (116 GB/s) |

A call that is not a rerun (another program ran before it) costs about 7 us more (an empty warm launch is 11.9 us).

## Open items

- The generator has one unknown off-by-one in its timing model (II 12 and II 16 give wrong data on HW, II 14 is
  right). Keep the checked-in `.s`. See `NOTES.md`.
- `rms_gated_s` (core pairs with a cascade, design in `../../redesign/rowops/REPORT.md` 4.3 G1): not built.

---

# rms_gated_mxint8 — y = rmsnorm_HEAD(x) w silu(z) for each head, over L rows, MX36 x, z, y

```cpp
#include "rms_gated_mxint8_seq.hpp"
rms_gated_mxint8::sequence(seq, L, x, z, w, y);           // or
std::make_unique<rms_gated_mxint8::metadata>(L, x, z, w, y);
```

The MXINT8 form of `../bf16` (the DeltaNet ssm_norm in prefill; x is o in the model). x, z and y are MX36;
w is bf16. Set `rerun = true`: a call after a call of the same program then runs only its sequence.
Notes, numbers, tries and open items: `NOTES.md`.

## Sizes

| size | support |
|---|---|
| HEAD = 128, HEADS = 32 | tuned (Qwen3.6-35B-A3B): chunks of 16 heads; all the numbers below |
| HEAD a multiple of 64, CHUNK_HEADS x HEAD <= 2048 with CHUNK_HEADS a divisor of HEADS | general, from `config.toml`; no HW result |
| other HEAD | not supported: the design script stops with a message |
| L | any L >= 1 (tested 1 .. 65536). The BDs are those of `rms_gated` (linear, no field depends on L) |

## Files

| file | what it is |
|---|---|
| `config.toml` | `HEAD` (a multiple of 64), `HEADS`, `EPS`. Default Qwen3.6-35B-A3B. |
| `iron/rms_gated_mxint8_design.py` | The design (placed style). `--trace-size N` makes the `make trace` build (TRACE_L 64). |
| `kernel/rms_gated_mxint8.cc` | The core kernel: `rms_gated_mxint8_take_w` once a launch, `rms_gated_mxint8_chunk` for each chunk. The head comment has the math. |
| `host/rms_gated_mxint8_seq.hpp` | The runtime sequence (uC 0 only) and `metadata`. Program `"rms_gated_mxint8/rms_gated_mxint8"`. |
| `host/test_rms_gated_mxint8.cpp` | The test: fp64 reference, mx pass rule, `--save` / `--cmp`. |
| `host/trace_rms_gated_mxint8.cpp`, `trace.toml` | `make trace`. |
| `NOTES.md` | Agent notes. |

## Data

Each argument is a `Bind` (buffer, byte offset).

| argument | shape |
|---|---|
| x | `[L][HEADS * HEAD / 32][36]` bytes, MX36 |
| z | `[L][HEADS * HEAD / 32][36]` bytes, MX36 |
| w | `[HEAD]` bf16 |
| y | `[L][HEADS * HEAD / 32][36]` bytes, MX36 |

MX36 unit (32 values): 4 x [E8M0 E][8 int8], the same E 4 times; value = m 2^(E - 133).
Arithmetic: fp32. silu(z) = (1 + tanh(z / 2)) / 2 with VTANH (bf16 out). Not bit-exact; against fp64: cos 0.99995,
rel L2 9.4e-3 (the MXINT8 step).

## Units

A chunk is CHUNK_HEADS heads (CHUNK_LEN values, CHUNK_BYTES = CHUNK_LEN / 32 x 36 B). A row is CHUNKS_PER_ROW chunks.
Chunks are dealt to the cores as in `rms_gated` (pad chunks first, rings end at core 0).

| config | CHUNK_HEADS | CHUNK_LEN | CHUNK_BYTES | CHUNKS_PER_ROW |
|---|---:|---:|---:|---:|
| HEAD = 128, HEADS = 32 | 16 | 2048 | 2304 | 2 |

## Floorplan

```
per column c (x 3), core k (x 4):
  shim MM2S 0: x chunks         -> mem S2MM 0   \
  shim MM2S 1: z chunks         -> mem S2MM 1   -> mem MM2S k (x chunk, z chunk, in turn) -> core k S2MM 0
  shim MM2S 2: w (HEAD bf16)    -> core k S2MM 1, all cores of the column at once (a broadcast)
  core k L1 y (2 slots) -> core MM2S 0 -> mem S2MM 2+k -> mem MM2S 4 -> shim S2MM 0
```

L1 a core: x, z, y 2 slots each (MX), wf, xf, zf (fp32 chunk), the dequant identity (4224 B), stack 4096.
The sequence runs on uC 0 (single uC).

## Kernel (for each chunk)

1. Dequant x and z: an MX MMAC with an identity (E = 126) per 128 values gives xf = x / 2, zf = z / 2 (fp32).
2. Scales: per head s = 1 / sqrt(4 sum(xf^2) / HEAD + EPS) (bit-trick seed + 3 Newton steps); xs = xf wf s, wf = 2 w.
3. Gate per head: y = xs zf + (xs zf) tanh(zf). The pushes of head h-1 (`fifo_st_push_conv_v64mxint8_ebs32`) go in
   the body of head h (peel), then `fifo_st_flush`. The core DMA sends the y slot.

## Build for another model

```
make -C rms_gated/mxint8 package CONFIG=/abs/model.toml OP_BLD=/abs/build_dir
make -C rms_gated/mxint8 test    CONFIG=/abs/model.toml OP_BLD=/abs/build_dir
```

## Test, trace, dataflow

```
make -C rms_gated/mxint8 test [ARGS="--L 1,36,4096 --calls 20 --iters 5 --rerun 0|1 --save F --cmp F"]
make -C rms_gated/mxint8 trace      # build/trace/rms_gated_mxint8/summary.txt, funcs.txt
make -C rms_gated/mxint8 dataflow
```

For each L: 1 cold call + `--calls` reruns, y poisoned before the timed run and checked after it, then a mixed runlist
of all cases. `--save` / `--cmp` write / compare the y bytes of all cases.

## Numbers

HW 2026-11-25, us a call (1 cold + 20 reruns, median of 5): L 1 14.2, L 36 20.4, L 256 59.1, L 2048 374.7,
L 4096 733.2, L 65536 11478.9 (78.9 GB/s). bf16 `rms_gated` in the same session: 12.6, 20.6, 68.1, 446.5, 874.9,
13381.3. Core bound (trace: 1261 cycles a chunk). PM: 6400 B `.text`.

## Open items

- Gate in hand asm (29 -> about 16 cycles a head), dequant inside the gate, sumsq order. See `NOTES.md` section 6.
