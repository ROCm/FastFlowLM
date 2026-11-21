# attn_prefill: notes

Note: commit 01b1d046a (2026-11-16) removed `../deprecated/`. A path `../deprecated/X` here is in git history: `git show 01b1d046a^:FLM_Xclbin_AIE4/qwen3_6_moe_launch/deprecated/X`.

> STATE 2026-11-14 (step 9 check): 1 program, `attn_prefill_row`. `make test` 24 PASS, 260 of 260 weird-L cases (step 7b), 0 timeouts. Final speed: 1 @ 0 47.9, 256 @ 1000 488.5,
> 1024 @ 0 1013, 64 @ 30000 2559 us (core bound: 18 to 25 % of model; [../BENCHMARK_2026-11-14.md](../BENCHMARK_2026-11-14.md)). A launch above about 1 s can time out (49152 keys at pos 0). Overview: [../HANDOVER.md](../HANDOVER.md).

attn_prefill computes the gated causal attention of a prefill chunk:
`out[L][16][256] = sigmoid(gate) x softmax(q K^T / 16, causal) V`. Token t is cache row pos + t. Head dim 256, 16 q heads,
2 kv heads. K and V come from the cache `[2][kv_rows][256]` bf16 (`qk_norm_rope` writes the rows of the chunk first).
The op uses 12 cores. The prefill calls it one time in each attention layer. The config flag `HAS_GATE` (default true) turns
the `sigmoid(gate)` off for models with no gate (section 2, 11-12; 14 to 33 % faster, section 3).
State today (2026-11-12): ONE program. `attn_prefill_row` serves each L and each pos + L up to the cache rows with one
sequence a L (the key count is a run-time value). It was faster than the old program `attn_prefill` at each chunk size
of the engine (8, 16, 32, 128, 512, 2048) at each pos that was measured. The old program was faster only for L 97 to about
104 near pos 0 (9 to 20 %) and for 4 kv heads with L <= 64; by the user rule (an old design does not stay for a small gain
at some L) and because the engine calls only `attn_prefill_row`, it moved to `../deprecated/attn_prefill/` on 2026-11-12
(section 6, 7). There is no key or constant that limits L or pos + L (`ROW_MAX_KEYS` is gone). It ran 16 shapes with pos + L
from 4096 to 32768 and L 8 to 1024 (section 3); the limits are the time of one launch and of a uC wait (section 7).

All numbers: us a call, measured on HW. A shape is `L @ pos`; keys = pos + L. Row program: 1 cold call + reruns (`--calls` in
a runlist), out and scratch poisoned before, output checked after. The columns "old" are the old program, measured in
turn on the same data in the same process before the move (warm calls: it could not `rerun`).

## 1. Programs

| program | use it for | design in one line | state |
|---|---|---|---|
| `attn_prefill_row` | each L, each pos + L <= kv_rows (tested to 32768 keys, and L 32768 at pos 0), 1 to 4 kv heads | 64 q rows a core. Stream-fed MMAC asm leaves with a 64 x 64 tile in the accumulators. Softmax straight from the accumulators, with a rescale of a row when its sum grows. A transposer phase writes V^T to a DDR scratch buffer. The key count is in a header block; the uC copies the BD lengths from it. BD rings, so `rerun` works. One uC a column | main |
| `attn_prefill` (old) | nothing: moved to `../deprecated/attn_prefill/` (it was 9 to 20 % faster at L 97 to about 104 near pos 0 and up to 2.5x at 4 kv heads with L <= 64) | 16 q rows a core (2 tokens x 8 heads). An item (8 tokens x kv head) reads its K / V prefix from DDR. V is transposed on the MMAC in each block. Softmax through L1. C kernel | moved 2026-11-12; had an open hang (section 7) |

- Entry points in `host/attn_prefill_seq.hpp` (namespace `attn_prefill_row` only; the old `namespace attn_prefill` was in
  `../deprecated/attn_prefill/host/attn_prefill_old_seq.hpp`):
  `attn_prefill_row::metadata(L, kv_rows, gate_stride, hdr, q, gate, k, v, scratch, out)` (one app a L, each pos) and the
  form of 11-11 `metadata(L, blocks, kv_rows, ..)` (an app with a small scratch: calls with `key_blocks(pos, L) <= blocks`);
  helpers `key_blocks(pos, L)`, `pack_header(hdr, pos, L, blocks)`, `scratch_elems(blocks)`. The entry point and the
  namespace that the engine uses did not change with the move. With `HAS_GATE = false` the two forms of `metadata` have no
  `gate_stride` and no `gate` (the constructors are templates with a `requires` on `HAS_GATE`).
- The engine (code read, 2026-11-12 16:15: `engine/qwen3_6_moe_prefill.hpp`; no other engine file names the op) calls only
  `attn_prefill_row::` (one app a chunk length, `pack_header` before each call).
- Program memory: `attn_prefill_row` 15904 B (224 B free of 16128 B) + 1088 B of const data. Stack of the row kernel:
  aiecc measures 1152 B; the design gives 3072 B. (The old program: 14656 B.)

## 2. Progress log

All dates are 2026. Rows of 11-10 are the old program. Rows from 11-11 are `attn_prefill_row`. A block = 64 keys.

| date | change | what changed | before -> after | why it helped |
|---|---|---|---|---|
| 11-10 | METHOD: new test | test: 1 cold call checked, 4 warm calls untimed, poison, 3 timed runlists, whole output checked | the baseline row below uses it | the test can find a stale output and a hang |
| 11-10 | baseline | Peano build, 8 q rows a core | 64 @ 0 127.8; 256 @ 0 509.5; 256 @ 1000 2266.6; 1024 @ 0 4316.9; 256 @ 30000 47946 us | - |
| 11-10 | 2 tokens a core, fast tails | kernel, design: 16 rows a core, an item = 8 tokens; merge, sigmoid and gate loops with 4 to 8 chains | 256 @ 1000 2267 -> 1277; 1024 @ 0 4317 -> 2537; 64 @ 0 128 -> 85; bit-identical | 2 tokens share the V transposes of a block |
| 11-10 | softmax from the fp32 scores, PV onto y | kernel: 2-pass softmax, reference max moves only above a slack of 8, `grew` from the compare mask, PV straight onto y in L1 | 256 @ 1000 1277 -> 1039; 1024 @ 0 2537 -> 2109; rel L2 at 128 @ 300 3.59e-3 -> 3.15e-3 | no bf16 round trip of the scores, no tmp buffer and join |
| 11-10 | no merge into an empty partial | kernel: pointer swap for the first run; `__restrict` and walking pointers in the exp pass | 256 @ 1000 1039 -> 985; 1024 @ 0 2109 -> 1993 | one merge less an item |
| 11-10 | QK split, branchless staging, `fresh()` | kernel: MMAC part and softmax part are 2 functions; clamped image index; identity rows through a pointer + volatile 0 | 256 @ 1000 985 -> 953; 1024 @ 0 1993 -> 1922; QK + softmax 1270 -> 850 cycles a block | the staging load of the next image overlaps the MMACs; no stack copy of the identity rows |
| 11-11 | `attn_prefill_row` (new design) | design, kernel, sequence: 64 q rows a core, asm leaves, transposer phase, header block (pos is not in the sequence), `rerun`, one uC a column | 256 @ 1000 1092 (old) -> 589; 1024 @ 0 1936 -> 1493; but 64 @ 0 85 -> 130; 8 @ 0 52 -> 127 | a block of 64 rows x 64 keys: 8.8 k cycles in the old kernel, about 2.6 k here |
| 11-11 | `finalize` rewritten | kernel (C): one reciprocal a value; loads first, stores last | 256 @ 1000 589 -> 523; 1024 @ 0 1493 -> 1257; 64 @ 0 130 -> 109; 124 -> 70 bundles a trip | the 2 chains of a trip overlap |
| 11-11 | transposer with no C copy | kernel, dataflow: the owner stores V^T with `attn_vt` straight into the out chunk; the mem tile gathers the image order (4-dim BD); store-only loop for a block with no data | 256 @ 1000 523 -> 483; 64 @ 1984 405 -> 300; 1024 @ 0 1257 -> 1229; 64 @ 0 109 -> 94 | the copy was 640 cycles a d tile, and 3 cores waited for the owner |
| 11-11 | block count for each round | sequence, kernel: a round reads only the key blocks that its tokens can see | 1024 @ 0 1229 -> 986; 1024 @ 1000 1997 -> 1746 | at 1024 @ 0 the rounds need 106 of 176 blocks a column and kv head |
| 11-11 | FIX: trace sequence | trace: one wait for each shim S2MM BD | trace run: kv head 1 all NaN -> PASS | the aiecc sequence sends a token for EACH shim S2MM BD |
| 11-11 | general variant | design: 4 q heads a kv head (Q_HEADS 8, KV_HEADS 2) from the config | 256 @ 1000 364.5; 1024 @ 0 602.0; 64 @ 1984 314.1 us; 7 shapes PASS | - |
| 11-12 | run-time key count, long context | sequence, kernel, design: `pack_header` puts the shim BD lengths of the call in the header block (the V blocks of a kv head; the K blocks of a round of each class of rounds). Core (c, 0) releases a lock when the header is in L1; the uC of the column copies the words into word 2 of the BDs (`.push = false`, READ_32 / WRITE_32_D, `npu_push_bd`). The classes of rounds depend on L only. The scratch layout depends on the capacity of the app, not on the call. The limit of 2048 keys is gone | apps: one for each (L, key blocks) -> one a L. pos + L > 2048: old program only -> 64 @ 2048 473.0 (old) -> 246.1; 256 @ 4000 3347 -> 1257; 256 @ 8000 6198 -> 2219; 1024 @ 4000 13213 -> 4066; 64 @ 16384 3382 -> 1446; 64 @ 30000 about 5500 (notes) -> 2543; 256 @ 30000 21905 (notes) -> 7525 | the row kernel is 3.2x faster a (64 rows, 64 keys) block, and a column reads K / V once a round, not once an item |
| 11-12 | FIX: header layout | host: `hdr_at()`. The header block goes through the K gather of the mem tile: a core gets the words 0..15 of key rows 0 and 1 | first runs: column 2 and class 2 of column 1 NaN -> PASS | the first 32 words of the block are not the first stream word |
| 11-12 | softmax range (`rescale`) | kernel: after each pass, a row with l > 2^24 gets y and l times 2^-23.08 and one more lane of its bias x row set to 1 (the bias image has -256 there: exact). At most 6 times a pass | a score more than about 63 (log2 units) above the first key block: NaN -> right. Test `--adv`: scores to 120 above (173 log2 units), 64 @ 100, 64 @ 4000, 256 @ 8000, 64 @ 30000, 8 @ 1000 PASS, rel L2 1.8e-3 to 2.3e-3 (old 3.0e-3 to 3.1e-3) | the scale of a row follows its largest score; the old program is not needed for the range |
| 11-12 | PM: no `attn_row_init`, lock numbers, `row_bias` for size | kernel, design: const tables in the data memory (`TABLES`), `row_bias` writes the whole bias x rows, the kernel uses `CORE_LOCK_*` numbers (no lock arguments), `row_bias` is built for size | PM 15808 (320 free) -> 15904 B (224 free) with the 4 new functions in | init code 576 B, lock arguments 128 B, `row_bias` 224 B |
| 11-12 | head split for a short call | sequence, kernel: L <= 64: column c runs only kv head c on all token groups (1 or 2 rounds); header words `HDR_IDX_HEADS`, `HDR_IDX_GSTRIDE` | 8 @ 0 89.1 -> 47.3 (old 49.9); 32 @ 0 -> 45.9 (67.8); 64 @ 0 94.4 -> 69.8 (80.1); 1 @ 1984 285.9 -> 143.0 (177.9); 64 @ 1984 302.6 -> 230.2 (592.4); 32 @ 824 -> 89.4 (166.4); 64 @ 30000 3618 -> 2543 | the 2 kv heads run at the same time; one transposer a column |
| 11-12 | transposer: lazy wait | kernel: the owner of a V block waits for the out DMA only before it writes P again | 8 @ 2000 - 8 @ 1000: about 1.2 k cycles a V block and column (was about 1.8 k); 256 @ 30000 7585 -> 7525 | the 3 other cores do not stall behind the wait in the middle of a block |
| 11-12 | 1 to 4 kv heads | sequence, design: the shim BDs do not depend on the kv head (a head writes its BDs again) | KV_HEADS 4 (Q_HEADS 16): design stops -> 6 shapes PASS (256 @ 1000 720.6, old 1683.1; 64 @ 2048 657.7, old 892.6; but 8 @ 0 160.6, old 64.1) | - |
| 11-12 | cost of the new functions at long L | trace of 256 @ 1000: a key block 2643 -> 2734 cycles (range check 45 cycles a pass, more glue in the size-built core function) | 256 @ 1000 469.1 -> 494.4; 1024 @ 0 985.8 -> 1021.5; 1024 @ 1000 1746.3 -> 1792.3 (3 to 5 % slower) | not a gain: the price of the range check and of the 16 KB limit |
| 11-12 | the key `ROW_MAX_KEYS` removed (user rule: no cap on L) | `config.toml` and both designs: the key (a leftover: the key capacity of the scratch buffer of an app made with a block count, 2048) is not read any more; a config that still has it does not build | no change of the program (the design ignored the key since 14:33) | nothing in the design or the sequence depended on it: the program serves each key count up to `kv_rows` |
| 11-12 | the old program `attn_prefill` moved to `../deprecated/attn_prefill/` | Makefile `PROGRAMS := attn_prefill_row`; `host/attn_prefill_seq.hpp` has only `namespace attn_prefill_row` (the old one: `attn_prefill_old_seq.hpp`, moved to deprecated); the old design, kernel, `attn_core.hpp` copy and `test_attn_prefill.cpp` moved; `test_attn_prefill_row.cpp` has no A/B; `trace_attn_prefill.cpp` has no old branch; `TEST_OPS := qk_norm_rope` (was `qk_norm_rope attn`) | package: 2 programs -> 1; `make test`: 2 test programs -> 1 | the engine calls only `attn_prefill_row`; the old program won only 9 % at L 97 - 104 near pos 0 and at 4 kv heads (user rule: it does not stay for a small gain); it had an open hang |
| 11-12 | chain test of the row program | `test_attn_prefill_row.cpp` `--chain L` (default 64): one runlist `qk_norm_rope(L)` -> `attn_prefill_row(L)` at pos 0, the cache filled by the device only, against `cpux::qk_norm_rope` + `cpux::attention` | chain `qk_norm_rope -> attn_prefill -> decode attn` (needed the op `attn`) -> `qk_norm_rope -> attn_prefill_row`: L 64 rel L2 2.49e-3, cosine 0.9999969, PASS | the op `attn` is not needed any more (it moved to `../deprecated/attn/`) |
| 11-12 | long context test (no program change) | 16 shapes with pos + L = 4096, 8192, 16384, 32768 and L = 8, 64, 256, 1024; L 32768 at pos 0 | all PASS (rel L2 2.5e-3 to 2.6e-3); table in section 3 | the limit on L is a platform limit (section 7), not a design one |
| 11-12 | config flag `HAS_GATE` (bool; user: Llama-like models have no gate on the attention output) | config, design, kernel, sequence, app, tests: `false` removes the gate channel (`SHIM_G`, `MT_S2MM_G`, the gate BDs of the mem tile, the 2 gate BDs and 2 locks of the core, `SHIM_BD_GATE`), the `gate` buffer and the `gate`, `gate_stride` arguments of `metadata`; the kernel makes y / l (`finalize_plain`: one reciprocal a row, 3 Newton steps) in P instead of the gated `finalize`. `config_nogate.toml`, `trace_nogate.toml` | `true`: kernel object byte-identical to before (PM 15904 B, 224 B free), same numbers (47.3 / 69.5 / 492.7 / 1016.8 us at 8 @ 0 / 64 @ 0 / 256 @ 1000 / 1024 @ 0). `false`: PM 15904 B (the same), HW tests PASS (8 shapes), trace PASS; 8 @ 0 47.3 -> 36.5; 64 @ 0 69.5 -> 46.3; 128 @ 56 171.8 -> 115.2; 256 @ 1000 492.7 -> 408.5; 512 @ 312 635.3 -> 485.4; 1024 @ 0 1016.8 -> 765.1; 2048 @ 0 2778.7 -> 2290.0 us | no gate DMA, no sigmoid (exp2 and 2 Newton steps a value) in the finalize; the finalize was 19 % of the cycles at 256 @ 1000 |
| 2026-11-14 | final benchmark after `fill_idle` | no code change. One method for all ops: 1 cold + 100 reruns, 3 rounds, load 0.4 to 1.5 (`../BENCHMARK_2026-11-14.md`) | 1@0 47.0 -> 47.9; 8@1000 90.4 -> 90.5; 256@0 218.9 -> 216.7; 256@1000 494.4 -> 488.5; 1024@0 1022 -> 1013; 64@30000 2543 -> 2559. Unit: us a call. | no change (+2 % at 1@0, the others within 1.2 %): the op uses all 3 column uCs |
| 2026-11-17 | gate finalize as the asm leaf `attn_fin_asm` (open item 2) | `kernel/asm_row/gen_fin_asm.py` makes `fin_asm.s` (modulo schedule, II 9 = the v-slot bound: 9 vector ops a row of 32 lanes; no prologue, no epilogue: a step table of the store); `attn_prefill_row.cc` calls it 8 times a chunk (4 d tiles x 2 halves); the C `finalize` is removed; `finalize_plain` (no gate) is still C | A/B in one session, `--chain 0 --calls 100 --reps 3`, median of 3 rounds: 2048 @ 0 2779.5 -> 2380.4 us (-14.4 %); 2048 @ 2048 5746.5 -> 5362.2 us (-6.7 %). `make test` (24 PASS, `--calls 25`): 1 @ 0 39.6, 64 @ 0 52.2, 256 @ 0 163.7, 256 @ 1000 434.4, 1024 @ 0 812.4 us (11-14: 47.9, 69.8, 216.7, 488.5, 1013). rel L2 and cosine bit-identical to the C form at 2048 (1.60e-3 / 2.56e-3). PM 15904 -> 15968 B (160 B free) | (verified 2026-11-17, HW run) the gated call is now 4 % above the no-gate call at 2048 @ 0 (2290) |
| 2026-11-19 | `attn_prefill_row::metadata`: no delegating constructors (issue 002-kernel-to-attn_prefill) | `host/attn_prefill_seq.hpp`: the short forms (`L, kv_rows, ..`) set the members themselves instead of calling the `blocks` form. clang resolves a delegating call with no dependent argument when the template is defined, so the `requires(!G)` target failed with HAS_GATE true (the engines' Windows gate, clang++ -fsyntax-only) | no change of the program, the members or the interface; `op_api.py` page identical. clang++ and g++ -fsyntax-only on the built header: PASS with HAS_GATE true and false (the old header: the issue's error). `make test` 5/5 PASS (24 each) | clang and MSVC accept it |
| ATTN2 try 4 | PV: y load and y store inside the MMAC leaf | `gen_attn_asm.py`: one leaf `attn_pv` (x, port, yl, ys, steps, cfg0, store) with a second 32 B aligned entry `attn_mm` (QK, PV pass 0). attn_pv loads the 128 y halves (`vlda cm half`) in the free a slots before and during the staging of step 0; after the last MMAC, `jz store` then 128 `vst cm half`. `attn_ld` and `attn_s` removed. x loads stay `vlda` | A/B vs base, `--chain 0 --calls 100 --reps 3`, median of 3 interleaved rounds: 2048 @ 0 2377.4 -> 2306.8 (-3.0 %); 2048 @ 2048 5355.6 -> 5177.6 (-3.3 %); 2048 @ 6144 11324.1 -> 10901.7 (-3.7 %) us. rel L2 / cos identical (1.60e-3 / 0.9999987 at 2048 @ 0). 23 shapes + chain PASS. PM 15808 -> 15936 B (192 B free) | (verified HW run, logs `<work>/r2/mx/attn2/logs/t6*`) no call and prologue for attn_ld / attn_s; the loads fill idle a slots |

- Sum of 11-10 (old program, baseline -> final): 64 @ 0 127.8 -> 78.0; 37 @ 5 101.8 -> 67.1; 128 @ 300 598.9 -> 236.2;
  256 @ 0 509.5 -> 257.7; 256 @ 1000 2266.6 -> 980.5; 1024 @ 0 4316.9 -> 2038; 1024 @ 2000 16565.5 -> 7630;
  64 @ 16384 7508.2 -> 3347; 512 @ 8192 26760 -> 12355; 256 @ 30000 47946 -> 21905 us. 1.5x to 2.5x.
- The first try of the 11-10 softmax row (one pass, rescale of y at each grown max) was slower (section 5).
- The first form of the transposer change was slower at small shapes: 1 @ 0 106.9 -> 152.8 us. The cause was the loop that
  sets P and V^T of keys with no data to zero. After the fix: 1 @ 0 91.6 us.
- One-core bench of the leaves (11-11): scores rel L2 7.6e-8; masked P exactly 0; V^T bit-exact; out against fp64 rel L2
  1.1e-3 to 1.6e-3 from 128 to 2048 keys; with all P equal 9.1e-8 at 2048 keys. About 1950 cycles a block with a merge leaf.
- A chess build of 2026-10-29 ran 1024 @ 0 in 2648 us. The Peano baseline was about 1.6x slower (4317 us).

## 3. Speed today

<!-- bench-2026-11-14 -->
Final benchmark 2026-11-14 (after the `fill_idle` fix of the launch library; load 0.4 to 1.5; 1 cold call + 100 reruns, median of 5 runs, median of 3 rounds; logs `<work>/r2/t7d/logs/`; every case, the method and the model in `../BENCHMARK_2026-11-14.md`). This table replaces the numbers of 2026-11-12. `% of model` = model time / measured time. `change` = against the value of 2026-11-12 (the table below).

| case | warm us | rerun us | min | GB/s | % of model | 11-12 | change |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1@0 | - | 47.9 | 47.7 | - | - | 47.0 | +1.9 % |
| 8@1000 | - | 90.5 | 90.3 | - | - | 90.4 | +0.1 % |
| 256@0 | - | 216.7 | 214.9 | - | 32 | 218.9 | -1.0 % |
| 256@1000 | - | 488.5 | 483.9 | - | 18 | 494.4 | -1.2 % |
| 1024@0 | - | 1013 | 1010 | - | 25 | 1022 | -0.8 % |
| 64@30000 | - | 2559 | 2538 | - | 21 | 2543 | +0.6 % |

- No warm mode in the test. The model is the design floor of section 3 of 2026-11-12 (only 4 cases have one). All cases are inside 2 % of the notes: no `fill_idle` effect (the op uses 3 uCs).

Reference: the measurement of 2026-11-12 (kept; the `change` column above is against it).


Measured (HW, 2026-11-12 14:06 to 14:11; logs `<work>/r2/attn_long/logs/{sweep,long,long2,long30,eng,eng2}_d.log`).
`--calls 100 --reps 3` up to 1024 @ 1000 and for the engine shapes; `--calls 20` or `10` for the long shapes. Floor: design
report 2.1 (the rows with `*` come from its formula: launch 7 us + max(DDR, MMAC)). rel L2 and cosine: against the fp32 CPU
reference with bf16 output.

| L @ pos | old us | row us | row / old | floor us (model) | row % of floor | cosine / rel L2 row | cosine / rel L2 old |
|---|---:|---:|---:|---:|---:|---|---|
| 1 @ 0 | 50.0 | 47.0 | 0.94 | - | - | 0.9999994 / 1.11e-3 | 0.9999962 / 2.80e-3 |
| 8 @ 0 | 49.9 | 47.3 | 0.95 | - | - | 0.9999984 / 1.81e-3 | 0.9999959 / 2.90e-3 |
| 16 @ 0 | 53.0 | 47.3 | 0.89 | - | - | 0.9999984 / 1.81e-3 | 0.9999958 / 2.96e-3 |
| 32 @ 0 | 67.8 | 45.9 | 0.68 | - | - | 0.9999980 / 2.02e-3 | 0.9999957 / 2.97e-3 |
| 48 @ 0 | 69.6 | 70.9 | 1.02 | - | - | 0.9999979 / 2.07e-3 | 0.9999956 / 3.01e-3 |
| 64 @ 0 | 80.1 | 69.8 | 0.87 | 23 | 33 | 0.9999978 / 2.12e-3 | 0.9999957 / 2.97e-3 |
| 80 @ 0 | 98.9 | 93.3 | 0.94 | - | - | 0.9999980 / 2.03e-3 | 0.9999957 / 2.95e-3 |
| 100 @ 0 | 127.1 | 138.8 | 1.09 | - | - | 0.9999980 / 2.02e-3 | 0.9999956 / 3.00e-3 |
| 128 @ 0 | 159.9 | 150.2 | 0.94 | - | - | 0.9999978 / 2.09e-3 | 0.9999955 / 3.04e-3 |
| 160 @ 0 | 179.7 | 164.3 | 0.91 | - | - | 0.9999979 / 2.05e-3 | 0.9999956 / 3.02e-3 |
| 256 @ 0 | 273.0 | 218.9 | 0.80 | 69 | 32 | 0.9999982 / 1.93e-3 | 0.9999957 / 2.98e-3 |
| 128 @ 300 | 271.4 | 220.5 | 0.81 | - | - | 0.9999967 / 2.57e-3 | 0.9999947 / 3.25e-3 |
| 8 @ 1000 | 109.1 | 90.4 | 0.83 | - | - | 0.9999965 / 2.65e-3 | 0.9999947 / 3.25e-3 |
| 32 @ 1000 | 199.0 | 104.4 | 0.52 | - | - | 0.9999967 / 2.59e-3 | 0.9999946 / 3.28e-3 |
| 128 @ 1000 | 680.5 | 351.3 | 0.52 | - | - | 0.9999967 / 2.56e-3 | 0.9999947 / 3.25e-3 |
| 256 @ 1000 | 1093.7 | 494.4 | 0.45 | 90 | 18 | 0.9999967 / 2.56e-3 | 0.9999947 / 3.25e-3 |
| 1 @ 1984 | 177.9 | 143.0 | 0.80 | - | - | 0.9999966 / 2.61e-3 | 0.9999942 / 3.40e-3 |
| 8 @ 2000 | 177.3 | 143.1 | 0.81 | - | - | 0.9999967 / 2.57e-3 | 0.9999948 / 3.23e-3 |
| 32 @ 2000 | 329.2 | 142.7 | 0.43 | - | - | 0.9999967 / 2.59e-3 | 0.9999945 / 3.31e-3 |
| 64 @ 1984 | 592.4 | 230.2 | 0.39 | - | - | 0.9999967 / 2.59e-3 | 0.9999946 / 3.30e-3 |
| 1024 @ 0 | 2040.8 | 1021.5 | 0.50 | 257 | 25 | 0.9999985 / 1.76e-3 | 0.9999957 / 2.96e-3 |
| 1024 @ 1000 | 4827.2 | 1792.3 | 0.37 | 446 | 25 | 0.9999966 / 2.60e-3 | 0.9999946 / 3.28e-3 |
| 64 @ 2048 | 473.0 | 246.1 | 0.52 | 59 * | 24 | 0.9999967 / 2.56e-3 | 0.9999947 / 3.27e-3 |
| 64 @ 4000 | 861.0 (64 @ 4032, old test) | 448.1 | 0.52 | 82 | 18 | 0.9999966 / 2.60e-3 | 0.9999942 / 3.41e-3 (64 @ 4032) |
| 256 @ 4000 | 3347.4 | 1256.5 | 0.38 | 303 | 24 | 0.9999966 / 2.61e-3 | 0.9999941 / 3.43e-3 |
| 1024 @ 2000 | 7630 (11-10) | 2558.1 | 0.34 | - | - | 0.9999967 / 2.59e-3 | - |
| 1024 @ 4000 | 13212.5 (13:47) | 4066.0 | 0.31 | 1300 | 32 | 0.9999966 / 2.60e-3 | 0.9999940 / 3.47e-3 (13:47) |
| 256 @ 8000 | 6197.8 | 2218.5 | 0.36 | 587 * | 26 | 0.9999968 / 2.54e-3 | 0.9999924 / 3.90e-3 |
| 64 @ 16384 | 3381.8 (13:47) | 1446.0 | 0.43 | 299 * | 21 | 0.9999967 / 2.58e-3 | 0.9999850 / 5.49e-3 (13:47) |
| 8 @ 30000 | - | 1566.9 | - | - | - | 0.9999967 / 2.56e-3 | - |
| 64 @ 30000 | about 5500 (11-10) | 2543.4 | 0.46 | 542 | 21 | 0.9999967 / 2.56e-3 | - |
| 256 @ 30000 | 21905 (11-10) | 7524.7 | 0.34 | 2152 | 29 | 0.9999967 / 2.56e-3 | 0.99996 / 8.9e-3 (11-10) |
| 2048 @ 0 | old hung (section 7) | 2807.9 | - | - | - | 0.9999987 / 1.60e-3 | - |
| 2048 @ 2048 | - | 5771.5 | - | - | - | 0.9999967 / 2.56e-3 | - |
| 512 @ 4096 | - | 2247.5 | - | - | - | 0.9999966 / 2.62e-3 | - |

- Chunk shapes of the engine (N = 100, row (old)): 16 @ 8 47.0 (51.6); 32 @ 24 46.4 (66.0); 128 @ 56 169.3 (177.8);
  128 @ 184 204.7 (204.7); 512 @ 312 636.2 (1201.8); 32 @ 824 89.4 (166.4); 512 @ 1000 916.0 (2168.0).
- No gate (`HAS_GATE = false`, `config_nogate.toml`; HW 2026-11-12, `--calls 100 --reps 3`, gated in turn in the same session,
  us, no gate (gated)): 8 @ 0 36.5 (47.3); 32 @ 0 34.1 (44.9); 64 @ 0 46.3 (69.5); 128 @ 56 115.2 (171.8); 256 @ 1000 408.5
  (492.7); 512 @ 312 485.4 (635.3); 1024 @ 0 765.1 (1016.8); 1024 @ 1000 1539.3 (1793.3); 2048 @ 0 2290.0 (2778.7). All PASS,
  rel L2 1.50e-3 to 2.57e-3 against the CPU without sigmoid (the bf16 output floor is 1.65e-3 at long keys). 1 @ 0: rel L2 0
  (one key: out = v). Not run: 8 or 4 q heads a kv head and 4 kv heads with no gate; the chain test is skipped (it is gated).
- Where the old program is still faster: 100 @ 0 (9 % in the sweep; 20 % in the run of 14:00 with `--calls 25`: 140.4
  against 117.2), 48 @ 0 (2 %). The cause: 13 token groups give column 0 two rounds a kv head (5 groups), and each round
  pays a `finalize`. L 105 to 128 has two rounds in each column: 128 @ 0 is 6 % faster than the old program.
- The old numbers scatter by about 10 % from run to run (256 @ 1000: 963 to 1096 us). Compare inside one run.
- Other sizes (HW, 14:05, `--calls 25`, row (old)). 4 kv heads (Q_HEADS 16, GROUP 4): 8 @ 0 160.6 (64.1); 64 @ 0 170.5
  (112.1); 100 @ 63 199.4 (185.5); 256 @ 0 327.7 (363.3); 256 @ 1000 720.6 (1683.1); 64 @ 2048 657.7 (892.6).
  General variant (Q_HEADS 8, KV_HEADS 2): 1 @ 0 47.6 (43.4); 16 @ 0 47.8 (45.7); 64 @ 0 45.7 (70.1); 100 @ 63 76.2 (107.0);
  256 @ 1000 376.6 (821.0); 1024 @ 0 627.7 (1688.8); 64 @ 1984 141.3 (390.9); 64 @ 2048 153.0 (404.4). All PASS.
- Numerics. Row: rel L2 1.1e-3 to 2.65e-3, cosine >= 0.9999965 at each key count from 1 to 30464. Old: 2.8e-3 to 5.5e-3,
  cosine down to 0.9999850 at 16448 keys (below the limit 0.99999) and 0.99996 at 30256 keys (11-10).
  The bf16 rounding of the output alone is 1.65e-3. The excess of the row error over that floor is 1.64e-3 to 1.71e-3 from
  1000 to 30000 keys; a CPU model that only rounds P to bf16 gives 1.52e-3 to 1.64e-3 on the same data. So the error is
  the bf16 P (the vector operand of the PV MMAC). It does not grow with the keys: the accumulate path (938 MMAC adds onto
  y at 30000 keys) shows no bias.

### Long context (HW, 2026-11-12 16:44 - 16:46; logs `<work>/r2/attn_final/logs/p1.log`, `p2.log`, `p3.log`)

`make test` run by hand: `build/test_attn_prefill_row.exe --package build/pkg --chain 0 --prefill <list>`, 25 calls a runlist,
4 reps (3 calls and 2 reps for 1024 @ 31744), median; `kv_rows` 32768 for all cases (the V^T scratch 33.5 MB); the CPU
checks 8 to 48 tokens (first, last, block edges, spread). All 16 PASS, no value that is not finite.
us a call (ns per token x key pair), rel L2 2.54e-3 to 2.63e-3, cosine 0.9999966 to 0.9999968 in each case:

| pos + L | L 8 | L 64 | L 256 | L 1024 |
|---:|---:|---:|---:|---:|
| 4096 | 244.8 (7.48) | 401.7 (1.55) | 1193.7 (1.18) | 3355.0 (0.91) |
| 8192 | 470.3 (7.18) | 743.1 (1.42) | 2193.8 (1.06) | 6442.5 (0.82) |
| 16384 | 884.8 (6.75) | 1426.3 (1.36) | 4185.2 (1.01) | 12654.8 (0.78) |
| 32768 | 1705.7 (6.51) | 2782.1 (1.33) | 8152.7 (0.98) | 25376.4 (0.77) |

- A short chunk costs time in proportion to the keys (one pass over all K / V blocks of a column: L 8 doubles with the keys);
  a chunk of 1024 tokens is 0.77 to 0.91 ns a (token x key) pair and falls slowly with the context (the transposer and the
  header round trip are paid once a call).
- `32768 @ 0` (a chunk of 32768 tokens, 32768 keys): 443,598 us, 0.83 ns a pair, rel L2 1.57e-3, cosine 0.9999988, PASS
  (2 calls, 1 rep). `49152 @ 0` (about 1 s): ERT_CMD_STATE_TIMEOUT in the cold call (section 7). The engine sends chunks of
  at most 2048 tokens.
- The older numbers above agree: `64 @ 30000` 2543 us, `256 @ 30000` 7525 us (here 64 @ 32704 2782 us; 256 @ 32512 8153 us).

## 4. What limits the speed now

- `attn_prefill_row` is core bound. Trace of 256 @ 1000 (11-12 14:09, column 0, 584 k cycles a core; the traced call reads
  all blocks in each round): issue 82 %, stream stall 16 % (75 k of 95 k cycles in the transposer leaf), lock stall 1.2 %.
- A key block costs 2734 cycles a core: 1376 for QK + exp + l and 2 x 679 for PV (load y, 4 MMAC steps, store y, for each
  d tile and pass). The MMAC floor is 1024. The leaves are 989 + 2 x 609 of it; the rest is C glue (calls, branches with
  5 empty delay slots, the range check of 45 cycles a pass).
- The gate finalize is the asm leaf `attn_fin_asm` since 2026-11-17: 9 cycles a row of 32 lanes (the v-slot bound),
  8 calls a chunk. The C form was 72.5 cycles a trip of 2 vectors (18.6 k cycles a q block and kv head; 19 % of the
  cycles at 256 @ 1000). The no-gate `finalize_plain` is still C.
- The transposer costs about 1.2 k cycles a V block and column in a rerun call (8 @ 2000 against 8 @ 1000) and 3.0 k in
  the trace build. The 4 cores of a column are coupled by the broadcast. It is 30 % of a call with one round at a long pos.
- Rounds: a column with 4 n + 1 token groups pays a whole round (key blocks + finalize) for one group (100 @ 0).
- Program memory: 160 B free (2026-11-17, with `attn_fin_asm`). Each branch target in C is 32 B aligned (a branch costs
  up to 40 B). The merge leaf does not fit.
- The program is at 18 to 33 % of the floor. The model of the design report assumed 1320 cycles a block, 3 k cycles a q
  block for the finalize, and K / V read one time a launch.
- Old program: core bound (trace of 256 @ 1000, 11-10: issue 93 %). A block of 16 rows x 64 keys costs 2.2 k cycles. Each
  column reads the K / V prefix again for each item: 3.95 GB at 256 @ 30000. One uC writes the BDs of 3 columns.

## 5. Tries that did not work

| try | result | rule to keep |
|---|---|---|
| Old: one pass QK + softmax with a rescale of y at each grown max | 128 @ 300 301 -> 347 us: `grew` was true in 334 of 406 blocks | Take `grew` from the compare mask. Move the reference max only above a slack. |
| Old: volatile loads of the identity rows | PV 1985 cycles a block; 256 @ 1000 985 -> 1100 us | A volatile load costs 2.7 cycles and does not overlap the MMACs. Use a pointer + a volatile 0. |
| Old: a branch in the MMAC loop | the staging load is in its own block: +35 cycles an image | Use a clamped index, no branch. |
| Old: 3 items in flight (`SLOTS` 3) | +12 us at small L, no gain | Keep 1. |
| Old: QK + softmax as one function; inline asm in a function | program memory overflow; backend crash | Split into noinline functions. Asm only as leaf functions. |
| Old: fp32 sums over 468 blocks with no partial sums | rel L2 6.6e-2 (9e-3 with runs of 8 blocks and merges) | Keep the runs and merges in the old kernel. The row kernel does not need them (section 3). |
| Row: `attn_merge` leaf (1560 B) in the 12-core program | program memory over by 1504 B | Load y, accumulate, store y (+218 cycles a block, model). |
| Row: gate sigmoid by the native tanh | the bf16 result loses small sigmoid values | Keep exp2 + Newton reciprocal. |
| Row: zero loop built for size with a run-time stride | 1 @ 0 106.9 -> 152.8 us (about 5 us a block and kv head with no data) | Store-only loop for a half block with no data. Constant strides by a template gave no gain and cost 544 B. |
| Row: a C loop that stores in place before the next load | the rows do not overlap (`finalize` 124 bundles a trip) | Do all loads of a trip first and all stores last. |
| Row: a division by 3 in the kernel | pulls `__divsi3` into the program memory | Send the count in the header. |
| Row: K / V^T resident in the mem tile (design report) | not built: the rounds are core bound | Measure the stream stall first. |
| Probe: softmax epilogue with gaps of 4 / 5 and 3 cycles | the last row was wrong | `vadd.f y, cm` -> `vexp2.bf16`: 6 or 7 cycles. `vexp2.bf16` -> `vst`: 1 or 2 cycles (2 registers in turn). |
| Row (11-12): header words 16..31 of the block | columns 1 and 2 got wrong BD lengths (NaN) | The header goes through the K gather: use `hdr_at()` (words 0..15 of key rows 0 and 1). |
| Row (11-12): rescale by float math on a compact copy of the row biases | 960 B; program memory over by 96 B | Count the rescales in spare lanes of the bias x row; the bias image has the step there (768 B, exact). |
| Row (11-12): `finalize` with walking pointers (a clean inner loop), `-mllvm --aie-postpipeliner-limit=16` | the same code: 67 to 70 cycles a trip; Peano does not pipeline the loop | Only an asm leaf can reach the slot bound (24 a trip). 4 chains a trip need more than the 8 Y registers. |
| Row (11-12): one rescale a pass | a pad core can have l = inf: the loop must end | At most 6 rescales a pass. |
| Row (11-17): `attn_fin_asm` with vexp2.fp32 on the raw input | wrong exp values (test FAIL) | vexp2.fp32 needs the input + 0x445fc010 (as Peano emits); the clamp 64 becomes 0x446fc010. |
| Row (11-17): `attn_fin_asm` with `lda m0` 4 cycles before the `vst` that post-modifies by m0 | NaN at L 1, cosine 0.03 to 0.6: the store used the old m0 (each row one row off) | The address unit reads m0 early: place the lda >= 6 cycles before (`FIN_M0_MARGIN` 2). |
| ATTN2 try 4: x loads as `vldb` (b slot) to free the a slot for y loads during the MMACs | CTRL_HANG of the core. HW bisect: x in the a slot runs; x in the b slot hangs with or without y loads and stores | Never `vldb` next to `vmovb ss[p1]` stream reads. So no load slot is free during the staged MMAC steps. |
| ATTN2 try 4: merge tail y = acc + y_old (`vlda y`, `vadd.f y, cm half, y`, `vst y`) after the MMACs | PM over by about 322 B (+642 B for the leaf) | Load y into the accumulators before the MMACs (free a slots), store after. |
| Row (11-12): the first cold call timed with `--calls 1` | 111 to 165 us for 8 @ 0 to 64 @ 0 | Time with reruns; compare runs with the same `--calls`. |

## 6. Open items

1. The old program (moved to `../deprecated/attn_prefill/`) was faster for (a) L 97 to about 104 near pos 0 (100 @ 0: 9 to
   20 % faster), (b) 4 kv heads with L <= 64 (8 @ 0: 64 against 161 us; 64 @ 0: 112 against 171 us). Each other measured
   shape is faster or within 2 % on the row program. The engine of this model (2 kv heads; chunks 8, 16, 32, 128, 512,
   2048) does not need it. Item 3 below (plan by rounds) and item 2 (asm `finalize`) would remove (a) and (b) in the row program.
11. Calls of more than about 0.7 s (L about 37,000 at pos 0) fail: the uC waits for the out of a whole kv head (section 7). A
   token for each piece of the out (a ring of out BDs, as `vision_attn_row::sequence` does since 2026-11-12) would move the
   limit to the time of one launch (about 1.1 to 1.6 s). The engine never sends a chunk above 2048 tokens. Not built.
2. DONE 2026-11-17: the gate finalize is the asm leaf `attn_fin_asm` (section 2). Next: the no-gate `finalize_plain` as
   asm (one reciprocal a row, then products; PM: 160 B free, so it must replace the C form in place).
3. Plan by rounds, not by token groups (model, not built): with 2 kv heads and 13 to 16 groups, columns 0 and 1 run kv
   head 0 and 1 on the groups 0..11 (3 rounds), column 2 runs both heads on the last groups (1 round each): the longest
   column has T + 3 (R + F) = 82 k cycles in place of 2 T + 4 (R + F) = 113 k at pos 0 (100 @ 0 about 112 us). It needs a
   first group and a head count for each column in the header (3 words are free). The same idea for 4 kv heads: column c
   runs the heads h with h mod 3 = c (8 @ 0 about 90 us; the old program has 64).
4. Range check every 4 passes and at the end of a round: about 1 % at long L (model). Core function not built for size
   (PM): about 2 % (model).
5. PM: `attn_mm2` (1292 B) can go if `attn_mm` runs 2 steps; `zero_after` (704 B) and `transpose` (992 B) have many
   32 B aligned branch targets.
6. Key block of 2734 cycles: the merge leaf saves about 218 cycles (model). The stage-0 prologue of `attn_mm` is 64
   cycles a call, 5 calls a block.
7. A V^T cache written by `qk_norm_rope` removes the transposer: 4 to 30 % (model). It is an engine and API change (the
   cache layout in DDR). The scratch buffer of an app for each pos has the size of the V cache: the engine can keep it
   from call to call, and the op can transpose only the new blocks (not built; needs a rule that the engine does not
   change the scratch).
8. K / V shared by the 3 columns (design report A9) for L <= 64 at a long pos: not built.
9. General sizes: HEAD_DIM other than 256 was never built. KV_HEADS 1 and 3 and 16 q heads a kv head were not run.
10. Root cause of `HWSCH_FAILURE` in the old program (section 7). It goes away with the old program.

## 7. Known faults and limits

- LIMITS OF L AND pos + L (2026-11-12; no key or constant limits them: `ROW_MAX_KEYS` is gone). The program runs each pos + L up to
  `kv_rows` of the app. What stops a big call (measured: L 32768 at pos 0, 444 ms, ran; L 49152 at pos 0, about 1 s, failed with
  `ERT_CMD_STATE_TIMEOUT`, `UC_CRITICAL_ERROR`, the uCs 0 and 2 in `wait_tcts` of the last waits; the NPU answered normally
  afterwards):
  1. The time of one launch: about 1.1 to 1.6 s (measured on `vision_attn_row`: 1.06 s ran, 1.65 s failed; the same for
     every op).
  2. The wait of a uC: the firmware stops a uC that waits more than about 0.36 to 0.4 s for one token (measured on
     `vision_attn_row`: a call of 358 ms with one wait at its end ran, 384 ms did not). This sequence waits for the out of a
     whole kv head (half of a long call): a call of more than about 0.7 s fails, i.e. L above about 37,000 at pos 0 (or a
     long pos with a big L). Fix: tokens for pieces of the out (section 6 item 11). Not built.
  3. BD fields that depend on L or kv_rows (checked in `host/attn_prefill_seq.hpp` and `shimbd.hpp`): the repeat count of the K
     BD of a class of rounds (12 bit: `class_rounds(L)` = L / 576 at most 4096: L 2.36 million); the base offsets of the K / V
     cache (head 1 at `kv_rows` 512 B: 32-bit: kv_rows 8.4 million); the BD lengths (32-bit words: the q of a column and
     a kv head is n x 8 x 1024 words with n = L / 24: L 12 million); the strides (22-bit: `group_stride x TOKENS x row words` = 49152 words and the gate
     stride x 24 words: no L). All are far behind limits 1 and 2.
  4. Memory: q, gate and out are L x 8 KiB, L x `gate_stride` x 2 B and L x 8 KiB; K / V cache 2 x kv_rows x 512 B each; the
     scratch 2 x kv_rows x 512 B. At L 49152 and gate_stride 9216: 0.4 + 0.9 + 0.4 GB.
- OLD PROGRAM (moved to `../deprecated/attn_prefill/`). `HWSCH_FAILURE` of the OLD program. Signs: `ERT_CMD_STATE_TIMEOUT`, no uC report, after about 2.5 s, in a cold
  kernel (`k<n>_cold_attn_prefill_attn_prefill`). Rate (11-10): 64 @ 26000 1 hang in 1 run; 64 @ 28500 1 in 9;
  64 @ 30000 1 in 6; 256 @ 30000 3 of 4 when the app runs two times in one process. NEW (11-12, A/B runs of the row test,
  the old program in turn with the row program in one process): 1024 @ 4000 at 14:06 (it ran at 13:47) and 2048 @ 0 at
  14:10. The NPU answered normally after each. The baseline package hangs the same way. Suspect (not proven): a core
  writes shim BD words, and the long K / V BD is pushed again for each item.
- NO GATE, LONG CALLS (2026-11-19, open). `config_nogate.toml`, `make test`: 3 of 5 runs stopped with `ERT_CMD_STATE_TIMEOUT`
  in the runlist of 3 calls of 16384 @ 0 (106 ms a call, cold kernel) or 16384 @ 16384 (283 ms, rerun kernel); every case before
  passed. `--prefill 16384@0,16384@16384 --calls 3 --reps 2`, 9 runs each in turn: the header of before the 11-19 edit 2 of 9,
  the new header 2 of 9, the gated package 0 of 9. So it is in the no-gate program, not the header. Not understood; the calls
  are below the limits above (one call 0.28 s). No engine uses the no-gate config today. Short calls (L <= 4097) passed in all runs.
- The row program: no hang in the runs of 11-11 (about 150 process starts) and 11-12 (about 60 process starts, 20 cold
  starts in a row at 14:07, `make test` x 5 on the final code: 14:04, 14:09 x 2, 14:17, 14:19). Final code of 2026-11-12
  17:03 - 17:14 (after the move of the old program): `make test` x 3 (24 PASS each: 23 cases and the chain), 20 cold starts of
  `test_attn_prefill_row.exe` (8 @ 0, 256 @ 1000, 64 @ 4032), `make trace` rc 0 (the traced call passes its CPU check),
  `make dataflow` rc 0; no hang. It uses the same uC copy (READ_32 / WRITE_32_D) for the BD lengths, one time a kv head, and a
  K BD of up to 15 MB (64 @ 30000) for a round.
- Row numerics: rel L2 is above 1e-3 (bf16 P is the vector operand of the PV MMAC; section 3). The cosine limit is met.
- Softmax range of the row program. The reference score of a row is the largest score of its first key block. A row
  whose sum l is above 2^24 after a pass is scaled down by 2^-23.08, at most 6 times a pass. So a score can jump by
  about 95 (log2 units; 66 in natural units) inside one pass of 128 keys, and the total growth over the context can be
  23 or 15 rescales (8 or 4 q heads a kv head): 530 or 346 log2 units. More gives a wrong scale (not checked on the
  device). Tested: 173 log2 units (`--adv`).
- Sizes. HEAD_DIM 256 only. Old program: KV_HEADS 1 to 4. Row program: KV_HEADS 1 to 4 with 4, 8 or 16 q heads a kv
  head; the design stops with a message for other sizes. Ran on HW: 16 / 2 (tuned), 8 / 2, 16 / 4.
- Buffers. q, gate (HAS_GATE only) and out have rows rounded up to 8 tokens. Old: pos + L8 + 126 <= kv_rows. Row: kv_rows >= 64 x
  `key_blocks(pos, L)` (a multiple of 256 keys); rows after pos + L can hold any value. pos is not checked on the device.
  The scratch buffer of an app holds the V^T of each kv head for the capacity of the app (`scratch_elems`): 31 MB for
  30464 rows. The 3 columns write the same V^T to the same words.
- A pad core (a round with less than 4 token groups) reads q and gate from the dump area of the scratch buffer and
  writes its output there. The values can be NaN or inf: the kernel must not loop on them.
- Old program: no `rerun` (a BD chain runs one time). A call has about 13 us of reset and load in it.
- Timing. us a call = runlist time / calls, and the first call of a runlist is cold.
- Test. `make test` also builds `qk_norm_rope` (`TEST_OPS`, for the chain test, default config only). It needs no `attn` since 2026-11-12.
  aiebu prints `Apply_offset_57 has arg index 7 > 6` for the row program (7 buffers); the output is right.
- Trace. The aiecc sequence sends a token for each shim S2MM BD: the trace sequence must wait for each. The trace call of
  the row program reads all blocks in each round (static BD lengths; the header says one class). Nobody takes the
  header lock in the trace build (one call).
- Build. The makefiles link each `kernel/asm/*.s` into each kernel. The row leaves are in `kernel/asm_row/` and the row
  kernel includes them, because the old kernel has no room for them.

## 8. Engine change list

State of 2026-11-12 16:15: the engine calls only `attn_prefill_row::` with the form of item 1 (one app a chunk length). What the
move of the old program and the removal of `ROW_MAX_KEYS` need, for the agent that applies the list (file names from
`FLM_DLL/detail/aie_next/qwen3_6_moe_npu/`):

A. `config/attn_prefill.toml`: REMOVE the key `ROW_MAX_KEYS` and its comment. The design stops with an error for a key that
   is not in its schema, so `make copy` fails until it is done. The file then has `HEAD_DIM`, `Q_HEADS`, `KV_HEADS`.
B. `pkg/attn_prefill/` (made by `make copy`): it has the program `attn_prefill_row` only. The files of the old program
   (`pkg/attn_prefill/attn_prefill/`, `include/attn_prefill_params.hpp`) are not made any more. The engine includes
   `attn_prefill_seq.hpp` (it keeps `namespace attn_prefill_row` and the same names) and uses only `attn_prefill_row::`:
   no source change. Delete the old files of `pkg/attn_prefill/` if `make copy` does not.
C. The op `attn` is gone too (`../deprecated/attn/`): it is not a part of this change, but if the engine's `Makefile` or
   `config/` names `attn` or `attn.toml`, remove them (the engine runs `attn_fused`).
D. No limit on L or pos + L in the op. Chunks of 2048 tokens or less are far below the time limits of section 7; a chunk above
   about 37,000 tokens would time out.
E. (2026-11-12, `HAS_GATE`; DONE the same day: the key is in the engine's `config/attn_prefill.toml`, and the design makes its
   params header from that file) `config/attn_prefill.toml`: ADD `HAS_GATE = true` (Qwen3.6 has the gate). The design stops with
   "missing keys ['HAS_GATE']" without it, so `make copy` fails until it is done. With `true` nothing else changes: the kernel
   object and the app are the same as before. (Another model without a gate: `HAS_GATE = false`; then `metadata` has no
   `gate_stride` and no `gate` argument, and the call has the buffers hdr, q, k, v, scratch, out.)

1. One app for each chunk length L (no app for each key block count):
   `attn_prefill_row::metadata(L, kv_rows, gate_stride, hdr, q, gate, k, v, scratch, out)`, `rerun = true`. It serves
   each pos with pos + L <= kv_rows. (The form `metadata(L, blocks, kv_rows, ..)` that the engine has today still
   works: such an app serves each call with `key_blocks(pos, L) <= blocks`. HW, 14:18, `--blocks-api 1`: 7 shapes PASS.)
   The engine must be built again with the new `attn_prefill_seq.hpp` and the new package together: the header words
   changed, and a sequence of 11-11 on the new kernel does not run (the kernel reads no kv head count).
2. Before each call: `pack_header(hdr, pos, L, key_blocks(pos, L))` and a sync of the header buffer (`HDR_WORDS` int32;
   the words in use are 0..15 and `ROW_WORDS`..`ROW_WORDS + 15`). As today.
3. Scratch buffer: `scratch_elems(kv_rows / BLK)` bf16 for the app of item 1 (the size of the V cache + 3 blocks). The op
   writes V^T there. The engine does not read or init it. One buffer serves all layers.
4. Program choice: `attn_prefill_row` for each chunk (8, 16, 32, 128, 512, 2048) at each pos (done in the engine: no
   `kRowMinLength`, `kRowMinKeys`, `ROW_MAX_KEYS`). There is no other program now.
5. The K / V caches need `kv_rows >= 64 x key_blocks(pos, L)`: the op reads whole groups of 256 rows. q, gate, out: as
   the old program (rows rounded up to 8 tokens).
6. No fallback for the softmax range and none for long context. The old program moved to `deprecated/` (2026-11-12): the
   test of the op, the chain test and the trace host use the row program only.

## 9. How to build, test, trace; where the detail is

- `make -C attn_prefill package | test | trace | dataflow`. `make test` runs `test_attn_prefill_row` (the default list of
  23 cases and the chain `qk_norm_rope -> attn_prefill_row`).
- Options of the row test: `--prefill L@pos[a],..` (suffix `a`: adversarial scores), `--calls`, `--reps`, `--adv N`,
  `--adv-top S`, `--rows`, `--stress N`, `--blocks-api 1` (apps made with a block count: the form of 2026-11-11),
  `--chain L` (default 64; 0: no chain). The long-context table of section 3 is
  `build/test_attn_prefill_row.exe --package build/pkg --chain 0 --prefill 8@4088,64@4032,...` (under `flock /tmp/iron_npu.lock`).
- `make trace` (program `attn_prefill_row`, the only one): 256 @ 1000, column 0, into `build/trace/attn_prefill_row/`.
- `config.toml`: `HEAD_DIM`, `Q_HEADS`, `KV_HEADS`, `HAS_GATE` (no key for L or pos). `HAS_GATE = false`: no
  `sigmoid(gate)` on the output (`config_nogate.toml`; section 2, 11-12). Build and test it with
  `make test CONFIG=$PWD/attn_prefill/config_nogate.toml OP_BLD=<folder>`; its trace needs
  `make trace CONFIG=<abs>/config_nogate.toml TRACE_TOML=<abs>/trace_nogate.toml OP_BLD=<folder>` (5 buffers). Tuned: 256 / 16 / 2. General: 256 / 8 / 2 and
  256 / 16 / 4 (ran on HW). Another config: `make package host CONFIG=<file> OP_BLD=<folder>`.
  Not supported: HEAD_DIM other than 256, KV_HEADS above 4.
- Program memory check before a long build: compile `kernel/attn_prefill_row.cc` alone and add the `.text` sections
  (`<work>/r2/attn_long/pmcheck.sh` is an example).
- Detail: [README.md](README.md) (dataflow, leaf table, floorplan; the old program: git history, `../deprecated/attn_prefill/`),
  `bench_row/` (one-core bench and the verified leaf file), `../redesign/attention/REPORT.md` section 2 (floors, candidates) and section 6 (the hang),
  `../redesign/single_pdi/REPORT.md` (task mode), `../redesign/notes_archive_2026-11-12/attn_prefill_NOTES.md` (the full
  old log).
- Lineage: the math of the old kernel (was in `../deprecated/attn_prefill/kernel/attn_core.hpp`) is a copy of
  `attn/kernel/attn_core.hpp` (2026-11-10; the op `attn` went to `../deprecated/attn/`, now removed). The row leaves came from the
  probes of the design report. `vision_attn_row` uses a copy of the verified leaf file.
