# npu_utils — building a control program in software

A header-only library for driving an aie_next design from C++:
register the array images aiecc built, write a runtime sequence over them,
run it. It needs XRT and nothing else — no MLIR, no assembler.
`docs/npu_utils_api.html` documents every call; `docs/load_pdi.html` explains
reconfiguring the array.

```cpp
xrt::device device(0);
npu_device_manager devices(&device);

const uint32_t vadd = devices.register_asm("vadd.asm");
const uint32_t vmul = devices.register_asm("vmul.asm");

npu_context ctx = devices.create_context();
npu_sequence &seq = ctx.sequence();
seq.load_pdi(vadd);                      // stage 1 runs on @vadd
seq.npu_dma_memcpy_nd(a);  seq.npu_dma_wait(a);
seq.load_pdi(vmul);                      // stage 2 runs on @vmul
seq.npu_dma_memcpy_nd(b);  seq.npu_dma_wait(b);

ctx.run(bo_a, bo_b);                     // buffer<T>s from create_bo_buffer
```

The sequence reads like the IRON `runtime_sequence` it replaces.

## Two objects

| | holds | when it is made |
|---|---|---|
| `npu_device_manager` | the device (borrowed), the registered images, their encoded pages | once per process |
| `npu_context` | the sequences, one ELF, one `hw_context` | once per control program |

`run` dispatches and waits; `safe_run` also syncs every buffer to the device
before and back after.
`create_run` binds the buffers and returns an `xrt::run` that has not
started, to `start()`/`wait()` later or add to an `xrt::runlist`.
With no buffers it binds nothing; `set_arg(i, buf.bo())` before `start()`.
For repeat dispatches, make the run once and only `start()`/`wait()` it:
a new `xrt::run` per dispatch costs 25-85 us.

## Several sequences, one context

A context may hold several named sequences:

```cpp
npu_context ctx = devices.create_context();
ew::expr(ctx.sequence("small"), vadd, vmul, 256);
ew::expr(ctx.sequence("large"), vadd, vmul, 4096);

ctx.run("small", bos...);
ctx.run("large", bos...);   // no rebuild, no reload
```

Each becomes its own entry point in one ELF, so **one `hw_context` serves all
of them** and switching shape is a kernel lookup. XRT binds a context to
exactly one control ELF — `add_config` with a second one fails with *"kernel
already exists"*, and dropping the kernel first does not help — so declaring
the sequences up front is what buys a host a context it never rebuilds.
Measured: four entry points cycled over 20 dispatches, ten runs on hardware,
zero new contexts, every run correct.

The ELF is written on the first `run` (or by `compile()`). After that the
context is fixed: adding a sequence, or changing one, throws.

## No assembler

The ELF is written here, not by aiebu. `cert_encode.hpp` turns CERT assembly
into the 8 KB pages an ELF is made of, `elf_write.hpp` puts them in a
container, and `CERT_ELF_FORMAT.md` is the layout both implement.

Images are most of an ELF and never change, and an image's pages are the same
wherever they land apart from the page id in their header. So each image is
encoded once per process and its pages are copied after that. Measured per
ELF: **0.51 ms against the assembler's 4.68 ms**, and aiebu took 26 ms once an
image spanned four pages.

`make elfcheck` in `vadd_vmul_bf16` builds the same program both ways and
diffs them. Every section matches, bar `.dump` — aiebu's debug trace, which
only `aiebu-dump` reads — and the three that shift because it is missing.
That check (`npu_elf.hpp`) is the only thing in the tree that links the
assembler.

## Order across columns: the column scheduler

One uC runs the sequence and a `WAIT_TCTS` blocks it, so written column by
column the columns would run one after another. `emit_pages` interleaves
them (flm-aie-next `seq_order_bf16`: 5.6 ms -> 2.1 ms on three columns). No
command is added or dropped; only the order across columns changes:

1. Within a column, call order. A command bound to the next goes with it.
2. Across columns only these order commands: a `load_pdi`; `fence(cols)`;
   a raw register command (`npu_write32`, `npu_maskwrite`,
   `npu_read32`, `npu_write32_reg`) or a `force_one_page` group, which fences every column and runs alone;
   `npu_dma_done(t)` / `npu_dma_assume_done(t)`, after which t's column
   waits for the columns whose waits were written since t's push; a DDR hazard (overlapping bytes of the same argument, after `bind_args`, either
   transfer writing), which waits for the other column so far.
3. A wait stays after every push written between its transfer's push and
   itself, on any column (y pushed, then the x that feeds it, then y waited).
4. Every ready push goes before any wait; the wait chosen is the one whose
   transfer went out first.

`fence()` what it cannot see: arguments aliasing one buffer, a transfer that
needs another column's push written before its own. A design whose streams
are paced by when the shims are armed rather than by locks needs
`set_column_reorder(false)`, which emits call order exactly (byte for byte
the old output): qwen3.6's `layer_block` (a core stream straight into a shim
S2MM, a broadcast y) failed about half of `bench check --L 16` reordered.
The engine reorders only the batched MoE's job sequences (`moe_gu*`,
`moe_dn*`: different expert jobs per column); every other sequence calls
`set_column_reorder(false)`. Reordering the prefill stages too gave 2 of 26
failures at `check --L 40`; none in 26 without.


## What is fixed once the ELF is built

CERT has no data-dependent branch: across all 51 opcodes, control flow is
jobs, pages, barriers and the preemption flag. So everything a sequence spells
out is an immediate — which images load and in what order, every register
address, every wait, the BD lengths and strides — and changing any of it is
another ELF, and so another context. Only the buffer addresses vary per
dispatch: `APPLY_OFFSET_57` adds each kernel argument's address into its BD.

## The split

| | what it is | changes per dispatch |
|---|---|---|
| array configuration | routing, DMA setup, locks, and the core ELF — a **PDI** | no |
| runtime sequence | a few instructions per buffer: stamp a pointer into a shim BD, push it, wait for the token | yes |

Only the second is generated here. The first comes from the compiled build
and is carried into the ELF unchanged. It is the division aie2p makes between
an xclbin and a transaction blob, reached on a part that has neither.

## An image is a file

One `.asm` per `aie.device`, and nothing ties it to the ELF it was built
alongside. Images from separate aiecc runs compose into one control program —
checked on hardware, with `vadd.asm` from one project's build and `vmul.asm`
from another's driving a three-stage expression correctly. An image that is
never loaded is not carried, so registering many costs nothing.

For an image to exist at all, the IRON design must wrap its device in a `@main`
holding an `aiex.configure`. Without it aiecc emits configuration and sequence
in one file and there is no PDI.

`PdiRegistry` derives each image's section label from its file name:
lowercased (aiebu lowercases labels and then fails to resolve the reference
it just changed — `Label imganot present in label list`), non-alphanumerics
replaced, and collisions suffixed, so two `vadd.asm` from different
directories stay two images.

## Making a transfer

Three steps: where it runs, which buffer, how it walks the buffer.

```cpp
ShimTransfer x{.column = 0, .channel = 1, .direction = MM2S, .bd_id = 3};
x.assign_buffer(/*arg=*/0, /*offset=*/row0 * 8192, {L, 8192}, /*bits=*/16)
 .make_dim("r (s c) -> r c, s = 4");
```

The first is a designated initializer: column, channel, direction, BD, and
optionally `issue_token`, `packet_id` and `enqueue` (false: written, not
pushed).  `assign_buffer` takes the kernel argument (or an `ArgBinding`), the
offset and shape of the view, in elements of `bits`.  `make_dim` reads an
einops-style pattern:

- the left splits each dim of the view into axes, row-major; one size per dim
  may be left to infer; sizes that multiply to less than the dim take its start
- the right lists up to 4 dims, outermost first; `(a b)` merges axes that
  follow each other in memory; `1` pads
- an axis only on the right repeats (stride 0); one only on the left is taken
  at index 0, so the offset picks it
- sizes come after the pattern (`, m = 256`) or as `{{"m", 256}}`

The result is in 32-bit words, so the innermost dim must be a run of whole
words.  `{1024, 1024}` with `"(p m) (q n) -> p q m n, m = 256, n = 256"` gives
sizes `{4, 4, 256, 256}`, strides `{262144, 256, 1024, 1}`.  What no view
describes -- windows that overlap -- takes the backward-compatible form,
`make_dim({sizes}, {strides}, offset)`: the BD's fields as given, the offset
added to `assign_buffer`'s.

## Files

| file | role |
|---|---|
| `array_addresses.hpp` | the aie_next address map: tiles, shim BDs, DMA control/queue registers, TCT actors, switch master ports, locks |
| `shim_transfer.hpp` | `ShimTransfer`: where a transfer runs, `assign_buffer`, `make_dim`; `ArgBinding` |
| `shim_bd.hpp` | a `ShimTransfer` → the 9 words a shim BD is |
| `cert_asm.hpp` | CERT assembly as text, at the compiler's exact column layout |
| `instr_utils/npu_cmd.hpp` | the `npu_cmd` base class |
| `instr_utils/npu_cmd_*.hpp` | one file per primitive: `write`, `maskwrite`, `write_dma`, `ddr`, `wait`, `read` |
| `npu_sequence.hpp` | `npu_sequence` — `load_pdi`, `load_pdi_chain`, `npu_dma_memcpy_nd`, `npu_dma_wait`, `npu_write32`, `npu_maskwrite`, `npu_read32` / `npu_write32_reg`, `force_one_page_begin` / `_end` |
| `array_reset.hpp` | the hand-over between images: `dma_channel_reset`, `reset_all_dmas`, `set_lock`, `reset_routes` |
| `pdi_images.hpp` | `PdiRegistry`, and `build_pdi_program` — a sequence → its CERT asm |
| `cert_encode.hpp` | CERT assembly → 8 KB pages; one parser for our sequences and aiecc's images |
| `elf_write.hpp` | pages → ELF bytes: sections, program headers, symbols, relocations, notes |
| `md5.hpp` | the digest in `.note.xrt.UID`, which is how XRT tells one ELF from another |
| `npu_elf_build.hpp` | `build_elf` — sequences and images in, ELF bytes out, no device |
| `asm_artifact.hpp` | a named blob of assembly, and `read_file` / `write_file` |
| `npu_device.hpp` | `npu_device_manager` — the device, `register_asm`, `create_context` |
| `npu_context.hpp` | `npu_context` — the sequences, the ELF, the hardware context, `run` |
| `npu_elf.hpp` | the aiebu path, kept only for `elf_check` |
| `CERT_ELF_FORMAT.md` | the page and container layout, decoded from aiebu's own output |
| `docs/cert_registers.html` | the uC's registers: which a sequence may use, and the hardware evidence |

The five primitives, and what each becomes:

| class | IRON op | CERT |
|---|---|---|
| `npu_write_cmd` | `npu.write32` | `WRITE_32` |
| `npu_maskwrite_cmd` | `npu.maskwrite32` | `MASK_WRITE_32` |
| `npu_dma_block_cmd` | `npu.blockwrite` | `uC_DMA_WRITE_DES_SYNC` |
| `npu_ddr_cmd` | `npu.address_patch` | `APPLY_OFFSET_57` |
| `npu_wait_cmd` | `npu.sync` | `WAIT_TCTS` |
| `npu_read_cmd` | — | `READ_32` (array register to uC register) |
| `npu_write_reg_cmd` | — | `WRITE_32_D` (uC register to array register) |

One `npu_dma_memcpy_nd` is four of them: patch the BD template's address,
push the template into the shim, name the controller its token goes to (a
masked write), and push the BD onto the channel's queue. A caller names the
channel; the sequence resolves it to registers through `array_addresses.hpp`.

## Handing the array over between images

A `load_pdi` does not undo the image before it. It resets the DMA channels of
a core tile it loads an ELF into, but never a mem tile's, and it only ever
enables switch routes. So a mem tile BD still looping on its lock keeps its
channel and the next image's BD queues behind it forever, and an image that
declares fewer routes than the last runs on a switch that is partly someone
else's. `array_reset.hpp` is what a sequence writes between stages to stop
those channels and take those routes down. `docs/load_pdi.html` has the
evidence.

## What the library has to get right

- **`load_pdi` starts a new job.** The firmware runs one per page, so the
  sequence emits a page per load and a page per group of transfers between
  loads.
- **A group longer than a page is split, not refused.** A page is 8 KB and
  `reset_routes` over all 18 tiles is 768 register writes, so `emit_pages`
  cuts the run into as many pages as it needs. Every command reports its
  encoded size (`npu_cmd::cert_bytes`, off the ISA's `op_size` table), so the
  cut is exact. It is made *inside* a pass, so the instructions keep the order
  one page would have given them. Measured on hardware at 12 cores: two
  command pages per stage, 8/8 dispatches correct, and the extra page costs
  nothing visible.
- **A uC register lasts one job, and a page is one job.** `npu_read32` and
  `npu_write32_reg` work only inside `force_one_page_begin()` /
  `force_one_page_end()`, whose commands the pager keeps on one page; a write
  must use a register a read loaded earlier in the same group. A group may not
  hold a `load_pdi`, must fit one page, and must be closed before the ELF is
  built. Only r0..r7: `READ_32` into r8..r23 asserts the firmware. A job's
  r0..r7 are not cleared when it starts: it sees what the same job left on
  the previous dispatch of that context. Measured on hardware; see `docs/cert_registers.html`.
- **The firmware skips a LOAD_PDI whose id equals the last one it executed.**
  Whatever image the id names, and across dispatches: the memory outlives a
  dispatch (a fresh context's first load has always run). A skipped load writes nothing — no lock
  init, no queue push, no core reload — which is harmless when the array still
  holds that configuration and fatal when a hand-over has stopped it since. So
  a sequence with a single `load_pdi` must not reset channels after it: every
  dispatch after the first skips that load, and nothing re-arms what the reset
  stopped. With two or more loads the dispatch ends on a different id from the
  one it starts on and every load runs. Measured by reading the locks back;
  see `docs/load_pdi.html`.
- **`load_pdi(img, /*force=*/true)` makes a single load run every dispatch.**
  The sequence then ends with a `LOAD_PDI` of a built-in empty image, so the
  next dispatch does not start on the id this one ended on -- the guard
  mlir-aie's `aie-expand-load-pdi` appends for the same reason. Use it when a
  one-load sequence resets channels or routes after its load. Leave it off for
  one app run again and again with nothing torn down: the skip is then free
  and correct. With two or more loads it changes nothing.
- **A load_pdi that runs re-arms the mem tile channels.** It writes the mem
  tile's lock inits, then pushes every channel it configures — visible in any
  image as `WRITE_32 0x00110000, 1` and `WRITE_32 0x00109e04, 0` — so a
  stopped channel comes back armed with its credits whole. Nothing needs
  writing after it. Topping the credits up anyway is not harmless: a running
  S2MM holds its current credit and takes one more ahead, so a
  `set_lock(free, 1)` after the load is a second credit for a one-slot buffer.
- **`load_pdi_chain(img, chain)` loads once for a run of dispatches.** Every
  sequence of chain `chain` loads `img` under one LOAD_PDI id
  (`kChainIdBase + chain`), across entry points, so back-to-back dispatches
  of the chain skip every load after the first and run on the array as the
  previous one left it: they must not hand over. A last dispatch of the same
  chain with `force` hands over and ends on another id. The aie_next engine's
  batched MoE runs each job stage this way (a dequant_mm image load is
  ~0.3 ms; 20-30 job dispatches a layer).
- **Every LOAD_PDI needs its own section.** aiebu enforces it (`load_pdi
  location '@vadd' is not unique in column 0`), and including one file under
  two labels fails too (`duplicate asm file name`). So loading an image twice
  carries it twice, under a second label and file name, and the id a LOAD_PDI
  emits is the section's position — not the image id the caller wrote.
  `build_elf` numbers them on across entry points rather than restarting at 1
  per entry, because of the skip above: two entries that both began at 1 would
  each drop the other's first image.
- **Chain and data labels count across the whole program.** Two stages both
  numbering `blockwrite_data_` from zero would share symbols, and the second
  would move the first one's buffer — a wrong answer, not a build error.
- **A bd_id may repeat across a load, not within a stage.** Two transfers in
  flight on one shim sharing a BD overwrite each other's descriptor; two
  separated by a `load_pdi` do not. Reusing bd 0 in every stage is what the
  compiler does.
- **Job ids are page-unique labels, not an order.** `AIETargetUcCert.cpp` says
  so outright: the uC runs pages as written. The compiler's numbering is
  reproduced only so a generated program compares cleanly against aiecc's.
- **Commands run in call order within a column**, as in an IRON runtime
  sequence; across columns the column scheduler interleaves them (see
  `npu_sequence.hpp`'s header for the rules). Queue every transfer before
  waiting on any so they overlap, and put anything that must follow a
  transfer -- a hand-over, a BD slot reused -- after its wait. An earlier
  version grouped each page into descriptors, then starts, then waits; that
  hoisted BD writes above the waits that protected them, and
  `Gemm_bf16_2col`'s ping-pong BDs overwrote each other.

## How the hardware constants are kept honest

Not by reasoning about them. `RUNTIME_SEQ=1` asks aiecc to compile the runtime
sequence as well as the image, so its instructions can be compared with the
ones this library generates for the same transfers:

```bash
make RUNTIME_SEQ=1
grep -E 'APPLY_OFFSET_57|uC_DMA|MASK_WRITE|WRITE_32|WAIT_TCTS' \
     build/<cfg>-seq/elf/aiecc.prj/full_elf_cert.mlir.asm
```

Those have matched aiecc exactly — the shim BD layout, the DMA register map,
the TCT actor numbering and the uC-DMA chain labelling are all held to the
compiler's own output rather than to a reading of a datasheet.

Re-running the comparison needs the generated asm without dispatching:
`vadd_vmul_bf16/tools/gen_elf.cpp --out-asm`, or `NPU_DUMP_ASM=<prefix>` on
any host. `vadd_vmul_bf16` generates a three-stage expression while aiecc
compiles a two-stage chain, so its diff is not expected to be empty;
`vadd_bf16` is where the two programs match.

**Run it.** A byte comparison proves the encoding; only hardware proves the
design works.

## Limitations

- **aie_next only.** `LOAD_PDI` is a CERT instruction. aie2p selects a
  configuration by loading a different xclbin, which is a host action rather
  than a control-program one.
- **No generated array configuration**, by design. A PDI is routing, locks,
  DMA setup and every core's program memory; generating one would mean
  reimplementing the compiler. A sequence moves data through shim BDs, and
  between images it can only stop what a PDI left behind (`array_reset.hpp`).
- **One microcontroller.** A design that routes each column's tokens to its
  own uC cannot be driven: the firmware wants every uC to issue the same
  LOAD_PDIs, and when they all do, two uCs reconfigure the array at once and
  it faults. Multi-column designs route every token to the first column's uC
  (IRON's `--single-cert`).
- **A new context per control program.** A different sequence means a
  different ELF and a new `xrt::hw_context`. Declare every shape a host needs
  as a named sequence of one context, and it pays that once.
