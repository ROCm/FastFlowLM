<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# npu_utils (aie4)

The program model of the aie4 NPU, header only (C++20, XRT): create apps,
add them to runlists, build once. Users see only `npu_utils::`; the launch
library (`aie4-launchlib/launchlib` at the repository root) under it is an implementation detail.

| Header | What |
|---|---|
| `npu_utils.hpp` | `npu_app_manager` (`create_app`, `create_dynamic_app`, `runlist`, `dynamic_list`, `build`), `npu_app`, `npu_runlist`, `npu_dynamic_list` |
| `npu_sequence.hpp` | what a kernel's sequence writes: `npu_sequence` (aiex.py names: `npu_dma_memcpy_nd`, `npu_dma_wait`, `npu_rtp_write`, locks, `npu_uc_bundle`, `npu_addr_to_addr`, `rtp_write_bd_address`), `shim_channel`, `dma_dir`, `buffer_arg`, `dma_memcpy`, the uC ops; `npu_metadata` (the base of every op's metadata class), `metadata_cast`, `empty_metadata` |
| `bind.hpp` | `Bind`: a tensor as (buffer of the call, byte offset); `shim_copy`, `shim_linear` |
| `arena.hpp` | one BO cut into named 4 KiB-aligned parts (`arena::bind`) |

Every op has its own metadata class: its shapes and buffers, the array program
it runs on, and its kernel's `seq_gen(npu_sequence &seq, void *meta)`, which
writes the runtime sequence from the metadata (`meta` is the object itself).
An app is one metadata object; the manager keeps it until `build()` runs
`seq_gen`.

```cpp
// in the op's header (rms_add/host/rms_add_seq.hpp, shipped in its package as include/rms_add_seq.hpp)
struct metadata : npu_utils::npu_metadata {
  metadata(int L, Bind x, Bind r, Bind w, Bind out)
      : npu_metadata("rms_add/rms_add", seq_gen), L(L), x(x), r(r), w(w), out(out) {}
  int L; Bind x, r, w, out;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &self = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, self.L, self.x, self.r, self.w, self.out);
  }
};

// on the host
npu_utils::npu_app_manager npu(device, package_dir);
npu_utils::npu_app norm = npu.create_app(std::make_unique<rms_add::metadata>(L, x, r, w, out));
npu_utils::npu_runlist &layer = npu.runlist("layer");
layer.add(norm, {activations, tables});   // the sequence's buffers 0 and 1
npu.build();
layer.run_ms();
```

The program is a folder under the package root: `"<op>/<program>"` names
`<package_dir>/<op>/<program>/` (the init CDO and each core's code for both PM
banks), an op's package holding its programs and `include/` (the op's
header). `metadata.program` may be set to another program the same sequence
fits.
Each app owns the whole array while it runs. `build()` makes one kernel per
call: the first of a runlist resets the array and loads its program
(~36 us on 3 x 4 cores); every later call switches through the cores' two
program-memory banks, its program already written into its bank while the
call before it ran (~13.5 us), and writes the next different program into
the other bank unless it is there already (programs stay resident: in
A B C D C C D the last C and D write no program memory). A call right after
a call of the same program runs only its sequence (launch `rerun`) when both
apps set `metadata.rerun` (only for programs whose cores loop forever and
whose tile DMA chains are rings, no once-only BD: rms's weight BD makes a
rerun hang), else it resets and reloads the state on that bank (no PM
write). Equal kernels are made once; one ELF and one hw_context hold
them all. Calls known only at run time go in the `npu_dynamic_list` on
`create_dynamic_app` apps: each resets and loads by itself, so any order works.

Rules: everything is declared before `build()` (a new app or runlist needs a
new manager); at most 6 buffers a call (the ELF patcher's limit); a sequence
compiled against a header that does not match its package hangs or returns NaN.

Replaced (2026-10-29) the earlier npu_utils (LOAD_PDI images, `npu_sequence`
of register writes, ELF writer; git history before that date) and `npu_apps`.

`npu_plan` (2026-12-09): a pass whose calls are known only at run time but come again (the vision tower of one crop
layout). After `build()`: `npu_plan plan(npu); plan.add(runlist); plan.add(dynamic_app, {bos}); ...`, then
`execute()` / `wait()` again and again: one submit, no host work a run. `clear()` empties it for another set of
calls and keeps the xrt::run objects (a new one costs ~80 us, a bind ~10 us). A dynamic call right after a dynamic call of
the same program is a `rerun` (both apps made with `create_dynamic_app(meta, true)`). A run that is first in a submit or run 8 of a 24-run
XRT chain must reset the array: a dynamic call does it there (its cold kernel), a runlist's run must be a resetting
one, so fuse each runlist into one run (`set_chain_group`).
