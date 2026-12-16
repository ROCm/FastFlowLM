<!-- Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
     Portions of this file consist of AI-generated content. -->
# mm_eg2

The matmul of the `embed-gemma2:740m` text encoder. It runs every projection of the text pass (qkv, o, the GeGLU
up/gate, down, the per-layer-input gate and projection). The engine loads it as `mm.xclbin`, and `../eg2_switches`
runs the attentions as guests in its context.

It is a fork of `dequant_mm_bfp16_acc16_512x1024` built only as `MODEL_TYPE=TEXT_W16_GEGLU`:
- bfp16 weights that the host packs once at load (the TEXT_W16 layout);
- bfp16 x from DDR;
- bf16 partial sums between 256-k slices.

The kernel sources started as those of the shared unit (`kernel/` is the fork's own copy). The fork differs in these
ways:
- **GeGLU** (`-DACC16_GLU_GELU=1`): the GLU acts (3 and 5) gate with tanh GELU instead of silu.
- **Host-programmed y out** (`iron/dequant_mm_tile.py`, `host/seq_gen.hpp` `mm_begin` / `mm_body`): each memtile
  joins its 4 cores' y in two pinned 64-row buffers (`y_0` at 0, `y_1` at 64 KB). The design gives the out channel
  (MM2S 1) no descriptors. Every matmul writes BDs 46 / 47 and pushes their start queue once per round. A bf16 y
  goes out row by row; act 5 picks the compact bfp16 tiles out of the buffers.
- **Compact act 5**: the GeGLU hidden channels leave as bfp16 x in the plain x layout (`x_bytes(rows, Dout / 2)`,
  72 B per 8 rows x 8 channels), so the down projection reads them as an ordinary x. The kernel stores each m8
  group's 576 B as 4 rows x 144 B that the memtile BD gathers.
- **act 6 (bfp16 y)**: a plain (act 0) y leaves as bfp16 x of Dout channels at byte `2 * y_offset`, so the host
  reads 576 B per row for D = 512 instead of 1024 and decodes it exactly (`eg2_acc16::unpack_group`). The S2MM of
  each m8 group's 64 tiles is two runs of 32 (a shim BD wrap is at most 1023 words).
- **Tall rounds** (`iron/dequant_mm_aie.py`, `split_x`): core columns 4-7 take their x from the odd memtiles, so the
  two halves of the array can work on different 512-row blocks. A matmul whose Dout is an odd multiple of 512
  (the model's D = 512 projections) runs its last 512 columns as rounds of two row blocks on all 32 cores, instead of
  half the array idling.
- **Grouped rounds** (`host/seq_gen.hpp`, `group_rounds`): the n rounds of one row block share one set of BDs
  (repeat count), so a short-k matmul needs fewer shim commands.
- **Memtile weight ring** (`iron/dequant_mm_tile.py` `w_host`, `host/seq_gen.hpp` `MT_W_*`): each memtile keeps 8
  weight slices (one 256-k slice of its core column's 128 rows, 37376 B each) in a pinned ring at 128 KB, and the x
  buffers move above it. The design gives the weight channels (S2MM 5 in, MM2S 2 / 3 out) no descriptors. The
  sequence writes three BDs (load, even-row half, odd-row half) that step one slot per run and hand each slot on
  through locks 10 (free, 8 credits) -> 11 -> 12. A matmul whose rounds all reuse the same <= 8 slices (tall rounds,
  or grouped rounds of a short k) loads them from DDR once; its later rounds read the ring again through two
  lock-free BDs (23 / 44). This saves the 3 re-reads of the weights of a 2048-row qkv. Other matmuls reload every
  round through the ring.
- **Merged register writes** (`merge_writes`): every run of single writes to consecutive registers (a memtile BD,
  the RTPs) goes out as one block write. Each instruction costs the NPU about 55 ns, so a call's ~400 BD words
  shrink to ~60 instructions.

`host/seq_gen.hpp` is the reference for the engine's copy, `FLM_DLL/detail/embedding_gemma2_npu/eg2_acc16.hpp`. Keep
the two in sync.

## Build and test

```
make MODEL_TYPE=TEXT_W16_GEGLU bitstream      # build/TEXT_W16_GEGLU/xclbins/dequant_mm.xclbin
python3 check_rtp.py build/TEXT_W16_GEGLU     # the RTPs sit at the addresses the host sequence writes
python3 check_y_out.py build/TEXT_W16_GEGLU   # y out and weight ring BDs, buffers and locks are where the host expects
make host
./run.exe build/TEXT_W16_GEGLU/xclbins/dequant_mm.xclbin <L> <Din> <Dout> <act> <iters>
./run.exe build/TEXT_W16_GEGLU/xclbins/dequant_mm.xclbin <L> <Din> <Dout> 5 <iters> _ <Dn>   # GeGLU -> down chain
```

The bitstream rule runs both checks. `run.exe` checks the result against a CPU reference that uses the same
bfp16-rounded x. Act 5 runs the GeGLU into a bfp16 hid and a down projection (to `Dn`) that reads it. Set
`ACC16_NO_GROUP=1` to emit one BD set per round (the A/B baseline for grouped rounds).
Set `CHAIN_FUSE=1` on the chain to also run the GeGLU and the down projection as one sequence (`mm_next` between the
two bodies, the engine's `MM_MLP` submission); its y must be identical to the two runs'.
