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

The kernel sources are those of the shared unit. The fork differs in three ways:
- **GeGLU** (`-DACC16_GLU_GELU=1`): the GLU acts (3 and 5) gate with tanh GELU instead of silu.
- **Tall rounds** (`iron/dequant_mm_aie.py`, `split_x`): core columns 4-7 take their x from the odd memtiles, so the
  two halves of the array can work on different 512-row blocks. A matmul whose Dout is an odd multiple of 512
  (the model's D = 512 projections) runs its last 512 columns as rounds of two row blocks on all 32 cores, instead of
  half the array idling.
- **Grouped rounds** (`host/seq_gen.hpp`, `group_rounds`): the n rounds of one row block share one set of BDs
  (repeat count), so a short-k matmul needs fewer shim commands.

`host/seq_gen.hpp` is the reference for the engine's copy, `FLM_DLL/detail/embedding_gemma2_npu/eg2_acc16.hpp`. Keep
the two in sync.

## Build and test

```
make MODEL_TYPE=TEXT_W16_GEGLU bitstream   # build/TEXT_W16_GEGLU/xclbins/dequant_mm.xclbin
python3 check_rtp.py build/TEXT_W16_GEGLU  # the RTPs sit at the addresses the host sequence writes
make host
./run.exe build/TEXT_W16_GEGLU/xclbins/dequant_mm.xclbin <L> <Din> <Dout> <act> <iters> 2   # 2: the w16 weights
```

`run.exe` checks the result against a CPU reference that uses the same bfp16-rounded x. Set `ACC16_NO_GROUP=1` to
emit one BD set per round (the A/B baseline for grouped rounds).
