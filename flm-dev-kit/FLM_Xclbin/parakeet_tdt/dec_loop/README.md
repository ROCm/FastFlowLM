<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# dec_loop

The Parakeet-TDT greedy decoder loop on the array: one launch runs many decoder steps (the 2-layer LSTM predictor,
the projector, the joint head, the token and duration argmax, the frame skip) and returns only tokens and durations.
The engine (`FLM_DLL/detail/parakeet_tdt_npu/npu/parakeet_tdt_dec_npu`) packs the weights, writes the launch
sequences and runs it (the default on Linux XRT; `PARAKEET_DECODER=host` keeps the loop on the host). It uses all 32 cores and all 8 memtiles, so it runs in its own
hardware context next to the encoder's (`block_fused`).

| xclbin | paths | |
|---|---|---|
| `dec_loop.xclbin` | with `PARAKEET_NPU_EPRIME=0`: (b), or (a) with `PARAKEET_NPU_CTRL=1` | (b): the host gives K weight laps per launch; (a): the hub starts each lap with control packets |
| `dec_loop_e.xclbin` | E' (default) | as (a), and W_ih0 . emb[token] comes per token from a table in DDR (no embedding table in L2) |
| `dec_loop_v3.xclbin` | E' (v3 only) | E' for v3's 8192 tokens + blank: the head rows of tokens 1024..8191 stream from DDR every joint step |

| file | |
|---|---|
| `iron/dec_loop_aie.py` | the design (argument `e`: E', `v3`: E' for v3); `iron/dec_loop_e_aie.py`, `iron/dec_loop_v3_aie.py` run it with `e`, `v3` |
| `iron/dec_layout.py`, `iron/dec_layout_e.py` | L2 streams, lap split (L2 / DDR chunks), the weight image; the engine has the same numbers in C++ |
| `kernel/lcore.cc` | L cores (rows 2, 4): 40 LSTM units of both layers, 40 projector rows, 32 head rows |
| `kernel/bcore.cc` | B cores (rows 3, 5): 32 head rows; row 3 relays the gathers, row 5 scans the embedding table ((a)/(b)) |
| `kernel/hub.cc` | the hub (0,3): the greedy loop, broadcasts, gathers, output blocks, 32 head rows |
| `kernel/dec_common.h` | sizes, lock ids, workspace offsets, message / record / output formats, the bfp16 helpers |
| `kernel/*_e.cc` | the E' builds of the three kernels (`DEC_EPRIME`) |
| `kernel/*_v3.cc` | the v3 builds of the three kernels (`DEC_EPRIME` + `DEC_V3`) |
| `host/dec_test.cpp` | the test (`run.exe`): the NPU loop against the engine's host decoder |

## Roles and data flow

* Cores: L cores (c, 2) and (c, 4) hold 40 LSTM units each (their cell state and gates in L1, fp32); B cores (c, 3) and
  (c, 5) only head rows; the hub (0, 3) runs the loop. The joint head (1030 x 640, bfp16) stays in L1 over all 32
  cores (32 rows each; (7, 5) also rows 1024..1029).
* One step: the hub broadcasts z = relu(enc_t + dec) as bfp16; every core computes its 32 logits; the (best token,
  best duration) pairs merge up a tree through neighbour memory to the hub. After a token, a predictor step ("lap"):
  the hub broadcasts the token (or its embedding row), then h0, then h1; the L cores run their gate products and cells
  and send their 40 new values up the tree.
* Weights of a lap: part of the LSTM / projector chunks (2880 B each) stay in L2 and stream round forever from the
  memtiles (no locks: the consumer's 2-buffer ring holds them back); the rest come from DDR, one lap per predictor
  step, from all 16 shim channels. Who starts a DDR lap is the path: the host (K laps per launch, (b)), or the hub
  with control packets from core (0, 4) that push the shim BDs ((a), E').
* E': the hub writes the two dimension words of shim BDs 8 / 9 (control packets) so that the BD reads rows 0, a, b,
  a + b of the core's table with a = (idx + 1) / 2, b = idx - a: the last row is row idx = token + 2 (a stride of 0
  rows is not allowed, hence the + 2). BDs 8 / 9 chain to the lap BDs 4 / 5.
* v3 (`dec_loop_v3.xclbin`, `DEC_V3`): the resident head is v2's 1030 rows with virtual ids (0..1023 = tokens 0..1023,
  1024 = the blank 8192, 1025..1029 = the durations), packed so by the engine; the argmax gives out real ids. The rows
  of tokens 1024..8191 stream from DDR to the 15 shim-fed L cores ((c, 2) c >= 1 and (c, 4); 480 rows each, shim BDs
  10 / 11, their bias in the L core state) at every joint step: the lap BDs chain to them, and a joint step without a
  predictor step pushes them (control packets C / D). The E' table has 8196 rows, so the BD reads 6 rows with 3
  dimensions (rows 0, a, b, a + b, 2b, a + 2b with b = idx / 3, a = idx - 2b, idx = token + 3; 3 chunks).
  Forced-mode logit blocks hold the resident rows plus the best streamed token (h[2], its logit in h[4]).
* joint_enc frames stream into the hub in order (a FIFO: t never goes down); skipped frames are read and dropped.
* Inputs per launch (hub S2MM0): 39 prologue records from the weights, one config record, 8 state records when a
  chunk continues, then one record per frame (free) or per step (forced). Records are 1344 B (64 B header + 1280 B).
* Outputs (hub MM2S1 -> shim 0): blocks of 4288 B: step entries (8 int32 each, 132 per block), state blocks when a
  launch stops early, an end block, and padding to the launch's block count. Forced mode: one block of logits per step.
* At the first launch after a context load the memtile loops start before L2 is filled: the cores drop one lap of L2
  chunks at the start (`fresh`). L2 is loaded at every launch.

## Build and test

Peano only:

    make bitstream MODEL_TYPE=g1    # build/g1/xclbins/dec_loop.xclbin, dec_loop_e.xclbin, dec_loop_v3.xclbin
    make host                       # run.exe
    ./run.exe --model <package> --xclbin_dir build/g1/xclbins --enc <dir of npz with joint_enc> [--path b|a|e] [--reps 3]

A v3 package needs `--path e` (the engine then loads `dec_loop_v3.xclbin`).

The npz files come from the engine harness (`test/run_manifest ... PARAKEET_DUMP_ENC=<dir>`). The engine's harness
runs the full gates (NPU decoder, teacher-forced and free traces).
