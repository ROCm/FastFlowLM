<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# cohere_asr/align: word alignment on one core

The engine's host aligner (`FLM_DLL/detail/cohere_asr_npu/align/cohere_asr_aligner.cpp`, `align_row`: torchaudio's
`forced_align` + `merge_tokens`, then transformers' `_place_word_boundaries`) on one AIE core of column 0, reading the two
timestamp heads' bf16 logits from device buffers and writing back only the words' frames. The same logits give the same
frames as the host, to the bit:

1. CTC pass: each head frame's row (bf16, `classes` rounded up to 32) streams in; the core takes its largest value and the
   labels' classes, and runs the Viterbi pass over the 2 L + 1 states in fp32, 16 states per vector, ties and band as
   torchaudio's CPU kernel. Back pointers (two 16-bit masks per vector) go out in blocks of frames.
2. Path: the blocks come back last first; the path gives each label's span and each word's anchors.
3. Placement: the boundary head's logits stream in 1024 frames per element; log-sigmoids from a table of the host's float
   `log1pf(expf(-|x|))` per bf16 code, then the dynamic programme in the host's fixed point (64-bit, 2^-32), one bit of
   back pointer per window position.

One input and one output stream of 4 KB elements; no RTPs (`kernel/align.cc` has the layout). Limits: 511 labels, 512
distinct classes, 252 words, a window of 63, 1024 head frames; beyond them the engine aligns on the host.

    make bitstream                        # build/xclbins/align.xclbin (the engine's cohere_align.xclbin); see ../README.md
    make -C ../../../FLM_DLL/detail/cohere_asr_npu/test align_npu_check [CASES="dirs"]

`align_npu_check` runs the goldens' logits, or dumps made by the engine with `COHERE_ASR_ALIGN_DUMP=dir`, through the host
aligner and the kernel: words, and the Viterbi pass's last row bit for bit, plus the device time and the phases' cycles.
71 chunks (the 4 goldens and 67 chunks of FLEURS-fr and other speech), 5374 words, all the same; 8-10 ms of device per
35 s chunk (CTC pass ~4 ms, placement ~3 ms).
