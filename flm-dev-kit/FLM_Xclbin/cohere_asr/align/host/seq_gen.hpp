// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file seq_gen.hpp
/// \brief Run-time sequence of the Cohere Transcribe 2 Nano word alignment (align.xclbin of this folder, kernel/align.cc).
///        An engine includes it (FLM_DLL/detail/cohere_asr_npu/npu/cohere_asr_align_seq.hpp is a copy).
///
/// Run arguments: (scratch, ctc, boundary, params), 32-bit words unless said otherwise.
///   scratch   the back pointer blocks [0, nb EW), the result (n_out EW at res_offset), EW zero words at zero_offset
///   ctc       the word timestamp head's logits, bf16 rows: frames x row_len at ctc_offset, row pitch `pitch` (bf16)
///   boundary  the word boundary head's logits [valid][2] bf16 at bnd_offset (bf16, even)
///   params    the parameter element (EW), then the log-sigmoid table (n_tab EW)
/// The core reads one stream of EW-word elements and writes one: every transfer here is whole elements, padded from
/// the scratch's zero words.
#pragma once
#include <cstdint>
#include <vector>
#include "npu_utils/npu_utils.hpp"

namespace cohere_asr_align_seq {

constexpr uint32_t EW = 1024;   ///< 32-bit words per stream element (iron/align_aie.py)

struct call_t {
    uint32_t frames = 0, row_len = 0, pitch = 0;   ///< CTC rows streamed, bf16 values per row (a multiple of 32), row pitch
    uint64_t ctc_offset = 0;                       ///< bf16 elements
    uint32_t ctc_group_stride = 0;                 ///< 0: rows of `pitch`; else 128-class groups this far apart, rows
                                                   ///< `pitch` apart in a group (gemm's grouped output: pitch 128)
    uint32_t valid = 0;                            ///< boundary rows (spectrogram frames)
    uint64_t bnd_offset = 0;                       ///< bf16 elements, even
    uint32_t bnd_pitch = 2;                        ///< bf16 elements from a frame's (start, end) to the next's, even
    uint32_t nb = 0;                               ///< back pointer blocks
    uint32_t n_tab = 4;                            ///< log-sigmoid table elements
    uint32_t n_out = 1;                            ///< result elements (2 with the debug row)
    uint32_t res_offset = 0, zero_offset = 0;      ///< in the scratch, words
    bool timer = false;                            ///< let the core read its timer (Core_Processor_Bus enable)
};

inline uint32_t ctc_elems(uint32_t frames, uint32_t row_len) { return (uint32_t)(((uint64_t)frames * row_len / 2 + EW - 1) / EW); }
inline uint32_t bnd_elems(uint32_t valid) { return (valid + EW - 1) / EW; }

inline void gen_seq(npu_sequence* seq, const call_t& c) {
    seq->clear_cmds();
    if (c.timer) seq->rtp_write(get_tile(2, 0), 0x32038, 1);
    // back pointer blocks out, to the scratch
    seq->npu_dma_memcpy_nd(4, 0, S2MM, IT0, (npu_bd_id)0, it_channel_0, {0, 0, 0, 0}, {1, 1, 1, c.nb * EW}, {0, 0, 0, 1}, -1, 0, true);
    // the parameters, the CTC rows (d1 pieces of at most 2048 bf16 per row), zeros to the element's end
    seq->npu_dma_memcpy_nd(4, 3, MM2S, IT0, (npu_bd_id)1, it_channel_0, {0, 0, 0, 0}, {1, 1, 1, EW}, {0, 0, 0, 1});
    uint32_t d1 = 1;
    while (c.row_len / d1 > 2 * EW || (c.row_len % d1) || ((c.row_len / d1) & 1)) d1++;
    if (c.ctc_group_stride) d1 = c.row_len / 128;   // row_len a multiple of 128
    seq->npu_dma_memcpy_nd(2, 1, MM2S, IT0, (npu_bd_id)2, it_channel_0, {0, 0, 0, (uint32_t)c.ctc_offset},
                           {1, c.frames, d1, c.row_len / d1}, {0, c.pitch, c.ctc_group_stride ? c.ctc_group_stride : c.row_len / d1, 1});
    const uint32_t pad = ctc_elems(c.frames, c.row_len) * EW - (uint32_t)((uint64_t)c.frames * c.row_len / 2);
    if (pad) seq->npu_dma_memcpy_nd(4, 0, MM2S, IT0, (npu_bd_id)3, it_channel_0, {0, 0, 0, c.zero_offset}, {1, 1, 1, pad}, {0, 0, 0, 1});
    seq->npu_dma_wait(IT0, S2MM, it_channel_0);
    // the back pointer blocks again, last first
    for (int blk = (int)c.nb - 1; blk >= 0; blk--) {
        seq->npu_dma_memcpy_nd(4, 0, MM2S, IT0, (npu_bd_id)4, it_channel_0, {0, 0, 0, (uint32_t)blk * EW}, {1, 1, 1, EW}, {0, 0, 0, 1}, -1, 0,
                               true);
        seq->npu_dma_wait(IT0, MM2S, it_channel_0);
    }
    // the table, the boundary logits, zeros to the element's end
    seq->npu_dma_memcpy_nd(4, 3, MM2S, IT0, (npu_bd_id)5, it_channel_0, {0, 0, 0, EW}, {1, 1, 1, c.n_tab * EW}, {0, 0, 0, 1});
    if (c.bnd_pitch == 2) {
        seq->npu_dma_memcpy_nd(2, 2, MM2S, IT0, (npu_bd_id)6, it_channel_0, {0, 0, 0, (uint32_t)c.bnd_offset}, {1, 1, 1, 2 * c.valid},
                               {0, 0, 0, 1});
    } else {   // a frame's pair per row: blocks of 512 rows (a dimension wraps at 1023), then the rest
        const uint32_t q = c.valid / 512, r = c.valid % 512;
        if (q)
            seq->npu_dma_memcpy_nd(2, 2, MM2S, IT0, (npu_bd_id)6, it_channel_0, {0, 0, 0, (uint32_t)c.bnd_offset}, {1, q, 512, 2},
                                   {0, 512 * c.bnd_pitch, c.bnd_pitch, 1});
        if (r)
            seq->npu_dma_memcpy_nd(2, 2, MM2S, IT0, (npu_bd_id)9, it_channel_0, {0, 0, 0, (uint32_t)(c.bnd_offset + (uint64_t)q * 512 * c.bnd_pitch)},
                                   {1, 1, r, 2}, {0, 0, c.bnd_pitch, 1});
    }
    const uint32_t pad2 = bnd_elems(c.valid) * EW - c.valid;
    if (pad2) seq->npu_dma_memcpy_nd(4, 0, MM2S, IT0, (npu_bd_id)7, it_channel_0, {0, 0, 0, c.zero_offset}, {1, 1, 1, pad2}, {0, 0, 0, 1});
    // the result
    seq->npu_dma_memcpy_nd(4, 0, S2MM, IT0, (npu_bd_id)8, it_channel_0, {0, 0, 0, c.res_offset}, {1, 1, 1, c.n_out * EW}, {0, 0, 0, 1}, -1, 0,
                           true);
    seq->npu_dma_wait(IT0, S2MM, it_channel_0);
    seq->cmds2seq();
}

}  // namespace cohere_asr_align_seq
