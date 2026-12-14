// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_melfe_seq.hpp
/// \brief Run-time sequences of Cohere Transcribe 2 Nano's feature extractor around its STFT (the melfe app of cohere_enc,
///        FLM_Xclbin/cohere_asr/melfe/kernel/melfe.cc), and the STFT product's weights.
///
/// Copy of FLM_Xclbin/cohere_asr/melfe/host/seq_gen.hpp (engines do not share headers with inline functions); keep the two
/// in step with the kernel.
///
/// The features of n samples (T = n / 160 frames), as the engine's cohere_asr_mel:
///   PRE     (ys, samples, noise)   samples, noise: fp32, sample i at s_offset + i (words), the L words before sample 0
///                                  readable (zeros: the sample before the first is 0); ys: bf16 pairs (hi, lo) of
///                                  y = preemphasis(x + dither noise), sample i at element y_offset + 2 i, zeros from
///                                  sample n to the end of its block and one more block (L samples) after it
///   STFT    a gemm call: x = ys read as rows of 2 x STFT_K samples, row t at sample 160 t - 200 (ldx 320, x_overlap),
///           weights stft_weights() (K = 896, N = 1024: re and im of the 257 bins, hi and lo of each), y = spectrum rows
///   LOGMEL  (lm, spectrum, filterbank)  spectrum rows of 1024 bf16 from spec_offset (elements); log-mel rows (fp32, 128
///                                  per frame; log(mel + 2^-24) + 24 ln 2, the shift keeping the one-pass variance exact
///                                  enough in digital silence) to lm at lm_offset (words), one block of sums per column at
///                                  sums_offset
///   NORM    (features, lm, lm)     log-mel rows and the sums -> bf16 feature rows (128 per frame) at f_offset (elements)
/// Frames are taken in units of 16 (rows past T: zeros in the outputs, ignored in the sums).
#pragma once
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <vector>
#include "npu_utils/npu_utils.hpp"

namespace cohere_asr_melfe {

constexpr double COHERE_PI = 3.14159265358979323846;   // M_PI is not standard (MSVC lacks it)

constexpr uint32_t MELS = 128, BINS = 257, HOP = 160, N_FFT = 512, WIN = 400;
constexpr uint32_t L = 1024;                  ///< PRE: samples per block
constexpr uint32_t BLK_WORDS = 1024;
constexpr uint32_t FB_WORDS = 3 * BLK_WORDS;  ///< the filterbank: [first bin 128 | -] [weights 128 x 16 fp32]
constexpr uint32_t SPEC_N = 1024;             ///< spectrum row: [re hi 0-255 | re hi 256, im hi 1-255 | the same, lo]
constexpr uint32_t STFT_K = 448;              ///< samples of an STFT row: the window's 400 (frame samples 56-455), then 48 x 0 weights
constexpr uint32_t STFT_OFF = 56;             ///< the window's first sample in the 512 of a frame
constexpr uint32_t UNIT = 16;                 ///< LOGMEL / NORM: frames per unit
constexpr int MODE_PRE = 0, MODE_LOGMEL = 1, MODE_NORM = 2;

struct call_t {
    int mode = MODE_PRE;
    int rtp_address = 0;   ///< rtp_melfe_* in the build's rtp_addresses.txt
    uint32_t n = 0;        ///< PRE: samples
    uint32_t T = 0;        ///< LOGMEL / NORM: frames
    float dither = 1e-5f, preemphasis = 0.97f;
    size_t s_offset = L;   ///< PRE: words, sample 0 of samples and noise
    size_t y_offset = 0;   ///< PRE: elements, sample 0's hi in ys (even)
    size_t spec_offset = 0, lm_offset = 0, sums_offset = 0, f_offset = 0;
};

inline uint32_t pre_blocks(uint32_t n) { return (n + L - 1) / L; }
inline uint32_t units(uint32_t T) { return (T + UNIT - 1) / UNIT; }
/// LOGMEL / NORM columns (each writes one block of sums)
inline uint32_t sum_blocks(uint32_t T) {
    const uint32_t U = units(T), SEG = (U + 7) / 8;
    return (U + SEG - 1) / SEG;
}

/// the filterbank block: each filter's first nonzero bin and 16 weights from it (filters [MELS][BINS], at most 16 wide)
inline void pack_filterbank(int32_t* w, const float* filters) {
    std::memset(w, 0, 4 * FB_WORDS);
    float* fw = (float*)(w + BLK_WORDS);
    for (uint32_t m = 0; m < MELS; m++) {
        const float* f = filters + (size_t)m * BINS;
        uint32_t first = 0, last = 0;
        bool any = false;
        for (uint32_t b = 0; b < BINS; b++)
            if (f[b] != 0.f) {
                if (!any) first = b;
                last = b;
                any = true;
            }
        assert(last - first < 16);
        w[m] = (int32_t)first;
        for (uint32_t j = 0; j < 16 && first + j < BINS; j++) fw[m * 16 + j] = f[first + j];
    }
}

/// the STFT product's weights [SPEC_N][2 STFT_K] (row-major, fp32): column 2 j + h (h = 0, 1: the sample's hi, lo) of a
/// row is the window times cos / -sin of the frame's sample 56 + j for j < 400, else 0. Rows: re of bins 0-255, re of bin
/// 256 and im of bins 1-255 (im of bins 0 and 256 is 0), then the same again. `quantize` maps a row-major [N][K] matrix
/// to the values the device keeps of it (bf16, then bfp16 blocks): the second half is the first half's rest, so that
/// hi + lo of the device's products is the transform at ~16 bits.
template <class Q>
inline std::vector<float> stft_weights(const float* window, Q quantize) {
    const uint32_t K = 2 * STFT_K, H = SPEC_N / 2;
    std::vector<float> W((size_t)SPEC_N * K, 0.f);
    for (uint32_t r = 0; r < H; r++) {
        const bool im = r >= 257;   // rows 256 .. 511: bin 256's re, then im of bins 1 ..
        const uint32_t bin = r < 256 ? r : (r == 256 ? 256 : r - 256);
        for (uint32_t j = 0; j < WIN; j++) {
            const uint32_t k = STFT_OFF + j;
            const double ang = 2.0 * COHERE_PI * (double)((bin * k) % N_FFT) / N_FFT;
            const float v = (float)((double)window[k] * (im ? -std::sin(ang) : std::cos(ang)));
            W[(size_t)r * K + 2 * j] = W[(size_t)r * K + 2 * j + 1] = v;
        }
    }
    const std::vector<float> q = quantize(W.data(), H, K);
    for (size_t i = 0; i < (size_t)H * K; i++) W[(size_t)H * K + i] = W[i] - q[i];
    return W;
}

inline void gen_seq(npu_sequence* seq, const call_t& c) {
    const npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    constexpr int CT_lock_address_base = 0x1F000;
    constexpr int CT_rtp_sync_lock_id = 8;
    auto f2u = [](float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        return u;
    };
    // n blocks of 1024 words from word `off` of argument `arg`, contiguous
    auto blocks = [&](int arg, dma_direction dir, npu_tiles tile, int bd, npu_it_channel ch, size_t off, uint32_t n, bool token) {
        seq->npu_dma_memcpy_nd(4, arg, dir, tile, (npu_bd_id)bd, ch, {0, 0, 0, (uint32_t)off}, {1, 1, 1, n * BLK_WORDS}, {0, 0, 0, 1}, -1, 0,
                               token);
    };
    auto rtp = [&](npu_tiles tile, std::initializer_list<uint32_t> v) {
        uint32_t i = 0;
        for (uint32_t x : v) seq->rtp_write(tile, c.rtp_address + 4 * i++, x);
        seq->rtp_write(tile, CT_lock_address_base + 16 * CT_rtp_sync_lock_id, 1);
    };

    seq->clear_cmds();
    uint32_t cols = 0;
    bool sums = false;
    if (c.mode == MODE_PRE) {
        assert(c.s_offset >= L && c.y_offset % 2 == 0);
        const uint32_t B = pre_blocks(c.n), SEG = (B + 7) / 8;
        cols = (B + SEG - 1) / SEG;
        for (uint32_t col = 0; col < cols; col++) {
            const uint32_t b0 = col * SEG, SB = std::min(SEG, B - b0), Z = col == cols - 1 ? 1 : 0;
            const npu_tiles tile = get_tile(2, col);
            rtp(tile, {(uint32_t)MODE_PRE, c.n, b0, SB, Z, f2u(c.dither), f2u(c.preemphasis)});
            blocks(1, MM2S, IT[col], 0, it_channel_0, c.s_offset + (size_t)(b0 - 1) * L, SB + 1, false);   // from the block before
            blocks(2, MM2S, IT[col], 1, it_channel_1, c.s_offset + (size_t)(b0 - 1) * L, SB + 1, false);
            blocks(0, S2MM, IT[col], 2, it_channel_0, c.y_offset / 2 + (size_t)b0 * L, SB + Z, true);   // L samples = L words of pairs
        }
    } else {
        const uint32_t U = units(c.T), SEG = (U + 7) / 8;
        cols = (U + SEG - 1) / SEG;
        sums = c.mode == MODE_LOGMEL;
        const float inv_t = 1.0f / (float)c.T, inv_t1 = c.T > 1 ? 1.0f / (float)(c.T - 1) : 0.f;
        for (uint32_t col = 0; col < cols; col++) {
            const uint32_t u0 = col * SEG, SB = std::min(SEG, U - u0), t0 = u0 * UNIT;
            const npu_tiles tile = get_tile(2, col);
            if (c.mode == MODE_LOGMEL) {
                rtp(tile, {(uint32_t)MODE_LOGMEL, c.T, t0, SB});
                blocks(2, MM2S, IT[col], 0, it_channel_1, 0, 3, false);   // the filterbank
                blocks(1, MM2S, IT[col], 1, it_channel_0, c.spec_offset / 2 + (size_t)t0 * SPEC_N / 2, 8 * SB, false);   // 2 rows a block
                blocks(0, S2MM, IT[col], 2, it_channel_0, c.lm_offset + (size_t)t0 * MELS, 2 * SB, true);              // 8 rows a block
                blocks(0, S2MM, IT[col], 3, it_channel_1, c.sums_offset + (size_t)col * BLK_WORDS, 1, true);
            } else {
                rtp(tile, {(uint32_t)MODE_NORM, c.T, t0, SB, sum_blocks(c.T), f2u(inv_t), f2u(inv_t1)});
                blocks(2, MM2S, IT[col], 0, it_channel_1, c.sums_offset, sum_blocks(c.T), false);
                blocks(1, MM2S, IT[col], 1, it_channel_0, c.lm_offset + (size_t)t0 * MELS, 2 * SB, false);
                blocks(0, S2MM, IT[col], 2, it_channel_0, c.f_offset / 2 + (size_t)t0 * MELS / 2, SB, true);   // 16 rows a block
            }
        }
    }
    for (uint32_t col = 0; col < cols; col++) {
        seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
        if (sums) seq->npu_dma_wait(IT[col], S2MM, it_channel_1);
    }
    seq->cmds2seq();
}

}  // namespace cohere_asr_melfe
