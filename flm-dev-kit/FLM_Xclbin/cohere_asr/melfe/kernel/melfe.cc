// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Cohere Transcribe 2 Nano's feature extractor (the engine's cohere_asr_mel.cpp) around its STFT, which is a gemm call:
//
// MODE_PRE     samples x and dither noise (fp32, blocks of L) -> xd = x + dither noise, y = xd - pre xd[-1] (0 from
//              sample n on), each y as two bf16 (hi, lo = y - hi) interleaved: the STFT product's x (y keeps 16 bits)
// MODE_LOGMEL  spectrum rows (bf16, [re hi 0-255 | re hi 256, im hi 1-255 | the same lo]) -> power (fp32) -> mel
//              filterbank (fp32, each filter one vector of 16 bins from its first) -> log(mel 2^24 + 1) (fp32) rows, and
//              the column's sums of them and of their squares over its valid frames. That is log(mel + 2^-24) + 24 ln 2:
//              the normalisation does not see the shift, and without it the one-pass variance cancels. In digital silence
//              (only the dither) a bin's log-mel is -16.6 +- 1e-4: its square's fp32 rounding is larger than its variance.
// MODE_NORM    log-mel rows, every column's sums -> (x - mean) / (std + 1e-5) per bin (std unbiased), bf16 rows
//
// One core per column on a segment; RTP [0] mode, then per mode:
//   PRE     [1] n samples, [2] first block, [3] blocks SB, [4] zero blocks after, [5] dither, [6] preemphasis (floats)
//   LOGMEL  [1] T frames, [2] first frame t0, [3] units of 16 frames SB
//   NORM    [1] T, [2] t0, [3] SB, [4] partial-sum blocks, [5] 1 / T, [6] 1 / (T - 1) (0 when T < 2) (floats)
// Streams: PRE a = samples, b = noise, each the block before the segment first; x = the bf16 pairs. LOGMEL b = the
// filterbank (3 blocks), a = 2 spectrum rows per block; x = 8 log-mel rows per block; n = the sums (one block). NORM b =
// the sums (one block per LOGMEL column), a = 8 log-mel rows per block; x = 16 bf16 feature rows per block.

#include <aie_api/aie.hpp>
#include "aie_kernel_utils.h"
#include "typedef.hpp"

// lock ids, as iron/melfe_tile.py
constexpr int a_prod_lock = 0, a_cons_lock = 1;
constexpr int b_prod_lock = 2, b_cons_lock = 3;
constexpr int x_prod_lock = 4, x_cons_lock = 5;
constexpr int n_prod_lock = 6, n_cons_lock = 7;
constexpr int rtp_sync_lock = 8;   // set by the host once this call's RTPs are written

constexpr int MODE_PRE = 0, MODE_LOGMEL = 1, MODE_NORM = 2;
constexpr int BLK_WORDS = 1024;   // a DMA buffer
constexpr int L = 1024;           // PRE: samples per block
constexpr int ROW = 1024;         // LOGMEL: bf16 of a spectrum row
constexpr int MELS = 128, BINS = 257;

using f16v = aie::vector<float, 16>;
using b16v = aie::vector<bf16, 16>;
using i16v = aie::vector<int32, 16>;

namespace {
inline f16v fbc(float x) { return aie::broadcast<float, 16>(x); }
inline f16v fmul(f16v a, f16v b) { return aie::mul(a, b).to_vector<float>(); }
inline f16v fma(f16v c, f16v a, f16v b) {   // c + a b
    aie::accum<accfloat, 16> t;
    t.from_vector(c);
    return aie::mac(t, a, b).to_vector<float>();
}
inline f16v widen(b16v v) { return aie::accum<accfloat, 16>(v).to_vector<float>(); }
inline b16v narrow(f16v v) {
    aie::accum<accfloat, 16> t;
    t.from_vector(v);
    return t.to_vector<bf16>();
}

/// natural log, x > 0: x = m 2^e with m in [sqrt(1/2), sqrt(2)), log(m) = f P(f), f = m - 1 (|error| < 1e-7)
inline f16v vlog(f16v x) {
    const i16v bits = aie::vector_cast<int32>(x);
    // the exponent field alone: downshift rounds (conv_even) and would carry the mantissa's top bit
    i16v e = aie::sub(aie::downshift(aie::bit_and(bits, aie::broadcast<int32, 16>(0x7F800000)), 23), aie::broadcast<int32, 16>(127));
    f16v m = aie::vector_cast<float>(aie::bit_or(aie::bit_and(bits, aie::broadcast<int32, 16>(0x007FFFFF)),
                                                 aie::broadcast<int32, 16>(0x3F800000)));
    const auto big = aie::gt(m, fbc(1.41421356f));
    m = aie::select(m, fmul(m, fbc(0.5f)), big);
    e = aie::select(e, aie::add(e, aie::broadcast<int32, 16>(1)), big);
    const f16v f = aie::sub(m, fbc(1.0f));
    f16v p = fbc(-0.09913656115531921f);
    p = fma(fbc(0.1633855551481247f), p, f);
    p = fma(fbc(-0.17363153398036957f), p, f);
    p = fma(fbc(0.19885361194610596f), p, f);
    p = fma(fbc(-0.24957780539989471f), p, f);
    p = fma(fbc(0.3333568871021271f), p, f);
    p = fma(fbc(-0.5000069737434387f), p, f);
    p = fma(fbc(0.9999998211860657f), p, f);
    return fma(fmul(p, f), aie::to_float<float>(e, 0), fbc(0.6931471805599453f));
}
}  // namespace

extern "C" {
    void melfe(
        int32 *__restrict a_ping, int32 *__restrict a_pong,
        int32 *__restrict b_ping, int32 *__restrict b_pong,
        int32 *__restrict x_ping, int32 *__restrict x_pong,
        int32 *__restrict n_ping, int32 *__restrict n_pong,
        int32 *__restrict params,
        int32 *__restrict scratch,
        int32 * rtp
    ){
        // Peano's loader does not zero .bss: the ping / pong selectors live in .data
        AIE_PERSIST_ZERO static bool is_a_ping = false;
        AIE_PERSIST_ZERO static bool is_b_ping = false;
        AIE_PERSIST_ZERO static bool is_x_ping = false;
        AIE_PERSIST_ZERO static bool is_n_ping = false;

        aie::set_rounding(aie::rounding_mode::conv_even);

        _lock_acquire(rtp_sync_lock);
        const int mode = rtp[0];
        const float* rtpf = (const float*)rtp;

        auto take_a = [&]() -> const int32* {
            _lock_acquire(a_cons_lock);
            is_a_ping = !is_a_ping;
            return is_a_ping ? a_ping : a_pong;
        };
        auto take_b = [&]() -> const int32* {
            _lock_acquire(b_cons_lock);
            is_b_ping = !is_b_ping;
            return is_b_ping ? b_ping : b_pong;
        };
        auto give_x = [&]() -> int32* {
            _lock_acquire(x_prod_lock);
            is_x_ping = !is_x_ping;
            return is_x_ping ? x_ping : x_pong;
        };
        auto give_n = [&]() -> int32* {
            _lock_acquire(n_prod_lock);
            is_n_ping = !is_n_ping;
            return is_n_ping ? n_ping : n_pong;
        };
        const f16v zero = aie::zeros<float, 16>();

        if (mode == MODE_PRE) {
            const int n = rtp[1], b0 = rtp[2], SB = rtp[3], Z = rtp[4];
            const f16v dv = fbc(rtpf[5]), npre = fbc(-rtpf[6]);
            f16v last;
            {   // the block before the segment: its last xd
                const float* a = (const float*)take_a();
                const float* b = (const float*)take_b();
                last = fma(aie::load_v<16>(a + L - 16), aie::load_v<16>(b + L - 16), dv);
                _lock_release(a_prod_lock);
                _lock_release(b_prod_lock);
            }
            for (int blk = 0; blk < SB; blk++) {
                const float* a = (const float*)take_a();
                const float* b = (const float*)take_b();
                bf16* x = (bf16*)give_x();
                const int s0 = (b0 + blk) * L;
                for (int i = 0; i < L / 16; i++) {
                    const f16v xd = fma(aie::load_v<16>(a + 16 * i), aie::load_v<16>(b + 16 * i), dv);
                    const f16v prev = aie::shuffle_up_fill(xd, last, 1);
                    last = xd;
                    f16v y = fma(xd, prev, npre);
                    const int s = s0 + 16 * i;
                    if (s + 16 > n) {
                        if (s >= n) y = zero;
                        else y = aie::select(zero, y, aie::mask<16>::from_uint32((1u << (n - s)) - 1u));
                    }
                    const b16v hi = narrow(y);
                    const b16v lo = narrow(aie::sub(y, widen(hi)));
                    const auto [z0, z1] = aie::interleave_zip(hi, lo, 1);
                    aie::store_v(x + 32 * i, z0);
                    aie::store_v(x + 32 * i + 16, z1);
                }
                _lock_release(a_prod_lock);
                _lock_release(b_prod_lock);
                _lock_release(x_cons_lock);
            }
            for (int z = 0; z < Z; z++) {
                float* x = (float*)give_x();
                for (int i = 0; i < BLK_WORDS / 16; i++) aie::store_v(x + 16 * i, zero);
                _lock_release(x_cons_lock);
            }
        } else if (mode == MODE_LOGMEL) {
            const int T = rtp[1], t0 = rtp[2], SB = rtp[3];
            for (int k = 0; k < 3; k++) {   // the filterbank: [first bins 128 | -] [weights 128 x 16]
                const int32* b = take_b();
                for (int i = 0; i < BLK_WORDS / 16; i++) aie::store_v(params + BLK_WORDS * k + 16 * i, aie::load_v<16>(b + 16 * i));
                _lock_release(b_prod_lock);
            }
            const int32* first = params;
            const float* fw = (const float*)(params + BLK_WORDS);
            float* p = (float*)scratch;           // [288] the frame's power, zeros past BINS
            float* mel = (float*)scratch + 320;   // [128]
            float* st = (float*)scratch + 512;    // [256] sums of the log-mel and of its square
            for (int i = 256; i < 288; i += 16) aie::store_v(p + i, zero);
            for (int i = 0; i < 256; i += 16) aie::store_v(st + i, zero);
            const auto not_lane0 = aie::mask<16>::from_uint32(0xFFFEu);
            for (int u = 0; u < SB; u++)
                for (int ob = 0; ob < 2; ob++) {
                    float* x = (float*)give_x();
                    for (int ib = 0; ib < 4; ib++) {
                        const bf16* a = (const bf16*)take_a();
                        for (int r = 0; r < 2; r++) {
                            const int t = t0 + 16 * u + 8 * ob + 2 * ib + r;
                            const bf16* row = a + ROW * r;
                            float* out = x + MELS * (2 * ib + r);
                            if (t >= T) {
                                for (int v = 0; v < MELS / 16; v++) aie::store_v(out + 16 * v, zero);
                                continue;
                            }
                            for (int v = 0; v < 16; v++) {
                                const f16v re = aie::add(widen(aie::load_v<16>(row + 16 * v)), widen(aie::load_v<16>(row + 512 + 16 * v)));
                                f16v im = aie::add(widen(aie::load_v<16>(row + 256 + 16 * v)), widen(aie::load_v<16>(row + 768 + 16 * v)));
                                if (v == 0) im = aie::select(zero, im, not_lane0);   // bin 0 has no imaginary part (slot 256: bin 256's real)
                                aie::store_v(p + 16 * v, fma(fmul(re, re), im, im));
                            }
                            {   // bin 256 (real): lane 0 of the vector at slot 256
                                const f16v re = aie::add(widen(aie::load_v<16>(row + 256)), widen(aie::load_v<16>(row + 768)));
                                const f16v pw = fmul(re, re);
                                p[256] = pw[0];
                            }
                            for (int m = 0; m < MELS; m++)
                                mel[m] = aie::reduce_add(fmul(aie::load_unaligned_v<16>(p + first[m]), aie::load_v<16>(fw + 16 * m)));
                            for (int v = 0; v < MELS / 16; v++) {
                                const f16v lm = vlog(fma(fbc(1.0f), aie::load_v<16>(mel + 16 * v), fbc(16777216.0f)));
                                aie::store_v(out + 16 * v, lm);
                                aie::store_v(st + 16 * v, aie::add(aie::load_v<16>(st + 16 * v), lm));
                                aie::store_v(st + 128 + 16 * v, fma(aie::load_v<16>(st + 128 + 16 * v), lm, lm));
                            }
                        }
                        _lock_release(a_prod_lock);
                    }
                    _lock_release(x_cons_lock);
                }
            float* o = (float*)give_n();
            for (int i = 0; i < 256; i += 16) aie::store_v(o + i, aie::load_v<16>(st + i));
            for (int i = 256; i < BLK_WORDS; i += 16) aie::store_v(o + i, zero);
            _lock_release(n_cons_lock);
        } else if (mode == MODE_NORM) {
            const int T = rtp[1], t0 = rtp[2], SB = rtp[3], P = rtp[4];
            const f16v inv_t = fbc(rtpf[5]), inv_t1 = fbc(rtpf[6]);
            float* s = (float*)scratch;            // [256] the sums
            float* mean = (float*)scratch + 256;   // [128]
            float* inv = (float*)scratch + 384;    // [128] 1 / (std + 1e-5)
            for (int i = 0; i < 256; i += 16) aie::store_v(s + i, zero);
            for (int k = 0; k < P; k++) {
                const float* b = (const float*)take_b();
                for (int i = 0; i < 256; i += 16) aie::store_v(s + i, aie::add(aie::load_v<16>(s + i), aie::load_v<16>(b + i)));
                _lock_release(b_prod_lock);
            }
            for (int v = 0; v < MELS / 16; v++) {
                const f16v s1 = aie::load_v<16>(s + 16 * v), s2 = aie::load_v<16>(s + 128 + 16 * v);
                const f16v mu = fmul(s1, inv_t);
                f16v var = fmul(aie::sub(s2, fmul(s1, mu)), inv_t1);
                const auto pos = aie::gt(var, fbc(1e-30f));
                var = aie::select(fbc(1.0f), var, pos);
                f16v r = aie::invsqrt(var);
                for (int i = 0; i < 2; i++) r = fmul(r, aie::sub(fbc(1.5f), fmul(fmul(fmul(var, fbc(0.5f)), r), r)));
                const f16v sd = aie::select(zero, fmul(var, r), pos);
                const f16v den = aie::add(sd, fbc(1e-5f));
                f16v q = aie::invsqrt(den);
                q = fmul(q, q);
                for (int i = 0; i < 2; i++) q = fmul(q, aie::sub(fbc(2.0f), fmul(den, q)));
                aie::store_v(mean + 16 * v, mu);
                aie::store_v(inv + 16 * v, q);
            }
            for (int u = 0; u < SB; u++) {
                bf16* x = (bf16*)give_x();
                for (int ib = 0; ib < 2; ib++) {
                    const float* a = (const float*)take_a();
                    for (int r = 0; r < 8; r++) {
                        const int t = t0 + 16 * u + 8 * ib + r;
                        bf16* out = x + MELS * (8 * ib + r);
                        for (int v = 0; v < MELS / 16; v++) {
                            const f16v f = fmul(aie::sub(aie::load_v<16>(a + MELS * r + 16 * v), aie::load_v<16>(mean + 16 * v)),
                                                aie::load_v<16>(inv + 16 * v));
                            aie::store_v(out + 16 * v, t < T ? narrow(f) : aie::zeros<bf16, 16>());
                        }
                    }
                    _lock_release(a_prod_lock);
                }
                _lock_release(x_cons_lock);
            }
        }
    }
}
