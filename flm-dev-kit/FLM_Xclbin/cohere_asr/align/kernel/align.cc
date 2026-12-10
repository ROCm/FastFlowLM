// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Cohere Transcribe 2 Nano word alignment on one core: the engine's host aligner (FLM_DLL/detail/cohere_asr_npu/align,
// transformers' CohereAsrV2Processor._align_row) step by step, so that the same logits give the same frames.
//
//   1. CTC frames: each frame's logits (bf16 rows of the word timestamp head) less the frame's largest, for the labels'
//      classes and the blank; the forced alignment's Viterbi pass over the 2 L + 1 states (torchaudio's forced_align:
//      ties and band as its CPU kernel), 16 states per vector, fp32. A frame's back pointers leave as two 16-bit masks
//      per vector (2: from i - 2, 1: from i - 1) in blocks of K frames.
//   2. Back pointers: the blocks come back last first; the path gives each label's span (merge_tokens), each word's
//      first and last spectrogram frame (the anchors).
//   3. Word boundaries (_place_word_boundaries): log-sigmoid scores of the boundary head's logits (the host's float
//      expf / log1pf, as a table over the bf16 codes), the dynamic programme over a window around each anchor in the
//      host's fixed point (64-bit integers, 2^-32 units). The window's back pointers are its running maxima: one bit
//      per position.
//
// One input stream and one output stream of 4 KB elements, ping / pong on each side (iron/align_aie.py). Input, in order:
// the parameters (1 element), the CTC rows (frames x row_len bf16, padded to whole elements), the back pointer blocks
// (last first), the log-sigmoid table, the boundary logits ([valid][2] bf16, 1024 frames per element). Output: the
// back pointer blocks, then the result (and with flags & 1 the last frame's Viterbi row).

#include <aie_api/aie.hpp>
#include <stdint.h>
#include "aie_kernel_utils.h"

// lock ids, as iron/align_aie.py
constexpr int in_prod_lock = 0;
constexpr int in_cons_lock = 1;
constexpr int out_prod_lock = 2;
constexpr int out_cons_lock = 3;

constexpr int EW = 1024;           // 32-bit words per stream element
constexpr int MAX_L = 511;         // labels
constexpr int MAX_S = 2 * MAX_L + 1;
constexpr int SV = 64;             // vectors of 16 states
constexpr int MAX_NC = 512;        // distinct classes, the blank included
constexpr int MAX_W = 252;         // timed words
constexpr int MAX_B = 2 * MAX_W;   // boundaries
constexpr int MAX_WIN = 128;       // positions in a boundary's window (2 window + 1)
constexpr int TAB = 4096;          // log-sigmoid table entries
constexpr float NEG = -1e30f;      // -inf of the Viterbi pass: NEG + any emission is NEG
constexpr int64_t UNREACHABLE = -(1LL << 62);   // the host's

// parameter element, 32-bit words
enum : int {
    P_FRAMES = 0, P_SPLIT, P_L, P_NC, P_W, P_VALID, P_CLASSES, P_ROW_LEN, P_K, P_NB, P_FLAGS, P_WINDOW, P_MIN_DUR,
    P_ELO, P_EHI, P_G_LO, P_G_HI, P_BLANK_D, P_STEP, P_NTAB, P_NBND,
    P_PEN = 32,             // window + 1 int64: penalty * d in fixed point
    P_ARRAYS = P_PEN + 2 * 64,   // int16: lab[L] (distinct index per label), cls[nc] (classes ascending), wlab[W]
};

// result element, 32-bit words
enum : int { R_STATUS = 0, R_W, R_K, R_T, R_R, R_START, R_END, R_WORDS = 8, R_CTC = 8 + 2 * MAX_W, R_CYCLES = 1016 };

namespace {

// scratch, 32-bit words: kept across the phases, then one region per phase
constexpr int K_PEN = 0;                         // 64 int64
constexpr int K_LAB = K_PEN + 128;               // int16 [MAX_L + 1]
constexpr int K_CLS = K_LAB + 256;               // int16 [MAX_NC]
constexpr int K_WLAB = K_CLS + 256;              // int16 [MAX_W + 4]
constexpr int K_ALLOW = K_WLAB + 128;            // uint32 [SV]: states i that may come from i - 2
constexpr int K_SPAN = K_ALLOW + SV;             // int16 [2][MAX_L + 1]
constexpr int K_ANCH = K_SPAN + 512;             // int32 [2 MAX_W]
constexpr int K_END = K_ANCH + 2 * MAX_W;
constexpr int U = (K_END + 15) & ~15;            // phase region
// CTC phase
constexpr int C_ALPHA = U;                       // float [2][SV 16]
constexpr int C_EM = C_ALPHA + 2 * SV * 16;      // float [SV 16]
constexpr int C_VAL = C_EM + SV * 16;            // float bits [MAX_NC]
constexpr int C_END = C_VAL + MAX_NC;
// boundary phase
constexpr int B_TAB = U;                         // float bits [TAB]
constexpr int B_VALUES = B_TAB + TAB;            // int64 [MAX_WIN]
constexpr int B_PREV = B_VALUES + 2 * MAX_WIN;   // int64 [MAX_WIN]: the previous boundary's running maxima
constexpr int B_CACHE = B_PREV + 2 * MAX_WIN;    // int64 [2][MAX_WIN]: scores by column and position mod MAX_WIN
constexpr int B_TAG = B_CACHE + 4 * MAX_WIN;     // int16 [2][MAX_WIN]: their positions (-1: none)
constexpr int B_REC = B_TAG + MAX_WIN;           // per boundary: low | n << 16, 4 words of running-maximum bits
constexpr int REC = 5;
constexpr int B_END = B_REC + REC * MAX_B;
constexpr int SCRATCH_WORDS = (C_END > B_END ? C_END : B_END);
static_assert(SCRATCH_WORDS <= 9632, "scratch: iron/align_aie.py SCRATCH");

/// an element stream's ping / pong buffers: take() waits for the next buffer (acquire), give() hands it back (release)
struct stream {
    int32_t* ping;
    int32_t* pong;
    bool& is_ping;
    int acq, rel;
    int32_t* take() {
        _lock_acquire(acq);
        is_ping = !is_ping;
        return is_ping ? ping : pong;
    }
    void give() { _lock_release(rel); }
};

inline float as_float(uint32_t u) {
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}
inline uint32_t as_bits(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    return u;
}

/// a float in the placement's fixed point (the host's placement_fixed): score 2^32 to nearest even, |score| < 2^16
inline int64_t fixed(uint32_t u) {
    const int e = (int)((u >> 23) & 0xFF);
    if (e == 0) return 0;
    if (e >= 127 + 16) return u >> 31 ? -(1LL << 48) : (1LL << 48);
    const int64_t m = (int64_t)((u & 0x7FFFFF) | 0x800000);
    const int shift = e - 150 + 32;
    int64_t v;
    if (shift >= 0) {
        v = m << shift;
    } else if (shift < -25) {
        v = 0;
    } else {
        const int64_t q = m >> -shift, r = m & ((1LL << -shift) - 1), h = 1LL << (-shift - 1);
        v = q + (r > h || (r == h && (q & 1)));
    }
    return u >> 31 ? -v : v;
}

/// the host's logsigmoid, min(x, 0) - log1pf(expf(-|x|)) in float, in fixed point. g = log1pf(expf(-|x|)) from the
/// table (exponents elo..ehi of |x|, constants g_lo / g_hi outside). x - g is the vector unit's fp32 subtraction (IEEE,
/// subnormals flushed: a subnormal g only comes with x <= -87, where x - g rounds to x either way).
inline int64_t logsigmoid(uint16_t x, const uint32_t* tab, int elo, int ehi, uint32_t g_lo, uint32_t g_hi) {
    const uint32_t mag = x & 0x7FFF, ex = mag >> 7;
    const uint32_t g = (int)ex < elo ? g_lo : (int)ex > ehi ? g_hi : tab[((ex - elo) << 7) | (mag & 127)];
    if (!(x & 0x8000) || mag == 0) return -fixed(g);   // 0 - g
    return fixed(as_bits(as_float((uint32_t)x << 16) - as_float(g)));
}

/// the latest position j <= l of the window whose value was a running maximum (bit j of the record)
inline int last_max(const uint32_t* bits, int l) {
    for (int w = l >> 5; w >= 0; w--) {
        uint32_t b = bits[w];
        if (w == (l >> 5)) b &= (l & 31) == 31 ? 0xFFFFFFFFu : ((2u << (l & 31)) - 1);
        if (b) return (w << 5) + 31 - __builtin_clz(b);
    }
    return 0;
}

}  // namespace

extern "C" {

void align(int32_t* in_ping, int32_t* in_pong, int32_t* out_ping, int32_t* out_pong, int32_t* scratch) {
    // Peano's loader does not zero .bss: the ping / pong selectors live in .data
    AIE_PERSIST_ZERO static bool is_in_ping = false;
    AIE_PERSIST_ZERO static bool is_out_ping = false;
    stream in{in_ping, in_pong, is_in_ping, in_cons_lock, in_prod_lock};      // filled by the DMA, read here
    stream out{out_ping, out_pong, is_out_ping, out_prod_lock, out_cons_lock};  // filled here, sent by the DMA

    // ---- parameters
    const int32_t* p = in.take();
    const int frames = p[P_FRAMES], split = p[P_SPLIT], L = p[P_L], nc = p[P_NC], W = p[P_W], valid = p[P_VALID];
    const int classes = p[P_CLASSES], row_len = p[P_ROW_LEN], K = p[P_K], nb = p[P_NB], flags = p[P_FLAGS];
    const int window = p[P_WINDOW], min_duration = p[P_MIN_DUR], elo = p[P_ELO], ehi = p[P_EHI];
    const uint32_t g_lo = p[P_G_LO], g_hi = p[P_G_HI];
    const int blank_d = p[P_BLANK_D], step = p[P_STEP], ntab = p[P_NTAB], nbnd = p[P_NBND];
    const int64_t* pen = (const int64_t*)(scratch + K_PEN);
    int16_t* lab = (int16_t*)(scratch + K_LAB);
    int16_t* cls = (int16_t*)(scratch + K_CLS);
    int16_t* wlab = (int16_t*)(scratch + K_WLAB);
    {
        const int32_t* pp = p + P_PEN;
        for (int i = 0; i < 2 * (window + 1); i++) scratch[K_PEN + i] = pp[i];
        const int16_t* a = (const int16_t*)(p + P_ARRAYS);
        for (int i = 0; i < L; i++) lab[i] = a[i];
        for (int i = 0; i < nc; i++) cls[i] = a[L + i];
        for (int i = 0; i < W; i++) wlab[i] = a[L + nc + i];
    }
    in.give();
    // phase ends (CTC pass, path, table, placement), cycles from here: Timer_Low when the debug call opened the
    // processor bus (flags & 1), else 0
    auto cycles = [flags] { return flags & 1 ? (uint32_t)read_tm(0x340F8) : 0u; };
    uint32_t cyc[4];
    const uint32_t c0 = cycles();

    const int S = 2 * L + 1, nvec = (S + 15) >> 4, T = frames * split;
    int R = 0;
    for (int i = 1; i < L; i++) R += lab[i] == lab[i - 1];
    uint32_t* allow = (uint32_t*)(scratch + K_ALLOW);
    for (int v = 0; v < nvec; v++) {
        uint32_t m = 0;
        for (int l = 0; l < 16; l++) {
            const int i = 16 * v + l;
            if (i < S && (i & 1) && i != 1 && lab[i >> 1] != lab[(i >> 1) - 1]) m |= 1u << l;
        }
        allow[v] = m;
    }

    // ---- 1. CTC frames and the Viterbi pass
    float* alpha[2] = {(float*)(scratch + C_ALPHA), (float*)(scratch + C_ALPHA + SV * 16)};
    float* em = (float*)(scratch + C_EM);
    uint32_t* val = (uint32_t*)(scratch + C_VAL);
    const aie::vector<float, 16> negv = aie::broadcast<float, 16>(NEG);
    const aie::vector<int32_t, 16> iota(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    int start = T - (L + R) > 0 ? 0 : 1, end = S == 1 ? 1 : 2;
    const int16_t* elem = nullptr;   // the input element being read and the bf16 offset in it
    int off = 2 * EW;
    int32_t* ob = nullptr;           // the output element being filled
    for (int f = 0; f < frames; f++) {
        // the row's largest of the first `classes` logits, and the classes' logits as fp32 bits
        // in pieces up to the input element's end: the vectors' maximum (a pipelined loop), then the classes' logits
        aie::vector<bfloat16, 32> vmax = aie::broadcast<bfloat16, 32>((bfloat16)-3.0e38f);
        int ptr = 0;
        for (int c0 = 0; c0 < row_len;) {
            if (off == 2 * EW) {
                if (elem) in.give();
                elem = (const int16_t*)in.take();
                off = 0;
            }
            const int len = row_len - c0 < 2 * EW - off ? row_len - c0 : 2 * EW - off;   // a multiple of 32
            const int full = classes - c0 >= len ? len : classes > c0 ? (classes - c0) & ~31 : 0;
            const bfloat16* xp = (const bfloat16*)(elem + off);
            AIE_PREPARE_FOR_PIPELINING
            for (int i = 0; i < full; i += 32) vmax = aie::max(vmax, aie::load_v<32>(xp + i));
            if (full < len && c0 + full < classes) {   // the vector holding the last class
                const int keep = classes - c0 - full;
                const aie::vector<bfloat16, 32> x = aie::load_v<32>(xp + full);
                vmax = aie::max(vmax, aie::select(aie::broadcast<bfloat16, 32>((bfloat16)-3.0e38f), x,
                                                  aie::mask<32>::from_uint32((1u << keep) - 1)));
            }
            while (ptr < nc && cls[ptr] < c0 + len) {
                val[ptr] = (uint32_t)(uint16_t)elem[off + cls[ptr] - c0] << 16;
                ptr++;
            }
            off += len;
            c0 += len;
        }
        const bfloat16 mb = aie::reduce_max(vmax);
        uint16_t mbits;
        __builtin_memcpy(&mbits, &mb, 2);
        const float mx = as_float((uint32_t)mbits << 16);   // bf16 -> fp32, exact
        const aie::vector<float, 16> mxv = aie::broadcast<float, 16>(mx);
        for (int k = 0; k < nc; k += 16) {
            aie::vector<float, 16> v = aie::load_v<16>((const float*)(val + k));
            aie::store_v((float*)(val + k), aie::sub(v, mxv));
        }
        // emission per state: the blank on even states, the label's class on odd ones
        const uint32_t eb = val[blank_d];
        uint32_t* emu = (uint32_t*)em;
        for (int i = 0; i < 16 * nvec; i += 2) emu[i] = eb;
        for (int j = 0; j < L; j++) emu[2 * j + 1] = val[lab[j]];
        for (int i = 2 * L + 1; i < 16 * nvec; i++) emu[i] = eb;

        for (int s = 0; s < split; s++) {
            const int t = f * split + s;
            if (t % K == 0) ob = out.take();
            uint32_t* bp = (uint32_t*)ob + (t % K) * nvec;
            float* cur = alpha[t & 1];
            if (t == 0) {
                for (int v = 0; v < SV; v++) aie::store_v(cur + 16 * v, negv);
                for (int i = start; i < end; i++) cur[i] = em[i];
                for (int v = 0; v < nvec; v++) bp[v] = 0;
            } else {
                if (T - t <= L + R) {
                    if ((start & 1) && ((start >> 1) + 1 >= L || lab[start >> 1] != lab[(start >> 1) + 1])) start++;
                    start++;
                }
                if (t <= L + R) {
                    if (!(end & 1) && end < 2 * L && lab[(end >> 1) - 1] != lab[end >> 1]) end++;
                    end++;
                }
                const int endc = end < S ? end : S;
                const aie::vector<int32_t, 16> lo = aie::broadcast<int32_t, 16>(start), hi = aie::broadcast<int32_t, 16>(endc);
                const float* prev = alpha[(t - 1) & 1];
                aie::vector<float, 16> P = negv;
                for (int v = 0; v < nvec; v++) {
                    const aie::vector<float, 16> A = aie::load_v<16>(prev + 16 * v);
                    const aie::vector<float, 16> x1 = aie::shuffle_up_fill(A, P, 1);
                    const aie::vector<float, 16> x2 =
                        aie::select(negv, aie::shuffle_up_fill(A, P, 2), aie::mask<16>::from_uint32(allow[v]));
                    // torchaudio: x2 if it beats both, else x1 if it beats both, else x0
                    const aie::mask<16> c2 = aie::gt(x2, x1) & aie::gt(x2, A);
                    const aie::mask<16> c1 = aie::gt(x1, A) & aie::gt(x1, x2);
                    aie::vector<float, 16> r = aie::select(aie::select(A, x1, c1), x2, c2);
                    r = aie::add(r, aie::load_v<16>(em + 16 * v));
                    const aie::vector<int32_t, 16> idx = aie::add(iota, aie::broadcast<int32_t, 16>(16 * v));
                    const aie::mask<16> band = aie::ge(idx, lo) & aie::lt(idx, hi);
                    aie::store_v(cur + 16 * v, aie::select(negv, r, band));
                    bp[v] = (c1.to_uint32() << 16) | c2.to_uint32();
                    P = A;
                }
                for (int v = nvec; v < SV; v++) aie::store_v(cur + 16 * v, negv);
            }
            if (t % K == K - 1 || t == T - 1) out.give();
        }
    }
    if (elem) in.give();
    cyc[0] = cycles() - c0;

    // ---- 2. the path, last frame first
    const float* last = alpha[(T - 1) & 1];
    int k = S > 1 && !(last[S - 1] > last[S - 2]) ? S - 2 : S - 1;
    const int k_end = k;
    int16_t* span_s = (int16_t*)(scratch + K_SPAN);
    int16_t* span_e = span_s + MAX_L + 1;
    for (int j = 0; j < L; j++) span_e[j] = -1;
    int32_t* res = nullptr;
    if (flags & 1) {   // debug: the last frame's Viterbi row, before the phase region is reused
        res = out.take();
        for (int i = 0; i < EW; i++) res[i] = i < S ? (int32_t)as_bits(last[i]) : 0;
    }
    for (int blk = nb - 1; blk >= 0; blk--) {
        const uint32_t* b = (const uint32_t*)in.take();
        const int t_hi = (blk + 1) * K < T ? (blk + 1) * K : T;
        for (int t = t_hi - 1; t >= blk * K; t--) {
            if (k & 1) {
                const int j = k >> 1;
                if (span_e[j] < 0) span_e[j] = t + 1;
                span_s[j] = t;
            }
            const uint32_t w = b[(t - blk * K) * nvec + (k >> 4)];
            const int lane = k & 15;
            k -= (w >> lane) & 1 ? 2 : ((w >> (16 + lane)) & 1 ? 1 : 0);
        }
        in.give();
    }
    if (res) out.give();
    // each word's first and last spectrogram frame
    int32_t* anch = scratch + K_ANCH;
    for (int w = 0, k0 = 0; w < W; w++) {
        anch[2 * w] = span_s[k0] * step;
        k0 += wlab[w];
        anch[2 * w + 1] = span_e[k0 - 1] * step;
    }

    cyc[1] = cycles() - c0;

    // ---- 3. word boundaries
    uint32_t* tab = (uint32_t*)(scratch + B_TAB);
    for (int e = 0; e < ntab; e++) {
        const int32_t* src = in.take();
        for (int i = 0; i < EW && e * EW + i < TAB; i++) tab[e * EW + i] = src[i];
        in.give();
    }
    cyc[2] = cycles() - c0;
    int64_t* values = (int64_t*)(scratch + B_VALUES);
    int64_t* prev_best = (int64_t*)(scratch + B_PREV);
    int64_t* cache = (int64_t*)(scratch + B_CACHE);
    int16_t* tag = (int16_t*)(scratch + B_TAG);
    for (int i = 0; i < 2 * MAX_WIN; i++) tag[i] = -1;
    int32_t* rec = scratch + B_REC;
    const int P = valid + 1, B = 2 * W;
    // the boundary logits arrive 1024 frames per element; at most two are held
    const int16_t* hp[2] = {nullptr, nullptr};
    int hq[2] = {0, 0}, n_held = 0, next_q = 0;
    auto need = [&](int qlo, int qhi) {
        while (n_held > 0 && hq[0] < qlo) {
            in.give();
            hp[0] = hp[1];
            hq[0] = hq[1];
            n_held--;
        }
        while (next_q <= qhi) {
            const int16_t* e = (const int16_t*)in.take();
            if (next_q < qlo) {
                in.give();
            } else {
                hp[n_held] = e;
                hq[n_held] = next_q;
                n_held++;
            }
            next_q++;
        }
    };
    // a position's score, once per column while the windows around it last (a window has fewer than MAX_WIN positions)
    auto score_at = [&](int pos, int col) {
        const int slot = col * MAX_WIN + (pos & (MAX_WIN - 1));
        if (tag[slot] == pos) return cache[slot];
        const int q = pos < valid ? pos : valid - 1;
        const int16_t* e = hq[0] == (q >> 10) ? hp[0] : hp[1];
        const int64_t v = logsigmoid((uint16_t)e[2 * (q & 1023) + col], tab, elo, ehi, g_lo, g_hi);
        cache[slot] = v;
        tag[slot] = (int16_t)pos;
        return v;
    };
    bool feasible = true;
    int prev_low = 0, prev_n = 0;
    for (int b = 0; b < B && feasible; b++) {
        const int anchor = anch[b];
        const int low = anchor - window > 0 ? anchor - window : 0;
        const int high = anchor + window < P - 1 ? anchor + window : P - 1;
        if (low > high) {
            feasible = false;
            break;
        }
        const int n = high - low + 1;
        need((low < valid ? low : valid - 1) >> 10, (high < valid ? high : valid - 1) >> 10);
        const int col = b & 1;
        const int gap = b & 1 ? min_duration : 0;
        const int prev_last = prev_low + prev_n - 1;
        for (int j = 0; j < n; j++) {
            const int pos = low + j;
            const int d = pos > anchor ? pos - anchor : anchor - pos;
            if (b == 0) {
                values[j] = score_at(pos, col) - pen[d];
            } else {
                const int latest = (pos - gap < prev_last ? pos - gap : prev_last) - prev_low;
                const int64_t bst = latest >= 0 ? prev_best[latest] : UNREACHABLE;
                values[j] = bst > UNREACHABLE / 2 ? score_at(pos, col) - pen[d] + bst : UNREACHABLE;
            }
        }
        int64_t top = values[0];
        for (int j = 1; j < n; j++)
            if (top < values[j]) top = values[j];
        if (top < UNREACHABLE / 2) {
            feasible = false;
            break;
        }
        int32_t* r = rec + REC * b;
        r[0] = low | n << 16;
        uint32_t* bits = (uint32_t*)(r + 1);
        bits[0] = bits[1] = bits[2] = bits[3] = 0;
        int64_t run = values[0];
        bits[0] = 1;
        prev_best[0] = run;
        for (int j = 1; j < n; j++) {
            if (values[j] >= run) {
                bits[j >> 5] |= 1u << (j & 31);
                run = values[j];
            }
            prev_best[j] = run;
        }
        prev_low = low;
        prev_n = n;
    }
    while (n_held > 0) {
        in.give();
        n_held--;
    }
    while (next_q < nbnd) {
        in.take();
        in.give();
        next_q++;
    }

    cyc[3] = cycles() - c0;

    // ---- the result
    int32_t* o = out.take();
    for (int i = 0; i < 4; i++) o[R_CYCLES + i] = cyc[i];
    o[R_STATUS] = feasible ? 0 : 1;
    o[R_W] = W;
    o[R_K] = k_end;
    o[R_T] = T;
    o[R_R] = R;
    o[R_START] = start;
    o[R_END] = end;
    for (int i = 0; i < 2 * W; i++) o[R_CTC + i] = anch[i];
    if (feasible) {
        // the last boundary's best position (the first of equal values), then back through the running maxima
        int m = 0;
        for (int j = 1; j < prev_n; j++)
            if (values[m] < values[j]) m = j;
        int position = prev_low + m;
        o[R_WORDS + B - 1] = position;
        for (int b = B - 1; b > 0; b--) {
            const int32_t* rb = rec + REC * (b - 1);
            const int gap = b & 1 ? min_duration : 0;
            const int pl = rb[0] & 0xFFFF, pn = rb[0] >> 16;
            const int latest = (position - gap < pl + pn - 1 ? position - gap : pl + pn - 1) - pl;
            position = pl + (latest >= 0 ? last_max((const uint32_t*)(rb + 1), latest) : 0);
            o[R_WORDS + b - 1] = position;
        }
    } else {
        for (int i = 0; i < 2 * W; i++) o[R_WORDS + i] = anch[i];
    }
    out.give();
}

}  // extern "C"
