// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_decode.cpp
/// \brief npu_decode: the decode token's matrix products on the overlay of FLM_Xclbin/Qwen4/decode_layer
/// \note The overlay (kernel/decode_core.cc, kernel/hub.cc, iron/decode_aie.py):
///         channel c = shim MM2S/S2MM channel c / 8 of column c % 8, feeding one stream core; channel 8 also runs
///         the top-k. A core takes tasks from its stream: a header unit (op, args, then x from byte X_OFF) and the
///         task's weight units; it writes 96-float y units back.
///         OP_GEMV_Q8: G groups of nb Q8 half blocks (16 rows) over nc column blocks, weights [g][cb][b]; y unit g
///         = rows 16 b + i of group g.
///         The hub (core (5, 0)) runs the MoE's expert step: after the router (OP_DOT) and the top-k it points four
///         spare BDs of every column at the chosen experts' weights and pushes them; it reads the experts' device
///         addresses from shim 0's BDs 12 and 14, which the run's sequence points at run arguments 2 and 3.
///       A dense product is one round: its column blocks split S ways (nc <= 16 per task), the 16 / S channels of
///       a split each take G groups of nb units (one task), every channel the same shape. A product of several
///       matrices stacks their rows (in_proj: qkv | z | alpha | beta, or q | k | v).
///       Two rounds can chain inside one run (OP_YX): the first writes its y to Impl::yh, the second's header unit is
///       followed by those y units, and the cores sum the splits and make the second's x themselves: an mHC mixer
///       (down, then up on silu(down x); the 1 / HC is folded into the down weights) and the shared expert (gate |
///       up, then down on silu(gate) up, around the MoE). Q4M_NPU_UNFUSED=1: separate runs, the glue on the host.
#include "qwen4_moe_decode.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>
#include <thread>
#include <vector>
#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "npu_utils/npu_utils.hpp"
#include "npu_utils/runtime_wait.hpp"

namespace q4m {
namespace {

using clk = std::chrono::steady_clock;
#ifdef FLM_USE_HRX
using run_t = hrx::run;
#else
using run_t = xrt::run;
#endif

constexpr int UNIT = 4736, X_OFF = 128, Y_UNIT = 96;
constexpr size_t Y_BYTES = Y_UNIT * sizeof(float);
constexpr int CH = 16;
constexpr int OP_EXPERT = 3, OP_DOT = 4, OP_TOPK = 5, OP_GEMV_Q8 = 8, OP_YX = 9;
// header word 0 | PACKED (OP_GEMV_Q8, OP_YX): the weight BD streams the Q8_0 half blocks without their padding, Q8_WORDS
// of every UNIT / 4 words (d0 544, d1 2 x 544, d2 stride UNIT / 4), filled up to whole units; its reads pass the round's
// last unit by up to PK_SLACK, which every weight buffer has
constexpr int PACKED = 0x100, Q8_WORDS = 1088;
constexpr size_t PK_SLACK = 2 * UNIT;
constexpr int X_BYTES = 8192;   // a core's x buffer (OP_YX reads the first round's y into it)
constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
const npu_tiles HUB = get_tile(5, 0);

// Drop clean file-backed mmap pages of a weight tensor from this process's page
// tables once its bytes have been packed into NPU BOs. On Linux, leaving ~20 GB
// of unused model.q4nx pages in VmRSS causes large RSS swings when the kernel
// reclaims clean file pages under memory pressure and a later model reload
// faults them back in (tripping pressure/hammer's RSS growth guard).
void release_qmat_pages(const qmat& m) {
#ifndef _WIN32
    if (!m.data || m.N <= 0 || m.K <= 0) return;
    const size_t bytes = (size_t)m.row_blocks() * (size_t)m.col_blocks() * m.block_bytes();
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    const uintptr_t p = reinterpret_cast<uintptr_t>(m.data);
    // Align inward so we never touch an adjacent small tensor sharing a page boundary.
    const uintptr_t start = (p + page - 1) & ~(uintptr_t)(page - 1);
    const uintptr_t end = (p + bytes) & ~(uintptr_t)(page - 1);
    if (end > start) madvise(reinterpret_cast<void*>(start), end - start, MADV_DONTNEED);
#else
    (void)m;
#endif
}
constexpr uint32_t HUB_ARGS = 0x8200, HUB_START_LOCK = 0x1F000 + 16 * 10;
constexpr size_t GU_HALF = (size_t)8 * 8 * 2 * UNIT;   // an expert half's gate_up units: [g 8][cb 8][gate, up]
constexpr size_t DN_HALF = (size_t)16 * 2 * 2 * UNIT;  // its down units: [g 16][cb 2][2 row blocks]
constexpr int WAIT_MS = 5000;

// io buffer (run argument 0): headers, then y
constexpr size_t HDR = 0;                      // a dense round's headers: split s at s xu units (<= 4 units)
constexpr size_t R_HDR = 4 * UNIT;             // router: OP_DOT, x hi + lo (2 units)
constexpr size_t T_HDR = 6 * UNIT;             // top-k
constexpr size_t E_HDR = 7 * UNIT;             // experts: x hi
constexpr size_t RY = 8 * UNIT;                // router logits, 2 units (the top-k reads them back)
constexpr size_t TY = 10 * UNIT;               // top-k: int32 ids[8], float weights[8]
constexpr size_t EY = TY + Y_BYTES;            // experts: slot e, half r at (e + 8 r) 16 y units
constexpr size_t U_HDR = EY + 16 * 16 * Y_BYTES;   // mHC up round: OP_YX (1 unit, the same for every mixer)
constexpr size_t V_HDR = U_HDR + UNIT;         // shared expert down round: OP_YX (glu)
constexpr size_t YD = V_HDR + UNIT;            // a dense round's y: channel c's G units at c G (a chained run's first
                                               // round's at Impl::yh, past the second's)

// persistent decode (hub args[15] = 4): the command block (an OP_TOPK poll unit) the hub reads through core (0, 4):
//   [4] sequence number, [5] entries n, [6] kind, [8 ..] entries {ctl, words, addr lo, addr hi}, [1151] the number again
// ctl: column [2:0], channel bit 3, E_S2MM, BD [8:5], E_EXPERT (plus the column's routed expert times 8 words),
// E_ROUTE (route the top-k the earlier entries started), E_PACK / E_LIN (the BD's dimensions to packed Q8_0 half blocks /
// back to linear). Column 0's BDs 6 / 7 / 10 are the poll, the end's sink header and its y (with the run's token); BD 11
// the top-k's y.
constexpr uint32_t E_S2MM = 1u << 4, E_EXPERT = 1u << 10, E_ROUTE = 1u << 11, E_PACK = 1u << 12, E_LIN = 1u << 13, K_END_SINK = 2;
constexpr int CMD_SEQ = 4, CMD_N = 5, CMD_KIND = 6, CMD_E = 8, CMD_SEQ_END = 1151, MAX_E = 160;
constexpr uint32_t P_POLL_BD = 6, P_SINK_BD = 7, P_TOK_BD = 10, P_TOPK_BD = 11;
constexpr uint32_t SENT = 0xFFFFFFFFu;   // the host's mark in a phase's last y words, which the y overwrites
constexpr int OP_SINK = 1;

npu_it_channel chn(int r) { return r ? it_channel_1 : it_channel_0; }
uint32_t pctl(int col, int ch, uint32_t bd, uint32_t flags = 0) { return (uint32_t)col | (uint32_t)ch << 3 | bd << 5 | flags; }

/// \brief write back (and evict) n bytes at p, so the NPU reads them / the next read sees its writes
void flush_lines(const void* p, size_t n) {
    for (size_t i = 0; i < n; i += 64) _mm_clflush((const char*)p + i);
    _mm_clflush((const char*)p + n - 1);
    _mm_mfence();
}

u16 f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return (u16)(u >> 16);
}
float bf2f(u16 v) {
    const uint32_t u = (uint32_t)v << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
/// \brief y[i] = f2bf(x[i]) for i in [0, n), 16 at a time (the same rounding)
void f2bf_n(const float* x, u16* y, int n) {
    int i = 0;
    for (const __m512i one = _mm512_set1_epi32(1), half = _mm512_set1_epi32(0x7FFF); i + 16 <= n; i += 16) {
        const __m512i u = _mm512_loadu_si512(x + i);
        const __m512i r = _mm512_add_epi32(u, _mm512_add_epi32(half, _mm512_and_si512(_mm512_srli_epi32(u, 16), one)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), _mm512_cvtepi32_epi16(_mm512_srli_epi32(r, 16)));
    }
    for (; i < n; i++) y[i] = f2bf(x[i]);
}
// clamped like the host model's: exp(-v) overflows past 88, and -ffast-math makes v / inf a NaN
float silu(float v) { return v / (1.0f + std::exp(-std::clamp(v, -80.0f, 80.0f))); }
float sigmoid(float v) { return 1.0f / (1.0f + std::exp(-std::clamp(v, -80.0f, 80.0f))); }

/// \brief rows 16 h .. 16 h + 15 of a q4nx Q8_0 block (d bf16 [g 8][row 32], q int8 [col 256][row 32]) as one unit
///        of the kernel: d bf16 [g 8][row 16] (times ds, a power of 2: exact), then q [hp 2][kt 32][r 8][k 8] (row
///        8 hp + r, column 8 kt + k), zeros
void q8_to_npu(u8* dst, const u8* src, int h, float ds) {
    for (int g = 0; g < 8; g++)
        for (int i = 0; i < 16; i++) {
            u16 d;
            std::memcpy(&d, src + 2 * (g * 32 + 16 * h + i), 2);
            if (ds != 1.0f) d = f2bf(bf2f(d) * ds);
            std::memcpy(dst + 2 * (16 * g + i), &d, 2);
        }
    for (int hp = 0; hp < 2; hp++)
        for (int kt = 0; kt < 32; kt++)
            for (int r = 0; r < 8; r++) {
                const int row = 16 * h + 8 * hp + r;
                u8* d = dst + 256 + 2048 * hp + 64 * kt + 8 * r;
                for (int k = 0; k < 8; k++) d[k] = src[512 + (8 * kt + k) * 32 + row];
            }
    std::memset(dst + 4352, 0, UNIT - 4352);
}

/// \brief one Q4_K block (scales u8 [8 g][32 row], mins likewise, qs [256 col][16 B] with row 2i in the low nibble of
///        byte i, S bf16 [32], M bf16 [32]) into the kernel's order: the same 4736 bytes as scales u8 [H][par][g][r],
///        mins likewise, qs [H][par][kt 32][r 8][k 8] nibbles (low first, col = 8 kt + k), S bf16 [H][par][r], M
///        likewise; row = 16 H + 2 r + par
void q4k_to_npu(u8* dst, const u8* src) {
    for (int H = 0; H < 2; H++)
        for (int par = 0; par < 2; par++) {
            const int hp = 2 * H + par;
            for (int r = 0; r < 8; r++) {
                const int row = 16 * H + 2 * r + par;
                for (int g = 0; g < 8; g++) {
                    dst[hp * 64 + g * 8 + r] = src[g * 32 + row];
                    dst[256 + hp * 64 + g * 8 + r] = src[256 + g * 32 + row];
                }
                std::memcpy(dst + 4608 + hp * 16 + 2 * r, src + 4608 + 2 * row, 2);
                std::memcpy(dst + 4672 + hp * 16 + 2 * r, src + 4672 + 2 * row, 2);
            }
        }
    for (int H = 0; H < 2; H++)
        for (int kt = 0; kt < 32; kt++) {
            u8* d0 = dst + 512 + 2048 * H + 32 * kt;   // par 0
            u8* d1 = d0 + 1024;                        // par 1
            for (int r = 0; r < 8; r++)
                for (int k = 0; k < 8; k += 2) {
                    // byte 8 H + r of a column: row 16 H + 2 r (low nibble), 16 H + 2 r + 1 (high)
                    const u8 a = src[512 + (8 * kt + k) * 16 + 8 * H + r], b = src[512 + (8 * kt + k + 1) * 16 + 8 * H + r];
                    d0[(r * 8 + k) / 2] = (u8)((a & 0x0F) | (b << 4));
                    d1[(r * 8 + k) / 2] = (u8)((a >> 4) | (b & 0xF0));
                }
        }
}

/// \brief the shape of a dense round and where its weights sit in their buffer
struct round_t {
    int K = 0;       // columns
    int U = 0;       // 16-row units of the stacked rows
    int S = 1;       // column splits
    int nc = 0;      // column blocks per task
    int nb = 0;      // units per group
    int G = 0;       // groups per channel
    int xu = 0;      // header units per split
    size_t w_off = 0, w_ch = 0;   // bytes: channel c's weights at w_off + c w_ch
    bool pk = true;               // the weights streamed packed (PACKED); else padded, the persistent run on BD 12 + channel

    int rows() const { return 16 * U; }
    int cps() const { return CH / S; }
    size_t bytes() const { return CH * w_ch; }
    size_t y_bytes() const { return (size_t)CH * G * Y_BYTES; }
    size_t hdr_bytes() const { return (size_t)S * xu * UNIT; }
    /// \brief the packed weight BD's length (words): a channel's G nc nb half blocks, up to whole units
    uint32_t pk_words() const {
        const int64_t n = (int64_t)G * nc * nb * Q8_WORDS, u = UNIT / 4;
        return (uint32_t)((n + u - 1) / u * u);
    }
    uint32_t w_words() const { return pk ? pk_words() : (uint32_t)(w_ch / 4); }
};

/// \brief the round of the stacked matrices (rows N, all K columns) at byte w_off: nb and G minimize the streamed
///        units plus one per group (a group's y and x pass), ties to the larger nb; force_nb > 0: that nb; force_S > 0:
///        at least that many splits
round_t plan(int N, int K, size_t w_off, int force_nb = 0, int force_S = 0) {
    if (N % 32 || K % 256) throw std::runtime_error("qwen4_moe npu: a dense product of " + std::to_string(N) + " x " + std::to_string(K));
    round_t r;
    r.K = K;
    r.U = N / 16;
    const int cols = K / 256;
    r.S = std::max((cols + 15) / 16, force_S);
    while (cols % r.S || CH % r.S) r.S++;
    r.nc = cols / r.S;
    const int per = (r.U + r.cps() - 1) / r.cps();
    int best = 1 << 30;
    for (int nb = 1; nb <= 6; nb++) {
        const int G = (per + nb - 1) / nb, cost = G * (nb + 1);
        if (force_nb ? nb == force_nb : cost <= best) { best = cost; r.nb = nb; r.G = G; }
    }
    r.xu = (X_OFF + r.nc * 512 + UNIT - 1) / UNIT;
    r.w_off = w_off;
    r.w_ch = (size_t)r.G * r.nc * r.nb * UNIT;
    if (!force_S && r.S * r.xu * UNIT > (int)R_HDR) throw std::runtime_error("qwen4_moe npu: dense headers overflow");
    return r;
}

int rows_of(std::initializer_list<qmat> parts) {
    int n = 0;
    for (const qmat& q : parts) n += q.N;
    return n;
}

/// \brief the weights of a round into its buffer: the stacked Q8_0 matrices parts (times ds), zero units past their
///        rows
void pack(const round_t& r, const std::vector<qmat>& parts, u8* base, float ds = 1.0f, bool parallel = true) {
    int rows = 0;
    for (const qmat& q : parts) {
        if (q.fmt != qfmt::q80 || q.K != r.K || !q.data) throw std::runtime_error("qwen4_moe npu: a dense weight is not Q8_0 of the planned shape");
        rows += q.N;
    }
    if (rows != r.rows()) throw std::runtime_error("qwen4_moe npu: dense rows do not match the plan");
    std::vector<int> first(parts.size() + 1, 0);   // the first unit of each part
    for (size_t p = 0; p < parts.size(); p++) first[p + 1] = first[p] + parts[p].N / 16;
    const int64_t n = (int64_t)CH * r.G * r.nc * r.nb;
    par_for(n, [&](int64_t i) {
        const int b = (int)(i % r.nb), cb = (int)(i / r.nb % r.nc), g = (int)(i / ((int64_t)r.nb * r.nc) % r.G);
        const int c = (int)(i / ((int64_t)r.nb * r.nc * r.G));
        const int s = c / r.cps(), u = ((c % r.cps()) * r.G + g) * r.nb + b;
        u8* dst = base + r.w_off + c * r.w_ch + (((size_t)g * r.nc + cb) * r.nb + b) * UNIT;
        if (u >= r.U) { std::memset(dst, 0, UNIT); return; }
        size_t p = 0;
        while (u >= first[p + 1]) p++;
        const int lu = u - first[p];
        q8_to_npu(dst, parts[p].block(lu / 2, s * r.nc + cb), lu % 2, ds);
    }, parallel);
}

/// \brief y[rows] from the round's y units (splits summed), channel c's at c ch_units units (0: G)
void gather(const round_t& r, const float* Yf, float* y, int ch_units = 0) {
    const size_t cu = ch_units ? ch_units : r.G;
    if (r.S > 1) std::fill(y, y + r.rows(), 0.0f);
    for (int c = 0; c < CH; c++)
        for (int g = 0; g < r.G; g++)
            for (int b = 0; b < r.nb; b++) {
                const int u = ((c % r.cps()) * r.G + g) * r.nb + b;
                if (u >= r.U) continue;
                const float* src = Yf + (c * cu + g) * Y_UNIT + 16 * b;
                float* dst = y + 16 * u;
                if (r.S > 1) for (int i = 0; i < 16; i++) dst[i] += src[i];
                else std::memcpy(dst, src, 16 * sizeof(float));
            }
}

/// \brief the round's commands: per channel its y (at y_off), its header (the split's x; yx: the one OP_YX unit at
///        yx_hdr, then yx units of the first round's y at yh), its weights (run argument 1); then wait for every
///        channel's y
void seq_round(npu_sequence* seq, const round_t& r, size_t y_off = YD, int yx = 0, size_t yx_hdr = 0, size_t yh = 0) {
    for (int c = 0; c < CH; c++) {
        const int col = c % 8, rr = c / 8, s = c / r.cps();
        seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(8 + rr), chn(rr), {0, 0, 0, (uint32_t)((y_off + c * r.G * Y_BYTES) / 4)},
                               {1, 1, 1, (uint32_t)(r.G * Y_UNIT)}, {0, 0, 0, 1});
        if (yx) {
            seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(2 * rr), chn(rr), {0, 0, 0, (uint32_t)yx_hdr}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1});
            seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(4 + rr), chn(rr), {0, 0, 0, (uint32_t)yh}, {1, 1, 1, (uint32_t)(yx * UNIT)},
                                   {0, 0, 0, 1});
        } else {
            seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(2 * rr), chn(rr), {0, 0, 0, (uint32_t)(HDR + (size_t)s * r.xu * UNIT)},
                                   {1, 1, 1, (uint32_t)(r.xu * UNIT)}, {0, 0, 0, 1});
        }
        // packed: the dimensions (d2's size a placeholder, the shim has none), then the length and the push by hand
        const uint32_t bd = 2 * rr + 1;
        if (!r.pk) {
            seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[col], npu_bd_id(bd), chn(rr), {0, 0, 0, (uint32_t)(r.w_off + c * r.w_ch)},
                                   {1, 1, 1, (uint32_t)r.w_ch}, {0, 0, 0, 1});
            continue;
        }
        seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[col], npu_bd_id(bd), chn(rr), {0, 0, 0, (uint32_t)(r.w_off + c * r.w_ch)},
                               {1, 2, 2, (uint32_t)(Q8_WORDS * 2)}, {0, (uint32_t)UNIT, (uint32_t)(Q8_WORDS * 2), 1}, -1, 0, false, normal_cache, 15,
                               false);
        seq->npu_maskwrite(IT[col], 0x1D000 + 0x20 * bd, r.pk_words(), 0xFFFFFFFF);
        seq->npu_maskwrite(IT[col], (rr ? 0x1D21C : 0x1D214), bd, 0xFFFFFFFF);
    }
    for (int c = 0; c < CH; c++) seq->npu_dma_wait(IT[c % 8], S2MM, chn(c / 8));
}

enum prof_cat { P_HC, P_HCD, P_HCU, P_IN, P_OUT, P_SHGU, P_MOE, P_LM, P_N };
const char* const PROF_NAME[P_N] = {"hc", "hc_down", "hc_up", "in_proj", "out_proj", "sh_gate_up", "moe", "lm_head"};

/// \brief Q4M_NPU_UNFUSED=1: an mHC mixer as two runs (down, host silu, up), the shared expert's gate | up as a run of
///        its own (host silu) before the MoE run
bool unfused() {
    static const bool on = std::getenv("Q4M_NPU_UNFUSED") && std::atoi(std::getenv("Q4M_NPU_UNFUSED")) > 0;
    return on;
}

/// \brief the y units a chained round reads back
int units_of(size_t bytes) { return (int)((bytes + UNIT - 1) / UNIT); }

/// \brief the OP_YX header of round `second`, made from round `first`'s y (rows R; glu: x = silu(v[:R/2]) v[R/2:])
void yx_header(u8* dst, const round_t& first, const round_t& second, int glu) {
    const int K = glu ? first.rows() / 2 : first.rows();
    if (second.K != K || second.S != 1 || K % 256 || (int)first.y_bytes() > X_BYTES || first.rows() > (glu ? 1024 : 512))
        throw std::runtime_error("qwen4_moe npu: rounds that do not chain (OP_YX)");
    const int h[10] = {OP_YX | (second.pk ? PACKED : 0), second.G, second.nc, second.nb, first.S, first.G, first.nb, (int)first.y_bytes(), first.rows(), glu};
    std::memcpy(dst, h, sizeof(h));
}

}  // namespace

struct npu_decode::Impl {
    const weights* w = nullptr;
    npu_app_manager* am = nullptr;
    std::vector<std::unique_ptr<npu_app>> apps;
    // a device buffer of n bytes (the manager's allocator: XRT and HRX alike)
    std::unique_ptr<buffer<u8>> bo(size_t n) { return std::make_unique<buffer<u8>>(am->create_bo_buffer<u8>(n)); }
    std::unique_ptr<buffer<u8>> io;
    // per layer: the dense weights + router, the experts' gate_up and down; the head mixer; lm_head
    std::vector<std::unique_ptr<buffer<u8>>> lbo, gu, dn;
    std::unique_ptr<buffer<u8>> head, lm;
    size_t weight_bytes = 0;

    // rounds (the layer buffer: hcd_a hcu_a hcd_f hcu_f shgu shd router out in; the head buffer: hcd hcu as hcd_a hcu_a)
    round_t hcd_a, hcu_a, hcd_f, hcu_f, shgu, shd, out, in_g, in_a, lmr;
    size_t router_off = 0;
    size_t yh = 0;   // a chained run's first round's y, read back as hc_yu (mHC down) / sh_yu (shared gate | up) units
    int hc_yu = 0, sh_yu = 0;
    npu_app *a_hcd_a = nullptr, *a_hcu_a = nullptr, *a_hcd_f = nullptr, *a_hcu_f = nullptr, *a_shgu = nullptr, *a_out = nullptr,
            *a_in_g = nullptr, *a_in_a = nullptr, *a_lm = nullptr, *a_hc_a = nullptr, *a_hc_f = nullptr, *a_sh_only = nullptr;
    std::vector<npu_app*> a_moe;

    struct layer_runs { run_t hcd_a, hcu_a, hcd_f, hcu_f, hc_a, hc_f, shgu, sh_only, out, in, moe; };
    std::vector<layer_runs> runs;
    run_t head_hcd, head_hcu, head_hc, lm_run;

    struct prof { long calls = 0; double run_ms = 0, total_ms = 0, bytes = 0; } pf[P_N];

    npu_app* new_app() {
        apps.push_back(std::make_unique<npu_app>(am->create_app()));
        return apps.back().get();
    }

    npu_app* dense_app(const round_t& r) {
        npu_app* a = new_app();
        npu_sequence* seq = a->seq();
        seq->clear_cmds();
        seq_round(seq, r);
        seq->cmds2seq();
        return a;
    }

    /// \brief an mHC mixer: round down (y at yh), then round up (OP_YX at U_HDR) on the down round's y
    npu_app* hc_app(const round_t& down, const round_t& up) {
        npu_app* a = new_app();
        npu_sequence* seq = a->seq();
        seq->clear_cmds();
        seq_round(seq, down, yh);
        seq_round(seq, up, YD, hc_yu, U_HDR, yh);
        seq->cmds2seq();
        return a;
    }

    /// \brief shared expert only (gate | up -> GLU OP_YX at V_HDR -> down): used when routed experts run on host AVX512-VNNI
    npu_app* sh_app() {
        npu_app* a = new_app();
        npu_sequence* seq = a->seq();
        seq->clear_cmds();
        seq_round(seq, shgu, yh);
        seq_round(seq, shd, YD, sh_yu, V_HDR, yh);
        seq->cmds2seq();
        return a;
    }

    /// \brief the MoE of a layer: router (16 bf16 rows per channel) + top-k + the experts (the hub reaches gu / dn at
    ///        the addresses of run arguments 2 and 3), then the shared expert's down projection: fused, after its gate | up round
    ///        (header at HDR, y at yh) as the run's first, on its y (OP_YX at V_HDR); else on a header at HDR
    npu_app* moe_app(bool fused) {
        npu_app* a = new_app();
        npu_sequence* seq = a->seq();
        seq->clear_cmds();
        if (fused) seq_round(seq, shgu, yh);
        // the BDs the hub points at the experts: linear, not started; column 0's BD 12 / 14 on the gate_up / down
        // experts (run arguments 2 / 3), where the hub reads their addresses
        for (int col = 0; col < 8; col++)
            for (int b = 12; b < 16; b++)
                seq->npu_dma_memcpy_nd(1, col == 0 && b == 12 ? 2 : col == 0 && b == 14 ? 3 : 0, MM2S, IT[col], npu_bd_id(b), chn(b & 1), {0, 0, 0, 0}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1}, -1, 0, false,
                                       normal_cache, 15, false);
        seq->npu_maskwrite(HUB, 0x32038, 1, 1);
        seq->rtp_write(HUB, HUB_ARGS + 4 * 4, 0);
        seq->rtp_write(HUB, HUB_ARGS + 4 * 15, 1);
        seq->rtp_write(HUB, HUB_START_LOCK, 1);
        // router
        for (int c = 0; c < CH; c++) {
            const int col = c % 8, r = c / 8;
            seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(8 + r), chn(r), {0, 0, 0, (uint32_t)((RY + c * Y_BYTES) / 4)}, {1, 1, 1, (uint32_t)Y_UNIT},
                                   {0, 0, 0, 1});
            seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(2 * r), chn(r), {0, 0, 0, (uint32_t)R_HDR}, {1, 1, 1, (uint32_t)(2 * UNIT)}, {0, 0, 0, 1});
            seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[col], npu_bd_id(2 * r + 1), chn(r), {0, 0, 0, (uint32_t)(router_off + (size_t)c * 16 * UNIT)},
                                   {1, 1, 1, (uint32_t)(16 * UNIT)}, {0, 0, 0, 1});
        }
        for (int c = 0; c < CH; c++) seq->npu_dma_wait(IT[c % 8], S2MM, chn(c / 8));
        // top-k on core (0, 4), then the expert headers; the hub pushes the weights
        seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[0], npu_bd_id(10), it_channel_1, {0, 0, 0, (uint32_t)(TY / 4)}, {1, 1, 1, (uint32_t)Y_UNIT}, {0, 0, 0, 1});
        seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[0], npu_bd_id(6), it_channel_1, {0, 0, 0, (uint32_t)T_HDR}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1});
        seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[0], npu_bd_id(7), it_channel_1, {0, 0, 0, (uint32_t)RY}, {1, 1, 1, (uint32_t)(2 * UNIT)}, {0, 0, 0, 1});
        for (int c = 0; c < CH; c++) {
            const int col = c % 8, r = c / 8;
            seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(8 + r), chn(r), {0, 0, 0, (uint32_t)((EY + (size_t)c * 16 * Y_BYTES) / 4)},
                                   {1, 1, 1, (uint32_t)(16 * Y_UNIT)}, {0, 0, 0, 1});
            seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(4 + r), chn(r), {0, 0, 0, (uint32_t)E_HDR}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1});
        }
        seq->npu_dma_wait(IT[0], S2MM, it_channel_1);
        for (int c = 0; c < CH; c++) seq->npu_dma_wait(IT[c % 8], S2MM, chn(c / 8));
        if (fused) seq_round(seq, shd, YD, sh_yu, V_HDR, yh);
        else seq_round(seq, shd);
        seq->cmds2seq();
        return a;
    }

    /// \brief wait for a started run: its state
    ert_cmd_state wait_run(run_t& run, clk::time_point t0) {
        ert_cmd_state st = ERT_CMD_STATE_TIMEOUT;
        try {
#ifdef FLM_USE_HRX
            st = run.wait();   // HRX has no timed wait
#else
            // poll the state first: a decode run takes 0.05-0.5 ms and wait() adds 5-20 us of wake-up to each.
            // Q4M_SPIN_US bounds the poll (0: wait() only); a longer run then blocks as before.
            static const int spin_us = std::getenv("Q4M_SPIN_US") ? std::atoi(std::getenv("Q4M_SPIN_US")) : 1000;
            const auto spin_end = t0 + std::chrono::microseconds(spin_us);
            while (clk::now() < spin_end && (st = run.state()) != ERT_CMD_STATE_COMPLETED && st != ERT_CMD_STATE_ERROR && st != ERT_CMD_STATE_ABORT) {}
            if (st != ERT_CMD_STATE_COMPLETED) st = run.wait(std::chrono::milliseconds(WAIT_MS));
#endif
        } catch (const std::exception& e) { std::fprintf(stderr, "qwen4_moe npu wait: %s\n", e.what()); }
        return st;
    }

    /// \brief a run that did not complete leaves cores stalled, and tearing its context down right away can wedge the
    ///        driver: mark the device suspect, hold the context past the driver's 60 s job timeout, then throw. run: the
    ///        run that did not complete, given up (XRT aborts the process when a run still in progress is freed, which
    ///        the backends' teardown after the throw would do)
    [[noreturn]] void stalled(const char* what, int st, run_t* run = nullptr) {
        if (const char* sf = std::getenv("Q4M_SUSPECT_FILE"))
            if (FILE* f = std::fopen(sf, "w")) {
                std::fprintf(f, "qwen4_moe %s run state %d\n", what, st);
                std::fclose(f);
            }
        std::fprintf(stderr, "qwen4_moe npu: %s run did not complete (state %d); holding the context 90 s\n", what, st);
        std::this_thread::sleep_for(std::chrono::seconds(90));
        if (run) flm::npu::release_failed_run(*run);
        throw npu_error(std::string("qwen4_moe npu: ") + what + " run did not complete");
    }

    /// \brief start a run and wait for it
    void exec(run_t& run, prof_cat cat, double bytes) {
        if (pst_on) pst_end();
        const auto t0 = clk::now();
        run.start();
        const ert_cmd_state st = wait_run(run, t0);
        if (st != ERT_CMD_STATE_COMPLETED) stalled(PROF_NAME[cat], (int)st, &run);
        prof& p = pf[cat];
        p.calls++;
        p.run_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        p.bytes += bytes;
    }

    // ---- Q4M_DECODE_PERSIST: one resident run (a_pst) per token; a product is a task of phases, each a command block
    //      of BD entries the hub programs and pushes (kernel/hub.cc persist). The host sees a phase end by sentinels in
    //      its y (every channel's last word), and the run's end by its sink y (P_SINK_Y). The buffers' device addresses
    //      come from capture runs (a_cap, hub args[15] = 3) at construction.
    struct pentry { uint32_t ctl, words; uint64_t addr; };
    struct pphase { std::vector<pentry> e; std::vector<size_t> sent; };
    using ptask = std::vector<pphase>;
    bool pst = false, pst_on = false;   // persist decode; its run going
    clk::time_point pst_t0;
    static double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }
    size_t P_CMD = 0, P_SINK_HDR = 0, P_SINK_Y = 0;
    // the MoE's: VY the shared down round's OP_YX unit, then the gate | up y (one BD); MY channel c's y at c MY_CU
    // units: the shared down's G, then the routed expert's 16 (one BD)
    size_t VY = 0, MY = 0;
    int MY_CU = 0;
    npu_app *a_cap = nullptr, *a_pst = nullptr;
    std::unique_ptr<buffer<u8>> dummy;
    run_t pst_run;
    uint32_t pst_seq = 0;
    uint16_t pst_pk[8] = {};   // per column: the shim BDs the hub left packed (E_PACK)
    static constexpr uint16_t PST_PK = 1u << 1 | 1u << 3;   // the run starts with BDs 1 / 3 packed, the rest linear
    long pst_runs = 0, pst_restarts = 0;   // for the profile
    double ph_ms[P_N][4] = {};   // ms per phase of a task, for the profile
    uint64_t d_io = 0, d_head = 0, d_lm = 0;   // device addresses (word 2 of a BD as captured above the low 32 bits)
    std::vector<uint64_t> d_lbo, d_gu, d_dn;
    struct layer_tasks { ptask hc_a, hc_f, out, in, moe, sh_only; };
    std::vector<layer_tasks> tasks;
    ptask head_hc_t, lm_t;

    /// \brief the capture: column 0's BDs 12-15 on run arguments 0-3; the top-k's y (at P_SINK_Y) carries their
    ///        address words
    npu_app* cap_app() {
        npu_app* a = new_app();
        npu_sequence* seq = a->seq();
        seq->clear_cmds();
        for (int k = 0; k < 4; k++)
            seq->npu_dma_memcpy_nd(1, k, MM2S, IT[0], npu_bd_id(12 + k), chn(k & 1), {0, 0, 0, 0}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1}, -1, 0, false,
                                   normal_cache, 15, false);
        seq->npu_maskwrite(HUB, 0x32038, 1, 1);
        seq->rtp_write(HUB, HUB_ARGS + 4 * 4, 0);
        seq->rtp_write(HUB, HUB_ARGS + 4 * 15, 3);
        seq->rtp_write(HUB, HUB_START_LOCK, 1);
        seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[0], npu_bd_id(P_TOPK_BD), it_channel_1, {0, 0, 0, (uint32_t)(P_SINK_Y / 4)}, {1, 1, 1, (uint32_t)Y_UNIT},
                               {0, 0, 0, 1});
        seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[0], npu_bd_id(2), it_channel_1, {0, 0, 0, (uint32_t)T_HDR}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1});
        seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[0], npu_bd_id(3), it_channel_1, {0, 0, 0, (uint32_t)RY}, {1, 1, 1, (uint32_t)(2 * UNIT)}, {0, 0, 0, 1});
        seq->npu_dma_wait(IT[0], S2MM, it_channel_1);
        seq->cmds2seq();
        return a;
    }

    /// \brief the resident run: placeholders for every BD the hub programs, column 0's poll / sink / end BDs; it ends
    ///        with the sink's y (K_END_SINK, or the hub's watchdog after `idle` empty polls)
    npu_app* pst_app(int idle) {
        npu_app* a = new_app();
        npu_sequence* seq = a->seq();
        seq->clear_cmds();
        for (int col = 0; col < 8; col++) {
            for (int bd : {0, 2, 4, 5, 12, 13, 14, 15})
                seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(bd), chn(bd < 4 ? bd >= 2 : bd & 1), {0, 0, 0, 0}, {1, 1, 1, (uint32_t)UNIT},
                                       {0, 0, 0, 1}, -1, 0, false, normal_cache, 15, false);
            for (int bd : {1, 3})   // packed (PST_PK)
                seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(bd), chn(bd >= 2), {0, 0, 0, 0}, {1, 2, 2, (uint32_t)(Q8_WORDS * 2)},
                                       {0, (uint32_t)UNIT, (uint32_t)(Q8_WORDS * 2), 1}, -1, 0, false, normal_cache, 15, false);
            for (int r = 0; r < 2; r++)
                seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(8 + r), chn(r), {0, 0, 0, 0}, {1, 1, 1, (uint32_t)Y_UNIT}, {0, 0, 0, 1}, -1, 0,
                                       false, normal_cache, 15, false);
        }
        seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[0], npu_bd_id(P_POLL_BD), it_channel_1, {0, 0, 0, (uint32_t)P_CMD}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1},
                               -1, 0, false, normal_cache, 15, false);
        seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[0], npu_bd_id(P_SINK_BD), it_channel_0, {0, 0, 0, (uint32_t)P_SINK_HDR}, {1, 1, 1, (uint32_t)UNIT},
                               {0, 0, 0, 1}, -1, 0, false, normal_cache, 15, false);
        seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[0], npu_bd_id(P_TOK_BD), it_channel_0, {0, 0, 0, (uint32_t)(P_SINK_Y / 4)}, {1, 1, 1, (uint32_t)Y_UNIT},
                               {0, 0, 0, 1}, -1, 0, false, normal_cache, 15, false);
        seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[0], npu_bd_id(P_TOPK_BD), it_channel_1, {0, 0, 0, 0}, {1, 1, 1, (uint32_t)Y_UNIT}, {0, 0, 0, 1}, -1, 0,
                               false, normal_cache, 15, false);
        seq->npu_maskwrite(HUB, 0x32038, 1, 1);
        seq->rtp_write(HUB, HUB_ARGS + 4 * 4, 0);
        seq->rtp_write(HUB, HUB_ARGS + 4 * 6, (uint32_t)idle);
        seq->rtp_write(HUB, HUB_ARGS + 4 * 15, 4);
        seq->rtp_write(HUB, HUB_START_LOCK, 1);
        seq->npu_dma_wait(IT[0], S2MM, it_channel_0);
        seq->cmds2seq();
        return a;
    }

    /// \brief the device addresses of x, y, z (run arguments 1-3; io is argument 0) into a[0 .. 3]
    void capture(buffer<u8>& x, buffer<u8>& y, buffer<u8>& z, uint64_t* a) {
        run_t run = a_cap->create_run(*io, x, y, z);
        const auto t0 = clk::now();
        run.start();
        const ert_cmd_state st = wait_run(run, t0);
        if (st != ERT_CMD_STATE_COMPLETED) stalled("capture", (int)st, &run);
        io->sync_range_from_device_exact(P_SINK_Y, Y_BYTES);
        const uint32_t* w = reinterpret_cast<const uint32_t*>(io->data() + P_SINK_Y);
        for (int k = 0; k < 4; k++) a[k] = (uint64_t)w[2 * k + 1] << 32 | w[2 * k];
    }

    /// \brief a dense round as a phase (seq_round's BDs), weights at device address wa
    pphase round_phase(const round_t& r, uint64_t wa, size_t y_off = YD, int yx = 0, size_t yx_hdr = 0, size_t y_h = 0) const {
        pphase p;
        for (int c = 0; c < CH; c++) {
            const int col = c % 8, rr = c / 8, s = c / r.cps();
            if (yx) {
                p.e.push_back({pctl(col, rr, 2 * rr), UNIT / 4, d_io + yx_hdr});
                p.e.push_back({pctl(col, rr, 4 + rr), (uint32_t)(yx * UNIT / 4), d_io + y_h});
            } else {
                p.e.push_back({pctl(col, rr, 2 * rr), (uint32_t)(r.xu * UNIT / 4), d_io + HDR + (size_t)s * r.xu * UNIT});
            }
            p.e.push_back({r.pk ? pctl(col, rr, 2 * rr + 1, E_PACK) : pctl(col, rr, 12 + rr), r.w_words(), wa + r.w_off + c * r.w_ch});
            p.sent.push_back(y_off + ((size_t)c * r.G + r.G - 1) * Y_BYTES + 95 * 4);
        }
        // the y BDs last: the hub programs the entries in order, and the last channel's weights start sooner
        for (int c = 0; c < CH; c++) {
            const int col = c % 8, rr = c / 8;
            p.e.push_back({pctl(col, rr, 8 + rr, E_S2MM), (uint32_t)(r.G * Y_UNIT), d_io + y_off + c * r.G * Y_BYTES});
        }
        return p;
    }

    /// \brief an mHC mixer: down (y at yh), then up (OP_YX)
    ptask hc_task(const round_t& down, const round_t& up, uint64_t wa) const {
        return {round_phase(down, wa, yh), round_phase(up, wa, YD, hc_yu, U_HDR, yh)};
    }

    /// \brief shared expert only: gate | up (y at yh), then GLU OP_YX + down (y at YD)
    ptask sh_task(int il) const {
        const uint64_t lb = d_lbo[il];
        return {round_phase(shgu, lb, yh), round_phase(shd, lb, YD, sh_yu, V_HDR, yh)};
    }

    /// \brief the MoE of layer il as moe_app(true), in two phases:
    ///        1. the shared expert's gate | up (y at VY + UNIT) and the router: the router's tasks queue behind the
    ///           shared expert's, on BDs 14 / 4 / 12 + channel (14 an MM2S placeholder the hub points the S2MM queue at)
    ///        2. the top-k; per channel the shared down round (its OP_YX unit and x in one BD) and the expert's header,
    ///           which the cores run while the hub routes; then the experts' weights. One S2MM BD per channel takes the
    ///           shared down's y and the expert's (MY). BDs 1 / 3 only ever packed (the dense weights), so the hub
    ///           never rewrites their dimensions. Column 0's 16 BDs: 6, 7, 10, 11 the run's, 2 / 5 the top-k's
    ///           header and logits, then channel 1's gate | up and down once the route has its logits
    ptask moe_task(int il) const {
        const uint64_t lb = d_lbo[il], g = d_gu[il], d = d_dn[il];
        pphase rt = round_phase(shgu, lb, VY + UNIT), ex;
        for (int c = 0; c < CH; c++) {
            const int col = c % 8, r = c / 8;
            rt.e.push_back({pctl(col, r, 14 + r, E_S2MM), Y_UNIT, d_io + RY + c * Y_BYTES});
            rt.e.push_back({pctl(col, r, 4 + r), 2 * UNIT / 4, d_io + R_HDR});
            rt.e.push_back({pctl(col, r, 12 + r), 16 * UNIT / 4, lb + router_off + (size_t)c * 16 * UNIT});
            rt.sent.push_back(RY + c * Y_BYTES + 95 * 4);
        }
        // the top-k on core (0, 4): column 0's channel 1
        ex.e.push_back({pctl(0, 1, P_TOPK_BD, E_S2MM), Y_UNIT, d_io + TY});
        ex.e.push_back({pctl(0, 1, 2), UNIT / 4, d_io + T_HDR});
        ex.e.push_back({pctl(0, 1, 5), 2 * UNIT / 4, d_io + RY});
        ex.sent.push_back(TY + 95 * 4);
        for (int c = 0; c < CH; c++) {
            const int col = c % 8, r = c / 8;
            ex.e.push_back({pctl(col, r, 8 + r, E_S2MM), (uint32_t)(MY_CU * Y_UNIT), d_io + MY + (size_t)c * MY_CU * Y_BYTES});
            ex.e.push_back({pctl(col, r, r ? 4 : 0), (uint32_t)((1 + sh_yu) * UNIT / 4), d_io + VY});
            ex.e.push_back({pctl(col, r, 2 * r + 1, E_PACK), shd.pk_words(), lb + shd.w_off + c * shd.w_ch});
            ex.e.push_back({pctl(col, r, 12 + r), UNIT / 4, d_io + E_HDR});
            ex.sent.push_back(MY + ((size_t)(c + 1) * MY_CU - 1) * Y_BYTES + 95 * 4);
        }
        // every channel's gate | up first: the last channel starts 16 BDs after the route, not 31
        ex.e.push_back({E_ROUTE, 0, 0});
        for (int c = 0; c < CH; c++) {
            const int col = c % 8, r = c / 8;
            ex.e.push_back({pctl(col, r, r ? 2 : 14, E_EXPERT), (uint32_t)(GU_HALF / 4), g + r * GU_HALF});
        }
        for (int c = 0; c < CH; c++) {
            const int col = c % 8, r = c / 8;
            ex.e.push_back({pctl(col, r, r ? 5 : 15, E_EXPERT), (uint32_t)(DN_HALF / 4), d + r * DN_HALF});
        }
        return {rt, ex};
    }

    volatile uint32_t* cmd() { return reinterpret_cast<volatile uint32_t*>(io->data() + P_CMD); }
    bool sink_in() {
        const u8* s = io->data() + P_SINK_Y;
        flush_lines(s, Y_BYTES);
        return *(const volatile uint32_t*)s != SENT || *(const volatile uint32_t*)(s + Y_BYTES - 4) != SENT;
    }

    void pst_start() {
        u8* b = io->data();
        std::fill_n(reinterpret_cast<uint32_t*>(b + P_SINK_Y), Y_UNIT, SENT);
        flush_lines(b + P_SINK_Y, Y_BYTES);
        cmd()[CMD_SEQ] = 0;
        cmd()[CMD_SEQ_END] = 0;
        flush_lines(b + P_CMD, UNIT);
        pst_seq = 0;
        std::fill_n(pst_pk, 8, PST_PK);   // as the run's sequence sets the BDs the hub programs
        pst_t0 = clk::now();
        pst_run.start();
        pst_on = true;
        pst_runs++;
    }

    void pst_issue(const pphase& p, uint32_t kind = 0) {
        u8* b = io->data();
        for (size_t s : p.sent) {
            *(volatile uint32_t*)(b + s) = SENT;
            _mm_clflush(b + s);
        }
        uint32_t* e = reinterpret_cast<uint32_t*>(b + P_CMD) + CMD_E;
        for (size_t i = 0; i < p.e.size(); i++) {
            const uint64_t a = p.e[i].addr;
            // a BD left packed by an earlier entry goes back to linear for any other
            uint32_t ctl = p.e[i].ctl;
            if (!(ctl & E_ROUTE)) {
                const uint16_t bit = (uint16_t)(1u << (ctl >> 5 & 15));
                uint16_t& pk = pst_pk[ctl & 7];
                if (ctl & E_PACK) {
                    if (pk & bit) ctl &= ~E_PACK;   // packed already: the hub writes the length and address only
                    pk |= bit;
                } else if (pk & bit) { ctl |= E_LIN; pk &= (uint16_t)~bit; }
            }
            // word 2 of the BD: the captured bits above the address's 16
            e[4 * i] = ctl;
            e[4 * i + 1] = p.e[i].words;
            e[4 * i + 2] = (uint32_t)a;
            e[4 * i + 3] = ((uint32_t)(d_io >> 32) & 0xFFFF0000u) | ((uint32_t)(a >> 32) & 0xFFFFu);
        }
        cmd()[CMD_N] = (uint32_t)p.e.size();
        cmd()[CMD_KIND] = kind;
        flush_lines(b + P_CMD, 4 * (CMD_E + 4 * p.e.size()));
        ++pst_seq;
        cmd()[CMD_SEQ] = pst_seq;
        cmd()[CMD_SEQ_END] = pst_seq;
        _mm_clflush(b + P_CMD + 4 * CMD_SEQ);
        _mm_clflush(b + P_CMD + 4 * CMD_SEQ_END);
        _mm_mfence();
    }

    /// \brief 0: the phase's y is in; 1: the run had ended (the watchdog), the phase not run; 2: neither in time
    int pst_wait(const pphase& p, int ms) {
        u8* b = io->data();
        const auto t0 = clk::now();
        const auto end = t0 + std::chrono::milliseconds(ms);
        // all pending sentinels flushed, then read together: their misses overlap
        const size_t ns = p.sent.size();
        uint64_t pend = ns >= 64 ? ~0ull : (1ull << ns) - 1;
        for (int n = 0; pend; n++) {
            for (uint64_t m = pend; m; m &= m - 1) _mm_clflush(b + p.sent[std::countr_zero(m)]);
            _mm_mfence();
            for (uint64_t m = pend; m; m &= m - 1) {
                const int i = std::countr_zero(m);
                if (*(volatile uint32_t*)(b + p.sent[i]) != SENT) pend &= ~(1ull << i);
            }
            if (pend && (n & 63) == 63) {
                if (sink_in()) return 1;
                if (clk::now() > end) return 2;
            }
        }
        return 0;
    }

    /// \brief the run has ended (its sink y is in): reap it
    void pst_reap() {
        const ert_cmd_state st = wait_run(pst_run, clk::now());
        pst_on = false;
        if (st != ERT_CMD_STATE_COMPLETED) {
            pst = false;  // no second hold in the destructor
            stalled("persist", (int)st, &pst_run);
        }
    }

    /// \brief end the resident run: K_END_SINK
    void pst_end() {
        if (!pst_on) return;
        pst_issue(pphase{}, K_END_SINK);
        const auto end = clk::now() + std::chrono::milliseconds(1000);
        while (!sink_in())
            if (clk::now() > end) { pst_on = false; pst = false; stalled("persist end", -1, &pst_run); }
        pst_reap();
    }

    /// \brief max wall-clock ms a resident run stays open before closing between phases (Q4M_PERSIST_MAX_MS, default 500; 0 disables)
    static int pst_max_ms() {
        static const int ms = std::getenv("Q4M_PERSIST_MAX_MS") ? std::atoi(std::getenv("Q4M_PERSIST_MAX_MS")) : 500;
        return ms;
    }

    /// \brief close the resident run between phases once its wall-clock duration reaches the budget,
    ///        so host-CPU contention cannot stretch one xrt::run past the kernel driver's TDR timeout
    void pst_maybe_end() {
        const int max_ms = pst_max_ms();
        if (pst_on && max_ms > 0 && ms_since(pst_t0) >= max_ms) pst_end();
    }

    /// \brief wait for an already-issued persistent phase; on watchdog end (r == 1) restart and retry once.
    ///        false: phase did not end, persistent run ended by K_END_SINK and persist turned off.
    bool pst_wait_issued(const pphase& p, prof_cat cat) {
        for (int attempt = 0;; attempt++) {
            const int r = pst_wait(p, 2000);
            if (r == 0) {
                pst_maybe_end();
                return true;
            }
            if (r == 1 && attempt == 0) {
                pst_reap();
                pst_restarts++;
                pst_start();
                pst_issue(p);
                continue;
            }
            std::fprintf(stderr, "qwen4_moe npu: a %s phase did not end (%d); ending the persistent run\n", PROF_NAME[cat], r);
            pst_end();
            pst = false;
            std::fprintf(stderr, "qwen4_moe npu: persistent decode off\n");
            return false;
        }
    }

    /// \brief run a product's phases on the resident run (started on demand; once more on a run the watchdog ended).
    ///        false: a phase did not end, the run ended by K_END_SINK, persist off (the caller runs the product as
    ///        before)
    bool exec_task(const ptask& t, prof_cat cat, double bytes) {
        const auto t0 = clk::now();
        auto tp = t0;
        for (size_t ip = 0; ip < t.size(); ip++) {
            const pphase& p = t[ip];
            if (!pst_on) pst_start();
            pst_issue(p);
            if (!pst_wait_issued(p, cat)) return false;
            const auto tn = clk::now();
            if (ip < 4) ph_ms[cat][ip] += std::chrono::duration<double, std::milli>(tn - tp).count();
            tp = tn;
        }
        prof& p = pf[cat];
        p.calls++;
        p.run_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        p.bytes += bytes;
        return true;
    }

    /// \brief a product: its task on the resident run (true), else its run
    bool go(run_t& run, const ptask* t, prof_cat cat, double bytes) {
        if (pst && t && !t->empty() && exec_task(*t, cat, bytes)) return true;
        exec(run, cat, bytes);
        return false;
    }

    /// \brief io bytes the host wrote, for the NPU / the NPU's, for the host. A resident run gets no runtime syncs (HRX
    ///        flushes and invalidates at a dispatch only), so persist writes back and evicts the lines itself.
    void to_dev(size_t off, size_t n) {
        if (pst) flush_lines(io->data() + off, n);
        else io->sync_range_to_device_exact(off, n);
    }
    void from_dev(size_t off, size_t n) {
        if (pst) flush_lines(io->data() + off, n);
        else io->sync_range_from_device_exact(off, n);
    }

    /// \brief the round's headers (x[K] as bf16, split s taking columns s nc 256 ..) at HDR
    void write_headers(const round_t& r, const float* x) {
        for (int s = 0; s < r.S; s++) {
            u8* h = io->data() + HDR + (size_t)s * r.xu * UNIT;
            const int hv[4] = {OP_GEMV_Q8 | (r.pk ? PACKED : 0), r.G, r.nc, r.nb};
            std::memcpy(h, hv, sizeof(hv));
            u16* xb = reinterpret_cast<u16*>(h + X_OFF);
            const float* xs = x + (size_t)s * r.nc * 256;
            f2bf_n(xs, xb, r.nc * 256);
        }
    }

    /// \brief y = the round's product of x: one run
    void dense(const round_t& r, run_t& run, prof_cat cat, const float* x, float* y, const ptask* t = nullptr) {
        const auto t0 = clk::now();
        write_headers(r, x);
        to_dev(HDR, r.hdr_bytes());
        go(run, t, cat, (double)r.bytes());
        from_dev(YD, r.y_bytes());
        gather(r, reinterpret_cast<const float*>(io->data() + YD), y);
        pf[cat].total_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    }

    /// \brief gate = up . silu(down . xn / HC): one run (hc_app; the down weights carry the 1 / HC)
    void hc(const round_t& down, const round_t& up, run_t& run, const ptask& t, const float* xn, float* gate) {
        const auto t0 = clk::now();
        write_headers(down, xn);
        to_dev(HDR, down.hdr_bytes());
        go(run, &t, P_HC, (double)(down.bytes() + up.bytes()));
        from_dev(YD, up.y_bytes());
        gather(up, reinterpret_cast<const float*>(io->data() + YD), gate);
        pf[P_HC].total_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    }
};

npu_decode::npu_decode(npu_xclbin_manager& mgr, const std::string& xclbin, const weights& w) : p_(std::make_unique<Impl>()) {
    Impl& P = *p_;
    P.w = &w;
    const auto t0 = clk::now();
    P.am = mgr.register_xclbin(xclbin);

    // shapes (every layer of a kind alike; pack() checks)
    const layer_weights& Lg = w.layer[0];
    const layer_weights& La = w.layer[3];
    size_t off = 0;
    auto next = [&](int N, int K) {
        round_t r = plan(N, K, off);
        off += r.bytes();
        return r;
    };
    P.hcd_a = next(HC_RANK, HCD);
    P.hcu_a = next(HCD, HC_RANK);
    P.hcd_f = next(HC_RANK, HCD);
    P.hcu_f = next(HCD, HC_RANK);
    // the mixers' rounds stream padded: packed, their phases took 15% longer (56.5 / 66.5 -> 58.3 / 76.6 us)
    for (round_t* r : {&P.hcd_a, &P.hcu_a, &P.hcd_f, &P.hcu_f}) r->pk = false;
    P.shgu = next(2 * SFF, D);
    P.shd = next(D, SFF);
    P.router_off = off;
    off += (size_t)NE * UNIT;
    P.out = next(D, std::max(GVD, QD));
    if (GVD != QD) throw std::runtime_error("qwen4_moe npu: ssm_out and o_proj differ in width");
    const size_t in_off = off;
    // nb 4: the prefill overlay streams 4 units of a group at a time, and nb 5 (the GEMV's best, 4% fewer bytes) puts
    // some groups' units into two GEMV groups unevenly; in_a too (its best is nb 6, 7% fewer units) when the prefill
    // runs in_proj on its sx op (Q4M_PF_SX bit 2, default on), which takes nb | 8
    static const bool sx_in = [] { const char* e = std::getenv("Q4M_PF_SX"); return !e || (std::atoi(e) & 2); }();
    P.in_g = plan(rows_of({Lg.qkv, Lg.z, Lg.alpha, Lg.beta}), D, in_off, 4);
    P.in_a = sx_in ? plan(rows_of({La.q, La.k, La.v}), D, in_off, 4) : plan(rows_of({La.q, La.k, La.v}), D, in_off);
    if (P.in_g.rows() != IN_GDN || P.in_a.rows() != IN_ATTN) throw std::runtime_error("qwen4_moe npu: in_proj rows");
    P.lmr = plan(VOCAB, D, 0);

    int gmax = 0;
    for (const round_t* r : {&P.hcd_a, &P.hcu_a, &P.shgu, &P.shd, &P.out, &P.in_g, &P.in_a, &P.lmr}) gmax = std::max(gmax, r->G);
    // the chained runs: the second round reads the first's y (all 16 channels') from yh, whole units
    const bool uf = unfused();
    P.yh = YD + std::max(P.hcu_a.y_bytes(), P.shd.y_bytes());
    P.hc_yu = units_of(P.hcd_a.y_bytes());
    P.sh_yu = units_of(P.shgu.y_bytes());
    // Q4M_DECODE_PERSIST: the command block, the sink's header and its y past the rest
    P.pst = !uf && !(std::getenv("Q4M_DECODE_PERSIST") && std::atoi(std::getenv("Q4M_DECODE_PERSIST")) == 0);
    const size_t io_end = std::max(YD + (size_t)CH * gmax * Y_BYTES, P.yh + (size_t)std::max(P.hc_yu, P.sh_yu) * UNIT);
    P.VY = (io_end + 63) & ~(size_t)63;
    P.MY = P.VY + (size_t)(1 + P.sh_yu) * UNIT;
    P.MY_CU = P.shd.G + 16;
    P.P_CMD = (P.MY + (size_t)CH * P.MY_CU * Y_BYTES + 4095) & ~(size_t)4095;
    P.P_SINK_HDR = P.P_CMD + UNIT;
    P.P_SINK_Y = P.P_SINK_HDR + UNIT;
    P.io = P.bo(P.P_SINK_Y + Y_BYTES);
    std::memset(P.io->data(), 0, P.io->size());
    {
        reinterpret_cast<int*>(P.io->data() + P.P_CMD)[0] = OP_TOPK;       // [1] 0: the poll
        reinterpret_cast<int*>(P.io->data() + P.P_SINK_HDR)[0] = OP_SINK;  // of 0 units
        yx_header(P.io->data() + U_HDR, P.hcd_a, P.hcu_a, 0);
        yx_header(P.io->data() + V_HDR, P.shgu, P.shd, 1);
        yx_header(P.io->data() + P.VY, P.shgu, P.shd, 1);
        int* rh = reinterpret_cast<int*>(P.io->data() + R_HDR);
        rh[0] = OP_DOT; rh[1] = 16; rh[2] = D; rh[3] = 1;
        int* th = reinterpret_cast<int*>(P.io->data() + T_HDR);
        th[0] = OP_TOPK; th[1] = 16;
        reinterpret_cast<int*>(P.io->data() + E_HDR)[0] = OP_EXPERT;
    }
    P.io->sync_to_device();

    if (uf) {
        P.a_hcd_a = P.dense_app(P.hcd_a);
        P.a_hcu_a = P.dense_app(P.hcu_a);
        P.a_hcd_f = P.dense_app(P.hcd_f);
        P.a_hcu_f = P.dense_app(P.hcu_f);
        P.a_shgu = P.dense_app(P.shgu);
    } else {
        P.a_hc_a = P.hc_app(P.hcd_a, P.hcu_a);
        P.a_hc_f = P.hc_app(P.hcd_f, P.hcu_f);
    }
    P.a_out = P.dense_app(P.out);
    P.a_in_g = P.dense_app(P.in_g);
    P.a_in_a = P.dense_app(P.in_a);
    P.a_lm = P.dense_app(P.lmr);
    bool any_host_moe = false;
    for (int il = 0; il < NL; il++) if (w.layer[il].host_moe.valid()) any_host_moe = true;
    if (any_host_moe) P.a_sh_only = P.sh_app();

    // weights
    P.runs.resize(NL);
    for (int il = 0; il < NL; il++) {
        const layer_weights& L = w.layer[il];
        const round_t& in = is_attn(il) ? P.in_a : P.in_g;
        P.lbo.push_back(P.bo(in.w_off + in.bytes() + PK_SLACK));
        u8* base = P.lbo.back()->data();
        pack(P.hcd_a, {L.hc_attn.down}, base, 1.0f / HC);
        pack(P.hcu_a, {L.hc_attn.up}, base);
        pack(P.hcd_f, {L.hc_ffn.down}, base, 1.0f / HC);
        pack(P.hcu_f, {L.hc_ffn.up}, base);
        pack(P.shgu, {L.sh_gate, L.sh_up}, base);
        pack(P.shd, {L.sh_down}, base);
        pack(P.out, {is_attn(il) ? L.o : L.ssm_out}, base);
        if (is_attn(il)) pack(in, {L.q, L.k, L.v}, base);
        else pack(in, {L.qkv, L.z, L.alpha, L.beta}, base);
        // router: expert e's bf16 row (router is [D][NE]) in unit e
        if (!L.router) throw std::runtime_error("qwen4_moe npu: no router");
        par_for(NE, [&](int64_t e) {
            u16* row = reinterpret_cast<u16*>(base + P.router_off + (size_t)e * UNIT);
            std::memset(row, 0, UNIT);
            for (int k = 0; k < D; k++) row[k] = L.router[(size_t)k * NE + e];
        });
        P.lbo.back()->sync_to_device();
        release_qmat_pages(L.sh_gate);
        release_qmat_pages(L.sh_up);
        release_qmat_pages(L.sh_down);
        if (is_attn(il)) {
            release_qmat_pages(L.o);
            release_qmat_pages(L.q);
            release_qmat_pages(L.k);
            release_qmat_pages(L.v);
        } else {
            release_qmat_pages(L.ssm_out);
            release_qmat_pages(L.qkv);
            release_qmat_pages(L.z);
            release_qmat_pages(L.alpha);
            release_qmat_pages(L.beta);
        }

        // experts: skip allocating ~450 MiB pinned NPU BOs when this layer uses host-VNNI mixed-precision MoE!
        if (L.host_moe.valid()) {
            P.gu.push_back(nullptr);
            P.dn.push_back(nullptr);
            P.weight_bytes += P.lbo.back()->size();
        } else {
            for (const qmat* q : {&L.gate_exps, &L.up_exps, &L.down_exps})
                if (q->fmt != qfmt::q4k || !q->data) throw std::runtime_error("qwen4_moe npu: routed experts are not Q4_K");
            if (L.gate_exps.N != NE * FF || L.gate_exps.K != D || L.down_exps.N != NE * D || L.down_exps.K != FF)
                throw std::runtime_error("qwen4_moe npu: expert shapes");
            P.gu.push_back(P.bo((size_t)NE * 2 * GU_HALF));
            P.dn.push_back(P.bo((size_t)NE * 2 * DN_HALF));
            u8* gub = P.gu.back()->data();
            u8* dnb = P.dn.back()->data();
            // gate_up: unit ((id 2 + h) 64 + g 8 + cb) 2 + b = gate (b 0) / up (b 1) row block id 16 + 8 h + g, column block cb
            par_for((int64_t)(NE * 2 * GU_HALF / UNIT), [&](int64_t i) {
                const int b = (int)(i % 2), cb = (int)(i / 2 % 8), g = (int)(i / 16 % 8), h = (int)(i / 128 % 2), id = (int)(i / 256);
                q4k_to_npu(gub + i * UNIT, (b ? L.up_exps : L.gate_exps).block(id * 16 + 8 * h + g, cb));
            });
            // down: unit ((id 2 + h) 16 + g) 2 + cb) 2 + b = row block id 64 + 32 h + 2 g + b, column block cb
            par_for((int64_t)(NE * 2 * DN_HALF / UNIT), [&](int64_t i) {
                const int b = (int)(i % 2), cb = (int)(i / 2 % 2), g = (int)(i / 4 % 16), h = (int)(i / 64 % 2), id = (int)(i / 128);
                q4k_to_npu(dnb + i * UNIT, L.down_exps.block(id * 64 + 32 * h + 2 * g + b, cb));
            });
            P.gu.back()->sync_to_device();
            P.dn.back()->sync_to_device();
            release_qmat_pages(L.gate_exps);
            release_qmat_pages(L.up_exps);
            release_qmat_pages(L.down_exps);
            P.weight_bytes += P.lbo.back()->size() + P.gu.back()->size() + P.dn.back()->size();
        }

        P.a_moe.push_back(L.host_moe.valid() ? nullptr : P.moe_app(!uf));
        Impl::layer_runs& R = P.runs[il];
        buffer<u8>& lb = *P.lbo.back();
        if (uf) {
            R.hcd_a = P.a_hcd_a->create_run(*P.io, lb);
            R.hcu_a = P.a_hcu_a->create_run(*P.io, lb);
            R.hcd_f = P.a_hcd_f->create_run(*P.io, lb);
            R.hcu_f = P.a_hcu_f->create_run(*P.io, lb);
            R.shgu = P.a_shgu->create_run(*P.io, lb);
        } else {
            R.hc_a = P.a_hc_a->create_run(*P.io, lb);
            R.hc_f = P.a_hc_f->create_run(*P.io, lb);
        }
        R.out = P.a_out->create_run(*P.io, lb);
        R.in = (is_attn(il) ? P.a_in_a : P.a_in_g)->create_run(*P.io, lb);
        if (L.host_moe.valid()) {
            if (P.a_sh_only) R.sh_only = P.a_sh_only->create_run(*P.io, lb);
        } else {
            R.moe = P.a_moe.back()->create_run(*P.io, lb, *P.gu.back(), *P.dn.back());
        }
        if (il % 10 == 9)
            std::fprintf(stderr, "qwen4_moe npu: %d layers packed, %.1f GB, %.1f s\n", il + 1, P.weight_bytes / 1e9,
                         std::chrono::duration<double>(clk::now() - t0).count());
    }
    P.head = P.bo(P.hcu_a.w_off + P.hcu_a.bytes() + PK_SLACK);
    pack(P.hcd_a, {w.hc_head.down}, P.head->data(), 1.0f / HC);
    pack(P.hcu_a, {w.hc_head.up}, P.head->data());
    P.head->sync_to_device();
    P.lm = P.bo(P.lmr.bytes() + PK_SLACK);
    pack(P.lmr, {w.lm_head}, P.lm->data());
    P.lm->sync_to_device();
    release_qmat_pages(w.lm_head);
    P.weight_bytes += P.head->size() + P.lm->size();
    if (uf) {
        P.head_hcd = P.a_hcd_a->create_run(*P.io, *P.head);
        P.head_hcu = P.a_hcu_a->create_run(*P.io, *P.head);
    } else {
        P.head_hc = P.a_hc_a->create_run(*P.io, *P.head);
    }
    P.lm_run = P.a_lm->create_run(*P.io, *P.lm);
    if (P.pst) {
        static const int idle = std::getenv("Q4M_PERSIST_IDLE") ? std::atoi(std::getenv("Q4M_PERSIST_IDLE")) : 60000;
        P.a_cap = P.cap_app();
        P.a_pst = P.pst_app(idle);
        P.dummy = P.bo(8192);
        uint64_t a[4], b[4];
        P.capture(*P.head, *P.lm, *P.lm, b);
        P.d_io = b[0];
        P.d_head = b[1];
        P.d_lm = b[2];
        for (int il = 0; il < NL; il++) {
            P.capture(*P.lbo[il], P.gu[il] ? *P.gu[il] : *P.dummy, P.dn[il] ? *P.dn[il] : *P.dummy, a);
            if (a[0] != P.d_io) throw std::runtime_error("qwen4_moe npu: the io buffer's captured address differs");
            P.d_lbo.push_back(a[1]);
            P.d_gu.push_back(P.gu[il] ? a[2] : 0);
            P.d_dn.push_back(P.dn[il] ? a[3] : 0);
        }
        P.tasks.resize(NL);
        for (int il = 0; il < NL; il++) {
            Impl::layer_tasks& T = P.tasks[il];
            T.hc_a = P.hc_task(P.hcd_a, P.hcu_a, P.d_lbo[il]);
            T.hc_f = P.hc_task(P.hcd_f, P.hcu_f, P.d_lbo[il]);
            T.out = {P.round_phase(P.out, P.d_lbo[il])};
            T.in = {P.round_phase(is_attn(il) ? P.in_a : P.in_g, P.d_lbo[il])};
            if (w.layer[il].host_moe.valid()) {
                T.sh_only = P.sh_task(il);
            } else {
                T.moe = P.moe_task(il);
            }
            for (const Impl::ptask* t : {&T.hc_a, &T.hc_f, &T.out, &T.in, &T.moe, &T.sh_only})
                for (const Impl::pphase& ph : *t)
                    if (ph.e.size() > (size_t)MAX_E) throw std::runtime_error("qwen4_moe npu: a persist phase of too many entries");
        }
        P.head_hc_t = P.hc_task(P.hcd_a, P.hcu_a, P.d_head);
        P.lm_t = {P.round_phase(P.lmr, P.d_lm)};
        P.pst_run = P.a_pst->create_run(*P.io, *P.dummy);
        std::fprintf(stderr, "qwen4_moe npu: persistent decode (io %llx, watchdog %d polls)\n", (unsigned long long)P.d_io, idle);
    }
    std::fprintf(stderr, "qwen4_moe npu: %.2f GB of weights in %.1f s; rounds (S nc nb G): in %d %d %d %d / %d %d %d %d, out %d %d %d %d, lm_head %d %d %d %d\n",
                 P.weight_bytes / 1e9, std::chrono::duration<double>(clk::now() - t0).count(), P.in_g.S, P.in_g.nc, P.in_g.nb, P.in_g.G, P.in_a.S,
                 P.in_a.nc, P.in_a.nb, P.in_a.G, P.out.S, P.out.nc, P.out.nb, P.out.G, P.lmr.S, P.lmr.nc, P.lmr.nb, P.lmr.G);
}

npu_decode::~npu_decode() {
    try {
        p_->pst_end();
    } catch (const std::exception& e) { std::fprintf(stderr, "qwen4_moe npu: %s\n", e.what()); }
}

void npu_decode::idle() { p_->pst_end(); }

size_t npu_decode::weight_bytes() const { return p_->weight_bytes; }

npu_decode::dense_units npu_decode::units(product p) const {
    const Impl& P = *p_;
    const round_t* const r[] = {&P.hcd_a, &P.hcu_a, &P.hcd_f, &P.hcu_f, &P.shgu, &P.shd, &P.out, &P.in_g, &P.in_a, &P.lmr};
    const round_t& q = *r[p];
    dense_units u;
    u.base = q.w_off;
    u.w_ch = q.w_ch;
    u.U = q.U;
    u.S = q.S;
    u.nc = q.nc;
    u.nb = q.nb;
    u.G = q.G;
    return u;
}

npu_decode::dense_units npu_decode::hc_down_split(int S) const {
    const round_t q = plan(HC_RANK, HCD, 0, 0, S);
    dense_units u;
    u.base = 0;
    u.w_ch = q.w_ch;
    u.U = q.U;
    u.S = q.S;
    u.nc = q.nc;
    u.nb = q.nb;
    u.G = q.G;
    return u;
}

void npu_decode::pack_hc_down(int S, int il, int mixer, uint8_t* dst) const {
    const weights& w = *p_->w;
    const qmat& q = il == NL ? w.hc_head.down : mixer == 1 ? w.layer[il].hc_ffn.down : w.layer[il].hc_attn.down;
    // Called from inside par_dynamic in npu_verify8; do not re-enter pool() here.
    pack(plan(HC_RANK, HCD, 0, 0, S), {q}, dst, 1.0f / HC, false);
}

npu_decode::dense_units npu_decode::pack_dense(const qmat& q, int nb, uint8_t* dst) {
    const round_t r = plan(q.N, q.K, 0, nb);
    if (dst) pack(r, {q}, dst);
    dense_units u;
    u.base = 0;
    u.w_ch = r.w_ch;
    u.U = r.U;
    u.S = r.S;
    u.nc = r.nc;
    u.nb = r.nb;
    u.G = r.G;
    return u;
}

size_t npu_decode::dense_bytes(const dense_units& u) { return CH * u.w_ch + PK_SLACK; }

buffer<u8>& npu_decode::dense_buffer(int il) { return il == NL + 1 ? *p_->lm : il == NL ? *p_->head : *p_->lbo.at(il); }
buffer<u8>& npu_decode::experts_gate_up(int il) {
    auto& p = p_->gu.at(il);
    if (!p) throw std::runtime_error("qwen4_moe npu: layer " + std::to_string(il) + " routed gate/up experts run on host");
    return *p;
}
buffer<u8>& npu_decode::experts_down(int il) {
    auto& p = p_->dn.at(il);
    if (!p) throw std::runtime_error("qwen4_moe npu: layer " + std::to_string(il) + " routed down experts run on host");
    return *p;
}
const weights& npu_decode::host_weights() const { return *p_->w; }
size_t npu_decode::expert_gate_up_bytes() { return 2 * GU_HALF; }
size_t npu_decode::expert_down_bytes() { return 2 * DN_HALF; }

void npu_decode::hc(int il, int mixer, const float* xn, float* gate) {
    Impl& P = *p_;
    const bool f = mixer == 1;
    const round_t &down = f ? P.hcd_f : P.hcd_a, &up = f ? P.hcu_f : P.hcu_a;
    if (!unfused()) {
        static const Impl::ptask none;
        const Impl::ptask& t = !P.pst ? none : mixer == 2 ? P.head_hc_t : f ? P.tasks[il].hc_f : P.tasks[il].hc_a;
        P.hc(down, up, mixer == 2 ? P.head_hc : f ? P.runs[il].hc_f : P.runs[il].hc_a, t, xn, gate);
        return;
    }
    float lo[HC_RANK];   // down . xn / HC
    P.dense(down, mixer == 2 ? P.head_hcd : f ? P.runs[il].hcd_f : P.runs[il].hcd_a, P_HCD, xn, lo);
    for (float& v : lo) v = silu(v);
    P.dense(up, mixer == 2 ? P.head_hcu : f ? P.runs[il].hcu_f : P.runs[il].hcu_a, P_HCU, lo, gate);
}

void npu_decode::in_proj(int il, const float* x, float* y) {
    Impl& P = *p_;
    const round_t& r = is_attn(il) ? P.in_a : P.in_g;
    std::vector<float> yy(r.rows());
    P.dense(r, P.runs[il].in, P_IN, x, yy.data(), P.pst ? &P.tasks[il].in : nullptr);
    std::memcpy(y, yy.data(), (is_attn(il) ? IN_ATTN : IN_GDN) * sizeof(float));
}

void npu_decode::out_proj(int il, const float* o, float* out) {
    Impl& P = *p_;
    P.dense(P.out, P.runs[il].out, P_OUT, o, out, P.pst ? &P.tasks[il].out : nullptr);
}

void npu_decode::moe(int il, const float* x, float* out) {
    Impl& P = *p_;
    const layer_weights& L = P.w->layer[il];
    if (L.host_moe.valid()) {
        // ASYNC NPU x CPU OVERLAP: issue NPU Q8_0 shared expert (gate|up -> GLU -> down) BEFORE
        // CPU router + top-8 + activation quantization + AVX512-VNNI routed experts so NPU and CPU
        // execute completely in parallel.
        const auto t0 = clk::now();
        P.write_headers(P.shgu, x);
        P.to_dev(HDR, P.shgu.hdr_bytes());

        const bool use_pst = (P.pst && P.tasks[il].sh_only.size() == 2);
        if (use_pst) {
            if (!P.pst_on) P.pst_start();
            P.pst_issue(P.tasks[il].sh_only[0]);
        } else {
            if (P.pst_on) P.pst_end();
            P.runs[il].sh_only.start();
        }

        // Compute router + top-8 + quantize activation while NPU is already running sh_gate|sh_up
        __m512 acc[NE / 16];
        for (int e = 0; e < NE / 16; e++) acc[e] = _mm512_setzero_ps();
        for (int d = 0; d < D; d++) {
            const __m512 xv = _mm512_set1_ps(x[d]);
            const u16* r = L.router + (size_t)d * NE;
            for (int e = 0; e < NE / 16; e++) acc[e] = _mm512_fmadd_ps(xv, load_bf16x16(r + e * 16), acc[e]);
        }
        float lg[NE], p[NE];
        for (int e = 0; e < NE / 16; e++) _mm512_storeu_ps(lg + e * 16, acc[e]);
        float mx = lg[0];
        for (int e = 1; e < NE; e++) mx = std::max(mx, lg[e]);
        for (int e = 0; e < NE; e++) p[e] = std::exp(lg[e] - mx);
        int idx[NE];
        for (int e = 0; e < NE; e++) idx[e] = e;
        std::partial_sort(idx, idx + TOPK, idx + NE, [&](int u, int v) { return p[u] != p[v] ? p[u] > p[v] : u < v; });
        int top_ids[TOPK];
        float top_w[TOPK], ws = 0.0f;
        for (int k = 0; k < TOPK; k++) ws += p[idx[k]];
        for (int k = 0; k < TOPK; k++) { top_ids[k] = idx[k]; top_w[k] = p[idx[k]] / ws; }

        vnni::HostMoeQuantIn xq;
        xq.quantize_for(x, D, L.host_moe);
        std::fill(out, out + D, 0.0f);

        const u16* sgw = L.shexp_gate;
        float sg = 0.0f;
        bool sh_done = false;
        if (use_pst) {
            const auto& sh_t = P.tasks[il].sh_only;
            // Phase 0: NPU sh_gate|sh_up overlapped with router + first half of CPU routed experts
            vnni::eval_host_moe_single_range(out, xq, top_ids, top_w, L.host_moe, D, FF, 0, TOPK / 2);
            if (P.pst_wait_issued(sh_t[0], P_MOE)) {
                // Phase 1: NPU GLU + sh_down overlapped with second half of CPU routed experts + shexp_gate
                if (!P.pst_on) P.pst_start();
                P.pst_issue(sh_t[1]);
                vnni::eval_host_moe_single_range(out, xq, top_ids, top_w, L.host_moe, D, FF, TOPK / 2, TOPK);
                for (int i = 0; i < D; i++) sg += bf2f(sgw[i]) * x[i];
                sg = sigmoid(sg);
                sh_done = P.pst_wait_issued(sh_t[1], P_MOE);
            } else {
                vnni::eval_host_moe_single_range(out, xq, top_ids, top_w, L.host_moe, D, FF, TOPK / 2, TOPK);
                for (int i = 0; i < D; i++) sg += bf2f(sgw[i]) * x[i];
                sg = sigmoid(sg);
            }
        } else {
            vnni::eval_host_moe_single_range(out, xq, top_ids, top_w, L.host_moe, D, FF, 0, TOPK);
            for (int i = 0; i < D; i++) sg += bf2f(sgw[i]) * x[i];
            sg = sigmoid(sg);
            const ert_cmd_state st = P.wait_run(P.runs[il].sh_only, t0);
            if (st != ERT_CMD_STATE_COMPLETED) P.stalled("sh_only", (int)st, &P.runs[il].sh_only);
            sh_done = true;
        }
        const double sh_bytes = (double)(P.shgu.bytes() + P.shd.bytes());
        if (!sh_done) {
            P.exec(P.runs[il].sh_only, P_MOE, sh_bytes);
        } else {
            P.pf[P_MOE].calls++;
            P.pf[P_MOE].bytes += sh_bytes;
            P.pf[P_MOE].run_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        }
        P.from_dev(YD, P.shd.y_bytes());
        std::vector<float> sd(D);
        gather(P.shd, reinterpret_cast<const float*>(P.io->data() + YD), sd.data());
        for (int d = 0; d < D; d++) out[d] += sg * sd[d];
        P.pf[P_MOE].total_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        return;
    }

    const bool uf = unfused();
    std::vector<float> h;
    if (uf) {
        // shared expert: gate and up (a run of its own), h = silu(gate) up
        std::vector<float> gu(2 * SFF);
        h.resize(SFF);
        P.dense(P.shgu, P.runs[il].shgu, P_SHGU, x, gu.data());
        for (int i = 0; i < SFF; i++) h[i] = silu(gu[i]) * gu[SFF + i];
    }

    const auto t0 = clk::now();
    u8* io = P.io->data();
    u16* rx = reinterpret_cast<u16*>(io + R_HDR + X_OFF);
    u16* ex = reinterpret_cast<u16*>(io + E_HDR + X_OFF);
    // x as bf16 hi + lo (the router's x), hi for the experts
    {
        float lo[D];
        f2bf_n(x, rx, D);
        for (int i = 0; i < D; i++) lo[i] = x[i] - bf2f(rx[i]);
        f2bf_n(lo, rx + D, D);
        std::memcpy(ex, rx, D * sizeof(u16));
    }
    // fused: the run starts with the shared expert's gate | up round on x and makes the down round's x itself
    if (uf) P.write_headers(P.shd, h.data());
    else P.write_headers(P.shgu, x);
    P.to_dev(HDR, RY);
    const double bytes = (double)(16 * 16 * UNIT) + (double)TOPK * 2 * (GU_HALF + DN_HALF) + (double)P.shd.bytes() + (uf ? 0.0 : (double)P.shgu.bytes());
    // the resident run's y: the shared down's and the experts' per channel at MY; a run's at YD and EY
    const bool res = P.go(P.runs[il].moe, P.pst ? &P.tasks[il].moe : nullptr, P_MOE, bytes);
    P.from_dev(TY, Y_BYTES);
    if (res) P.from_dev(P.MY, (size_t)CH * P.MY_CU * Y_BYTES);
    else P.from_dev(EY, YD - EY + P.shd.y_bytes());

    const int32_t* tid = reinterpret_cast<const int32_t*>(io + TY);
    const float* tw = reinterpret_cast<const float*>(io + TY) + 8;
    const float* ey = reinterpret_cast<const float*>(io + (res ? P.MY + (size_t)P.shd.G * Y_BYTES : EY));
    const size_t ech = (size_t)(res ? P.MY_CU : 16) * Y_UNIT;   // floats from one channel's expert y to the next's
    std::vector<float> sd(D);
    gather(P.shd, reinterpret_cast<const float*>(io + (res ? P.MY : YD)), sd.data(), res ? P.MY_CU : 0);
    for (int k = 0; k < TOPK; k++)
        if (tid[k] < 0 || tid[k] >= NE) throw std::runtime_error("qwen4_moe npu: top-k gave expert " + std::to_string(tid[k]));
    // the shared expert's gate: sigmoid(shexp_gate . x)
    const u16* sgw = P.w->layer[il].shexp_gate;
    float sg = 0.0f;
    for (int i = 0; i < D; i++) sg += bf2f(sgw[i]) * x[i];
    sg = sigmoid(sg);
    for (int d = 0; d < D; d++) out[d] = sg * sd[d];
    for (int k = 0; k < TOPK; k++)
        for (int r = 0; r < 2; r++) {
            const float* y = ey + (size_t)(k + 8 * r) * ech;
            for (int g = 0; g < 16; g++)
                for (int i = 0; i < 64; i++) out[1024 * r + 64 * g + i] += tw[k] * y[g * Y_UNIT + i];
        }
    P.pf[P_MOE].total_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

void npu_decode::lm_head(const float* head, float* logits) {
    Impl& P = *p_;
    P.dense(P.lmr, P.lm_run, P_LM, head, logits, P.pst ? &P.lm_t : nullptr);
    // the token's last product: end its resident run (the next token starts another)
    const auto t0 = clk::now();
    P.pst_end();
    P.pf[P_LM].total_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

void npu_decode::print_profile(int tokens) {
    Impl& P = *p_;
    if (tokens <= 0) return;
    double run = 0, total = 0;
    for (const auto& p : P.pf) { run += p.run_ms; total += p.total_ms; }
    std::fprintf(stderr, "npu decode profile, per token (%d tokens):\n  %-11s %6s %9s %9s %6s %8s\n", tokens, "product", "runs", "run ms", "total ms", "%",
                 "GB/s");
    for (int c = 0; c < P_N; c++) {
        if (!P.pf[c].calls) continue;
        const auto& p = P.pf[c];
        std::fprintf(stderr, "  %-11s %6.1f %9.2f %9.2f %5.1f%% %8.1f\n", PROF_NAME[c], (double)p.calls / tokens, p.run_ms / tokens, p.total_ms / tokens,
                     100.0 * p.total_ms / std::max(total, 1e-9), p.run_ms > 0 ? p.bytes / p.run_ms / 1e6 : 0.0);
    }
    std::fprintf(stderr, "  %-11s %6s %9.2f %9.2f\n", "sum", "", run / tokens, total / tokens);
    if (P.pst_runs) {
        std::fprintf(stderr, "  persistent: %.2f runs per token, %ld after the watchdog; us per call of each phase:\n", (double)P.pst_runs / tokens,
                     P.pst_restarts);
        for (int c = 0; c < P_N; c++) {
            if (!P.pf[c].calls || !P.ph_ms[c][0]) continue;
            std::fprintf(stderr, "    %-11s", PROF_NAME[c]);
            for (int i = 0; i < 4 && P.ph_ms[c][i] > 0; i++) std::fprintf(stderr, " %8.1f", 1e3 * P.ph_ms[c][i] / P.pf[c].calls);
            std::fprintf(stderr, "\n");
        }
    }
    for (auto& p : P.pf) p = Impl::prof{};
    for (auto& r : P.ph_ms)
        for (double& v : r) v = 0;
    P.pst_runs = P.pst_restarts = 0;
}

}  // namespace q4m
