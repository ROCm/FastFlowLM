// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#ifndef __QWEN3_5VL_PREFILL_HPP__
#define __QWEN3_5VL_PREFILL_HPP__
#include "qwen3_5vl_npu_sequence.hpp"
#include "npu_sequences/GateDeltaNetPrefillRuntimeSequence.hpp"
#include "qwen3_5vl_image.hpp"
#include "modules/gemm.hpp"
#include "qwen3_5vl_model_def.hpp"
#include "utils/avx512_util.hpp"
#include "cpu_functions.hpp"
#include "qwen3_5vl_launch.hpp"
#include "qwen3_5vl_acc16.hpp"
#include "qwen3_5vl_attn_bfp16.hpp"
#include <algorithm>
#include <functional>
#include <memory>

// ---------------------------------------------------------------------------
// Prefill profiling.
// Enable by compiling with -DQWEN3_5VL_PREFILL_PROFILE (all code below
// compiles to nothing otherwise, so it is zero-cost when disabled).
//
//   PREFILL_PROF_INIT();               // once at the start of a function
//   ... work ...
//   PREFILL_PROF_TICK("dequant");      // prints time since the previous tick
//   ... work ...
//   PREFILL_PROF_TICK("qkv_proj");
// ---------------------------------------------------------------------------
// For accumulating a stage that runs once per loop iteration and reporting the
// summed total once after the loop (avoids one print per iteration):
//
//   PREFILL_PROF_ACC_DECL(upgate);        // before the loop
//   for (...) {
//       PREFILL_PROF_LAP();               // reset cursor at top of iteration
//       ... work ...
//       PREFILL_PROF_ACC(upgate);         // add elapsed to the accumulator
//   }
//   PREFILL_PROF_ACC_PRINT("mlp_loop:upgate", upgate);
// #define QWEN3_5VL_PREFILL_PROFILE
#ifdef QWEN3_5VL_PREFILL_PROFILE
#define PREFILL_PROF_INIT() time_utils::time_point __prof_t = time_utils::now()
#define PREFILL_PROF_TICK(name)                                                \
    do {                                                                       \
        time_utils::time_point __prof_now = time_utils::now();                 \
        time_utils::time_with_unit __prof_d =                                  \
            time_utils::re_unit(time_utils::duration_us(__prof_t, __prof_now));\
        header_print("prefill-prof", name << ": " << __prof_d.first << " "     \
                                          << __prof_d.second);                 \
        __prof_t = __prof_now;                                                 \
    } while (0)
#define PREFILL_PROF_LAP() (__prof_t = time_utils::now())
#define PREFILL_PROF_ACC_DECL(var) float __prof_acc_##var = 0.0f
#define PREFILL_PROF_ACC(var)                                                  \
    do {                                                                       \
        time_utils::time_point __prof_now = time_utils::now();                 \
        __prof_acc_##var += time_utils::duration_us(__prof_t, __prof_now).first;\
        __prof_t = __prof_now;                                                 \
    } while (0)
#define PREFILL_PROF_ACC_PRINT(name, var)                                     \
    do {                                                                       \
        time_utils::time_with_unit __prof_d =                                  \
            time_utils::re_unit(time_utils::time_with_unit(__prof_acc_##var, "us"));\
        header_print("prefill-prof", name << " (sum): " << __prof_d.first      \
                                          << " " << __prof_d.second);          \
    } while (0)
#else
#define PREFILL_PROF_INIT() do {} while (0)
#define PREFILL_PROF_TICK(name) do {} while (0)
#define PREFILL_PROF_LAP() do {} while (0)
#define PREFILL_PROF_ACC_DECL(var)
#define PREFILL_PROF_ACC(var) do {} while (0)
#define PREFILL_PROF_ACC_PRINT(name, var) do {} while (0)
#endif

/// a started run of an npu_app (the chunk pipelines keep them until their rows are needed)
using qwen3_5vl_run = decltype(std::declval<npu_app&>().create_run(std::declval<buffer<bf16>&>(), std::declval<buffer<u8>&>(), std::declval<buffer<u8>&>()));

struct qwen3_5vl_common_buffers{
    buffer<bf16> x;
    buffer<bf16> gate;
    buffer<bf16> after_mix;
    // mm_acc16 (qwen3_5vl_acc16.hpp): the matmuls read bfp16 copies of their x, xq of the normed x and mixq of the o
    // projections' x (the gated norm of after_mix, or the gated attention output). The host keeps the normed x in xh,
    // so it writes none of x, after_mix: x is only the o / down projections' y and neither needs a flush.
    bool acc16 = false;
    buffer<u8> xq;
    buffer<u8> mixq;
    std::vector<bf16> xh;
    // dirty/clean tracking for xq / mixq across grow-only L_padded reuse: dirty_end is the high-water byte written;
    // [clean_lo, clean_hi) is a known-zero window inside [0, dirty_end) so shrinking L_padded clears only [used, L_padded)
    struct tail_state {
        size_t dirty_end = 0;
        size_t clean_lo = 0;
        size_t clean_hi = 0;
    };
    tail_state xq_tail, mixq_tail;
    int cap_L_padded = 0;
    int cur_L_padded = 0;

    qwen3_5vl_common_buffers(){}

    /// f(the x operand of the matmuls reading x)
    template <typename F> auto mm_x(F&& f) { return acc16 ? f(xq) : f(x); }
    /// the normed x on the host
    bf16* xn() { return acc16 ? xh.data() : x.data(); }
    static void mark_dirty(tail_state* s, size_t b0, size_t b1) {
        s->dirty_end = std::max(s->dirty_end, b1);
        if (s->clean_lo < s->clean_hi) {
            if (b1 <= s->clean_lo || b0 >= s->clean_hi) return;
            if (b0 <= s->clean_lo && b1 >= s->clean_hi) { s->clean_lo = s->clean_hi = 0; }
            else if (b0 <= s->clean_lo) { s->clean_lo = b1; }
            else if (b1 >= s->clean_hi) { s->clean_hi = b0; }
            else if (b0 - s->clean_lo >= s->clean_hi - b1) { s->clean_hi = b0; }
            else { s->clean_lo = b1; }
        }
    }
    /// acc16: the padding rows of a pack are zero, as the stock path's x rows [L, L_padded) are: the projections'
    /// padding rows reach the conv1d and the delta net, so stale rows of an earlier prompt would change the result.
    /// Zeroes and flushes [used, min(dirty_end, limit)) excluding [clean_lo, clean_hi).
    static void clear_tail(buffer<u8>& dst, size_t used, size_t limit, tail_state* s) {
        const size_t end = std::min(s->dirty_end, limit);
        if (end <= used) return;
        auto zero_flush = [&](size_t a, size_t b) {
            if (a < b) {
                memset(dst.data() + a, 0, b - a);
                dst.sync_range_to_device_exact(a, b - a);
            }
        };
        if (s->clean_lo < s->clean_hi && s->clean_hi > used && s->clean_lo < end) {
            zero_flush(used, std::min(end, s->clean_lo));
            zero_flush(std::max(used, s->clean_hi), end);
        } else {
            zero_flush(used, end);
        }
        if (end >= s->dirty_end) {
            s->dirty_end = used;
            s->clean_lo = s->clean_hi = 0;
        } else {
            const size_t new_hi = (s->clean_lo <= end && s->clean_hi > end) ? s->clean_hi : end;
            s->clean_lo = used;
            s->clean_hi = new_hi;
        }
    }
    /// acc16: the rms norm of rows [0, L) of residual into xh and xq, each 8 rows packed while in cache.
    /// add: residual += add first, row by row in the same pass (the block's output); keep_xh = false: xh is
    /// scratch (only xq is read afterwards, as by the MLP)
    void norm_pack(bf16* residual, const bf16* w, int L, uint32_t D, const bf16* add = nullptr, bool keep_xh = true) {
        if (keep_xh) memset(xh.data() + (size_t)L * D, 0, (size_t)(8 * ((L + 7) / 8) - L) * D * sizeof(bf16));
        norm_pack_rows(residual, w, 0, L, D, add, keep_xh, true);
    }
    bool host_opt = std::getenv("QWEN35_NO_HOST_OPT") == nullptr;
    /// rows [r0, r1) only (r0 a multiple of 8); last: r1 = L, the stale rows past it are cleared too
    void norm_pack_rows(bf16* residual, const bf16* w, int r0, int r1, uint32_t D, const bf16* add, bool keep_xh, bool last) {
        const int g0 = r0 / 8, g1 = (r1 + 7) / 8;
        if (host_opt && D % 16 == 0) {
            const size_t gb = qwen3_5vl_acc16::x_bytes(8, D);
            uint8_t* xq_ptr = xq.data();
            bf16* xh_ptr = keep_xh ? xh.data() : nullptr;
            #pragma omp parallel for num_threads(qwen3_5vl_acc16::PACK_THREADS) schedule(static)
            for (int g = g0; g < g1; g++) {
                uint8_t* dst = xq_ptr + g * gb;
                bf16* h = xh_ptr ? xh_ptr + (size_t)8 * g * D : nullptr;
                const int n = std::min(r1 - 8 * g, 8);
                bf16* x = residual + (size_t)8 * g * D;
                const bf16* a = add ? add + (size_t)8 * g * D : nullptr;
                qwen3_5vl_acc16::norm_pack_group(dst, n, x, a, w, h, D);
            }
            flush_pack_rows(xq, r0, r1, D, last);
            return;
        }
        #pragma omp parallel num_threads(qwen3_5vl_acc16::PACK_THREADS)
        {
            std::vector<bf16> tmp(keep_xh ? 0 : (size_t)8 * D);
            #pragma omp for schedule(static)
            for (int g = g0; g < g1; g++) {
                bf16* h = keep_xh ? xh.data() + (size_t)8 * g * D : tmp.data();
                const int n = std::min(r1 - 8 * g, 8);
                for (int r = 0; r < n; r++) {
                    bf16* x = residual + (size_t)(8 * g + r) * D;
                    if (add) cpu_func::_add_row(x, add + (size_t)(8 * g + r) * D, D);
                    cpu_func::_rms_norm_row(h + (size_t)r * D, x, w, D);
                }
                if (!keep_xh && n < 8) memset(h + (size_t)n * D, 0, (size_t)(8 - n) * D * sizeof(bf16));
                qwen3_5vl_acc16::pack_group(xq.data() + g * qwen3_5vl_acc16::x_bytes(8, D), h, D);
            }
        }
        flush_pack_rows(xq, r0, r1, D, last);
    }
    /// fused fill_pack_rows of a * b directly into bfp16 tiles (zero scratch allocation)
    void fill_pack_mul_rows(buffer<u8>& dst, int r0, int r1, uint32_t D, const bf16* a, const bf16* b) {
        if (!host_opt || D % 16 != 0) {
            fill_pack_rows(dst, r0, r1, D, [&](int ll, bf16* out) {
                cpu_func::_elementwise_mul(out, const_cast<bf16*>(a) + (size_t)ll * D, const_cast<bf16*>(b) + (size_t)ll * D, D);
            });
            return;
        }
        const int g0 = r0 / 8, g1 = (r1 + 7) / 8;
        const size_t gb = qwen3_5vl_acc16::x_bytes(8, D);
        #pragma omp parallel for num_threads(qwen3_5vl_acc16::PACK_THREADS) schedule(static)
        for (int g = g0; g < g1; g++) {
            uint8_t* d = dst.data() + g * gb;
            const int n = std::min(r1 - 8 * g, 8);
            qwen3_5vl_acc16::mul_pack_group(d, n, a + (size_t)(8 * g) * D, b + (size_t)(8 * g) * D, D);
        }
    }
    /// acc16: rows [0, L) of f(row, out) -> mixq, f writing row's D values to out (the padding rows are zero), flushed
    template <typename F> void make_pack(buffer<u8>& dst, int L, uint32_t D, F&& f) {
        fill_pack(dst, L, D, f);
        flush_pack(dst, L, D);
    }
    template <typename F> void fill_pack(buffer<u8>& dst, int L, uint32_t D, F&& f) { fill_pack_rows(dst, 0, L, D, f); }
    /// rows [r0, r1) only (r0 a multiple of 8)
    template <typename F> void fill_pack_rows(buffer<u8>& dst, int r0, int r1, uint32_t D, F&& f) {
        const int g0 = r0 / 8, g1 = (r1 + 7) / 8;
        #pragma omp parallel num_threads(qwen3_5vl_acc16::PACK_THREADS)
        {
            std::vector<bf16> rows((size_t)8 * D);
            #pragma omp for schedule(static)
            for (int g = g0; g < g1; g++) {
                const int n = std::min(r1 - 8 * g, 8);
                for (int r = 0; r < n; r++) f(8 * g + r, rows.data() + (size_t)r * D);
                if (n < 8) memset(rows.data() + (size_t)n * D, 0, (size_t)(8 - n) * D * sizeof(bf16));
                qwen3_5vl_acc16::pack_group(dst.data() + g * qwen3_5vl_acc16::x_bytes(8, D), rows.data(), D);
            }
        }
    }
    /// fill_pack_rows of the gated norm (qwen3_5vl_acc16::gated_pack_row) of rows [r0, r1) of x and gate ([.][D]),
    /// heads of hd values normed with w (bf16 [hd]). Columns [c0, c1) only (c1 = 0: D; multiples of hd), x then
    /// holding just those columns of each row, xs apart (0: D)
    void fill_pack_gated_rows(buffer<u8>& dst, int r0, int r1, uint32_t D, const bf16* x, const bf16* gate,
                              const bf16* w, uint32_t hd, uint32_t c0 = 0, uint32_t c1 = 0, size_t xs = 0) {
        if (c1 == 0) c1 = D;
        if (xs == 0) xs = D;
        alignas(64) float wf[256];
        for (uint32_t i = 0; i < hd; i++) wf[i] = (float)w[i];
        const int g0 = r0 / 8, g1 = (r1 + 7) / 8;
        const size_t gb = qwen3_5vl_acc16::x_bytes(8, D);
        #pragma omp parallel for num_threads(qwen3_5vl_acc16::PACK_THREADS) schedule(static)
        for (int g = g0; g < g1; g++) {
            uint8_t* d = dst.data() + g * gb + (size_t)c0 / 8 * qwen3_5vl_acc16::TILE_BYTES;
            const int n = std::min(r1 - 8 * g, 8);
            qwen3_5vl_acc16::gated_pack_group(d, n, x + (size_t)(8 * g) * xs, xs, gate + (size_t)(8 * g) * D + c0, D,
                                              wf, c1 - c0, hd);
        }
    }
    void flush_pack(buffer<u8>& dst, int L, uint32_t D) {
        const size_t used = qwen3_5vl_acc16::x_bytes((size_t)(L + 7) / 8 * 8, D);
        dst.sync_range_to_device_exact(0, used);
        tail_state* s = &dst == &xq ? &xq_tail : &mixq_tail;
        mark_dirty(s, 0, used);
        const size_t limit = cur_L_padded ? qwen3_5vl_acc16::x_bytes((size_t)cur_L_padded, D) : dst.size();
        clear_tail(dst, used, limit, s);
    }
    /// rows [r0, r1) of a pack filled by fill_pack_rows; last: r1 = L, the stale rows past it are cleared too
    void flush_pack_rows(buffer<u8>& dst, int r0, int r1, uint32_t D, bool last) {
        const size_t b0 = qwen3_5vl_acc16::x_bytes((size_t)r0, D), b1 = qwen3_5vl_acc16::x_bytes((size_t)(r1 + 7) / 8 * 8, D);
        dst.sync_range_to_device_exact(b0, b1 - b0);
        tail_state* s = &dst == &xq ? &xq_tail : &mixq_tail;
        mark_dirty(s, b0, b1);
        if (last) {
            const size_t limit = cur_L_padded ? qwen3_5vl_acc16::x_bytes((size_t)cur_L_padded, D) : dst.size();
            clear_tail(dst, b1, limit, s);
        }
    }
    /// xq rows [L, L + n) = rows [L - n, L) (L >= n), flushed; the next pack clears them (the conv mm's raw rows)
    void repeat_tail_rows(int L, int n, uint32_t D) {
        const size_t gb = qwen3_5vl_acc16::x_bytes(8, D);
        for (int i = 0; i < n; i++) {
            const int s = L - n + i, d = L + i;
            const uint8_t* ps = xq.data() + (size_t)(s / 8) * gb + (s % 8) * 9;
            uint8_t* pd = xq.data() + (size_t)(d / 8) * gb + (d % 8) * 9;
            for (uint32_t kt = 0; kt < D / 8; kt++) memcpy(pd + kt * qwen3_5vl_acc16::TILE_BYTES, ps + kt * qwen3_5vl_acc16::TILE_BYTES, 9);
        }
        const size_t b0 = qwen3_5vl_acc16::x_bytes((size_t)L / 8 * 8, D), b1 = qwen3_5vl_acc16::x_bytes((size_t)(L + n + 7) / 8 * 8, D);
        xq.sync_range_to_device_exact(b0, b1 - b0);
        mark_dirty(&xq_tail, b0, b1);
    }
};

struct qwen3_5vl_linear_block_prefill_context{
    int L_padded_old = -1;
    int L_old = -1;
    qwen3_5vl_desc* desc;
    qwen3_5vl_npu_sequence* seq_gen;
    qwen3_5vl_common_buffers* common_bufs;

    npu_app linear_qkv_proj;
    npu_app linear_g_proj;
    npu_app linear_o_proj;
    npu_app conv1d;
    npu_app deltanet;

    buffer<bf16> qkv;
    buffer<bf16> conv_qkv;
    buffer<float> alpha_beta;
    // grow-only BO reuse across L_padded sizes; QWEN35_NO_BO_REUSE=1 reallocates on every L_padded change
    bool bo_reuse = std::getenv("QWEN35_NO_BO_REUSE") == nullptr;
    int bo_cap_L = 0;
    int qkv_seq_L = -1, g_seq_L = -1, o_seq_L = -1, conv1d_seq_L = -1;

    // control-packet switches (qwen3_5vl_launch.hpp): conv1d and the delta net run as guests in the mm context,
    // one window per layer; null without them
    qwen3_5vl_launch* ll;
    npu_app_manager* gemm_mgr;
    // the switches into and out of the delta net's app (gdn or gdn0, see qwen3_5vl_prefill_context)
    std::string sw_to_gdn = "conv_then_gdn";
    std::string sw_from_gdn = "gdn_then_mm";
    // the block conv1d app (convb): its switches and gen_seq_conv1d's conv_block
    bool conv_block = false;
    std::string sw_to_conv = "mm_then_conv";
    // mm_acc16s.xclbin's act 6: the qkv projection with conv1d + silu + l2 in its epilogue (qwen3_5vl_acc16::
    // gen_mm_conv), then the switch mm_then_<gdn> straight into the delta net; set when the switches have it, for
    // L % 512 in 1 .. 509 (else the qkv projection + conv1d app). Taps per layer (keyed by its ssm_weights), the conv
    // state rows rewritten into them every call.
    bool conv_mm = false;
    bool cold_mm_first = true;
    std::vector<bf16> conv_tail_buf;
    std::string sw_mm_to_gdn;
#if !defined(FLM_USE_HRX)
    bool cache_lin_rl = std::getenv("QWEN35_NO_LIN_RL") == nullptr;
    const void* lin_rl_xq = nullptr;
    const void* lin_rl_conv = nullptr;
    const void* lin_rl_ab = nullptr;
    const void* lin_rl_am = nullptr;
    int lin_rl_L = -1;
    std::map<std::tuple<const void*, const void*, int, bool, bool>, xrt::runlist> lin_rl_cache;
    // Cached xrt::run objects for z_chunk2, o_chunk2, and linear_conv_mm (eliminates ~100 create_run allocs/prefill)
    const void* z2_run_gate = nullptr;
    const void* z2_run_xq = nullptr;
    std::map<std::pair<const void*, int>, qwen3_5vl_run> z2_run_cache;
    const void* o2_run_x = nullptr;
    const void* o2_run_mixq = nullptr;
    std::map<std::pair<const void*, int>, qwen3_5vl_run> o2_run_cache;
    const void* cmm_run_out = nullptr;
    const void* cmm_run_xq = nullptr;
    int cmm_run_L = -1;
    std::map<const void*, qwen3_5vl_run> cmm_run_cache;
#endif
    npu_app linear_conv_mm;
    int conv_mm_L = -1;
    std::map<const void*, buffer<u8>> conv_taps;

    // host stages overlapped with the projections, ranged qkv syncs; QWEN35_NO_OVERLAP=1 keeps the serial path
    bool overlap = std::getenv("QWEN35_NO_OVERLAP") == nullptr;
    // only the conv state rows of the cache cross in the overlapped path; QWEN35_NO_GEMM_FUSE=1 syncs all of it
    bool ranged_state = std::getenv("QWEN35_NO_GEMM_FUSE") == nullptr;
    // acc16: the o projection as one run per 512 rows, each started once the gated norm has packed its rows, so the
    // host norms the next rows while the array projects; QWEN35_NO_PIPE=1 keeps one run after the whole norm
    bool pipe = std::getenv("QWEN35_NO_PIPE") == nullptr;
    // the pipelined gated norm as one pass per row straight into the bfp16 pack (bit-exact); QWEN35_NO_GN_FUSE=1 keeps
    // the copy + norm + pack_group path
    bool gn_fuse = std::getenv("QWEN35_NO_GN_FUSE") == nullptr;
    // conv mm path: the delta net writes after_mix head group major (one block per 8 heads, the order it computes
    // them in) and the host gated norms + packs each group while the array computes the next ones; the last group
    // goes chunk by chunk ahead of the o projection runs. QWEN35_NO_GN_OVERLAP=1 keeps the norm after the window.
    bool gn_overlap = std::getenv("QWEN35_NO_GN_OVERLAP") == nullptr;
    // group G - 1 chunk-level sentinel polling: pack + flush chunks 0 .. chunks - 2 of the last head group while
    // deltanet still runs, then launch o_chunk[0 .. packed - 1] immediately after rl.wait().
    // QWEN35_NO_GN_CHUNK_OVERLAP=1 packs all chunks of group G - 1 after rl.wait().
    bool gn_chunk_ovl = std::getenv("QWEN35_NO_GN_CHUNK_OVERLAP") == nullptr;
    // the L and layout the delta net sequence was made for
    int dn_L = -1;
    bool dn_gm = false;
    std::vector<npu_app> o_chunk, o_chunk2;
    npu_app_manager* o_mgr;
    npu_app_manager* conv1d_mgr = nullptr;
    npu_app_manager* dn_mgr = nullptr;
    // defer_o: the chunk runs are left started in o_pending, x unsynced (the caller waits them chunk by chunk)
    bool defer_o = false;
    std::vector<qwen3_5vl_run> o_pending;
    // alpha / beta of the layer keyed ab_for (its ssm_weights) for ab_L rows, made by the previous layer's MLP residual
    // pass (ab_rows); the conv mm path then runs the projections and the delta net as one window
    const void* ab_for = nullptr;
    int ab_L = -1;
    // ab_defer: defer the last chunk's alpha/beta to run on host while linear_conv_mm executes on the NPU
    // (alpha_beta is computed and synced before deltanet is submitted). QWEN35_NO_AB_DEFER=1: inline in MLP pass.
    bool ab_defer = std::getenv("QWEN35_NO_AB_DEFER") == nullptr;
    // ab_hm: store alpha_beta head-major [2][H][L_ssm_padded] so GDN shim DMA reads contiguous bursts instead of 4-byte strides.
    // QWEN35_NO_AB_HM=1 keeps token-major [2][L_padded][H].
    bool ab_hm = std::getenv("QWEN35_NO_AB_HM") == nullptr;
    std::vector<float> ab_tmp_a, ab_tmp_b;
    const void* ab_started_for = nullptr;
    int ab_started_L = -1;
    int ab_tail_r0 = 0;
    int ab_tail_r1 = 0;
    // z_ahead: the z projection of 512-row chunks before the last started from the same pass as their rows are normed
    // (z_start), so the array has work queued while the host norms the last chunk; the window projects the rest.
    // QWEN35_NO_Z_AHEAD=1 projects all rows in the window.
    bool z_ahead = std::getenv("QWEN35_NO_Z_AHEAD") == nullptr;
    // z_last: the last chunk's too, started before its alpha / beta, so the array is not idle while the host makes
    // them (its padding rows' z, from x rows the window's tail repeat rewrites, is never read). QWEN35_NO_Z_LAST=1:
    // the window projects it.
    bool z_last = std::getenv("QWEN35_NO_Z_LAST") == nullptr;
    std::vector<npu_app> z_chunk, z_chunk2;
    std::vector<qwen3_5vl_run> z_pending;
    const void* z_for = nullptr;
    int z_L = -1;
    bool z_is_c2 = false;
    /// wait, then drop, the z chunks started ahead. Even where a later runlist on the context has completed them, each
    /// run learns it only when waited, and XRT aborts when it destroys a run it still sees in flight (seen on Krackan).
    void z_drain() {
        for (auto& r : z_pending) flm::npu::wait_for_completion(r, "linear_z_chunk");
        z_pending.clear();
    }

    // LRU cache of previously seen padded-size states (sequences with their compiled kernels, and BOs when !bo_reuse):
    // when bo_reuse is active, up to 8 extra sizes stay parked (only lightweight npu_apps, no BO duplication), so
    // multi-length workloads (flm bench 32k..1k + 512-row speculative preambles) never regenerate sequences on return.
    // QWEN35_NO_LP_PARK=1: regenerate.
    bool lp_park = std::getenv("QWEN35_NO_LP_PARK") == nullptr;
    struct parked {
        int L_padded = -1, conv_mm_L = -1, dn_L = -1;
        int qkv_seq_L = -1, g_seq_L = -1, o_seq_L = -1, conv1d_seq_L = -1;
        bool dn_gm = false;
        npu_app qkv_proj, g_proj, o_proj, conv1d, conv_mm, deltanet;
        buffer<bf16> qkv, conv_qkv;
        buffer<float> alpha_beta;
    };
    std::vector<std::unique_ptr<parked>> parks;
    std::unique_ptr<parked> make_parked() {
        auto p = std::make_unique<parked>();
        p->qkv_proj = gemm_mgr->create_app();
        p->g_proj = gemm_mgr->create_app();
        p->o_proj = gemm_mgr->create_app();
        p->conv_mm = gemm_mgr->create_app();
        p->conv1d = conv1d_mgr->create_app();
        p->deltanet = dn_mgr->create_app();
        return p;
    }
    void swap_park(parked& p) {
        std::swap(L_padded_old, p.L_padded);
        std::swap(conv_mm_L, p.conv_mm_L);
        std::swap(dn_L, p.dn_L);
        std::swap(dn_gm, p.dn_gm);
        std::swap(qkv_seq_L, p.qkv_seq_L);
        std::swap(g_seq_L, p.g_seq_L);
        std::swap(o_seq_L, p.o_seq_L);
        std::swap(conv1d_seq_L, p.conv1d_seq_L);
        std::swap(linear_qkv_proj, p.qkv_proj);
        std::swap(linear_g_proj, p.g_proj);
        std::swap(linear_o_proj, p.o_proj);
        std::swap(conv1d, p.conv1d);
        std::swap(linear_conv_mm, p.conv_mm);
        std::swap(deltanet, p.deltanet);
        if (!bo_reuse) {
            std::swap(qkv, p.qkv);
            std::swap(conv_qkv, p.conv_qkv);
            std::swap(alpha_beta, p.alpha_beta);
        }
    }
    void park_for(int L_padded) {
        for (size_t i = 0; i < parks.size(); i++) {
            if (parks[i]->L_padded == L_padded) {
                swap_park(*parks[i]);
                if (i > 0) std::rotate(parks.begin(), parks.begin() + (ptrdiff_t)i, parks.begin() + (ptrdiff_t)i + 1);
                return;
            }
        }
        const size_t max_parks = bo_reuse ? 8u : 1u;
        if (parks.size() < max_parks) {
            auto slot = make_parked();
            swap_park(*slot);
            parks.insert(parks.begin(), std::move(slot));
        } else {
            swap_park(*parks.back());
            if (parks.size() > 1) std::rotate(parks.begin(), parks.end() - 1, parks.end());
        }
    }
    /// grow-only o_chunk apps and linear block BOs for at least L_padded rows
    void ensure_bo(int L_padded) {
        if (common_bufs->acc16 && pipe) {
            const uint32_t R = qwen3_5vl_acc16::ROUND_M;
            const int nchunks = L_padded / (int)R;
            while ((int)o_chunk.size() < nchunks) {
                const size_t c = o_chunk.size();
                o_chunk.push_back(o_mgr->create_app());
                qwen3_5vl_acc16::gen_mm(o_chunk[c].seq(), R, desc->Linear_DV, {{desc->D, c * R * desc->D}},
                                        desc->get_linear_o_offset(), 0, qwen3_5vl_acc16::x_bytes(c * R, desc->Linear_DV),
                                        false, seq_gen->mm_share);
            }
            if (seq_gen->mm_share && L_padded >= 1024 && L_padded % 1024 == 0) {
                const uint32_t R2 = 2 * R;
                const int nchunks2 = L_padded / (int)R2;
                while ((int)o_chunk2.size() < nchunks2) {
                    const size_t c = o_chunk2.size();
                    o_chunk2.push_back(o_mgr->create_app());
                    qwen3_5vl_acc16::gen_mm(o_chunk2[c].seq(), R2, desc->Linear_DV, {{desc->D, c * R2 * desc->D}},
                                            desc->get_linear_o_offset(), 0, qwen3_5vl_acc16::x_bytes(c * R2, desc->Linear_DV),
                                            false, seq_gen->mm_share);
                }
            }
        }
        if (bo_reuse ? (L_padded > bo_cap_L) : (L_padded_old != L_padded)) {
            qkv = this->linear_qkv_proj.create_bo_buffer<bf16>((size_t)(L_padded + 3) * (desc->Linear_DQ + desc->Linear_DK + desc->Linear_DV));
            conv_qkv = this->linear_qkv_proj.create_bo_buffer<bf16>((size_t)L_padded * (desc->Linear_DQ + desc->Linear_DK + desc->Linear_DV));
            alpha_beta = this->linear_qkv_proj.create_bo_buffer<float>((size_t)L_padded * desc->linear_num_v_heads * 2);
            memset(alpha_beta.data(), 0, alpha_beta.size() * sizeof(float));
            // the constructor's zero fill leaves dirty cache lines: flushed now, a late eviction would land on the NPU's
            // output
            qkv.sync_to_device(); conv_qkv.sync_to_device();
            bo_cap_L = L_padded;
        }
    }
    /// the state made for L_padded active (the parked one swapped in when it is); false when neither is
    bool use_size(int L_padded) {
        if (lp_park && L_padded_old != L_padded) {
            for (size_t i = 0; i < parks.size(); i++) {
                if (parks[i]->L_padded == L_padded) {
                    swap_park(*parks[i]);
                    if (i > 0) std::rotate(parks.begin(), parks.begin() + (ptrdiff_t)i, parks.begin() + (ptrdiff_t)i + 1);
                    break;
                }
            }
        }
        return L_padded_old == L_padded;
    }

    /// start the z projection of 512-row chunk c of the layer keyed ssm_weights (rows normed in xq); chunks in order
    /// from 0 (the last only with z_last). False (nothing started) where the window path will not take it.
    bool z_start(int c, int L, buffer<u8>& proj_weights, buffer<bf16>& ssm_weights) {
        const int R = (int)qwen3_5vl_acc16::ROUND_M, L_padded = (L + R - 1) / R * R;
        if (!z_ahead || (!bo_reuse && !use_size(L_padded)) || (!z_last && (c + 1) * R >= L)) return false;
        if (bo_reuse) ensure_bo(L_padded);
        if (!merge_ok(L)) return false;
        if (c == 0) { z_drain(); z_for = ssm_weights.data(); z_L = L; z_is_c2 = false; }
        if (z_for != ssm_weights.data() || z_L != L || z_is_c2 || (int)z_pending.size() != c) return false;
        z_chunk_app(c);
        z_pending.push_back(z_chunk[c].create_run(common_bufs->gate, common_bufs->xq, proj_weights));
        z_pending.back().start();
        return true;
    }
    /// start the z projection of 1024-row chunk c2 ([1024 c2, 1024 (c2 + 1)))
    bool z_start2(int c2, int L, buffer<u8>& proj_weights, buffer<bf16>& ssm_weights) {
        const int R = (int)qwen3_5vl_acc16::ROUND_M, R2 = 2 * R, L_padded = (L + R - 1) / R * R;
        if (!z_ahead || !seq_gen->mm_share || L_padded % R2 != 0 || (!bo_reuse && !use_size(L_padded)) || (!z_last && (c2 + 1) * R2 >= L)) return false;
        if (bo_reuse) ensure_bo(L_padded);
        if (!merge_ok(L)) return false;
        if (c2 == 0) { z_drain(); z_for = ssm_weights.data(); z_L = L; z_is_c2 = true; }
        if (z_for != ssm_weights.data() || z_L != L || !z_is_c2 || (int)z_pending.size() != c2) return false;
        while ((int)z_chunk2.size() <= c2) {
            const size_t k = z_chunk2.size();
            z_chunk2.push_back(gemm_mgr->create_app());
            qwen3_5vl_acc16::gen_mm(z_chunk2[k].seq(), (uint32_t)R2, desc->D, {{desc->Linear_DV, k * R2 * desc->Linear_DV}},
                                    desc->get_linear_g_offset(), 1, qwen3_5vl_acc16::x_bytes(k * R2, desc->D), false,
                                    seq_gen->mm_share);
        }
#if !defined(FLM_USE_HRX)
        if (L_padded <= 2048) {
            if (z2_run_gate != common_bufs->gate.data() || z2_run_xq != common_bufs->xq.data()) {
                z2_run_cache.clear();
                z2_run_gate = common_bufs->gate.data();
                z2_run_xq = common_bufs->xq.data();
            }
            auto zkey = std::make_pair((const void*)proj_weights.data(), c2);
            auto zit = z2_run_cache.find(zkey);
            if (zit == z2_run_cache.end()) {
                zit = z2_run_cache.emplace(zkey, z_chunk2[c2].create_run(common_bufs->gate, common_bufs->xq, proj_weights)).first;
            }
            zit->second.start();
            z_pending.push_back(zit->second);
        } else {
            z2_run_cache.clear();
            z_pending.push_back(z_chunk2[c2].create_run(common_bufs->gate, common_bufs->xq, proj_weights));
            z_pending.back().start();
        }
#else
        z_pending.push_back(z_chunk2[c2].create_run(common_bufs->gate, common_bufs->xq, proj_weights));
        z_pending.back().start();
#endif
        return true;
    }
    /// the app projecting z of 512-row chunk c (made on first use; independent of L)
    npu_app& z_chunk_app(int c) {
        const uint32_t R = qwen3_5vl_acc16::ROUND_M;
        while ((int)z_chunk.size() <= c) {
            const size_t k = z_chunk.size();
            z_chunk.push_back(gemm_mgr->create_app());
            qwen3_5vl_acc16::gen_mm(z_chunk[k].seq(), R, desc->D, {{desc->Linear_DV, k * R * desc->Linear_DV}},
                                    desc->get_linear_g_offset(), 1, qwen3_5vl_acc16::x_bytes(k * R, desc->D), false,
                                    seq_gen->mm_share);
        }
        return z_chunk[c];
    }

    /// the conv mm path with the head group overlap (forward's gm) for L, where alpha / beta ahead pay off
    bool merge_ok(int L) const {
#if defined(FLM_USE_HRX)
        return false;
#else
        const uint32_t hd_v = desc->Linear_DV / desc->linear_num_v_heads;
        const uint32_t l2_rounds = (desc->Linear_DQ + desc->Linear_DK) / qwen3_5vl_acc16::ROUND_N;
        return conv_mm && ll && common_bufs->acc16 && qwen3_5vl_acc16::supports_conv(L, desc->D, desc->Linear_DQKV, l2_rounds)
            && gn_overlap && pipe && gn_fuse && !o_chunk.empty() && hd_v % 16 == 0 && hd_v <= 256
            && desc->linear_num_v_heads % 8 == 0;
#endif
    }
    // ab_fast: alpha and beta of RB rows in one pass, four outputs at a time (each x and weight load used RB / 4 times);
    // the same per-lane products and sums as _cpu_mm, so bit-identical. QWEN35_NO_AB_FAST=1: _cpu_mm.
    bool ab_fast = std::getenv("QWEN35_NO_AB_FAST") == nullptr;
    /// rows [row, row + RB) of alpha (ap) and beta (bp), H outputs each, from x (row i0 at x + i0 * D)
    template <int RB>
    void ab_mm(float* ap, float* bp, const bf16* wa, const bf16* wb, const bf16* x, int row, int i0, int H) const {
        const int K = desc->D;
        for (int o = 0; o < 2 * H; o += 4) {
            const bf16* w = (o < H ? wa + (size_t)o * K : wb + (size_t)(o - H) * K);
            float* y = (o < H ? ap + o : bp + (o - H));
            __m512 acc[RB][4];
            for (int r = 0; r < RB; r++)
                for (int j = 0; j < 4; j++) acc[r][j] = _mm512_setzero_ps();
            for (int k = 0; k < K; k += 16) {
                __m512 wv[4];
                for (int j = 0; j < 4; j++) wv[j] = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(w + (size_t)j * K + k)));
                for (int r = 0; r < RB; r++) {
                    const __m512 xv = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(x + (size_t)(i0 + r) * K + k)));
                    for (int j = 0; j < 4; j++) acc[r][j] = _mm512_fmadd_ps(xv, wv[j], acc[r][j]);
                }
            }
            for (int r = 0; r < RB; r++)
                for (int j = 0; j < 4; j++) y[(size_t)(row + r) * H + j] = _mm512_reduce_add_ps(acc[r][j]);
        }
    }
    /// rows [row, row + m) of alpha (ap) and beta (bp), H outputs each, from x (row 0 at x), iterating 4 weight rows
    /// at a time on the outside so weights stay L1D-resident across all m rows of the thread (bit-exact with ab_mm).
    /// static: called inside an OpenMP loop nested in a lambda (MSVC /openmp rejects implicit this there).
    static void ab_mm_reuse(float* ap, float* bp, const bf16* wa, const bf16* wb, const bf16* x, int row, int m, int H, int K) {
        for (int o = 0; o < 2 * H; o += 4) {
            const bf16* w = (o < H ? wa + (size_t)o * K : wb + (size_t)(o - H) * K);
            float* y = (o < H ? ap + o : bp + (o - H));
            int i = 0;
            for (; i + 4 <= m; i += 4) {
                __m512 acc[4][4];
                for (int r = 0; r < 4; r++)
                    for (int j = 0; j < 4; j++) acc[r][j] = _mm512_setzero_ps();
                for (int k = 0; k < K; k += 16) {
                    __m512 wv[4];
                    for (int j = 0; j < 4; j++) wv[j] = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(w + (size_t)j * K + k)));
                    for (int r = 0; r < 4; r++) {
                        const __m512 xv = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(x + (size_t)(i + r) * K + k)));
                        for (int j = 0; j < 4; j++) acc[r][j] = _mm512_fmadd_ps(xv, wv[j], acc[r][j]);
                    }
                }
                for (int r = 0; r < 4; r++)
                    for (int j = 0; j < 4; j++) y[(size_t)(row + i + r) * H + j] = _mm512_reduce_add_ps(acc[r][j]);
            }
            for (; i < m; i++) {
                __m512 acc[4];
                for (int j = 0; j < 4; j++) acc[j] = _mm512_setzero_ps();
                for (int k = 0; k < K; k += 16) {
                    const __m512 xv = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(x + (size_t)i * K + k)));
                    for (int j = 0; j < 4; j++) {
                        const __m512 wv = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(w + (size_t)j * K + k)));
                        acc[j] = _mm512_fmadd_ps(xv, wv, acc[j]);
                    }
                }
                for (int j = 0; j < 4; j++) y[(size_t)(row + i) * H + j] = _mm512_reduce_add_ps(acc[j]);
            }
        }
    }
    /// alpha / beta of rows [r0, r1) of the normed x (xn) into alpha_beta; last: r1 = L, the padding rows the delta net
    /// reads too (raw 0, activated) and the sync. False (nothing done) when alpha_beta is not sized for L yet.
    bool ab_rows(const bf16* xn, int r0, int r1, int L, buffer<bf16>& alpha_proj_cpu, buffer<bf16>& beta_proj_cpu,
                 buffer<bf16>& ssm_weights, bool last) {
        const int H = desc->linear_num_v_heads, L_padded = (L + 511) / 512 * 512;
        const int L_ssm_padded = (L + 127) / 128 * 128;
        if (!bo_reuse && !use_size(L_padded)) return false;
        if (bo_reuse) ensure_bo(L_padded);
        if (alpha_beta.size() < (size_t)L_padded * H * 2 || !merge_ok(L)) return false;
        float* ap = alpha_beta.data();
        float* bp = ap + (size_t)L_padded * H;
        if (ab_hm) {
            if (ab_tmp_a.size() < (size_t)L_ssm_padded * H) {
                ab_tmp_a.resize((size_t)L_ssm_padded * H);
                ab_tmp_b.resize((size_t)L_ssm_padded * H);
            }
            ap = ab_tmp_a.data();
            bp = ab_tmp_b.data();
        }
        float* A = (float*)(ssm_weights.data() + desc->get_linear_A_offset() / sizeof(bf16));
        float* dt = (float*)(ssm_weights.data() + desc->get_linear_dt_offset() / sizeof(bf16));
        const int r2 = last ? (L + 127) / 128 * 128 : r1;
        if (last) memset(ap + (size_t)L * H, 0, (size_t)(r2 - L) * H * sizeof(float));
        if (last) memset(bp + (size_t)L * H, 0, (size_t)(r2 - L) * H * sizeof(float));
        const int T = qwen3_5vl_acc16::PACK_THREADS, n = r2 - r0, per = (n + T - 1) / T;
        // one block of rows per thread; cpu_func's own parallel regions are nested, so serial
        #pragma omp parallel for num_threads(T) schedule(static)
        for (int t = 0; t < T; t++) {
            const int a = r0 + t * per, b = std::min(r2, a + per), m = std::min(b, r1) - a;
            if (a >= b) continue;
            if (m > 0 && ab_fast && desc->D % 16 == 0 && H % 4 == 0) {
                const bf16* x = xn + (size_t)a * desc->D;
                if (common_bufs->host_opt) {
                    ab_mm_reuse(ap, bp, alpha_proj_cpu.data(), beta_proj_cpu.data(), x, a, m, H, desc->D);
                } else {
                    int i = 0;
                    for (; i + 4 <= m; i += 4) ab_mm<4>(ap, bp, alpha_proj_cpu.data(), beta_proj_cpu.data(), x, a + i, i, H);
                    for (; i < m; i++) ab_mm<1>(ap, bp, alpha_proj_cpu.data(), beta_proj_cpu.data(), x, a + i, i, H);
                }
            } else if (m > 0) {
                cpu_func::_cpu_mm<bf16>(ap + (size_t)a * H, alpha_proj_cpu.data(), (bf16*)xn + (size_t)a * desc->D, m, desc->D, H);
                cpu_func::_cpu_mm<bf16>(bp + (size_t)a * H, beta_proj_cpu.data(), (bf16*)xn + (size_t)a * desc->D, m, desc->D, H);
            }
            cpu_func::_activate_a(ap + (size_t)a * H, A, dt, b - a, H);
            cpu_func::_activate_b(bp + (size_t)a * H, b - a, H);
        }
        if (ab_hm) {
            float* dst_a = alpha_beta.data();
            float* dst_b = dst_a + (size_t)L_padded * H;
            for (int r = r0; r < r2; r++) {
                const float* sa = ap + (size_t)r * H;
                const float* sb = bp + (size_t)r * H;
                for (int h = 0; h < H; h++) {
                    dst_a[(size_t)h * L_ssm_padded + r] = sa[h];
                    dst_b[(size_t)h * L_ssm_padded + r] = sb[h];
                }
            }
            if (last) {
                const size_t total_ab = (size_t)H * L_ssm_padded * sizeof(float);
                alpha_beta.sync_range_to_device_exact(0, total_ab);
                alpha_beta.sync_range_to_device_exact((size_t)L_padded * H * sizeof(float), total_ab);
            }
        } else {
            const size_t ab_off = (size_t)r0 * H * sizeof(float);
            const size_t ab_len = (size_t)(r2 - r0) * H * sizeof(float);
            alpha_beta.sync_range_to_device_exact(ab_off, ab_len);
            alpha_beta.sync_range_to_device_exact((size_t)L_padded * H * sizeof(float) + ab_off, ab_len);
        }
        if (r0 == 0) {
            ab_started_for = ssm_weights.data();
            ab_started_L = L;
        }
        if (last) {
            ab_for = ssm_weights.data();
            ab_L = L;
            ab_tail_r0 = ab_tail_r1 = 0;
        }
        return true;
    }
    /// defer the last chunk's alpha/beta [r0, r1) to run on host while linear_conv_mm executes on the NPU
    bool defer_ab_tail(int r0, int r1, int L, buffer<bf16>& ssm_weights) {
        if (!ab_defer) return false;
        if (r0 > 0 && (ab_started_for != ssm_weights.data() || ab_started_L != L)) return false;
        const int H = desc->linear_num_v_heads, L_padded = (L + 511) / 512 * 512;
        if (!bo_reuse && !use_size(L_padded)) return false;
        if (bo_reuse) ensure_bo(L_padded);
        if (alpha_beta.size() < (size_t)L_padded * H * 2 || !merge_ok(L)) return false;
        ab_for = ssm_weights.data();
        ab_L = L;
        ab_tail_r0 = r0;
        ab_tail_r1 = r1;
        return true;
    }

    qwen3_5vl_linear_block_prefill_context(
        qwen3_5vl_desc* desc,
        qwen3_5vl_npu_sequence* seq_gen,
        qwen3_5vl_common_buffers* common_bufs,
        npu_app_manager* gemm_app_manager,
        npu_app_manager* conv1d_app_manager,
        npu_app_manager* gate_delta_net_manager,
        qwen3_5vl_launch* ll = nullptr
    ) : desc(desc), seq_gen(seq_gen), common_bufs(common_bufs), ll(ll), gemm_mgr(gemm_app_manager), o_mgr(gemm_app_manager),
        conv1d_mgr(conv1d_app_manager), dn_mgr(gate_delta_net_manager)
    {
        this->linear_qkv_proj = gemm_app_manager->create_app();
        this->linear_g_proj = gemm_app_manager->create_app();
        this->linear_o_proj = gemm_app_manager->create_app();
        this->linear_conv_mm = gemm_app_manager->create_app();

        this->conv1d = conv1d_app_manager->create_app();
        this->deltanet = gate_delta_net_manager->create_app();
    }

    buffer<bf16> forward(int L, buffer<u8>& proj_weights, buffer<bf16>& ssm_weights, buffer<bf16>& cache, buffer<bf16>& alpha_proj_cpu, buffer<bf16>& beta_proj_cpu, std::function<void()>* pending_tap = nullptr) {
        PREFILL_PROF_INIT();
        int L_padded = (L + 511) / 512 * 512;
        // park the current size's state; restore any previously parked state for L_padded
        if (lp_park && L_padded_old != L_padded && L_padded_old != -1) park_for(L_padded);
        if (L_padded_old != L_padded) ensure_bo(L_padded);
        L_padded_old = L_padded;
        L_old = L;

        PREFILL_PROF_TICK("linear:seq_gen+alloc");

        // alpha / beta depend on x only: done before conv1d, so conv1d and the delta net can run back to back
        auto host_alpha_beta = [&]() {
            const int H = desc->linear_num_v_heads;
            const int D = desc->D;
            const int L_ssm_padded = (L + 127) / 128 * 128;
            float* alpha_ptr = alpha_beta.data();
            float* beta_ptr  = alpha_ptr + (size_t)L_padded * H;
            if (ab_hm) {
                if (ab_tmp_a.size() < (size_t)L_ssm_padded * H) {
                    ab_tmp_a.resize((size_t)L_ssm_padded * H);
                    ab_tmp_b.resize((size_t)L_ssm_padded * H);
                }
                alpha_ptr = ab_tmp_a.data();
                beta_ptr  = ab_tmp_b.data();
            }
            if (L_ssm_padded > L) {
                memset(alpha_ptr + (size_t)L * H, 0, (size_t)(L_ssm_padded - L) * H * sizeof(float));
                memset(beta_ptr  + (size_t)L * H, 0, (size_t)(L_ssm_padded - L) * H * sizeof(float));
            }
            float* A = (float*)(ssm_weights.data() + desc->get_linear_A_offset() / sizeof(bf16));
            float* dt = (float*)(ssm_weights.data() + desc->get_linear_dt_offset() / sizeof(bf16));
            if (ab_fast && common_bufs->host_opt && D % 16 == 0 && H % 4 == 0) {
                const bf16* xn_ptr = common_bufs->xn();
                const bf16* wa = alpha_proj_cpu.data();
                const bf16* wb = beta_proj_cpu.data();
                const int T = qwen3_5vl_acc16::PACK_THREADS, per = (L_ssm_padded + T - 1) / T;
                #pragma omp parallel for num_threads(T) schedule(static)
                for (int t = 0; t < T; t++) {
                    const int a = t * per, b = std::min(L_ssm_padded, a + per), m = std::min(b, L) - a;
                    if (a >= b) continue;
                    if (m > 0) ab_mm_reuse(alpha_ptr, beta_ptr, wa, wb, xn_ptr + (size_t)a * D, a, m, H, D);
                    cpu_func::_activate_a(alpha_ptr + (size_t)a * H, A, dt, b - a, H);
                    cpu_func::_activate_b(beta_ptr + (size_t)a * H, b - a, H);
                }
            } else {
                cpu_func::_cpu_mm<bf16>(alpha_ptr, alpha_proj_cpu.data(), common_bufs->xn(), L, D, H);
                cpu_func::_cpu_mm<bf16>(beta_ptr,  beta_proj_cpu.data(),  common_bufs->xn(), L, D, H);
                cpu_func::_activate_a(alpha_ptr, A, dt, L_ssm_padded, H);
                cpu_func::_activate_b(beta_ptr, L_ssm_padded, H);
            }
            if (ab_hm) {
                float* dst_a = alpha_beta.data();
                float* dst_b = dst_a + (size_t)L_padded * H;
                for (int r = 0; r < L_ssm_padded; r++) {
                    const float* sa = alpha_ptr + (size_t)r * H;
                    const float* sb = beta_ptr  + (size_t)r * H;
                    for (int h = 0; h < H; h++) {
                        dst_a[(size_t)h * L_ssm_padded + r] = sa[h];
                        dst_b[(size_t)h * L_ssm_padded + r] = sb[h];
                    }
                }
            }
            const size_t ab_bytes = (size_t)L_ssm_padded * H * sizeof(float);
            alpha_beta.sync_range_to_device_exact(0, ab_bytes);
            alpha_beta.sync_range_to_device_exact((size_t)L_padded * H * sizeof(float), ab_bytes);
        };
        // conv state: qkv rows [0, k-1) take the previous chunk's last k-1 rows from cache, cache takes this chunk's
        const size_t conv_state_bytes = (size_t)(desc->conv_kernel_size - 1) * desc->Linear_DQKV * sizeof(bf16);
        const size_t qkv_tail_bytes = (size_t)L * desc->Linear_DQKV * sizeof(bf16);
        // act 6: q and k (the first l2_rounds x 1024 channels) l2 normed in the epilogue too
        const uint32_t l2_rounds = (desc->Linear_DQ + desc->Linear_DK) / qwen3_5vl_acc16::ROUND_N;
        const bool use_conv_mm = conv_mm && ll && common_bufs->acc16
            && qwen3_5vl_acc16::supports_conv(L, desc->D, desc->Linear_DQKV, l2_rounds);
        buffer<u8>* taps = nullptr;
        const bool host_conv_tail = use_conv_mm && qwen3_5vl_acc16::conv_needs_host_tail(L);
        if (use_conv_mm) {
            if (conv_mm_L != L) {
                const uint32_t valid_last = (L % qwen3_5vl_acc16::ROUND_M == 0)
                    ? qwen3_5vl_acc16::ROUND_M
                    : (uint32_t)(L % qwen3_5vl_acc16::ROUND_M);
                qwen3_5vl_acc16::gen_mm_conv(linear_conv_mm.seq(), L_padded, valid_last,
                                             desc->D, desc->Linear_DQKV, l2_rounds, desc->get_linear_qkv_offset(), 0, 0);
                conv_mm_L = L;
            }
            auto it = conv_taps.find(ssm_weights.data());
            if (it == conv_taps.end()) {
                // the conv1d weights lead ssm_weights: bf16 [kernel 4][Linear_DQKV]
                buffer<u8> t = linear_conv_mm.create_bo_buffer<u8>(qwen3_5vl_acc16::conv_tap_bytes(desc->Linear_DQKV));
                memset(t.data(), 0, t.size());
                qwen3_5vl_acc16::conv_fill(t.data(), ssm_weights.data(), nullptr, desc->Linear_DQKV);
                it = conv_taps.emplace(ssm_weights.data(), std::move(t)).first;
            }
            taps = &it->second;
        }
        const uint32_t hd_v = desc->Linear_DV / desc->linear_num_v_heads;
        // 8: the delta net's columns, one head each per transaction
#if defined(FLM_USE_HRX)
        const bool gm = false;   // its consumer polls the runlist (below), which hrx::runlist cannot do
#else
        const bool gm = gn_overlap && use_conv_mm && pipe && gn_fuse && !o_chunk.empty() && hd_v % 16 == 0
            && hd_v <= 256 && desc->linear_num_v_heads % 8 == 0;
#endif
        if (dn_L != L || dn_gm != gm) {
            generate_gate_delta_net_prefill_sequence_ex(
                *deltanet.seq(),
                8, 4,
                desc->linear_num_v_heads/desc->linear_num_qk_heads, desc->linear_num_v_heads,
                128, //TODO: configute it
                L, (L + 127) / 128 * 128,
                desc->Linear_DQ/desc->linear_num_qk_heads, desc->Linear_DK/desc->linear_num_qk_heads, desc->Linear_DV/desc->linear_num_v_heads,
                0,
                // because kvcache is used to store (conv_kernel_size-1) )* (Linear_DQ + Linear_DK + Linear_DV)
                ((desc->conv_kernel_size - 1) * (desc->Linear_DQKV) ) /2,
                (L_padded * desc->linear_num_v_heads),
                gm,
                ab_hm
            );
            dn_L = L;
            dn_gm = gm;
        }
        // alpha / beta made ahead (ab_rows): the projections, the switch and the delta net as one window (merged)
        const bool ab_ahead_raw = ab_for == ssm_weights.data() && ab_L == L;
        const bool has_ab_tail = ab_ahead_raw && ab_tail_r1 > ab_tail_r0;
        const bool merged = ab_ahead_raw && gm;
        const bool ab_ahead = ab_ahead_raw && (!has_ab_tail || merged);
        const int tail_r0 = (merged && has_ab_tail) ? ab_tail_r0 : 0;
        const int tail_r1 = (merged && has_ab_tail) ? ab_tail_r1 : 0;
        ab_for = nullptr;
        ab_started_for = nullptr;
        ab_tail_r0 = ab_tail_r1 = 0;
        std::vector<qwen3_5vl_launch::hop> hops_ab;
        // z chunks [0, z_n) started ahead (z_start / z_start2; queued before this layer's window)
        const int z_n = merged && z_for == ssm_weights.data() && z_L == L ? (int)z_pending.size() : 0;
        const bool z_c2 = z_n > 0 && z_is_c2;
        z_for = nullptr;
        if (!z_n) z_drain();

        // generate full-L projection/conv1d sequences lazily only for apps this call actually executes
        if (!use_conv_mm && qkv_seq_L != L_padded) {
            seq_gen->gen_dequant_mm_512(this->linear_qkv_proj.seq(), L_padded, desc->D, (desc->Linear_DQKV), desc->get_linear_qkv_offset(), (size_t)(desc->conv_kernel_size - 1) * (desc->Linear_DQKV), 0);
            qkv_seq_L = L_padded;
        }
        if (!(merged && z_n) && g_seq_L != L_padded) {
            seq_gen->gen_dequant_mm_512(this->linear_g_proj.seq(), L_padded, desc->D, desc->Linear_DV, desc->get_linear_g_offset(), 0, 1);
            g_seq_L = L_padded;
        }
        if (!use_conv_mm && conv1d_seq_L != L_padded) {
            seq_gen->gen_seq_conv1d(this->conv1d.seq(), L_padded + (desc->conv_kernel_size - 1), desc->Linear_DQKV, L_padded, 0, conv_block);
            conv1d_seq_L = L_padded;
        }

        const size_t gate_valid_bytes = (size_t)L * desc->Linear_DV * sizeof(bf16);
        const size_t after_mix_valid_bytes = (size_t)L * desc->Linear_DV * sizeof(bf16);
        const size_t x_valid_bytes = (size_t)L * desc->D * sizeof(bf16);
        const size_t qkv_valid_bytes = (size_t)(L_padded + desc->conv_kernel_size - 1) * desc->Linear_DQKV * sizeof(bf16);
        const size_t conv_qkv_valid_bytes = (size_t)L_padded * desc->Linear_DQKV * sizeof(bf16);

#if defined(FLM_USE_HRX)
        (void)tail_r0; (void)tail_r1; (void)z_c2;   // merged needs gm, which is off here
#else
        if (merged) {
            if (!host_conv_tail) common_bufs->repeat_tail_rows(L, desc->conv_kernel_size - 1, desc->D);
            cache.sync_range_from_device_exact(0, conv_state_bytes);
            qwen3_5vl_acc16::conv_fill(taps->data(), nullptr, cache.data(), desc->Linear_DQKV);
            taps->sync_to_device();
            PREFILL_PROF_TICK("linear:conv_hist");
            if (tail_r1 > tail_r0) {
                if (z_n) {
                    const int R = (int)qwen3_5vl_acc16::ROUND_M;
                    const int z_rows_done = z_n * (z_c2 ? 2 * R : R);
                    for (int c = z_rows_done / R; c < (L + R - 1) / R; c++) {
                        z_pending.push_back(z_chunk_app(c).create_run(common_bufs->gate, common_bufs->xq, proj_weights));
                        z_pending.back().start();
                    }
                } else {
                    z_pending.push_back(common_bufs->mm_x([&](auto& xb) { return linear_g_proj.create_run(common_bufs->gate, xb, proj_weights); }));
                    z_pending.back().start();
                }
                if (L_padded <= 2048) {
                    if (cmm_run_out != conv_qkv.data() || cmm_run_xq != common_bufs->xq.data() || cmm_run_L != L) {
                        cmm_run_cache.clear();
                        cmm_run_out = conv_qkv.data();
                        cmm_run_xq = common_bufs->xq.data();
                        cmm_run_L = L;
                    }
                    auto cit = cmm_run_cache.find((const void*)proj_weights.data());
                    if (cit == cmm_run_cache.end()) {
                        cit = cmm_run_cache.emplace((const void*)proj_weights.data(),
                            linear_conv_mm.create_run(conv_qkv, common_bufs->xq, proj_weights, *taps)).first;
                    }
                    cit->second.start();
                    z_pending.push_back(cit->second);
                } else {
                    cmm_run_cache.clear();
                    z_pending.push_back(linear_conv_mm.create_run(conv_qkv, common_bufs->xq, proj_weights, *taps));
                    z_pending.back().start();
                }
                ab_rows(common_bufs->xh.data(), tail_r0, tail_r1, L, alpha_proj_cpu, beta_proj_cpu, ssm_weights, true);
                ab_for = nullptr;
                ab_started_for = nullptr;
            } else {
                hops_ab.resize(1);
                hops_ab[0].to = nullptr;
                if (z_n) {
                    const int R = (int)qwen3_5vl_acc16::ROUND_M;
                    const int z_rows_done = z_n * (z_c2 ? 2 * R : R);
                    for (int c = z_rows_done / R; c < (L + R - 1) / R; c++)
                        hops_ab[0].runs.push_back(z_chunk_app(c).create_run(common_bufs->gate, common_bufs->xq, proj_weights));
                } else
                    hops_ab[0].runs.push_back(common_bufs->mm_x([&](auto& xb) { return linear_g_proj.create_run(common_bufs->gate, xb, proj_weights); }));
                hops_ab[0].runs.push_back(common_bufs->mm_x([&](auto& xb) { return linear_conv_mm.create_run(conv_qkv, xb, proj_weights, *taps); }));
            }
        } else
#endif
        if (use_conv_mm) {
            // x rows L .. L + 2 repeat the last 3, so the conv mm's raw output rows there are the next conv state; the
            // previous chunk's conv state goes into the taps, then the z projection and the conv mm run as one
            // submission (no switch) while the host computes alpha / beta
            if (!host_conv_tail) common_bufs->repeat_tail_rows(L, desc->conv_kernel_size - 1, desc->D);
            cache.sync_range_from_device_exact(0, conv_state_bytes);
            qwen3_5vl_acc16::conv_fill(taps->data(), nullptr, cache.data(), desc->Linear_DQKV);
            taps->sync_to_device();
            PREFILL_PROF_TICK("linear:conv_hist");
            std::vector<qwen3_5vl_launch::hop> hops(1);
            hops[0].to = nullptr;
            hops[0].runs.push_back(common_bufs->mm_x([&](auto& xb) { return linear_g_proj.create_run(common_bufs->gate, xb, proj_weights); }));
            hops[0].runs.push_back(common_bufs->mm_x([&](auto& xb) { return linear_conv_mm.create_run(conv_qkv, xb, proj_weights, *taps); }));
            qwen3_5vl_launch::runlist_t rl = ll->submit(gemm_mgr, hops, nullptr);
            if (!ab_ahead) host_alpha_beta();
            PREFILL_PROF_TICK("linear:alpha_beta(overlapped)");
            flm::npu::wait_for_completion(rl, "linear_g_conv_mm window");
            // gm: the gate is first read by the gated norm, so it is synced under the delta net instead
            if (!gm) common_bufs->gate.sync_range_from_device_exact(0, gate_valid_bytes);
            PREFILL_PROF_TICK("linear:g+conv_mm+alpha_beta");
        } else
        if (overlap) {
            // alpha / beta on the host while the array runs the qkv projection, the conv state swap while it runs the z
            // projection; only the conv state rows of qkv cross between host and device
            auto qkv_run = common_bufs->mm_x([&](auto& xb) { return linear_qkv_proj.create_run(qkv, xb, proj_weights); });
            qkv_run.start();
            host_alpha_beta();
            flm::npu::wait_for_completion(qkv_run, "linear_qkv_proj");
            auto g_run = common_bufs->mm_x([&](auto& xb) { return linear_g_proj.create_run(common_bufs->gate, xb, proj_weights); });
            g_run.start();
            qkv.sync_range_from_device_exact(qkv_tail_bytes, conv_state_bytes);
            // the conv state rows lead the cache; the delta net state behind them stays on the device
            if (ranged_state) cache.sync_range_from_device_exact(0, conv_state_bytes);
            else cache.sync_from_device();
            memcpy(qkv.data(), cache.data(), conv_state_bytes);
            memcpy(cache.data(), (u8*)qkv.data() + qkv_tail_bytes, conv_state_bytes);
            if (ranged_state) cache.sync_range_to_device_exact(0, conv_state_bytes);
            else cache.sync_to_device();
            qkv.sync_range_to_device_exact(0, conv_state_bytes);
            flm::npu::wait_for_completion(g_run, "linear_g_proj");
            common_bufs->gate.sync_range_from_device_exact(0, gate_valid_bytes);
            PREFILL_PROF_TICK("linear:qkv+g_proj+alpha_beta");
        } else {
            common_bufs->mm_x([&](auto& xb) { return linear_qkv_proj(qkv, xb, proj_weights); });
            common_bufs->mm_x([&](auto& xb) { return linear_g_proj(common_bufs->gate, xb, proj_weights); });

            qkv.sync_range_from_device_exact(0, qkv_valid_bytes);
            common_bufs->gate.sync_range_from_device_exact(0, gate_valid_bytes);
            PREFILL_PROF_TICK("linear:qkv+g_proj");

            // copy cache back
            cache.sync_from_device();
            memcpy(qkv.data(), cache.data(), conv_state_bytes);
            memcpy(cache.data(), (u8*)qkv.data() + qkv_tail_bytes, conv_state_bytes);
            cache.sync_to_device();
            qkv.sync_range_to_device_exact(0, qkv_valid_bytes);
            PREFILL_PROF_TICK("linear:conv_cache");

            host_alpha_beta();
            PREFILL_PROF_TICK("linear:alpha_beta");
        }

#ifdef QWEN3_5VL_PREFILL_PROFILE
        // QWEN35_PROF_SPLIT=1 (profiling builds, switches built with PREFILL_SW_EXTRA_PAIRS=conv:mm,mm:gdn): conv1d and
        // the delta net as two windows, plus one empty window (switches only)
        static const bool prof_split = [] { const char* e = std::getenv("QWEN35_PROF_SPLIT"); return e && e[0] == '1'; }();
        if (ll && prof_split && !use_conv_mm) {
            const char* conv_back = conv_block ? "convb_then_mm" : "conv_then_mm";
            std::vector<qwen3_5vl_launch::hop> h0(1);
            h0[0].to = sw_to_conv.c_str();
            ll->window(gemm_mgr, h0, conv_back);
            PREFILL_PROF_TICK("linear:switches_only");
            std::vector<qwen3_5vl_launch::hop> h1(1);
            h1[0].to = sw_to_conv.c_str();
            h1[0].runs.push_back(conv1d.create_run(conv_qkv, qkv, ssm_weights));
            ll->window(gemm_mgr, h1, conv_back);
            PREFILL_PROF_TICK("linear:conv1d");
            std::vector<qwen3_5vl_launch::hop> h2(1);
            const std::string to_gdn = "mm_then_" + sw_from_gdn.substr(0, sw_from_gdn.find("_then_"));
            h2[0].to = to_gdn.c_str();
            h2[0].runs.push_back(deltanet.create_run(cache, conv_qkv, alpha_beta, common_bufs->after_mix));
            ll->window(gemm_mgr, h2, sw_from_gdn.c_str());
            PREFILL_PROF_TICK("linear:deltanet");
            common_bufs->after_mix.sync_range_from_device_exact(0, after_mix_valid_bytes);
            PREFILL_PROF_TICK("linear:after_mix_sync");
        } else
#endif
        if (use_conv_mm) {
            // mm -> delta net (on the conv mm's output) -> mm
            std::vector<qwen3_5vl_launch::hop> hops(1);
            hops[0].to = sw_mm_to_gdn.c_str();
            hops[0].runs.push_back(deltanet.create_run(cache, conv_qkv, alpha_beta, common_bufs->after_mix));
            bool cold = cold_mm_first;
#ifdef QWEN3_5VL_PREFILL_PROFILE
            // QWEN35_PROF_NOCOLD=1: the delta net window without cold_mm (measures its cost)
            static const bool nocold = [] { const char* e = std::getenv("QWEN35_PROF_NOCOLD"); return e && e[0] == '1'; }();
            if (nocold) cold = false;
#endif
#if !defined(FLM_USE_HRX)
            if (gm) {
                // group t of G (heads 8t ..) is the block of Lp rows x gw at t * Lp * gw of after_mix. Group t is done
                // once every column has started writing group t + 1: on each column's output channel the group's o
                // and state transfers finish before the next group's first o transfer, whose first two values (row
                // 0 of each head) overwrite a sentinel the delta net never writes (two all-ones NaNs). The last
                // group, or any once the runlist is done, waits for the runlist.
                const uint32_t G = desc->linear_num_v_heads / 8, gw = 8 * hd_v, DV = desc->Linear_DV;
                const size_t Lp = (size_t)(L + 127) / 128 * 128, gsz = Lp * gw;
                const int R = (int)qwen3_5vl_acc16::ROUND_M, chunks = (L + R - 1) / R;
                const bool chunk_ovl = gn_chunk_ovl && chunks >= 2 && G > 1;
                bf16* am = common_bufs->after_mix.data();
                const uint32_t S = 0xFFFFFFFFu;
                for (uint32_t t = 1; t < G; t++) {
                    for (uint32_t c = 0; c < 8; c++) memcpy(am + t * gsz + c * hd_v, &S, sizeof(S));
                    common_bufs->after_mix.sync_range_to_device_exact(t * gsz * sizeof(bf16), gw * sizeof(bf16));
                }
                if (chunk_ovl) {
                    const uint32_t tl = G - 1;
                    for (int ch = 1; ch < chunks; ch++) {
                        const size_t row_off = tl * gsz + (size_t)(ch * R) * gw;
                        for (uint32_t c = 0; c < 8; c++) memcpy(am + row_off + c * hd_v, &S, sizeof(S));
                        common_bufs->after_mix.sync_range_to_device_exact(row_off * sizeof(bf16), gw * sizeof(bf16));
                    }
                }
                if (merged && !hops_ab.empty()) {
                    hops_ab.push_back(std::move(hops[0]));
                    hops = std::move(hops_ab);
                }
                xrt::runlist rl_local;
                xrt::runlist* rl_ptr = nullptr;
                if (cache_lin_rl && merged && L_padded <= 2048) {
                    const bool has_tail = (tail_r1 > tail_r0);
                    if (lin_rl_xq != common_bufs->xq.data() || lin_rl_conv != conv_qkv.data() ||
                        lin_rl_ab != alpha_beta.data() || lin_rl_am != common_bufs->after_mix.data() || lin_rl_L != L) {
                        lin_rl_cache.clear();
                        lin_rl_xq = common_bufs->xq.data();
                        lin_rl_conv = conv_qkv.data();
                        lin_rl_ab = alpha_beta.data();
                        lin_rl_am = common_bufs->after_mix.data();
                        lin_rl_L = L;
                    }
                    auto key = std::make_tuple((const void*)proj_weights.data(), (const void*)cache.data(), z_n, cold, has_tail);
                    auto it = lin_rl_cache.find(key);
                    if (it == lin_rl_cache.end()) {
                        it = lin_rl_cache.emplace(key, ll->build(gemm_mgr, hops, sw_from_gdn.c_str(), cold)).first;
                    }
                    rl_ptr = &it->second;
                    rl_ptr->execute();
                } else {
                    rl_local = ll->submit(gemm_mgr, hops, sw_from_gdn.c_str(), cold);
                    rl_ptr = &rl_local;
                }
                xrt::runlist& rl = *rl_ptr;
                // pack the previous tapped layer's residual into the drafter while the NPU runs conv_mm + group 0
                // (~6.5 ms window; residual is untouched until post_attn_rms_norm)
                if (pending_tap && *pending_tap) {
                    (*pending_tap)();
                    *pending_tap = {};
                }
                // When L % 512 in {0, 510, 511}, compute the 3 raw conv-state rows on CPU while NPU runs conv_mm + group 0
                // (into a private host buffer so cache BO is untouched while deltanet runs)
                if (host_conv_tail) {
                    const int nr = (int)desc->conv_kernel_size - 1;
                    if (conv_tail_buf.size() < (size_t)nr * desc->Linear_DQKV)
                        conv_tail_buf.resize((size_t)nr * desc->Linear_DQKV);
                    qwen3_5vl_acc16::conv_state_tail_q4k(
                        conv_tail_buf.data(),
                        common_bufs->xh.data() + (size_t)(L - nr) * desc->D,
                        nr,
                        proj_weights.data() + desc->get_linear_qkv_offset(),
                        desc->D, desc->Linear_DQKV);
                }
                // merged: the z projection is done once the first group is
                const size_t gate_bytes = (size_t)L * DV * sizeof(bf16);
                if (!merged) common_bufs->gate.sync_range_from_device_exact(0, gate_bytes);
                const bf16* w = ssm_weights.data() + desc->get_linear_ssm_norm_offset() / sizeof(bf16);
                bf16* gate_rows = common_bufs->gate.data();
                bool done = false;
                for (uint32_t t = 0; t + 1 < G; t++) {
                    for (uint32_t spin = 0; !done; spin++) {
                        common_bufs->after_mix.sync_range_from_device_exact((t + 1) * gsz * sizeof(bf16), gw * sizeof(bf16));
                        bool all = true;
                        for (uint32_t c = 0; c < 8 && all; c++) {
                            uint32_t v;
                            memcpy(&v, am + (t + 1) * gsz + c * hd_v, sizeof(v));
                            all = v != S;
                        }
                        if (all) break;
                        if (spin % 16 == 15 && rl.poll()) done = true;
                        else for (int p = 0; p < 128; p++) _mm_pause();
                    }
                    if (merged && t == 0) {
                        common_bufs->gate.sync_range_from_device_exact(0, gate_bytes);
                        PREFILL_PROF_TICK("linear:mm+group0");
                    }
                    common_bufs->after_mix.sync_range_from_device_exact(t * gsz * sizeof(bf16), (size_t)L * gw * sizeof(bf16));
                    common_bufs->fill_pack_gated_rows(common_bufs->mixq, 0, L, DV, am + t * gsz, gate_rows, w, hd_v,
                                                      t * gw, (t + 1) * gw, gw);
                }
                int packed_chunks = 0;
                if (chunk_ovl && !done) {
                    const uint32_t tl = G - 1;
                    for (int ch = 0; ch + 1 < chunks && !done; ch++) {
                        const size_t next_row_off = tl * gsz + (size_t)((ch + 1) * R) * gw;
                        for (uint32_t spin = 0; !done; spin++) {
                            common_bufs->after_mix.sync_range_from_device_exact(next_row_off * sizeof(bf16), gw * sizeof(bf16));
                            bool all = true;
                            for (uint32_t c = 0; c < 8 && all; c++) {
                                uint32_t v;
                                memcpy(&v, am + next_row_off + c * hd_v, sizeof(v));
                                all = v != S;
                            }
                            if (all) break;
                            if (spin % 16 == 15 && rl.poll()) done = true;
                            else _mm_pause();
                        }
                        if (done) break;
                        const int r0 = ch * R, r1 = r0 + R;
                        common_bufs->after_mix.sync_range_from_device_exact((tl * gsz + (size_t)r0 * gw) * sizeof(bf16),
                                                                            (size_t)(r1 - r0) * gw * sizeof(bf16));
                        common_bufs->fill_pack_gated_rows(common_bufs->mixq, r0, r1, DV, am + tl * gsz, gate_rows, w, hd_v,
                                                          tl * gw, DV, gw);
                        common_bufs->flush_pack_rows(common_bufs->mixq, r0, r1, DV, false);
                        packed_chunks = ch + 1;
                    }
                }
                PREFILL_PROF_TICK("linear:gn_overlap(groups)");
                rl.wait();
                if (merged && G == 1) common_bufs->gate.sync_range_from_device_exact(0, gate_bytes);
                PREFILL_PROF_TICK("linear:conv_mm+deltanet");
                const uint32_t t = G - 1;
                std::vector<qwen3_5vl_run> runs;
                static const bool no_c1024 = std::getenv("QWEN35_NO_CHUNK1024") != nullptr;
                const bool use_o2 = !no_c1024 && seq_gen->mm_share && L_padded >= 1024 && L_padded % 1024 == 0 && (int)o_chunk2.size() >= L_padded / 1024;
                if (use_o2) {
                    const int R2 = 2 * R, nchunks2 = L_padded / R2;
                    for (int c2 = 0; c2 < nchunks2; c2++) {
                        const int ca = 2 * c2, cb = ca + 1;
                        if (cb < packed_chunks) {
                            // Both 512-row halves were already packed and flushed during group G-1 overlap
                        } else {
                            const int first_c = std::max(ca, packed_chunks);
                            const int r0 = first_c * R, r1 = std::min(L, (cb + 1) * R);
                            common_bufs->after_mix.sync_range_from_device_exact((t * gsz + (size_t)r0 * gw) * sizeof(bf16),
                                                                                (size_t)(r1 - r0) * gw * sizeof(bf16));
                            common_bufs->fill_pack_gated_rows(common_bufs->mixq, r0, r1, DV, am + t * gsz, gate_rows, w, hd_v,
                                                              t * gw, DV, gw);
                            common_bufs->flush_pack_rows(common_bufs->mixq, r0, r1, DV, c2 == nchunks2 - 1);
                        }
                        if (L_padded <= 2048) {
                            if (o2_run_x != common_bufs->x.data() || o2_run_mixq != common_bufs->mixq.data()) {
                                o2_run_cache.clear();
                                o2_run_x = common_bufs->x.data();
                                o2_run_mixq = common_bufs->mixq.data();
                            }
                            auto okey = std::make_pair((const void*)proj_weights.data(), c2);
                            auto oit = o2_run_cache.find(okey);
                            if (oit == o2_run_cache.end()) {
                                oit = o2_run_cache.emplace(okey, o_chunk2[c2].create_run(common_bufs->x, common_bufs->mixq, proj_weights)).first;
                            }
                            oit->second.start();
                            runs.push_back(oit->second);
                        } else {
                            o2_run_cache.clear();
                            runs.push_back(o_chunk2[c2].create_run(common_bufs->x, common_bufs->mixq, proj_weights));
                            runs.back().start();
                        }
                    }
                    // Drain already-completed z/conv_mm runs while o_chunk2 executes on the NPU
                    z_drain();
                } else {
                    z_drain();
                    for (int c = 0; c < packed_chunks; c++) {
                        runs.push_back(o_chunk[c].create_run(common_bufs->x, common_bufs->mixq, proj_weights));
                        runs.back().start();
                    }
                    for (int c = packed_chunks; c < chunks; c++) {
                        const int r0 = c * R, r1 = std::min(L, r0 + R);
                        common_bufs->after_mix.sync_range_from_device_exact((t * gsz + (size_t)r0 * gw) * sizeof(bf16),
                                                                            (size_t)(r1 - r0) * gw * sizeof(bf16));
                        common_bufs->fill_pack_gated_rows(common_bufs->mixq, r0, r1, DV, am + t * gsz, gate_rows, w, hd_v,
                                                          t * gw, DV, gw);
                        common_bufs->flush_pack_rows(common_bufs->mixq, r0, r1, DV, c == chunks - 1);
                        runs.push_back(o_chunk[c].create_run(common_bufs->x, common_bufs->mixq, proj_weights));
                        runs.back().start();
                    }
                }
                // the conv state (the raw projection rows L .. L + 2) into the cache, behind the delta net's state
                if (host_conv_tail) {
                    memcpy(cache.data(), conv_tail_buf.data(), conv_state_bytes);
                    cache.sync_range_to_device_exact(0, conv_state_bytes);
                } else {
                    conv_qkv.sync_range_from_device_exact(qkv_tail_bytes, conv_state_bytes);
                    memcpy(cache.data(), (u8*)conv_qkv.data() + qkv_tail_bytes, conv_state_bytes);
                    cache.sync_range_to_device_exact(0, conv_state_bytes);
                }
                PREFILL_PROF_TICK("linear:gated_norm_fill");
                if (defer_o) {
                    o_pending = std::move(runs);
                    return buffer<bf16>(common_bufs->x.data(), (size_t)L * desc->D);
                }
                for (auto& r : runs) flm::npu::wait_for_completion(r, "linear_o_proj");
                common_bufs->x.sync_range_from_device_exact(0, x_valid_bytes);
                PREFILL_PROF_TICK("linear:o_proj");
                return buffer<bf16>(common_bufs->x.data(), (size_t)L * desc->D);
            }
#endif
            ll->window(gemm_mgr, hops, sw_from_gdn.c_str(), cold, "conv_mm+deltanet window");
            // the conv state (the raw projection rows L .. L + 2) into the cache, behind the delta net's state
            if (host_conv_tail) {
                const int nr = (int)desc->conv_kernel_size - 1;
                qwen3_5vl_acc16::conv_state_tail_q4k(
                    cache.data(),
                    common_bufs->xh.data() + (size_t)(L - nr) * desc->D,
                    nr,
                    proj_weights.data() + desc->get_linear_qkv_offset(),
                    desc->D, desc->Linear_DQKV);
                cache.sync_range_to_device_exact(0, conv_state_bytes);
            } else {
                conv_qkv.sync_range_from_device_exact(qkv_tail_bytes, conv_state_bytes);
                memcpy(cache.data(), (u8*)conv_qkv.data() + qkv_tail_bytes, conv_state_bytes);
                cache.sync_range_to_device_exact(0, conv_state_bytes);
            }
            common_bufs->after_mix.sync_range_from_device_exact(0, after_mix_valid_bytes);
            PREFILL_PROF_TICK("linear:conv_mm+deltanet");
        } else if (ll) {
            // one submission: mm -> conv1d -> delta net -> mm
            std::vector<qwen3_5vl_launch::hop> hops(2);
            hops[0].to = sw_to_conv.c_str();
            hops[0].runs.push_back(conv1d.create_run(conv_qkv, qkv, ssm_weights));
            hops[1].to = sw_to_gdn.c_str();
            hops[1].runs.push_back(deltanet.create_run(cache, conv_qkv, alpha_beta, common_bufs->after_mix));
            ll->window(gemm_mgr, hops, sw_from_gdn.c_str(), true, "conv1d+deltanet window");
            common_bufs->after_mix.sync_range_from_device_exact(0, after_mix_valid_bytes);
            PREFILL_PROF_TICK("linear:conv1d+deltanet");
        } else
        {
            conv1d(conv_qkv, qkv, ssm_weights);
            conv_qkv.sync_range_from_device_exact(0, conv_qkv_valid_bytes);
            PREFILL_PROF_TICK("linear:conv1d");

            deltanet(
                cache,
                conv_qkv,
                alpha_beta,
                common_bufs->after_mix
            );

            common_bufs->after_mix.sync_range_from_device_exact(0, after_mix_valid_bytes);
            PREFILL_PROF_TICK("linear:deltanet");
        }

        bf16* gate_rms_norm_weight_ptr = ssm_weights.data() + desc->get_linear_ssm_norm_offset() / sizeof(bf16);

        if (common_bufs->acc16) {
            // the gated norm of each row into the pack's rows, so after_mix stays as the delta net wrote it
            const uint32_t DV = desc->Linear_DV, hd = desc->Linear_DV / desc->linear_num_v_heads;
#ifdef QWEN3_5VL_PREFILL_PROFILE
            // QWEN35_PROF_TOUCH=1: read after_mix and gate once first (t = threads), to split read cost from compute
            static const int touch = [] { const char* e = std::getenv("QWEN35_PROF_TOUCH"); return e ? atoi(e) : 0; }();
            if (touch > 0) {
                const uint64_t* a = (const uint64_t*)common_bufs->after_mix.data();
                const uint64_t* b = (const uint64_t*)common_bufs->gate.data();
                const int64_t n = (int64_t)L * DV / 4;
                uint64_t s = 0;
                #pragma omp parallel for num_threads(touch) reduction(^ : s) schedule(static)
                for (int64_t i = 0; i < n; i += 8) s ^= a[i] ^ b[i];
                if (s == 0x5a5a5a5a5a5a5a5aull) printf(" ");
                PREFILL_PROF_TICK("linear:touch");
            }
#endif
            bf16* gate_rows = common_bufs->gate.data();
            auto gated_row = [&](int ll, bf16* out) {
                memcpy(out, common_bufs->after_mix.data() + (size_t)ll * DV, DV * sizeof(bf16));
                for (uint32_t head_idx = 0; head_idx < desc->linear_num_v_heads; head_idx++)
                    cpu_func::_gated_norm(out + head_idx * hd, gate_rows + (size_t)ll * DV + head_idx * hd,
                                          gate_rms_norm_weight_ptr, desc->linear_v_head_dim, 1);
            };
            if (pipe && !o_chunk.empty()) {
                const int R = (int)qwen3_5vl_acc16::ROUND_M, chunks = (L + R - 1) / R;
                std::vector<qwen3_5vl_run> runs;
                for (int c = 0; c < chunks; c++) {
                    const int r0 = c * R, r1 = std::min(L, r0 + R);
                    if (gn_fuse && hd % 16 == 0 && hd <= 256)
                        common_bufs->fill_pack_gated_rows(common_bufs->mixq, r0, r1, DV, common_bufs->after_mix.data(),
                                                          gate_rows, gate_rms_norm_weight_ptr, hd);
                    else
                        common_bufs->fill_pack_rows(common_bufs->mixq, r0, r1, DV, gated_row);
                    common_bufs->flush_pack_rows(common_bufs->mixq, r0, r1, DV, c == chunks - 1);
                    runs.push_back(o_chunk[c].create_run(common_bufs->x, common_bufs->mixq, proj_weights));
                    runs.back().start();
                }
                PREFILL_PROF_TICK("linear:gated_norm_fill");
                if (defer_o) {
                    o_pending = std::move(runs);
                    return buffer<bf16>(common_bufs->x.data(), (size_t)L * desc->D);
                }
                for (auto& r : runs) flm::npu::wait_for_completion(r, "linear_o_proj");
                common_bufs->x.sync_range_from_device_exact(0, x_valid_bytes);
                PREFILL_PROF_TICK("linear:o_proj");
                return buffer<bf16>(common_bufs->x.data(), (size_t)L * desc->D);
            }
            common_bufs->fill_pack(common_bufs->mixq, L, DV, gated_row);
            PREFILL_PROF_TICK("linear:gated_norm_fill");
            common_bufs->flush_pack(common_bufs->mixq, L, DV);
        } else {
            #pragma omp parallel for num_threads(max_prefill_thread) schedule(static)
            for(int ll = 0; ll< L; ll++){
                for(int head_idx = 0; head_idx < (int)desc->linear_num_v_heads; head_idx++){
                    uint32_t offset = (ll*desc->Linear_DV) + head_idx * (desc->Linear_DV/desc->linear_num_v_heads);

                    cpu_func::_gated_norm(
                        common_bufs->after_mix.data() + offset,
                        common_bufs->gate.data() + offset,
                        gate_rms_norm_weight_ptr,
                        desc->linear_v_head_dim, 1
                    );
                }
            }

            // the delta net writes after_mix again in the next linear layer
            common_bufs->after_mix.sync_range_to_device_exact(0, (size_t)L_padded * desc->Linear_DV * sizeof(bf16));
        }
        PREFILL_PROF_TICK("linear:gated_norm");

        if (o_seq_L != L_padded) {
            seq_gen->gen_dequant_mm_512(this->linear_o_proj.seq(), L_padded, desc->Linear_DV, desc->D, desc->get_linear_o_offset(), 0, 0);
            o_seq_L = L_padded;
        }
        // x was flushed after the input norm and the host only read it since (acc16: the host never writes x)
        if (!overlap && !common_bufs->acc16) common_bufs->x.sync_range_to_device_exact(0, (size_t)L_padded * desc->D * sizeof(bf16));
        if (common_bufs->acc16) linear_o_proj(common_bufs->x, common_bufs->mixq, proj_weights);
        else linear_o_proj(common_bufs->x, common_bufs->after_mix, proj_weights);
        common_bufs->x.sync_range_from_device_exact(0, x_valid_bytes);
        PREFILL_PROF_TICK("linear:o_proj");

        buffer<bf16> valid = buffer<bf16>(common_bufs->x.data(), (size_t)L * desc->D);
        return valid;
    }
};

struct qwen3_5vl_attn_block_prefill_context{
    qwen3_5vl_desc* desc;
    qwen3_5vl_npu_sequence* seq_gen;
    qwen3_5vl_common_buffers* common_bufs;

    int L_padded_old = -1;
    int L_begin_old = -1;

    npu_app q_proj;
    npu_app k_proj;
    npu_app v_proj;
    npu_app g_proj;
    npu_app o_proj;
    npu_app gate_proj;
    npu_app up_proj;
    npu_app down_proj;

    npu_app mha;

    buffer<bf16> q;
    buffer<bf16> k;
    buffer<bf16> v;
    buffer<bf16> g;
    buffer<bf16> g_sigmoid;

    // q, k and v in one dispatch into qkv = [q | k | v] (L_padded rows each, q first so attention reads it at offset
    // 0), their weights being stored back to back; z alone while the host ropes q and k and fills the kv cache.
    // QWEN35_NO_GEMM_FUSE=1 keeps the four projections
    npu_app qkv_proj;
    buffer<bf16> qkv;
    bool fuse = std::getenv("QWEN35_NO_GEMM_FUSE") == nullptr;
    // kv_first (fused, acc16): k / v, then q, then z queued as three runs into the same qkv / g; the host ropes k and
    // fills the cache (and its bfp16 tiles) under q, ropes and converts q under z. QWEN35_NO_KV_FIRST=1: one q / k / v run
    bool kv_first = std::getenv("QWEN35_NO_KV_FIRST") == nullptr;
    npu_app kvf_proj, qf_proj;
    // late_flush (kv_first, attnc, switches): the host's q / k rows of qkv flushed under the attention window, which
    // reads attnc's own copies, instead of before it. QWEN35_NO_QKV_LATE_FLUSH=1: before
#if !defined(FLM_USE_HRX)
    bool late_flush = std::getenv("QWEN35_NO_QKV_LATE_FLUSH") == nullptr;
#else
    bool late_flush = false;
#endif
    bool qkv_flush_late = false;

    // control-packet switches (qwen3_5vl_launch.hpp): attention runs as a guest in the mm context; null without them
    qwen3_5vl_launch* ll;
    bool cold_mm_first = true;
#if !defined(FLM_USE_HRX)
    bool cache_attn_rl = std::getenv("QWEN35_NO_ATTN_RL") == nullptr;
    const void* attn_rl_am = nullptr;
    const void* attn_rl_qb = nullptr;
    int attn_rl_L = -1;
    std::map<std::tuple<int, int, int, int, bool>, xrt::runlist> attn_rl_cache;
    // Cached xrt::run objects for kv_chunk2, qf_proj, g_proj, and attn o_chunk2
    const void* kv2_run_c = nullptr;
    const void* kv2_run_xq = nullptr;
    std::map<std::pair<const void*, int>, qwen3_5vl_run> kv2_run_cache;
    const void* qg_run_qkv = nullptr;
    const void* qg_run_g = nullptr;
    const void* qg_run_xq = nullptr;
    int qg_run_L = -1;
    std::map<const void*, std::pair<qwen3_5vl_run, qwen3_5vl_run>> qg_run_cache;
    const void* ao2_run_x = nullptr;
    const void* ao2_run_mixq = nullptr;
    std::map<std::pair<const void*, int>, qwen3_5vl_run> ao2_run_cache;
#endif
    npu_app_manager* gemm_mgr;

    // the bfp16 attention (app attnc of the switches, qwen3_5vl_attn_bfp16.hpp) when the switches have it: q and the
    // per-layer K / V^T copies go as bfp16 tiles. QWEN35_NO_ATTN_BFP16=1 keeps the bf16 kernel
    bool attnc = false;
    npu_app mha_c;
    qwen3_5vl_bfp16::attn_tiles at;
    int mha_c_L_begin = -1, mha_c_L_padded = -1, mha_c_kv_rows = -1;
    // acc16: the o projection per 512 rows, so a layer whose output rows before out_from (a multiple of 512) are not
    // needed (the last one: only its last row reaches lm_head) projects the chunks from out_from on only; x rows
    // before it are left stale. The caller sets out_from per call
    std::vector<npu_app> o_chunk, o_chunk2;
    int out_from = 0;
    // trim (kv_first, attnc, ovl): with out_from > 0 the q and g projections, q's rope and tiles and the attention
    // run for the query rows [out_from, L) only (qt_proj, gt_proj, mha_ct); k / v stay whole for the cache.
    // QWEN35_NO_LAST_Q_TRIM=1 runs every row
    bool trim = std::getenv("QWEN35_NO_LAST_Q_TRIM") == nullptr;
    npu_app qt_proj, gt_proj, mha_ct;
    int tail_from = -1, tail_L_padded = -1;
    int mha_ct_L_begin = -1, mha_ct_L_padded = -1, mha_ct_kv_rows = -1, mha_ct_row0 = -1;
    int mha_row0 = 0;   // the last prepare_attnc's q_row0: the window runs mha_ct when > 0
    // ovl (acc16 with the switches): sigmoid(g) while the attention window runs, then the gated pack per 512 rows,
    // each chunk's o projection started as its rows flush; defer_o: those runs are left started in o_pending, x
    // unsynced (the caller waits them chunk by chunk). QWEN35_NO_ATTN_OVL=1 packs all rows, then one o projection
    bool ovl = std::getenv("QWEN35_NO_ATTN_OVL") == nullptr;
    bool defer_o = false;
    std::vector<qwen3_5vl_run> o_pending;
    // kv_ahead (acc16 with switches, kv_first): per-512-row K/V projections launched from the previous layer's MLP
    // residual loop into grow-only kv_c (chunk-interleaved [c][K(R*DK), V(R*DV)]) so K/V runs overlap that layer's
    // down_proj and this layer starts Q/G behind them while host ropes K + fills cache per chunk.
    // QWEN35_NO_KV_AHEAD=1 keeps monolithic kvf_proj in attn_block::forward
#if defined(FLM_USE_HRX)
    bool kv_ahead = false;
#else
    bool kv_ahead = std::getenv("QWEN35_NO_KV_AHEAD") == nullptr;
#endif
    std::vector<npu_app> kv_chunk, kv_chunk2;
    buffer<bf16> kv_c;
    int kv_c_cap = 0;
    std::vector<qwen3_5vl_run> kv_pending;
    int kv_pending_L = -1;
    bool kv_is_c2 = false;
    bool kv_used_c = false;
    buffer<bf16>* deferred_kv_cache = nullptr;
    int deferred_kv_L_begin = 0, deferred_kv_L = 0;
    void flush_deferred_kv() {
        if (!deferred_kv_cache) return;
        deferred_kv_cache->sync_range_to_device_exact((size_t)deferred_kv_L_begin * desc->DK * sizeof(bf16), (size_t)deferred_kv_L * desc->DK * sizeof(bf16));
        deferred_kv_cache->sync_range_to_device_exact((deferred_kv_cache->size() / 2 + (size_t)deferred_kv_L_begin * desc->DV) * sizeof(bf16), (size_t)deferred_kv_L * desc->DV * sizeof(bf16));
        deferred_kv_cache = nullptr;
    }
    void kv_drain() {
        for (auto& r : kv_pending) flm::npu::wait_for_completion(r, "kv_chunk");
        kv_pending.clear();
        kv_pending_L = -1;
    }
    std::vector<bf16> k_tmp, v_tmp;
    /// True when K and V individually are not multiples of acc16's 1024-col round,
    /// but K+V together are (e.g. qwen3.5:2b: DK=512, DV=512 -> 1024).
    bool kv_interleaved() const {
        return common_bufs->acc16
            && desc->DK % qwen3_5vl_acc16::ROUND_N != 0
            && (desc->DK + desc->DV) % qwen3_5vl_acc16::ROUND_N == 0;
    }
    /// De-interleave nr rows of [K (DK) | V (DV)] from kv_src into contiguous k_tmp / v_tmp.
    void deinterleave_kv(const bf16* kv_src, int nr) {
        const uint32_t DK = desc->DK, DV = desc->DV, stride = DK + DV;
        if (k_tmp.size() < (size_t)nr * DK) k_tmp.resize((size_t)nr * DK);
        if (v_tmp.size() < (size_t)nr * DV) v_tmp.resize((size_t)nr * DV);
        const int nt = host_threads;
        #pragma omp parallel for num_threads(nt) schedule(static) if(nr >= 64)
        for (int r = 0; r < nr; r++) {
            const bf16* s = kv_src + (size_t)r * stride;
            std::memcpy(k_tmp.data() + (size_t)r * DK, s, DK * sizeof(bf16));
            std::memcpy(v_tmp.data() + (size_t)r * DV, s + DK, DV * sizeof(bf16));
        }
    }
    bool kv_start(int c, int L, buffer<u8>& proj_weights) {
        if (!kv_ahead || !fuse || !kv_first || !common_bufs->acc16 || !ll) return false;
        const bool kvi = kv_interleaved();
        if (!kvi && (desc->DK % qwen3_5vl_acc16::ROUND_N != 0 || desc->DV % qwen3_5vl_acc16::ROUND_N != 0)) return false;
        if (!qkv_weights_contiguous()) return false;
        namespace a = qwen3_5vl_acc16;
        const int R = (int)a::ROUND_M, nchunks = (L + R - 1) / R;
        const size_t chunk_stride = (size_t)R * (desc->DK + desc->DV);
        if (c == 0) {
            kv_drain();
            kv_pending_L = L;
            kv_is_c2 = false;
        }
        if (nchunks * R > kv_c_cap) {
            kv_c = gemm_mgr->create_bo_buffer<bf16>((size_t)nchunks * chunk_stride);
            kv_c.sync_to_device();
            kv_c_cap = nchunks * R;
        }
        while ((int)kv_chunk.size() < nchunks) {
            const int cc = (int)kv_chunk.size();
            kv_chunk.push_back(gemm_mgr->create_app());
            if (kvi) {
                a::gen_mm(kv_chunk.back().seq(), (uint32_t)R, desc->D,
                          {{desc->DK + desc->DV, (size_t)cc * chunk_stride}},
                          desc->get_attn_k_offset(), 0, a::x_bytes((size_t)cc * R, desc->D), false, seq_gen->mm_share);
            } else {
                a::gen_mm(kv_chunk.back().seq(), (uint32_t)R, desc->D,
                          {{desc->DK, (size_t)cc * chunk_stride}, {desc->DV, (size_t)cc * chunk_stride + (size_t)R * desc->DK}},
                          desc->get_attn_k_offset(), 0, a::x_bytes((size_t)cc * R, desc->D), false, seq_gen->mm_share);
            }
        }
        kv_pending.push_back(kv_chunk[c].create_run(kv_c, common_bufs->xq, proj_weights));
        kv_pending.back().start();
        return true;
    }
    /// 1024-row chunk variant of kv_start (reduces XRT submissions by 2x when L_padded % 1024 == 0)
    bool kv_start2(int c2, int L, buffer<u8>& proj_weights) {
        if (!kv_ahead || !fuse || !kv_first || !common_bufs->acc16 || !seq_gen->mm_share || !ll) return false;
        const bool kvi = kv_interleaved();
        if (!kvi && (desc->DK % qwen3_5vl_acc16::ROUND_N != 0 || desc->DV % qwen3_5vl_acc16::ROUND_N != 0)) return false;
        if (!qkv_weights_contiguous()) return false;
        namespace a = qwen3_5vl_acc16;
        const int R2 = 2 * (int)a::ROUND_M;
        const int L_padded = (L + (int)a::ROUND_M - 1) / (int)a::ROUND_M * (int)a::ROUND_M;
        if (L_padded % R2 != 0) return false;
        const int nchunks2 = L_padded / R2;
        const size_t chunk_stride = (size_t)R2 * (desc->DK + desc->DV);
        if (c2 == 0) {
            kv_drain();
            kv_pending_L = L;
            kv_is_c2 = true;
        }
        if (nchunks2 * R2 > kv_c_cap) {
            kv_c = gemm_mgr->create_bo_buffer<bf16>((size_t)nchunks2 * chunk_stride);
            kv_c.sync_to_device();
            kv_c_cap = nchunks2 * R2;
        }
        while ((int)kv_chunk2.size() < nchunks2) {
            const int cc = (int)kv_chunk2.size();
            kv_chunk2.push_back(gemm_mgr->create_app());
            if (kvi) {
                a::gen_mm(kv_chunk2.back().seq(), (uint32_t)R2, desc->D,
                          {{desc->DK + desc->DV, (size_t)cc * chunk_stride}},
                          desc->get_attn_k_offset(), 0, a::x_bytes((size_t)cc * R2, desc->D), false, seq_gen->mm_share);
            } else {
                a::gen_mm(kv_chunk2.back().seq(), (uint32_t)R2, desc->D,
                          {{desc->DK, (size_t)cc * chunk_stride}, {desc->DV, (size_t)cc * chunk_stride + (size_t)R2 * desc->DK}},
                          desc->get_attn_k_offset(), 0, a::x_bytes((size_t)cc * R2, desc->D), false, seq_gen->mm_share);
            }
        }
#if !defined(FLM_USE_HRX)
        if (L_padded <= 2048) {
            if (kv2_run_c != kv_c.data() || kv2_run_xq != common_bufs->xq.data()) {
                kv2_run_cache.clear();
                kv2_run_c = kv_c.data();
                kv2_run_xq = common_bufs->xq.data();
            }
            auto kkey = std::make_pair((const void*)proj_weights.data(), c2);
            auto kit = kv2_run_cache.find(kkey);
            if (kit == kv2_run_cache.end()) {
                kit = kv2_run_cache.emplace(kkey, kv_chunk2[c2].create_run(kv_c, common_bufs->xq, proj_weights)).first;
            }
            kit->second.start();
            kv_pending.push_back(kit->second);
        } else {
            kv2_run_cache.clear();
            kv_pending.push_back(kv_chunk2[c2].create_run(kv_c, common_bufs->xq, proj_weights));
            kv_pending.back().start();
        }
#else
        kv_pending.push_back(kv_chunk2[c2].create_run(kv_c, common_bufs->xq, proj_weights));
        kv_pending.back().start();
#endif
        return true;
    }
    // the host steps between the attention's array runs (rope, KV copy, bfp16 tiles, sigmoid) are short bursts with
    // the array waiting on them: the pack thread count, not max_prefill_thread
    const int host_threads = qwen3_5vl_acc16::PACK_THREADS;

    // grow-only BO reuse across L_padded sizes; QWEN35_NO_BO_REUSE=1 reallocates on every L_padded change
    bool bo_reuse = std::getenv("QWEN35_NO_BO_REUSE") == nullptr;
    int bo_cap_L = 0;
    bool bo_cap_fuse = false;
    int qkv_seq_L = -1, o_seq_L = -1;

    // LRU cache of previously seen padded-size states, as the linear block's park;
    // QWEN35_NO_LP_PARK=1: regenerate
    npu_app_manager* mha_mgr = nullptr;
    bool lp_park = std::getenv("QWEN35_NO_LP_PARK") == nullptr;
    struct parked {
        int L_padded = -1, L_begin = -1;
        int qkv_seq_L = -1, o_seq_L = -1;
        int c_L_begin = -1, c_L_padded = -1, c_kv_rows = -1;
        int ct_L_begin = -1, ct_L_padded = -1, ct_kv_rows = -1, ct_row0 = -1;
        int tail_from = -1, tail_L_padded = -1, qb_rows = 0, qb_dirty_groups = 0, qb_cap_rows = 0;
        npu_app q_proj, k_proj, v_proj, g_proj, o_proj, qkv_proj, kvf_proj, qf_proj, qt_proj, gt_proj, mha, mha_c, mha_ct;
        buffer<bf16> q, k, v, g, g_sigmoid, qkv;
        buffer<u8> qb;
    };
    std::vector<std::unique_ptr<parked>> parks;
    std::unique_ptr<parked> make_parked() {
        auto p = std::make_unique<parked>();
        for (npu_app* a : {&p->q_proj, &p->k_proj, &p->v_proj, &p->g_proj, &p->o_proj, &p->qkv_proj,
                           &p->kvf_proj, &p->qf_proj, &p->qt_proj, &p->gt_proj})
            *a = gemm_mgr->create_app();
        p->mha = mha_mgr->create_app();
        if (attnc) {
            p->mha_c = mha_mgr->create_app();
            p->mha_ct = mha_mgr->create_app();
        }
        return p;
    }
    void swap_park(parked& p) {
        std::swap(L_padded_old, p.L_padded);
        std::swap(L_begin_old, p.L_begin);
        std::swap(qkv_seq_L, p.qkv_seq_L);
        std::swap(o_seq_L, p.o_seq_L);
        std::swap(mha_c_L_begin, p.c_L_begin);
        std::swap(mha_c_L_padded, p.c_L_padded);
        std::swap(mha_c_kv_rows, p.c_kv_rows);
        std::swap(mha_ct_L_begin, p.ct_L_begin);
        std::swap(mha_ct_L_padded, p.ct_L_padded);
        std::swap(mha_ct_kv_rows, p.ct_kv_rows);
        std::swap(mha_ct_row0, p.ct_row0);
        std::swap(tail_from, p.tail_from);
        std::swap(tail_L_padded, p.tail_L_padded);
        std::swap(q_proj, p.q_proj);
        std::swap(k_proj, p.k_proj);
        std::swap(v_proj, p.v_proj);
        std::swap(g_proj, p.g_proj);
        std::swap(o_proj, p.o_proj);
        std::swap(qkv_proj, p.qkv_proj);
        std::swap(kvf_proj, p.kvf_proj);
        std::swap(qf_proj, p.qf_proj);
        std::swap(qt_proj, p.qt_proj);
        std::swap(gt_proj, p.gt_proj);
        std::swap(mha, p.mha);
        std::swap(mha_c, p.mha_c);
        std::swap(mha_ct, p.mha_ct);
        if (!bo_reuse) {
            std::swap(at.qb_rows, p.qb_rows);
            std::swap(at.qb_dirty_groups, p.qb_dirty_groups);
            std::swap(at.qb_cap_rows, p.qb_cap_rows);
            std::swap(at.qb, p.qb);
            std::swap(q, p.q);
            std::swap(k, p.k);
            std::swap(v, p.v);
            std::swap(g, p.g);
            std::swap(g_sigmoid, p.g_sigmoid);
            std::swap(qkv, p.qkv);
        }
    }
    void park_for(int L_padded) {
        for (size_t i = 0; i < parks.size(); i++) {
            if (parks[i]->L_padded == L_padded) {
                swap_park(*parks[i]);
                if (i > 0) std::rotate(parks.begin(), parks.begin() + (ptrdiff_t)i, parks.begin() + (ptrdiff_t)i + 1);
                return;
            }
        }
        const size_t max_parks = bo_reuse ? 8u : 1u;
        if (parks.size() < max_parks) {
            auto slot = make_parked();
            swap_park(*slot);
            parks.insert(parks.begin(), std::move(slot));
        } else {
            swap_park(*parks.back());
            if (parks.size() > 1) std::rotate(parks.begin(), parks.end() - 1, parks.end());
        }
    }

    qwen3_5vl_attn_block_prefill_context(
        qwen3_5vl_desc* desc,
        qwen3_5vl_npu_sequence* seq_gen,
        qwen3_5vl_common_buffers* common_bufs,
        npu_app_manager* gemm_app_manager,
        npu_app_manager* mha_app_manager,
        qwen3_5vl_launch* ll = nullptr
    ) : desc(desc), seq_gen(seq_gen), common_bufs(common_bufs), ll(ll), gemm_mgr(gemm_app_manager), mha_mgr(mha_app_manager){
        this->q_proj = gemm_app_manager->create_app();
        this->k_proj = gemm_app_manager->create_app();
        this->v_proj = gemm_app_manager->create_app();
        this->g_proj = gemm_app_manager->create_app();
        this->o_proj = gemm_app_manager->create_app();
        this->qkv_proj = gemm_app_manager->create_app();
        this->kvf_proj = gemm_app_manager->create_app();
        this->qf_proj = gemm_app_manager->create_app();
        this->qt_proj = gemm_app_manager->create_app();
        this->gt_proj = gemm_app_manager->create_app();

        this->mha = mha_app_manager->create_app();
        const char* no_c = std::getenv("QWEN35_NO_ATTN_BFP16");
        if (ll && ll->has("mm_then_attnc") && ll->has("attnc_then_mm") && !(no_c && no_c[0] == '1')
            && desc->DH <= 256 && desc->DH % 32 == 0 && desc->DK == desc->DV && desc->num_heads % 4 == 0
            && desc->num_heads / 4 == desc->num_kv_heads) {
            attnc = true;
            this->mha_c = mha_app_manager->create_app();
            this->mha_ct = mha_app_manager->create_app();
            at.DH = desc->DH; at.DQ = desc->DQ; at.DK = desc->DK;
            at.heads = desc->num_heads; at.kv_heads = desc->num_kv_heads;
            header_print("qwen3.5", "prefill attention: bfp16 q / K / V^T (attnc)");
        }
    }

    /// the host changed the bf16 KV caches from row from_row on: the bfp16 copies convert those rows again
    void kv_cache_changed(int from_row) { at.cache_changed(from_row); }

    /// q / K / V^T tiles of layer li for this chunk and the attnc sequence; the host has the chunk's K and V rows
    /// in the cache (fill_kv_cache)
    /// (kv false: the caller ran at.update_kv already)
    /// (q_row0 > 0: the query rows from q_row0 only, as mha_ct)
    void prepare_attnc(int li, const bf16* q_rows, buffer<bf16>& cache, int L_begin, int L, int L_padded, bool kv = true, int q_row0 = 0) {
        at.convert_q(mha_c, q_rows, L, L_padded, host_threads, q_row0);
        mha_row0 = q_row0;
        if (kv) at.update_kv(mha_c, li, cache, L_begin, L, L_padded, host_threads);
        if (q_row0 > 0) {
            if (mha_ct_L_begin != L_begin || mha_ct_L_padded != L_padded || mha_ct_kv_rows != at.kv_rows || mha_ct_row0 != q_row0) {
                seq_gen->gen_mha_engine_seq_bfp16(mha_ct.seq(), L_begin, L_padded, at.kv_rows, q_row0);
                mha_ct_L_begin = L_begin;
                mha_ct_L_padded = L_padded;
                mha_ct_kv_rows = at.kv_rows;
                mha_ct_row0 = q_row0;
            }
            return;
        }
        if (mha_c_L_begin != L_begin || mha_c_L_padded != L_padded || mha_c_kv_rows != at.kv_rows) {
            seq_gen->gen_mha_engine_seq_bfp16(mha_c.seq(), L_begin, L_padded, at.kv_rows);
            mha_c_L_begin = L_begin;
            mha_c_L_padded = L_padded;
            mha_c_kv_rows = at.kv_rows;
        }
    }

    // the fused dispatch reads q, k and v as one weight block
    bool qkv_weights_contiguous() {
        auto* w = (qwen3_5vl_attn_layer*)(desc->weight_desc[desc->attn_idx].get());
        return w->attn_k.offset == w->attn_q.offset + w->attn_q.get_size()
            && w->attn_v.offset == w->attn_k.offset + w->attn_k.get_size();
    }

    buffer<bf16> forward(int layer_idx, int L, buffer<u8>& proj_weights, buffer<bf16>& rope_rms_weights, buffer<bf16>& cache, std::vector<int>& input_idx, int L_begin) {
        PREFILL_PROF_INIT();
        int L_padded = (L + 511) / 512 * 512;
        if (lp_park && L_padded_old != L_padded && L_padded_old != -1) park_for(L_padded);
        if (L_padded_old != L_padded){
            fuse = fuse && qkv_weights_contiguous();
            const bool alloc_bo = !bo_reuse || L_padded > bo_cap_L || bo_cap_fuse != fuse;
            const bool kvi = kv_interleaved();
            if (fuse) {
                const size_t rows = (size_t)L_padded;
                if (kv_first && common_bufs->acc16) {
                    if (kvi) {
                        seq_gen->gen_dequant_mm_512(this->kvf_proj.seq(), L_padded, desc->D,
                            {{desc->DK + desc->DV, rows * desc->DQ}}, desc->get_attn_k_offset(), 0);
                    } else {
                        seq_gen->gen_dequant_mm_512(this->kvf_proj.seq(), L_padded, desc->D,
                            {{desc->DK, rows * desc->DQ}, {desc->DV, rows * (desc->DQ + desc->DK)}}, desc->get_attn_k_offset(), 0);
                    }
                    seq_gen->gen_dequant_mm_512(this->qf_proj.seq(), L_padded, desc->D, {{desc->DQ, 0}}, desc->get_attn_q_offset(), 0);
                } else {
                    if (kvi) {
                        seq_gen->gen_dequant_mm_512(this->qkv_proj.seq(), L_padded, desc->D,
                            {{desc->DQ, 0}, {desc->DK + desc->DV, rows * desc->DQ}},
                            desc->get_attn_q_offset(), 0);
                    } else {
                        seq_gen->gen_dequant_mm_512(this->qkv_proj.seq(), L_padded, desc->D,
                            {{desc->DQ, 0}, {desc->DK, rows * desc->DQ}, {desc->DV, rows * (desc->DQ + desc->DK)}},
                            desc->get_attn_q_offset(), 0);
                    }
                    qkv_seq_L = L_padded;
                }
                if (alloc_bo) {
                    qkv = this->qkv_proj.create_bo_buffer<bf16>(rows * (desc->DQ + desc->DK + desc->DV));
                    qkv.sync_to_device();
                }
            } else {
                seq_gen->gen_dequant_mm_512(this->q_proj.seq(), L_padded, desc->D, desc->DQ, desc->get_attn_q_offset(), 0, 0);
                seq_gen->gen_dequant_mm_512(this->k_proj.seq(), L_padded, desc->D, desc->DK, desc->get_attn_k_offset(), 0, 0);
                seq_gen->gen_dequant_mm_512(this->v_proj.seq(), L_padded, desc->D, desc->DV, desc->get_attn_v_offset(), 0, 0);
                if (alloc_bo) {
                    q  = this->q_proj.create_bo_buffer<bf16>((size_t)L_padded * desc->DQ);
                    k  = this->q_proj.create_bo_buffer<bf16>((size_t)L_padded * desc->DK);
                    v  = this->q_proj.create_bo_buffer<bf16>((size_t)L_padded * desc->DV);
                    q.sync_to_device(); k.sync_to_device(); v.sync_to_device();
                }
            }
            seq_gen->gen_dequant_mm_512(this->g_proj.seq(), L_padded, desc->D, desc->DQ, desc->get_attn_g_offset(), 0, 0);
            if (common_bufs->acc16) {
                const uint32_t R = qwen3_5vl_acc16::ROUND_M;
                const int nchunks = L_padded / (int)R;
                while ((int)o_chunk.size() < nchunks) {
                    const size_t c = o_chunk.size();
                    o_chunk.push_back(gemm_mgr->create_app());
                    qwen3_5vl_acc16::gen_mm(o_chunk[c].seq(), R, desc->DQ, {{desc->D, c * R * desc->D}},
                                            desc->get_attn_o_offset(), 0, qwen3_5vl_acc16::x_bytes(c * R, desc->DQ),
                                            false, seq_gen->mm_share);
                }
                if (seq_gen->mm_share && L_padded >= 1024 && L_padded % 1024 == 0) {
                    const uint32_t R2 = 2 * R;
                    const int nchunks2 = L_padded / (int)R2;
                    while ((int)o_chunk2.size() < nchunks2) {
                        const size_t c = o_chunk2.size();
                        o_chunk2.push_back(gemm_mgr->create_app());
                        qwen3_5vl_acc16::gen_mm(o_chunk2[c].seq(), R2, desc->DQ, {{desc->D, c * R2 * desc->D}},
                                                desc->get_attn_o_offset(), 0, qwen3_5vl_acc16::x_bytes(c * R2, desc->DQ),
                                                false, seq_gen->mm_share);
                    }
                }
            }
            if (alloc_bo) {
                g  = this->q_proj.create_bo_buffer<bf16>((size_t)L_padded * desc->DQ);
                g.sync_to_device();   // no dirty zero-fill lines over the NPU's output (see the linear layer)
                g_sigmoid  = buffer<bf16>((size_t)L_padded * desc->DQ);
                bo_cap_L = L_padded;
                bo_cap_fuse = fuse;
            }
        }
        if (!attnc && ((L_begin_old != L_begin) || (L_padded_old != L_padded))) {
            seq_gen->gen_mha_engine_seq(mha.seq(), L_begin, L_padded);
        }
        L_padded_old = L_padded;
        L_begin_old = L_begin;

        bf16* q_norm_weight = rope_rms_weights.data() + desc->RoPE_DIM;
        bf16* k_norm_weight = rope_rms_weights.data() + desc->RoPE_DIM + desc->DH;
#if !defined(FLM_USE_HRX)
        const bool ov = ovl && ll && common_bufs->acc16 && fuse;
#else
        const bool ov = false;
#endif
        // 16-aligned chunks give the same values as one call
        auto sigmoid_g = [&]() {
            const int n = L * (int)desc->DQ;
            const int chunk = 16 * 4096;
            const int nt = host_threads;  // a local: MSVC's OpenMP cannot name a member inside a lambda
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int c = out_from * (int)desc->DQ; c < n; c += chunk)
                cpu_func::_sigmoid(g_sigmoid.data() + c, g.data() + c, std::min(chunk, n - c));
        };

        int qkv_flush_qf = 0;
        const size_t x_valid_bytes = (size_t)L * desc->D * sizeof(bf16);
        kv_used_c = false;
        auto flush_kv_c_k = [&](int n_rows) {
            const int R = kv_is_c2 ? 2 * (int)qwen3_5vl_acc16::ROUND_M : (int)qwen3_5vl_acc16::ROUND_M;
            const int chunks = (n_rows + R - 1) / R;
            const size_t chunk_stride = (size_t)R * (desc->DK + desc->DV);
            for (int c = 0; c < chunks; c++) {
                const int r0 = c * R, nr = std::min(n_rows, r0 + R) - r0;
                kv_c.sync_range_to_device_exact((size_t)c * chunk_stride * sizeof(bf16), (size_t)nr * desc->DK * sizeof(bf16));
            }
        };
        const bool kvi = kv_interleaved();
        if (fuse) {
            const size_t rows = (size_t)L_padded;
            buffer<bf16> q_rows(qkv.data(), rows * desc->DQ);
            buffer<bf16> k_rows(qkv.data() + rows * desc->DQ, rows * desc->DK);
            buffer<bf16> v_rows(qkv.data() + rows * (desc->DQ + desc->DK), rows * desc->DV);
            if (kv_first && common_bufs->acc16) {
                // qf: the first query row computed (trim)
                const int qf = trim && attnc && ov && out_from > 0 ? out_from : 0;
                qkv_flush_qf = qf;
                if (qf && (tail_from != qf || tail_L_padded != L_padded)) {
                    namespace a = qwen3_5vl_acc16;
                    a::gen_mm(qt_proj.seq(), rows - qf, desc->D, {{desc->DQ, (size_t)qf * desc->DQ}}, desc->get_attn_q_offset(), 0,
                              a::x_bytes(qf, desc->D), false, seq_gen->mm_share);
                    a::gen_mm(gt_proj.seq(), rows - qf, desc->D, {{desc->DQ, (size_t)qf * desc->DQ}}, desc->get_attn_g_offset(), 0,
                              a::x_bytes(qf, desc->D), false, seq_gen->mm_share);
                    tail_from = qf;
                    tail_L_padded = L_padded;
                }
                const int R_kv = kv_is_c2 ? (2 * (int)qwen3_5vl_acc16::ROUND_M) : (int)qwen3_5vl_acc16::ROUND_M;
                const int kv_chunks = (L + R_kv - 1) / R_kv;
                const bool use_kv_c = !kv_pending.empty() && kv_pending_L == L && (int)kv_pending.size() == kv_chunks;
                if (!use_kv_c && !kv_pending.empty()) kv_drain();
                static const bool no_last_cpu = std::getenv("QWEN35_NO_LAST_CPU") != nullptr;
                // Last-layer 1-token fast path (out_from > 0): KV cache is still filled for all L tokens, while Q, G,
                // causal attention, and O for the single last token (L - 1) run on CPU (~0.25 ms vs ~2.0 ms NPU).
                if (!no_last_cpu && out_from > 0 && use_kv_c && kvi && common_bufs->acc16) {
                    const size_t chunk_stride = (size_t)R_kv * (desc->DK + desc->DV);
                    const uint32_t DK = desc->DK, DV = desc->DV, stride = DK + DV;
                    for (int c = 0; c < kv_chunks; c++) {
                        const int r0 = c * R_kv, r1 = std::min(L, r0 + R_kv), nr = r1 - r0;
                        flm::npu::wait_for_completion(kv_pending[c], "kv_chunk");
                        const size_t c_base = (size_t)c * chunk_stride;
                        std::vector<int> idx_c(input_idx.begin() + (size_t)r0 * 3, input_idx.begin() + (size_t)r1 * 3);
                        kv_c.sync_range_from_device_exact(c_base * sizeof(bf16), (size_t)nr * stride * sizeof(bf16));
                        bf16* k_dst = cache.data() + (size_t)(L_begin + r0) * DK;
                        bf16* v_dst = cache.data() + cache.size() / 2 + (size_t)(L_begin + r0) * DV;
                        const bf16* src = kv_c.data() + c_base;
                        const int nt = host_threads;
                        #pragma omp parallel for num_threads(nt) schedule(static) if(nr >= 64)
                        for (int r = 0; r < nr; r++) {
                            const bf16* s = src + (size_t)r * stride;
                            std::memcpy(k_dst + (size_t)r * DK, s, DK * sizeof(bf16));
                            std::memcpy(v_dst + (size_t)r * DV, s + DK, DV * sizeof(bf16));
                        }
                        buffer<bf16> kc(k_dst, (size_t)nr * DK);
                        cpu_func::_rope_rms_batch(kc, DK, idx_c, nr, desc->num_kv_heads, k_norm_weight, desc->RoPE_DIM, desc->DH, desc->inv_freq, host_threads);
                    }
                    // Defer last-layer KV cache sync to run in parallel with prefill_lm_head_window (~5.4 ms NPU window)
                    deferred_kv_cache = &cache;
                    deferred_kv_L_begin = L_begin;
                    deferred_kv_L = L;
                    kv_pending.clear();
                    kv_pending_L = -1;
                    kv_used_c = true;
                    if (attnc) at.cache_changed(L_begin);
                    // Compute Q[L-1] and G[L-1] from xh[L-1] (already RMS-normed on host!)
                    const uint32_t DQ = desc->DQ, D = desc->D, DH = desc->DH;
                    const int last = L - 1, total_kv = L_begin + L;
                    std::vector<bf16> q1(DQ), g1(DQ), am1(DQ);
                    const bf16* x_last = common_bufs->xh.data() + (size_t)last * D;
                    qwen3_5vl_acc16::conv_state_tail_q4k(q1.data(), x_last, 1, proj_weights.data() + desc->get_attn_q_offset(), D, DQ);
                    qwen3_5vl_acc16::conv_state_tail_q4k(g1.data(), x_last, 1, proj_weights.data() + desc->get_attn_g_offset(), D, DQ);
                    buffer<bf16> q1_buf(q1.data(), DQ);
                    std::vector<int> idx_last(input_idx.begin() + (size_t)last * 3, input_idx.begin() + (size_t)(last + 1) * 3);
                    cpu_func::_rope_rms_batch(q1_buf, DQ, idx_last, 1, desc->num_heads, q_norm_weight, desc->RoPE_DIM, DH, desc->inv_freq, 1);
                    // Causal GQA attention for single query row (8 Q heads, 2 KV heads, DH=256)
                    const int n_heads = (int)desc->num_heads, n_kv = (int)desc->num_kv_heads, gqa = n_heads / n_kv;
                    const float scale = 1.0f / std::sqrt((float)DH);
                    const bf16* k_all = cache.data();
                    const bf16* v_all = cache.data() + cache.size() / 2;
                    #pragma omp parallel for num_threads(std::min(n_heads, host_threads)) schedule(static)
                    for (int h = 0; h < n_heads; h++) {
                        const int kvh = h / gqa;
                        float qf_h[256];
                        for (uint32_t d = 0; d < DH; d += 16)
                            _mm512_storeu_ps(&qf_h[d], bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(q1.data() + (size_t)h * DH + d))));
                        std::vector<float> scores(total_kv);
                        float max_s = -1e30f;
                        for (int t = 0; t < total_kv; t++) {
                            const bf16* kt = k_all + (size_t)t * DK + (size_t)kvh * DH;
                            __m512 acc = _mm512_setzero_ps();
                            for (uint32_t d = 0; d < DH; d += 16)
                                acc = _mm512_fmadd_ps(_mm512_loadu_ps(&qf_h[d]), bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(kt + d))), acc);
                            const float sc = _mm512_reduce_add_ps(acc) * scale;
                            scores[t] = sc;
                            if (sc > max_s) max_s = sc;
                        }
                        float sum_e = 0.0f;
                        for (int t = 0; t < total_kv; t++) { scores[t] = std::exp(scores[t] - max_s); sum_e += scores[t]; }
                        const float inv_sum = 1.0f / sum_e;
                        __m512 out_v[16];
                        for (uint32_t i = 0; i < DH / 16; i++) out_v[i] = _mm512_setzero_ps();
                        for (int t = 0; t < total_kv; t++) {
                            const __m512 wt = _mm512_set1_ps(scores[t] * inv_sum);
                            const bf16* vt = v_all + (size_t)t * DV + (size_t)kvh * DH;
                            for (uint32_t i = 0; i < DH / 16; i++)
                                out_v[i] = _mm512_fmadd_ps(wt, bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(vt + 16 * i))), out_v[i]);
                        }
                        float ov_tmp[256];
                        for (uint32_t i = 0; i < DH / 16; i++) _mm512_storeu_ps(&ov_tmp[16 * i], out_v[i]);
                        for (uint32_t d = 0; d < DH; d++) {
                            const float gv = (float)g1[(size_t)h * DH + d];
                            const float sig = 1.0f / (1.0f + std::exp(-gv));
                            am1[(size_t)h * DH + d] = bf16(ov_tmp[d] * sig);
                        }
                    }
                    qwen3_5vl_acc16::conv_state_tail_q4k(
                        common_bufs->x.data() + (size_t)last * D,
                        am1.data(), 1,
                        proj_weights.data() + desc->get_attn_o_offset(),
                        DQ, D);
                    PREFILL_PROF_TICK("attn:o_proj");
                    return buffer<bf16>(common_bufs->x.data(), (size_t)L * D);
                }
                qwen3_5vl_run q_run, g_run;
#if !defined(FLM_USE_HRX)
                if (!qf && L_padded <= 2048) {
                    if (qg_run_qkv != qkv.data() || qg_run_g != g.data() || qg_run_xq != common_bufs->xq.data() || qg_run_L != L_padded) {
                        qg_run_cache.clear();
                        qg_run_qkv = qkv.data();
                        qg_run_g = g.data();
                        qg_run_xq = common_bufs->xq.data();
                        qg_run_L = L_padded;
                    }
                    auto qgit = qg_run_cache.find((const void*)proj_weights.data());
                    if (qgit == qg_run_cache.end()) {
                        qgit = qg_run_cache.emplace((const void*)proj_weights.data(),
                            std::make_pair(qf_proj.create_run(qkv, common_bufs->xq, proj_weights),
                                           g_proj.create_run(g, common_bufs->xq, proj_weights))).first;
                    }
                    q_run = qgit->second.first;
                    g_run = qgit->second.second;
                } else
#endif
                {
                    q_run = (qf ? qt_proj : qf_proj).create_run(qkv, common_bufs->xq, proj_weights);
                    g_run = (qf ? gt_proj : g_proj).create_run(g, common_bufs->xq, proj_weights);
                }
                if (use_kv_c) {
                    q_run.start();
                    g_run.start();
                    const size_t chunk_stride = (size_t)R_kv * (desc->DK + desc->DV);
                    for (int c = 0; c < kv_chunks; c++) {
                        const int r0 = c * R_kv, r1 = std::min(L, r0 + R_kv), nr = r1 - r0;
                        flm::npu::wait_for_completion(kv_pending[c], "kv_chunk");
                        const size_t c_base = (size_t)c * chunk_stride;
                        std::vector<int> idx_c(input_idx.begin() + (size_t)r0 * 3, input_idx.begin() + (size_t)r1 * 3);
                        if (kvi) {
                            kv_c.sync_range_from_device_exact(c_base * sizeof(bf16), (size_t)nr * (desc->DK + desc->DV) * sizeof(bf16));
                            // De-interleave [K | V] directly into KV cache (zero k_tmp/v_tmp copy) and RoPE K in place
                            const uint32_t DK = desc->DK, DV = desc->DV, stride = DK + DV;
                            bf16* k_dst = cache.data() + (size_t)(L_begin + r0) * DK;
                            bf16* v_dst = cache.data() + cache.size() / 2 + (size_t)(L_begin + r0) * DV;
                            const bf16* src = kv_c.data() + c_base;
                            const int nt = host_threads;
                            #pragma omp parallel for num_threads(nt) schedule(static) if(nr >= 64)
                            for (int r = 0; r < nr; r++) {
                                const bf16* s = src + (size_t)r * stride;
                                std::memcpy(k_dst + (size_t)r * DK, s, DK * sizeof(bf16));
                                std::memcpy(v_dst + (size_t)r * DV, s + DK, DV * sizeof(bf16));
                            }
                            buffer<bf16> kc(k_dst, (size_t)nr * DK);
                            cpu_func::_rope_rms_batch(kc, DK, idx_c, nr, desc->num_kv_heads, k_norm_weight, desc->RoPE_DIM, desc->DH, desc->inv_freq, host_threads);
                            cache.sync_range_to_device_exact((size_t)(L_begin + r0) * DK * sizeof(bf16), (size_t)nr * DK * sizeof(bf16));
                            cache.sync_range_to_device_exact((cache.size() / 2 + (size_t)(L_begin + r0) * DV) * sizeof(bf16), (size_t)nr * DV * sizeof(bf16));
                        } else {
                            kv_c.sync_range_from_device_exact(c_base * sizeof(bf16), (size_t)nr * desc->DK * sizeof(bf16));
                            kv_c.sync_range_from_device_exact((c_base + (size_t)R_kv * desc->DK) * sizeof(bf16), (size_t)nr * desc->DV * sizeof(bf16));
                            buffer<bf16> kc(kv_c.data() + c_base, (size_t)nr * desc->DK);
                            buffer<bf16> vc(kv_c.data() + c_base + (size_t)R_kv * desc->DK, (size_t)nr * desc->DV);
                            cpu_func::_rope_rms_batch(kc, desc->DK, idx_c, nr, desc->num_kv_heads, k_norm_weight, desc->RoPE_DIM, desc->DH, desc->inv_freq, host_threads);
                            fill_kv_cache(kc, vc, cache, L_begin + r0, nr, true);
                        }
                    }
                    kv_pending.clear();
                    kv_pending_L = -1;
                    kv_used_c = true;
                    PREFILL_PROF_TICK("attn:kv");
                    if (attnc) at.update_kv(mha_c, layer_idx, cache, L_begin, L, L_padded, host_threads);
                    PREFILL_PROF_TICK("attn:kv_host");
                } else {
                    auto kv_run = kvf_proj.create_run(qkv, common_bufs->xq, proj_weights);
                    kv_run.start();
                    q_run.start();
                    g_run.start();
                    flm::npu::wait_for_completion(kv_run, "kv_run");
                    if (kvi) {
                        qkv.sync_range_from_device_exact(rows * desc->DQ * sizeof(bf16), (size_t)L * (desc->DK + desc->DV) * sizeof(bf16));
                        PREFILL_PROF_TICK("attn:kv");
                        deinterleave_kv(qkv.data() + rows * desc->DQ, L);
                        buffer<bf16> kc(k_tmp.data(), (size_t)L * desc->DK);
                        buffer<bf16> vc(v_tmp.data(), (size_t)L * desc->DV);
                        cpu_func::_rope_rms_batch(kc, desc->DK, input_idx, L, desc->num_kv_heads, k_norm_weight, desc->RoPE_DIM, desc->DH, desc->inv_freq, host_threads);
                        fill_kv_cache(kc, vc, cache, L_begin, L, true);
                    } else {
                        qkv.sync_range_from_device_exact(rows * desc->DQ * sizeof(bf16), (size_t)L * desc->DK * sizeof(bf16));
                        qkv.sync_range_from_device_exact(rows * (desc->DQ + desc->DK) * sizeof(bf16), (size_t)L * desc->DV * sizeof(bf16));
                        PREFILL_PROF_TICK("attn:kv");
                        cpu_func::_rope_rms_batch(k_rows, desc->DK, input_idx, L, desc->num_kv_heads, k_norm_weight, desc->RoPE_DIM, desc->DH, desc->inv_freq, host_threads);
                        fill_kv_cache(k_rows, v_rows, cache, L_begin, L, true);
                    }
                    if (attnc) at.update_kv(mha_c, layer_idx, cache, L_begin, L, L_padded, host_threads);
                    PREFILL_PROF_TICK("attn:kv_host");
                }
                flm::npu::wait_for_completion(q_run, "q_run");
                qkv.sync_range_from_device_exact((size_t)qf * desc->DQ * sizeof(bf16), (size_t)(L - qf) * desc->DQ * sizeof(bf16));
                PREFILL_PROF_TICK("attn:q_wait");
                if (qf) {
                    buffer<bf16> q_tail(q_rows.data() + (size_t)qf * desc->DQ, (rows - qf) * desc->DQ);
                    std::vector<int> idx_tail(input_idx.begin() + (size_t)qf * 3, input_idx.end());
                    cpu_func::_rope_rms_batch(q_tail, desc->DQ, idx_tail, L - qf, desc->num_heads, q_norm_weight, desc->RoPE_DIM, desc->DH, desc->inv_freq, host_threads);
                } else {
                    cpu_func::_rope_rms_batch(q_rows, desc->DQ, input_idx, L, desc->num_heads, q_norm_weight, desc->RoPE_DIM, desc->DH, desc->inv_freq, host_threads);
                }
                // q for attention; k was written on the host too, flushed before the array writes this bo again
                // (late_flush: attnc reads its own copies, so under the attention window)
                qkv_flush_late = late_flush && attnc && ll;
                if (!qkv_flush_late) {
                    qkv.sync_range_to_device_exact((size_t)qf * desc->DQ * sizeof(bf16), (size_t)(L - qf) * desc->DQ * sizeof(bf16));
                    if (!kvi) {
                        if (kv_used_c) flush_kv_c_k(L);
                        else qkv.sync_range_to_device_exact(rows * desc->DQ * sizeof(bf16), (size_t)L * desc->DK * sizeof(bf16));
                    }
                }
                if (attnc) {
                    // On the last layer (out_from > 0), only row L-1 is needed, so mha_ct only needs the last 256-row block!
                    const int q_r0 = (qf > 0 && L >= 256) ? ((L - 1) / 256 * 256) : qf;
                    prepare_attnc(layer_idx, q_rows.data(), cache, L_begin, L, L_padded, false, q_r0);
                }
                PREFILL_PROF_TICK("attn:q_host");
                flm::npu::wait_for_completion(g_run, "g_run");
                g.sync_range_from_device_exact((size_t)qf * desc->DQ * sizeof(bf16), (size_t)(L - qf) * desc->DQ * sizeof(bf16));
                if (!ov) sigmoid_g();
                PREFILL_PROF_TICK("attn:qkvg_proj");
                PREFILL_PROF_TICK("attn:fill_kv_cache");
            } else {
            if (!kv_pending.empty()) kv_drain();
            if (qkv_seq_L != L_padded) {
                if (kvi) {
                    seq_gen->gen_dequant_mm_512(this->qkv_proj.seq(), L_padded, desc->D,
                        {{desc->DQ, 0}, {desc->DK + desc->DV, rows * desc->DQ}},
                        desc->get_attn_q_offset(), 0);
                } else {
                    seq_gen->gen_dequant_mm_512(this->qkv_proj.seq(), L_padded, desc->D,
                        {{desc->DQ, 0}, {desc->DK, rows * desc->DQ}, {desc->DV, rows * (desc->DQ + desc->DK)}},
                        desc->get_attn_q_offset(), 0);
                }
                qkv_seq_L = L_padded;
            }
            common_bufs->mm_x([&](auto& xb) { return qkv_proj(qkv, xb, proj_weights); });
            qkv.sync_range_from_device_exact(0, rows * (desc->DQ + desc->DK + desc->DV) * sizeof(bf16));
            PREFILL_PROF_TICK("attn:qkv");

            auto g_run = common_bufs->mm_x([&](auto& xb) { return g_proj.create_run(g, xb, proj_weights); });
            g_run.start();
            cpu_func::_rope_rms_batch(q_rows, desc->DQ, input_idx, L, desc->num_heads, q_norm_weight, desc->RoPE_DIM, desc->DH, desc->inv_freq, host_threads);
            if (kvi) {
                deinterleave_kv(qkv.data() + rows * desc->DQ, L);
                buffer<bf16> kc(k_tmp.data(), (size_t)L * desc->DK);
                buffer<bf16> vc(v_tmp.data(), (size_t)L * desc->DV);
                cpu_func::_rope_rms_batch(kc, desc->DK, input_idx, L, desc->num_kv_heads, k_norm_weight, desc->RoPE_DIM, desc->DH, desc->inv_freq, host_threads);
                PREFILL_PROF_TICK("attn:rope");
                qkv.sync_range_to_device_exact(0, (size_t)L * desc->DQ * sizeof(bf16));
                PREFILL_PROF_TICK("attn:qkv_flush");
                fill_kv_cache(kc, vc, cache, L_begin, L, true);
            } else {
                cpu_func::_rope_rms_batch(k_rows, desc->DK, input_idx, L, desc->num_kv_heads, k_norm_weight, desc->RoPE_DIM, desc->DH, desc->inv_freq, host_threads);
                PREFILL_PROF_TICK("attn:rope");
                // q for attention; k was written on the host too, flushed before the array writes this bo again
                qkv.sync_range_to_device_exact(0, (size_t)L * desc->DQ * sizeof(bf16));
                qkv.sync_range_to_device_exact(rows * desc->DQ * sizeof(bf16), (size_t)L * desc->DK * sizeof(bf16));
                PREFILL_PROF_TICK("attn:qkv_flush");
                fill_kv_cache(k_rows, v_rows, cache, L_begin, L, true);
            }
            PREFILL_PROF_TICK("attn:kv_fill");
            if (attnc) prepare_attnc(layer_idx, q_rows.data(), cache, L_begin, L, L_padded);
            PREFILL_PROF_TICK("attn:attnc_prep");
            flm::npu::wait_for_completion(g_run, "g_run");
            PREFILL_PROF_TICK("attn:g_wait");
            g.sync_range_from_device_exact(0, (size_t)L * desc->DQ * sizeof(bf16));
            // the host only reads g here, so no flush (ov: under the attention window)
            if (!ov) sigmoid_g();
            PREFILL_PROF_TICK("attn:qkvg_proj");
            PREFILL_PROF_TICK("attn:fill_kv_cache");
            }
        } else {
        if (!kv_pending.empty()) kv_drain();
        common_bufs->mm_x([&](auto& xb) { return q_proj(q, xb, proj_weights); });

        q.sync_range_from_device_exact(0, (size_t)L * desc->DQ * sizeof(bf16));
        auto g_run = common_bufs->mm_x([&](auto& xb) { return g_proj.create_run(g, xb, proj_weights); });
        g_run.start();
        cpu_func::_rope_rms_batch(q, desc->DQ, input_idx, L, desc->num_heads, q_norm_weight, desc->RoPE_DIM, desc->DH, desc->inv_freq);
        q.sync_range_to_device_exact(0, (size_t)L * desc->DQ * sizeof(bf16));
        flm::npu::wait_for_completion(g_run, "g_run");
        g.sync_range_from_device_exact(0, (size_t)L * desc->DQ * sizeof(bf16));

        auto k_run = common_bufs->mm_x([&](auto& xb) { return k_proj.create_run(k, xb, proj_weights); });
        k_run.start();
        cpu_func::_sigmoid(g_sigmoid.data(), g.data(), L * desc->DQ);
        g.sync_range_to_device_exact(0, (size_t)L * desc->DQ * sizeof(bf16));
        flm::npu::wait_for_completion(k_run, "k_run");
        k.sync_range_from_device_exact(0, (size_t)L * desc->DK * sizeof(bf16));

        auto v_run = common_bufs->mm_x([&](auto& xb) { return v_proj.create_run(v, xb, proj_weights); });
        v_run.start();
        cpu_func::_rope_rms_batch(k, desc->DK, input_idx, L, desc->num_kv_heads, k_norm_weight, desc->RoPE_DIM, desc->DH, desc->inv_freq);
        k.sync_range_to_device_exact(0, (size_t)L * desc->DK * sizeof(bf16));
        flm::npu::wait_for_completion(v_run, "v_run");
        v.sync_range_from_device_exact(0, (size_t)L * desc->DV * sizeof(bf16));

        PREFILL_PROF_TICK("attn:qkvg_proj");

        fill_kv_cache(k, v, cache, L_begin, L);
        if (attnc) prepare_attnc(layer_idx, q.data(), cache, L_begin, L, L_padded);
        PREFILL_PROF_TICK("attn:fill_kv_cache");
        }

        buffer<bf16>& q_bo = fuse ? qkv : q;
        bool o_packed_c0 = false;
#if !defined(FLM_USE_HRX)
        // attn_o_ovl polls the runlist, which hrx::runlist cannot do
        const bool no_c1024_pre = std::getenv("QWEN35_NO_CHUNK1024") != nullptr;
        const bool use_o2_pre = !no_c1024_pre && seq_gen->mm_share && L_padded >= 1024 && L_padded % 1024 == 0 && (int)o_chunk2.size() >= L_padded / 1024;
        static const bool no_attn_o_ovl = std::getenv("QWEN35_NO_ATTN_O_OVL") != nullptr;
        const bool attn_o_ovl = !no_attn_o_ovl && ll && attnc && ov && out_from == 0 && use_o2_pre && desc->num_heads >= 4 && (desc->num_heads % 4 == 0) && L >= 1280;
#endif
        if (ll) {
#if !defined(FLM_USE_HRX)
            const uint32_t S = 0xFFFFFFFFu;
            const uint32_t h_base = desc->num_heads - 4;
            if (attn_o_ovl) {
                bf16* am = common_bufs->after_mix.data();
                for (uint32_t cu = 0; cu < 4; cu++) {
                    std::memcpy(am + (size_t)1024 * desc->DQ + (size_t)(h_base + cu) * desc->DH, &S, sizeof(S));
                    std::memcpy(am + (size_t)1152 * desc->DQ + (size_t)(h_base + cu) * desc->DH, &S, sizeof(S));
                }
                common_bufs->after_mix.sync_range_to_device_exact((size_t)1024 * desc->DQ * sizeof(bf16), (size_t)desc->DQ * sizeof(bf16));
                common_bufs->after_mix.sync_range_to_device_exact((size_t)1152 * desc->DQ * sizeof(bf16), (size_t)desc->DQ * sizeof(bf16));
            }
#endif
            // one submission: mm -> attention -> mm
            std::vector<qwen3_5vl_launch::hop> hops(1);
            if (attnc) {
                hops[0].to = "mm_then_attnc";
                hops[0].runs.push_back((mha_row0 ? mha_ct : mha_c).create_run(common_bufs->after_mix, at.qb, at.layers[layer_idx].tiles));
            } else {
                hops[0].to = "mm_then_attn";
                hops[0].runs.push_back(mha.create_run(common_bufs->after_mix, q_bo, cache));
            }
#if defined(FLM_USE_HRX)
            qwen3_5vl_launch::runlist_t rl = ll->submit(gemm_mgr, hops, attnc ? "attnc_then_mm" : "attn_then_mm", cold_mm_first);
#else
            xrt::runlist rl_local;
            xrt::runlist* rl_ptr = nullptr;
            if (cache_attn_rl && attnc && L_begin == 0 && L_padded <= 2048) {
                if (attn_rl_am != common_bufs->after_mix.data() || attn_rl_qb != at.qb.data() || attn_rl_L != L_padded) {
                    attn_rl_cache.clear();
                    attn_rl_am = common_bufs->after_mix.data();
                    attn_rl_qb = at.qb.data();
                    attn_rl_L = L_padded;
                }
                auto key = std::make_tuple(layer_idx, L_begin, at.kv_rows, mha_row0, cold_mm_first);
                auto it = attn_rl_cache.find(key);
                if (it == attn_rl_cache.end()) {
                    it = attn_rl_cache.emplace(key, ll->build(gemm_mgr, hops, "attnc_then_mm", cold_mm_first)).first;
                }
                rl_ptr = &it->second;
                rl_ptr->execute();
            } else {
                rl_local = ll->submit(gemm_mgr, hops, attnc ? "attnc_then_mm" : "attn_then_mm", cold_mm_first);
                rl_ptr = &rl_local;
            }
            xrt::runlist& rl = *rl_ptr;
#endif
            if (qkv_flush_late) {
                qkv.sync_range_to_device_exact((size_t)qkv_flush_qf * desc->DQ * sizeof(bf16), (size_t)(L - qkv_flush_qf) * desc->DQ * sizeof(bf16));
                if (!kvi) {
                    if (kv_used_c) flush_kv_c_k(L);
                    else qkv.sync_range_to_device_exact((size_t)L_padded * desc->DQ * sizeof(bf16), (size_t)L * desc->DK * sizeof(bf16));
                }
            }
            qkv_flush_late = false;
            if (ov) sigmoid_g();
#if !defined(FLM_USE_HRX)
            if (attn_o_ovl) {
                bf16* am = common_bufs->after_mix.data();
                bool done = false;
                for (uint32_t spin = 0; !done; spin++) {
                    common_bufs->after_mix.sync_range_from_device_exact((size_t)1024 * desc->DQ * sizeof(bf16), (size_t)desc->DQ * sizeof(bf16));
                    common_bufs->after_mix.sync_range_from_device_exact((size_t)1152 * desc->DQ * sizeof(bf16), (size_t)desc->DQ * sizeof(bf16));
                    bool all = true;
                    for (uint32_t cu = 0; cu < 4 && all; cu++) {
                        uint32_t v0, v1;
                        std::memcpy(&v0, am + (size_t)1024 * desc->DQ + (size_t)(h_base + cu) * desc->DH, sizeof(v0));
                        std::memcpy(&v1, am + (size_t)1152 * desc->DQ + (size_t)(h_base + cu) * desc->DH, sizeof(v1));
                        all = (v0 != S) && (v1 != S);
                    }
                    if (all) break;
                    if (spin % 16 == 15 && rl.poll()) done = true;
                    else for (int p = 0; p < 64; p++) _mm_pause();
                }
                common_bufs->after_mix.sync_range_from_device_exact(0, (size_t)1024 * desc->DQ * sizeof(bf16));
                common_bufs->fill_pack_mul_rows(common_bufs->mixq, 0, 1024, desc->DQ, g_sigmoid.data(), common_bufs->after_mix.data());
                common_bufs->flush_pack_rows(common_bufs->mixq, 0, 1024, desc->DQ, false);
                o_packed_c0 = true;
            }
#endif
            flm::npu::wait_for_completion(rl, "attention window");
        } else
        mha(common_bufs->after_mix, q_bo, cache);

        if (!(ov && out_from == 0))
            common_bufs->after_mix.sync_range_from_device_exact((size_t)out_from * desc->DQ * sizeof(bf16), (size_t)(L - out_from) * desc->DQ * sizeof(bf16));
        PREFILL_PROF_TICK("attn:mha");

        if (common_bufs->acc16 && out_from > 0) {
            static const bool no_last_cpu = std::getenv("QWEN35_NO_LAST_CPU") != nullptr;
            if (!no_last_cpu) {
                // Only row L - 1 reaches lm_head: compute 1-row gated o_proj on CPU (~0.06 ms vs 0.37 ms NPU)
                const uint32_t DQ = desc->DQ, D = desc->D;
                const int last = L - 1;
                std::vector<bf16> mix_row(DQ);
                const bf16* am_row = common_bufs->after_mix.data() + (size_t)last * DQ;
                const bf16* gs_row = g_sigmoid.data() + (size_t)last * DQ;
                for (uint32_t j = 0; j < DQ; j++) mix_row[j] = bf16((float)am_row[j] * (float)gs_row[j]);
                qwen3_5vl_acc16::conv_state_tail_q4k(
                    common_bufs->x.data() + (size_t)last * D,
                    mix_row.data(), 1,
                    proj_weights.data() + desc->get_attn_o_offset(),
                    DQ, D);
                PREFILL_PROF_TICK("attn:o_proj");
                return buffer<bf16>(common_bufs->x.data(), (size_t)L * D);
            }
            const uint32_t DQ = desc->DQ;
            const int R = (int)qwen3_5vl_acc16::ROUND_M;
            common_bufs->fill_pack_mul_rows(common_bufs->mixq, out_from, L, DQ, g_sigmoid.data(), common_bufs->after_mix.data());
            common_bufs->flush_pack_rows(common_bufs->mixq, out_from, L, DQ, true);
            std::vector<qwen3_5vl_run> runs;
            for (int c = out_from / R; c < (L + R - 1) / R; c++) {
                runs.push_back(o_chunk[c].create_run(common_bufs->x, common_bufs->mixq, proj_weights));
                runs.back().start();
            }
            for (auto& r : runs) flm::npu::wait_for_completion(r, "attn_o_proj");
            const size_t row_bytes = (size_t)desc->D * sizeof(bf16);
            common_bufs->x.sync_range_from_device_exact(out_from * row_bytes, (L - out_from) * row_bytes);
            PREFILL_PROF_TICK("attn:o_proj");
            return buffer<bf16>(common_bufs->x.data(), (size_t)L * desc->D);
        }
        if (ov) {
            const uint32_t DQ = desc->DQ;
            static const bool no_c1024 = std::getenv("QWEN35_NO_CHUNK1024") != nullptr;
            const bool use_o2 = !no_c1024 && seq_gen->mm_share && L_padded >= 1024 && L_padded % 1024 == 0 && (int)o_chunk2.size() >= L_padded / 1024;
            const int R = use_o2 ? (2 * (int)qwen3_5vl_acc16::ROUND_M) : (int)qwen3_5vl_acc16::ROUND_M;
            const int chunks = (L + R - 1) / R;
            std::vector<qwen3_5vl_run> runs;
                if (use_o2) {
                    for (int c2 = 0; c2 < chunks; c2++) {
                        const int r0 = c2 * R, r1 = std::min(L, r0 + R);
                        if (!(c2 == 0 && o_packed_c0)) {
                            common_bufs->after_mix.sync_range_from_device_exact((size_t)r0 * DQ * sizeof(bf16), (size_t)(r1 - r0) * DQ * sizeof(bf16));
                            common_bufs->fill_pack_mul_rows(common_bufs->mixq, r0, r1, DQ, g_sigmoid.data(), common_bufs->after_mix.data());
                            common_bufs->flush_pack_rows(common_bufs->mixq, r0, r1, DQ, c2 == chunks - 1);
                        }
#if !defined(FLM_USE_HRX)
                        if (L_padded <= 2048) {
                            if (ao2_run_x != common_bufs->x.data() || ao2_run_mixq != common_bufs->mixq.data()) {
                                ao2_run_cache.clear();
                                ao2_run_x = common_bufs->x.data();
                                ao2_run_mixq = common_bufs->mixq.data();
                            }
                            auto akey = std::make_pair((const void*)proj_weights.data(), c2);
                            auto ait = ao2_run_cache.find(akey);
                            if (ait == ao2_run_cache.end()) {
                                ait = ao2_run_cache.emplace(akey, o_chunk2[c2].create_run(common_bufs->x, common_bufs->mixq, proj_weights)).first;
                            }
                            ait->second.start();
                            runs.push_back(ait->second);
                        } else {
                            ao2_run_cache.clear();
                            runs.push_back(o_chunk2[c2].create_run(common_bufs->x, common_bufs->mixq, proj_weights));
                            runs.back().start();
                        }
#else
                        runs.push_back(o_chunk2[c2].create_run(common_bufs->x, common_bufs->mixq, proj_weights));
                        runs.back().start();
#endif
                    }
                } else {
                    for (int c = 0; c < chunks; c++) {
                        const int r0 = c * R, r1 = std::min(L, r0 + R);
                        common_bufs->after_mix.sync_range_from_device_exact((size_t)r0 * DQ * sizeof(bf16), (size_t)(r1 - r0) * DQ * sizeof(bf16));
                        common_bufs->fill_pack_mul_rows(common_bufs->mixq, r0, r1, DQ, g_sigmoid.data(), common_bufs->after_mix.data());
                        common_bufs->flush_pack_rows(common_bufs->mixq, r0, r1, DQ, c == chunks - 1);
                        runs.push_back(o_chunk[c].create_run(common_bufs->x, common_bufs->mixq, proj_weights));
                        runs.back().start();
                    }
                }
            PREFILL_PROF_TICK("attn:o_pack");
            if (defer_o) {
                o_pending = std::move(runs);
                return buffer<bf16>(common_bufs->x.data(), (size_t)L * desc->D);
            }
            for (auto& r : runs) flm::npu::wait_for_completion(r, "attn_o_proj");
            common_bufs->x.sync_range_from_device_exact(0, x_valid_bytes);
            PREFILL_PROF_TICK("attn:o_proj");
            return buffer<bf16>(common_bufs->x.data(), (size_t)L * desc->D);
        }
        if (o_seq_L != L_padded) {
            seq_gen->gen_dequant_mm_512(this->o_proj.seq(), L_padded, desc->DQ, desc->D, desc->get_attn_o_offset(), 0, 0);
            o_seq_L = L_padded;
        }
        if (common_bufs->acc16) {
            // the gated output goes to the array as bfp16 (mixq) only, so g stays clean
            const uint32_t DQ = desc->DQ;
            common_bufs->fill_pack_mul_rows(common_bufs->mixq, 0, L, DQ, g_sigmoid.data(), common_bufs->after_mix.data());
            common_bufs->flush_pack_rows(common_bufs->mixq, 0, L, DQ, true);
            o_proj(common_bufs->x, common_bufs->mixq, proj_weights);
        } else {
            cpu_func::_elementwise_mul(g.data(), g_sigmoid.data(), common_bufs->after_mix.data(), L * desc->DQ);
            if (L < L_padded) memset(g.data() + (size_t)L * desc->DQ, 0, (size_t)(L_padded - L) * desc->DQ * sizeof(bf16));
            g.sync_range_to_device_exact(0, (size_t)L_padded * desc->DQ * sizeof(bf16));

            o_proj(common_bufs->x, g, proj_weights);
        }

        common_bufs->x.sync_range_from_device_exact(0, x_valid_bytes);
        PREFILL_PROF_TICK("attn:o_proj");

        buffer<bf16> valid = buffer<bf16>(common_bufs->x.data(), (size_t)L * desc->D);
        // deltanet(cache, conv_qkv)
        return valid;
    }

    // ranged: only the rows written cross to the device (whole rows of whole cache lines; the host does not read the
    // cache, so it skips the invalidate)
    void fill_kv_cache(buffer<bf16>& buffer_k, buffer<bf16>& buffer_v, buffer<bf16>& cache, int L_begin, int L, bool ranged = false){
        tensor_2d<bf16> k_cache(buffer_k, desc->DK);
        tensor_2d<bf16> v_cache(buffer_v, desc->DV);

        if (ranged) {
            bf16* k_ptr = cache.data() + (size_t)L_begin * desc->DK;
            bf16* v_ptr = cache.data() + (size_t)L_begin * desc->DV + cache.size() / 2;
            #pragma omp parallel for num_threads(host_threads) schedule(static)
            for (int l = 0; l < L; l++){
                memcpy(k_ptr + (size_t)l * desc->DK, k_cache[l].data(), desc->DK * sizeof(bf16));
                memcpy(v_ptr + (size_t)l * desc->DV, v_cache[l].data(), desc->DV * sizeof(bf16));
            }
            cache.sync_range_to_device_exact((size_t)L_begin * desc->DK * sizeof(bf16), (size_t)L * desc->DK * sizeof(bf16));
            cache.sync_range_to_device_exact((cache.size() / 2 + (size_t)L_begin * desc->DV) * sizeof(bf16), (size_t)L * desc->DV * sizeof(bf16));
            return;
        }

        cache.sync_from_device();

        bf16* k_ptr = cache.data() + L_begin * desc->DK;
        bf16* v_ptr = cache.data() + L_begin * desc->DV + cache.size() / 2;

        for (int l = 0; l < L; l++){
            memcpy(k_ptr, k_cache[l].data(), desc->DK * sizeof(bf16));
            memcpy(v_ptr, v_cache[l].data(), desc->DV * sizeof(bf16));
            k_ptr += desc->DK;
            v_ptr += desc->DV;
        }
        cache.sync_to_device();
    }
};

struct qwen3_5vl_mlp_prefill_context{
    qwen3_5vl_desc* desc;
    qwen3_5vl_npu_sequence* seq_gen;
    qwen3_5vl_common_buffers* common_bufs;

    int L_old = -1;
    /// up/gate runs the fused GLU (seq_gen->mm_glu and at least QWEN35_GLU_MIN_ROWS padded rows, default 0); set with the sequences
    bool glu_now = false;
    static int glu_min_rows() {
        static const int v = [] { const char* e = std::getenv("QWEN35_GLU_MIN_ROWS"); return e && *e ? std::max(0, std::atoi(e)) : 0; }();
        return v;
    }

    npu_app upgate_proj;
    npu_app down_proj;

    buffer<bf16> upgate;
    buffer<bf16> hid;
    buffer<u8> hidq;

    // acc16: up/gate and down as one run each per 512 rows (up_chunk / down_chunk), started per chunk by the
    // layer once the post-attention norm has packed its rows; QWEN35_NO_PIPE=1 keeps one run each
    bool pipe = std::getenv("QWEN35_NO_PIPE") == nullptr;
    std::vector<npu_app> up_chunk, down_chunk;
    std::vector<npu_app> up_chunk2, down_chunk2;
    std::vector<qwen3_5vl_run> up_runs, down_runs;
#if !defined(FLM_USE_HRX)
    bool use_ud_rl = std::getenv("QWEN35_NO_UD_RL") == nullptr;
    const void* ud_rl_hidq = nullptr;
    const void* ud_rl_xq = nullptr;
    const void* ud_rl_x = nullptr;
    std::map<std::pair<const void*, int>, xrt::runlist> ud_rl_cache;
    std::vector<xrt::runlist*> ud_rl_active;
#endif
    bool chunk1024 = std::getenv("QWEN35_NO_CHUNK1024") == nullptr;
    // compact act==7 GLU via mm <-> mm_glu y-DMA-only TXN switch (zero 92 KB y2_bd scratch drain);
    // QWEN35_NO_MM_GLU=1 keeps act==5 with y2_bd drain.
    bool use_glu7 = false;
    std::vector<uint32_t> txn_to_glu, txn_from_glu;
    npu_app_manager* mgr;

    // grow-only BO reuse across L_padded sizes; QWEN35_NO_BO_REUSE=1 reallocates on every L_padded change
    bool bo_reuse = std::getenv("QWEN35_NO_BO_REUSE") == nullptr;
    int bo_cap_L = 0;
    int full_seq_L = -1;

    // LRU cache of previously seen padded-size states, as the linear block's park (the chunk apps do not depend on it);
    // QWEN35_NO_LP_PARK=1: regenerate
    bool lp_park = std::getenv("QWEN35_NO_LP_PARK") == nullptr;
    struct parked {
        int L = -1;
        int full_seq_L = -1;
        bool glu_now = false;
        npu_app upgate_proj, down_proj;
        buffer<bf16> upgate, hid;
        buffer<u8> hidq;
    };
    std::vector<std::unique_ptr<parked>> parks;
    std::unique_ptr<parked> make_parked() {
        auto p = std::make_unique<parked>();
        p->upgate_proj = mgr->create_app();
        p->down_proj = mgr->create_app();
        return p;
    }
    void swap_park(parked& p) {
        std::swap(L_old, p.L);
        std::swap(full_seq_L, p.full_seq_L);
        std::swap(glu_now, p.glu_now);
        std::swap(upgate_proj, p.upgate_proj);
        std::swap(down_proj, p.down_proj);
        if (!bo_reuse) {
            std::swap(upgate, p.upgate);
            std::swap(hid, p.hid);
            std::swap(hidq, p.hidq);
        }
    }
    void park_for(int L_padded) {
        for (size_t i = 0; i < parks.size(); i++) {
            if (parks[i]->L == L_padded) {
                swap_park(*parks[i]);
                if (i > 0) std::rotate(parks.begin(), parks.begin() + (ptrdiff_t)i, parks.begin() + (ptrdiff_t)i + 1);
                return;
            }
        }
        const size_t max_parks = bo_reuse ? 8u : 1u;
        if (parks.size() < max_parks) {
            auto slot = make_parked();
            swap_park(*slot);
            parks.insert(parks.begin(), std::move(slot));
        } else {
            swap_park(*parks.back());
            if (parks.size() > 1) std::rotate(parks.begin(), parks.end() - 1, parks.end());
        }
    }

    qwen3_5vl_mlp_prefill_context(
        qwen3_5vl_desc* desc,
        qwen3_5vl_npu_sequence* seq_gen,
        qwen3_5vl_common_buffers* common_bufs,
        npu_app_manager* gemm_app_manager
    ) : desc(desc), seq_gen(seq_gen), common_bufs(common_bufs), mgr(gemm_app_manager){
        upgate_proj = gemm_app_manager->create_app();
        down_proj = gemm_app_manager->create_app();
    }

    /// start up/gate and down of rows [512 c, 512 (c + 1)); the runs wait in up_runs[c] / down_runs[c]
    void start_chunk(int c, buffer<u8>& proj_weights) {
        up_runs.push_back(up_chunk[c].create_run(hidq, common_bufs->xq, proj_weights));
        up_runs.back().start();
        down_runs.push_back(down_chunk[c].create_run(common_bufs->x, hidq, proj_weights));
        down_runs.back().start();
    }
    /// start up/gate over rows [512 c, 512 (c + 1))
    void start_up_chunk(int c, buffer<u8>& proj_weights) {
        up_runs.push_back(up_chunk[c].create_run(hidq, common_bufs->xq, proj_weights));
        up_runs.back().start();
    }
    /// start down over rows [512 c, 512 (c + 1))
    void start_down_chunk(int c, buffer<u8>& proj_weights) {
        down_runs.push_back(down_chunk[c].create_run(common_bufs->x, hidq, proj_weights));
        down_runs.back().start();
    }
    /// start up/gate over 1024-row chunk c ([1024 c, 1024 (c + 1)))
    void start_up_chunk2(int c, buffer<u8>& proj_weights) {
        up_runs.push_back(up_chunk2[c].create_run(hidq, common_bufs->xq, proj_weights));
        up_runs.back().start();
    }
    /// start down over 1024-row chunk c ([1024 c, 1024 (c + 1)))
    void start_down_chunk2(int c, buffer<u8>& proj_weights) {
        down_runs.push_back(down_chunk2[c].create_run(common_bufs->x, hidq, proj_weights));
        down_runs.back().start();
    }
#if !defined(FLM_USE_HRX)
    /// execute pre-built [up_chunk2[c], down_chunk2[c]] runlist (cached per layer/chunk; invalidated on BO grow)
    void start_ud_chunk2(int c, buffer<u8>& proj_weights) {
        if (ud_rl_hidq != hidq.data() || ud_rl_xq != common_bufs->xq.data() || ud_rl_x != common_bufs->x.data()) {
            ud_rl_cache.clear();
            ud_rl_hidq = hidq.data();
            ud_rl_xq = common_bufs->xq.data();
            ud_rl_x = common_bufs->x.data();
        }
        auto key = std::make_pair((const void*)proj_weights.data(), c);
        auto it = ud_rl_cache.find(key);
        if (it == ud_rl_cache.end()) {
            xrt::runlist rl(*mgr->get_context());
            rl.add(up_chunk2[c].create_run(hidq, common_bufs->xq, proj_weights));
            rl.add(down_chunk2[c].create_run(common_bufs->x, hidq, proj_weights));
            it = ud_rl_cache.emplace(key, std::move(rl)).first;
        }
        it->second.execute();
        ud_rl_active.push_back(&it->second);
    }
#endif

    buffer<bf16> forward(int L, buffer<u8>& proj_weights, buffer<bf16>& rms_weights, bool prepare_only = false) {
        PREFILL_PROF_INIT();
        int L_padded = (L + 511) / 512 * 512;
        if (lp_park && L_old != L_padded && L_old != -1) park_for(L_padded);
        if (L_old != L_padded && common_bufs->acc16) {
            // up/gate leaves silu(gate) * up as down's bfp16 x operand (act 5, hid_bytes layout) in hidq
            const uint32_t inter = desc->intermediate_size;
            // (the share layout fills the same bytes: per 512 rows 2 regions of HID_REGION_BYTES_S per channel slice)
            const bool sh = seq_gen->mm_share;
            const int glu_act = (sh && use_glu7) ? 7 : 5;
            if (!prepare_only || !pipe) {
                qwen3_5vl_acc16::gen_mm(this->upgate_proj.seq(), L_padded, desc->D, {{2 * inter, 0}}, desc->get_upgate_offset(), glu_act, 0, false, sh);
                if (glu_act == 7) this->upgate_proj.seq()->prepend_raw_txn(txn_to_glu);
                qwen3_5vl_acc16::gen_mm(this->down_proj.seq(), L_padded, inter, {{desc->D, 0}}, desc->get_down_offset(), 0, 0, true, sh);
                if (glu_act == 7) this->down_proj.seq()->prepend_raw_txn(txn_from_glu);
                full_seq_L = L_padded;
            }
            if (pipe) {
                // chunk c: the x / y rows 512 c .., the hidden regions 4 c (inter / 256) ..
                const uint32_t R = qwen3_5vl_acc16::ROUND_M;
                const int nchunks = L_padded / (int)R;
                while ((int)up_chunk.size() < nchunks) {
                    const size_t c = up_chunk.size();
                    up_chunk.push_back(mgr->create_app());
                    down_chunk.push_back(mgr->create_app());
                    // up_chunk[c] and down_chunk[c] are queued strictly in pairs on the single NPU queue, so each
                    // chunk can reuse offset 0 of hidq (keeping the ~6.9 MB intermediate hot in L3 across chunks).
                    const size_t hid_off = sh ? 0 : c * 4 * (inter / qwen3_5vl_acc16::K_SLICE) * qwen3_5vl_acc16::HID_REGION_BYTES;
                    qwen3_5vl_acc16::gen_mm(up_chunk[c].seq(), R, desc->D, {{2 * inter, hid_off / 2}}, desc->get_upgate_offset(), glu_act,
                                            qwen3_5vl_acc16::x_bytes(c * R, desc->D), false, sh);
                    if (glu_act == 7) up_chunk[c].seq()->prepend_raw_txn(txn_to_glu);
                    qwen3_5vl_acc16::gen_mm(down_chunk[c].seq(), R, inter, {{desc->D, c * R * desc->D}}, desc->get_down_offset(), 0,
                                            hid_off, true, sh);
                    if (glu_act == 7) down_chunk[c].seq()->prepend_raw_txn(txn_from_glu);
                }
                if (chunk1024 && sh && L_padded >= 1024 && L_padded % 1024 == 0) {
                    const uint32_t R2 = 2 * R;
                    const int nchunks2 = L_padded / (int)R2;
                    while ((int)up_chunk2.size() < nchunks2) {
                        const size_t c = up_chunk2.size();
                        up_chunk2.push_back(mgr->create_app());
                        down_chunk2.push_back(mgr->create_app());
                        qwen3_5vl_acc16::gen_mm(up_chunk2[c].seq(), R2, desc->D, {{2 * inter, 0}}, desc->get_upgate_offset(), glu_act,
                                                qwen3_5vl_acc16::x_bytes(c * R2, desc->D), false, sh);
                        if (glu_act == 7) up_chunk2[c].seq()->prepend_raw_txn(txn_to_glu);
                        qwen3_5vl_acc16::gen_mm(down_chunk2[c].seq(), R2, inter, {{desc->D, c * R2 * desc->D}}, desc->get_down_offset(), 0,
                                                0, true, sh);
                        if (glu_act == 7) down_chunk2[c].seq()->prepend_raw_txn(txn_from_glu);
                    }
                }
            }
            L_old = L_padded;
            if (!bo_reuse || L_padded > bo_cap_L) {
                const size_t n = sh ? qwen3_5vl_acc16::hid_bytes_s(L_padded, inter) : qwen3_5vl_acc16::hid_bytes(L_padded, inter);
                hidq = this->upgate_proj.create_bo_buffer<u8>(n);
                // the host never touches hidq again: write the memset's dirty lines back before the array fills it
                memset(hidq.data(), 0, n);
                hidq.sync_to_device();
                bo_cap_L = L_padded;
            }
        } else if (L_old != L_padded){
            glu_now = seq_gen->mm_glu && L_padded >= glu_min_rows();
            seq_gen->gen_dequant_mm_512(this->upgate_proj.seq(), L_padded, desc->D, desc->intermediate_size * 2, desc->get_upgate_offset(), 0, glu_now ? 3 : 0);
            seq_gen->gen_dequant_mm_512(this->down_proj.seq(), L_padded, desc->intermediate_size, desc->D, desc->get_down_offset(), 0, 0);
            L_old = L_padded;
            if (!glu_now && (!bo_reuse || upgate.size() < (size_t)L_padded * desc->intermediate_size * 2)) {
                upgate = this->upgate_proj.create_bo_buffer<bf16>((size_t)L_padded * desc->intermediate_size * 2);
                upgate.sync_to_device();   // an NPU output: no dirty zero-fill lines left to evict over it
            }
            if (!bo_reuse || L_padded > bo_cap_L) {
                hid = this->upgate_proj.create_bo_buffer<bf16>((size_t)L_padded * desc->intermediate_size);
                memset(hid.data(), 0, hid.size() * sizeof(bf16));
                // write the zeros back now: with the fused GLU the host never syncs hid again, and dirty cache lines left by
                // the memset would otherwise be evicted over the array's output at random later (first prefill after a resize)
                hid.sync_to_device();
                bo_cap_L = L_padded;
            }
        }
        PREFILL_PROF_TICK("mlp:seq_gen+alloc");
        if (prepare_only) return buffer<bf16>();

        const size_t x_valid_bytes = (size_t)L * desc->D * sizeof(bf16);
        if (common_bufs->acc16) {
            if (full_seq_L != L_padded) {
                const uint32_t inter = desc->intermediate_size;
                const bool sh = seq_gen->mm_share;
                const int glu_act = (sh && use_glu7) ? 7 : 5;
                qwen3_5vl_acc16::gen_mm(this->upgate_proj.seq(), L_padded, desc->D, {{2 * inter, 0}}, desc->get_upgate_offset(), glu_act, 0, false, sh);
                if (glu_act == 7) this->upgate_proj.seq()->prepend_raw_txn(txn_to_glu);
                qwen3_5vl_acc16::gen_mm(this->down_proj.seq(), L_padded, inter, {{desc->D, 0}}, desc->get_down_offset(), 0, 0, true, sh);
                if (glu_act == 7) this->down_proj.seq()->prepend_raw_txn(txn_from_glu);
                full_seq_L = L_padded;
            }
            this->upgate_proj(hidq, common_bufs->xq, proj_weights);
            PREFILL_PROF_TICK("mlp:upgate+glu");
            this->down_proj(common_bufs->x, hidq, proj_weights);
            PREFILL_PROF_TICK("mlp:down_proj");
            common_bufs->x.sync_range_from_device_exact(0, x_valid_bytes);
            return buffer<bf16>(common_bufs->x.data(), (size_t)L * desc->D);
        }
        if (glu_now) {
            // the array leaves silu(gate) * up in hid: no pull, no host GLU, no push
            this->upgate_proj(hid, this->common_bufs->x, proj_weights);
        } else {
            this->upgate_proj(upgate, this->common_bufs->x, proj_weights);
            upgate.sync_range_from_device_exact(0, (size_t)L * desc->intermediate_size * 2 * sizeof(bf16));

            hid.sync_range_from_device_exact(0, (size_t)L_padded * desc->intermediate_size * sizeof(bf16));

            cpu_func::_exp_glu(hid.data(), upgate.data(), L, desc->intermediate_size, 512);
            if (L < L_padded) memset(hid.data() + (size_t)L * desc->intermediate_size, 0, (size_t)(L_padded - L) * desc->intermediate_size * sizeof(bf16));

            hid.sync_range_to_device_exact(0, (size_t)L_padded * desc->intermediate_size * sizeof(bf16));
        }
        PREFILL_PROF_TICK("mlp:upgate+glu");

        this->down_proj(common_bufs->x, hid, proj_weights);

        PREFILL_PROF_TICK("mlp:down_proj");

        common_bufs->x.sync_range_from_device_exact(0, x_valid_bytes);
        buffer<bf16> valid = buffer<bf16>(common_bufs->x.data(), (size_t)L * desc->D);

        return valid;
    }
};

struct qwen3_5vl_prefill_context{
    qwen3_5vl_desc* desc;
    qwen3_5vl_npu_sequence* seq_gen;
    qwen3_5vl_common_buffers common_bufs;
    // ensure_bufs: the buffers of the padded size used before the current one (only its buffers are used)
    qwen3_5vl_common_buffers parked_bufs;

    std::unique_ptr<qwen3_5vl_attn_block_prefill_context> attn_block;
    bool pad_only_clear = std::getenv("QWEN35_NO_GEMM_FUSE") == nullptr;
    // acc16: the post-attention residual add inside the norm's pack pass; QWEN35_NO_NORM_FUSE=1 keeps them apart
    bool fuse_norm = std::getenv("QWEN35_NO_NORM_FUSE") == nullptr;
    // the next layer's input norm in the MLP residual pass (forward's next_in_norm); QWEN35_NO_XLAYER=1 keeps it
    // at the start of each layer
    bool no_xlayer = std::getenv("QWEN35_NO_XLAYER") != nullptr;
    bool in_norm_ready = false;
    int L_old_norm = -1;
    std::unique_ptr<qwen3_5vl_linear_block_prefill_context> linear_block;
    std::unique_ptr<qwen3_5vl_mlp_prefill_context> mlp;

    // for xclbins
    npu_app_manager* gemm_app_manager;
    npu_app_manager* mha_app_manager;
    npu_app_manager * conv1d_app_manager;
    npu_app_manager * gate_delta_net_manager;
    // conv1d / delta net / attention as guests in the mm context (qwen3_5vl_launch.hpp); ll.ready says so
    qwen3_5vl_launch ll;

    qwen3_5vl_prefill_context(){}
    qwen3_5vl_prefill_context(
        npu_xclbin_manager* npu,
        qwen3_5vl_desc* model_desc,
        qwen3_5vl_npu_sequence* seq_gen,
        LM_Config& config
    ) : desc(model_desc), seq_gen(seq_gen) {
        // mm_rtm2_glu.xclbin (FLM_Xclbin/dequant_mm_bfp16_rtm2_glu_512x512x512): same Q4_K weights and dispatch layout as mm.xclbin,
        // dequantized in the core with bfp16 activations and a native bfp16 multiply. Used when the model's xclbin folder has it;
        // QWEN35_NO_BFP_MM=1 keeps mm.xclbin.
        const std::string xdir = utils::path_join(config.exec_path, "xclbins", config.model_name);
        const std::string bfp_mm = utils::path_join(xdir, "mm_rtm2_glu.xclbin");
        const char* no_bfp = std::getenv("QWEN35_NO_BFP_MM");
        // mm_acc16.xclbin (FLM_Xclbin/dequant_mm_bfp16_acc16_512x1024) goes first: bfp16 x packed on the host, bf16 partial
        // sums between k slices, the GLU written as down's bfp16 x; QWEN35_NO_BF16ACC=1 keeps the choice below
        const std::string acc16_mm = utils::path_join(xdir, "mm_acc16.xclbin");
        const char* no_acc16 = std::getenv("QWEN35_NO_BF16ACC");
        const uint32_t inter = desc->intermediate_size;
        const bool allow_kv_interleave = std::getenv("QWEN35_NO_KV_INTERLEAVE") == nullptr;
        const bool kv_ok = (desc->DK % 1024 == 0 && desc->DV % 1024 == 0)
            || (allow_kv_interleave && (desc->DK + desc->DV) % 1024 == 0);
        const bool use_acc16 = std::filesystem::exists(acc16_mm) && !(no_acc16 && no_acc16[0] == '1')
            && desc->Linear_DV == desc->DQ
            && qwen3_5vl_acc16::supports(512, desc->D, desc->Linear_DQKV, 0)
            && qwen3_5vl_acc16::supports(512, desc->D, desc->Linear_DV, 1)
            && qwen3_5vl_acc16::supports(512, desc->Linear_DV, desc->D, 0)
            && desc->DQ % 1024 == 0 && kv_ok
            && qwen3_5vl_acc16::supports(512, desc->D, 2 * inter, 5)
            && inter % qwen3_5vl_acc16::K_SLICE == 0 && inter / qwen3_5vl_acc16::K_SLICE <= 64
            && qwen3_5vl_acc16::supports(512, inter, desc->D, 0);
        const bool use_bfp = !use_acc16 && std::filesystem::exists(bfp_mm) && !(no_bfp && no_bfp[0] == '1');
        // its SHARE build mm_acc16s.xclbin (the 4 cores of a column share their dequantized blocks, ~4% faster) with
        // qwen3_5_acc16s.switches, when the folder has both; QWEN35_NO_MM_SHARE=1 keeps mm_acc16.xclbin
        const std::string share_mm = utils::path_join(xdir, "mm_acc16s.xclbin");
        const char* no_share = std::getenv("QWEN35_NO_MM_SHARE");
        const bool use_share = use_acc16 && std::filesystem::exists(share_mm)
            && std::filesystem::exists(utils::path_join(xdir, "qwen3_5_acc16s.switches")) && !(no_share && no_share[0] == '1');
        this->gemm_app_manager = npu->register_xclbin(use_share ? share_mm : use_acc16 ? acc16_mm : use_bfp ? bfp_mm : utils::path_join(xdir, "mm.xclbin"));
        seq_gen->mm_acc16 = common_bufs.acc16 = use_acc16;
        seq_gen->mm_share = use_share;
        if (use_acc16) header_print("qwen3.5", std::string("prefill mm: bfp16 operands, bf16 partial sums (") + (use_share ? "mm_acc16s" : "mm_acc16") + ".xclbin)");
        // its fused GLU epilogue (rtp_act 3) computes silu(gate) * up in the array; QWEN35_NO_GLU=1 keeps the host GLU
        const char* no_glu = std::getenv("QWEN35_NO_GLU");
        seq_gen->mm_glu = use_bfp && desc->intermediate_size % 512 == 0 && !(no_glu && no_glu[0] == '1');
        // conv1d, the delta net and attention in mm_rtm2_glu's context when the folder has qwen3_5.switches (built
        // against it, see qwen3_5vl_launch.hpp); runlists need preemption off. Its delta net app gdn is the chunked
        // core (GDN_CHUNK_MODE=1); QWEN35_GDN_RECURRENT=1 takes gdn0, the per-token recurrence of
        // GateDeltaNet_prefill.xclbin (FLM_Xclbin/Qwen3_5/prefill_switches)
        const char* gdn_rec = std::getenv("QWEN35_GDN_RECURRENT");
        const std::string gdn_app = gdn_rec && gdn_rec[0] == '1' ? "gdn0" : "gdn";
        ll.names = {"cold_mm", "mm_then_conv", "conv_then_" + gdn_app, gdn_app + "_then_mm", "mm_then_attn", "attn_then_mm"};
        // the block conv1d app convb (CONV_T tokens per DMA block, FLM_Xclbin/Qwen3_5/conv1d_prefill) when the switches
        // have it; QWEN35_NO_CONV_BLOCK=1 keeps conv
        const char* no_conv_block = std::getenv("QWEN35_NO_CONV_BLOCK");
        if (!(no_conv_block && no_conv_block[0] == '1')) ll.optional = {"mm_then_convb", "convb_then_" + gdn_app};
        // the bfp16 attention app attnc when the switches have it (qwen3_5vl_attn_bfp16.hpp); QWEN35_NO_ATTN_BFP16=1
        // keeps attn
        const char* no_attnc = std::getenv("QWEN35_NO_ATTN_BFP16");
        if (!(no_attnc && no_attnc[0] == '1')) {
            ll.optional.push_back("mm_then_attnc");
            ll.optional.push_back("attnc_then_mm");
        }
        // mm_acc16s's act 6 (the qkv projection + conv1d, then straight into the delta net) when the switches have
        // mm_then_<gdn>; QWEN35_NO_CONV_MM=1 keeps the projection + conv1d app
        const char* no_conv_mm = std::getenv("QWEN35_NO_CONV_MM");
        const bool try_conv_mm = use_share && !(no_conv_mm && no_conv_mm[0] == '1');
        if (try_conv_mm) ll.optional.push_back("mm_then_" + gdn_app);
        // mm_acc16s's compact act==7 GLU (mm_glu, zero 92 KB scratch drain) via lightweight y-DMA TXN switches;
        // QWEN35_NO_MM_GLU=1 keeps act==5
        const char* no_mm_glu = std::getenv("QWEN35_NO_MM_GLU");
        const bool try_mm_glu = use_share && !(no_mm_glu && no_mm_glu[0] == '1');
        if (try_mm_glu) {
            ll.optional.push_back("mm_then_mm_glu");
            ll.optional.push_back("mm_glu_then_mm");
        }
        const char* no_lm_sw = std::getenv("QWEN35_NO_PREFILL_LM_SW");
        if (use_share && !(no_lm_sw && no_lm_sw[0] == '1')) {
            ll.optional.push_back("mm_then_lm");
            ll.optional.push_back("lm_then_mm");
        }
#ifdef QWEN3_5VL_PREFILL_PROFILE
        if (const char* e = std::getenv("QWEN35_PROF_SPLIT"); e && e[0] == '1') {
            ll.names.push_back("conv_then_mm");
            ll.names.push_back("mm_then_" + gdn_app);
            ll.optional.push_back("convb_then_mm");
        }
#endif
        // with mm_acc16 the pairs come from qwen3_5_acc16.switches (FLM_Xclbin/Qwen3_5/prefill_switches_acc16)
        // (mm_acc16s: qwen3_5_acc16s.switches)
        const std::string sw_file = utils::path_join(xdir, use_share ? "qwen3_5_acc16s.switches" : use_acc16 ? "qwen3_5_acc16.switches" : "qwen3_5.switches");
        if ((use_bfp || use_acc16) && !npu->is_preemption_enabled() && ll.ensure(gemm_app_manager, sw_file)) {
            header_print("qwen3.5", "prefill conv1d, delta net and attention share the mm hardware context (control-packet switches)");
            this->conv1d_app_manager = this->gate_delta_net_manager = this->mha_app_manager = gemm_app_manager;
        } else {
            this->conv1d_app_manager = npu->register_xclbin(utils::path_join(xdir, "conv.xclbin"));
            this->gate_delta_net_manager = npu->register_xclbin(utils::path_join(xdir, "GateDeltaNet_prefill.xclbin"));
            this->mha_app_manager = npu->register_xclbin(utils::path_join(xdir, "attn.xclbin"));
        }
        qwen3_5vl_launch* sw = ll.ready ? &ll : nullptr;

        // create buffers for storing dequantized weights
        // this is to ensure linear_qkv buffer has same size with attn qkvg
        size_t qkvg_size = std::max(desc->Linear_DQ + desc->Linear_DK + desc->Linear_DV, desc->DQ * 2 + desc->DK + desc->DV);
        // this is to ensure they have same out projection
        assert(desc->Linear_DV == desc->DQ);

        this->linear_block = std::make_unique<qwen3_5vl_linear_block_prefill_context>(
            desc,
            seq_gen,
            &common_bufs,
            gemm_app_manager,
            conv1d_app_manager,
            gate_delta_net_manager,
            sw
        );
        this->linear_block->sw_to_gdn = ll.names[2];
        this->linear_block->sw_from_gdn = ll.names[3];
        if (ll.has("mm_then_convb") && ll.has("convb_then_" + gdn_app)) {
            header_print("qwen3.5", "prefill conv1d: block app (convb)");
            this->linear_block->conv_block = true;
            this->linear_block->sw_to_conv = "mm_then_convb";
            this->linear_block->sw_to_gdn = "convb_then_" + gdn_app;
        }
        if (sw && try_conv_mm && ll.has("mm_then_" + gdn_app)) {
            header_print("qwen3.5", "prefill conv1d: in the qkv projection's epilogue (mm_acc16s act 6)");
            this->linear_block->conv_mm = true;
            this->linear_block->sw_mm_to_gdn = "mm_then_" + gdn_app;
        }

        this->attn_block = std::make_unique<qwen3_5vl_attn_block_prefill_context>(
            desc,
            seq_gen,
            &common_bufs,
            gemm_app_manager,
            mha_app_manager,
            sw
        );

        this->mlp = std::make_unique<qwen3_5vl_mlp_prefill_context>(
            desc,
            seq_gen,
            &common_bufs,
            gemm_app_manager
        );
#if !defined(FLM_USE_HRX)
        if (sw && try_mm_glu && ll.has("mm_then_mm_glu") && ll.has("mm_glu_then_mm")
            && !ll.raw_txn("mm_then_mm_glu").empty() && !ll.raw_txn("mm_glu_then_mm").empty()) {
            header_print("qwen3.5", "prefill mlp: compact act==7 GLU (mm_glu y-DMA TXN switches, zero scratch drain)");
            this->mlp->use_glu7 = true;
            this->mlp->txn_to_glu = ll.raw_txn("mm_then_mm_glu");
            this->mlp->txn_from_glu = ll.raw_txn("mm_glu_then_mm");
        }
#endif
    }

    /// layer 0 a linear layer on the pipelined acc16 path: per 512-row chunk, embed(r0, r1) writes rows [r0, r1) of
    /// residual, then the chunk is normed and packed and its z projection / alpha / beta started (as the MLP residual
    /// pass does for the next layer), so the array works while the host embeds the next chunk. False (nothing done)
    /// where that path does not apply. QWEN35_NO_EMBED_PIPE=1: never.
    bool embed_layer0(buffer<bf16>& residual, int L, const std::function<void(int, int)>& embed, buffer<bf16>& rms_weights,
                      buffer<u8>& proj, buffer<bf16>& alpha, buffer<bf16>& beta, buffer<bf16>& ssm) {
        static const bool no_embed_pipe = std::getenv("QWEN35_NO_EMBED_PIPE") != nullptr;
        if (no_embed_pipe || !(common_bufs.acc16 && fuse_norm && mlp->pipe) || no_xlayer || desc->is_attn_layer(0)) return false;
        ensure_bufs(L);
        static const bool no_ab_ahead = std::getenv("QWEN35_NO_AB_AHEAD") != nullptr;
        bool next_ssm = linear_block->conv_mm && linear_block->ll && !no_ab_ahead;
#if defined(FLM_USE_HRX)
        next_ssm = false;
#endif
        const int R = (int)qwen3_5vl_acc16::ROUND_M;
        const int L_padded = (L + R - 1) / R * R;
        const bool use_e2 = mlp->chunk1024 && seq_gen->mm_share && L_padded >= 1024 && L_padded % 1024 == 0;
        const int step = use_e2 ? 2 * R : R;
        const int chunks = (L + step - 1) / step;
        memset(common_bufs.xh.data() + (size_t)L * desc->D, 0, (size_t)(8 * ((L + 7) / 8) - L) * desc->D * sizeof(bf16));
        for (int c = 0; c < chunks; c++) {
            const int r0 = c * step, r1 = std::min(L, r0 + step);
            embed(r0, r1);
            common_bufs.norm_pack_rows(residual.data(), rms_weights.data(), r0, r1, desc->D, nullptr, true, c == chunks - 1);
            if (next_ssm) {
                if (use_e2) {
                    if (!linear_block->z_start2(c, L, proj, ssm)) {
                        linear_block->z_start(2 * c, L, proj, ssm);
                        linear_block->z_start(2 * c + 1, L, proj, ssm);
                    }
                } else {
                    linear_block->z_start(c, L, proj, ssm);
                }
                if (!(c == chunks - 1 && linear_block->defer_ab_tail(r0, r1, L, ssm)))
                    linear_block->ab_rows(common_bufs.xh.data(), r0, r1, L, alpha, beta, ssm, c == chunks - 1);
            }
        }
        L_old_norm = L;
        in_norm_ready = layer0_ready = true;
        return true;
    }
    bool layer0_ready = false;
    bool lm_restored = false;
    std::function<void()> on_last_cpu_mlp;

    /// the activation buffers for L rows (grow-only BO reuse; QWEN35_NO_BO_REUSE=1 reallocates on every L_padded change)
    void ensure_bufs(int L) {
        int L_padded = (L + 511) / 512 * 512;
        size_t x_size = (size_t)L_padded * desc->D;

        static const bool bo_reuse = std::getenv("QWEN35_NO_BO_REUSE") == nullptr;
        // the previous size's buffers parked as the blocks' state (QWEN35_NO_LP_PARK=1: made again)
        static const bool lp_park = std::getenv("QWEN35_NO_LP_PARK") == nullptr;
        if (!bo_reuse && lp_park && x_size != common_bufs.x.size() && common_bufs.x.size()) {
            auto& a = common_bufs;
            auto& b = parked_bufs;
            std::swap(a.x, b.x); std::swap(a.gate, b.gate); std::swap(a.after_mix, b.after_mix);
            std::swap(a.xq, b.xq); std::swap(a.mixq, b.mixq); std::swap(a.xh, b.xh);
            std::swap(a.xq_tail, b.xq_tail); std::swap(a.mixq_tail, b.mixq_tail);
            std::swap(a.cap_L_padded, b.cap_L_padded); std::swap(a.cur_L_padded, b.cur_L_padded);
        }
        const bool need_alloc = bo_reuse ? (L_padded > common_bufs.cap_L_padded) : (x_size != common_bufs.x.size());
        if (need_alloc) {
            common_bufs.x = this->gemm_app_manager->create_bo_buffer<bf16>((size_t)L_padded * desc->D);
            common_bufs.after_mix = this->gemm_app_manager->create_bo_buffer<bf16>((size_t)L_padded * desc->Linear_DV);
            common_bufs.gate = this->gemm_app_manager->create_bo_buffer<bf16>((size_t)L_padded * desc->Linear_DV);
            common_bufs.gate.sync_to_device();   // an NPU output: no dirty zero-fill lines left to evict over it
            if (common_bufs.acc16) {
                // zero padding blocks; the packs then rewrite rows [0, round8(L)) only (pad rows of an mm are independent)
                const size_t nx = qwen3_5vl_acc16::x_bytes(L_padded, desc->D);
                const size_t nm = qwen3_5vl_acc16::x_bytes(L_padded, desc->Linear_DV);
                common_bufs.xq = this->gemm_app_manager->create_bo_buffer<u8>(nx);
                common_bufs.mixq = this->gemm_app_manager->create_bo_buffer<u8>(nm);
                memset(common_bufs.xq.data(), 0, nx);
                memset(common_bufs.mixq.data(), 0, nm);
                common_bufs.xq.sync_to_device();
                common_bufs.mixq.sync_to_device();
                common_bufs.xq_tail = {};
                common_bufs.mixq_tail = {};
                // from here on the host only reads x and after_mix
                common_bufs.x.sync_to_device();
                common_bufs.after_mix.sync_to_device();
                common_bufs.xh.assign(x_size, bf16(0.0f));
            }
            common_bufs.cap_L_padded = L_padded;
        }
        common_bufs.cur_L_padded = L_padded;
    }

    buffer<bf16> forward(int layer_idx, buffer<bf16>& residual, int L, buffer<u8>& all_proj_weights, buffer<bf16>& rms_weights, buffer<bf16>& rope_weights, buffer<bf16>& kv_cache, std::vector<int>& input_idx, buffer<bf16>& alpha_proj_cpu, buffer<bf16>& beta_proj_cpu, int L_begin = 0, const bf16* next_in_norm = nullptr, int out_from = 0,
                         buffer<bf16>* next_alpha = nullptr, buffer<bf16>* next_beta = nullptr, buffer<bf16>* next_ssm = nullptr,
                         buffer<u8>* next_proj = nullptr, std::function<void(int, int, bool)> tap_chunk = {},
                         std::function<void()>* pending_tap = nullptr){
        PREFILL_PROF_INIT();
        // a linear next layer: its alpha / beta in the MLP residual pass too (linear block ab_rows); QWEN35_NO_AB_AHEAD=1
        // leaves them to its block
        static const bool no_ab_ahead = std::getenv("QWEN35_NO_AB_AHEAD") != nullptr;
        if (no_ab_ahead || !next_alpha || !next_beta || !linear_block->conv_mm || !linear_block->ll) next_ssm = nullptr;
#if defined(FLM_USE_HRX)
        next_ssm = nullptr;   // no conv mm path (linear block)
#endif
        ensure_bufs(L);
        buffer<bf16> block_output;
        // next_in_norm (the next layer's input norm weights) only where the pipelined MLP can take it
        if (!(common_bufs.acc16 && fuse_norm && mlp->pipe) || no_xlayer) next_in_norm = nullptr;
        if ((layer_idx == 0 && !layer0_ready) || L != L_old_norm) in_norm_ready = false;
        layer0_ready = false;
        L_old_norm = L;
        if (in_norm_ready) {
            // the previous layer's MLP residual pass (layer 0: embed_layer0) left this layer's normed rows in xh / xq
            in_norm_ready = false;
#if defined(FLM_USE_HRX)
            // HRX: the per-chunk ranged flushes made while the MLP runs are in flight do not all reach the device
            // (racy wrong prefill); flush xq whole once
            common_bufs.xq.sync_range_to_device_exact(0, qwen3_5vl_acc16::x_bytes((L + 511) / 512 * 512, desc->D));
#endif
        } else if (common_bufs.acc16) {
            common_bufs.norm_pack(residual.data(), rms_weights.data(), L, desc->D);
        } else {
            const size_t x_size = (size_t)((L + 511) / 512 * 512) * desc->D;
            // the input norm writes rows [0, L) whole, so only the padding rows need clearing (QWEN35_NO_GEMM_FUSE=1: all)
            if (pad_only_clear) memset(common_bufs.x.data() + (size_t)L * desc->D, 0, (x_size - (size_t)L * desc->D) * sizeof(bf16));
            else memset(common_bufs.x.data(), 0, x_size * sizeof(bf16));

            // for all layers , first step is store a residual and do input layer norm
            // this step do the rms norm and store it to x, the residual is kept
            cpu_func::_rms_norm(common_bufs.x, residual, rms_weights.data(), desc->D, L, 0, 0);
            common_bufs.x.sync_range_to_device_exact(0, x_size * sizeof(bf16));
        }
        PREFILL_PROF_TICK("layer:input_rms_norm");
        // out_from (a multiple of 512): only rows [out_from, L) of the output are needed (the caller's last layer),
        // the K / V rows of the whole chunk still written; attention layers of the pipelined acc16 path only
        const int R = (int)qwen3_5vl_acc16::ROUND_M;
        if (!(common_bufs.acc16 && fuse_norm && mlp->pipe && desc->is_attn_layer(layer_idx)) || out_from % R != 0
            || out_from >= L) out_from = 0;
        static const bool always_cold = std::getenv("QWEN35_ALWAYS_COLD") != nullptr;
        const bool need_cold = always_cold || (layer_idx == 0 && !lm_restored);
        if (desc->is_attn_layer(layer_idx)) {
            attn_block->out_from = out_from;
            attn_block->defer_o = common_bufs.acc16 && fuse_norm && mlp->pipe;
            attn_block->cold_mm_first = need_cold;
            block_output = this->attn_block->forward(layer_idx, L, all_proj_weights, rope_weights, kv_cache, input_idx, L_begin);
            attn_block->out_from = 0;
            PREFILL_PROF_TICK("layer:attn_block_total");
        }
        else {
            linear_block->defer_o = common_bufs.acc16 && fuse_norm && mlp->pipe;
            linear_block->cold_mm_first = need_cold;
            block_output = this->linear_block->forward(L, all_proj_weights, rope_weights, kv_cache, alpha_proj_cpu, beta_proj_cpu, pending_tap);
            PREFILL_PROF_TICK("layer:linear_block_total");
        }
        // fallback if linear_block did not take the gm path (HRX or short L): flush before post_attn_rms_norm mutates residual
        if (pending_tap && *pending_tap) {
            (*pending_tap)();
            *pending_tap = {};
        }

        if (common_bufs.acc16 && fuse_norm && mlp->pipe) {
            static const bool no_last_cpu = std::getenv("QWEN35_NO_LAST_CPU") != nullptr;
            if (!no_last_cpu && out_from > 0 && next_in_norm == nullptr && !tap_chunk) {
                // Last layer: only row L - 1 reaches lm_head; run 1-row post-attn norm + MLP (up/gate + SiLU + down)
                // on CPU (~0.3 ms vs 1.25 ms NPU 512-row round).
                if (on_last_cpu_mlp) {
                    on_last_cpu_mlp();
                    on_last_cpu_mlp = {};
                }
                const uint32_t D = desc->D, I = desc->intermediate_size;
                const int last = L - 1;
                bf16* res = residual.data() + (size_t)last * D;
                const bf16* bo = block_output.data() + (size_t)last * D;
                cpu_func::_add_row(res, bo, D);
                std::vector<bf16> xn(D), ug(2 * I), hid(I), down(D);
                cpu_func::_rms_norm_row(xn.data(), res, rms_weights.data() + D, D);
                qwen3_5vl_acc16::conv_state_tail_q4k(ug.data(), xn.data(), 1, all_proj_weights.data() + desc->get_upgate_offset(), D, 2 * I);
                // up/gate weights are interleaved in 512-row slabs: [up 512 | gate 512]
                for (uint32_t s = 0; s < I / 512; s++) {
                    const bf16* up_p = ug.data() + (size_t)s * 1024;
                    const bf16* gt_p = up_p + 512;
                    bf16* h_p = hid.data() + (size_t)s * 512;
                    for (uint32_t j = 0; j < 512; j++) {
                        const float g = (float)gt_p[j];
                        const float sg = g / (1.0f + std::exp(-g));
                        h_p[j] = bf16(sg * (float)up_p[j]);
                    }
                }
                qwen3_5vl_acc16::conv_state_tail_q4k(down.data(), hid.data(), 1, all_proj_weights.data() + desc->get_down_offset(), I, D);
                cpu_func::_add_row(res, down.data(), D);
                PREFILL_PROF_TICK("layer:mlp_residual");
                return residual;
            }
            // per 512 rows: (the o projection's rows done) residual add + post-attention norm, then up/gate and down
            // of those rows start while the host norms the next; the MLP residual per chunk as its down completes
            mlp->forward(L, all_proj_weights, rms_weights, true);
            const int L_padded = (L + R - 1) / R * R;
            const bool use_c2 = mlp->chunk1024 && seq_gen->mm_share && out_from == 0 && L_padded >= 1024 && L_padded % 1024 == 0;
            const int chunks = (L + R - 1) / R, c0 = out_from / R;
            const size_t row_bytes = (size_t)desc->D * sizeof(bf16);
            // empty: the block synced x whole
            auto& pend = desc->is_attn_layer(layer_idx) ? attn_block->o_pending : linear_block->o_pending;
            if (use_c2) {
                const int nchunks2 = L_padded / (2 * R);
                const bool pend_is_c2 = (int)pend.size() == nchunks2;
                const bool pend_is_split0 = (int)pend.size() == nchunks2 + 1;
                for (int c2 = 0; c2 < nchunks2; c2++) {
                    const int ca = 2 * c2, cb = ca + 1;
                    const int r0 = ca * R, r1 = std::min(L, (cb + 1) * R);
                    if (!pend.empty()) {
                        if (pend_is_c2) {
                            flm::npu::wait_for_completion(pend[c2], "linear_o_proj");
                        } else if (pend_is_split0) {
                            if (c2 == 0) {
                                flm::npu::wait_for_completion(pend[0], "linear_o_proj");
                                flm::npu::wait_for_completion(pend[1], "linear_o_proj");
                            } else {
                                flm::npu::wait_for_completion(pend[c2 + 1], "linear_o_proj");
                            }
                        } else {
                            flm::npu::wait_for_completion(pend[ca], "linear_o_proj");
                            flm::npu::wait_for_completion(pend[cb], "linear_o_proj");
                        }
                        common_bufs.x.sync_range_from_device_exact(r0 * row_bytes, (r1 - r0) * row_bytes);
                    }
                    common_bufs.norm_pack_rows(residual.data(), rms_weights.data() + desc->D, r0, r1, desc->D,
                                               block_output.data(), false, c2 == nchunks2 - 1);
#if !defined(FLM_USE_HRX)
                    if (mlp->use_ud_rl && L_padded <= 2048) mlp->start_ud_chunk2(c2, all_proj_weights);
                    else {
                        mlp->ud_rl_cache.clear();
                        mlp->start_up_chunk2(c2, all_proj_weights);
                        mlp->start_down_chunk2(c2, all_proj_weights);
                    }
#else
                    mlp->start_up_chunk2(c2, all_proj_weights);
                    mlp->start_down_chunk2(c2, all_proj_weights);
#endif
                }
            } else {
                for (int c = c0; c < chunks; c++) {
                    const int r0 = c * R, r1 = std::min(L, r0 + R);
                    if (!pend.empty()) {
                        flm::npu::wait_for_completion(pend[c], "linear_o_proj");
                        common_bufs.x.sync_range_from_device_exact(r0 * row_bytes, (r1 - r0) * row_bytes);
                    }
                    common_bufs.norm_pack_rows(residual.data(), rms_weights.data() + desc->D, r0, r1, desc->D,
                                               block_output.data(), false, c == chunks - 1);
                    mlp->start_up_chunk(c, all_proj_weights);
                    mlp->start_down_chunk(c, all_proj_weights);
                }
            }
            pend.clear();
            PREFILL_PROF_TICK("layer:post_attn_rms_norm");
            // the next layer's input norm in the residual add's pass, per chunk as its down lands (up/gate of chunk c
            // read only xq's chunk c, done before its down); only linear layers read xh
            const bool next_keep_xh = next_in_norm != nullptr
                && (!(layer_idx + 1 < (int)desc->num_hidden_layers && desc->is_attn_layer(layer_idx + 1))
                    || layer_idx + 1 == (int)desc->num_hidden_layers - 1);
            if (next_keep_xh) memset(common_bufs.xh.data() + (size_t)L * desc->D, 0, (size_t)(8 * ((L + 7) / 8) - L) * desc->D * sizeof(bf16));
            const int n_mlp = use_c2 ? (L_padded / (2 * R)) : (chunks - c0);
            for (int mi = 0; mi < n_mlp; mi++) {
                const int r0 = use_c2 ? (mi * 2 * R) : ((c0 + mi) * R);
                const int r1 = std::min(L, r0 + (use_c2 ? 2 * R : R));
                const bool is_last = (mi == n_mlp - 1);
#if !defined(FLM_USE_HRX)
                if (use_c2 && mlp->use_ud_rl && L_padded <= 2048) mlp->ud_rl_active[mi]->wait();
                else
#endif
                flm::npu::wait_for_completion(mlp->down_runs[mi], "mlp_down_proj");
                if (is_last) PREFILL_PROF_TICK("layer:mlp_residual");
                common_bufs.x.sync_range_from_device_exact(r0 * row_bytes, (r1 - r0) * row_bytes);
                if (next_in_norm) {
                    common_bufs.norm_pack_rows(residual.data(), next_in_norm, r0, r1, desc->D, common_bufs.x.data(), next_keep_xh, is_last);
                    if (is_last) PREFILL_PROF_TICK("layer:last_norm_idle");
                    if (next_ssm && c0 == 0) {
                        if (use_c2) {
                            if (next_proj && !linear_block->z_start2(mi, L, *next_proj, *next_ssm)) {
                                linear_block->z_start(2 * mi, L, *next_proj, *next_ssm);
                                linear_block->z_start(2 * mi + 1, L, *next_proj, *next_ssm);
                            }
                        } else {
                            if (next_proj) linear_block->z_start(mi, L, *next_proj, *next_ssm);
                        }
                        if (!(is_last && linear_block->defer_ab_tail(r0, r1, L, *next_ssm)))
                            linear_block->ab_rows(common_bufs.xh.data(), r0, r1, L, *next_alpha, *next_beta, *next_ssm, is_last);
                    } else if (!next_ssm && next_proj && c0 == 0 && layer_idx + 1 < (int)desc->num_hidden_layers && desc->is_attn_layer(layer_idx + 1)) {
                        if (use_c2) {
                            if (!attn_block->kv_start2(mi, L, *next_proj)) {
                                attn_block->kv_start(2 * mi, L, *next_proj);
                                attn_block->kv_start(2 * mi + 1, L, *next_proj);
                            }
                        } else {
                            attn_block->kv_start(mi, L, *next_proj);
                        }
                    }
                    if (is_last) PREFILL_PROF_TICK("layer:last_ab_idle");
                    if (tap_chunk) tap_chunk(r0, r1, is_last);
                    continue;
                }
                #pragma omp parallel for num_threads(qwen3_5vl_acc16::PACK_THREADS) schedule(static)
                for (int g = r0 / 8; g < (r1 + 7) / 8; g++)
                    for (int l = 8 * g; l < std::min(r1, 8 * g + 8); l++)
                        cpu_func::_add_row(residual.data() + (size_t)l * desc->D, common_bufs.x.data() + (size_t)l * desc->D, desc->D);
                if (tap_chunk) tap_chunk(r0, r1, is_last);
            }
            for (auto& r : mlp->up_runs) flm::npu::wait_for_completion(r, "mlp_upgate");
            mlp->up_runs.clear();
            mlp->down_runs.clear();
#if !defined(FLM_USE_HRX)
            mlp->ud_rl_active.clear();
#endif
            in_norm_ready = next_in_norm != nullptr;
            PREFILL_PROF_TICK("layer:mlp_residual");
            return residual;
        }

        if (common_bufs.acc16 && fuse_norm) {
            // the residual add in the norm's pass; rows [L, padded) of the residual are never read
            common_bufs.norm_pack(residual.data(), rms_weights.data() + desc->D, L, desc->D, block_output.data(), false);
        } else if (common_bufs.acc16) {
            cpu_func::_residual_add(residual, block_output, residual, residual.size());
            common_bufs.norm_pack(residual.data(), rms_weights.data() + desc->D, L, desc->D);
        } else {
            const size_t x_size = (size_t)((L + 511) / 512 * 512) * desc->D;
            if (x_size > (size_t)L * desc->D)
                memset(common_bufs.x.data() + (size_t)L * desc->D, 0, (x_size - (size_t)L * desc->D) * sizeof(bf16));
            cpu_func::_residual_add(residual, block_output, residual, residual.size());
            cpu_func::_rms_norm(common_bufs.x, residual, rms_weights.data() + desc->D, desc->D, L, 0, 0);

            common_bufs.x.sync_range_to_device_exact(0, x_size * sizeof(bf16));
        }
        PREFILL_PROF_TICK("layer:post_attn_rms_norm");

        auto mlp_out = mlp->forward(L, all_proj_weights, rms_weights);
        PREFILL_PROF_TICK("layer:mlp_block_total");

        if (common_bufs.acc16 && fuse_norm) {
            #pragma omp parallel for num_threads(qwen3_5vl_acc16::PACK_THREADS) schedule(static)
            for (int g = 0; g < (L + 7) / 8; g++)
                for (int l = 8 * g; l < std::min(L, 8 * g + 8); l++)
                    cpu_func::_add_row(residual.data() + (size_t)l * desc->D, mlp_out.data() + (size_t)l * desc->D, desc->D);
        } else {
            cpu_func::_residual_add(residual, mlp_out, residual, residual.size());
        }
        PREFILL_PROF_TICK("layer:mlp_residual");

        return residual;
    }
};

#endif
