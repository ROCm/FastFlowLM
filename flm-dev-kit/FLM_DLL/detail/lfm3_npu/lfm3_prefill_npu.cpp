// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "lfm3_npu_detail.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>

using namespace lfm3_cpu;

/// LFM3_PROFILE=1: per-stage wall time of the NPU prefill, printed after every prefill call
namespace {
#if defined(FLM_USE_HRX)
constexpr bool is_hrx_backend = true;
#else
constexpr bool is_hrx_backend = false;
#endif

/// Fenced page-aligned ranged BO sync (parallelized across up to 4 threads for >= 2 MB ranges to cut clflushopt latency).
void par_sync_range(bytes& b, size_t offset, size_t nbytes, bool to_device, int) {
    if (nbytes == 0 || offset >= b.size()) return;
    constexpr size_t PAGE = 4096;
    const size_t start = offset & ~(PAGE - 1);
    const size_t raw_end = std::min(b.size(), offset + nbytes);
    const size_t end = std::min(b.size(), (raw_end + PAGE - 1) & ~(PAGE - 1));
    const size_t len = end - start;
    if (len == 0) return;
    static const bool single_sync = (std::getenv("LFM3_SINGLE_SYNC") != nullptr);
    if (!single_sync && len >= (512u << 10)) {
        const size_t pages = len / PAGE;
        const int parts = (int)std::min<size_t>(4, pages);
        lfm3_acc16::prefill_pool().run(parts, [&](int64_t p0, int64_t p1, int) {
            for (int64_t p = p0; p < p1; p++) {
                const size_t ps = start + ((size_t)p * pages / parts) * PAGE;
                const size_t pe = start + ((size_t)(p + 1) * pages / parts) * PAGE;
                if (pe > ps) {
                    if (to_device) b.sync_range_to_device_exact(ps, pe - ps);
                    else b.sync_range_from_device_exact(ps, pe - ps);
                }
            }
        });
        std::atomic_thread_fence(std::memory_order_seq_cst);
        return;
    }
    if (to_device) b.sync_range_to_device_exact(start, len);
    else b.sync_range_from_device_exact(start, len);
}

inline void par_sync_to(bytes& b, size_t nbytes, int nth) { par_sync_range(b, 0, nbytes, true, nth); }
inline void par_sync_from(bytes& b, size_t nbytes, int nth) { par_sync_range(b, 0, nbytes, false, nth); }
struct stage_timer {
    bool on = std::getenv("LFM3_PROFILE") != nullptr;
    std::vector<std::pair<std::string, double>> acc;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    void tick(const char* name) {
        if (!on) return;
        const auto now = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - t0).count();
        t0 = now;
        for (auto& a : acc) if (a.first == name) { a.second += ms; return; }
        acc.emplace_back(name, ms);
    }
    void print(int tokens) {
        if (!on) return;
        double tot = 0;
        for (auto& a : acc) tot += a.second;
        std::fprintf(stderr, "prefill profile (%d tokens, %.0f ms accounted):", tokens, tot);
        for (auto& a : acc) std::fprintf(stderr, "  %s %.0f", a.first.c_str(), a.second);
        std::fprintf(stderr, "\n");
    }
};
}

/// Prefill of `ids` on the NPU stages (see lfm3_prefill.hpp), in passes of at most PASS_TOKENS tokens.
buffer<bf16> lfm3_npu::Impl::prefill_npu(std::vector<int>& ids) {
    buffer<bf16> logits;
    const int total = (int)ids.size();
    for (int begin = 0; begin < total; begin += lfm3_prefill_ctx::PASS_TOKENS) {
        const int n = std::min(lfm3_prefill_ctx::PASS_TOKENS, total - begin);
        const bool last = begin + n == total;
        buffer<bf16> r = pctx->use_acc16 ? prefill_npu_pass_acc16(ids.data() + begin, n, last)
                                         : prefill_npu_pass(ids.data() + begin, n, last);
        if (last) logits = std::move(r);   // move: copy-assigning a buffer makes a non-owning view (XRT build)
    }
    return logits;
}

buffer<bf16> lfm3_npu::Impl::prefill_npu_pass(const int* ids, int n, bool want_logits) {
    if (!weights_loaded) throw std::runtime_error("lfm3_npu: weights are not loaded");
    if ((uint32_t)(ctx + n) > MAX_L) throw std::runtime_error("lfm3_npu: context would exceed MAX_L (" + std::to_string(MAX_L) + ")");
    lfm3_prefill_ctx& P = *pctx;
    d1_array_lock array_lock(P.sw.ready);
    lfm3_acc16::host_pool::active_guard pool_guard(lfm3_acc16::prefill_pool());
    static stage_timer T;
    T.t0 = std::chrono::steady_clock::now();
    const int D = desc.D, DQ = desc.DQ, DK = desc.DK, nh = desc.num_heads, I = desc.intermediate_size;
    const lfm3_prefill_shape s = P.shape(n, ctx);
    P.setup(s);
    const int r0 = s.L_offset;                                   // first row of the new tokens
    auto rows = [&](buffer<bf16>& b, int width) { return u16p(b.data()) + (size_t)r0 * width; };

    // rows outside the new tokens are padding: zero them (a previous, longer pass may have left values there)
    auto zero_padding = [&](buffer<bf16>& b, int width) {
        std::memset(b.data(), 0, (size_t)r0 * width * sizeof(bf16));
        std::memset(b.data() + (size_t)(r0 + n) * width, 0, (size_t)(s.L_padded - r0 - n) * width * sizeof(bf16));
    };
    zero_padding(P.x, D);
    zero_padding(P.mixer_out, DQ);
    zero_padding(P.o, D);
    P.o.sync_to_device();
    std::fill(P.residual.begin(), P.residual.end(), 0);

    for (int t = 0; t < n; t++) {
        if (ids[t] < 0 || (uint32_t)ids[t] >= desc.vocab_size) throw std::runtime_error("lfm3_npu: token id out of range");
        std::memcpy(&P.residual[(size_t)(r0 + t) * D], u16p(embedding.w.data()) + (size_t)ids[t] * D, (size_t)D * sizeof(uint16_t));
    }
    uint16_t* res = &P.residual[(size_t)r0 * D];                 // residual rows of the new tokens

    // LFM3_VERIFY=1: compare every NPU gemm with the host matmul on the same input rows (first layers only)
    static const bool verify = std::getenv("LFM3_VERIFY") != nullptr;
    auto check = [&](const char* what, int li, const lfm3_cpu::qmat& W, const uint16_t* in, int ldin, const uint16_t* npu_out, int ldout) {
        if (!verify || li > 3) return;
        std::vector<uint16_t> ref((size_t)n * W.rows);
        matmul(ref.data(), W.rows, W, in, ldin, n);
        double dot = 0, na = 0, nb = 0;
        for (int t = 0; t < n; t++)
            for (int c = 0; c < W.rows; c++) {
                const double a = bf2f(ref[(size_t)t * W.rows + c]), b = bf2f(npu_out[(size_t)t * ldout + c]);
                dot += a * b; na += a * a; nb += b * b;
            }
        std::fprintf(stderr, "verify layer %2d %-10s cos=%.6f\n", li, what, dot / std::sqrt(na * nb + 1e-30));
    };

    std::vector<uint16_t> g((size_t)n * nh);
    const bool capture_taps = begin_dspark_taps(n);
    for (uint32_t li = 0; li < desc.num_hidden_layers; li++) {
        lfm3_layer_weights& w = layers[li];
        const bool attn = w.is_attn();

        // 1. dequantize this layer's weights while the host computes the operator norm
        T.tick("other");
        P.dequant_start(w.proj, attn);
        uint16_t* xr = rows(P.x, D);
        rms_norm_rows(xr, res, u16p(w.operator_norm.data()), n, D, desc.eps);
        P.x.sync_to_device();
        T.tick("norm1(host)");
        P.dequant_wait();
        T.tick("dequant_wait");

        // 2. the mixer
        if (attn) {
            P.q_proj(P.q, P.x, P.w_slot0);
            P.k_proj(P.k, P.x, P.w_slot0);
            P.v_proj(P.v, P.x, P.w_slot0);
            P.q.sync_from_device();
            P.k.sync_from_device();
            P.v.sync_from_device();
            T.tick("qkv_gemm");
            check("q_proj", li, w.q_proj, xr, D, rows(P.q, DQ), DQ);
            check("k_proj", li, w.k_proj, xr, D, rows(P.k, DK), DK);
            check("v_proj", li, w.v_proj, xr, D, rows(P.v, DK), DK);
            // gate = bf16(sigmoid(bf16(h . Wg))), from the same normed input
            matmul_dense(g.data(), nh, u16p(w.gate_proj.data()), nh, D, xr, D, n);
            for (auto& v : g) v = f2bf(sigmoidf(bf2f(v)));
            uint16_t* qr = rows(P.q, DQ);
            attn_norm_rope_cache(li, w, qr, rows(P.k, DK), rows(P.v, DK), n, s.L_begin);
            P.q.sync_to_device();                               // q and k were modified in place: flush the dirty lines now
            P.k.sync_to_device();
            T.tick("gate+rope(host)");
            const bool on_npu = w.kind == lfm3_block_kind::sliding_attention ? stage_attn_swa : stage_attn_full;
            uint16_t* mr = rows(P.mixer_out, DQ);
            if (on_npu) {
                kv_cache[li].sync_to_device();
                const int window = w.kind == lfm3_block_kind::sliding_attention ? (int)desc.sliding_window : 0;
                npu_app& app = P.attention_app(s, window);
                app(P.mixer_out, P.q, kv_cache[li]);
                P.mixer_out.sync_from_device();
                #pragma omp parallel for num_threads(host_threads()) schedule(static) if(n >= 16)
                for (int t = 0; t < n; t++)                         // per-head output gate
                    for (int hd = 0; hd < nh; hd++) {
                        const __m512 vgv = _mm512_set1_ps(bf2f(g[(size_t)t * nh + hd]));
                        uint16_t* p = &mr[(size_t)t * DQ + (size_t)hd * desc.DH];
                        for (int d = 0; d < (int)desc.DH; d += 16)
                            f32_to_bf16_16(p + d, _mm512_mul_ps(bf16_to_f32_16(p + d), vgv));
                    }
                if (verify && li <= 22) {   // the kernel's attention (after the gate) against the host attention on the same q / cache
                    std::vector<uint16_t> ref((size_t)n * DQ);
                    attn_host_core(li, w, qr, g.data(), ref.data(), n, s.L_begin);
                    double dot = 0, na = 0, nb = 0, worst = 0;
                    for (size_t i = 0; i < ref.size(); i++) {
                        const double a = bf2f(ref[i]), b = bf2f(mr[i]);
                        dot += a * b; na += a * a; nb += b * b; worst = std::max(worst, std::fabs(a - b));
                    }
                    std::fprintf(stderr, "verify layer %2d attn(%s) cos=%.6f maxabs=%.4f\n", li,
                                 window ? "swa " : "full", dot / std::sqrt(na * nb + 1e-30), worst);
                }
            } else {
                attn_host_core(li, w, qr, g.data(), mr, n, s.L_begin);
            }
            P.mixer_out.sync_to_device();
            T.tick("attention");
            P.o_proj(P.o, P.mixer_out, P.w_o);
        } else {
            P.conv_in_proj(P.bcx, P.x, P.w_slot0);
            P.bcx.sync_from_device();
            T.tick("conv_in_gemm");
            check("conv_in", li, w.conv_in, xr, D, rows(P.bcx, 3 * D), 3 * D);
            conv_core(li, w, rows(P.bcx, 3 * D), rows(P.mixer_out, DQ), n);
            P.mixer_out.sync_to_device();
            T.tick("conv(host)");
            P.o_proj(P.o, P.mixer_out, P.w_o);
        }
        P.o.sync_from_device();
        T.tick("o_gemm");
        check("out/o_proj", li, attn ? w.o_proj : w.conv_out, rows(P.mixer_out, DQ), DQ, rows(P.o, D), D);
        if (verify && li >= 1 && li <= 4) {   // which layer's weights did the kernel really use?
            for (int cand = 0; cand <= li; cand++) {
                const lfm3_cpu::qmat& W = layers[cand].is_attn() ? layers[cand].o_proj : layers[cand].conv_out;
                char name[32]; std::snprintf(name, sizeof name, "o_w[L%d]", cand);
                check(name, 0, W, rows(P.mixer_out, DQ), DQ, rows(P.o, D), D);
            }
        }
        // Fused post-norm + residual directly into host `res` (never writes to device-owned P.o).
        rms_norm_residual_rows(res, rows(P.o, D), u16p(w.post_operator_norm.data()), n, D, desc.eps);
        T.tick("post1+res(host)");

        // 3. FFN
        rms_norm_rows(xr, res, u16p(w.ffn_norm.data()), n, D, desc.eps);
        P.x.sync_to_device();
        P.w_up.sync_to_device();
        P.up_proj(P.up, P.x, P.w_up);
        P.up.sync_from_device();
        T.tick("up_gemm");
        check("up", li, w.w3, xr, D, rows(P.up, I), I);
        P.w_gate.sync_to_device();
        P.gate_proj(P.gate, P.x, P.w_gate);          // SiLU is applied in the kernel
        P.gate.sync_from_device();
        P.hid.sync_from_device();
        T.tick("gate_gemm");
        if (verify && li <= 3) {   // gate: SiLU(host gate matmul) against the kernel output
            std::vector<uint16_t> ref((size_t)n * I);
            matmul(ref.data(), I, w.w1, xr, D, n);
            double dot = 0, na = 0, nb = 0;
            for (int t = 0; t < n; t++) for (int c = 0; c < I; c++) {
                const double a = siluf(bf2f(ref[(size_t)t * I + c])), b = bf2f(rows(P.gate, I)[(size_t)t * I + c]);
                dot += a * b; na += a * a; nb += b * b;
            }
            std::fprintf(stderr, "verify layer %2d %-10s cos=%.6f\n", li, "gate+silu", dot / std::sqrt(na * nb + 1e-30));
        }
        {   // hid = bf16(gate * up) over the whole padded buffer, like the LFM2 engine
            const size_t cnt = (size_t)s.L_padded * I;
            mul_bf16_array(u16p(P.hid.data()), u16p(P.gate.data()), u16p(P.up.data()), cnt);
        }
        P.hid.sync_to_device();
        T.tick("gate*up(host)");
        P.w_down.sync_to_device();
        // these round trips look redundant, but dropping them corrupts what the gemm reads (carried over from the LFM2 engine)
        P.o.sync_from_device();
        P.o.sync_to_device();
        P.down_proj(P.o, P.hid, P.w_down);
        P.o.sync_from_device();
        T.tick("down_gemm");
        check("down", li, w.w2, rows(P.hid, I), I, rows(P.o, D), D);
        rms_norm_residual_rows(res, rows(P.o, D), u16p(w.post_ffn_norm.data()), n, D, desc.eps);
        if (capture_taps) {
            const int slot = dspark_tap_slot(li);
            if (slot >= 0) record_dspark_tap(slot, res, n);
        }
        dump_layer(li, res, n);
        T.tick("post2+res(host)");
    }
    this->ctx += n;
    if (capture_taps) spec->tap_length = ctx;
    note_context();
    if (!want_logits) { T.print(n); return buffer<bf16>(); }

    std::vector<uint16_t> last(D);
    rms_norm_vec(last.data(), &res[(size_t)(n - 1) * D], u16p(final_norm.data()), D, desc.eps);
    buffer<bf16> logits(desc.vocab_size);
    if (std::getenv("LFM3_NO_POOL_LMHEAD") == nullptr)
        lfm3_acc16::matmul_q4_pool(u16p(logits.data()), desc.vocab_size, lm_head, last.data(), D, 1);
    else
        matmul(u16p(logits.data()), desc.vocab_size, lm_head, last.data(), D, 1);
    T.tick("lm_head(host)");
    T.print(n);
    return logits;
}

/// Fast acc16 (SHARE_Q4_0) prefill pass: fused Q4_0 dequant + bfp16 matmul, fused q|k|v, compact act == 5 GLU.
buffer<bf16> lfm3_npu::Impl::prefill_npu_pass_acc16(const int* ids, int n, bool want_logits) {
    if (!weights_loaded) throw std::runtime_error("lfm3_npu: weights are not loaded");
    if ((uint32_t)(ctx + n) > MAX_L) throw std::runtime_error("lfm3_npu: context would exceed MAX_L (" + std::to_string(MAX_L) + ")");
    lfm3_prefill_ctx& P = *pctx;
    d1_array_lock array_lock(P.sw.ready);
    lfm3_acc16::host_pool::active_guard pool_guard(lfm3_acc16::prefill_pool());
    static stage_timer T;
    T.t0 = std::chrono::steady_clock::now();
    const int D = desc.D, DQ = desc.DQ, DK = desc.DK, DV = desc.DV, DH = desc.DH;
    const int nh = desc.num_heads, nkv = desc.num_kv_heads, K = desc.conv_kernel;
    const int QKV = DQ + DK + DV;
    const int nth = host_threads();
    const lfm3_prefill_shape s = P.shape(n, ctx);
    P.setup(s);
    const int r0 = s.L_offset;
    const size_t x_bfp_bytes = lfm3_acc16::x_bytes(s.L_padded, D);
    const size_t o_bytes = (size_t)s.L_padded * D * sizeof(bf16);
    const size_t qkv_bytes = (size_t)s.L_padded * QKV * sizeof(bf16);
    const size_t bcx_bytes = (size_t)s.L_padded * 3 * D * sizeof(bf16);
    const size_t q_bytes = (size_t)s.L_padded * DQ * sizeof(bf16);

    // Start cold_mm on NPU immediately so embedding lookup, RoPE table, and layer-0 norm+pack run 100% in parallel!
#if !defined(FLM_USE_HRX)
    const bool warm_sw = P.sw.ready && (std::getenv("LFM3_COLD_PER_ATTN") == nullptr);
    const bool started_cold = warm_sw && P.cold_mm_run;
    if (started_cold) P.cold_mm_run->start();
#endif

    const size_t RS = (size_t)D + 32;  // padded residual row stride (4160 B): zero 4 KB L1D aliasing!
    uint16_t* res = &P.residual[(size_t)r0 * RS];
    for (int t = 0; t < n; t++) {
        if (ids[t] < 0 || (uint32_t)ids[t] >= desc.vocab_size) {
#if !defined(FLM_USE_HRX)
            if (started_cold) P.cold_mm_run->wait();
#endif
            throw std::runtime_error("lfm3_npu: token id out of range");
        }
    }
    const uint16_t* emb_w = u16p(embedding.w.data());
    lfm3_acc16::prefill_pool().run(n, [&](int64_t t0, int64_t t1, int) {
        for (int64_t t = t0; t < t1; t++)
            std::memcpy(res + (size_t)t * RS, emb_w + (size_t)ids[t] * D, (size_t)D * sizeof(uint16_t));
    });
    // Zero padding rows of P.q (attn kernel reads all L_padded rows)
    if (r0 > 0) std::memset(P.q.data(), 0, (size_t)r0 * DQ * sizeof(bf16));
    if (r0 + n < s.L_padded) std::memset(P.q.data() + (size_t)(r0 + n) * DQ, 0, (size_t)(s.L_padded - r0 - n) * DQ * sizeof(bf16));

    // Precompute & cache RoPE cos/sin for (L_begin, n)
    const int half_dh = DH / 2;
    if (P.rope_key[0] != s.L_begin || P.rope_key[1] != n) {
        P.cos_full_tab.resize((size_t)n * half_dh);
        P.sin_full_tab.resize((size_t)n * half_dh);
        P.cos_swa_tab.resize((size_t)n * half_dh);
        P.sin_swa_tab.resize((size_t)n * half_dh);
        lfm3_acc16::prefill_pool().run(n, [&](int64_t t0, int64_t t1, int) {
            for (int64_t t = t0; t < t1; t++) {
                desc.rope_cos_sin(lfm3_block_kind::full_attention, s.L_begin + (int)t, &P.cos_full_tab[(size_t)t * half_dh], &P.sin_full_tab[(size_t)t * half_dh]);
                desc.rope_cos_sin(lfm3_block_kind::sliding_attention, s.L_begin + (int)t, &P.cos_swa_tab[(size_t)t * half_dh], &P.sin_swa_tab[(size_t)t * half_dh]);
            }
        });
        P.rope_key[0] = s.L_begin; P.rope_key[1] = n;
    }
    const std::vector<float>& cos_full = P.cos_full_tab;
    const std::vector<float>& sin_full = P.sin_full_tab;
    const std::vector<float>& cos_swa = P.cos_swa_tab;
    const std::vector<float>& sin_swa = P.sin_swa_tab;
    std::vector<uint16_t> g((size_t)n * nh);
    const bool capture_taps = begin_dspark_taps(n);
    lfm3_prefill_ctx::Acc16ShapeCache& AC = *P.a16_cur;
    const bool use_overlap = (AC.has_half || AC.has_q4) && (std::getenv("LFM3_NO_OVERLAP") == nullptr);
    const bool use_q4_pipe = use_overlap && AC.has_q4 && P.use_runlist && (std::getenv("LFM3_NO_Q4_PIPE") == nullptr);
    const bool use_pool_lm = (std::getenv("LFM3_NO_POOL_LMHEAD") == nullptr);
    lfm3_acc16::rms_norm_pack_x(P.x_bfp.data(), layers[0].is_attn() ? P.xr_host.data() : nullptr, res,
                                u16p(layers[0].operator_norm.data()), s.L_padded, r0, n, D, desc.eps, nth, RS);
    par_sync_to(P.x_bfp, x_bfp_bytes, nth);
#if !defined(FLM_USE_HRX)
    if (started_cold) P.cold_mm_run->wait();
#endif
    T.tick("norm1+pack(host)");
#if !defined(FLM_USE_HRX)
    lfm3_prefill_ctx::AttnShapeCache* ASC = nullptr;
    if (warm_sw) {
        const lfm3_prefill_ctx::AttnKey akey{s.L_begin_chunked, s.L_end_chunked, (int)MAX_L};
        auto it = P.attn_cache.find(akey);
        if (it == P.attn_cache.end()) {
            if (P.attn_cache.size() >= 4) P.attn_cache.clear();
            auto sc = std::make_unique<lfm3_prefill_ctx::AttnShapeCache>();
            sc->mha_full = P.acc16_mgr->create_app();
            sc->mha_swa = P.acc16_mgr->create_app();
            const uint32_t L_wanted = (uint32_t)(s.L_end_chunked - s.L_begin_chunked);
            lfm3_acc16::gen_switched_attn_gqa4_seq(sc->mha_full.seq(), (uint32_t)s.L_begin_chunked, L_wanted,
                                                   (int)MAX_L, (int)MAX_L, DH, nh, nkv);
            lfm3_acc16::gen_switched_attn_gqa4_seq(sc->mha_swa.seq(), (uint32_t)s.L_begin_chunked, L_wanted,
                                                   (int)MAX_L, (int)desc.sliding_window, DH, nh, nkv);
            sc->rls.resize(desc.num_hidden_layers);
            for (uint32_t li = 0; li < desc.num_hidden_layers; li++) {
                if (!layers[li].is_attn()) continue;
                const bool sliding = (layers[li].kind == lfm3_block_kind::sliding_attention);
                if (!(sliding ? stage_attn_swa : stage_attn_full)) continue;
                npu_app& app = sliding ? sc->mha_swa : sc->mha_full;
                auto rl = std::make_unique<xrt::runlist>(P.acc16_mgr->create_runlist());
                rl->add(P.sw.make_run("mm_then_attn"));
                rl->add(app.create_run(P.mixer_out, P.q, kv_cache[li]));
                rl->add(P.sw.make_run("attn_then_mm"));
                sc->rls[li] = std::move(rl);
            }
            it = P.attn_cache.emplace(akey, std::move(sc)).first;
        }
        ASC = it->second.get();
    }
#endif
    // Build & cache per-layer runs and FFN runlists once per L_padded (only for the active mode -> minimal BOs!)
    if (!AC.runs_built) {
        const uint32_t NL = desc.num_hidden_layers;
        const bool need_full = !AC.has_half && !AC.has_q4;
        if (P.use_runlist) {
            if (need_full) AC.ffn_rls_full.resize(NL);
            if (AC.has_half) {
                AC.ffn_rls_h1d0.resize(NL);
                if (P.use_glu_sw) AC.ug_h0_rls.resize(NL);
            }
            if (AC.has_q4) {
                AC.ffn_rls_qtail.resize(NL);
            }
        }
        if (AC.has_half) {
            AC.qkv_h0.resize(NL); AC.qkv_h1.resize(NL);
            AC.ci_h0.resize(NL);  AC.ci_h1.resize(NL);
            AC.o_h0.resize(NL);   AC.o_h1.resize(NL);
            AC.ug_h0.resize(NL);  AC.d_h1.resize(NL);
        }
        if (AC.has_q4) {
            for (int q = 0; q < 3; q++) {
                AC.qkv_qr[q].resize(NL);
                AC.ci_qr[q].resize(NL);
                AC.o_qr[q].resize(NL);
            }
            AC.ug_head_r.resize(NL);
            AC.d_tail_r.resize(NL);
        }
        const bool full_ug = (std::getenv("LFM3_FULL_UG") != nullptr);
        for (uint32_t li = 0; li < NL; li++) {
            if (P.use_runlist) {
                if (need_full) {
                    flm_rt::runlist rfull = P.acc16_mgr->create_runlist();
#if !defined(FLM_USE_HRX)
                    if (P.use_glu_sw) rfull.add(P.sw.make_run("mm_then_mm_glu"));
#endif
                    rfull.add(AC.up_gate.create_run(P.hid_bfp, P.x_bfp, layers[li].proj));
#if !defined(FLM_USE_HRX)
                    if (P.use_glu_sw) rfull.add(P.sw.make_run("mm_glu_then_mm"));
#endif
                    rfull.add(AC.down.create_run(P.o, P.hid_bfp, layers[li].proj));
                    AC.ffn_rls_full[li] = std::move(rfull);
                }
                if (AC.has_half) {
                    if (full_ug) {
                        flm_rt::runlist rh = P.acc16_mgr->create_runlist();
#if !defined(FLM_USE_HRX)
                        if (P.use_glu_sw) rh.add(P.sw.make_run("mm_then_mm_glu"));
#endif
                        rh.add(AC.up_gate.create_run(P.hid_bfp, P.x_bfp, layers[li].proj));
#if !defined(FLM_USE_HRX)
                        if (P.use_glu_sw) rh.add(P.sw.make_run("mm_glu_then_mm"));
#endif
                        rh.add(AC.down_h[0].create_run(P.o, P.hid_bfp, layers[li].proj));
                        AC.ffn_rls_h1d0[li] = std::move(rh);
                    } else {
#if !defined(FLM_USE_HRX)
                        if (P.use_glu_sw) {
                            flm_rt::runlist rug0 = P.acc16_mgr->create_runlist();
                            rug0.add(P.sw.make_run("mm_then_mm_glu"));
                            rug0.add(AC.up_gate_h[0].create_run(P.hid_bfp, P.x_bfp, layers[li].proj));
                            AC.ug_h0_rls[li] = std::move(rug0);
                        }
#endif
                        flm_rt::runlist rh = P.acc16_mgr->create_runlist();
                        rh.add(AC.up_gate_h[1].create_run(P.hid_bfp, P.x_bfp, layers[li].proj));
#if !defined(FLM_USE_HRX)
                        if (P.use_glu_sw) rh.add(P.sw.make_run("mm_glu_then_mm"));
#endif
                        rh.add(AC.down_h[0].create_run(P.o, P.hid_bfp, layers[li].proj));
                        AC.ffn_rls_h1d0[li] = std::move(rh);
                    }
                }
                if (AC.has_q4) {
                    // mm_then_mm_glu is fused into ug_head and mm_glu_then_mm into d_head -> 2-run runlist, zero switch runs!
                    flm_rt::runlist rq = P.acc16_mgr->create_runlist();
                    rq.add(AC.ug_tail.create_run(P.hid_bfp, P.x_bfp, layers[li].proj));
                    rq.add(AC.d_head.create_run(P.o, P.hid_bfp, layers[li].proj));
                    AC.ffn_rls_qtail[li] = std::move(rq);
                }
            }
            if (AC.has_half) {
                if (layers[li].is_attn()) {
                    AC.qkv_h0[li] = AC.qkv_h[0].create_run(P.qkv, P.x_bfp, layers[li].proj);
                    AC.qkv_h1[li] = AC.qkv_h[1].create_run(P.qkv, P.x_bfp, layers[li].proj);
                } else {
                    AC.ci_h0[li] = AC.conv_in_h[0].create_run(P.bcx, P.x_bfp, layers[li].proj);
                    AC.ci_h1[li] = AC.conv_in_h[1].create_run(P.bcx, P.x_bfp, layers[li].proj);
                }
                AC.o_h0[li] = AC.o_h[0].create_run(P.o, P.x_bfp, layers[li].proj);
                AC.o_h1[li] = AC.o_h[1].create_run(P.o, P.x_bfp, layers[li].proj);
                AC.ug_h0[li] = AC.up_gate_h[0].create_run(P.hid_bfp, P.x_bfp, layers[li].proj);
                AC.d_h1[li] = AC.down_h[1].create_run(P.o, P.hid_bfp, layers[li].proj);
            }
            if (AC.has_q4) {
                if (layers[li].is_attn()) {
                    for (int q = 0; q < 3; q++) AC.qkv_qr[q][li] = AC.qkv_q[q].create_run(P.qkv, P.x_bfp, layers[li].proj);
                    for (int q = 0; q < 3; q++) AC.o_qr[q][li] = AC.o_q[q].create_run(P.o, P.x_bfp, layers[li].proj);
                } else {
                    for (int h = 0; h < 2; h++) AC.ci_qr[h][li] = AC.conv_in_q[h].create_run(P.bcx, P.x_bfp, layers[li].proj);
                    for (int q = 0; q < 3; q++) AC.o_qr[q][li] = AC.o_conv_q[q].create_run(P.o, P.x_bfp, layers[li].proj);
                }
                AC.ug_head_r[li] = AC.ug_head.create_run(P.hid_bfp, P.x_bfp, layers[li].proj);
                AC.d_tail_r[li] = AC.d_tail.create_run(P.o, P.hid_bfp, layers[li].proj);
            }
        }
        AC.runs_built = true;
    }
    T.tick("other");

    if (use_overlap) {
        const int HM = s.L_padded / 2;
        const size_t x_hbytes = lfm3_acc16::x_bytes(HM, D);
        const size_t o_hbytes = (size_t)HM * D * sizeof(bf16);
        const size_t bcx_hbytes = (size_t)HM * 3 * D * sizeof(bf16);
        const size_t qkv_hbytes = (size_t)HM * QKV * sizeof(bf16);
        const size_t q_hbytes = (size_t)HM * DQ * sizeof(bf16);
        const uint32_t ML = this->MAX_L;
        const int H = K - 1;

        auto do_conv_range = [&](uint32_t li, int row_s, int row_e, bool update_hist, bool sync_in_pool = false) {
            const lfm3_layer_weights& w = layers[li];
            const uint16_t* bcx_rows = u16p(P.bcx.data()) + (size_t)r0 * 3 * D;
            buffer<bf16>& hist = conv_hist[conv_index[li]];
            const uint16_t* hist_p = u16p(hist.data());
            const uint16_t* taps_kd = w.conv_taps_kd.data();
            const int g_s = row_s / 8, g_e = row_e / 8;
            const size_t grp_bytes = (size_t)(D / 8) * lfm3_acc16::TILE_BYTES;
            const int pairs = (g_e - g_s) / 2;
            const bool pair_mode = sync_in_pool && (pairs > 0) && ((g_e - g_s) % 2 == 0) && (D == 2048);
            // Register-ring single-pass conv+pack with optional in-thread exact 4 KB page-aligned BO syncs!
            lfm3_acc16::prefill_pool().run(pair_mode ? pairs : (g_e - g_s), [&](int64_t a, int64_t b, int) {
                const int g_lo = g_s + (pair_mode ? (int)(a * 2) : (int)a);
                const int g_hi = g_s + (pair_mode ? (int)(b * 2) : (int)b);
                if (pair_mode) {
                    // Sync this thread's bcx rows plus 1 group of halo above (if inside this chunk)
                    const int sync_g_lo = std::max(g_s, g_lo - 1);
                    P.bcx.sync_range_from_device_exact((size_t)sync_g_lo * 8 * 3 * D * sizeof(bf16),
                                                       (size_t)(g_hi - sync_g_lo) * 8 * 3 * D * sizeof(bf16));
                }
                auto do_partial_group = [&](int grp) {
                    uint8_t* gd = P.x_bfp.data() + (size_t)grp * grp_bytes;
                    const int row_base = grp * 8;
                    if (row_base + 8 <= r0 || row_base >= r0 + n) { std::memset(gd, 0, grp_bytes); return; }
                    for (int r = 0; r < 8; r++) {
                        const int row = row_base + r;
                        uint8_t* dst_r = gd + (size_t)r * 9;
                        if (row < r0 || row >= r0 + n) {
                            for (int kt = 0; kt < D / 8; kt++, dst_r += lfm3_acc16::TILE_BYTES) std::memset(dst_r, 0, 9);
                            continue;
                        }
                        const int t = row - r0;
                        const uint16_t* c_row = bcx_rows + (size_t)t * 3 * D + D;
                        for (int d = 0; d < D; d += 16, dst_r += 2 * lfm3_acc16::TILE_BYTES) {
                            __m512 acc = _mm512_setzero_ps();
                            for (int k = 0; k < K; k++) {
                                const int idx = t + k - H;
                                __m512 bxv;
                                if (idx < 0) bxv = bf16_to_f32_16(hist_p + (size_t)(idx + H) * D + d);
                                else {
                                    const uint16_t* br = bcx_rows + (size_t)idx * 3 * D + d;
                                    bxv = round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(br), bf16_to_f32_16(br + 2 * D)));
                                }
                                acc = _mm512_fmadd_ps(bf16_to_f32_16(taps_kd + (size_t)k * D + d), bxv, acc);
                            }
                            __m512 yv = round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(c_row + d), round_bf16_f32_16(acc)));
                            lfm3_acc16::pack16_f32(yv, dst_r, dst_r + lfm3_acc16::TILE_BYTES);
                        }
                    }
                };
                const int full_g_lo = (K == 7) ? std::max(g_lo, (r0 + 7) / 8) : g_hi;
                const int full_g_hi = (K == 7) ? std::min(g_hi, (r0 + n) / 8) : g_lo;
                if (full_g_lo < full_g_hi) {
                    for (int grp = g_lo; grp < full_g_lo; grp++) do_partial_group(grp);
                    // Row-major sequential B*x + 7-tap conv1d in 256-col L1D tiles (avoids 12 KB 4K-aliasing!).
                    // Ring holds 7 rows x 256 fp32 = 7 KB in L1D; each row streams 512 B sequentially from B, C, x.
                    constexpr int DB = 256;
                    alignas(64) float ring[8][DB];
                    alignas(64) float ybuf[8][DB];
                    alignas(64) float wf[7][DB];
                    const int g_cnt = full_g_hi - full_g_lo;
                    const int t_start = full_g_lo * 8 - r0;
                    for (int db = 0; db < D; db += DB) {
                        // Pre-convert the 7 tap weights for this 256-col tile once per thread
                        for (int tw = 0; tw < 7; tw++) {
                            const uint16_t* tp = taps_kd + (size_t)tw * D + db;
                            for (int k = 0; k < DB; k += 16) _mm512_store_ps(wf[tw] + k, bf16_to_f32_16(tp + k));
                        }
                        // Load 6 halo rows of B*x into ring[0..5]
                        for (int h = 0; h < 6; h++) {
                            const int idx = t_start - 6 + h;
                            float* dst = ring[h];
                            if (idx < 0) {
                                const uint16_t* hp = hist_p + (size_t)(idx + H) * D + db;
                                for (int k = 0; k < DB; k += 16) _mm512_store_ps(dst + k, bf16_to_f32_16(hp + k));
                            } else {
                                const uint16_t* br = bcx_rows + (size_t)idx * 3 * D + db;
                                for (int k = 0; k < DB; k += 16)
                                    _mm512_store_ps(dst + k, round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(br + k), bf16_to_f32_16(br + 2 * D + k))));
                            }
                        }
                        int rhead = 6;
                        const size_t tile_off = (size_t)(db / 8) * lfm3_acc16::TILE_BYTES;
                        for (int gi = 0; gi < g_cnt; gi++) {
                            const int tg = t_start + gi * 8;
                            for (int r = 0; r < 8; r++) {
                                const uint16_t* br = bcx_rows + (size_t)(tg + r) * 3 * D + db;
                                float* cur = ring[rhead & 7];
                                const float* p0 = ring[(rhead - 6) & 7];
                                const float* p1 = ring[(rhead - 5) & 7];
                                const float* p2 = ring[(rhead - 4) & 7];
                                const float* p3 = ring[(rhead - 3) & 7];
                                const float* p4 = ring[(rhead - 2) & 7];
                                const float* p5 = ring[(rhead - 1) & 7];
                                float* yo = ybuf[r];
                                for (int k = 0; k < DB; k += 16) {
                                    const __m512 s6 = round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(br + k), bf16_to_f32_16(br + 2 * D + k)));
                                    _mm512_store_ps(cur + k, s6);
                                    __m512 acc = _mm512_mul_ps(_mm512_load_ps(wf[0] + k), _mm512_load_ps(p0 + k));
                                    acc = _mm512_fmadd_ps(_mm512_load_ps(wf[1] + k), _mm512_load_ps(p1 + k), acc);
                                    acc = _mm512_fmadd_ps(_mm512_load_ps(wf[2] + k), _mm512_load_ps(p2 + k), acc);
                                    acc = _mm512_fmadd_ps(_mm512_load_ps(wf[3] + k), _mm512_load_ps(p3 + k), acc);
                                    acc = _mm512_fmadd_ps(_mm512_load_ps(wf[4] + k), _mm512_load_ps(p4 + k), acc);
                                    acc = _mm512_fmadd_ps(_mm512_load_ps(wf[5] + k), _mm512_load_ps(p5 + k), acc);
                                    acc = _mm512_fmadd_ps(_mm512_load_ps(wf[6] + k), s6, acc);
                                    _mm512_store_ps(yo + k, round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(br + D + k), round_bf16_f32_16(acc))));
                                }
                                rhead++;
                            }
                            uint8_t* gd_blk = P.x_bfp.data() + (size_t)(full_g_lo + gi) * grp_bytes + tile_off;
                            for (int k = 0; k < DB; k += 16) {
                                uint8_t* tile0 = gd_blk + (size_t)(k / 8) * lfm3_acc16::TILE_BYTES;
                                for (int r = 0; r < 8; r++) {
                                    uint8_t* d0 = tile0 + (size_t)r * 9;
                                    lfm3_acc16::pack16_f32(_mm512_load_ps(ybuf[r] + k), d0, d0 + lfm3_acc16::TILE_BYTES);
                                }
                            }
                        }
                    }
                    for (int grp = full_g_hi; grp < g_hi; grp++) do_partial_group(grp);
                } else {
                    for (int grp = g_lo; grp < g_hi; grp++) do_partial_group(grp);
                }
                if (pair_mode) {
                    P.x_bfp.sync_range_to_device_exact((size_t)g_lo * grp_bytes, (size_t)(g_hi - g_lo) * grp_bytes);
                }
            }, !pair_mode, 2);
            if (pair_mode) std::atomic_thread_fence(std::memory_order_seq_cst);
            // Update conv history (only last H = 6 rows of B*x, 24 KB) after the last chunk
            if (update_hist) {
                uint16_t* hp = u16p(hist.data());
                if (n >= H) {
                    for (int j = 0; j < H; j++) {
                        const uint16_t* br = bcx_rows + (size_t)(n - H + j) * 3 * D;
                        uint16_t* dst = hp + (size_t)j * D;
                        for (int d = 0; d < D; d += 16)
                            f32_to_bf16_16(dst + d, _mm512_mul_ps(bf16_to_f32_16(br + d), bf16_to_f32_16(br + 2 * D + d)));
                    }
                } else {
                    std::memmove(hp, hp + (size_t)n * D, (size_t)(H - n) * D * sizeof(uint16_t));
                    for (int j = 0; j < n; j++) {
                        const uint16_t* br = bcx_rows + (size_t)j * 3 * D;
                        uint16_t* dst = hp + (size_t)(H - n + j) * D;
                        for (int d = 0; d < D; d += 16)
                            f32_to_bf16_16(dst + d, _mm512_mul_ps(bf16_to_f32_16(br + d), bf16_to_f32_16(br + 2 * D + d)));
                    }
                }
            }
            if (!pair_mode) par_sync_range(P.x_bfp, lfm3_acc16::x_bytes(row_s, D), lfm3_acc16::x_bytes(row_e - row_s, D), true, nth);
        };
        auto do_conv_half = [&](uint32_t li, int h) { do_conv_range(li, h * HM, (h + 1) * HM, h == 1); };

        auto do_rope_kv_range = [&](uint32_t li, int row_s, int row_e, bool sync_in_pool = false) {
            const lfm3_layer_weights& w = layers[li];
            const bool sliding = (w.kind == lfm3_block_kind::sliding_attention);
            const bool partial_half = !sliding && (n > 0) && (cos_full[32] == 1.0f && sin_full[32] == 0.0f && cos_full[63] == 1.0f && sin_full[63] == 0.0f);
            const float* cos_tab = sliding ? cos_swa.data() : cos_full.data();
            const float* sin_tab = sliding ? sin_swa.data() : sin_full.data();
            const int t_s = std::max(0, row_s - r0), t_e = std::min(n, row_e - r0);
            if (t_s < t_e) {
                const uint16_t* qkv_rows = u16p(P.qkv.data()) + (size_t)r0 * QKV;
                uint16_t* q_dst = u16p(P.q.data()) + (size_t)r0 * DQ;
                uint16_t* kv = u16p(kv_cache[li].data());
                const int g_s = row_s / 8, g_e = row_e / 8;
                const bool pair_mode = sync_in_pool && ((g_e - g_s) % 2 == 0) && (DQ == 2048);
                if (pair_mode) {
                    lfm3_acc16::prefill_pool().run((g_e - g_s) / 2, [&](int64_t a, int64_t b, int) {
                        const int r_lo = (g_s + (int)(a * 2)) * 8;
                        const int r_hi = (g_s + (int)(b * 2)) * 8;
                        P.qkv.sync_range_from_device_exact((size_t)r_lo * QKV * sizeof(bf16), (size_t)(r_hi - r_lo) * QKV * sizeof(bf16));
                        const int lt_s = std::max(0, r_lo - r0), lt_e = std::min(n, r_hi - r0);
                        for (int t = lt_s; t < lt_e; t++) {
                            const uint16_t* src_row = qkv_rows + (size_t)t * QKV;
                            const float* cs = cos_tab + (size_t)t * half_dh;
                            const float* sn = sin_tab + (size_t)t * half_dh;
                            uint16_t* q_row = q_dst + (size_t)t * DQ;
                            if (partial_half) {
                                for (int hd = 0; hd < nh; hd++)
                                    lfm3_acc16::rms_norm_rope_128<true>(q_row + (size_t)hd * DH, src_row + (size_t)hd * DH, u16p(w.q_norm.data()), cs, sn, desc.eps);
                                const uint16_t* k_src = src_row + DQ;
                                const uint16_t* v_src = k_src + DK;
                                for (int kh = 0; kh < nkv; kh++) {
                                    lfm3_acc16::rms_norm_rope_128<true>(kv + desc.kv_index(false, kh, s.L_begin + t, 0, ML), k_src + (size_t)kh * DH, u16p(w.k_norm.data()), cs, sn, desc.eps);
                                    std::memcpy(kv + desc.kv_index(true, kh, s.L_begin + t, 0, ML), v_src + (size_t)kh * DH, (size_t)DH * sizeof(uint16_t));
                                }
                            } else {
                                for (int hd = 0; hd < nh; hd++)
                                    lfm3_acc16::rms_norm_rope_128<false>(q_row + (size_t)hd * DH, src_row + (size_t)hd * DH, u16p(w.q_norm.data()), cs, sn, desc.eps);
                                const uint16_t* k_src = src_row + DQ;
                                const uint16_t* v_src = k_src + DK;
                                for (int kh = 0; kh < nkv; kh++) {
                                    lfm3_acc16::rms_norm_rope_128<false>(kv + desc.kv_index(false, kh, s.L_begin + t, 0, ML), k_src + (size_t)kh * DH, u16p(w.k_norm.data()), cs, sn, desc.eps);
                                    std::memcpy(kv + desc.kv_index(true, kh, s.L_begin + t, 0, ML), v_src + (size_t)kh * DH, (size_t)DH * sizeof(uint16_t));
                                }
                            }
                        }
                        P.q.sync_range_to_device_exact((size_t)r_lo * DQ * sizeof(bf16), (size_t)(r_hi - r_lo) * DQ * sizeof(bf16));
                    });
                } else {
                    lfm3_acc16::prefill_pool().run(t_e - t_s, [&](int64_t a, int64_t b, int) {
                        for (int64_t ti = a; ti < b; ti++) {
                            const int t = t_s + (int)ti;
                            const uint16_t* src_row = qkv_rows + (size_t)t * QKV;
                            const float* cs = cos_tab + (size_t)t * half_dh;
                            const float* sn = sin_tab + (size_t)t * half_dh;
                            uint16_t* q_row = q_dst + (size_t)t * DQ;
                            const uint16_t* k_src = src_row + DQ;
                            const uint16_t* v_src = k_src + DK;
                            if (partial_half) {
                                for (int hd = 0; hd < nh; hd++)
                                    lfm3_acc16::rms_norm_rope_128<true>(q_row + (size_t)hd * DH, src_row + (size_t)hd * DH, u16p(w.q_norm.data()), cs, sn, desc.eps);
                                for (int kh = 0; kh < nkv; kh++) {
                                    lfm3_acc16::rms_norm_rope_128<true>(kv + desc.kv_index(false, kh, s.L_begin + t, 0, ML), k_src + (size_t)kh * DH, u16p(w.k_norm.data()), cs, sn, desc.eps);
                                    std::memcpy(kv + desc.kv_index(true, kh, s.L_begin + t, 0, ML), v_src + (size_t)kh * DH, (size_t)DH * sizeof(uint16_t));
                                }
                            } else {
                                for (int hd = 0; hd < nh; hd++)
                                    lfm3_acc16::rms_norm_rope_128<false>(q_row + (size_t)hd * DH, src_row + (size_t)hd * DH, u16p(w.q_norm.data()), cs, sn, desc.eps);
                                for (int kh = 0; kh < nkv; kh++) {
                                    lfm3_acc16::rms_norm_rope_128<false>(kv + desc.kv_index(false, kh, s.L_begin + t, 0, ML), k_src + (size_t)kh * DH, u16p(w.k_norm.data()), cs, sn, desc.eps);
                                    std::memcpy(kv + desc.kv_index(true, kh, s.L_begin + t, 0, ML), v_src + (size_t)kh * DH, (size_t)DH * sizeof(uint16_t));
                                }
                            }
                        }
                    }, true, 16);
                }
                const size_t band_row_bytes = (size_t)(DK / 2) * sizeof(bf16);
                const size_t span = (size_t)(t_e - t_s) * band_row_bytes;
                lfm3_acc16::prefill_pool().run(4, [&](int64_t b0, int64_t b1, int) {
                    for (int64_t b = b0; b < b1; b++) {
                        const uint32_t band = (uint32_t)(b & 1);
                        const size_t off = ((b < 2 ? desc.k_band_off(band, ML) : desc.v_band_off(band, ML)) +
                                            (size_t)(s.L_begin + t_s) * (DK / 2)) * sizeof(bf16);
                        kv_cache[li].sync_range_to_device_exact(off, span);
                    }
                });
                std::atomic_thread_fence(std::memory_order_seq_cst);
                if (!pair_mode) par_sync_range(P.q, (size_t)row_s * DQ * sizeof(bf16), (size_t)(row_e - row_s) * DQ * sizeof(bf16), true, nth);
            } else {
                par_sync_range(P.q, (size_t)row_s * DQ * sizeof(bf16), (size_t)(row_e - row_s) * DQ * sizeof(bf16), true, nth);
            }
        };
        auto do_rope_kv_half = [&](uint32_t li, int h) { do_rope_kv_range(li, h * HM, (h + 1) * HM); };

        auto do_gate_proj_all = [&](uint32_t li) {
            const float* gw = layers[li].gate_proj_f32.data();
            const uint16_t* xrh = P.xr_host.data();
            lfm3_acc16::prefill_pool().run(n, [&](int64_t t0, int64_t t1, int) {
                for (int64_t t = t0; t < t1; t++) {
                    const uint16_t* xr = xrh + (size_t)t * D;
                    uint16_t* gr = g.data() + (size_t)t * nh;
                    for (int hd = 0; hd < nh; hd++) {
                        const float* wrow = gw + (size_t)hd * D;
                        __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
                        for (int d = 0; d < D; d += 32) {
                            s0 = _mm512_fmadd_ps(bf16_to_f32_16(xr + d), _mm512_loadu_ps(wrow + d), s0);
                            s1 = _mm512_fmadd_ps(bf16_to_f32_16(xr + d + 16), _mm512_loadu_ps(wrow + d + 16), s1);
                        }
                        gr[hd] = f2bf(sigmoidf(bf2f(f2bf(_mm512_reduce_add_ps(_mm512_add_ps(s0, s1))))));
                    }
                }
            }, true, 32);
        };

        auto do_attn_gate_range = [&](int row_s, int row_e) {
            const int g_s = row_s / 8, g_e = row_e / 8;
            const size_t grp_bytes = (size_t)(DQ / 8) * lfm3_acc16::TILE_BYTES;
            const uint16_t* mixer_full = u16p(P.mixer_out.data());
            par_sync_range(P.mixer_out, (size_t)row_s * DQ * sizeof(bf16), (size_t)(row_e - row_s) * DQ * sizeof(bf16), false, nth);
            lfm3_acc16::prefill_pool().run(g_e - g_s, [&](int64_t a, int64_t b, int) {
                for (int grp = g_s + (int)a; grp < g_s + (int)b; grp++) {
                    uint8_t* gd = P.x_bfp.data() + (size_t)grp * grp_bytes;
                    const int row_base = grp * 8;
                    if (row_base + 8 <= r0 || row_base >= r0 + n) { std::memset(gd, 0, grp_bytes); continue; }
                    const bool full_valid = (row_base >= r0) && (row_base + 8 <= r0 + n);
                    if (full_valid) {
                        // Row-major sequential read into 4 KB L1D buffer hbuf[8][128] eliminates 4 KB L1D set aliasing on mixer_full!
                        alignas(64) float hbuf[8][128];
                        const int t0 = row_base - r0;
                        for (int hd = 0; hd < nh; hd++) {
                            for (int r = 0; r < 8; r++) {
                                const uint16_t* mp = mixer_full + (size_t)(row_base + r) * DQ + (size_t)hd * DH;
                                const __m512 gv = _mm512_set1_ps(bf2f(g[(size_t)(t0 + r) * nh + hd]));
                                float* hb = hbuf[r];
                                for (int d = 0; d < DH; d += 16)
                                    _mm512_store_ps(hb + d, round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(mp + d), gv)));
                            }
                            for (int d = 0; d < DH; d += 16) {
                                uint8_t* tile0 = gd + (size_t)((hd * DH + d) / 8) * lfm3_acc16::TILE_BYTES;
                                for (int r = 0; r < 8; r++) {
                                    uint8_t* d0 = tile0 + (size_t)r * 9;
                                    lfm3_acc16::pack16_f32(_mm512_load_ps(hbuf[r] + d), d0, d0 + lfm3_acc16::TILE_BYTES);
                                }
                            }
                        }
                    } else {
                        for (int hd = 0; hd < nh; hd++) {
                            float gv[8];
                            const uint16_t* mp[8];
                            for (int r = 0; r < 8; r++) {
                                const int row = row_base + r;
                                if (row < r0 || row >= r0 + n) { mp[r] = nullptr; gv[r] = 0.0f; }
                                else {
                                    const int t = row - r0;
                                    mp[r] = mixer_full + (size_t)row * DQ + (size_t)hd * DH;
                                    gv[r] = bf2f(g[(size_t)t * nh + hd]);
                                }
                            }
                            for (int d = 0; d < DH; d += 16) {
                                uint8_t* tile0 = gd + (size_t)((hd * DH + d) / 8) * lfm3_acc16::TILE_BYTES;
                                for (int r = 0; r < 8; r++) {
                                    uint8_t* d0 = tile0 + (size_t)r * 9;
                                    if (!mp[r]) { std::memset(d0, 0, 9); std::memset(d0 + lfm3_acc16::TILE_BYTES, 0, 9); }
                                    else {
                                        __m512 v = round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(mp[r] + d), _mm512_set1_ps(gv[r])));
                                        lfm3_acc16::pack16_f32(v, d0, d0 + lfm3_acc16::TILE_BYTES);
                                    }
                                }
                            }
                        }
                    }
                }
            }, true, 2);
            par_sync_range(P.x_bfp, lfm3_acc16::x_bytes(row_s, D), lfm3_acc16::x_bytes(row_e - row_s, D), true, nth);
        };
        auto do_attn_gate_half = [&](int h) { do_attn_gate_range(h * HM, (h + 1) * HM); };

        // Exact last-layer skip (FLM_PERF_GUIDE 3.2): layer L-1 (conv) has no KV cache and is not a DSpark tap layer;
        // only its last K=7 tokens affect conv_hist and only token n-1 affects logits.
        const uint32_t last_li = desc.num_hidden_layers - 1;
        const bool skip_last_npu = (std::getenv("LFM3_NO_LAST_LAYER_SKIP") == nullptr) &&
                                   (std::getenv("LFM3_DUMP_DIR") == nullptr) &&
                                   !layers[last_li].is_attn() &&
                                   (dspark_tap_slot((int)last_li) < 0) &&
                                   (n >= K);
        const uint32_t npu_layers = skip_last_npu ? last_li : desc.num_hidden_layers;

        if (use_q4_pipe) {
            // Streamlined hybrid pipeline (L_padded == 2048): ~170 runs instead of 276 (saves ~3.5 ms launch floor + 81 BOs).
            // conv_in: 2x1024; qkv: 1024+512+512; o_proj: 512+1536; up|gate: 512+1536; down: 1024+1024.
            constexpr int QM = 512, TM = 1536;
            const size_t qkv_qbytes = (size_t)QM * QKV * sizeof(bf16);

            // Queue layer 0 mixer runs immediately into HW FIFO
            if (layers[0].is_attn()) {
                for (int q = 0; q < 3; q++) AC.qkv_qr[q][0].start();
            } else {
                AC.ci_qr[0][0].start();
                AC.ci_qr[1][0].start();
            }

            for (uint32_t li = 0; li < npu_layers; li++) {
                lfm3_layer_weights& w = layers[li];
                const bool attn = w.is_attn();

                if (attn) {
                    // qkv_qr: [0]=0..1023, [1]=1024..1535, [2]=1536..2047 (4-thread par_sync_range -> zero 12-way BO mutex contention!)
                    flm::npu::wait_for_completion(AC.qkv_qr[0][li], "qkv_h0");
                    par_sync_range(P.qkv, 0, qkv_hbytes, false, nth);
                    do_rope_kv_range(li, 0, HM, false);
                    flm::npu::wait_for_completion(AC.qkv_qr[1][li], "qkv_q2");
                    par_sync_range(P.qkv, qkv_hbytes, qkv_qbytes, false, nth);
                    do_rope_kv_range(li, HM, TM, false);
                    flm::npu::wait_for_completion(AC.qkv_qr[2][li], "qkv_q3");
                    par_sync_range(P.qkv, qkv_hbytes + qkv_qbytes, qkv_qbytes, false, nth);
                    do_rope_kv_range(li, TM, s.L_padded, false);
                    T.tick("qkv+rope_pipe");

                    const bool sliding = (w.kind == lfm3_block_kind::sliding_attention);
                    const bool on_npu = sliding ? stage_attn_swa : stage_attn_full;
                    if (on_npu) {
#if !defined(FLM_USE_HRX)
                        if (warm_sw && ASC && ASC->rls[li]) {
                            ASC->rls[li]->execute();
                            do_gate_proj_all(li);
                            flm::npu::wait_for_completion(*ASC->rls[li], "attn_warm_sw");
                        } else if (P.sw.ready) {
                            npu_app& app = P.attention_app(s, sliding ? (int)desc.sliding_window : 0);
                            std::vector<d1_launch::hop> hops;
                            hops.push_back({"mm_then_attn", {app.create_run(P.mixer_out, P.q, kv_cache[li])}});
                            auto rl = P.sw.submit(P.acc16_mgr, hops, "attn_then_mm");
                            do_gate_proj_all(li);
                            flm::npu::wait_for_completion(rl, "attn_sw");
                        } else
#endif
                        {
                            npu_app& app = P.attention_app(s, sliding ? (int)desc.sliding_window : 0);
                            auto ar = app.create_run(P.mixer_out, P.q, kv_cache[li]);
                            ar.start();
                            do_gate_proj_all(li);
                            flm::npu::wait_for_completion(ar, "attn_nosw");
                        }
                        T.tick("attn_npu");
                        // Attn o_qr = [512, 512, 1024]: tighter overlap with do_attn_gate!
                        do_attn_gate_range(0, QM);
                        AC.o_qr[0][li].start();
                        do_attn_gate_range(QM, HM);
                        AC.o_qr[1][li].start();
                        do_attn_gate_range(HM, s.L_padded);
                        AC.o_qr[2][li].start();
                        T.tick("attn_gate_pipe");
                    } else {
                        do_gate_proj_all(li);
                        attn_host_core(li, w, u16p(P.q.data()) + (size_t)r0 * DQ, g.data(), u16p(P.mixer_out.data()) + (size_t)r0 * DQ, n, s.L_begin);
                        lfm3_acc16::pack_x_bf16(P.x_bfp.data(), u16p(P.mixer_out.data()), s.L_padded, r0, n, DQ, nth);
                        par_sync_to(P.x_bfp, x_bfp_bytes, nth);
                        for (int q = 0; q < 3; q++) AC.o_qr[q][li].start();
                        T.tick("attn_npu");
                    }
                } else {
                    // Conv ci_qr = [1024, 1024] (rn_outer=true!), o_qr = [1024, 512, 512] -> overlaps conv(1536..2047) with o_qr[1]!
                    const size_t bcx_qbytes = (size_t)QM * 3 * D * sizeof(bf16);
                    flm::npu::wait_for_completion(AC.ci_qr[0][li], "conv_in_h0");
                    par_sync_range(P.bcx, 0, bcx_hbytes, false, nth);
                    do_conv_range(li, 0, HM, false, false);
                    AC.o_qr[0][li].start();
                    flm::npu::wait_for_completion(AC.ci_qr[1][li], "conv_in_h1");
                    par_sync_range(P.bcx, bcx_hbytes, bcx_qbytes, false, nth);
                    do_conv_range(li, HM, TM, false, false);
                    AC.o_qr[1][li].start();
                    par_sync_range(P.bcx, bcx_hbytes + bcx_qbytes, bcx_qbytes, false, nth);
                    do_conv_range(li, TM, s.L_padded, true, false);
                    AC.o_qr[2][li].start();
                    T.tick("conv_pipe");
                }

                // Exact FFN skip on penultimate layer (layer 22) for base lfm3:1.7b (!capture_taps):
                // KV cache is already written by attn_npu; layer 23 only reads the last K=7 rows!
                const bool skip_penult_ffn = skip_last_npu && !capture_taps && (li == npu_layers - 1);
                if (skip_penult_ffn) {
                    for (int q = 0; q < 3; q++) flm::npu::wait_for_completion(AC.o_qr[q][li], "o_penult");
                    const int tail_n = K, t0 = n - tail_n;
                    par_sync_range(P.o, (size_t)(r0 + t0) * D * sizeof(bf16), (size_t)tail_n * D * sizeof(bf16), false, nth);
                    std::vector<uint16_t> h_t((size_t)tail_n * D), g_t((size_t)tail_n * desc.intermediate_size),
                                          u_t((size_t)tail_n * desc.intermediate_size), o_t((size_t)tail_n * D);
                    for (int j = 0; j < tail_n; j++) {
                        rms_norm_residual_rows(res + (size_t)(t0 + j) * RS, u16p(P.o.data()) + (size_t)(r0 + t0 + j) * D,
                                               u16p(w.post_operator_norm.data()), 1, D, desc.eps);
                        rms_norm_vec(h_t.data() + (size_t)j * D, res + (size_t)(t0 + j) * RS, u16p(w.ffn_norm.data()), D, desc.eps);
                    }
                    const int I = (int)desc.intermediate_size;
                    lfm3_acc16::matmul_q4_pool(g_t.data(), I, w.w1, h_t.data(), D, tail_n);
                    lfm3_acc16::matmul_q4_pool(u_t.data(), I, w.w3, h_t.data(), D, tail_n);
                    for (size_t i = 0; i < g_t.size(); i++) g_t[i] = f2bf(siluf(bf2f(g_t[i])) * bf2f(u_t[i]));
                    lfm3_acc16::matmul_q4_pool(o_t.data(), D, w.w2, g_t.data(), I, tail_n);
                    for (int j = 0; j < tail_n; j++)
                        rms_norm_residual_rows(res + (size_t)(t0 + j) * RS, o_t.data() + (size_t)j * D,
                                               u16p(w.post_ffn_norm.data()), 1, D, desc.eps);
                    dump_layer(li, res, n);
                    T.tick("penult_ffn_skip");
                    continue;
                }

                // Zero-bubble overlap: wait o_qr[0] -> post1(0..511) -> queue ug_head(0..511, fused mm->mm_glu!)
                // -> post1(512..2047) runs 100% hidden behind ug_head -> queue [ug_tail(1536) + d_head(1024)] + d_tail(1024)!
                const size_t o_qbytes = (size_t)QM * D * sizeof(bf16);
                const size_t x_qbytes = lfm3_acc16::x_bytes(QM, D);
                flm::npu::wait_for_completion(AC.o_qr[0][li], "o_q0");
                par_sync_range(P.o, 0, o_qbytes, false, nth);
                lfm3_acc16::post_res_and_norm_pack_x_range(P.x_bfp.data(), nullptr, res, u16p(P.o.data()),
                                                           u16p(w.post_operator_norm.data()), u16p(w.ffn_norm.data()),
                                                           0, QM, r0, n, D, desc.eps, nullptr, 0, nullptr, nullptr, RS);
                par_sync_range(P.x_bfp, 0, x_qbytes, true, nth);
                AC.ug_head_r[li].start();
                if (!attn) {
                    par_sync_range(P.o, o_qbytes, o_qbytes, false, nth);
                    lfm3_acc16::post_res_and_norm_pack_x_range(P.x_bfp.data(), nullptr, res, u16p(P.o.data()),
                                                               u16p(w.post_operator_norm.data()), u16p(w.ffn_norm.data()),
                                                               QM, HM, r0, n, D, desc.eps, nullptr, 0, nullptr, nullptr, RS);
                    flm::npu::wait_for_completion(AC.o_qr[1][li], "o_q1");
                    par_sync_range(P.o, o_hbytes, o_qbytes, false, nth);
                    lfm3_acc16::post_res_and_norm_pack_x_range(P.x_bfp.data(), nullptr, res, u16p(P.o.data()),
                                                               u16p(w.post_operator_norm.data()), u16p(w.ffn_norm.data()),
                                                               HM, TM, r0, n, D, desc.eps, nullptr, 0, nullptr, nullptr, RS);
                    flm::npu::wait_for_completion(AC.o_qr[2][li], "o_q2");
                    par_sync_range(P.o, 3 * o_qbytes, o_qbytes, false, nth);
                    lfm3_acc16::post_res_and_norm_pack_x_range(P.x_bfp.data(), nullptr, res, u16p(P.o.data()),
                                                               u16p(w.post_operator_norm.data()), u16p(w.ffn_norm.data()),
                                                               TM, s.L_padded, r0, n, D, desc.eps, nullptr, 0, nullptr, nullptr, RS);
                } else {
                    flm::npu::wait_for_completion(AC.o_qr[1][li], "o_q1");
                    par_sync_range(P.o, o_qbytes, o_qbytes, false, nth);
                    lfm3_acc16::post_res_and_norm_pack_x_range(P.x_bfp.data(), nullptr, res, u16p(P.o.data()),
                                                               u16p(w.post_operator_norm.data()), u16p(w.ffn_norm.data()),
                                                               QM, HM, r0, n, D, desc.eps, nullptr, 0, nullptr, nullptr, RS);
                    flm::npu::wait_for_completion(AC.o_qr[2][li], "o_q2");
                    par_sync_range(P.o, o_hbytes, o_hbytes, false, nth);
                    lfm3_acc16::post_res_and_norm_pack_x_range(P.x_bfp.data(), nullptr, res, u16p(P.o.data()),
                                                               u16p(w.post_operator_norm.data()), u16p(w.ffn_norm.data()),
                                                               HM, s.L_padded, r0, n, D, desc.eps, nullptr, 0, nullptr, nullptr, RS);
                }
                par_sync_range(P.x_bfp, x_qbytes, 3 * x_qbytes, true, nth);
                T.tick("o+post1_pipe");

                // Queue [ug_tail(1536, rn_outer) + d_head(1024, fused mm_glu->mm)] and d_tail(1024) right behind ug_head!
                AC.ffn_rls_qtail[li].execute();
                AC.d_tail_r[li].start();
                flm::npu::wait_for_completion(AC.ug_head_r[li], "ug_head");
                flm::npu::wait_for_completion(AC.ffn_rls_qtail[li], "ffn_qtail");
                T.tick("ffn_up_down0");

                // d_tail (1024) is running -> post2(0..1023) -> queue next_layer[0] (1024) -> wait d_tail -> post2(1024..1535) -> queue [1] -> post2(1536..2047) -> queue [2]
                const int tap_slot = capture_taps ? dspark_tap_slot(li) : -1;
                uint16_t* tap_dst = (tap_slot >= 0) ? (spec->taps.data() + (size_t)ctx * lfm3_dspark::kTapWidth + (size_t)tap_slot * D) : nullptr;
                if (li + 1 < npu_layers) {
                    lfm3_layer_weights& wn = layers[li + 1];
                    par_sync_range(P.o, 0, o_hbytes, false, nth);
                    lfm3_acc16::post_res_and_norm_pack_x_range(P.x_bfp.data(), wn.is_attn() ? P.xr_host.data() : nullptr, res,
                                                               u16p(P.o.data()), u16p(w.post_ffn_norm.data()), u16p(wn.operator_norm.data()),
                                                               0, HM, r0, n, D, desc.eps, tap_dst, (size_t)lfm3_dspark::kTapWidth, nullptr, nullptr, RS);
                    par_sync_range(P.x_bfp, 0, x_hbytes, true, nth);
                    if (wn.is_attn()) AC.qkv_qr[0][li + 1].start();
                    else              AC.ci_qr[0][li + 1].start();

                    flm::npu::wait_for_completion(AC.d_tail_r[li], "d_tail");
                    par_sync_range(P.o, o_hbytes, o_hbytes, false, nth);
                    if (wn.is_attn()) {
                        lfm3_acc16::post_res_and_norm_pack_x_range(P.x_bfp.data(), P.xr_host.data(), res,
                                                                   u16p(P.o.data()), u16p(w.post_ffn_norm.data()), u16p(wn.operator_norm.data()),
                                                                   HM, TM, r0, n, D, desc.eps, tap_dst, (size_t)lfm3_dspark::kTapWidth, nullptr, nullptr, RS);
                        par_sync_range(P.x_bfp, x_hbytes, x_qbytes, true, nth);
                        AC.qkv_qr[1][li + 1].start();
                        lfm3_acc16::post_res_and_norm_pack_x_range(P.x_bfp.data(), P.xr_host.data(), res,
                                                                   u16p(P.o.data()), u16p(w.post_ffn_norm.data()), u16p(wn.operator_norm.data()),
                                                                   TM, s.L_padded, r0, n, D, desc.eps, tap_dst, (size_t)lfm3_dspark::kTapWidth, nullptr, nullptr, RS);
                        par_sync_range(P.x_bfp, x_hbytes + x_qbytes, x_qbytes, true, nth);
                        AC.qkv_qr[2][li + 1].start();
                    } else {
                        lfm3_acc16::post_res_and_norm_pack_x_range(P.x_bfp.data(), nullptr, res,
                                                                   u16p(P.o.data()), u16p(w.post_ffn_norm.data()), u16p(wn.operator_norm.data()),
                                                                   HM, s.L_padded, r0, n, D, desc.eps, tap_dst, (size_t)lfm3_dspark::kTapWidth, nullptr, nullptr, RS);
                        par_sync_range(P.x_bfp, x_hbytes, x_hbytes, true, nth);
                        AC.ci_qr[1][li + 1].start();
                    }
                } else {
                    auto post_final_range = [&](int t_lo, int t_hi) {
                        if (t_lo >= t_hi) return;
                        const uint16_t* o_base = u16p(P.o.data()) + (size_t)r0 * D;
                        const uint16_t* nw = u16p(w.post_ffn_norm.data());
                        lfm3_acc16::prefill_pool().run(t_hi - t_lo, [&](int64_t a, int64_t b, int) {
                            for (int64_t ti = a; ti < b; ti++) {
                                const int t = t_lo + (int)ti;
                                rms_norm_residual_rows(res + (size_t)t * RS, o_base + (size_t)t * D, nw, 1, D, desc.eps);
                                if (tap_dst)
                                    std::memcpy(tap_dst + (size_t)t * lfm3_dspark::kTapWidth, res + (size_t)t * RS, (size_t)D * sizeof(uint16_t));
                            }
                        });
                    };
                    par_sync_range(P.o, 0, o_hbytes, false, nth);
                    post_final_range(std::max(0, 0 - r0), std::min(n, HM - r0));
                    flm::npu::wait_for_completion(AC.d_tail_r[li], "d_tail");
                    par_sync_range(P.o, o_hbytes, o_hbytes, false, nth);
                    post_final_range(std::max(0, HM - r0), std::min(n, s.L_padded - r0));
                }
                dump_layer(li, res, n);
                T.tick("down+post2_pipe");
            }
        } else {
        // Queue both halves of layer 0 immediately (zero hardware FIFO gap between h0 and h1)
        flm_rt::run* next_layer_h0 = layers[0].is_attn() ? &AC.qkv_h0[0] : &AC.ci_h0[0];
        flm_rt::run* next_layer_h1 = layers[0].is_attn() ? &AC.qkv_h1[0] : &AC.ci_h1[0];
        next_layer_h0->start();
        next_layer_h1->start();

        for (uint32_t li = 0; li < npu_layers; li++) {
            lfm3_layer_weights& w = layers[li];
            const bool attn = w.is_attn();

            if (attn) {
                // qkv[h0] & qkv[h1] already queued back-to-back in HW FIFO!
                flm::npu::wait_for_completion(*next_layer_h0, "qkv_h0");
                par_sync_range(P.qkv, 0, qkv_hbytes, false, nth);
                do_rope_kv_half(li, 0);
                flm::npu::wait_for_completion(*next_layer_h1, "qkv_h1");
                par_sync_range(P.qkv, qkv_hbytes, qkv_hbytes, false, nth);
                do_rope_kv_half(li, 1);
                T.tick("qkv+rope_pipe");

                // Attention overlapped with CPU gate_proj (64 KB weights, zero DDR contention, 100% hidden!)
                const bool sliding = (w.kind == lfm3_block_kind::sliding_attention);
                const bool on_npu = sliding ? stage_attn_swa : stage_attn_full;
                if (on_npu) {
#if !defined(FLM_USE_HRX)
                    if (warm_sw && ASC && ASC->rls[li]) {
                        ASC->rls[li]->execute();
                        do_gate_proj_all(li);
                        flm::npu::wait_for_completion(*ASC->rls[li], "attn_warm_sw");
                    } else if (P.sw.ready) {
                        npu_app& app = P.attention_app(s, sliding ? (int)desc.sliding_window : 0);
                        std::vector<d1_launch::hop> hops;
                        hops.push_back({"mm_then_attn", {app.create_run(P.mixer_out, P.q, kv_cache[li])}});
                        auto rl = P.sw.submit(P.acc16_mgr, hops, "attn_then_mm");
                        do_gate_proj_all(li);
                        flm::npu::wait_for_completion(rl, "attn_sw");
                    } else
#endif
                    {
                        npu_app& app = P.attention_app(s, sliding ? (int)desc.sliding_window : 0);
                        auto ar = app.create_run(P.mixer_out, P.q, kv_cache[li]);
                        ar.start();
                        do_gate_proj_all(li);
                        flm::npu::wait_for_completion(ar, "attn_nosw");
                    }
                    T.tick("attn_npu");
                    par_sync_range(P.mixer_out, 0, q_hbytes, false, nth);
                    do_attn_gate_half(0);
                    AC.o_h0[li].start();
                    par_sync_range(P.mixer_out, q_hbytes, q_hbytes, false, nth);
                    do_attn_gate_half(1);
                    AC.o_h1[li].start();   // Queue o_h1 right behind o_h0 in HW FIFO (zero gap!)
                    T.tick("attn_gate_pipe");
                } else {
                    do_gate_proj_all(li);
                    attn_host_core(li, w, u16p(P.q.data()) + (size_t)r0 * DQ, g.data(), u16p(P.mixer_out.data()) + (size_t)r0 * DQ, n, s.L_begin);
                    lfm3_acc16::pack_x_bf16(P.x_bfp.data(), u16p(P.mixer_out.data()), s.L_padded, r0, n, DQ, nth);
                    par_sync_to(P.x_bfp, x_bfp_bytes, nth);
                    AC.o_h0[li].start();
                    AC.o_h1[li].start();
                    T.tick("attn_npu");
                }
            } else {
                // conv_in[h0] & conv_in[h1] already queued -> wait h0 -> conv(h0) -> queue o[h0] -> wait h1 -> conv(h1) -> queue o[h1]
                flm::npu::wait_for_completion(*next_layer_h0, "conv_in_h0");
                par_sync_range(P.bcx, 0, bcx_hbytes, false, nth);
                do_conv_half(li, 0);
                AC.o_h0[li].start();       // Queue o_h0 right behind conv_in_h1 in HW FIFO (zero gap!)
                flm::npu::wait_for_completion(*next_layer_h1, "conv_in_h1");
                par_sync_range(P.bcx, bcx_hbytes, bcx_hbytes, false, nth);
                do_conv_half(li, 1);
                AC.o_h1[li].start();       // Queue o_h1 right behind o_h0 in HW FIFO (zero gap!)
                T.tick("conv_pipe");
            }

            // o[h0] & o[h1] already queued -> wait o[h0] -> post1(h0) -> queue ug[h0] -> wait o[h1] -> post1(h1) -> queue ffn_rls_h1d0 + d[h1]!
            flm::npu::wait_for_completion(AC.o_h0[li], "o_h0");
            par_sync_range(P.o, 0, o_hbytes, false, nth);
            lfm3_acc16::post_res_and_norm_pack_x_range(P.x_bfp.data(), nullptr, res, u16p(P.o.data()),
                                                       u16p(w.post_operator_norm.data()), u16p(w.ffn_norm.data()),
                                                       0, HM, r0, n, D, desc.eps, nullptr, 0, nullptr, nullptr, RS);
            const bool full_ug = (std::getenv("LFM3_FULL_UG") != nullptr);
            par_sync_range(P.x_bfp, 0, x_hbytes, true, nth);
            if (!full_ug) {
                if (P.use_glu_sw) AC.ug_h0_rls[li].execute();
                else              AC.ug_h0[li].start();          // Queue ug_h0 right behind o_h1 in HW FIFO (zero gap!)
            }
            flm::npu::wait_for_completion(AC.o_h1[li], "o_h1");

            par_sync_range(P.o, o_hbytes, o_hbytes, false, nth);
            lfm3_acc16::post_res_and_norm_pack_x_range(P.x_bfp.data(), nullptr, res, u16p(P.o.data()),
                                                       u16p(w.post_operator_norm.data()), u16p(w.ffn_norm.data()),
                                                       HM, 2 * HM, r0, n, D, desc.eps, nullptr, 0, nullptr, nullptr, RS);
            par_sync_range(P.x_bfp, x_hbytes, x_hbytes, true, nth);
            T.tick("o+post1_pipe");

            // Queue [up_gate[h1] + down[h0]] AND down[h1] right behind up_gate[h0] with zero host gap!
            if (P.use_runlist) {
                AC.ffn_rls_h1d0[li].execute();
                AC.d_h1[li].start();
                if (!full_ug) {
                    if (P.use_glu_sw) flm::npu::wait_for_completion(AC.ug_h0_rls[li], "ug_h0_sw");
                    else              flm::npu::wait_for_completion(AC.ug_h0[li], "ug_h0");
                }
                flm::npu::wait_for_completion(AC.ffn_rls_h1d0[li], "ffn_h1d0");
            } else {
                flm::npu::wait_for_completion(AC.ug_h0[li], "ug_h0");
                AC.up_gate_h[1](P.hid_bfp, P.x_bfp, w.proj);
                AC.down_h[0](P.o, P.hid_bfp, w.proj);
                AC.d_h1[li].start();
            }
            T.tick("ffn_up_down0");

            // d_h1 is already running in HW FIFO -> post2(h0) -> queue next_layer[h0] -> wait d_h1 -> post2(h1) -> queue next_layer[h1]!
            const int tap_slot = capture_taps ? dspark_tap_slot(li) : -1;
            uint16_t* tap_dst = (tap_slot >= 0) ? (spec->taps.data() + (size_t)ctx * lfm3_dspark::kTapWidth + (size_t)tap_slot * D) : nullptr;
            par_sync_range(P.o, 0, o_hbytes, false, nth);
            if (li + 1 < npu_layers) {
                lfm3_layer_weights& wn = layers[li + 1];
                lfm3_acc16::post_res_and_norm_pack_x_range(P.x_bfp.data(), wn.is_attn() ? P.xr_host.data() : nullptr, res,
                                                           u16p(P.o.data()), u16p(w.post_ffn_norm.data()), u16p(wn.operator_norm.data()),
                                                           0, HM, r0, n, D, desc.eps, tap_dst, (size_t)lfm3_dspark::kTapWidth, nullptr, nullptr, RS);
                par_sync_range(P.x_bfp, 0, x_hbytes, true, nth);
                next_layer_h0 = wn.is_attn() ? &AC.qkv_h0[li + 1] : &AC.ci_h0[li + 1];
                next_layer_h1 = wn.is_attn() ? &AC.qkv_h1[li + 1] : &AC.ci_h1[li + 1];
                next_layer_h0->start();    // Queue next_layer h0 right behind down_h1 in HW FIFO (zero gap!)
                flm::npu::wait_for_completion(AC.d_h1[li], "down_h1");
                par_sync_range(P.o, o_hbytes, o_hbytes, false, nth);
                lfm3_acc16::post_res_and_norm_pack_x_range(P.x_bfp.data(), wn.is_attn() ? P.xr_host.data() : nullptr, res,
                                                           u16p(P.o.data()), u16p(w.post_ffn_norm.data()), u16p(wn.operator_norm.data()),
                                                           HM, 2 * HM, r0, n, D, desc.eps, tap_dst, (size_t)lfm3_dspark::kTapWidth, nullptr, nullptr, RS);
                par_sync_range(P.x_bfp, x_hbytes, x_hbytes, true, nth);
                next_layer_h1->start();    // Queue next_layer h1 right behind h0 in HW FIFO (zero gap!)
            } else {
                const int t_s0 = std::max(0, 0 - r0), t_e0 = std::min(n, HM - r0);
                for (int t = t_s0; t < t_e0; t++) {
                    rms_norm_residual_rows(res + (size_t)t * RS, u16p(P.o.data()) + (size_t)(r0 + t) * D,
                                           u16p(w.post_ffn_norm.data()), 1, D, desc.eps);
                    if (tap_dst) std::memcpy(tap_dst + (size_t)t * lfm3_dspark::kTapWidth, res + (size_t)t * RS, (size_t)D * sizeof(uint16_t));
                }
                flm::npu::wait_for_completion(AC.d_h1[li], "down_h1");
                par_sync_range(P.o, o_hbytes, o_hbytes, false, nth);
                const int t_s1 = std::max(0, HM - r0), t_e1 = std::min(n, 2 * HM - r0);
                for (int t = t_s1; t < t_e1; t++) {
                    rms_norm_residual_rows(res + (size_t)t * RS, u16p(P.o.data()) + (size_t)(r0 + t) * D,
                                           u16p(w.post_ffn_norm.data()), 1, D, desc.eps);
                    if (tap_dst) std::memcpy(tap_dst + (size_t)t * lfm3_dspark::kTapWidth, res + (size_t)t * RS, (size_t)D * sizeof(uint16_t));
                }
            }
            dump_layer(li, res, n);
            T.tick("down+post2_pipe");
        }
        }
        if (skip_last_npu) {
            // Run final conv layer on just the last K=7 tokens (updates conv_hist) and token n-1 (logits)
            const lfm3_layer_weights& wl = layers[last_li];
            const int tail_n = K;
            const int t0 = n - tail_n;
            std::vector<uint16_t> h_tail((size_t)tail_n * D);
            for (int j = 0; j < tail_n; j++)
                rms_norm_vec(h_tail.data() + (size_t)j * D, res + (size_t)(t0 + j) * RS, u16p(wl.operator_norm.data()), D, desc.eps);
            std::vector<uint16_t> bcx_tail((size_t)tail_n * 3 * D);
            if (use_pool_lm) lfm3_acc16::matmul_q4_pool(bcx_tail.data(), 3 * D, wl.conv_in, h_tail.data(), D, tail_n);
            else             matmul(bcx_tail.data(), 3 * D, wl.conv_in, h_tail.data(), D, tail_n);
            // Update conv_hist with last H = K-1 rows of B*x (rows 1..K-1 of bcx_tail)
            buffer<bf16>& hist = conv_hist[conv_index[last_li]];
            uint16_t* hp = u16p(hist.data());
            std::vector<uint16_t> bx_all((size_t)K * D);
            for (int j = 0; j < K; j++) {
                const uint16_t* br = bcx_tail.data() + (size_t)j * 3 * D;
                uint16_t* dst = bx_all.data() + (size_t)j * D;
                for (int d = 0; d < D; d += 16)
                    f32_to_bf16_16(dst + d, _mm512_mul_ps(bf16_to_f32_16(br + d), bf16_to_f32_16(br + 2 * D + d)));
            }
            std::memcpy(hp, bx_all.data() + (size_t)1 * D, (size_t)(K - 1) * D * sizeof(uint16_t));
            if (want_logits) {
                std::vector<uint16_t> y1(D), o1(D), h1(D);
                const uint16_t* c_last = bcx_tail.data() + (size_t)(K - 1) * 3 * D + D;
                const uint16_t* taps_kd = wl.conv_taps_kd.data();
                for (int d = 0; d < D; d += 16) {
                    __m512 acc = _mm512_mul_ps(bf16_to_f32_16(taps_kd + d), bf16_to_f32_16(bx_all.data() + d));
                    for (int k = 1; k < K; k++)
                        acc = _mm512_fmadd_ps(bf16_to_f32_16(taps_kd + (size_t)k * D + d),
                                              bf16_to_f32_16(bx_all.data() + (size_t)k * D + d), acc);
                    f32_to_bf16_16(y1.data() + d, _mm512_mul_ps(bf16_to_f32_16(c_last + d), round_bf16_f32_16(acc)));
                }
                if (use_pool_lm) lfm3_acc16::matmul_q4_pool(o1.data(), D, wl.conv_out, y1.data(), D, 1);
                else             matmul(o1.data(), D, wl.conv_out, y1.data(), D, 1);
                uint16_t* res_last = res + (size_t)(n - 1) * RS;
                rms_norm_residual_rows(res_last, o1.data(), u16p(wl.post_operator_norm.data()), 1, D, desc.eps);
                rms_norm_vec(h1.data(), res_last, u16p(wl.ffn_norm.data()), D, desc.eps);
                if (use_pool_lm) {
                    // Fused w1 (gate) + w3 (up) + SiLU*up in one prefill_pool() pass (eliminates barrier + u1 buffer)
                    const int I = (int)desc.intermediate_size;
                    const int cbs = D / lfm3_cpu::QB_COLS;
                    const int rbs = I / lfm3_cpu::QB_ROWS;
                    std::vector<float> xf(D);
                    for (int k = 0; k < D; k++) xf[k] = bf2f(h1[k]);
                    std::vector<uint16_t> g1(I);
                    lfm3_acc16::prefill_pool().run(rbs, [&](int64_t rb0, int64_t rb1, int) {
                        const __m128i nib = _mm_set1_epi8(0x0F);
                        const __m512i v8 = _mm512_set1_epi32(8);
                        auto dot_q40 = [&](const lfm3_cpu::qmat& W, int rb, __m512& a0, __m512& a1) {
                            a0 = _mm512_setzero_ps(); a1 = _mm512_setzero_ps();
                            for (int cb = 0; cb < cbs; cb++) {
                                const uint8_t* blk = W.block(rb, cb);
                                const uint16_t* scale = reinterpret_cast<const uint16_t*>(blk);
                                const uint8_t* qs = blk + 1024;
                                const float* xcb = xf.data() + (size_t)cb * lfm3_cpu::QB_COLS;
                                for (int g = 0; g < 8; g++) {
                                    __m512 s0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(scale + g * 32))), 16));
                                    __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(scale + g * 32 + 16))), 16));
                                    __m512 q0 = _mm512_setzero_ps(), q1 = _mm512_setzero_ps();
                                    const int c0 = g * lfm3_cpu::QB_GROUP, c1 = c0 + lfm3_cpu::QB_GROUP;
                                    for (int c = c0; c < c1; c += 2) {
                                        const __m512 xv0 = _mm512_set1_ps(xcb[c]), xv1 = _mm512_set1_ps(xcb[c + 1]);
                                        __m128i b0 = _mm_loadu_si128((const __m128i*)(qs + (size_t)c * 8));
                                        __m128i lo0 = _mm_and_si128(b0, nib), hi0 = _mm_and_si128(_mm_srli_epi16(b0, 4), nib);
                                        q0 = _mm512_fmadd_ps(xv0, _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_xor_si512(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo0, hi0)), v8), v8)), q0);
                                        q0 = _mm512_fmadd_ps(xv1, _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_xor_si512(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo0, hi0)), v8), v8)), q0);
                                        __m128i b1 = _mm_loadu_si128((const __m128i*)(qs + ((size_t)lfm3_cpu::QB_COLS + c) * 8));
                                        __m128i lo1 = _mm_and_si128(b1, nib), hi1 = _mm_and_si128(_mm_srli_epi16(b1, 4), nib);
                                        q1 = _mm512_fmadd_ps(xv0, _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_xor_si512(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo1, hi1)), v8), v8)), q1);
                                        q1 = _mm512_fmadd_ps(xv1, _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_xor_si512(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo1, hi1)), v8), v8)), q1);
                                    }
                                    a0 = _mm512_fmadd_ps(q0, s0, a0);
                                    a1 = _mm512_fmadd_ps(q1, s1, a1);
                                }
                            }
                        };
                        for (int64_t rb = rb0; rb < rb1; rb++) {
                            __m512 ga0, ga1, ua0, ua1;
                            dot_q40(wl.w1, (int)rb, ga0, ga1);
                            dot_q40(wl.w3, (int)rb, ua0, ua1);
                            alignas(64) float gf[32], uf[32];
                            _mm512_store_ps(gf, round_bf16_f32_16(ga0));
                            _mm512_store_ps(gf + 16, round_bf16_f32_16(ga1));
                            _mm512_store_ps(uf, round_bf16_f32_16(ua0));
                            _mm512_store_ps(uf + 16, round_bf16_f32_16(ua1));
                            for (int i = 0; i < 32; i++) g1[rb * 32 + i] = f2bf(siluf(gf[i]) * uf[i]);
                        }
                    }, true);
                    lfm3_acc16::matmul_q4_pool(o1.data(), D, wl.w2, g1.data(), I, 1);
                } else {
                    ffn_block(wl, h1.data(), o1.data(), 1);
                }
                rms_norm_residual_rows(res_last, o1.data(), u16p(wl.post_ffn_norm.data()), 1, D, desc.eps);
            }
            T.tick("last_layer_tail");
        }
    } else for (uint32_t li = 0; li < desc.num_hidden_layers; li++) {
        lfm3_layer_weights& w = layers[li];
        const bool attn = w.is_attn();

        // 2. Mixer
        if (attn) {
            // Overlap light CPU gate_proj (64 KB weights, pre-converted fp32) on prefill_pool with NPU qkv
            auto qkv_run = AC.qkv.create_run(P.qkv, P.x_bfp, w.proj);
            qkv_run.start();
            const float* gw = w.gate_proj_f32.data();
            const uint16_t* xrh = P.xr_host.data();
            lfm3_acc16::prefill_pool().run(n, [&](int64_t t0, int64_t t1, int) {
                for (int64_t t = t0; t < t1; t++) {
                    const uint16_t* xr = xrh + (size_t)t * D;
                    uint16_t* gr = g.data() + (size_t)t * nh;
                    for (int hd = 0; hd < nh; hd++) {
                        const float* wrow = gw + (size_t)hd * D;
                        __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
                        for (int d = 0; d < D; d += 32) {
                            s0 = _mm512_fmadd_ps(bf16_to_f32_16(xr + d), _mm512_loadu_ps(wrow + d), s0);
                            s1 = _mm512_fmadd_ps(bf16_to_f32_16(xr + d + 16), _mm512_loadu_ps(wrow + d + 16), s1);
                        }
                        gr[hd] = f2bf(sigmoidf(bf2f(f2bf(_mm512_reduce_add_ps(_mm512_add_ps(s0, s1))))));
                    }
                }
            });
            flm::npu::wait_for_completion(qkv_run, "qkv_a16");
            par_sync_from(P.qkv, qkv_bytes, nth);
            T.tick("qkv_gemm");

            // q/k norm + precomputed RoPE + write P.q and kv_cache[li]
            const bool sliding = (w.kind == lfm3_block_kind::sliding_attention);
            const float* cos_tab = sliding ? cos_swa.data() : cos_full.data();
            const float* sin_tab = sliding ? sin_swa.data() : sin_full.data();
            const uint16_t* qkv_rows = u16p(P.qkv.data()) + (size_t)r0 * QKV;
            uint16_t* q_dst = u16p(P.q.data()) + (size_t)r0 * DQ;
            uint16_t* kv = u16p(kv_cache[li].data());
            const uint32_t ML = this->MAX_L;
            lfm3_acc16::prefill_pool().run(n, [&](int64_t t0, int64_t t1, int) {
                for (int64_t t = t0; t < t1; t++) {
                    const uint16_t* src_row = qkv_rows + (size_t)t * QKV;
                    const float* cs = cos_tab + (size_t)t * half_dh;
                    const float* sn = sin_tab + (size_t)t * half_dh;
                    uint16_t* q_row = q_dst + (size_t)t * DQ;
                    for (int hd = 0; hd < nh; hd++) {
                        uint16_t* qh = q_row + (size_t)hd * DH;
                        rms_norm_vec(qh, src_row + (size_t)hd * DH, u16p(w.q_norm.data()), DH, desc.eps);
                        rope_head(qh, cs, sn, DH);
                    }
                    const uint16_t* k_src = src_row + DQ;
                    const uint16_t* v_src = k_src + DK;
                    for (int kh = 0; kh < nkv; kh++) {
                        uint16_t ktmp[128];
                        rms_norm_vec(ktmp, k_src + (size_t)kh * DH, u16p(w.k_norm.data()), DH, desc.eps);
                        rope_head(ktmp, cs, sn, DH);
                        std::memcpy(kv + desc.kv_index(false, kh, s.L_begin + (int)t, 0, ML), ktmp, (size_t)DH * sizeof(uint16_t));
                        std::memcpy(kv + desc.kv_index(true, kh, s.L_begin + (int)t, 0, ML), v_src + (size_t)kh * DH, (size_t)DH * sizeof(uint16_t));
                    }
                }
            });
            const bool on_npu = sliding ? stage_attn_swa : stage_attn_full;
            T.tick("rope+kv(host)");

            if (on_npu) {
                par_sync_to(P.q, q_bytes, nth);
                // Fenced ranged flush of only the written [L_begin, L_begin + n) rows of the 4 KV bands
                const size_t band_row_bytes = (size_t)(DK / 2) * sizeof(bf16);
                const size_t row_span_bytes = (size_t)n * band_row_bytes;
                lfm3_acc16::prefill_pool().run(4, [&](int64_t b0, int64_t b1, int) {
                    for (int64_t b = b0; b < b1; b++) {
                        const uint32_t band = (uint32_t)(b & 1);
                        const size_t off = ((b < 2 ? desc.k_band_off(band, ML) : desc.v_band_off(band, ML)) +
                                            (size_t)s.L_begin * (DK / 2)) * sizeof(bf16);
                        kv_cache[li].sync_range_to_device_exact(off, row_span_bytes);
                    }
                });
                std::atomic_thread_fence(std::memory_order_seq_cst);

                const int window = sliding ? (int)desc.sliding_window : 0;
                T.tick("attn_sync_in");
#if !defined(FLM_USE_HRX)
                if (warm_sw && ASC && ASC->rls[li]) {
                    ASC->rls[li]->execute();
                    flm::npu::wait_for_completion(*ASC->rls[li], "attn_warm_sw");
                } else if (P.sw.ready) {
                    npu_app& app = P.attention_app(s, window);
                    std::vector<d1_launch::hop> hops;
                    hops.push_back({"mm_then_attn", {app.create_run(P.mixer_out, P.q, kv_cache[li])}});
                    P.sw.window(P.acc16_mgr, hops, "attn_then_mm");
                } else
#endif
                {
                    npu_app& app = P.attention_app(s, window);
                    app(P.mixer_out, P.q, kv_cache[li]);
                }
                T.tick("attn_npu");
                par_sync_from(P.mixer_out, q_bytes, nth);
                T.tick("attn_sync_out");
                lfm3_acc16::attn_gate_pack_x(P.x_bfp.data(), u16p(P.mixer_out.data()), g.data(),
                                             s.L_padded, r0, n, nh, DH, nth);
                par_sync_to(P.x_bfp, x_bfp_bytes, nth);
                T.tick("attn_gate+pack(host)");
            } else {
                attn_host_core(li, w, q_dst, g.data(), u16p(P.mixer_out.data()) + (size_t)r0 * DQ, n, s.L_begin);
                T.tick("attention");
                lfm3_acc16::pack_x_bf16(P.x_bfp.data(), u16p(P.mixer_out.data()), s.L_padded, r0, n, DQ, nth);
                par_sync_to(P.x_bfp, x_bfp_bytes, nth);
                T.tick("attn_gate+pack(host)");
            }
            AC.o(P.o, P.x_bfp, w.proj);
        } else {
            AC.conv_in(P.bcx, P.x_bfp, w.proj);
            T.tick("conv_in_npu");
            par_sync_from(P.bcx, bcx_bytes, nth);
            T.tick("sync_bcx");

            // Host conv1d fused with bfp16 x packing
            const uint16_t* bcx_rows = u16p(P.bcx.data()) + (size_t)r0 * 3 * D;
            buffer<bf16>& hist = conv_hist[conv_index[li]];
            const int H = K - 1;
            uint16_t* all = P.conv_all.data();
            std::memcpy(all, u16p(hist.data()), (size_t)H * D * sizeof(uint16_t));
            lfm3_acc16::prefill_pool().run(n, [&](int64_t t0, int64_t t1, int) {
                for (int64_t t = t0; t < t1; t++) {
                    const uint16_t* row = bcx_rows + (size_t)t * 3 * D;
                    uint16_t* dst = all + (size_t)(H + t) * D;
                    for (int d = 0; d < D; d += 16)
                        f32_to_bf16_16(dst + d, _mm512_mul_ps(bf16_to_f32_16(row + d), bf16_to_f32_16(row + 2 * D + d)));
                }
            });
            const uint16_t* taps_kd = w.conv_taps_kd.data();
            const uint32_t groups = (uint32_t)s.L_padded / 8;
            const size_t grp_bytes = (size_t)(D / 8) * lfm3_acc16::TILE_BYTES;
            // K-outer, r-inner: loads each tap vector once per 8 rows and reuses the 7+7 sliding window of `all` in ZMM regs
            lfm3_acc16::prefill_pool().run(groups, [&](int64_t g0, int64_t g1, int) {
                for (int64_t grp = g0; grp < g1; grp++) {
                    uint8_t* gd = P.x_bfp.data() + (size_t)grp * grp_bytes;
                    const int row_base = (int)grp * 8;
                    if (row_base + 8 <= r0 || row_base >= r0 + n) {
                        std::memset(gd, 0, grp_bytes);
                        continue;
                    }
                    const bool full_valid = (row_base >= r0) && (row_base + 8 <= r0 + n);
                    if (full_valid && K == 7) {
                        const int t0 = row_base - r0;
                        for (int d = 0; d < D; d += 16) {
                            const __m512 w0 = bf16_to_f32_16(taps_kd + d);
                            const __m512 w1 = bf16_to_f32_16(taps_kd + (size_t)D + d);
                            const __m512 w2 = bf16_to_f32_16(taps_kd + (size_t)2 * D + d);
                            const __m512 w3 = bf16_to_f32_16(taps_kd + (size_t)3 * D + d);
                            const __m512 w4 = bf16_to_f32_16(taps_kd + (size_t)4 * D + d);
                            const __m512 w5 = bf16_to_f32_16(taps_kd + (size_t)5 * D + d);
                            const __m512 w6 = bf16_to_f32_16(taps_kd + (size_t)6 * D + d);
                            __m512 a[14];
                            for (int j = 0; j < 14; j++) a[j] = bf16_to_f32_16(all + (size_t)(t0 + j) * D + d);
                            uint8_t* tile0 = gd + (size_t)(d / 8) * lfm3_acc16::TILE_BYTES;
                            for (int r = 0; r < 8; r++) {
                                __m512 acc = _mm512_mul_ps(w0, a[r]);
                                acc = _mm512_fmadd_ps(w1, a[r + 1], acc);
                                acc = _mm512_fmadd_ps(w2, a[r + 2], acc);
                                acc = _mm512_fmadd_ps(w3, a[r + 3], acc);
                                acc = _mm512_fmadd_ps(w4, a[r + 4], acc);
                                acc = _mm512_fmadd_ps(w5, a[r + 5], acc);
                                acc = _mm512_fmadd_ps(w6, a[r + 6], acc);
                                const uint16_t* c_row = bcx_rows + (size_t)(t0 + r) * 3 * D + D + d;
                                __m512 yv = round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(c_row), round_bf16_f32_16(acc)));
                                uint8_t* d0 = tile0 + (size_t)r * 9;
                                lfm3_acc16::pack16_f32(yv, d0, d0 + lfm3_acc16::TILE_BYTES);
                            }
                        }
                    } else {
                        for (int r = 0; r < 8; r++) {
                            const int row = row_base + r;
                            uint8_t* dst_r = gd + (size_t)r * 9;
                            if (row < r0 || row >= r0 + n) {
                                for (int kt = 0; kt < D / 8; kt++, dst_r += lfm3_acc16::TILE_BYTES) std::memset(dst_r, 0, 9);
                                continue;
                            }
                            const int t = row - r0;
                            const uint16_t* c_row = bcx_rows + (size_t)t * 3 * D + D;
                            for (int d = 0; d < D; d += 16, dst_r += 2 * lfm3_acc16::TILE_BYTES) {
                                __m512 acc = _mm512_mul_ps(bf16_to_f32_16(taps_kd + d), bf16_to_f32_16(all + (size_t)t * D + d));
                                for (int k = 1; k < K; k++)
                                    acc = _mm512_fmadd_ps(bf16_to_f32_16(taps_kd + (size_t)k * D + d),
                                                          bf16_to_f32_16(all + (size_t)(t + k) * D + d), acc);
                                __m512 yv = round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(c_row + d), round_bf16_f32_16(acc)));
                                lfm3_acc16::pack16_f32(yv, dst_r, dst_r + lfm3_acc16::TILE_BYTES);
                            }
                        }
                    }
                }
            });
            std::memcpy(u16p(hist.data()), all + (size_t)n * D, (size_t)H * D * sizeof(uint16_t));
            T.tick("conv_cpu");
            par_sync_to(P.x_bfp, x_bfp_bytes, nth);
            T.tick("sync_x");

            AC.o(P.o, P.x_bfp, w.proj);
        }
        T.tick("o_npu");
        par_sync_from(P.o, o_bytes, nth);
        T.tick("sync_o");

        // Fused post-operator norm + residual + FFN norm + bfp16 x pack
        lfm3_acc16::post_res_and_norm_pack_x_range(P.x_bfp.data(), nullptr, res, u16p(P.o.data()),
                                                   u16p(w.post_operator_norm.data()), u16p(w.ffn_norm.data()),
                                                   0, s.L_padded, r0, n, D, desc.eps, nullptr, 0, nullptr, nullptr, RS);
        T.tick("post1_cpu");
        par_sync_to(P.x_bfp, x_bfp_bytes, nth);
        T.tick("sync_x");

        // 3. FFN: chain up|gate (act == 5) + down_proj (x_hid = true) in one cached runlist
        if (P.use_runlist) {
            AC.ffn_rls_full[li].execute();
            flm::npu::wait_for_completion(AC.ffn_rls_full[li], "ffn_rl");
        } else {
            AC.up_gate(P.hid_bfp, P.x_bfp, w.proj);
            AC.down(P.o, P.hid_bfp, w.proj);
        }
        T.tick("ffn_npu");
        par_sync_from(P.o, o_bytes, nth);
        T.tick("sync_o");

        // Fused post-FFN norm + residual (+ tap) + next layer's operator_norm + bfp16 x pack
        const int tap_slot = capture_taps ? dspark_tap_slot(li) : -1;
        uint16_t* tap_dst = (tap_slot >= 0) ? (spec->taps.data() + (size_t)ctx * lfm3_dspark::kTapWidth + (size_t)tap_slot * D) : nullptr;
        if (li + 1 < desc.num_hidden_layers) {
            lfm3_layer_weights& wn = layers[li + 1];
            lfm3_acc16::post_res_and_norm_pack_x_range(P.x_bfp.data(), wn.is_attn() ? P.xr_host.data() : nullptr, res,
                                                       u16p(P.o.data()), u16p(w.post_ffn_norm.data()), u16p(wn.operator_norm.data()),
                                                       0, s.L_padded, r0, n, D, desc.eps, tap_dst, (size_t)lfm3_dspark::kTapWidth, nullptr, nullptr, RS);
            T.tick("post2_cpu");
            par_sync_to(P.x_bfp, x_bfp_bytes, nth);
            dump_layer(li, res, n);
            T.tick("sync_x");
        } else {
            for (int t = 0; t < n; t++) {
                rms_norm_residual_rows(res + (size_t)t * RS, u16p(P.o.data()) + (size_t)(r0 + t) * D,
                                       u16p(w.post_ffn_norm.data()), 1, D, desc.eps);
                if (tap_dst) std::memcpy(tap_dst + (size_t)t * lfm3_dspark::kTapWidth, res + (size_t)t * RS, (size_t)D * sizeof(uint16_t));
            }
            dump_layer(li, res, n);
            T.tick("post2_cpu");
        }
    }
    this->ctx += n;
    if (capture_taps) spec->tap_length = ctx;
    note_context();
    if (!want_logits) { T.print(n); return buffer<bf16>(); }

    std::vector<uint16_t> last(D);
    rms_norm_vec(last.data(), &res[(size_t)(n - 1) * RS], u16p(final_norm.data()), D, desc.eps);
    buffer<bf16> logits(desc.vocab_size);
    if (std::getenv("LFM3_NO_POOL_LMHEAD") == nullptr)
        lfm3_acc16::matmul_q4_pool(u16p(logits.data()), desc.vocab_size, lm_head, last.data(), D, 1);
    else
        matmul(u16p(logits.data()), desc.vocab_size, lm_head, last.data(), D, 1);
    T.tick("lm_head(host)");
    T.print(n);
    return logits;
}
