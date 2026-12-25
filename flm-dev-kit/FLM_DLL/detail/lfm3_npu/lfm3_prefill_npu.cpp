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

/// Fenced single-ioctl ranged BO sync (avoids kernel mutex contention from multi-threaded ioctl calls).
void par_sync_range(bytes& b, size_t offset, size_t nbytes, bool to_device, int) {
    if (nbytes == 0 || offset >= b.size()) return;
    constexpr size_t PAGE = 4096;
    const size_t start = offset & ~(PAGE - 1);
    const size_t raw_end = std::min(b.size(), offset + nbytes);
    const size_t end = std::min(b.size(), (raw_end + PAGE - 1) & ~(PAGE - 1));
    const size_t len = end - start;
    if (len == 0) return;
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

    uint16_t* res = &P.residual[(size_t)r0 * D];
    for (int t = 0; t < n; t++) {
        if (ids[t] < 0 || (uint32_t)ids[t] >= desc.vocab_size) throw std::runtime_error("lfm3_npu: token id out of range");
        std::memcpy(res + (size_t)t * D, u16p(embedding.w.data()) + (size_t)ids[t] * D, (size_t)D * sizeof(uint16_t));
    }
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
    const bool use_overlap = AC.has_half && (std::getenv("LFM3_NO_OVERLAP") == nullptr);
    // Overlap cold_mm on NPU with layer 0 operator RMSNorm + bfp16 x pack on CPU!
#if !defined(FLM_USE_HRX)
    const bool warm_sw = P.sw.ready && (std::getenv("LFM3_COLD_PER_ATTN") == nullptr);
    const bool started_cold = warm_sw && P.cold_mm_run;
    if (started_cold) P.cold_mm_run->start();
#endif
    lfm3_acc16::rms_norm_pack_x(P.x_bfp.data(), layers[0].is_attn() ? P.xr_host.data() : nullptr, res,
                                u16p(layers[0].operator_norm.data()), s.L_padded, r0, n, D, desc.eps, nth);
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
            if (P.attn_cache.size() >= 8) P.attn_cache.clear();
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
    // Build & cache per-layer runs and FFN runlists once per L_padded (zero create_run calls on warm passes)
    if (!AC.runs_built) {
        const uint32_t NL = desc.num_hidden_layers;
        if (P.use_runlist) {
            AC.ffn_rls_full.resize(NL);
            if (AC.has_half) AC.ffn_rls_h1d0.resize(NL);
        }
        if (AC.has_half) {
            AC.qkv_h0.resize(NL); AC.qkv_h1.resize(NL);
            AC.ci_h0.resize(NL);  AC.ci_h1.resize(NL);
            AC.o_h0.resize(NL);   AC.o_h1.resize(NL);
            AC.ug_h0.resize(NL);  AC.d_h1.resize(NL);
        }
        for (uint32_t li = 0; li < NL; li++) {
            if (P.use_runlist) {
                flm_rt::runlist rfull = P.acc16_mgr->create_runlist();
                rfull.add(AC.up_gate.create_run(P.hid_bfp, P.x_bfp, layers[li].proj));
                rfull.add(AC.down.create_run(P.o, P.hid_bfp, layers[li].proj));
                AC.ffn_rls_full[li] = std::move(rfull);
                if (AC.has_half) {
                    flm_rt::runlist rh = P.acc16_mgr->create_runlist();
                    rh.add(AC.up_gate_h[1].create_run(P.hid_bfp, P.x_bfp, layers[li].proj));
                    rh.add(AC.down_h[0].create_run(P.o, P.hid_bfp, layers[li].proj));
                    AC.ffn_rls_h1d0[li] = std::move(rh);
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

        auto do_conv_half = [&](uint32_t li, int h) {
            const lfm3_layer_weights& w = layers[li];
            const int row_s = h * HM, row_e = row_s + HM;
            const uint16_t* bcx_rows = u16p(P.bcx.data()) + (size_t)r0 * 3 * D;
            buffer<bf16>& hist = conv_hist[conv_index[li]];
            const uint16_t* hist_p = u16p(hist.data());
            const uint16_t* taps_kd = w.conv_taps_kd.data();
            const int g_s = row_s / 8, g_e = row_e / 8;
            const size_t grp_bytes = (size_t)(D / 8) * lfm3_acc16::TILE_BYTES;
            // Register-ring single-pass conv+pack: each thread owns a contiguous stripe of 8-row groups and
            // sweeps d=0..D (step 16) keeping the 7 tap weights and 7-row sliding window of B*x in ZMM registers.
            // Every byte of P.bcx is read once; zero conv_all / halo writes; contiguous 144 B writes to P.x_bfp.
            lfm3_acc16::prefill_pool().run(g_e - g_s, [&](int64_t a, int64_t b, int) {
                const int g_lo = g_s + (int)a, g_hi = g_s + (int)b;
                const bool stripe_full = (K == 7) && (g_lo * 8 >= r0) && (g_hi * 8 <= r0 + n);
                if (stripe_full) {
                    // Tile 2 groups (16 rows) at a time so 16*12KB=192KB of P.bcx stays L2-resident and
                    // 16*2.3KB=36KB of P.x_bfp stays L1-resident across the d=0..D sweep.
                    for (int g_blk = g_lo; g_blk < g_hi; g_blk += 2) {
                        const int g_cnt = std::min(2, g_hi - g_blk);
                        const int t_start = g_blk * 8 - r0;
                        for (int d = 0; d < D; d += 16) {
                            const __m512 w0 = bf16_to_f32_16(taps_kd + d);
                            const __m512 w1 = bf16_to_f32_16(taps_kd + (size_t)D + d);
                            const __m512 w2 = bf16_to_f32_16(taps_kd + (size_t)2 * D + d);
                            const __m512 w3 = bf16_to_f32_16(taps_kd + (size_t)3 * D + d);
                            const __m512 w4 = bf16_to_f32_16(taps_kd + (size_t)4 * D + d);
                            const __m512 w5 = bf16_to_f32_16(taps_kd + (size_t)5 * D + d);
                            const __m512 w6 = bf16_to_f32_16(taps_kd + (size_t)6 * D + d);
                            auto load_bx = [&](int idx) -> __m512 {
                                if (idx < 0) return bf16_to_f32_16(hist_p + (size_t)(idx + H) * D + d);
                                const uint16_t* br = bcx_rows + (size_t)idx * 3 * D + d;
                                return round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(br), bf16_to_f32_16(br + 2 * D)));
                            };
                            __m512 s0 = load_bx(t_start - 6);
                            __m512 s1 = load_bx(t_start - 5);
                            __m512 s2 = load_bx(t_start - 4);
                            __m512 s3 = load_bx(t_start - 3);
                            __m512 s4 = load_bx(t_start - 2);
                            __m512 s5 = load_bx(t_start - 1);
                            const size_t tile_off = (size_t)(d / 8) * lfm3_acc16::TILE_BYTES;
                            for (int gi = 0; gi < g_cnt; gi++) {
                                uint8_t* tile0 = P.x_bfp.data() + (size_t)(g_blk + gi) * grp_bytes + tile_off;
                                const int tg = t_start + gi * 8;
                                for (int r = 0; r < 8; r++) {
                                    const uint16_t* br = bcx_rows + (size_t)(tg + r) * 3 * D + d;
                                    const __m512 s6 = round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(br), bf16_to_f32_16(br + 2 * D)));
                                    __m512 acc = _mm512_mul_ps(w0, s0);
                                    acc = _mm512_fmadd_ps(w1, s1, acc);
                                    acc = _mm512_fmadd_ps(w2, s2, acc);
                                    acc = _mm512_fmadd_ps(w3, s3, acc);
                                    acc = _mm512_fmadd_ps(w4, s4, acc);
                                    acc = _mm512_fmadd_ps(w5, s5, acc);
                                    acc = _mm512_fmadd_ps(w6, s6, acc);
                                    __m512 yv = round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(br + D), round_bf16_f32_16(acc)));
                                    uint8_t* d0 = tile0 + (size_t)r * 9;
                                    lfm3_acc16::pack16_f32(yv, d0, d0 + lfm3_acc16::TILE_BYTES);
                                    s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6;
                                }
                            }
                        }
                    }
                } else {
                    for (int grp = g_lo; grp < g_hi; grp++) {
                        uint8_t* gd = P.x_bfp.data() + (size_t)grp * grp_bytes;
                        const int row_base = grp * 8;
                        if (row_base + 8 <= r0 || row_base >= r0 + n) { std::memset(gd, 0, grp_bytes); continue; }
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
                    }
                }
            });
            // Update conv history (only last H = 6 rows of B*x, 24 KB) after half 1
            if (h == 1) {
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
            par_sync_range(P.x_bfp, (size_t)h * x_hbytes, x_hbytes, true, nth);
        };

        auto do_rope_kv_half = [&](uint32_t li, int h) {
            const lfm3_layer_weights& w = layers[li];
            const bool sliding = (w.kind == lfm3_block_kind::sliding_attention);
            const float* cos_tab = sliding ? cos_swa.data() : cos_full.data();
            const float* sin_tab = sliding ? sin_swa.data() : sin_full.data();
            const int row_s = h * HM, row_e = row_s + HM;
            const int t_s = std::max(0, row_s - r0), t_e = std::min(n, row_e - r0);
            if (t_s < t_e) {
                const uint16_t* qkv_rows = u16p(P.qkv.data()) + (size_t)r0 * QKV;
                uint16_t* q_dst = u16p(P.q.data()) + (size_t)r0 * DQ;
                uint16_t* kv = u16p(kv_cache[li].data());
                lfm3_acc16::prefill_pool().run(t_e - t_s, [&](int64_t a, int64_t b, int) {
                    for (int64_t ti = a; ti < b; ti++) {
                        const int t = t_s + (int)ti;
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
                            std::memcpy(kv + desc.kv_index(false, kh, s.L_begin + t, 0, ML), ktmp, (size_t)DH * sizeof(uint16_t));
                            std::memcpy(kv + desc.kv_index(true, kh, s.L_begin + t, 0, ML), v_src + (size_t)kh * DH, (size_t)DH * sizeof(uint16_t));
                        }
                    }
                });
                const size_t band_row_bytes = (size_t)(DK / 2) * sizeof(bf16);
                const size_t span = (size_t)(t_e - t_s) * band_row_bytes;
                for (uint32_t band = 0; band < 2; band++) {
                    kv_cache[li].sync_range_to_device_exact((desc.k_band_off(band, ML) + (size_t)(s.L_begin + t_s) * (DK / 2)) * sizeof(bf16), span);
                    kv_cache[li].sync_range_to_device_exact((desc.v_band_off(band, ML) + (size_t)(s.L_begin + t_s) * (DK / 2)) * sizeof(bf16), span);
                }
            }
            par_sync_range(P.q, (size_t)h * q_hbytes, q_hbytes, true, nth);
        };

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
            });
        };

        auto do_attn_gate_half = [&](int h) {
            const int row_s = h * HM, row_e = row_s + HM;
            const int g_s = row_s / 8, g_e = row_e / 8;
            const size_t grp_bytes = (size_t)(DQ / 8) * lfm3_acc16::TILE_BYTES;
            const uint16_t* mixer_full = u16p(P.mixer_out.data());
            lfm3_acc16::prefill_pool().run(g_e - g_s, [&](int64_t a, int64_t b, int) {
                for (int64_t gi = a; gi < b; gi++) {
                    const int grp = g_s + (int)gi;
                    uint8_t* gd = P.x_bfp.data() + (size_t)grp * grp_bytes;
                    const int row_base = grp * 8;
                    if (row_base + 8 <= r0 || row_base >= r0 + n) { std::memset(gd, 0, grp_bytes); continue; }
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
            });
            par_sync_range(P.x_bfp, (size_t)h * x_hbytes, x_hbytes, true, nth);
        };

        // Exact last-layer skip (FLM_PERF_GUIDE 3.2): layer L-1 (conv) has no KV cache and is not a DSpark tap layer;
        // only its last K=7 tokens affect conv_hist and only token n-1 affects logits.
        const uint32_t last_li = desc.num_hidden_layers - 1;
        const bool skip_last_npu = (std::getenv("LFM3_NO_LAST_LAYER_SKIP") == nullptr) &&
                                   (std::getenv("LFM3_DUMP_DIR") == nullptr) &&
                                   !layers[last_li].is_attn() &&
                                   (dspark_tap_slot((int)last_li) < 0) &&
                                   (n >= K);
        const uint32_t npu_layers = skip_last_npu ? last_li : desc.num_hidden_layers;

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
                                                       0, HM, r0, n, D, desc.eps);
            par_sync_range(P.x_bfp, 0, x_hbytes, true, nth);
            AC.ug_h0[li].start();          // Queue ug_h0 right behind o_h1 in HW FIFO (zero gap!)
            flm::npu::wait_for_completion(AC.o_h1[li], "o_h1");

            par_sync_range(P.o, o_hbytes, o_hbytes, false, nth);
            lfm3_acc16::post_res_and_norm_pack_x_range(P.x_bfp.data(), nullptr, res, u16p(P.o.data()),
                                                       u16p(w.post_operator_norm.data()), u16p(w.ffn_norm.data()),
                                                       HM, 2 * HM, r0, n, D, desc.eps);
            par_sync_range(P.x_bfp, x_hbytes, x_hbytes, true, nth);
            T.tick("o+post1_pipe");

            // Queue [up_gate[h1] + down[h0]] AND down[h1] right behind up_gate[h0] with zero host gap!
            if (P.use_runlist) {
                AC.ffn_rls_h1d0[li].execute();
                AC.d_h1[li].start();
                flm::npu::wait_for_completion(AC.ug_h0[li], "ug_h0");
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
                                                           0, HM, r0, n, D, desc.eps, tap_dst, (size_t)lfm3_dspark::kTapWidth);
                par_sync_range(P.x_bfp, 0, x_hbytes, true, nth);
                next_layer_h0 = wn.is_attn() ? &AC.qkv_h0[li + 1] : &AC.ci_h0[li + 1];
                next_layer_h1 = wn.is_attn() ? &AC.qkv_h1[li + 1] : &AC.ci_h1[li + 1];
                next_layer_h0->start();    // Queue next_layer h0 right behind down_h1 in HW FIFO (zero gap!)
                flm::npu::wait_for_completion(AC.d_h1[li], "down_h1");
                par_sync_range(P.o, o_hbytes, o_hbytes, false, nth);
                lfm3_acc16::post_res_and_norm_pack_x_range(P.x_bfp.data(), wn.is_attn() ? P.xr_host.data() : nullptr, res,
                                                           u16p(P.o.data()), u16p(w.post_ffn_norm.data()), u16p(wn.operator_norm.data()),
                                                           HM, 2 * HM, r0, n, D, desc.eps, tap_dst, (size_t)lfm3_dspark::kTapWidth);
                par_sync_range(P.x_bfp, x_hbytes, x_hbytes, true, nth);
                next_layer_h1->start();    // Queue next_layer h1 right behind h0 in HW FIFO (zero gap!)
            } else {
                const int t_s0 = std::max(0, 0 - r0), t_e0 = std::min(n, HM - r0);
                if (t_s0 < t_e0) {
                    rms_norm_residual_rows(res + (size_t)t_s0 * D, u16p(P.o.data()) + (size_t)(r0 + t_s0) * D,
                                           u16p(w.post_ffn_norm.data()), t_e0 - t_s0, D, desc.eps);
                    if (tap_dst)
                        for (int t = t_s0; t < t_e0; t++)
                            std::memcpy(tap_dst + (size_t)t * lfm3_dspark::kTapWidth, res + (size_t)t * D, (size_t)D * sizeof(uint16_t));
                }
                flm::npu::wait_for_completion(AC.d_h1[li], "down_h1");
                par_sync_range(P.o, o_hbytes, o_hbytes, false, nth);
                const int t_s1 = std::max(0, HM - r0), t_e1 = std::min(n, 2 * HM - r0);
                if (t_s1 < t_e1) {
                    rms_norm_residual_rows(res + (size_t)t_s1 * D, u16p(P.o.data()) + (size_t)(r0 + t_s1) * D,
                                           u16p(w.post_ffn_norm.data()), t_e1 - t_s1, D, desc.eps);
                    if (tap_dst)
                        for (int t = t_s1; t < t_e1; t++)
                            std::memcpy(tap_dst + (size_t)t * lfm3_dspark::kTapWidth, res + (size_t)t * D, (size_t)D * sizeof(uint16_t));
                }
            }
            dump_layer(li, res, n);
            T.tick("down+post2_pipe");
        }
        if (skip_last_npu) {
            // Run final conv layer on just the last K=7 tokens (updates conv_hist) and token n-1 (logits)
            const lfm3_layer_weights& wl = layers[last_li];
            const int tail_n = K;
            const int t0 = n - tail_n;
            std::vector<uint16_t> h_tail((size_t)tail_n * D);
            rms_norm_rows(h_tail.data(), res + (size_t)t0 * D, u16p(wl.operator_norm.data()), tail_n, D, desc.eps);
            std::vector<uint16_t> bcx_tail((size_t)tail_n * 3 * D);
            matmul(bcx_tail.data(), 3 * D, wl.conv_in, h_tail.data(), D, tail_n);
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
                matmul(o1.data(), D, wl.conv_out, y1.data(), D, 1);
                uint16_t* res_last = res + (size_t)(n - 1) * D;
                rms_norm_residual_rows(res_last, o1.data(), u16p(wl.post_operator_norm.data()), 1, D, desc.eps);
                rms_norm_vec(h1.data(), res_last, u16p(wl.ffn_norm.data()), D, desc.eps);
                ffn_block(wl, h1.data(), o1.data(), 1);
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
        lfm3_acc16::post_res_and_norm_pack_x(P.x_bfp.data(), nullptr, res, u16p(P.o.data()),
                                             u16p(w.post_operator_norm.data()), u16p(w.ffn_norm.data()),
                                             s.L_padded, r0, n, D, desc.eps, nth);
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
            lfm3_acc16::post_res_and_norm_pack_x(P.x_bfp.data(), wn.is_attn() ? P.xr_host.data() : nullptr, res,
                                                 u16p(P.o.data()), u16p(w.post_ffn_norm.data()), u16p(wn.operator_norm.data()),
                                                 s.L_padded, r0, n, D, desc.eps, nth, tap_dst, (size_t)lfm3_dspark::kTapWidth);
            T.tick("post2_cpu");
            par_sync_to(P.x_bfp, x_bfp_bytes, nth);
            dump_layer(li, res, n);
            T.tick("sync_x");
        } else {
            rms_norm_residual_rows(res, u16p(P.o.data()) + (size_t)r0 * D, u16p(w.post_ffn_norm.data()), n, D, desc.eps);
            if (tap_slot >= 0) record_dspark_tap(tap_slot, res, n);
            dump_layer(li, res, n);
            T.tick("post2_cpu");
        }
    }
    this->ctx += n;
    if (capture_taps) spec->tap_length = ctx;
    note_context();
    if (!want_logits) { T.print(n); return buffer<bf16>(); }

    std::vector<uint16_t> last(D);
    rms_norm_vec(last.data(), &res[(size_t)(n - 1) * D], u16p(final_norm.data()), D, desc.eps);
    buffer<bf16> logits(desc.vocab_size);
    matmul(u16p(logits.data()), desc.vocab_size, lm_head, last.data(), D, 1);
    T.tick("lm_head(host)");
    T.print(n);
    return logits;
}
