// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1_npu.cpp
/// \brief d1_npu: the d1 prompt pass. Rows: every sequence starts at a 128-aligned row and takes ceil128(n) rows;
///        the total is padded to 512 (the matmul's round). The linears run on the NPU in chunks of at most
///        CHUNK rows (mm.xclbin, bf16 weights packed to bfp16 tiles at load); attention runs per sequence
///        (attn.xclbin: the set mask on full layers, the 256 window on sliding layers); the host keeps the fp32
///        residual and does the norms, the conv, q/k norm + RoPE, the attention gate and the bfp16 packing.
///        With d1.switches in the xclbin folder the attention runs in mm.xclbin's context instead, switched to and
///        from with control packets (d1_launch.hpp).
#include "models/d1/d1_npu.hpp"
#include "lfm3_model_def.hpp"
#include "d1_acc16.hpp"
#include "d1_attn_seq.hpp"
#include "d1_launch.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <list>
#include <map>
#include <stdexcept>
#include <string>

using namespace lfm3_cpu;

namespace {

constexpr uint32_t CHUNK = 4096;   // rows per matmul call (bounds the y / hidden-channel buffers)

// ---- AVX-512 row helpers ----
inline __m512 ld_bf(const uint16_t* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
}
/// 16 floats -> bf16, round to nearest even
inline void st_bf(uint16_t* p, __m512 v) {
    __m512i u = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    u = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    _mm256_storeu_si256((__m256i*)p, _mm512_cvtepi32_epi16(_mm512_srli_epi32(u, 16)));
}
inline float sum_sq_f32(const float* x, int n) {
    __m512 s = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) { const __m512 v = _mm512_loadu_ps(x + i); s = _mm512_fmadd_ps(v, v, s); }
    return _mm512_reduce_add_ps(s);
}
inline float sum_sq_bf(const uint16_t* x, int n) {
    __m512 s = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) { const __m512 v = ld_bf(x + i); s = _mm512_fmadd_ps(v, v, s); }
    return _mm512_reduce_add_ps(s);
}
/// y = bf16(w * x * rsqrt(mean(x^2) + eps)), x fp32
inline void norm_f32_to_bf(uint16_t* y, const float* x, const float* w, int n, float eps) {
    const __m512 r = _mm512_set1_ps(1.0f / std::sqrt(sum_sq_f32(x, n) / (float)n + eps));
    for (int i = 0; i < n; i += 16)
        st_bf(y + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), r), _mm512_loadu_ps(w + i)));
}
/// x += w * y * rsqrt(mean(y^2) + eps), y bf16
inline void add_norm_bf(float* x, const uint16_t* y, const float* w, int n, float eps) {
    const __m512 r = _mm512_set1_ps(1.0f / std::sqrt(sum_sq_bf(y, n) / (float)n + eps));
    for (int i = 0; i < n; i += 16)
        _mm512_storeu_ps(x + i, _mm512_fmadd_ps(_mm512_mul_ps(ld_bf(y + i), r), _mm512_loadu_ps(w + i), _mm512_loadu_ps(x + i)));
}
inline float dot_bf_f32(const uint16_t* a, const float* w, int n) {
    __m512 s = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) s = _mm512_fmadd_ps(ld_bf(a + i), _mm512_loadu_ps(w + i), s);
    return _mm512_reduce_add_ps(s);
}
/// one head of 128: rmsnorm (weight w) then RoPE on pairs (i, i + 64) with cos / sin [64], bf16 out
inline void norm_rope_head(uint16_t* y, const uint16_t* x, const float* w, const float* cs, const float* sn, float eps) {
    const __m512 r = _mm512_set1_ps(1.0f / std::sqrt(sum_sq_bf(x, 128) / 128.0f + eps));
    for (int i = 0; i < 64; i += 16) {
        const __m512 a = _mm512_mul_ps(_mm512_mul_ps(ld_bf(x + i), r), _mm512_loadu_ps(w + i));
        const __m512 b = _mm512_mul_ps(_mm512_mul_ps(ld_bf(x + 64 + i), r), _mm512_loadu_ps(w + 64 + i));
        const __m512 c = _mm512_loadu_ps(cs + i), s = _mm512_loadu_ps(sn + i);
        st_bf(y + i, _mm512_fnmadd_ps(b, s, _mm512_mul_ps(a, c)));
        st_bf(y + 64 + i, _mm512_fmadd_ps(a, s, _mm512_mul_ps(b, c)));
    }
}

struct stage_timer {
    bool on = std::getenv("D1_PROFILE") != nullptr;
    std::vector<std::pair<std::string, double>> acc;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    void start() { acc.clear(); t0 = std::chrono::steady_clock::now(); }
    void tick(const char* name) {
        if (!on) return;
        const auto now = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - t0).count();
        t0 = now;
        for (auto& a : acc) if (a.first == name) { a.second += ms; return; }
        acc.emplace_back(name, ms);
    }
    void print(int rows, int tokens) {
        if (!on) return;
        double tot = 0;
        for (auto& a : acc) tot += a.second;
        std::fprintf(stderr, "d1 profile (%d tokens, %d rows, %.1f ms):", tokens, rows, tot);
        for (auto& a : acc) std::fprintf(stderr, "  %s %.2f", a.first.c_str(), a.second);
        std::fprintf(stderr, "\n");
    }
};

void load_bf16(Q4NX& q4nx, buffer<bf16>& b, const std::string& name, size_t n) {
    q4nx.load_weights(b, name);
    if (b.size() != n)
        throw std::runtime_error("d1_npu: tensor " + name + " has " + std::to_string(b.size()) + " elements, expected " + std::to_string(n));
}

std::vector<float> to_f32(const buffer<bf16>& b) {
    std::vector<float> v(b.size());
    const uint16_t* p = u16p(b.data());
    for (size_t i = 0; i < v.size(); i++) v[i] = bf2f(p[i]);
    return v;
}

} // namespace

enum d1_mm_kind { MM_QKV, MM_CONV_IN, MM_O, MM_GLU, MM_DOWN };

struct d1_npu::Impl {
    LM_Config config;
    lfm3_desc desc;
    npu_xclbin_manager* npu;
    int max_len;
    uint32_t D, DH, NH, NKV, I;

    npu_app_manager* mm_mgr = nullptr;
    npu_app_manager* attn_mgr = nullptr;   // mm_mgr on the switches
    npu_app bo_maker;
    d1_launch ll{{"cold_mm", "mm_then_attn", "attn_then_mm"}, "D1"};

    struct layer {
        lfm3_block_kind kind;
        buffer<uint8_t> w_in, w_o, w_glu, w_down;          // packed bf16 weights (bfp16 tiles)
        std::vector<float> op_norm, post_op_norm, ffn_norm, post_ffn_norm;
        std::vector<float> q_norm, k_norm, gate;           // attention: [128], [128], [heads][D]
        std::vector<float> taps;                           // conv: [K][D] (tap-major)
    };
    std::vector<layer> layers;
    buffer<bf16> emb;
    std::vector<float> final_norm;

    // device buffers (grown on demand)
    size_t cap_rows = 0;
    buffer<uint8_t> xp;                 // bfp16 x [rows][D]
    buffer<bf16> y_in, y_o;             // matmul outputs of one chunk: [CHUNK][6144], [CHUNK][D]
    buffer<uint8_t> hid;                // the GLU's bfp16 hidden channels of one chunk
    buffer<bf16> q, o, kv;              // attention: q / o [rows][heads x 128]; per sequence K [Lp][512] then V [Lp][512]

    // host
    std::vector<float> X;               // residual fp32 [rows][D]
    std::vector<uint16_t> H;            // bf16 [rows][D]: the normed input of the mixer / the next matmul's x
    std::vector<float> BX;              // conv B * x [rows][D]
    std::vector<float> G;               // attention gate [rows][heads]
    std::vector<float> rope_cos[2], rope_sin[2];   // [pos][64] per kind (0 full, 1 sliding)
    int rope_len = 0;

    std::map<std::pair<int, uint32_t>, npu_app> mm_apps;
    std::map<uint32_t, npu_app> swa_apps;
    struct set_entry { std::vector<int> key; npu_app app; };
    std::list<set_entry> set_apps;      // most recent first
    stage_timer T;

    Impl(LM_Config c, npu_xclbin_manager* n, int ml) : config(c), npu(n), max_len(ml) {
        desc.build(config);
        D = desc.D; DH = desc.DH; NH = desc.num_heads; NKV = desc.num_kv_heads; I = desc.intermediate_size;
        if (D != 2048 || DH != 128 || NH != 16 || NKV != 4 || I % 256 || desc.conv_kernel != 7)
            throw std::runtime_error("d1_npu: unsupported shape");
        const std::string dir = utils::path_join(config.exec_path, "xclbins", config.model_name);
        const char* xd = std::getenv("D1_XCLBIN_DIR");
        const std::string d = xd ? std::string(xd) : dir;
        mm_mgr = npu->register_xclbin(utils::path_join(d, "mm.xclbin"));
        // d1.switches (FLM_Xclbin/LiquidAI/d1_switches, built against this mm.xclbin): the attention runs in mm's
        // context; runlists need preemption off
        if (!npu->is_preemption_enabled() && ll.ensure(mm_mgr, utils::path_join(d, "d1.switches"))) {
            header_print("d1", "attention shares the mm hardware context (control-packet switches)");
            attn_mgr = mm_mgr;
        } else {
            attn_mgr = npu->register_xclbin(utils::path_join(d, "attn.xclbin"));
        }
        bo_maker = mm_mgr->create_app();
        layers.resize(desc.num_hidden_layers);
        for (uint32_t i = 0; i < desc.num_hidden_layers; i++) layers[i].kind = desc.kinds[i];
        y_in = bo_maker.create_bo_buffer<bf16>((size_t)CHUNK * 3 * D);
        y_o = bo_maker.create_bo_buffer<bf16>((size_t)CHUNK * D);
        hid = bo_maker.create_bo_buffer<uint8_t>(d1_acc16::hid_bytes(CHUNK, I));
    }

    void grow(size_t rows) {
        if (rows <= cap_rows) return;
        size_t c = std::max<size_t>(cap_rows ? cap_rows : 2048, 2048);
        while (c < rows) c *= 2;
        cap_rows = c;
        xp = bo_maker.create_bo_buffer<uint8_t>(d1_acc16::x_bytes(c, D));
        q = bo_maker.create_bo_buffer<bf16>(c * NH * DH);
        o = bo_maker.create_bo_buffer<bf16>(c * NH * DH);
        kv = bo_maker.create_bo_buffer<bf16>(c * 2 * NKV * DH);
        X.assign(c * D, 0.0f);
        H.assign(c * D, 0);
        BX.assign(c * D, 0.0f);
        G.assign(c * NH, 0.0f);
    }

    void ensure_rope(int len) {
        if (len <= rope_len) return;
        for (int k = 0; k < 2; k++) {
            const std::vector<float>& inv = k == 0 ? desc.inv_freq_full : desc.inv_freq_sliding;
            rope_cos[k].resize((size_t)len * 64);
            rope_sin[k].resize((size_t)len * 64);
            for (int p = rope_len; p < len; p++)
                for (int i = 0; i < 64; i++) {
                    const float a = (float)p * inv[i];
                    rope_cos[k][(size_t)p * 64 + i] = std::cos(a);
                    rope_sin[k][(size_t)p * 64 + i] = std::sin(a);
                }
        }
        rope_len = len;
    }

    // ---- weights ----
    void load_weights(Q4NX& q4nx) {
        q4nx.load_weights(emb, "model.token_embd.weight");
        if (emb.size() != (size_t)desc.vocab_size * D) throw std::runtime_error("d1_npu: embedding size");
        auto f32 = [&](const std::string& name, size_t n) {
            buffer<bf16> b;
            load_bf16(q4nx, b, name, n);
            return to_f32(b);
        };
        auto bf = [&](const std::string& name, size_t n) {
            buffer<bf16> b;
            load_bf16(q4nx, b, name, n);
            return b;
        };
        final_norm = f32("model.embedding_norm.weight", D);
        auto pack = [&](buffer<uint8_t>& dst, uint32_t Din, uint32_t Dout, auto&& w) {
            dst = bo_maker.create_bo_buffer<uint8_t>(d1_acc16::w16_bytes(Din, Dout));
            d1_acc16::pack_w16(dst.data(), w, Din, Dout);
            dst.sync_to_device();
        };
        for (uint32_t l = 0; l < layers.size(); l++) {
            layer& L = layers[l];
            const std::string p = "model.layers." + std::to_string(l) + ".";
            L.op_norm = f32(p + "operator_norm.weight", D);
            L.post_op_norm = f32(p + "post_operator_norm.weight", D);
            L.ffn_norm = f32(p + "ffn_norm.weight", D);
            L.post_ffn_norm = f32(p + "post_ffn_norm.weight", D);
            if (L.kind == lfm3_block_kind::conv) {
                buffer<bf16> win = bf(p + "conv.in_proj.weight", (size_t)3 * D * D);
                pack(L.w_in, D, 3 * D, [&](uint32_t r, uint32_t k) { return u16p(win.data()) + (size_t)r * D + k; });
                buffer<bf16> wo = bf(p + "conv.out_proj.weight", (size_t)D * D);
                pack(L.w_o, D, D, [&](uint32_t r, uint32_t k) { return u16p(wo.data()) + (size_t)r * D + k; });
                const std::vector<float> c = f32(p + "conv.conv.weight", (size_t)D * 7);
                L.taps.resize((size_t)7 * D);
                for (uint32_t d = 0; d < D; d++)
                    for (int k = 0; k < 7; k++) L.taps[(size_t)k * D + d] = c[(size_t)d * 7 + k];
            } else {
                const size_t DQ = (size_t)NH * DH, DK = (size_t)NKV * DH;
                buffer<bf16> wq = bf(p + "self_attn.q_proj.weight", DQ * D);
                buffer<bf16> wk = bf(p + "self_attn.k_proj.weight", DK * D);
                buffer<bf16> wv = bf(p + "self_attn.v_proj.weight", DK * D);
                pack(L.w_in, D, (uint32_t)(DQ + 2 * DK), [&](uint32_t r, uint32_t k) {
                    const uint16_t* m = r < DQ ? u16p(wq.data()) : r < DQ + DK ? u16p(wk.data()) : u16p(wv.data());
                    const size_t rr = r < DQ ? r : r < DQ + DK ? r - DQ : r - DQ - DK;
                    return m + rr * D + k;
                });
                buffer<bf16> wo = bf(p + "self_attn.o_proj.weight", (size_t)D * DQ);
                pack(L.w_o, (uint32_t)DQ, D, [&](uint32_t r, uint32_t k) { return u16p(wo.data()) + (size_t)r * DQ + k; });
                L.q_norm = f32(p + "self_attn.q_norm.weight", DH);
                L.k_norm = f32(p + "self_attn.k_norm.weight", DH);
                L.gate = f32(p + "self_attn.gate_proj.weight", (size_t)NH * D);
            }
            buffer<bf16> w1 = bf(p + "feed_forward.w1.weight", (size_t)I * D);
            buffer<bf16> w3 = bf(p + "feed_forward.w3.weight", (size_t)I * D);
            pack(L.w_glu, D, 2 * I, [&](uint32_t r, uint32_t k) {
                const auto [is_gate, ch] = d1_acc16::glu_row(r);
                return u16p(is_gate ? w1.data() : w3.data()) + (size_t)ch * D + k;
            });
            buffer<bf16> w2 = bf(p + "feed_forward.w2.weight", (size_t)D * I);
            pack(L.w_down, I, D, [&](uint32_t r, uint32_t k) { return u16p(w2.data()) + (size_t)r * I + k; });
        }
    }

    // ---- NPU calls ----
    npu_app& mm_app(int kind, uint32_t rows) {
        auto it = mm_apps.find({kind, rows});
        if (it != mm_apps.end()) return it->second;
        npu_app& a = mm_apps.emplace(std::make_pair(kind, rows), mm_mgr->create_app()).first->second;
        switch (kind) {
            case MM_QKV:     d1_acc16::gen_mm(a.seq(), rows, D, NH * DH + 2 * NKV * DH, 0, 0, 0); break;
            case MM_CONV_IN: d1_acc16::gen_mm(a.seq(), rows, D, 3 * D, 0, 0, 0); break;
            case MM_O:       d1_acc16::gen_mm(a.seq(), rows, D, D, 0, 0, 0); break;
            case MM_GLU:     d1_acc16::gen_mm(a.seq(), rows, D, 2 * I, 0, 0, 5); break;
            case MM_DOWN:    d1_acc16::gen_mm(a.seq(), rows, I, D, 0, 0, 0, 0, 0, true); break;
        }
        return a;
    }

    /// rows [c0, c0 + rows) of xp through w into y (y at element 0: one chunk)
    void mm(int kind, buffer<uint8_t>& w, bytes& y, uint32_t c0, uint32_t rows) {
        npu_app& a = mm_app(kind, rows);
        if (kind == MM_DOWN) {
            a(y, hid, w);
        } else {
            const size_t off = d1_acc16::x_bytes(c0, D);
            xp.sync_range_to_device_exact(off, d1_acc16::x_bytes(rows, D));
            a(y, bound_arg{&xp, off}, w);
        }
    }

    npu_app& attn_app(uint32_t Lp, bool sliding, const d1_attn::set_pack* set) {
        if (sliding) {
            auto it = swa_apps.find(Lp);
            if (it != swa_apps.end()) return it->second;
            npu_app& a = swa_apps.emplace(Lp, attn_mgr->create_app()).first->second;
            d1_attn::gen_seq(a.seq(), 0, Lp, (int)Lp, (int)desc.sliding_window, true);
            return a;
        }
        std::vector<int> key = {(int)Lp, set->n, set->ng};
        for (int g = 0; g <= set->ng; g++) key.push_back(set->e[g]);
        for (auto it = set_apps.begin(); it != set_apps.end(); ++it)
            if (it->key == key) {
                set_apps.splice(set_apps.begin(), set_apps, it);
                return set_apps.front().app;
            }
        if (set_apps.size() >= 32) set_apps.pop_back();
        set_apps.push_front(set_entry{key, attn_mgr->create_app()});
        npu_app& a = set_apps.front().app;
        d1_attn::gen_seq(a.seq(), 0, Lp, (int)Lp, 0, false, set);
        return a;
    }

    // ---- the pass ----
    struct seq_rows { uint32_t r0, n, Lp; d1_attn::set_pack set; };

    std::vector<std::vector<buffer<bf16>>> run(const std::vector<d1_sequence>& seqs) {
        // warm switches need the array to themselves from the first layer to the last (d1_launch.hpp)
        d1_array_lock array(ll.ready);
        T.start();
        std::vector<seq_rows> S(seqs.size());
        uint32_t R = 0;
        int longest = 0;
        for (size_t b = 0; b < seqs.size(); b++) {
            const d1_sequence& s = seqs[b];
            const int n = (int)s.ids.size();
            if (n < 1 || n > max_len) throw std::invalid_argument("d1_npu: sequence length out of range");
            seq_rows& sr = S[b];
            sr.r0 = R; sr.n = (uint32_t)n; sr.Lp = (uint32_t)((n + 127) / 128 * 128);
            sr.set.n = n;
            if (s.edges.empty()) {
                sr.set.ng = 1; sr.set.e[0] = 0; sr.set.e[1] = n;
            } else {
                const int ng = (int)s.edges.size() - 1;
                if (ng < 1 || ng > 16 || s.edges[0] < 0 || s.edges.back() > n)
                    throw std::invalid_argument("d1_npu: bad question edges");
                sr.set.ng = ng;
                for (int g = 0; g <= ng; g++) {
                    if (g && s.edges[g] < s.edges[g - 1]) throw std::invalid_argument("d1_npu: edges must not decrease");
                    sr.set.e[g] = s.edges[g];
                }
            }
            if (s.embeds && (s.embed_pos < 0 || s.embed_rows < 0 || s.embed_pos + s.embed_rows > n))
                throw std::invalid_argument("d1_npu: embedding rows out of range");
            R += sr.Lp;
            longest = std::max(longest, n);
        }
        const uint32_t Rp = (R + 511) / 512 * 512;
        grow(Rp);
        ensure_rope(longest);
        // per row: its sequence (-1: padding) and position
        std::vector<int> row_seq(Rp, -1), row_pos(Rp, 0);
        for (size_t b = 0; b < S.size(); b++)
            for (uint32_t p = 0; p < S[b].Lp; p++) { row_seq[S[b].r0 + p] = (int)b; row_pos[S[b].r0 + p] = (int)p; }
        auto real = [&](uint32_t r) { return row_seq[r] >= 0 && (uint32_t)row_pos[r] < S[row_seq[r]].n; };
        const int nt = host_threads();

        // embeddings
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int r = 0; r < (int)Rp; r++) {
            float* x = &X[(size_t)r * D];
            if (!real(r)) { std::fill(x, x + D, 0.0f); continue; }
            const d1_sequence& s = seqs[row_seq[r]];
            const int p = row_pos[r];
            const uint16_t* src;
            if (s.embeds && p >= s.embed_pos && p < s.embed_pos + s.embed_rows)
                src = u16p(s.embeds) + (size_t)(p - s.embed_pos) * D;
            else
                src = u16p(emb.data()) + (size_t)s.ids[p] * D;
            for (uint32_t i = 0; i < D; i++) x[i] = bf2f(src[i]);
        }
        // H = norm(X) of layer 0, packed
        norm_pack(Rp, real, layers[0].op_norm);
        T.tick("embed+norm");

        for (uint32_t l = 0; l < layers.size(); l++) {
            layer& L = layers[l];
            const bool last = l + 1 == layers.size();
            if (L.kind == lfm3_block_kind::conv) conv_mixer(L, S, Rp, row_seq, row_pos, real, nt);
            else attn_mixer(L, S, Rp, row_seq, row_pos, real, nt);
            // o / out_proj, post-mixer norm + residual + ffn norm
            for (uint32_t c0 = 0; c0 < Rp; c0 += CHUNK) {
                const uint32_t rows = std::min(CHUNK, Rp - c0);
                mm(MM_O, L.w_o, y_o, c0, rows);
                y_o.sync_range_from_device_exact(0, (size_t)rows * D * 2);
                T.tick(L.kind == lfm3_block_kind::conv ? "mm_o" : "mm_o_attn");
                #pragma omp parallel for num_threads(nt) schedule(static)
                for (int g = 0; g < (int)rows / 8; g++) {
                    for (uint32_t r = c0 + 8 * g; r < c0 + 8 * g + 8; r++) {
                        uint16_t* h = &H[(size_t)r * D];
                        if (!real(r)) { std::fill(h, h + D, (uint16_t)0); continue; }
                        float* x = &X[(size_t)r * D];
                        add_norm_bf(x, u16p(y_o.data()) + (size_t)(r - c0) * D, L.post_op_norm.data(), D, desc.eps);
                        norm_f32_to_bf(h, x, L.ffn_norm.data(), D, desc.eps);
                    }
                    d1_acc16::pack_group(xp.data() + d1_acc16::x_bytes(c0 + 8 * g, D), &H[(size_t)(c0 + 8 * g) * D], D, D);
                }
                T.tick("post_mix");
            }
            // feed forward
            for (uint32_t c0 = 0; c0 < Rp; c0 += CHUNK) {
                const uint32_t rows = std::min(CHUNK, Rp - c0);
                mm(MM_GLU, L.w_glu, hid, c0, rows);
                T.tick("mm_glu");
                mm(MM_DOWN, L.w_down, y_o, c0, rows);
                y_o.sync_range_from_device_exact(0, (size_t)rows * D * 2);
                T.tick("mm_down");
                const std::vector<float>* next = last ? nullptr : &layers[l + 1].op_norm;
                #pragma omp parallel for num_threads(nt) schedule(static)
                for (int g = 0; g < (int)rows / 8; g++) {
                    for (uint32_t r = c0 + 8 * g; r < c0 + 8 * g + 8; r++) {
                        uint16_t* h = &H[(size_t)r * D];
                        if (!real(r)) { std::fill(h, h + D, (uint16_t)0); continue; }
                        float* x = &X[(size_t)r * D];
                        add_norm_bf(x, u16p(y_o.data()) + (size_t)(r - c0) * D, L.post_ffn_norm.data(), D, desc.eps);
                        if (next) norm_f32_to_bf(h, x, next->data(), D, desc.eps);
                    }
                    if (next)
                        d1_acc16::pack_group(xp.data() + d1_acc16::x_bytes(c0 + 8 * g, D), &H[(size_t)(c0 + 8 * g) * D], D, D);
                }
                T.tick("post_ffn");
            }
        }

        std::vector<std::vector<buffer<bf16>>> out(seqs.size());
        for (size_t b = 0; b < seqs.size(); b++) {
            std::vector<int> rows = seqs[b].rows;
            if (rows.empty()) rows.push_back((int)S[b].n - 1);
            for (int p : rows) {
                if (p < 0 || p >= (int)S[b].n) throw std::invalid_argument("d1_npu: row out of range");
                buffer<bf16> v(D);
                norm_f32_to_bf(u16p(v.data()), &X[(size_t)(S[b].r0 + p) * D], final_norm.data(), D, desc.eps);
                out[b].push_back(std::move(v));
            }
        }
        T.tick("final");
        T.print((int)Rp, (int)R);
        return out;
    }

    /// H = bf16(norm(X)) of every real row (zero elsewhere), packed into xp
    template <typename F>
    void norm_pack(uint32_t Rp, F&& real, const std::vector<float>& w) {
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (int g = 0; g < (int)Rp / 8; g++) {
            for (uint32_t r = 8u * g; r < 8u * g + 8; r++) {
                uint16_t* h = &H[(size_t)r * D];
                if (real(r)) norm_f32_to_bf(h, &X[(size_t)r * D], w.data(), D, desc.eps);
                else std::fill(h, h + D, (uint16_t)0);
            }
            d1_acc16::pack_group(xp.data() + d1_acc16::x_bytes(8 * g, D), &H[(size_t)8 * g * D], D, D);
        }
    }

    template <typename F>
    void conv_mixer(layer& L, const std::vector<seq_rows>& S, uint32_t Rp, const std::vector<int>& row_seq,
                    const std::vector<int>& row_pos, F&& real, int nt) {
        const uint32_t W = 3 * D;
        for (uint32_t c0 = 0; c0 < Rp; c0 += CHUNK) {
            const uint32_t rows = std::min(CHUNK, Rp - c0);
            mm(MM_CONV_IN, L.w_in, y_in, c0, rows);
            y_in.sync_range_from_device_exact(0, (size_t)rows * W * 2);
            T.tick("mm_in");
            const uint16_t* y = u16p(y_in.data());
            // B * x
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int i = 0; i < (int)rows; i++) {
                const uint32_t r = c0 + i;
                if (!real(r)) continue;
                const uint16_t* row = y + (size_t)i * W;
                float* bx = &BX[(size_t)r * D];
                for (uint32_t d = 0; d < D; d += 16)
                    _mm512_storeu_ps(bx + d, _mm512_mul_ps(ld_bf(row + d), ld_bf(row + 2 * D + d)));
            }
            // causal conv over the sequence (zero before its start), times C, packed
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int g = 0; g < (int)rows / 8; g++) {
                for (uint32_t r = c0 + 8 * g; r < c0 + 8 * g + 8; r++) {
                    uint16_t* h = &H[(size_t)r * D];
                    if (!real(r)) { std::fill(h, h + D, (uint16_t)0); continue; }
                    const int p = row_pos[r];
                    const uint16_t* C = y + (size_t)(r - c0) * W + D;
                    for (uint32_t d = 0; d < D; d += 16) {
                        __m512 acc = _mm512_setzero_ps();
                        for (int k = 0; k < 7; k++) {
                            const int t = p - 6 + k;
                            if (t < 0) continue;
                            acc = _mm512_fmadd_ps(_mm512_loadu_ps(&L.taps[(size_t)k * D + d]),
                                                  _mm512_loadu_ps(&BX[(size_t)(r - 6 + k) * D + d]), acc);
                        }
                        st_bf(h + d, _mm512_mul_ps(acc, ld_bf(C + d)));
                    }
                }
                d1_acc16::pack_group(xp.data() + d1_acc16::x_bytes(c0 + 8 * g, D), &H[(size_t)(c0 + 8 * g) * D], D, D);
            }
            T.tick("conv");
        }
        (void)S; (void)row_seq;
    }

    template <typename F>
    void attn_mixer(layer& L, const std::vector<seq_rows>& S, uint32_t Rp, const std::vector<int>& row_seq,
                    const std::vector<int>& row_pos, F&& real, int nt) {
        const uint32_t DQ = NH * DH, DK = NKV * DH, W = DQ + 2 * DK;
        const int kind = L.kind == lfm3_block_kind::full_attention ? 0 : 1;
        uint16_t* qh = u16p(q.data());
        uint16_t* kvh = u16p(kv.data());
        // K / V of sequence b at kv element 2 r0 DK (K [Lp][DK], then V [Lp][DK])
        for (uint32_t c0 = 0; c0 < Rp; c0 += CHUNK) {
            const uint32_t rows = std::min(CHUNK, Rp - c0);
            mm(MM_QKV, L.w_in, y_in, c0, rows);
            y_in.sync_range_from_device_exact(0, (size_t)rows * W * 2);
            T.tick("mm_qkv");
            const uint16_t* y = u16p(y_in.data());
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int i = 0; i < (int)rows; i++) {
                const uint32_t r = c0 + i;
                const int b = row_seq[r];
                uint16_t* qr = qh + (size_t)r * DQ;
                if (b < 0) { std::fill(qr, qr + DQ, (uint16_t)0); continue; }
                const seq_rows& s = S[b];
                const int p = row_pos[r];
                uint16_t* kr = kvh + (size_t)2 * s.r0 * DK + (size_t)p * DK;
                uint16_t* vr = kr + (size_t)s.Lp * DK;
                if ((uint32_t)p >= s.n) {
                    std::fill(qr, qr + DQ, (uint16_t)0);
                    std::fill(kr, kr + DK, (uint16_t)0);
                    std::fill(vr, vr + DK, (uint16_t)0);
                    continue;
                }
                const uint16_t* row = y + (size_t)i * W;
                const float* cs = &rope_cos[kind][(size_t)p * 64];
                const float* sn = &rope_sin[kind][(size_t)p * 64];
                for (uint32_t h = 0; h < NH; h++) norm_rope_head(qr + h * DH, row + h * DH, L.q_norm.data(), cs, sn, desc.eps);
                for (uint32_t h = 0; h < NKV; h++) norm_rope_head(kr + h * DH, row + DQ + h * DH, L.k_norm.data(), cs, sn, desc.eps);
                std::memcpy(vr, row + DQ + DK, DK * 2);
                // the gate reads the mixer's normed input
                const uint16_t* hr = &H[(size_t)r * D];
                for (uint32_t h = 0; h < NH; h++) G[(size_t)r * NH + h] = sigmoidf(dot_bf_f32(hr, &L.gate[(size_t)h * D], D));
            }
            T.tick("qk_rope_gate");
        }
        uint32_t R = 0;
        for (auto& s : S) R = std::max(R, s.r0 + s.Lp);
        q.sync_range_to_device_exact(0, (size_t)R * DQ * 2);
        kv.sync_range_to_device_exact(0, (size_t)R * 2 * DK * 2);
        T.tick("attn_sync");
#if !defined(FLM_USE_HRX)
        // on the switches the sequences' runs go into windows (cold_mm, mm_then_attn, runs, attn_then_mm) of at
        // most 16 runs: set_apps evicts only past its 32 most recent, so no app of a pending window dies
        std::vector<d1_launch::hop> hops(1);
        hops[0].to = "mm_then_attn";
        auto flush = [&]() {
            if (hops[0].runs.empty()) return;
            ll.window(mm_mgr, hops, "attn_then_mm");
            hops[0].runs.clear();
            T.tick(kind == 0 ? "attn_set" : "attn_swa");
        };
#endif
        for (const seq_rows& s : S) {
            npu_app& a = attn_app(s.Lp, kind == 1, &s.set);
            T.tick("attn_seq");
            const bound_arg ob{&o, (size_t)s.r0 * DQ * 2}, qb{&q, (size_t)s.r0 * DQ * 2}, kb{&kv, (size_t)2 * s.r0 * DK * 2};
#if !defined(FLM_USE_HRX)
            if (ll.ready) {
                hops[0].runs.push_back(a.create_run(ob, qb, kb));
                if (hops[0].runs.size() == 16) flush();
                continue;
            }
#endif
            a(ob, qb, kb);
            T.tick(kind == 0 ? "attn_set" : "attn_swa");
        }
#if !defined(FLM_USE_HRX)
        flush();
#endif
        o.sync_range_from_device_exact(0, (size_t)R * DQ * 2);
        const uint16_t* oh = u16p(o.data());
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int g = 0; g < (int)Rp / 8; g++) {
            for (uint32_t r = 8u * g; r < 8u * g + 8; r++) {
                uint16_t* h = &H[(size_t)r * D];
                if (!real(r)) { std::fill(h, h + D, (uint16_t)0); continue; }
                for (uint32_t hd = 0; hd < NH; hd++) {
                    const __m512 gv = _mm512_set1_ps(G[(size_t)r * NH + hd]);
                    for (uint32_t i = 0; i < DH; i += 16)
                        st_bf(h + hd * DH + i, _mm512_mul_ps(ld_bf(oh + (size_t)r * DQ + hd * DH + i), gv));
                }
            }
            d1_acc16::pack_group(xp.data() + d1_acc16::x_bytes(8 * g, D), &H[(size_t)8 * g * D], D, D);
        }
        T.tick("o_gate");
    }
};

d1_npu::d1_npu(LM_Config config, npu_xclbin_manager* npu_instance, int max_length)
    : _impl(new Impl(config, npu_instance, max_length)) {}
d1_npu::~d1_npu() { delete _impl; }
void d1_npu::load_weights(Q4NX& q4nx) { _impl->load_weights(q4nx); }
std::vector<std::vector<buffer<bf16>>> d1_npu::encode_rows(const std::vector<d1_sequence>& seqs) { return _impl->run(seqs); }
std::vector<buffer<bf16>> d1_npu::encode_batch(const std::vector<std::vector<int>>& ids, void*) {
    std::vector<d1_sequence> seqs(ids.size());
    for (size_t i = 0; i < ids.size(); i++) seqs[i].ids = ids[i];
    auto rows = _impl->run(seqs);
    std::vector<buffer<bf16>> out;
    for (auto& r : rows) out.push_back(std::move(r[0]));
    return out;
}
buffer<bf16> d1_npu::encode(const std::vector<int>& ids, void* payload) {
    auto v = encode_batch({ids}, payload);
    return std::move(v[0]);
}
int d1_npu::max_length() { return _impl->max_len; }
int d1_npu::hidden_size() { return (int)_impl->D; }
const bf16* d1_npu::embedding_row(int id) const { return _impl->emb.data() + (size_t)id * _impl->D; }
