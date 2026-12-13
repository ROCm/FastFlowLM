// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1_npu.cpp
/// \brief d1_npu: the d1 prompt pass. Rows: every sequence starts at a 256-aligned row and takes ceil256(n) rows (the attention round);
///        the total is padded to 512 (the matmul's round). The linears run on the NPU in chunks of at most
///        CHUNK rows (mm.xclbin, bfp16 weight tiles: pre-packed in the package, or packed from bf16 at load); attention runs per sequence
///        (attn.xclbin: the set mask on full layers, the 256 window on sliding layers); the host keeps the fp32
///        residual and does the norms, the conv, q/k norm + RoPE, the attention gate and the bfp16 packing.
///        With d1.switches in the xclbin folder the attention runs in mm.xclbin's context instead, switched to and
///        from with control packets (d1_launch.hpp).
#include "models/d1/d1_npu.hpp"
#include "lfm3_model_def.hpp"
#include "d1_acc16.hpp"
#include "d1_attn_seq.hpp"
#include "d1_audio.hpp"
#include "d1_launch.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <list>
#include <map>
#include <memory>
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

void load_bf16(SafeTensors& st, buffer<bf16>& b, const std::string& name, size_t n) {
    if (!st.has_tensor(name)) throw std::runtime_error("d1_npu: missing tensor " + name);
    st.load_weights(b, name);
    if (b.size() != n)
        throw std::runtime_error("d1_npu: tensor " + name + " has " + std::to_string(b.size()) + " elements, expected " + std::to_string(n));
}

/// a matmul weight into a new BO of w16_bytes(Din, Dout): the package's pre-packed bfp16 tiles <key> (U8, from a
/// converter run with --weights bfp16) as they are, else fill(dst) packs the BF16 weights here
template <typename F>
void load_w16(SafeTensors& st, npu_app& bo_maker, buffer<uint8_t>& dst, uint32_t Din, uint32_t Dout,
              const std::string& key, F&& fill) {
    const size_t n = d1_acc16::w16_bytes(Din, Dout);
    dst = bo_maker.create_bo_buffer<uint8_t>(n);
    if (st.has_tensor(key)) {
        const tensor_metadata m = st.get_tensor_metadata(key);
        if (m.dtype != "U8" || m.byte_size != n)
            throw std::runtime_error("d1_npu: tensor " + key + " is " + m.dtype + " of " + std::to_string(m.byte_size) +
                                     " bytes, expected U8 of " + std::to_string(n));
        st.load_weights(dst, key);
    } else {
        fill(dst);
    }
    dst.sync_to_device();
}

std::vector<float> to_f32(const buffer<bf16>& b) {
    std::vector<float> v(b.size());
    const uint16_t* p = u16p(b.data());
    for (size_t i = 0; i < v.size(); i++) v[i] = bf2f(p[i]);
    return v;
}

} // namespace

enum d1_mm_kind { MM_QKV, MM_CONV_IN, MM_O, MM_GLU, MM_DOWN,
                  V_PATCH, V_QKV, V_CONV_IN, V_O, V_GLU, V_DOWN, V_P1, V_P2,         // V_: the vision tower
                  A_LINOUT, A_CONV_IN, A_QKV, A_O, A_GLU, A_DOWN, A_P1, A_P2 };   // A_: the audio encoder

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
    buffer<uint8_t> kvp;                // the attention's K / V: per sequence d1_attn::pack_kv of kv, at byte 1152 r0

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
        kvp = bo_maker.create_bo_buffer<uint8_t>(d1_attn::kv_bytes((int)c));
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
        // key: the pre-packed tiles; fill: packs the BF16 weights when the package has none
        auto pack = [&](buffer<uint8_t>& dst, uint32_t Din, uint32_t Dout, const std::string& key, auto&& fill) {
            load_w16(q4nx, bo_maker, dst, Din, Dout, key, fill);
        };
        auto pack_one = [&](buffer<uint8_t>& dst, uint32_t Din, uint32_t Dout, const std::string& w_name) {
            pack(dst, Din, Dout, w_name.substr(0, w_name.size() - 6) + "w16", [&](buffer<uint8_t>& b) {
                buffer<bf16> w = bf(w_name, (size_t)Din * Dout);
                d1_acc16::pack_w16(b.data(), [&](uint32_t r, uint32_t k) { return u16p(w.data()) + (size_t)r * Din + k; }, Din, Dout);
            });
        };
        for (uint32_t l = 0; l < layers.size(); l++) {
            layer& L = layers[l];
            const std::string p = "model.layers." + std::to_string(l) + ".";
            L.op_norm = f32(p + "operator_norm.weight", D);
            L.post_op_norm = f32(p + "post_operator_norm.weight", D);
            L.ffn_norm = f32(p + "ffn_norm.weight", D);
            L.post_ffn_norm = f32(p + "post_ffn_norm.weight", D);
            if (L.kind == lfm3_block_kind::conv) {
                pack_one(L.w_in, D, 3 * D, p + "conv.in_proj.weight");
                pack_one(L.w_o, D, D, p + "conv.out_proj.weight");
                const std::vector<float> c = f32(p + "conv.conv.weight", (size_t)D * 7);
                L.taps.resize((size_t)7 * D);
                for (uint32_t d = 0; d < D; d++)
                    for (int k = 0; k < 7; k++) L.taps[(size_t)k * D + d] = c[(size_t)d * 7 + k];
            } else {
                const size_t DQ = (size_t)NH * DH, DK = (size_t)NKV * DH;
                pack(L.w_in, D, (uint32_t)(DQ + 2 * DK), p + "self_attn.qkv_proj.w16", [&](buffer<uint8_t>& b) {
                    buffer<bf16> wq = bf(p + "self_attn.q_proj.weight", DQ * D);
                    buffer<bf16> wk = bf(p + "self_attn.k_proj.weight", DK * D);
                    buffer<bf16> wv = bf(p + "self_attn.v_proj.weight", DK * D);
                    d1_acc16::pack_w16(b.data(), [&](uint32_t r, uint32_t k) {
                        const uint16_t* m = r < DQ ? u16p(wq.data()) : r < DQ + DK ? u16p(wk.data()) : u16p(wv.data());
                        const size_t rr = r < DQ ? r : r < DQ + DK ? r - DQ : r - DQ - DK;
                        return m + rr * D + k;
                    }, D, (uint32_t)(DQ + 2 * DK));
                });
                pack_one(L.w_o, (uint32_t)DQ, D, p + "self_attn.o_proj.weight");
                L.q_norm = f32(p + "self_attn.q_norm.weight", DH);
                L.k_norm = f32(p + "self_attn.k_norm.weight", DH);
                L.gate = f32(p + "self_attn.gate_proj.weight", (size_t)NH * D);
            }
            pack(L.w_glu, D, 2 * I, p + "feed_forward.w13.w16", [&](buffer<uint8_t>& b) {
                buffer<bf16> w1 = bf(p + "feed_forward.w1.weight", (size_t)I * D);
                buffer<bf16> w3 = bf(p + "feed_forward.w3.weight", (size_t)I * D);
                d1_acc16::pack_w16(b.data(), [&](uint32_t r, uint32_t k) {
                    const auto [is_gate, ch] = d1_acc16::glu_row(r);
                    return u16p(is_gate ? w1.data() : w3.data()) + (size_t)ch * D + k;
                }, D, 2 * I);
            });
            pack_one(L.w_down, I, D, p + "feed_forward.w2.weight");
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
            case V_PATCH:    d1_acc16::gen_mm(a.seq(), rows, 1536, 1024, 0, 0, 0); break;
            case V_QKV:      d1_acc16::gen_mm(a.seq(), rows, 1024, 2048, 0, 0, 0); break;
            case V_CONV_IN:  d1_acc16::gen_mm(a.seq(), rows, 1024, 3072, 0, 0, 0); break;
            case V_O:        d1_acc16::gen_mm(a.seq(), rows, 1024, 1024, 0, 0, 0); break;
            case V_GLU:      d1_acc16::gen_mm(a.seq(), rows, 1024, 5120, 0, 0, 5); break;
            case V_DOWN:     d1_acc16::gen_mm(a.seq(), rows, 2560, 1024, 0, 0, 0, 0, 0, true); break;
            case V_P1:       d1_acc16::gen_mm(a.seq(), rows, 4096, 4096, 0, 0, 0); break;
            case V_P2:       d1_acc16::gen_mm(a.seq(), rows, 4096, 2048, 0, 0, 0); break;
            // audio: output columns padded to whole 1024 rounds (zero weight rows)
            case A_LINOUT:   d1_acc16::gen_mm(a.seq(), rows, d1_audio::FEAT, 1024, 0, 0, 0); break;
            case A_CONV_IN:  d1_acc16::gen_mm(a.seq(), rows, AD, 3072, 0, 0, 0); break;
            case A_QKV:      d1_acc16::gen_mm(a.seq(), rows, AD, 2048, 0, 0, 0); break;
            case A_O:        d1_acc16::gen_mm(a.seq(), rows, AD, 1024, 0, 0, 0); break;
            case A_GLU:      d1_acc16::gen_mm(a.seq(), rows, AD, 2 * AIP, 0, 0, 5); break;
            case A_DOWN:     d1_acc16::gen_mm(a.seq(), rows, AIP, 1024, 0, 0, 0, 0, 0, true); break;
            case A_P1:       d1_acc16::gen_mm(a.seq(), rows, AD, 2048, 0, 0, 0); break;
            case A_P2:       d1_acc16::gen_mm(a.seq(), rows, 2048, 2048, 0, 0, 0); break;
        }
        return a;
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
            sr.r0 = R; sr.n = (uint32_t)n; sr.Lp = (uint32_t)((n + d1_attn::ROWS - 1) / d1_attn::ROWS * d1_attn::ROWS);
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
            for (const d1_embed_span& e : s.embeds)
                if (!e.data || e.pos < 0 || e.rows < 0 || e.pos + e.rows > n)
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

        // embeddings: the token's row, or a media row
        std::vector<const uint16_t*> src(Rp, nullptr);
        for (size_t b = 0; b < S.size(); b++) {
            const d1_sequence& s = seqs[b];
            for (uint32_t p = 0; p < S[b].n; p++) src[S[b].r0 + p] = u16p(emb.data()) + (size_t)s.ids[p] * D;
            for (const d1_embed_span& e : s.embeds)
                for (int p = 0; p < e.rows; p++) src[S[b].r0 + e.pos + p] = u16p(e.data) + (size_t)p * D;
        }
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int r = 0; r < (int)Rp; r++) {
            float* x = &X[(size_t)r * D];
            if (!src[r]) { std::fill(x, x + D, 0.0f); continue; }
            for (uint32_t i = 0; i < D; i++) x[i] = bf2f(src[r][i]);
        }
        // H = norm(X) of layer 0, packed
        norm_pack(Rp, real, layers[0].op_norm);
        T.tick("embed+norm");

        // every layer's steps, then the pipeline over them
        const std::vector<part> P = parts_of(Rp);
        std::vector<step> steps;
        for (uint32_t l = 0; l < layers.size(); l++) {
            layer& L = layers[l];
            const std::vector<float>* next = l + 1 == layers.size() ? nullptr : &layers[l + 1].op_norm;
            const bool conv = L.kind == lfm3_block_kind::conv;
            if (conv) {
                for (const part& pt : P)
                    steps.push_back({[this, &L, pt]() { return mm_start(MM_CONV_IN, L, pt); },
                                     [this, &L, pt, &row_pos, &real, nt]() { conv_host(L, pt, row_pos, real, nt); },
                                     "mm_in", "conv"});
            } else {
                const int kind = L.kind == lfm3_block_kind::full_attention ? 0 : 1;
                for (const part& pt : P)
                    steps.push_back({[this, &L, pt]() { return mm_start(MM_QKV, L, pt); },
                                     [this, &L, pt, &S, &row_seq, &row_pos, kind, nt]() { qk_host(L, pt, S, row_seq, row_pos, kind, nt); },
                                     "mm_qkv", "qk_rope_gate"});
                step a{[this, &S, kind]() { attention(S, kind); return std::vector<npu_run>(); }, nullptr,
                       kind == 0 ? "attn_set" : "attn_swa", nullptr};
                a.barrier = true;
                steps.push_back(std::move(a));
                for (const part& pt : P)
                    steps.push_back({nullptr, [this, pt, &real, nt]() { o_gate_host(pt, real, nt); }, nullptr, "o_gate"});
            }
            for (const part& pt : P)
                steps.push_back({[this, &L, pt]() { return mm_start(MM_O, L, pt); },
                                 [this, &L, pt, &real, nt]() { post_host(pt, &L.ffn_norm, L.post_op_norm, real, nt); },
                                 conv ? "mm_o" : "mm_o_attn", "post_mix"});
            for (const part& pt : P)
                steps.push_back({[this, &L, pt]() { return mm_start(MM_GLU, L, pt); },
                                 [this, &L, pt, next, &real, nt]() { post_host(pt, next, L.post_ffn_norm, real, nt); },
                                 "mm_ffn", "post_ffn"});
        }
        pipeline(steps, P.size());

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

    // ---- the pipeline ----
    // The rows go in parts of whole 512-row rounds, at most CHUNK / 2 rows each and an even number of them when
    // there are two or more; part p's matmul outputs sit at row (p % 2) CHUNK / 2 of y_in / y_o / hid. A step is
    // the matmul(s) of one part, started and not waited, and the host stage that follows them on that part. The
    // next step's matmul (another part: other rows, the other output half) starts before this step's host stage,
    // so the NPU works while the host does. Rows are independent everywhere but in the attention, a barrier step
    // (every part's q / k / v first), and the conv, which reads the 6 rows before a part from the part before it.
#if defined(FLM_USE_HRX)
    using npu_run = hrx::run;
#else
    using npu_run = xrt::run;
#endif
    struct part { uint32_t r0, rows, y0; };
    struct step {
        std::function<std::vector<npu_run>()> npu;   // starts the matmul(s); empty: none
        std::function<void()> host;                  // after they completed; empty: none
        const char* npu_name;                        // profile names (the wait, the host stage)
        const char* host_name;
        bool barrier = false;                        // npu needs every earlier host stage
    };

    std::vector<part> parts_of(uint32_t Rp) {
        const uint32_t blocks = Rp / 512, n = blocks >= 2 ? 2 * ((Rp + CHUNK - 1) / CHUNK) : 1;
        std::vector<part> P;
        for (uint32_t p = 0; p < n; p++) {
            const uint32_t b0 = blocks * p / n, b1 = blocks * (p + 1) / n;
            P.push_back({512 * b0, 512 * (b1 - b0), (p % 2) * (CHUNK / 2)});
        }
        return P;
    }

    /// start the part's matmul: x rows from xp, y at the part's output row; MM_GLU also starts MM_DOWN after it
    std::vector<npu_run> mm_start(int kind, layer& L, const part& pt) {
        std::vector<npu_run> runs;
        const size_t off = d1_acc16::x_bytes(pt.r0, D);
        xp.sync_range_to_device_exact(off, d1_acc16::x_bytes(pt.rows, D));
        const bound_arg x{&xp, off};
        if (kind == MM_GLU) {
            const bound_arg h{&hid, d1_acc16::hid_bytes(pt.y0, I)};
            runs.push_back(mm_app(MM_GLU, pt.rows).create_run(h, x, L.w_glu));
            runs.back().start();
            runs.push_back(mm_app(MM_DOWN, pt.rows).create_run(bound_arg{&y_o, (size_t)pt.y0 * D * 2}, h, L.w_down));
            runs.back().start();
            return runs;
        }
        const uint32_t W = kind == MM_O ? D : kind == MM_QKV ? NH * DH + 2 * NKV * DH : 3 * D;
        buffer<bf16>& y = kind == MM_O ? y_o : y_in;
        buffer<uint8_t>& w = kind == MM_O ? L.w_o : L.w_in;
        runs.push_back(mm_app(kind, pt.rows).create_run(bound_arg{&y, (size_t)pt.y0 * W * 2}, x, w));
        runs.back().start();
        return runs;
    }

    void pipeline(std::vector<step>& steps, size_t nparts) {
        static const bool serial = [] { const char* e = std::getenv("D1_NO_OVERLAP"); return e && e[0] == '1'; }();
        std::vector<npu_run> cur, next;
        if (!steps.empty() && steps[0].npu) cur = steps[0].npu();
        for (size_t j = 0; j < steps.size(); j++) {
            for (npu_run& r : cur) flm::npu::wait_for_completion(r, "d1_npu matmul");
            cur.clear();
            if (steps[j].npu_name) T.tick(steps[j].npu_name);
            const bool has_next = j + 1 < steps.size() && steps[j + 1].npu;
            const bool early = has_next && !serial && nparts > 1 && !steps[j + 1].barrier;
            if (early) next = steps[j + 1].npu();
            if (steps[j].host) { steps[j].host(); T.tick(steps[j].host_name); }
            if (has_next && !early) next = steps[j + 1].npu();
            cur = std::move(next);
            next.clear();
        }
    }

    /// in_proj rows of a conv layer: B * x, the causal conv over the sequence (zero before its start), times C, packed
    template <typename F>
    void conv_host(layer& L, const part& pt, const std::vector<int>& row_pos, F&& real, int nt) {
        const uint32_t W = 3 * D;
        y_in.sync_range_from_device_exact((size_t)pt.y0 * W * 2, (size_t)pt.rows * W * 2);
        const uint16_t* y = u16p(y_in.data()) + (size_t)pt.y0 * W;
        const uint32_t c0 = pt.r0;
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int i = 0; i < (int)pt.rows; i++) {
            const uint32_t r = c0 + i;
            if (!real(r)) continue;
            const uint16_t* row = y + (size_t)i * W;
            float* bx = &BX[(size_t)r * D];
            for (uint32_t d = 0; d < D; d += 16)
                _mm512_storeu_ps(bx + d, _mm512_mul_ps(ld_bf(row + d), ld_bf(row + 2 * D + d)));
        }
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int g = 0; g < (int)pt.rows / 8; g++) {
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
    }

    /// qkv rows of an attention layer: q / k norm + RoPE, v, the gate. K / V of sequence b at kv element 2 r0 DK
    /// (K [Lp][DK], then V [Lp][DK])
    void qk_host(layer& L, const part& pt, const std::vector<seq_rows>& S, const std::vector<int>& row_seq,
                 const std::vector<int>& row_pos, int kind, int nt) {
        const uint32_t DQ = NH * DH, DK = NKV * DH, W = DQ + 2 * DK;
        uint16_t* qh = u16p(q.data());
        uint16_t* kvh = u16p(kv.data());
        y_in.sync_range_from_device_exact((size_t)pt.y0 * W * 2, (size_t)pt.rows * W * 2);
        const uint16_t* y = u16p(y_in.data()) + (size_t)pt.y0 * W;
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int i = 0; i < (int)pt.rows; i++) {
            const uint32_t r = pt.r0 + i;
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
    }

    /// K / V of every sequence into kvp
    void pack_seqs(const std::vector<seq_rows>& S) {
        const uint32_t DK = NKV * DH;
        std::vector<std::pair<int, int>> jobs;   // (sequence, 16-key block)
        for (int b = 0; b < (int)S.size(); b++)
            for (int k = 0; k < (int)S[b].Lp / 16; k++) jobs.emplace_back(b, k);
        const uint16_t* kvh = u16p(kv.data());
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (int j = 0; j < (int)jobs.size(); j++) {
            const seq_rows& s = S[jobs[j].first];
            const uint16_t* k = kvh + (size_t)2 * s.r0 * DK;
            d1_attn::pack_kv(kvp.data() + d1_attn::kv_bytes((int)s.r0), k, k + (size_t)s.Lp * DK, (int)s.Lp,
                             jobs[j].second, jobs[j].second + 1);
        }
    }

    /// the attention of every sequence (kind 0 the set mask, 1 the sliding window), o synced back
    void attention(const std::vector<seq_rows>& S, int kind) {
        const uint32_t DQ = NH * DH, DK = NKV * DH;
        uint32_t R = 0;
        for (auto& s : S) R = std::max(R, s.r0 + s.Lp);
        q.sync_range_to_device_exact(0, (size_t)R * DQ * 2);
        pack_seqs(S);
        kvp.sync_range_to_device_exact(0, d1_attn::kv_bytes((int)R));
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
        };
#endif
        for (const seq_rows& s : S) {
            npu_app& a = attn_app(s.Lp, kind == 1, &s.set);
            const bound_arg ob{&o, (size_t)s.r0 * DQ * 2}, qb{&q, (size_t)s.r0 * DQ * 2}, kb{&kvp, d1_attn::kv_bytes((int)s.r0)};
#if !defined(FLM_USE_HRX)
            if (ll.ready) {
                hops[0].runs.push_back(a.create_run(ob, qb, kb));
                if (hops[0].runs.size() == 16) flush();
                continue;
            }
#endif
            a(ob, qb, kb);
        }
#if !defined(FLM_USE_HRX)
        flush();
#endif
        o.sync_range_from_device_exact(0, (size_t)R * DQ * 2);
    }

    /// the part's attention output times its gate, packed
    template <typename F>
    void o_gate_host(const part& pt, F&& real, int nt) {
        const uint32_t DQ = NH * DH;
        const uint16_t* oh = u16p(o.data());
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int g = 0; g < (int)pt.rows / 8; g++) {
            const uint32_t r8 = pt.r0 + 8 * g;
            for (uint32_t r = r8; r < r8 + 8; r++) {
                uint16_t* h = &H[(size_t)r * D];
                if (!real(r)) { std::fill(h, h + D, (uint16_t)0); continue; }
                for (uint32_t hd = 0; hd < NH; hd++) {
                    const __m512 gv = _mm512_set1_ps(G[(size_t)r * NH + hd]);
                    for (uint32_t i = 0; i < DH; i += 16)
                        st_bf(h + hd * DH + i, _mm512_mul_ps(ld_bf(oh + (size_t)r * DQ + hd * DH + i), gv));
                }
            }
            d1_acc16::pack_group(xp.data() + d1_acc16::x_bytes(r8, D), &H[(size_t)r8 * D], D, D);
        }
    }

    /// X += norm(y_o rows) (weight post), then the next matmul's x = norm(X) (weight next; none: the last layer)
    template <typename F>
    void post_host(const part& pt, const std::vector<float>* next, const std::vector<float>& post, F&& real, int nt) {
        y_o.sync_range_from_device_exact((size_t)pt.y0 * D * 2, (size_t)pt.rows * D * 2);
        const uint16_t* y = u16p(y_o.data()) + (size_t)pt.y0 * D;
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int g = 0; g < (int)pt.rows / 8; g++) {
            const uint32_t r8 = pt.r0 + 8 * g;
            for (uint32_t r = r8; r < r8 + 8; r++) {
                uint16_t* h = &H[(size_t)r * D];
                if (!real(r)) { std::fill(h, h + D, (uint16_t)0); continue; }
                float* x = &X[(size_t)r * D];
                add_norm_bf(x, y + (size_t)(r - pt.r0) * D, post.data(), D, desc.eps);
                if (next) norm_f32_to_bf(h, x, next->data(), D, desc.eps);
            }
            if (next) d1_acc16::pack_group(xp.data() + d1_acc16::x_bytes(r8, D), &H[(size_t)r8 * D], D, D);
        }
    }

    // ---- the vision tower (LFM3-VL) and its projector ----
    // The patches of one call's images sit back to back (each image has a multiple of 4), padded to 512 rows. The
    // linears run on the NPU like the backbone's; the host keeps the fp32 residual and does the norms, the gated
    // 3 x 3 depthwise conv (on the raster grid), q / k norm + axial RoPE, LayerNorm, GELU and the biases. The
    // attention (bidirectional per image, 16 heads x 64 over 8 KV heads) runs on the set kernel with one question
    // over every patch: a call holds 4 KV heads (zero-padded to 128; q scaled by sqrt(2) for the kernel's
    // 1 / sqrt(128)), its 16 q slots the 8 q heads of those KV heads twice, over the first and the second half of
    // the patches, so 2 calls per image and layer.
    struct vis_layer {
        bool attn = false;
        buffer<uint8_t> w_in, w_o, w_glu, w_down;
        std::vector<float> op_norm, ffn_norm, q_norm, k_norm;   // q_norm carries the sqrt(2)
        std::vector<float> taps;                                // conv: [9][VD] (tap ky * 3 + kx)
    };
    static constexpr uint32_t VD = 1024, VNH = 16, VNKV = 8, VHD = 64, VI = 2560, VPATCH = 1536, VMERGED = 4096,
                              VPROJ = 4096;
    static constexpr float VEPS = 1e-5f, VLN_EPS = 1e-6f;
    static constexpr size_t VIS_GROUP = 16384;   // patches per tower call
    std::vector<vis_layer> vis;
    buffer<uint8_t> vw_patch, vw_p1, vw_p2;
    std::vector<float> v_emb_norm, v_ln_w, v_ln_b, v_b1, v_b2, v_inv;
    size_t v_cap = 0, v_xcap = 0, v_qcap = 0, v_kvcap = 0;
    buffer<uint8_t> vxp;                // bfp16 x of the current matmul
    buffer<bf16> vq, vo, vkv;           // attention calls
    buffer<uint8_t> vkvp;               // vkv packed (d1_attn::pack_kv per call), at byte 9 / 8 of vkv's
    std::vector<float> VX, VB;          // residual, conv B * x [rows][VD]
    std::vector<uint16_t> VH, VC, VS;   // bf16 [rows][VD]: matmul x / conv C; staging [rows][<= 4096]
    std::vector<uint16_t> VQ, VK, VV;   // normed + roped q [rows][VD], k / v [rows][512]
    std::list<set_entry> vattn_apps;

    void load_vision(const std::string& path) {
        if (!std::filesystem::exists(path)) throw std::runtime_error("d1_npu: no vision weights at " + path);
        SafeTensors st(path);
        auto f32 = [&](const std::string& name, size_t n) {
            buffer<bf16> b;
            load_bf16(st, b, name, n);
            return to_f32(b);
        };
        auto bf = [&](const std::string& name, size_t n) {
            buffer<bf16> b;
            load_bf16(st, b, name, n);
            return b;
        };
        auto pack = [&](buffer<uint8_t>& dst, uint32_t Din, uint32_t Dout, const std::string& key, auto&& fill) {
            load_w16(st, bo_maker, dst, Din, Dout, key, fill);
        };
        auto pack_one = [&](buffer<uint8_t>& dst, uint32_t Din, uint32_t Dout, const std::string& w_name) {
            pack(dst, Din, Dout, w_name.substr(0, w_name.size() - 6) + "w16", [&](buffer<uint8_t>& b) {
                buffer<bf16> w = bf(w_name, (size_t)Din * Dout);
                d1_acc16::pack_w16(b.data(), [&](uint32_t r, uint32_t k) { return u16p(w.data()) + (size_t)r * Din + k; }, Din, Dout);
            });
        };
        const std::string t = "model.vision_tower.";
        pack_one(vw_patch, VPATCH, VD, t + "patchifier.weight");
        v_emb_norm = f32(t + "embedding_norm.weight", VD);
        std::vector<vis_layer> L;
        for (int l = 0; st.has_tensor(t + "layers." + std::to_string(l) + ".operator_norm.weight"); l++) {
            const std::string p = t + "layers." + std::to_string(l) + ".";
            vis_layer v;
            v.op_norm = f32(p + "operator_norm.weight", VD);
            v.ffn_norm = f32(p + "ffn_norm.weight", VD);
            v.attn = st.has_tensor(p + "self_attn.q_proj.weight") || st.has_tensor(p + "self_attn.qkv_proj.w16");
            if (v.attn) {
                const size_t DQ = (size_t)VNH * VHD, DK = (size_t)VNKV * VHD;
                pack(v.w_in, VD, (uint32_t)(DQ + 2 * DK), p + "self_attn.qkv_proj.w16", [&](buffer<uint8_t>& b) {
                    buffer<bf16> wq = bf(p + "self_attn.q_proj.weight", DQ * VD);
                    buffer<bf16> wk = bf(p + "self_attn.k_proj.weight", DK * VD);
                    buffer<bf16> wv = bf(p + "self_attn.v_proj.weight", DK * VD);
                    d1_acc16::pack_w16(b.data(), [&](uint32_t r, uint32_t k) {
                        const uint16_t* m = r < DQ ? u16p(wq.data()) : r < DQ + DK ? u16p(wk.data()) : u16p(wv.data());
                        const size_t rr = r < DQ ? r : r < DQ + DK ? r - DQ : r - DQ - DK;
                        return m + rr * VD + k;
                    }, VD, (uint32_t)(DQ + 2 * DK));
                });
                pack_one(v.w_o, (uint32_t)DQ, VD, p + "self_attn.out_proj.weight");
                v.q_norm = f32(p + "self_attn.q_layernorm.weight", VHD);
                for (float& w : v.q_norm) w *= std::sqrt(2.0f);
                v.k_norm = f32(p + "self_attn.k_layernorm.weight", VHD);
            } else {
                pack_one(v.w_in, VD, 3 * VD, p + "conv.in_proj.weight");
                pack_one(v.w_o, VD, VD, p + "conv.out_proj.weight");
                const std::vector<float> c = f32(p + "conv.spatial_conv.weight", (size_t)VD * 9);
                v.taps.resize((size_t)9 * VD);
                for (uint32_t d = 0; d < VD; d++)
                    for (int k = 0; k < 9; k++) v.taps[(size_t)k * VD + d] = c[(size_t)d * 9 + k];
            }
            pack(v.w_glu, VD, 2 * VI, p + "feed_forward.w13.w16", [&](buffer<uint8_t>& b) {
                buffer<bf16> w1 = bf(p + "feed_forward.w1.weight", (size_t)VI * VD);
                buffer<bf16> w3 = bf(p + "feed_forward.w3.weight", (size_t)VI * VD);
                d1_acc16::pack_w16(b.data(), [&](uint32_t r, uint32_t k) {
                    const auto [is_gate, ch] = d1_acc16::glu_row(r);
                    return u16p(is_gate ? w1.data() : w3.data()) + (size_t)ch * VD + k;
                }, VD, 2 * VI);
            });
            pack_one(v.w_down, VI, VD, p + "feed_forward.w2.weight");
            L.push_back(std::move(v));
        }
        if (L.empty()) throw std::runtime_error("d1_npu: no vision tower layers in " + path);
        const std::string m = "model.multi_modal_projector.";
        v_ln_w = f32(m + "layer_norm.weight", VD);
        v_ln_b = f32(m + "layer_norm.bias", VD);
        pack_one(vw_p1, VMERGED, VPROJ, m + "linear_1.weight");
        v_b1 = f32(m + "linear_1.bias", VPROJ);
        pack_one(vw_p2, VPROJ, D, m + "linear_2.weight");
        v_b2 = f32(m + "linear_2.bias", D);
        // axial RoPE: 16 frequencies per axis; pair (i, i + 32) turns by h f_i (i < 16) or w f_(i - 16)
        v_inv.resize(16);
        for (int i = 0; i < 16; i++) v_inv[i] = (float)(1.0 / std::pow(1e6, (double)(2 * i) / 32.0));
        if (I < VI) throw std::runtime_error("d1_npu: hidden buffer too small for the vision FFN");
        vis = std::move(L);
    }

    void vis_grow(size_t rows, size_t tok_rows) {
        if (rows > v_cap) {
            v_cap = rows;
            VX.assign(rows * VD, 0.0f);
            VB.assign(rows * VD, 0.0f);
            VH.assign(rows * VD, 0);
            VC.assign(rows * VD, 0);
            VQ.assign(rows * VD, 0);
            VK.assign(rows * VNKV * VHD, 0);
            VV.assign(rows * VNKV * VHD, 0);
        }
        const size_t xb = std::max(d1_acc16::x_bytes(rows, VPATCH), d1_acc16::x_bytes(tok_rows, VMERGED));
        if (xb > v_xcap) {
            v_xcap = xb;
            vxp = bo_maker.create_bo_buffer<uint8_t>(xb);
        }
        const size_t sb = std::max(rows * VPATCH, tok_rows * VMERGED);
        if (VS.size() < sb) VS.assign(sb, 0);
    }

    /// rows [c0, c0 + rows) of vxp (Din columns) through w into y_in, or for V_GLU into hid
    void vmm(int kind, buffer<uint8_t>& w, uint32_t Din, uint32_t c0, uint32_t rows) {
        npu_app& a = mm_app(kind, rows);
        if (kind == V_DOWN) {
            a(y_in, hid, w);
            return;
        }
        const size_t off = d1_acc16::x_bytes(c0, Din);
        vxp.sync_range_to_device_exact(off, d1_acc16::x_bytes(rows, Din));
        if (kind == V_GLU) a(hid, bound_arg{&vxp, off}, w);
        else a(y_in, bound_arg{&vxp, off}, w);
    }

    /// rows [0, Rp) of `src` (bf16 [rows][Din]) packed into vxp
    void vis_pack(const uint16_t* src, uint32_t Din, uint32_t Rp) {
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (int g = 0; g < (int)Rp / 8; g++)
            d1_acc16::pack_group(vxp.data() + d1_acc16::x_bytes(8 * g, Din), src + (size_t)8 * g * Din, Din, Din);
    }

    /// VH = bf16(rmsnorm(VX)) of rows [0, R), zero after; packed
    void vis_norm_pack(uint32_t R, uint32_t Rp, const std::vector<float>& w) {
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (int r = 0; r < (int)Rp; r++) {
            uint16_t* h = &VH[(size_t)r * VD];
            if ((uint32_t)r < R) norm_f32_to_bf(h, &VX[(size_t)r * VD], w.data(), VD, VEPS);
            else std::fill(h, h + VD, (uint16_t)0);
        }
        vis_pack(VH.data(), VD, Rp);
    }

    /// VX[r] += the chunk's y_in rows (r < R)
    void vis_residual(uint32_t c0, uint32_t rows, uint32_t R) {
        y_in.sync_range_from_device_exact(0, (size_t)rows * VD * 2);
        const uint16_t* y = u16p(y_in.data());
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (int i = 0; i < (int)rows; i++) {
            if (c0 + i >= R) continue;
            float* x = &VX[(size_t)(c0 + i) * VD];
            const uint16_t* yr = y + (size_t)i * VD;
            for (uint32_t d = 0; d < VD; d += 16) _mm512_storeu_ps(x + d, _mm512_add_ps(_mm512_loadu_ps(x + d), ld_bf(yr + d)));
        }
    }

    npu_app& vattn_app(int n, uint32_t Lh, uint32_t Lp) {
        std::vector<int> key = {n, (int)Lh, (int)Lp};
        for (auto it = vattn_apps.begin(); it != vattn_apps.end(); ++it)
            if (it->key == key) {
                vattn_apps.splice(vattn_apps.begin(), vattn_apps, it);
                return vattn_apps.front().app;
            }
        if (vattn_apps.size() >= 32) vattn_apps.pop_back();
        vattn_apps.push_front(set_entry{key, attn_mgr->create_app()});
        npu_app& a = vattn_apps.front().app;
        d1_attn::set_pack set;
        set.n = n; set.ng = 0; set.e[0] = n;
        d1_attn::gen_seq(a.seq(), 0, Lh, (int)Lp, 0, false, &set);
        return a;
    }

    struct vis_img { uint32_t r0, n, gh, gw, Lh, Lp; size_t q0, kv0; };

    /// one tower + projector call over images (back to back): each image's tokens, and its tower output
    void vis_group(const std::vector<d1_image>& imgs, const std::vector<size_t>& idx, std::vector<buffer<bf16>>& out,
                   std::vector<std::vector<float>>* tower) {
        const int nt = host_threads();
        std::vector<vis_img> V;
        uint32_t R = 0;
        size_t q_el = 0, kv_el = 0;
        for (size_t j : idx) {
            vis_img v;
            v.gh = (uint32_t)imgs[j].grid_h; v.gw = (uint32_t)imgs[j].grid_w;
            v.r0 = R; v.n = v.gh * v.gw;
            v.Lp = (v.n + 127) / 128 * 128;
            v.Lh = ((v.n + 1) / 2 + d1_attn::ROWS - 1) / d1_attn::ROWS * d1_attn::ROWS;
            v.q0 = q_el; v.kv0 = kv_el;
            q_el += (size_t)2 * v.Lh * 2048;
            kv_el += (size_t)2 * 2 * v.Lp * 512;
            R += v.n;
            V.push_back(v);
        }
        const uint32_t Rp = (R + 511) / 512 * 512, T4 = R / 4, Tp = (T4 + 511) / 512 * 512;
        vis_grow(Rp, Tp);
        if (q_el > v_qcap) { v_qcap = q_el; vq = bo_maker.create_bo_buffer<bf16>(q_el); vo = bo_maker.create_bo_buffer<bf16>(q_el); }
        if (kv_el > v_kvcap) {
            v_kvcap = kv_el;
            vkv = bo_maker.create_bo_buffer<bf16>(kv_el);
            vkvp = bo_maker.create_bo_buffer<uint8_t>(kv_el * 9 / 8);
        }
        // per row: image, raster position, RoPE cos / sin [32]
        std::vector<int> row_img(Rp, -1), row_h(Rp, 0), row_w(Rp, 0);
        std::vector<float> rc((size_t)R * 32), rs((size_t)R * 32);
        for (size_t b = 0; b < V.size(); b++) {
            const vis_img& v = V[b];
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int p = 0; p < (int)v.n; p++) {
                const uint32_t blk = (uint32_t)p / 4;
                const uint32_t h = 2 * (blk / (v.gw / 2)) + ((uint32_t)p % 4) / 2, w = 2 * (blk % (v.gw / 2)) + (uint32_t)p % 2;
                const uint32_t r = v.r0 + p;
                row_img[r] = (int)b; row_h[r] = (int)h; row_w[r] = (int)w;
                for (int i = 0; i < 32; i++) {
                    const float a = (float)(i < 16 ? h : w) * v_inv[i % 16];
                    rc[(size_t)r * 32 + i] = std::cos(a);
                    rs[(size_t)r * 32 + i] = std::sin(a);
                }
            }
        }
        auto vrow = [](const vis_img& v, uint32_t h, uint32_t w) {
            return v.r0 + ((h / 2) * (v.gw / 2) + w / 2) * 4 + (h % 2) * 2 + w % 2;
        };

        // patch embedding + embedding norm
        {
            uint16_t* P = VS.data();
            for (size_t b = 0; b < V.size(); b++)
                std::memcpy(P + (size_t)V[b].r0 * VPATCH, imgs[idx[b]].patches, (size_t)V[b].n * VPATCH * 2);
            std::fill(P + (size_t)R * VPATCH, P + (size_t)Rp * VPATCH, (uint16_t)0);
            vis_pack(P, VPATCH, Rp);
        }
        T.tick("v_prep");
        for (uint32_t c0 = 0; c0 < Rp; c0 += CHUNK) {
            const uint32_t rows = std::min(CHUNK, Rp - c0);
            vmm(V_PATCH, vw_patch, VPATCH, c0, rows);
            y_in.sync_range_from_device_exact(0, (size_t)rows * VD * 2);
            const uint16_t* y = u16p(y_in.data());
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int i = 0; i < (int)rows; i++) {
                float* x = &VX[(size_t)(c0 + i) * VD];
                if (c0 + i >= R) { std::fill(x, x + VD, 0.0f); continue; }
                // fp32 normalize, bf16 round, then the weight (the reference's RMSNorm)
                const uint16_t* yr = y + (size_t)i * VD;
                const __m512 r = _mm512_set1_ps(1.0f / std::sqrt(sum_sq_bf(yr, VD) / (float)VD + VEPS));
                for (uint32_t d = 0; d < VD; d += 16) {
                    uint16_t tmp[16];
                    st_bf(tmp, _mm512_mul_ps(ld_bf(yr + d), r));
                    st_bf(tmp, _mm512_mul_ps(ld_bf(tmp), _mm512_loadu_ps(&v_emb_norm[d])));
                    _mm512_storeu_ps(x + d, ld_bf(tmp));
                }
            }
        }
        T.tick("v_patch");

        for (vis_layer& L : vis) {
            vis_norm_pack(R, Rp, L.op_norm);
            T.tick("v_norm");
            if (!L.attn) {
                // in_proj -> B * x (fp32) and C
                for (uint32_t c0 = 0; c0 < Rp; c0 += CHUNK) {
                    const uint32_t rows = std::min(CHUNK, Rp - c0);
                    vmm(V_CONV_IN, L.w_in, VD, c0, rows);
                    y_in.sync_range_from_device_exact(0, (size_t)rows * 3 * VD * 2);
                    T.tick("v_mm_in");
                    const uint16_t* y = u16p(y_in.data());
                    #pragma omp parallel for num_threads(nt) schedule(static)
                    for (int i = 0; i < (int)rows; i++) {
                        if (c0 + i >= R) continue;
                        const uint16_t* row = y + (size_t)i * 3 * VD;
                        float* bx = &VB[(size_t)(c0 + i) * VD];
                        for (uint32_t d = 0; d < VD; d += 16)
                            _mm512_storeu_ps(bx + d, _mm512_mul_ps(ld_bf(row + d), ld_bf(row + 2 * VD + d)));
                        std::memcpy(&VC[(size_t)(c0 + i) * VD], row + VD, VD * 2);
                    }
                }
                // 3 x 3 depthwise conv over each image's grid (zero outside), times C
                #pragma omp parallel for num_threads(nt) schedule(static)
                for (int r = 0; r < (int)Rp; r++) {
                    uint16_t* h = &VH[(size_t)r * VD];
                    if (row_img[r] < 0) { std::fill(h, h + VD, (uint16_t)0); continue; }
                    const vis_img& v = V[row_img[r]];
                    const int y0 = row_h[r], x0 = row_w[r];
                    const float* nb[9];
                    for (int k = 0; k < 9; k++) {
                        const int yy = y0 + k / 3 - 1, xx = x0 + k % 3 - 1;
                        nb[k] = yy < 0 || xx < 0 || yy >= (int)v.gh || xx >= (int)v.gw ? nullptr
                                : &VB[(size_t)vrow(v, (uint32_t)yy, (uint32_t)xx) * VD];
                    }
                    const uint16_t* C = &VC[(size_t)r * VD];
                    for (uint32_t d = 0; d < VD; d += 16) {
                        __m512 acc = _mm512_setzero_ps();
                        for (int k = 0; k < 9; k++)
                            if (nb[k]) acc = _mm512_fmadd_ps(_mm512_loadu_ps(&L.taps[(size_t)k * VD + d]), _mm512_loadu_ps(nb[k] + d), acc);
                        st_bf(h + d, _mm512_mul_ps(acc, ld_bf(C + d)));
                    }
                }
                vis_pack(VH.data(), VD, Rp);
                T.tick("v_conv");
            } else {
                vis_attention(L, V, R, Rp, row_img, rc, rs);
            }
            for (uint32_t c0 = 0; c0 < Rp; c0 += CHUNK) {
                const uint32_t rows = std::min(CHUNK, Rp - c0);
                vmm(V_O, L.w_o, VD, c0, rows);
                vis_residual(c0, rows, R);
            }
            T.tick("v_mm_o");
            vis_norm_pack(R, Rp, L.ffn_norm);
            for (uint32_t c0 = 0; c0 < Rp; c0 += CHUNK) {
                const uint32_t rows = std::min(CHUNK, Rp - c0);
                vmm(V_GLU, L.w_glu, VD, c0, rows);
                vmm(V_DOWN, L.w_down, VI, c0, rows);
                vis_residual(c0, rows, R);
            }
            T.tick("v_ffn");
        }
        if (tower)
            for (size_t b = 0; b < V.size(); b++)
                (*tower)[idx[b]].assign(VX.begin() + (size_t)V[b].r0 * VD, VX.begin() + (size_t)(V[b].r0 + V[b].n) * VD);

        // projector: LayerNorm per patch, a merge block's 4 patches per token, linear_1 + GELU, linear_2
        uint16_t* P = VS.data();
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int r = 0; r < (int)Tp * 4; r++) {
            uint16_t* o = P + (size_t)r * VD;
            if ((uint32_t)r >= R) { std::fill(o, o + VD, (uint16_t)0); continue; }
            const float* x = &VX[(size_t)r * VD];
            float mean = 0, var = 0;
            for (uint32_t d = 0; d < VD; d++) mean += x[d];
            mean /= VD;
            for (uint32_t d = 0; d < VD; d++) var += (x[d] - mean) * (x[d] - mean);
            const float inv = 1.0f / std::sqrt(var / VD + VLN_EPS);
            for (uint32_t d = 0; d < VD; d++) o[d] = f2bf((x[d] - mean) * inv * v_ln_w[d] + v_ln_b[d]);
        }
        vis_pack(P, VMERGED, Tp);
        T.tick("v_ln");
        for (uint32_t c0 = 0; c0 < Tp; c0 += CHUNK) {
            const uint32_t rows = std::min(CHUNK, Tp - c0);
            vmm(V_P1, vw_p1, VMERGED, c0, rows);
            y_in.sync_range_from_device_exact(0, (size_t)rows * VPROJ * 2);
            const uint16_t* y = u16p(y_in.data());
            // GELU(linear_1 + b1) rewrites this chunk's rows of vxp (linear_2 has the same Din)
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int i = 0; i < (int)rows; i++) {
                uint16_t* o = P + (size_t)(c0 + i) * VPROJ;
                for (uint32_t d = 0; d < VPROJ; d++) {
                    const float v = c0 + i < T4 ? bf2f(f2bf(bf2f(y[(size_t)i * VPROJ + d]) + v_b1[d])) : 0.0f;
                    o[d] = f2bf(0.5f * v * (1.0f + std::erf(v * 0.70710678118654752f)));
                }
            }
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int g = 0; g < (int)rows / 8; g++)
                d1_acc16::pack_group(vxp.data() + d1_acc16::x_bytes(c0 + 8 * g, VPROJ), P + (size_t)(c0 + 8 * g) * VPROJ, VPROJ, VPROJ);
        }
        T.tick("v_p1");
        for (size_t b = 0; b < V.size(); b++) out[idx[b]] = buffer<bf16>((size_t)(V[b].n / 4) * D);
        for (uint32_t c0 = 0; c0 < Tp; c0 += CHUNK) {
            const uint32_t rows = std::min(CHUNK, Tp - c0);
            vmm(V_P2, vw_p2, VPROJ, c0, rows);
            y_in.sync_range_from_device_exact(0, (size_t)rows * D * 2);
            const uint16_t* y = u16p(y_in.data());
            for (size_t b = 0; b < V.size(); b++) {
                const uint32_t t0 = V[b].r0 / 4, tn = V[b].n / 4;
                uint16_t* ob = u16p(out[idx[b]].data());
                const uint32_t lo = std::max(t0, c0), hi = std::min(t0 + tn, c0 + rows);
                #pragma omp parallel for num_threads(nt) schedule(static)
                for (int t = (int)lo; t < (int)hi; t++) {
                    const uint16_t* yr = y + (size_t)(t - c0) * D;
                    uint16_t* orow = ob + (size_t)(t - t0) * D;
                    for (uint32_t d = 0; d < D; d += 16) st_bf(orow + d, _mm512_add_ps(ld_bf(yr + d), _mm512_loadu_ps(&v_b2[d])));
                }
            }
        }
        T.tick("v_p2");
    }

    void vis_attention(vis_layer& L, const std::vector<vis_img>& V, uint32_t R, uint32_t Rp, const std::vector<int>& row_img,
                       const std::vector<float>& rc, const std::vector<float>& rs) {
        const int nt = host_threads();
        const uint32_t DQ = VNH * VHD, DK = VNKV * VHD;
        // q / k: rmsnorm per head (fp32, bf16 round, weight), then RoPE over the pairs (i, i + 32)
        auto norm_rope = [&](uint16_t* y, const uint16_t* x, const float* w, const float* cs, const float* sn) {
            float a[64];
            float ss = 0;
            for (int i = 0; i < 64; i++) { a[i] = bf2f(x[i]); ss += a[i] * a[i]; }
            const float r = 1.0f / std::sqrt(ss / 64.0f + VEPS);
            for (int i = 0; i < 64; i++) a[i] = bf2f(f2bf(bf2f(f2bf(a[i] * r)) * w[i]));
            for (int i = 0; i < 32; i++) {
                y[i] = f2bf(a[i] * cs[i] - a[i + 32] * sn[i]);
                y[i + 32] = f2bf(a[i + 32] * cs[i] + a[i] * sn[i]);
            }
        };
        for (uint32_t c0 = 0; c0 < Rp; c0 += CHUNK) {
            const uint32_t rows = std::min(CHUNK, Rp - c0);
            vmm(V_QKV, L.w_in, VD, c0, rows);
            y_in.sync_range_from_device_exact(0, (size_t)rows * (DQ + 2 * DK) * 2);
            T.tick("v_mm_qkv");
            const uint16_t* y = u16p(y_in.data());
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int i = 0; i < (int)rows; i++) {
                const uint32_t r = c0 + i;
                if (r >= R) continue;
                const uint16_t* row = y + (size_t)i * (DQ + 2 * DK);
                const float* cs = &rc[(size_t)r * 32];
                const float* sn = &rs[(size_t)r * 32];
                for (uint32_t h = 0; h < VNH; h++) norm_rope(&VQ[(size_t)r * DQ + h * VHD], row + h * VHD, L.q_norm.data(), cs, sn);
                for (uint32_t h = 0; h < VNKV; h++) norm_rope(&VK[(size_t)r * DK + h * VHD], row + DQ + h * VHD, L.k_norm.data(), cs, sn);
                std::memcpy(&VV[(size_t)r * DK], row + DQ + DK, DK * 2);
            }
        }
        // call c of an image holds KV heads 4 c + s in slots s; q slot 4 s + 2 half + t is q head 2 (4 c + s) + t
        // at patch half Lh + row
        uint16_t* qh = u16p(vq.data());
        uint16_t* kh = u16p(vkv.data());
        for (const vis_img& v : V) {
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int ci = 0; ci < (int)(2 * v.Lh); ci++) {
                const uint32_t c = (uint32_t)ci / v.Lh, i = (uint32_t)ci % v.Lh;
                uint16_t* qr = qh + v.q0 + ((size_t)c * v.Lh + i) * 2048;
                std::fill(qr, qr + 2048, (uint16_t)0);
                for (uint32_t s = 0; s < 4; s++)
                    for (uint32_t half = 0; half < 2; half++) {
                        const uint32_t p = half * v.Lh + i;
                        if (p >= v.n) continue;
                        for (uint32_t t = 0; t < 2; t++)
                            std::memcpy(qr + (4 * s + 2 * half + t) * 128, &VQ[(size_t)(v.r0 + p) * DQ + (2 * (4 * c + s) + t) * VHD], VHD * 2);
                    }
            }
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int cp = 0; cp < (int)(2 * v.Lp); cp++) {
                const uint32_t c = (uint32_t)cp / v.Lp, p = (uint32_t)cp % v.Lp;
                uint16_t* kr = kh + v.kv0 + (size_t)c * 2 * v.Lp * 512 + (size_t)p * 512;
                uint16_t* vr = kr + (size_t)v.Lp * 512;
                std::fill(kr, kr + 512, (uint16_t)0);
                std::fill(vr, vr + 512, (uint16_t)0);
                if (p >= v.n) continue;
                for (uint32_t s = 0; s < 4; s++) {
                    std::memcpy(kr + s * 128, &VK[(size_t)(v.r0 + p) * DK + (4 * c + s) * VHD], VHD * 2);
                    std::memcpy(vr + s * 128, &VV[(size_t)(v.r0 + p) * DK + (4 * c + s) * VHD], VHD * 2);
                }
            }
        }
        const size_t q_el = V.back().q0 + (size_t)2 * V.back().Lh * 2048, kv_el = V.back().kv0 + (size_t)4 * V.back().Lp * 512;
        vq.sync_range_to_device_exact(0, q_el * 2);
        {
            std::vector<std::array<uint32_t, 3>> jobs;   // (image, call, 16-key block)
            for (uint32_t b = 0; b < V.size(); b++)
                for (uint32_t c = 0; c < 2; c++)
                    for (uint32_t k = 0; k < V[b].Lp / 16; k++) jobs.push_back({b, c, k});
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int j = 0; j < (int)jobs.size(); j++) {
                const vis_img& v = V[jobs[j][0]];
                const size_t e = v.kv0 + (size_t)jobs[j][1] * 2 * v.Lp * 512;
                d1_attn::pack_kv(vkvp.data() + e * 9 / 8, kh + e, kh + e + (size_t)v.Lp * 512, (int)v.Lp,
                                 (int)jobs[j][2], (int)jobs[j][2] + 1);
            }
        }
        vkvp.sync_range_to_device_exact(0, kv_el * 9 / 8);
        T.tick("v_qk_rope");
#if !defined(FLM_USE_HRX)
        std::vector<d1_launch::hop> hops(1);
        hops[0].to = "mm_then_attn";
        auto flush = [&]() {
            if (hops[0].runs.empty()) return;
            ll.window(mm_mgr, hops, "attn_then_mm");
            hops[0].runs.clear();
        };
#endif
        for (const vis_img& v : V)
            for (uint32_t c = 0; c < 2; c++) {
                npu_app& a = vattn_app((int)v.n, v.Lh, v.Lp);
                const size_t qo = (v.q0 + (size_t)c * v.Lh * 2048) * 2;
                const bound_arg ob{&vo, qo}, qb{&vq, qo}, kb{&vkvp, (v.kv0 + (size_t)c * 2 * v.Lp * 512) * 9 / 8};
#if !defined(FLM_USE_HRX)
                if (ll.ready) {
                    hops[0].runs.push_back(a.create_run(ob, qb, kb));
                    if (hops[0].runs.size() == 16) flush();
                    continue;
                }
#endif
                a(ob, qb, kb);
            }
#if !defined(FLM_USE_HRX)
        flush();
#endif
        vo.sync_range_from_device_exact(0, q_el * 2);
        T.tick("v_attn");
        const uint16_t* oh = u16p(vo.data());
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int r = 0; r < (int)Rp; r++) {
            uint16_t* h = &VH[(size_t)r * VD];
            if (row_img[r] < 0) { std::fill(h, h + VD, (uint16_t)0); continue; }
            const vis_img& v = V[row_img[r]];
            const uint32_t p = r - v.r0, half = p >= v.Lh, i = p - half * v.Lh;
            for (uint32_t hq = 0; hq < VNH; hq++) {
                const uint32_t k = hq / 2, c = k / 4, s = k % 4, t = hq % 2;
                std::memcpy(h + hq * VHD, oh + v.q0 + ((size_t)c * v.Lh + i) * 2048 + (4 * s + 2 * half + t) * 128, VHD * 2);
            }
        }
        vis_pack(VH.data(), VD, Rp);
        T.tick("v_o_gather");
    }

    std::vector<buffer<bf16>> encode_images(const std::vector<d1_image>& imgs, std::vector<std::vector<float>>* tower) {
        if (vis.empty()) throw std::runtime_error("d1_npu: the vision tower is not loaded");
        for (const d1_image& im : imgs)
            if (!im.patches || im.grid_h < 2 || im.grid_w < 2 || im.grid_h % 2 || im.grid_w % 2 ||
                (size_t)im.grid_h * im.grid_w > VIS_GROUP)
                throw std::invalid_argument("d1_npu: bad image grid");
        std::vector<buffer<bf16>> out(imgs.size());
        if (tower) tower->assign(imgs.size(), {});
        d1_array_lock array(ll.ready);
        T.start();
        size_t patches = 0, n = 0;
        std::vector<size_t> group;
        for (size_t j = 0; j < imgs.size(); j++) {
            const size_t np = (size_t)imgs[j].grid_h * imgs[j].grid_w;
            if (!group.empty() && n + np > VIS_GROUP) { vis_group(imgs, group, out, tower); group.clear(); n = 0; }
            group.push_back(j);
            n += np;
            patches += np;
        }
        if (!group.empty()) vis_group(imgs, group, out, tower);
        T.print((int)patches, (int)patches / 4);
        return out;
    }

    // ---- the audio encoder (LFM2 over the downsampled log-mel) and its projector ----
    // The tokens of one call's clips sit back to back, padded to 512 rows. The front end (log-mel, the downsampler's
    // convolutions) runs on the host (d1_audio.hpp), lin_out and every linear of the 17 layers and the projector on
    // the NPU, output columns padded to whole rounds; the host keeps the fp32 residual and does the norms, the causal
    // conv (3 taps), q / k norm + RoPE and the attention (causal, a window of 32 tokens per clip, 8 heads x 96 over
    // 4 KV heads), LayerNorm, GELU and the biases.
    struct aud_layer {
        bool attn = false;
        buffer<uint8_t> w_in, w_o, w_glu, w_down;
        std::vector<float> op_norm, ffn_norm, q_norm, k_norm;
        std::vector<float> taps;                                // conv: [3][AD]
    };
    static constexpr uint32_t AD = 768, ANH = 8, ANKV = 4, AHD = 96, AI = 1792, AIP = 2048, AWIN = 32;
    static constexpr float AEPS = 1e-5f;
    static constexpr uint32_t AUD_KEEP = 8192;   // rows kept allocated between calls
    std::vector<aud_layer> aud;
    d1_audio::weights a_ds;
    buffer<uint8_t> aw_linout, aw_p1, aw_p2;
    std::vector<float> a_lo_b, a_emb_norm, a_ln_w, a_ln_b, a_b1, a_b2, a_inv;
    size_t a_cap = 0, a_xcap = 0;
    buffer<uint8_t> axp;                     // bfp16 x of the current matmul
    std::vector<float> AX, AB, AQ, AK, AV;   // residual, conv B * x / encoder output [rows][AD]; q [rows][AD], k / v [rows][384]
    std::vector<uint16_t> AH, AC, AS;        // bf16: matmul x [rows][<= 2048], conv C [rows][AD]; lin_out x [CHUNK][4096]

    void load_audio(const std::string& path) {
        if (!std::filesystem::exists(path)) throw std::runtime_error("d1_npu: no audio weights at " + path);
        if (D != 2048 || I < AIP) throw std::runtime_error("d1_npu: the audio projector does not fit this backbone");
        SafeTensors st(path);
        auto f32 = [&](const std::string& name, size_t n) {
            buffer<bf16> b;
            load_bf16(st, b, name, n);
            return to_f32(b);
        };
        auto bf = [&](const std::string& name, size_t n) {
            buffer<bf16> b;
            load_bf16(st, b, name, n);
            return b;
        };
        static const std::vector<uint16_t> zero(16, 0);
        auto pack = [&](buffer<uint8_t>& dst, uint32_t Din, uint32_t Dout, auto&& w) {
            dst = bo_maker.create_bo_buffer<uint8_t>(d1_acc16::w16_bytes(Din, Dout));
            d1_acc16::pack_w16(dst.data(), w, Din, Dout);
            dst.sync_to_device();
        };
        // a [rows][Din] weight into Dout >= rows output columns (zero after)
        auto pack_pad = [&](buffer<uint8_t>& dst, uint32_t Din, uint32_t Dout, const buffer<bf16>& w, uint32_t rows) {
            pack(dst, Din, Dout, [&](uint32_t r, uint32_t k) -> const uint16_t* { return r < rows ? u16p(w.data()) + (size_t)r * Din + k : zero.data(); });
        };
        using namespace d1_audio;
        const std::string ds = "model.audio_encoder.downsample.";
        auto taps9 = [&](const std::string& name) {
            const std::vector<float> c = f32(name, (size_t)CH * 9);
            std::vector<float> t((size_t)9 * CH);
            for (int ch = 0; ch < CH; ch++)
                for (int k = 0; k < 9; k++) t[(size_t)k * CH + ch] = c[(size_t)ch * 9 + k];
            return t;
        };
        auto transposed = [&](const std::string& name) {
            const std::vector<float> w = f32(name, (size_t)CH * CH);   // [out][in]
            std::vector<float> t((size_t)CH * CH);
            for (int o = 0; o < CH; o++)
                for (int i = 0; i < CH; i++) t[(size_t)i * CH + o] = w[(size_t)o * CH + i];
            return t;
        };
        d1_audio::weights W;
        W.in_taps = taps9(ds + "conv_in.weight");
        W.in_b = f32(ds + "conv_in.bias", CH);
        W.mid_taps = taps9(ds + "conv_mid.weight");
        W.mid_b = f32(ds + "conv_mid.bias", CH);
        W.mid_wt = transposed(ds + "lin_mid.weight");
        W.mid_lb = f32(ds + "lin_mid.bias", CH);
        W.end_taps = taps9(ds + "conv_end.weight");
        W.end_b = f32(ds + "conv_end.bias", CH);
        W.end_wt = transposed(ds + "lin_end.weight");
        W.end_lb = f32(ds + "lin_end.bias", CH);
        {   // lin_out reads feature c * 16 + h; the host lays its x out as h * 256 + c
            buffer<bf16> w = bf(ds + "lin_out.weight", (size_t)AD * FEAT);
            std::vector<uint16_t> r((size_t)AD * FEAT);
            const uint16_t* s = u16p(w.data());
            for (uint32_t o = 0; o < AD; o++)
                for (int h = 0; h < H3; h++)
                    for (int c = 0; c < CH; c++) r[(size_t)o * FEAT + h * CH + c] = s[(size_t)o * FEAT + c * H3 + h];
            pack(aw_linout, FEAT, 1024, [&](uint32_t row, uint32_t k) -> const uint16_t* { return row < AD ? r.data() + (size_t)row * FEAT + k : zero.data(); });
            a_lo_b = f32(ds + "lin_out.bias", AD);
        }
        const std::string t = "model.audio_encoder.lfm.";
        std::vector<aud_layer> L;
        for (int l = 0; st.has_tensor(t + "layers." + std::to_string(l) + ".operator_norm.weight"); l++) {
            const std::string p = t + "layers." + std::to_string(l) + ".";
            aud_layer a;
            a.op_norm = f32(p + "operator_norm.weight", AD);
            a.ffn_norm = f32(p + "ffn_norm.weight", AD);
            a.attn = st.has_tensor(p + "self_attn.q_proj.weight");
            if (a.attn) {
                const size_t DQ = (size_t)ANH * AHD, DK = (size_t)ANKV * AHD;
                buffer<bf16> wq = bf(p + "self_attn.q_proj.weight", DQ * AD);
                buffer<bf16> wk = bf(p + "self_attn.k_proj.weight", DK * AD);
                buffer<bf16> wv = bf(p + "self_attn.v_proj.weight", DK * AD);
                pack(a.w_in, AD, 2048, [&](uint32_t r, uint32_t k) -> const uint16_t* {
                    if (r >= DQ + 2 * DK) return zero.data();
                    const uint16_t* m = r < DQ ? u16p(wq.data()) : r < DQ + DK ? u16p(wk.data()) : u16p(wv.data());
                    const size_t rr = r < DQ ? r : r < DQ + DK ? r - DQ : r - DQ - DK;
                    return m + rr * AD + k;
                });
                pack_pad(a.w_o, AD, 1024, bf(p + "self_attn.out_proj.weight", (size_t)AD * DQ), AD);
                a.q_norm = f32(p + "self_attn.q_layernorm.weight", AHD);
                a.k_norm = f32(p + "self_attn.k_layernorm.weight", AHD);
            } else {
                pack_pad(a.w_in, AD, 3072, bf(p + "conv.in_proj.weight", (size_t)3 * AD * AD), 3 * AD);
                pack_pad(a.w_o, AD, 1024, bf(p + "conv.out_proj.weight", (size_t)AD * AD), AD);
                const std::vector<float> c = f32(p + "conv.conv.weight", (size_t)AD * 3);
                a.taps.resize((size_t)3 * AD);
                for (uint32_t d = 0; d < AD; d++)
                    for (int k = 0; k < 3; k++) a.taps[(size_t)k * AD + d] = c[(size_t)d * 3 + k];
            }
            // the FFN's 1792 hidden channels padded to 2048 (zero gate and up rows give zero channels)
            buffer<bf16> w1 = bf(p + "feed_forward.w1.weight", (size_t)AI * AD);
            buffer<bf16> w3 = bf(p + "feed_forward.w3.weight", (size_t)AI * AD);
            pack(a.w_glu, AD, 2 * AIP, [&](uint32_t r, uint32_t k) -> const uint16_t* {
                const auto [is_gate, ch] = d1_acc16::glu_row(r);
                if (ch >= AI) return zero.data();
                return u16p(is_gate ? w1.data() : w3.data()) + (size_t)ch * AD + k;
            });
            buffer<bf16> w2 = bf(p + "feed_forward.w2.weight", (size_t)AD * AI);
            pack(a.w_down, AIP, 1024, [&](uint32_t r, uint32_t k) -> const uint16_t* {
                return r < AD && k < AI ? u16p(w2.data()) + (size_t)r * AI + k : zero.data();
            });
            L.push_back(std::move(a));
        }
        if (L.empty()) throw std::runtime_error("d1_npu: no audio encoder layers in " + path);
        a_emb_norm = f32(t + "embedding_norm.weight", AD);
        const std::string m = "model.audio_projector.";
        a_ln_w = f32(m + "layer_norm.weight", AD);
        a_ln_b = f32(m + "layer_norm.bias", AD);
        pack_pad(aw_p1, AD, 2048, bf(m + "linear_1.weight", (size_t)2048 * AD), 2048);
        a_b1 = f32(m + "linear_1.bias", 2048);
        pack_pad(aw_p2, 2048, D, bf(m + "linear_2.weight", (size_t)D * 2048), D);
        a_b2 = f32(m + "linear_2.bias", D);
        a_inv.resize(AHD / 2);
        for (uint32_t i = 0; i < AHD / 2; i++) a_inv[i] = (float)(1.0 / std::pow(1e6, (double)(2 * i) / AHD));
        a_ds = std::move(W);
        aud = std::move(L);
    }

    void aud_grow(size_t rows) {
        if (rows > a_cap) {
            a_cap = rows;
            AX.assign(rows * AD, 0.0f);
            AB.assign(rows * AD, 0.0f);
            AQ.assign(rows * AD, 0.0f);
            AK.assign(rows * ANKV * AHD, 0.0f);
            AV.assign(rows * ANKV * AHD, 0.0f);
            AH.assign(rows * 2048, 0);
            AC.assign(rows * AD, 0);
        }
        const size_t xb = std::max(d1_acc16::x_bytes(rows, 2048), d1_acc16::x_bytes(CHUNK, d1_audio::FEAT));
        if (xb > a_xcap) {
            a_xcap = xb;
            axp = bo_maker.create_bo_buffer<uint8_t>(xb);
        }
        if (AS.empty()) AS.assign((size_t)CHUNK * d1_audio::FEAT, 0);
    }

    void aud_release() {
        if (a_cap <= AUD_KEEP) return;
        a_cap = a_xcap = 0;
        for (auto* v : {&AX, &AB, &AQ, &AK, &AV}) std::vector<float>().swap(*v);
        for (auto* v : {&AH, &AC}) std::vector<uint16_t>().swap(*v);
        axp = buffer<uint8_t>();
    }

    /// rows [c0, c0 + rows) of axp (Din columns) through w into y_in, or for A_GLU into hid
    void amm(int kind, buffer<uint8_t>& w, uint32_t Din, uint32_t c0, uint32_t rows) {
        npu_app& a = mm_app(kind, rows);
        if (kind == A_DOWN) {
            a(y_in, hid, w);
            return;
        }
        const size_t off = d1_acc16::x_bytes(c0, Din);
        axp.sync_range_to_device_exact(off, d1_acc16::x_bytes(rows, Din));
        if (kind == A_GLU) a(hid, bound_arg{&axp, off}, w);
        else a(y_in, bound_arg{&axp, off}, w);
    }

    /// rows [0, Rp) of AH (Din columns) packed into axp
    void aud_pack(uint32_t Din, uint32_t Rp) {
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (int g = 0; g < (int)Rp / 8; g++)
            d1_acc16::pack_group(axp.data() + d1_acc16::x_bytes(8 * g, Din), &AH[(size_t)8 * g * Din], Din, Din);
    }

    /// AH = bf16(rmsnorm(AX)) of rows [0, R), zero after; packed
    void aud_norm_pack(uint32_t R, uint32_t Rp, const std::vector<float>& w) {
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (int r = 0; r < (int)Rp; r++) {
            uint16_t* h = &AH[(size_t)r * AD];
            if ((uint32_t)r < R) norm_f32_to_bf(h, &AX[(size_t)r * AD], w.data(), AD, AEPS);
            else std::fill(h, h + AD, (uint16_t)0);
        }
        aud_pack(AD, Rp);
    }

    /// AX[r] += the chunk's y_in rows (pitch 1024, r < R)
    void aud_residual(uint32_t c0, uint32_t rows, uint32_t R) {
        y_in.sync_range_from_device_exact(0, (size_t)rows * 1024 * 2);
        const uint16_t* y = u16p(y_in.data());
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (int i = 0; i < (int)rows; i++) {
            if (c0 + i >= R) continue;
            float* x = &AX[(size_t)(c0 + i) * AD];
            const uint16_t* yr = y + (size_t)i * 1024;
            for (uint32_t d = 0; d < AD; d += 16) _mm512_storeu_ps(x + d, _mm512_add_ps(_mm512_loadu_ps(x + d), ld_bf(yr + d)));
        }
    }

    struct aud_clip { uint32_t r0, n; int frames; std::vector<float> mel; };

    /// one encoder + projector call over clips (back to back): each clip's tokens, and its encoder output
    void aud_group(const std::vector<d1_audio_clip>& clips, const std::vector<size_t>& idx, std::vector<buffer<bf16>>& out,
                   std::vector<std::vector<float>>* encoder) {
        const int nt = host_threads();
        std::vector<aud_clip> C;
        uint32_t R = 0;
        for (size_t j : idx) {
            aud_clip c;
            c.r0 = R;
            c.n = (uint32_t)d1_audio::tokens(clips[j].samples);
            c.mel = d1_audio::log_mel(clips[j].wave, clips[j].samples, nt);
            c.frames = d1_audio::frames(clips[j].samples);
            R += c.n;
            C.push_back(std::move(c));
        }
        const uint32_t Rp = (R + 511) / 512 * 512;
        aud_grow(Rp);
        std::vector<int> row_clip(Rp, -1), row_pos(Rp, 0);
        uint32_t maxn = 0;
        for (size_t b = 0; b < C.size(); b++) {
            for (uint32_t p = 0; p < C[b].n; p++) { row_clip[C[b].r0 + p] = (int)b; row_pos[C[b].r0 + p] = (int)p; }
            maxn = std::max(maxn, C[b].n);
        }
        std::vector<float> rc((size_t)maxn * AHD / 2), rs((size_t)maxn * AHD / 2);
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int p = 0; p < (int)maxn; p++)
            for (uint32_t i = 0; i < AHD / 2; i++) {
                const float a = (float)p * a_inv[i];
                rc[(size_t)p * AHD / 2 + i] = std::cos(a);
                rs[(size_t)p * AHD / 2 + i] = std::sin(a);
            }
        T.tick("a_mel");

        // downsampler (host, tiles of 8 tokens) + lin_out (NPU), a chunk of rows at a time
        for (uint32_t c0 = 0; c0 < Rp; c0 += CHUNK) {
            const uint32_t rows = std::min(CHUNK, Rp - c0);
            struct job { uint32_t b, a, e; };
            std::vector<job> jobs;
            for (uint32_t b = 0; b < C.size(); b++) {
                const uint32_t lo = std::max(C[b].r0, c0), hi = std::min(C[b].r0 + C[b].n, c0 + rows);
                for (uint32_t r = lo; r < hi; r += 8) jobs.push_back({b, r - C[b].r0, std::min(r + 8, hi) - C[b].r0});
            }
            if (R < c0 + rows) std::fill(AS.begin() + (size_t)(std::max(R, c0) - c0) * d1_audio::FEAT,
                                         AS.begin() + (size_t)rows * d1_audio::FEAT, (uint16_t)0);
            #pragma omp parallel num_threads(nt)
            {
                d1_audio::tile_scratch s;
                #pragma omp for schedule(dynamic)
                for (int j = 0; j < (int)jobs.size(); j++) {
                    const aud_clip& c = C[jobs[j].b];
                    d1_audio::downsample(a_ds, c.mel.data(), c.frames, (int)jobs[j].a, (int)jobs[j].e,
                                         &AS[(size_t)(c.r0 + jobs[j].a - c0) * d1_audio::FEAT], s, [](float v) { return f2bf(v); });
                }
            }
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int g = 0; g < (int)rows / 8; g++)
                d1_acc16::pack_group(axp.data() + d1_acc16::x_bytes(8 * g, d1_audio::FEAT), &AS[(size_t)8 * g * d1_audio::FEAT],
                                     d1_audio::FEAT, d1_audio::FEAT);
            T.tick("a_down");
            amm(A_LINOUT, aw_linout, d1_audio::FEAT, 0, rows);
            y_in.sync_range_from_device_exact(0, (size_t)rows * 1024 * 2);
            const uint16_t* y = u16p(y_in.data());
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int i = 0; i < (int)rows; i++) {
                float* x = &AX[(size_t)(c0 + i) * AD];
                if (c0 + i >= R) { std::fill(x, x + AD, 0.0f); continue; }
                for (uint32_t d = 0; d < AD; d++) x[d] = bf2f(y[(size_t)i * 1024 + d]) + a_lo_b[d];
            }
            T.tick("a_linout");
        }

        for (aud_layer& L : aud) {
            aud_norm_pack(R, Rp, L.op_norm);
            T.tick("a_norm");
            if (!L.attn) aud_conv(L, R, Rp, row_pos);
            else aud_attention(L, R, Rp, row_pos, rc, rs);
            for (uint32_t c0 = 0; c0 < Rp; c0 += CHUNK) {
                const uint32_t rows = std::min(CHUNK, Rp - c0);
                amm(A_O, L.w_o, AD, c0, rows);
                aud_residual(c0, rows, R);
            }
            T.tick("a_mm_o");
            aud_norm_pack(R, Rp, L.ffn_norm);
            for (uint32_t c0 = 0; c0 < Rp; c0 += CHUNK) {
                const uint32_t rows = std::min(CHUNK, Rp - c0);
                amm(A_GLU, L.w_glu, AD, c0, rows);
                amm(A_DOWN, L.w_down, AIP, c0, rows);
                aud_residual(c0, rows, R);
            }
            T.tick("a_ffn");
        }

        // the encoder's final norm (fp32, into AB), then the projector: LayerNorm, linear_1 + GELU, linear_2
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int r = 0; r < (int)Rp; r++) {
            uint16_t* o = &AH[(size_t)r * AD];
            if ((uint32_t)r >= R) { std::fill(o, o + AD, (uint16_t)0); continue; }
            const float* x = &AX[(size_t)r * AD];
            float* e = &AB[(size_t)r * AD];
            const float rr = 1.0f / std::sqrt(sum_sq_f32(x, AD) / (float)AD + AEPS);
            float mean = 0, var = 0;
            for (uint32_t d = 0; d < AD; d++) { e[d] = x[d] * rr * a_emb_norm[d]; mean += e[d]; }
            mean /= AD;
            for (uint32_t d = 0; d < AD; d++) var += (e[d] - mean) * (e[d] - mean);
            const float inv = 1.0f / std::sqrt(var / AD + AEPS);
            for (uint32_t d = 0; d < AD; d++) o[d] = f2bf((e[d] - mean) * inv * a_ln_w[d] + a_ln_b[d]);
        }
        if (encoder)
            for (size_t b = 0; b < C.size(); b++)
                (*encoder)[idx[b]].assign(AB.begin() + (size_t)C[b].r0 * AD, AB.begin() + (size_t)(C[b].r0 + C[b].n) * AD);
        aud_pack(AD, Rp);
        T.tick("a_ln");
        // linear_1 over every chunk first: its GELU output (2048 columns) is packed over the 768-column x
        std::vector<uint16_t> G1((size_t)Rp * 2048);
        for (uint32_t c0 = 0; c0 < Rp; c0 += CHUNK) {
            const uint32_t rows = std::min(CHUNK, Rp - c0);
            amm(A_P1, aw_p1, AD, c0, rows);
            y_in.sync_range_from_device_exact(0, (size_t)rows * 2048 * 2);
            const uint16_t* y = u16p(y_in.data());
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int i = 0; i < (int)rows; i++) {
                uint16_t* o = &G1[(size_t)(c0 + i) * 2048];
                for (uint32_t d = 0; d < 2048; d++) {
                    const float v = c0 + i < R ? bf2f(y[(size_t)i * 2048 + d]) + a_b1[d] : 0.0f;
                    o[d] = f2bf(0.5f * v * (1.0f + std::erf(v * 0.70710678118654752f)));
                }
            }
        }
        std::memcpy(AH.data(), G1.data(), G1.size() * 2);
        aud_pack(2048, Rp);
        T.tick("a_p1");
        for (size_t b = 0; b < C.size(); b++) out[idx[b]] = buffer<bf16>((size_t)C[b].n * D);
        for (uint32_t c0 = 0; c0 < Rp; c0 += CHUNK) {
            const uint32_t rows = std::min(CHUNK, Rp - c0);
            amm(A_P2, aw_p2, 2048, c0, rows);
            y_in.sync_range_from_device_exact(0, (size_t)rows * D * 2);
            const uint16_t* y = u16p(y_in.data());
            for (size_t b = 0; b < C.size(); b++) {
                const uint32_t lo = std::max(C[b].r0, c0), hi = std::min(C[b].r0 + C[b].n, c0 + rows);
                uint16_t* ob = u16p(out[idx[b]].data());
                #pragma omp parallel for num_threads(nt) schedule(static)
                for (int r = (int)lo; r < (int)hi; r++) {
                    const uint16_t* yr = y + (size_t)(r - c0) * D;
                    uint16_t* orow = ob + (size_t)(r - C[b].r0) * D;
                    for (uint32_t d = 0; d < D; d += 16) st_bf(orow + d, _mm512_add_ps(ld_bf(yr + d), _mm512_loadu_ps(&a_b2[d])));
                }
            }
        }
        T.tick("a_p2");
    }

    /// conv layer: in_proj -> B, C, x; C * causalconv3(B * x) into AH, packed
    void aud_conv(aud_layer& L, uint32_t R, uint32_t Rp, const std::vector<int>& row_pos) {
        const int nt = host_threads();
        for (uint32_t c0 = 0; c0 < Rp; c0 += CHUNK) {
            const uint32_t rows = std::min(CHUNK, Rp - c0);
            amm(A_CONV_IN, L.w_in, AD, c0, rows);
            y_in.sync_range_from_device_exact(0, (size_t)rows * 3072 * 2);
            T.tick("a_mm_in");
            const uint16_t* y = u16p(y_in.data());
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int i = 0; i < (int)rows; i++) {
                if (c0 + i >= R) continue;
                const uint16_t* row = y + (size_t)i * 3072;
                float* bx = &AB[(size_t)(c0 + i) * AD];
                for (uint32_t d = 0; d < AD; d += 16)
                    _mm512_storeu_ps(bx + d, _mm512_mul_ps(ld_bf(row + d), ld_bf(row + 2 * AD + d)));
                std::memcpy(&AC[(size_t)(c0 + i) * AD], row + AD, AD * 2);
            }
        }
        // out[t] = w0 bx[t - 2] + w1 bx[t - 1] + w2 bx[t], zero before the clip's first token
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int r = 0; r < (int)Rp; r++) {
            uint16_t* h = &AH[(size_t)r * AD];
            if ((uint32_t)r >= R) { std::fill(h, h + AD, (uint16_t)0); continue; }
            const int p = row_pos[r];
            const uint16_t* c = &AC[(size_t)r * AD];
            for (uint32_t d = 0; d < AD; d += 16) {
                __m512 acc = _mm512_mul_ps(_mm512_loadu_ps(&L.taps[2 * AD + d]), _mm512_loadu_ps(&AB[(size_t)r * AD + d]));
                if (p >= 1) acc = _mm512_fmadd_ps(_mm512_loadu_ps(&L.taps[AD + d]), _mm512_loadu_ps(&AB[(size_t)(r - 1) * AD + d]), acc);
                if (p >= 2) acc = _mm512_fmadd_ps(_mm512_loadu_ps(&L.taps[d]), _mm512_loadu_ps(&AB[(size_t)(r - 2) * AD + d]), acc);
                st_bf(h + d, _mm512_mul_ps(acc, ld_bf(c + d)));
            }
        }
        aud_pack(AD, Rp);
        T.tick("a_conv");
    }

    /// attention layer: qkv, q / k rmsnorm + RoPE (pairs i, i + 48), causal attention over the last 32 tokens of
    /// the clip (fp32), into AH, packed
    void aud_attention(aud_layer& L, uint32_t R, uint32_t Rp, const std::vector<int>& row_pos,
                       const std::vector<float>& rc, const std::vector<float>& rs) {
        const int nt = host_threads();
        const uint32_t DQ = ANH * AHD, DK = ANKV * AHD, H2 = AHD / 2;
        auto norm_rope = [&](float* y, const uint16_t* x, const float* w, const float* cs, const float* sn) {
            float a[AHD];
            float ss = 0;
            for (uint32_t i = 0; i < AHD; i++) { a[i] = bf2f(x[i]); ss += a[i] * a[i]; }
            const float r = 1.0f / std::sqrt(ss / (float)AHD + AEPS);
            for (uint32_t i = 0; i < AHD; i++) a[i] *= r * w[i];
            for (uint32_t i = 0; i < H2; i++) {
                y[i] = a[i] * cs[i] - a[i + H2] * sn[i];
                y[i + H2] = a[i + H2] * cs[i] + a[i] * sn[i];
            }
        };
        for (uint32_t c0 = 0; c0 < Rp; c0 += CHUNK) {
            const uint32_t rows = std::min(CHUNK, Rp - c0);
            amm(A_QKV, L.w_in, AD, c0, rows);
            y_in.sync_range_from_device_exact(0, (size_t)rows * 2048 * 2);
            T.tick("a_mm_qkv");
            const uint16_t* y = u16p(y_in.data());
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int i = 0; i < (int)rows; i++) {
                const uint32_t r = c0 + i;
                if (r >= R) continue;
                const uint16_t* row = y + (size_t)i * 2048;
                const float* cs = &rc[(size_t)row_pos[r] * H2];
                const float* sn = &rs[(size_t)row_pos[r] * H2];
                for (uint32_t h = 0; h < ANH; h++) norm_rope(&AQ[(size_t)r * DQ + h * AHD], row + h * AHD, L.q_norm.data(), cs, sn);
                for (uint32_t h = 0; h < ANKV; h++) norm_rope(&AK[(size_t)r * DK + h * AHD], row + DQ + h * AHD, L.k_norm.data(), cs, sn);
                for (uint32_t d = 0; d < DK; d++) AV[(size_t)r * DK + d] = bf2f(row[DQ + DK + d]);
            }
        }
        const float scale = 1.0f / std::sqrt((float)AHD);
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int r = 0; r < (int)Rp; r++) {
            uint16_t* h = &AH[(size_t)r * AD];
            if ((uint32_t)r >= R) { std::fill(h, h + AD, (uint16_t)0); continue; }
            const int n = std::min(row_pos[r] + 1, (int)AWIN);   // keys r - n + 1 .. r
            for (uint32_t hq = 0; hq < ANH; hq++) {
                const float* q = &AQ[(size_t)r * DQ + hq * AHD];
                const uint32_t g = hq / (ANH / ANKV);
                float s[AWIN], mx = -INFINITY;
                for (int j = 0; j < n; j++) {
                    const float* k = &AK[(size_t)(r - j) * DK + g * AHD];
                    __m512 acc = _mm512_setzero_ps();
                    for (uint32_t d = 0; d < AHD; d += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(q + d), _mm512_loadu_ps(k + d), acc);
                    s[j] = _mm512_reduce_add_ps(acc) * scale;
                    mx = std::max(mx, s[j]);
                }
                float sum = 0;
                for (int j = 0; j < n; j++) { s[j] = std::exp(s[j] - mx); sum += s[j]; }
                __m512 o[AHD / 16];
                for (uint32_t d = 0; d < AHD / 16; d++) o[d] = _mm512_setzero_ps();
                for (int j = 0; j < n; j++) {
                    const __m512 p = _mm512_set1_ps(s[j] / sum);
                    const float* v = &AV[(size_t)(r - j) * DK + g * AHD];
                    for (uint32_t d = 0; d < AHD / 16; d++) o[d] = _mm512_fmadd_ps(p, _mm512_loadu_ps(v + 16 * d), o[d]);
                }
                for (uint32_t d = 0; d < AHD / 16; d++) st_bf(h + hq * AHD + 16 * d, o[d]);
            }
        }
        aud_pack(AD, Rp);
        T.tick("a_attn");
    }

    std::vector<buffer<bf16>> encode_audio(const std::vector<d1_audio_clip>& clips, std::vector<std::vector<float>>* encoder) {
        if (aud.empty()) throw std::runtime_error("d1_npu: the audio encoder is not loaded");
        for (const d1_audio_clip& c : clips)
            if (c.samples < 0 || (c.samples > 0 && !c.wave) || d1_audio::tokens(c.samples) > max_len)
                throw std::invalid_argument("d1_npu: bad audio clip");
        std::vector<buffer<bf16>> out(clips.size());
        if (encoder) encoder->assign(clips.size(), {});
        d1_array_lock array(ll.ready);
        T.start();
        size_t tokens = 0, n = 0;
        std::vector<size_t> group;
        for (size_t j = 0; j < clips.size(); j++) {
            const size_t nt = (size_t)d1_audio::tokens(clips[j].samples);
            if (!group.empty() && n + nt > (size_t)max_len) { aud_group(clips, group, out, encoder); group.clear(); n = 0; }
            group.push_back(j);
            n += nt;
            tokens += nt;
        }
        if (!group.empty()) aud_group(clips, group, out, encoder);
        aud_release();
        T.print((int)tokens, (int)tokens);
        return out;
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
void d1_npu::load_vision(const std::string& path) { _impl->load_vision(path); }
bool d1_npu::has_vision() const { return !_impl->vis.empty(); }
std::vector<buffer<bf16>> d1_npu::encode_images(const std::vector<d1_image>& images, std::vector<std::vector<float>>* tower) {
    return _impl->encode_images(images, tower);
}
void d1_npu::load_audio(const std::string& path) { _impl->load_audio(path); }
bool d1_npu::has_audio() const { return !_impl->aud.empty(); }
int d1_npu::audio_tokens(int samples) { return d1_audio::tokens(samples); }
std::vector<float> d1_npu::audio_mel(const float* wave, int samples, int* frames) {
    if (frames) *frames = d1_audio::frames(samples);
    return d1_audio::log_mel(wave, samples, host_threads());
}
std::vector<buffer<bf16>> d1_npu::encode_audio(const std::vector<d1_audio_clip>& clips, std::vector<std::vector<float>>* encoder) {
    return _impl->encode_audio(clips, encoder);
}
