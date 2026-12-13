// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1o_npu.cpp
/// \brief The d1-omni-600M trunk and decision head (see d1o_npu.hpp).
///
/// Trunk block l: h += op(rmsnorm(h)); h += w2(silu(w1 x) * w3 x), x = rmsnorm(h). op is a short convolution
/// (in_proj -> b, c, u; y[t] = w0 bx[t-1] + w1 bx[t] + w2 bx[t+1]; out_proj(c * y)) or GQA attention (16 query heads,
/// 8 key/value heads of 64, RMSNorm on q and k, RoPE over the media and text positions). Media rows read only media
/// rows (attention keys, and the convolution's right neighbour of the last media row is dropped), so the media run
/// once per request; every question's text then reads their keys, values and last bx.
///
/// Head: h + type_emb[qtype], 2 pre-norm transformer layers (LayerNorm, MHA with biases, ReLU FFN) over each
/// question's text rows, then LayerNorm -> Linear -> GELU -> Linear(1) at the markers. Only the markers are read
/// after the last layer's attention, so its out_proj and FFN run on the marker rows alone.
#include "models/d1o/d1o_npu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

#include <omp.h>

#include "nlohmann/json.hpp"
#include "d1o_attn.hpp"
#include "d1o_audio.hpp"
#include "d1o_gemm.hpp"
#include "d1o_simd.hpp"
#include "d1o_util.hpp"
#include "d1o_vision.hpp"

using namespace d1o;

namespace {

constexpr int D = 1024, HD = 64, HEADS = 16, KV_HEADS = 8, QKV = 3 * D;
constexpr int HIDDEN = 4608;      // trunk FFN
constexpr int FFN_SPLIT = 2560;   // gate+up as two weights: a weight packs at most 8192 columns
constexpr int HEAD_FF = 4096;     // head FFN
constexpr int CHUNK = 1792;       // FFN rows per pass: what one streamed K=4608 call takes
constexpr int TYPES = 3;

}  // namespace

struct d1o_npu::Impl {
    struct layer_t {
        bool attn = false;
        std::vector<float> op_norm, ffn_norm;
        std::vector<float> taps;           // conv: 3 x D, tap-major
        std::vector<float> q_norm, k_norm;  // attention: HD each
        int op = -1, out = -1, ffn[2] = {-1, -1}, w2 = -1;   // gemm weights (op: in_proj, or q|k|v)
        bool w2_exact = false;                               // run_ffn takes no exact_a w2
    };
    struct head_layer_t {
        std::vector<float> n1w, n1b, n2w, n2b;
        int in = -1, out = -1, l1 = -1, l2 = -1;
    };
    /// what the text reads of the media prefix
    struct media_t {
        int P = 0;
        std::vector<std::vector<uint16_t>> k, v;   // per attention layer, P rows of 16 heads (the 8 K/V heads twice)
        std::vector<std::vector<float>> bx_last;   // per conv layer, b * u of the last media row
    };

    float eps = 1e-5f;
    std::vector<layer_t> layers;
    std::vector<uint16_t> embed;   // [vocab][D] bf16
    int vocab = 0;
    std::vector<float> emb_norm;
    std::vector<float> inv_freq;   // HD / 2
    std::vector<float> type_emb;   // [TYPES][D]
    std::vector<head_layer_t> head;
    std::vector<float> sc_nw, sc_nb, sc_w1, sc_b1, sc_w2;   // scorer: LayerNorm, Linear(D, D), Linear(D, 1)
    float sc_b2 = 0;

    std::mutex npu_lock;
    d1o_launch ll{{"cold_mm", "mm_then_attn", "attn_then_mm"}, "D1O"};   // before attn, which points to it
    std::unique_ptr<d1o_gemm> gemm;
    std::unique_ptr<d1o_attn> attn;
    bool prof = false;
    bool fuse_ffn = true;   // the FFN as one d1o_gemm::run_ffn (D1O_NO_FUSE=1: gate+up, then w2, through fp32 hidden rows)
    std::map<std::string, double> stage_ms;   // D1O_PROF: time per stage of one score() call
    /// adds the time from construction to stop() (or destruction) to stage_ms[name] (D1O_PROF only)
    struct stage_t {
        Impl* s;
        const char* name;
        clk::time_point t0 = clk::now();
        void stop() {
            if (s && s->prof) s->stage_ms[name] += ms_since(t0);
            s = nullptr;
        }
        ~stage_t() { stop(); }
    };
    std::string dump_dir;   // D1O_DUMP=<dir>: write the text rows after each stage as raw float32 (numerics bisection)
    std::set<std::string> host_attn;   // D1O_HOST_ATTN=trunk,head,headlast: those attention calls on the host (experiment)

    /// D1O_DUMP_ONLY=<name>,<name>...: only those dumps (the others take time that can hide a race)
    static bool dump_wanted(const std::string& name) {
        static const std::set<std::string> only = [] {
            std::set<std::string> s;
            std::stringstream ss(std::getenv("D1O_DUMP_ONLY") ? std::getenv("D1O_DUMP_ONLY") : "");
            for (std::string t; std::getline(ss, t, ',');) s.insert(t);
            return s;
        }();
        return only.empty() || only.count(name);
    }
    void dump(const std::string& name, const float* p, size_t n) const {
        if (dump_dir.empty() || !dump_wanted(name)) return;
        std::ofstream f(dump_dir + "/" + name + ".f32", std::ios::binary);
        f.write((const char*)p, (std::streamsize)(n * sizeof(float)));
    }
    void dump16(const std::string& name, const uint16_t* p, size_t n) const {
        if (dump_dir.empty() || !dump_wanted(name)) return;
        std::ofstream f(dump_dir + "/" + name + ".bf16", std::ios::binary);
        f.write((const char*)p, (std::streamsize)(n * sizeof(uint16_t)));
    }

    // scratch, grown as needed
    std::vector<float> x, buf, bx, hid;

    std::filesystem::path weights_path;   // model.safetensors
    int vision_layers = 0;                 // 0: no vision tower in the package
    std::mutex vision_mu;
    std::unique_ptr<d1o_vision> vision;    // loaded on the first image
    std::vector<float> encode_crops(const std::vector<d1o_crop>& crops);
    int audio_layers = 0;                  // 0: no audio encoder in the package
    std::mutex audio_mu;
    std::unique_ptr<d1o_audio> audio;      // loaded on the first clip
    std::vector<float> encode_audio(const float* pcm, size_t n);

    Impl(const std::string& model_dir, const std::string& xclbin_dir, npu_xclbin_manager* mgr);
    void load(st_file& st, const nlohmann::json& tc);
    std::vector<std::vector<float>> score(const float* prefix, int P, const std::vector<d1o_question>& qs);

    void trunk_media(const float* prefix, int P, media_t& m);
    void trunk_text(float* h, const std::vector<int>& t0, const media_t& m);
    std::vector<std::vector<float>> run_head(const float* h, const std::vector<int>& t0, const std::vector<d1o_question>& qs);

    void ffn(const layer_t& L, float* h, int r0, int r1);
    void head_ffn(const head_layer_t& L, float* h, int rows);
    void qkv_row(const layer_t& L, const float* src, int pos, uint16_t* q, uint16_t* k, uint16_t* v) const;
    void zero_pads(const attn_layout& lay) { d1o::zero_pads(*attn, lay); }
    void run_attn(const attn_layout& lay, const char* site) {
        host_attn.count(site) ? attn->run_host(lay.seqs) : attn->run(lay.seqs);
    }
    /// out_proj of attention output rows (O rows orow[r]) added into h rows [0, rows)
    void attn_out(int weight, const std::vector<int>& orow, float* h);
    float* grow(std::vector<float>& v, size_t n) {
        if (v.size() < n) v.resize(n);
        return v.data();
    }
};

d1o_npu::Impl::Impl(const std::string& model_dir, const std::string& xclbin_dir, npu_xclbin_manager* mgr) {
    namespace fs = std::filesystem;
    const fs::path dir(model_dir);
    std::ifstream cf(dir / "config.json");
    if (!cf) throw std::runtime_error("d1o: no config.json in " + model_dir);
    const nlohmann::json cfg = nlohmann::json::parse(cf);
    const auto& tc = cfg.at("text_config");
    if (tc.at("hidden_size") != D || tc.at("num_attention_heads") != HEADS || tc.at("num_key_value_heads") != KV_HEADS ||
        tc.at("conv_L_cache") != 3)
        throw std::runtime_error("d1o: config.json is not d1-omni-600M");
    if (cfg.value("head_layers", 2) < 1) throw std::runtime_error("d1o: no head layers");
    eps = tc.at("norm_eps").get<float>();
    // HF's LFM2 RoPE: inv_freq = 1 / theta^(2i / HD) in float32
    const float theta = tc.at("rope_theta").get<float>();
    for (int i = 0; i < HD / 2; ++i) inv_freq.push_back(1.0f / std::pow(theta, (float)(2 * i) / HD));
    if (const char* e = std::getenv("D1O_PROF")) prof = std::atoi(e) != 0;
    if (const char* e = std::getenv("D1O_NO_FUSE")) fuse_ffn = std::atoi(e) == 0;
    if (const char* e = std::getenv("D1O_DUMP")) dump_dir = e;
    if (const char* e = std::getenv("D1O_HOST_ATTN")) {
        std::stringstream ss(e);
        for (std::string t; std::getline(ss, t, ',');) host_attn.insert(t);
    }

    npu_app_manager* gemm_mgr = mgr->register_xclbin((fs::path(xclbin_dir) / "gemm.xclbin").string());
    gemm = std::make_unique<d1o_gemm>(gemm_mgr, &npu_lock);
    // d1o.switches (FLM_Xclbin/LiquidAI/d1o_switches, built with this gemm.xclbin and attn.xclbin): the attention runs
    // in the GEMM's context; runlists need preemption off
    if (!mgr->is_preemption_enabled() && ll.ensure(gemm_mgr, (fs::path(xclbin_dir) / "d1o.switches").string())) {
        header_print("d1o", "attention shares the GEMM hardware context (control-packet switches)");
        attn = std::make_unique<d1o_attn>(gemm_mgr, &npu_lock, &ll);
    } else {
        attn = std::make_unique<d1o_attn>(mgr->register_xclbin((fs::path(xclbin_dir) / "attn.xclbin").string()), &npu_lock);
    }
    head.resize(cfg.value("head_layers", 2));
    weights_path = dir / "model.safetensors";
    st_file st(weights_path);
    load(st, tc);
    if (cfg.contains("vision_config") && st.has("vision.projector.linear_2.bias")) {   // the bias: a --bfp16 package renames the weight
        const auto& vc = cfg["vision_config"];
        if (vc.at("hidden_size") != 768 || vc.at("num_attention_heads") != 12 || vc.at("intermediate_size") != 3072 ||
            vc.at("patch_size") != 16 || vc.at("num_patches") != 256 || vc.at("hidden_act") != "gelu_pytorch_tanh")
            throw std::runtime_error("d1o: vision_config is not d1-omni-600M's");
        vision_layers = vc.at("num_hidden_layers").get<int>();
    }
    if (cfg.contains("audio_config") && st.has("audio.residual.up.bias")) {   // (same)
        const auto& ac = cfg["audio_config"];
        if (ac.at("feat_in") != 128 || ac.at("d_model") != 512 || ac.at("subsampling_conv_channels") != 256 ||
            ac.at("ff_expansion_factor") != 4 || ac.at("n_heads") != 8 || ac.at("conv_kernel_size") != 9 || ac.at("residual_width") != 512)
            throw std::runtime_error("d1o: audio_config is not d1-omni-600M's");
        audio_layers = ac.at("n_layers").get<int>();
    }
}

void d1o_npu::Impl::load(st_file& st, const nlohmann::json& tc) {
    vocab = tc.at("vocab_size").get<int>();
    embed = st.read<uint16_t>("encoder.embed_tokens.weight", "BF16", {vocab, D});
    emb_norm = st.read<float>("encoder.embedding_norm.weight", "F32", {D});

    // Which products keep A in bf16 (exact_a, twice the rows): out_proj by default, the precision study's pick;
    // D1O_EXACT=op,out,ffn,w2 (or none) for A/B runs.
    std::string exact = "out";
    if (const char* e = std::getenv("D1O_EXACT")) exact = e;
    auto is_exact = [&](const char* what) { return ("," + exact + ",").find("," + std::string(what) + ",") != std::string::npos; };

    const auto types = tc.at("layer_types").get<std::vector<std::string>>();
    layers.resize(types.size());
    for (size_t i = 0; i < types.size(); ++i) {
        layer_t& L = layers[i];
        const std::string p = "encoder.layers." + std::to_string(i) + ".";
        L.attn = types[i] == "full_attention";
        L.op_norm = st.read<float>(p + "operator_norm.weight", "F32", {D});
        L.ffn_norm = st.read<float>(p + "ffn_norm.weight", "F32", {D});
        // channel orders the converter calibrated (absent: in order); q, k, v share theirs, as do w1 and w3
        std::vector<int32_t> perm[4];
        const char* perm_names[4] = {"op", "out", "ffn", "w2"};
        for (int k = 0; k < 4; ++k) {
            const std::string n = "npu_perm." + p + perm_names[k];
            if (st.has(n)) perm[k] = st.read<int32_t>(n, "I32", {k == 3 ? HIDDEN : D});
        }
        auto pp = [&](int k) { return perm[k].empty() ? nullptr : perm[k].data(); };
        // package_d1_omni.py --bfp16 stores these weights encoded (<name>.bfp16), their rows already in the orders below
        const bool enc = st.has(p + "feed_forward.w1.weight.bfp16");
        auto bfp = [&](const std::string& name, int N, int K) { return st.read<uint8_t>(name + ".bfp16", "U8", {N, K / 8 * 9}); };
        if (enc) {
            if (L.attn) {
                auto q = bfp(p + "self_attn.q_proj.weight", D, D);
                const auto k = bfp(p + "self_attn.k_proj.weight", KV_HEADS * HD, D);
                const auto v = bfp(p + "self_attn.v_proj.weight", KV_HEADS * HD, D);
                q.insert(q.end(), k.begin(), k.end());
                q.insert(q.end(), v.begin(), v.end());
                L.op = gemm->add_weight_bfp16(q.data(), 2 * D, D, nullptr, pp(0), is_exact("op"));
                L.out = gemm->add_weight_bfp16(bfp(p + "self_attn.out_proj.weight", D, D).data(), D, D, nullptr, pp(1), is_exact("out"));
            } else {
                L.op = gemm->add_weight_bfp16(bfp(p + "conv.in_proj.weight", QKV, D).data(), QKV, D, nullptr, pp(0), is_exact("op"));
                L.out = gemm->add_weight_bfp16(bfp(p + "conv.out_proj.weight", D, D).data(), D, D, nullptr, pp(1), is_exact("out"));
            }
        } else if (L.attn) {
            auto q = st.read<uint16_t>(p + "self_attn.q_proj.weight", "BF16", {D, D});
            auto k = st.read<uint16_t>(p + "self_attn.k_proj.weight", "BF16", {KV_HEADS * HD, D});
            auto v = st.read<uint16_t>(p + "self_attn.v_proj.weight", "BF16", {KV_HEADS * HD, D});
            q.insert(q.end(), k.begin(), k.end());
            q.insert(q.end(), v.begin(), v.end());
            L.op = gemm->add_weight(q.data(), 2 * D, D, nullptr, pp(0), is_exact("op"));
            L.out = gemm->add_weight(st.read<uint16_t>(p + "self_attn.out_proj.weight", "BF16", {D, D}).data(), D, D, nullptr, pp(1),
                                     is_exact("out"));
        } else {
            L.op = gemm->add_weight(st.read<uint16_t>(p + "conv.in_proj.weight", "BF16", {QKV, D}).data(), QKV, D, nullptr, pp(0),
                                    is_exact("op"));
            L.out = gemm->add_weight(st.read<uint16_t>(p + "conv.out_proj.weight", "BF16", {D, D}).data(), D, D, nullptr, pp(1),
                                     is_exact("out"));
        }
        if (L.attn) {
            L.q_norm = st.read<float>(p + "self_attn.q_layernorm.weight", "F32", {HD});
            L.k_norm = st.read<float>(p + "self_attn.k_layernorm.weight", "F32", {HD});
        } else {
            const auto w = st.read<float>(p + "conv.conv.weight", "F32", {D, 1, 3});
            L.taps.resize(3 * D);
            for (int c = 0; c < D; ++c)
                for (int t = 0; t < 3; ++t) L.taps[t * D + c] = w[c * 3 + t];
        }
        L.w2_exact = is_exact("w2");
        if (enc) {   // w1 / w3 rows and w2 columns already in the hidden order below
            const auto w1 = bfp(p + "feed_forward.w1.weight", HIDDEN, D), w3 = bfp(p + "feed_forward.w3.weight", HIDDEN, D);
            L.ffn[0] = gemm->add_swiglu_bfp16(w1.data(), w3.data(), 0, FFN_SPLIT, D, pp(2), is_exact("ffn"));
            L.ffn[1] = gemm->add_swiglu_bfp16(w1.data(), w3.data(), FFN_SPLIT, HIDDEN, D, pp(2), is_exact("ffn"));
            L.w2 = gemm->add_weight_bfp16(bfp(p + "feed_forward.w2.weight", D, HIDDEN).data(), D, HIDDEN, nullptr, nullptr, L.w2_exact);
            continue;
        }
        auto w1 = st.read<uint16_t>(p + "feed_forward.w1.weight", "BF16", {HIDDEN, D});
        auto w3 = st.read<uint16_t>(p + "feed_forward.w3.weight", "BF16", {HIDDEN, D});
        auto w2 = st.read<uint16_t>(p + "feed_forward.w2.weight", "BF16", {D, HIDDEN});
        // w2's channel order becomes the hidden order itself: hidden unit k is unit perm[3][k] of the checkpoint (w1 and w3
        // rows, w2 columns). The same products in the same order, but w2 then reads its A in order (what run_ffn needs).
        if (!perm[3].empty()) {
            const std::vector<uint16_t> r1 = w1, r3 = w3, r2 = w2;
            for (int k = 0; k < HIDDEN; ++k) {
                const int u = perm[3][k];
                std::copy_n(r1.begin() + (size_t)u * D, D, w1.begin() + (size_t)k * D);
                std::copy_n(r3.begin() + (size_t)u * D, D, w3.begin() + (size_t)k * D);
                for (int n = 0; n < D; ++n) w2[(size_t)n * HIDDEN + k] = r2[(size_t)n * HIDDEN + u];
            }
        }
        L.ffn[0] = gemm->add_swiglu(w1.data(), w3.data(), 0, FFN_SPLIT, D, pp(2), is_exact("ffn"));
        L.ffn[1] = gemm->add_swiglu(w1.data(), w3.data(), FFN_SPLIT, HIDDEN, D, pp(2), is_exact("ffn"));
        L.w2 = gemm->add_weight(w2.data(), D, HIDDEN, nullptr, nullptr, L.w2_exact);
    }

    type_emb = st.read<float>("head.type_emb.weight", "F32", {TYPES, D});
    for (size_t i = 0; i < head.size(); ++i) {
        head_layer_t& H = head[i];
        const std::string p = "head.head.layers." + std::to_string(i) + ".";
        H.n1w = st.read<float>(p + "norm1.weight", "F32", {D});
        H.n1b = st.read<float>(p + "norm1.bias", "F32", {D});
        H.n2w = st.read<float>(p + "norm2.weight", "F32", {D});
        H.n2b = st.read<float>(p + "norm2.bias", "F32", {D});
        auto weight = [&](const std::string& name, const std::string& bias, int N, int K) {   // bf16, or encoded (--bfp16)
            const auto b = st.read<float>(p + bias, "F32", {N});
            if (st.has(p + name + ".bfp16"))
                return gemm->add_weight_bfp16(st.read<uint8_t>(p + name + ".bfp16", "U8", {N, K / 8 * 9}).data(), N, K, b.data());
            return gemm->add_weight(st.read<uint16_t>(p + name, "BF16", {N, K}).data(), N, K, b.data());
        };
        H.in = weight("self_attn.in_proj_weight", "self_attn.in_proj_bias", QKV, D);
        H.out = weight("self_attn.out_proj.weight", "self_attn.out_proj.bias", D, D);
        H.l1 = weight("linear1.weight", "linear1.bias", HEAD_FF, D);
        H.l2 = weight("linear2.weight", "linear2.bias", D, HEAD_FF);
    }
    sc_nw = st.read<float>("head.scorer.0.weight", "F32", {D});
    sc_nb = st.read<float>("head.scorer.0.bias", "F32", {D});
    const auto w1 = st.read<uint16_t>("head.scorer.1.weight", "BF16", {D, D});
    sc_w1.resize(w1.size());
    for (size_t i = 0; i < w1.size(); ++i) sc_w1[i] = from_bf16(w1[i]);
    sc_b1 = st.read<float>("head.scorer.1.bias", "F32", {D});
    sc_w2 = st.read<float>("head.scorer.3.weight", "F32", {1, D});
    sc_b2 = st.read<float>("head.scorer.3.bias", "F32", {1})[0];
}

/// q (16 heads), k and v (8 heads) of one row (src: the q|k|v product) at position pos, to bf16 rows of 16 heads
void d1o_npu::Impl::qkv_row(const layer_t& L, const float* src, int pos, uint16_t* q, uint16_t* k, uint16_t* v) const {
    float c[HD / 2], s[HD / 2], t[HD];
    for (int i = 0; i < HD / 2; ++i) {
        const float f = inv_freq[i] * (float)pos;
        c[i] = std::cos(f);
        s[i] = std::sin(f);
    }
    // RMSNorm over the head, then RoPE (rotate_half: the two halves of the head are the pairs)
    auto norm_rope = [&](const float* x, const std::vector<float>& w, uint16_t* out0, uint16_t* out1) {
        rmsnorm(x, w.data(), eps, t, HD);
        for (int i = 0; i < HD / 2; ++i) {
            const float a = t[i], b = t[i + HD / 2];
            out0[i] = to_bf16(a * c[i] - b * s[i]);
            out0[i + HD / 2] = to_bf16(b * c[i] + a * s[i]);
        }
        if (out1) std::memcpy(out1, out0, HD * sizeof(uint16_t));
    };
    for (int h = 0; h < HEADS; ++h) norm_rope(src + h * HD, L.q_norm, q + h * HD, nullptr);
    // GQA: query heads 2g and 2g + 1 read key/value head g
    for (int g = 0; g < KV_HEADS; ++g) {
        norm_rope(src + D + g * HD, L.k_norm, k + 2 * g * HD, k + (2 * g + 1) * HD);
        const float* vs = src + D + KV_HEADS * HD + g * HD;
        for (int i = 0; i < HD; ++i) v[2 * g * HD + i] = v[(2 * g + 1) * HD + i] = to_bf16(vs[i]);
    }
}

void d1o_npu::Impl::attn_out(int weight, const std::vector<int>& orow, float* h) {
    const uint16_t* o = attn->o();
    gemm->run(
        [&](int r, float* tmp) {
            const uint16_t* src = o + (size_t)orow[r] * D;
            for (int i = 0; i < D; ++i) tmp[i] = from_bf16(src[i]);
            return (const float*)tmp;
        },
        (int)orow.size(), {{weight, h, D, d1o_gemm::epi::add}});
}

/// h rows [r0, r1) += w2(silu(w1 x) * w3 x), x = rmsnorm(h), in chunks of CHUNK rows
void d1o_npu::Impl::ffn(const layer_t& L, float* h, int r0, int r1) {
    if (fuse_ffn && !L.w2_exact) {   // the norm runs inside the pack of x, the hidden rows stay packed
        stage_t st{this, "gemm ffn"};
        gemm->run_ffn(
            [&](int r, float* tmp) {
                rmsnorm(h + (size_t)(r0 + r) * D, L.ffn_norm.data(), eps, tmp, D);
                return (const float*)tmp;
            },
            r1 - r0, L.ffn[0], L.ffn[1], L.w2, h + (size_t)r0 * D, D);
        return;
    }
    for (int c0 = r0; c0 < r1; c0 += CHUNK) {
        const int n = std::min(CHUNK, r1 - c0);
        float* xs = grow(x, (size_t)n * D);
        float* hs = grow(hid, (size_t)n * HIDDEN);
        {
            stage_t st{this, "ffn norm"};
#pragma omp parallel for num_threads(d1o_simd::threads())
            for (int r = 0; r < n; ++r) rmsnorm(h + (size_t)(c0 + r) * D, L.ffn_norm.data(), eps, xs + (size_t)r * D, D);
        }
        {
            stage_t st{this, "gemm w1w3"};
            gemm->run(xs, D, n, {{L.ffn[0], hs, HIDDEN, d1o_gemm::epi::swiglu}, {L.ffn[1], hs + FFN_SPLIT, HIDDEN, d1o_gemm::epi::swiglu}});
        }
        stage_t st{this, "gemm w2"};
        gemm->run(hs, HIDDEN, n, {{L.w2, h + (size_t)c0 * D, D, d1o_gemm::epi::add}});
    }
}

/// h rows [0, rows) += linear2(relu(linear1(layernorm(h))))
void d1o_npu::Impl::head_ffn(const head_layer_t& L, float* h, int rows) {
    for (int c0 = 0; c0 < rows; c0 += CHUNK) {
        const int n = std::min(CHUNK, rows - c0);
        float* xs = grow(x, (size_t)n * D);
        float* hs = grow(hid, (size_t)n * HEAD_FF);
#pragma omp parallel for num_threads(d1o_simd::threads())
        for (int r = 0; r < n; ++r) layernorm(h + (size_t)(c0 + r) * D, L.n2w.data(), L.n2b.data(), eps, xs + (size_t)r * D, D);
        gemm->run(xs, D, n, {{L.l1, hs, HEAD_FF, d1o_gemm::epi::relu}});
        gemm->run(hs, HEAD_FF, n, {{L.l2, h + (size_t)c0 * D, D, d1o_gemm::epi::add}});
    }
}

void d1o_npu::Impl::trunk_media(const float* prefix, int P, media_t& m) {
    const int NL = (int)layers.size();
    m.P = P;
    m.k.assign(NL, {});
    m.v.assign(NL, {});
    m.bx_last.assign(NL, {});
    std::vector<float> h(prefix, prefix + (size_t)P * D);

    // keep[l]: the first media row whose layer-l output is still read. Up to the last attention layer every row is
    // (its keys); after it the text reads only bx of row P - 1 at each later conv layer, which needs one more row to
    // the left per conv layer before it. The last layer's output is never read.
    int last_attn = -1;
    for (int l = 0; l < NL; ++l)
        if (layers[l].attn) last_attn = l;
    std::vector<int> keep(NL, 0);
    keep[NL - 1] = P;
    for (int l = NL - 2; l >= std::max(last_attn, 0); --l) keep[l] = std::max(0, keep[l + 1] - 1);

    int r0 = 0;   // rows [r0, P) of h are this layer's input
    for (int l = 0; l < NL; ++l) {
        const layer_t& L = layers[l];
        const int n = P - r0;
        float* xs = grow(x, (size_t)P * D);
        float* bs = grow(buf, (size_t)P * QKV);
#pragma omp parallel for num_threads(d1o_simd::threads())
        for (int r = r0; r < P; ++r) rmsnorm(&h[(size_t)r * D], L.op_norm.data(), eps, xs + (size_t)r * D, D);
        gemm->run(xs + (size_t)r0 * D, D, n, {{L.op, bs + (size_t)r0 * QKV, QKV}});
        if (L.attn) {
            // every media row is this layer's input (r0 is 0 up to the last attention layer)
            m.k[l].resize((size_t)P * D);
            m.v[l].resize((size_t)P * D);
            attn_layout lay;
            const auto [q0, kv0] = lay.add(P, P);   // the first Q / O row is Q_ROW0, not 0
            attn->reserve(lay.q_rows, lay.kv_rows);
            uint16_t *q = attn->q() + (size_t)q0 * D, *k = m.k[l].data(), *v = m.v[l].data();
#pragma omp parallel for num_threads(d1o_simd::threads())
            for (int r = 0; r < P; ++r)
                qkv_row(L, bs + (size_t)r * QKV, r, q + (size_t)r * D, k + (size_t)r * D, v + (size_t)r * D);
            std::memcpy(attn->k() + (size_t)kv0 * D, k, (size_t)P * D * 2);
            std::memcpy(attn->v() + (size_t)kv0 * D, v, (size_t)P * D * 2);
            zero_pads(lay);
            run_attn(lay, "trunk");
            std::vector<int> orow;
            for (int r = keep[l]; r < P; ++r) orow.push_back(q0 + r);
            attn_out(L.out, orow, &h[(size_t)keep[l] * D]);
        } else {
            float* bxs = grow(bx, (size_t)P * D);
#pragma omp parallel for num_threads(d1o_simd::threads())
            for (int r = r0; r < P; ++r) {
                const float *b = bs + (size_t)r * QKV, *u = b + 2 * D;
                for (int i = 0; i < D; ++i) bxs[(size_t)r * D + i] = b[i] * u[i];
            }
            m.bx_last[l].assign(bxs + (size_t)(P - 1) * D, bxs + (size_t)P * D);
            if (keep[l] >= P) break;   // the last layer: only its bx is read
            // y[t] = w0 bx[t-1] + w1 bx[t] + w2 bx[t+1]; the last media row drops its right neighbour (the text)
#pragma omp parallel for num_threads(d1o_simd::threads())
            for (int r = keep[l]; r < P; ++r) {
                const float* c = bs + (size_t)r * QKV + D;
                const float* mid = bxs + (size_t)r * D;
                const float* left = r > 0 ? mid - D : nullptr;
                const float* right = r < P - 1 ? mid + D : nullptr;
                float* out = xs + (size_t)r * D;
                for (int i = 0; i < D; ++i) {
                    float y = L.taps[D + i] * mid[i];
                    if (left) y += L.taps[i] * left[i];
                    if (right) y += L.taps[2 * D + i] * right[i];
                    out[i] = c[i] * y;
                }
            }
            gemm->run(xs + (size_t)keep[l] * D, D, P - keep[l], {{L.out, &h[(size_t)keep[l] * D], D, d1o_gemm::epi::add}});
        }
        ffn(L, h.data(), keep[l], P);
        r0 = keep[l];
    }
}

void d1o_npu::Impl::trunk_text(float* h, const std::vector<int>& t0, const media_t& m) {
    const int nq = (int)t0.size() - 1, T = t0[nq], P = m.P;
    std::vector<int> qid(T);   // row -> question
    for (int j = 0; j < nq; ++j)
        for (int r = t0[j]; r < t0[j + 1]; ++r) qid[r] = j;
    const std::vector<float> zeros(D, 0.0f);

    for (size_t l = 0; l < layers.size(); ++l) {
        const layer_t& L = layers[l];
        float* xs = grow(x, (size_t)T * D);
        float* bs = grow(buf, (size_t)T * QKV);
        {
            stage_t st{this, "op norm"};
#pragma omp parallel for num_threads(d1o_simd::threads())
            for (int r = 0; r < T; ++r) rmsnorm(h + (size_t)r * D, L.op_norm.data(), eps, xs + (size_t)r * D, D);
        }
        {
            stage_t st{this, L.attn ? "gemm qkv" : "gemm in_proj"};
            gemm->run(xs, D, T, {{L.op, bs, QKV}});
        }
        if (L.attn) {
            stage_t st_prep{this, "attn prep"};
            // question j: its text rows against the media keys (rows 0..P-1 of its K/V) and its own text
            attn_layout lay;
            std::vector<std::pair<int, int>> at(nq);
            for (int j = 0; j < nq; ++j) at[j] = lay.add(t0[j + 1] - t0[j], P + t0[j + 1] - t0[j]);
            attn->reserve(lay.q_rows, lay.kv_rows);
            uint16_t *q = attn->q(), *k = attn->k(), *v = attn->v();
            if (P > 0)
                for (int j = 0; j < nq; ++j) {
                    std::memcpy(k + (size_t)at[j].second * D, m.k[l].data(), (size_t)P * D * 2);
                    std::memcpy(v + (size_t)at[j].second * D, m.v[l].data(), (size_t)P * D * 2);
                }
            std::vector<int> orow(T);
#pragma omp parallel for num_threads(d1o_simd::threads())
            for (int r = 0; r < T; ++r) {
                const int j = qid[r], t = r - t0[j];
                const size_t kr = (size_t)at[j].second + P + t;
                orow[r] = at[j].first + t;
                qkv_row(L, bs + (size_t)r * QKV, P + t, q + (size_t)orow[r] * D, k + kr * D, v + kr * D);
            }
            zero_pads(lay);
            st_prep.stop();
            {
                stage_t st{this, "attn npu"};
                run_attn(lay, "trunk");
            }
            if (!dump_dir.empty()) {
                const std::string n = "attn" + std::to_string(l) + "_";
                dump16(n + "q", attn->q(), (size_t)lay.q_rows * D);
                dump16(n + "k", attn->k(), (size_t)lay.kv_rows * D);
                dump16(n + "v", attn->v(), (size_t)lay.kv_rows * D);
                dump16(n + "o", attn->o(), (size_t)lay.q_rows * D);
            }
            stage_t st{this, "gemm out_proj (attn)"};
            attn_out(L.out, orow, h);
        } else {
            stage_t st_conv{this, "conv"};
            float* bxs = grow(bx, (size_t)T * D);
#pragma omp parallel for num_threads(d1o_simd::threads())
            for (int r = 0; r < T; ++r) {
                const float *b = bs + (size_t)r * QKV, *u = b + 2 * D;
                for (int i = 0; i < D; ++i) bxs[(size_t)r * D + i] = b[i] * u[i];
            }
            // a question's first text row reads the last media row's bx (zeros without media); its last reads nothing
#pragma omp parallel for num_threads(d1o_simd::threads())
            for (int r = 0; r < T; ++r) {
                const int j = qid[r];
                const float* c = bs + (size_t)r * QKV + D;
                const float* mid = bxs + (size_t)r * D;
                const float* left = r > t0[j] ? mid - D : P > 0 ? m.bx_last[l].data() : zeros.data();
                const float* right = r < t0[j + 1] - 1 ? mid + D : zeros.data();
                float* out = xs + (size_t)r * D;
                for (int i = 0; i < D; ++i) out[i] = c[i] * (L.taps[i] * left[i] + L.taps[D + i] * mid[i] + L.taps[2 * D + i] * right[i]);
            }
            st_conv.stop();
            stage_t st{this, "gemm out_proj (conv)"};
            gemm->run(xs, D, T, {{L.out, h, D, d1o_gemm::epi::add}});
        }
        ffn(L, h, 0, T);
        dump("trunk" + std::to_string(l), h, (size_t)T * D);
    }
#pragma omp parallel for num_threads(d1o_simd::threads())
    for (int r = 0; r < T; ++r) {
        float* row = h + (size_t)r * D;
        rmsnorm(row, emb_norm.data(), eps, row, D);   // in place: rmsnorm reads all of x before writing
    }
    dump("trunk_out", h, (size_t)T * D);
}

std::vector<std::vector<float>> d1o_npu::Impl::run_head(const float* hT, const std::vector<int>& t0, const std::vector<d1o_question>& qs) {
    const int nq = (int)qs.size(), T = t0[nq], NH = (int)head.size();
    std::vector<float> h((size_t)T * D);
    std::vector<int> qid(T);
    for (int j = 0; j < nq; ++j)
        for (int r = t0[j]; r < t0[j + 1]; ++r) {
            qid[r] = j;
            const float* te = &type_emb[(size_t)qs[j].qtype * D];
            for (int i = 0; i < D; ++i) h[(size_t)r * D + i] = hT[(size_t)r * D + i] + te[i];
        }
    // the marker rows, in question order
    std::vector<int> mrow;
    std::vector<int> m0(nq + 1, 0);
    for (int j = 0; j < nq; ++j) {
        for (int p : qs[j].markers) mrow.push_back(t0[j] + p);
        m0[j + 1] = (int)mrow.size();
    }
    const int M = (int)mrow.size();
    std::vector<float> g((size_t)M * D);   // the marker rows after the last layer

    for (int li = 0; li < NH; ++li) {
        const head_layer_t& L = head[li];
        const bool last = li == NH - 1;   // only the markers are read after this layer's attention
        float* xs = grow(x, (size_t)T * D);
        float* bs = grow(buf, (size_t)T * QKV);
#pragma omp parallel for num_threads(d1o_simd::threads())
        for (int r = 0; r < T; ++r) layernorm(&h[(size_t)r * D], L.n1w.data(), L.n1b.data(), eps, xs + (size_t)r * D, D);
        gemm->run(xs, D, T, {{L.in, bs, QKV}});
        attn_layout lay;
        std::vector<std::pair<int, int>> at(nq);
        for (int j = 0; j < nq; ++j) at[j] = lay.add(last ? m0[j + 1] - m0[j] : t0[j + 1] - t0[j], t0[j + 1] - t0[j]);
        attn->reserve(lay.q_rows, lay.kv_rows);
        uint16_t *q = attn->q(), *k = attn->k(), *v = attn->v();
#pragma omp parallel for num_threads(d1o_simd::threads())
        for (int r = 0; r < T; ++r) {
            const int j = qid[r], t = r - t0[j];
            const float* src = bs + (size_t)r * QKV;
            const size_t kr = (size_t)at[j].second + t;
            for (int i = 0; i < D; ++i) {
                k[kr * D + i] = to_bf16(src[D + i]);
                v[kr * D + i] = to_bf16(src[2 * D + i]);
            }
            if (!last)
                for (int i = 0; i < D; ++i) q[(size_t)(at[j].first + t) * D + i] = to_bf16(src[i]);
        }
        std::vector<int> orow;
        if (last) {
            for (int j = 0; j < nq; ++j)
                for (int k2 = m0[j]; k2 < m0[j + 1]; ++k2) {
                    const int qr = at[j].first + (k2 - m0[j]);
                    const float* src = bs + (size_t)mrow[k2] * QKV;
                    for (int i = 0; i < D; ++i) q[(size_t)qr * D + i] = to_bf16(src[i]);
                    orow.push_back(qr);
                }
        } else {
            for (int r = 0; r < T; ++r) orow.push_back(at[qid[r]].first + r - t0[qid[r]]);
        }
        zero_pads(lay);
        {
            stage_t st{this, "head attn npu"};
            run_attn(lay, last ? "headlast" : "head");
        }
        if (!dump_dir.empty()) {
            const std::string n = "hattn" + std::to_string(li) + "_";
            dump16(n + "q", attn->q(), (size_t)lay.q_rows * D);
            dump16(n + "k", attn->k(), (size_t)lay.kv_rows * D);
            dump16(n + "v", attn->v(), (size_t)lay.kv_rows * D);
            dump16(n + "o", attn->o(), (size_t)lay.q_rows * D);
        }
        if (last) {
            for (int k2 = 0; k2 < M; ++k2) std::memcpy(&g[(size_t)k2 * D], &h[(size_t)mrow[k2] * D], D * sizeof(float));
            stage_t st{this, "head out+ffn"};
            attn_out(L.out, orow, g.data());
            head_ffn(L, g.data(), M);
        } else {
            stage_t st{this, "head out+ffn"};
            attn_out(L.out, orow, h.data());
            head_ffn(L, h.data(), T);
            dump("head" + std::to_string(li), h.data(), (size_t)T * D);
        }
    }
    dump("head_markers", g.data(), (size_t)M * D);

    // scorer: LayerNorm -> Linear -> GELU (erf) -> Linear(1), on the host in fp32
    std::vector<float> s(M);
#pragma omp parallel for num_threads(d1o_simd::threads())
    for (int k2 = 0; k2 < M; ++k2) {
        float xn[D];
        layernorm(&g[(size_t)k2 * D], sc_nw.data(), sc_nb.data(), eps, xn, D);
        float acc = sc_b2;
        for (int o = 0; o < D; ++o) {
            const float* w = &sc_w1[(size_t)o * D];
            float y = sc_b1[o];
            for (int i = 0; i < D; ++i) y += w[i] * xn[i];
            acc += sc_w2[o] * (0.5f * y * (1.0f + std::erf(y * 0.70710678118654752f)));
        }
        s[k2] = acc;
    }
    std::vector<std::vector<float>> out(nq);
    for (int j = 0; j < nq; ++j) out[j].assign(s.begin() + m0[j], s.begin() + m0[j + 1]);
    return out;
}

std::vector<std::vector<float>> d1o_npu::Impl::score(const float* prefix, int P, const std::vector<d1o_question>& qs) {
    if (qs.empty()) return {};
    if (P < 0 || (P > 0 && !prefix)) throw std::invalid_argument("d1o: bad media prefix");
    std::vector<int> t0(qs.size() + 1, 0);
    for (size_t j = 0; j < qs.size(); ++j) {
        const d1o_question& q = qs[j];
        if (q.ids.empty() || q.markers.empty() || q.qtype < 0 || q.qtype >= TYPES) throw std::invalid_argument("d1o: bad question");
        for (int id : q.ids)
            if (id < 0 || id >= vocab) throw std::invalid_argument("d1o: token id out of range");
        for (int p : q.markers)
            if (p < 0 || p >= (int)q.ids.size()) throw std::invalid_argument("d1o: marker out of range");
        t0[j + 1] = t0[j] + (int)q.ids.size();
    }
    const int T = t0.back();

    // warm switches need the array to themselves from the first layer to the last (d1o_launch.hpp)
    d1o_array_lock array(ll.ready);
    auto t_start = clk::now();
    media_t m;
    if (P > 0) trunk_media(prefix, P, m);
    const double t_media = ms_since(t_start);

    auto t_text = clk::now();
    std::vector<float> h((size_t)T * D);
#pragma omp parallel for num_threads(d1o_simd::threads())
    for (int r = 0; r < T; ++r) {
        int j = 0;
        while (r >= t0[j + 1]) ++j;
        const uint16_t* e = &embed[(size_t)qs[j].ids[r - t0[j]] * D];
        for (int i = 0; i < D; ++i) h[(size_t)r * D + i] = from_bf16(e[i]);
    }
    trunk_text(h.data(), t0, m);
    const double t_trunk = ms_since(t_text);

    auto t_head = clk::now();
    auto out = run_head(h.data(), t0, qs);
    if (prof) {
        std::fprintf(stderr, "[d1o] media %d rows %.2f ms | text %d rows %.2f ms | head %.2f ms | total %.2f ms\n", P, t_media, T, t_trunk,
                     ms_since(t_head), ms_since(t_start));
        for (const auto& [name, t] : stage_ms) std::fprintf(stderr, "[d1o]   %-22s %8.2f ms\n", name.c_str(), t);
        stage_ms.clear();
    }
    return out;
}

std::vector<float> d1o_npu::Impl::encode_crops(const std::vector<d1o_crop>& crops) {
    if (!vision_layers) throw std::runtime_error("d1o: the package has no vision tower");
    {
        std::lock_guard<std::mutex> g(vision_mu);
        if (!vision) {
            st_file st(weights_path);
            vision = std::make_unique<d1o_vision>(st, vision_layers, *gemm, *attn, dump_dir, prof);
        }
    }
    d1o_array_lock array(ll.ready);   // as in score(): the switches need the array from the first product to the last
    return vision->encode(crops);
}

std::vector<float> d1o_npu::Impl::encode_audio(const float* pcm, size_t n) {
    if (!audio_layers) throw std::runtime_error("d1o: the package has no audio encoder");
    {
        std::lock_guard<std::mutex> g(audio_mu);
        if (!audio) {
            st_file st(weights_path);
            audio = std::make_unique<d1o_audio>(st, audio_layers, *gemm, dump_dir, prof);
        }
    }
    d1o_array_lock array(ll.ready);
    return audio->encode(pcm, n);
}

d1o_npu::d1o_npu(const std::string& model_dir, const std::string& xclbin_dir, npu_xclbin_manager* mgr)
    : impl_(std::make_unique<Impl>(model_dir, xclbin_dir, mgr)) {}
d1o_npu::~d1o_npu() = default;
int d1o_npu::hidden_size() const { return D; }
std::vector<std::vector<float>> d1o_npu::score(const float* prefix, int P, const std::vector<d1o_question>& questions) {
    return impl_->score(prefix, P, questions);
}
bool d1o_npu::has_vision() const { return impl_->vision_layers > 0; }
std::vector<float> d1o_npu::encode_crops(const std::vector<d1o_crop>& crops) { return impl_->encode_crops(crops); }
bool d1o_npu::has_audio() const { return impl_->audio_layers > 0; }
int d1o_npu::audio_rows(size_t n) { return d1o_audio::rows(n); }
std::vector<float> d1o_npu::encode_audio(const float* pcm, size_t n) { return impl_->encode_audio(pcm, n); }
