// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1_lfm2.cpp
/// \brief d1_lfm2: the d1 prompt pass on the LFM2 backbone (d1-3B). 30 layers, short conv (3 taps) or attention
///        (32 q / 8 KV heads of 64, q / k norm, RoPE), each followed by a SwiGLU FFN; pre-norm, plain residual adds.
///        Rows as in d1_npu: every sequence starts at a 256-aligned row and takes ceil256(n) rows, the total padded
///        to 512. The linears run on the NPU in chunks of at most CHUNK rows: Q4_K weights dequantized on the cores
///        (mmq.xclbin, d1_acc16q.hpp), the 8-bit tensors of the package as bfp16 tiles (mm16.xclbin, d1_acc16.hpp;
///        both share the x / hidden-channel layouts, so a Q4_K GLU feeds a bfp16 down projection). Attention:
///        the tree mask (attn.xclbin, mode 2: the state a causal trunk, every question a causal branch of it), two
///        calls per sequence and layer, each 4 KV heads padded to 128 dims (q scaled by sqrt(2) for the kernel's
///        1 / sqrt(128)) with their 16 q heads. The host keeps the fp32 residual and does the norms, the conv,
///        q / k norm + RoPE and the bfp16 packing.
///        With d1q.switches in the xclbin folder every kernel runs in mmq.xclbin's context, switched to and from
///        with control packets (d1_launch.hpp); otherwise each xclbin keeps its own context.
#include "d1_lfm2.hpp"
#include "lfm3_model_def.hpp"
#include "d1_acc16.hpp"
#include "d1_acc16q.hpp"
#include "d1_attn_seq.hpp"
#include "d1_host.hpp"
#include "d1_launch.hpp"
#include "tensor_utils/mapped_file.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <functional>
#include <list>
#include <map>
#include <stdexcept>
#include <string>

using namespace lfm3_cpu;
using namespace d1_host;

namespace {

constexpr uint32_t CHUNK = 4096;   // rows per matmul call (bounds the y / hidden-channel buffers)
constexpr uint32_t D = 2048, NH = 32, NKV = 8, HD = 64, I = 10752, W_IN = 3 * D, W_QKV = (NH + 2 * NKV) * HD;
constexpr uint32_t CALLS = NKV / d1_attn::KV_HEADS;   // attention calls per sequence and layer
constexpr uint32_t QW = d1_attn::HEADS * d1_attn::DH; // q / o row of one call (16 slots of 128)
constexpr uint32_t KW = d1_attn::KV_HEADS * d1_attn::DH;

/// one head of 64: rmsnorm (weight w) then RoPE on pairs (i, i + 32) with cos / sin [32], bf16 out
inline void norm_rope_head64(uint16_t* y, const uint16_t* x, const float* w, const float* cs, const float* sn, float eps) {
    const __m512 r = _mm512_set1_ps(1.0f / std::sqrt(sum_sq_bf(x, 64) / 64.0f + eps));
    for (int i = 0; i < 32; i += 16) {
        const __m512 a = _mm512_mul_ps(_mm512_mul_ps(ld_bf(x + i), r), _mm512_loadu_ps(w + i));
        const __m512 b = _mm512_mul_ps(_mm512_mul_ps(ld_bf(x + 32 + i), r), _mm512_loadu_ps(w + 32 + i));
        const __m512 c = _mm512_loadu_ps(cs + i), s = _mm512_loadu_ps(sn + i);
        st_bf(y + i, _mm512_fnmadd_ps(b, s, _mm512_mul_ps(a, c)));
        st_bf(y + 32 + i, _mm512_fmadd_ps(a, s, _mm512_mul_ps(b, c)));
    }
}

enum lfm2_mm_kind { Q_IN, Q_QKV, Q_O, Q_GLU, Q_DOWN, W_QKV_16, W_DOWN_16 };
enum lfm2_app { APP_MMQ, APP_MM16, APP_ATTN };

} // namespace

struct d1_lfm2::Impl {
    LM_Config config;
    npu_xclbin_manager* npu;
    int max_len;
    uint32_t vocab = 0;
    float eps = 1e-5f, theta = 1e6f;

    npu_app_manager* mgr[3] = {nullptr, nullptr, nullptr};   // per lfm2_app; all mmq's on the switches
    npu_app bo_maker;
    d1_launch ll{{"cold_mmq", "mmq_then_mm16", "mm16_then_mmq", "mmq_then_attn", "attn_then_mmq"}, "D1"};

    struct layer {
        bool attn = false;
        bool in_w16 = false, down_w16 = false;   // QKV / down projection as bfp16 tiles (mm16) instead of Q4_K
        buffer<uint8_t> w_in, w_o, w_glu, w_down;
        std::vector<float> op_norm, ffn_norm;
        std::vector<float> q_norm, k_norm;       // [64]; q_norm carries the sqrt(2)
        std::vector<float> taps;                 // conv: [3][D] (tap 0 = two rows back)
    };
    std::vector<layer> layers;
    mapped_file pkg;                              // model.q4nx (the embedding and the Q4_K blocks read from it)
    buffer<bf16> emb_owned;                       // the embedding when the file cannot be mapped
    const uint16_t* emb = nullptr;
    std::vector<float> final_norm;

    // device buffers (grown on demand)
    size_t cap_rows = 0;
    buffer<uint8_t> xp;                 // bfp16 x [rows][D]
    buffer<bf16> y_in, y_o;             // matmul outputs of one chunk: [CHUNK][W_IN], [CHUNK][D]
    buffer<uint8_t> hid;                // the GLU's bfp16 hidden channels of one chunk
    buffer<bf16> q, o, kv;              // attention, per call c: q / o [cap][QW] at c cap QW; K / V at c 2 cap KW
                                        // (per sequence K [Lp][KW], then V, at 2 r0 KW)
    buffer<uint8_t> kvp;                // per call at c kv_bytes(cap): per sequence pack_kv at kv_bytes(r0)

    // host
    std::vector<float> X;               // residual fp32 [rows][D]
    std::vector<uint16_t> H;            // bf16 [rows][D]: the next matmul's x
    std::vector<float> BX;              // conv B * x [rows][D]
    std::vector<float> rope_cos, rope_sin;   // [pos][32]
    int rope_len = 0;

    std::map<std::pair<int, uint32_t>, npu_app> mm_apps;
    struct set_entry { std::vector<int> key; npu_app app; };
    std::list<set_entry> set_apps;      // most recent first
    stage_timer T;

    Impl(LM_Config c, npu_xclbin_manager* n, int ml) : config(c), npu(n), max_len(ml) {
        const std::vector<std::string> types = config._json_config.value("layer_types", std::vector<std::string>());
        if (config.get("hidden_size") != D || config.get("num_attention_heads") != NH ||
            config.get("num_key_value_heads") != NKV || config.get("intermediate_size") != I ||
            config.get("conv_L_cache") != 3 || types.size() != config.get("num_hidden_layers") || types.empty())
            throw std::runtime_error("d1_lfm2: unsupported shape");
        vocab = config.get("vocab_size");
        eps = config.get<float>("norm_eps", 1e-5f);
        const nlohmann::json& rp = config.sub("rope_parameters");
        theta = rp.is_object() ? rp.value("rope_theta", 1e6f) : config.get<float>("rope_theta", 1e6f);
        layers.resize(types.size());
        for (size_t i = 0; i < types.size(); i++) {
            if (types[i] != "conv" && types[i] != "full_attention") throw std::runtime_error("d1_lfm2: layer type " + types[i]);
            layers[i].attn = types[i] == "full_attention";
        }

        const std::string dir = utils::path_join(config.exec_path, "xclbins", config.model_name);
        const char* xd = std::getenv("D1_XCLBIN_DIR");
        const std::string d = xd ? std::string(xd) : dir;
        mgr[APP_MMQ] = npu->register_xclbin(utils::path_join(d, "mmq.xclbin"));
        // d1q.switches (FLM_Xclbin/LiquidAI/d1q_switches, built against this mmq.xclbin): mm16 and the attention
        // run in mmq's context; runlists need preemption off
        if (!npu->is_preemption_enabled() && ll.ensure(mgr[APP_MMQ], utils::path_join(d, "d1q.switches"))) {
            header_print("d1", "mm16 and the attention share the mmq hardware context (control-packet switches)");
            mgr[APP_MM16] = mgr[APP_ATTN] = mgr[APP_MMQ];
        } else {
            mgr[APP_MM16] = npu->register_xclbin(utils::path_join(d, "mm16.xclbin"));
            mgr[APP_ATTN] = npu->register_xclbin(utils::path_join(d, "attn.xclbin"));
        }
        bo_maker = mgr[APP_MMQ]->create_app();
        y_in = bo_maker.create_bo_buffer<bf16>((size_t)CHUNK * W_IN);
        y_o = bo_maker.create_bo_buffer<bf16>((size_t)CHUNK * D);
        hid = bo_maker.create_bo_buffer<uint8_t>(d1_acc16::hid_bytes(CHUNK, I));
    }

    void grow(size_t rows) {
        if (rows <= cap_rows) return;
        size_t c = std::max<size_t>(cap_rows ? cap_rows : 2048, 2048);
        while (c < rows) c *= 2;
        cap_rows = c;
        xp = bo_maker.create_bo_buffer<uint8_t>(d1_acc16::x_bytes(c, D));
        q = bo_maker.create_bo_buffer<bf16>(CALLS * c * QW);
        o = bo_maker.create_bo_buffer<bf16>(CALLS * c * QW);
        kv = bo_maker.create_bo_buffer<bf16>(CALLS * 2 * c * KW);
        kvp = bo_maker.create_bo_buffer<uint8_t>(CALLS * d1_attn::kv_bytes((int)c));
        // the padding dims of q / K / V stay zero (only dims 0..63 of a slot are written)
        std::memset(q.data(), 0, q.size() * 2);
        std::memset(kv.data(), 0, kv.size() * 2);
        X.assign(c * D, 0.0f);
        H.assign(c * D, 0);
        BX.assign(c * D, 0.0f);
    }

    void ensure_rope(int len) {
        if (len <= rope_len) return;
        rope_cos.resize((size_t)len * 32);
        rope_sin.resize((size_t)len * 32);
        for (int p = rope_len; p < len; p++)
            for (int i = 0; i < 32; i++) {
                const double a = (double)p * std::pow((double)theta, -(double)i / 32.0);
                rope_cos[(size_t)p * 32 + i] = (float)std::cos(a);
                rope_sin[(size_t)p * 32 + i] = (float)std::sin(a);
            }
        rope_len = len;
    }

    // ---- weights ----
    void load_weights(Q4NX& q4nx) {
        const std::string path = utils::path_join(config.model_path, "model.q4nx");
        std::error_code ec;
        const auto fsize = std::filesystem::file_size(path, ec);
        if (ec || !pkg.open(path, 0, (size_t)fsize))
            header_print("d1", "model.q4nx not mapped, the weights load through copies");
        std::vector<buffer<uint8_t>> owned;   // copies when not mapped
        // the tensor's bytes (checked against n)
        auto bytes_of = [&](const std::string& name, size_t n) -> const uint8_t* {
            if (!q4nx.has_tensor(name)) throw std::runtime_error("d1_lfm2: missing tensor " + name);
            const tensor_metadata m = q4nx.get_tensor_metadata(name);
            if (m.byte_size != n)
                throw std::runtime_error("d1_lfm2: tensor " + name + " has " + std::to_string(m.byte_size) +
                                         " bytes, expected " + std::to_string(n));
            if (pkg) return pkg.data() + m.offsets[0];
            owned.emplace_back();
            q4nx.load_weights(owned.back(), name);
            return owned.back().data();
        };
        auto f32 = [&](const std::string& name, size_t n) {
            buffer<bf16> b;
            load_bf16(q4nx, b, name, n);
            return to_f32(b);
        };
        auto new_bo = [&](buffer<uint8_t>& dst, size_t n) { dst = bo_maker.create_bo_buffer<uint8_t>(n); };
        // Q4_K blocks of a whole tensor (rows x Din) into dst at byte off, in the kernel's order
        auto q4k_into = [&](buffer<uint8_t>& dst, size_t off, const std::string& name, uint32_t Din, uint32_t rows) {
            d1_acc16q::reorder(dst.data() + off, bytes_of(name, d1_acc16q::q4k_bytes(Din, rows)), Din, rows);
        };
        auto q4k_one = [&](buffer<uint8_t>& dst, const std::string& name, uint32_t Din, uint32_t rows) {
            new_bo(dst, d1_acc16q::q4k_bytes(Din, rows));
            q4k_into(dst, 0, name, Din, rows);
            dst.sync_to_device();
            owned.clear();
        };
        auto w16_one = [&](buffer<uint8_t>& dst, const std::string& name, uint32_t Din, uint32_t Dout) {
            const size_t n = d1_acc16::w16_bytes(Din, Dout);
            new_bo(dst, n);
            std::memcpy(dst.data(), bytes_of(name, n), n);
            dst.sync_to_device();
            owned.clear();
        };

        if (pkg) {
            const tensor_metadata m = q4nx.get_tensor_metadata("model.token_embd.weight");
            if (m.byte_size != (size_t)vocab * D * 2) throw std::runtime_error("d1_lfm2: embedding size");
            emb = reinterpret_cast<const uint16_t*>(pkg.data() + m.offsets[0]);
        } else {
            load_bf16(q4nx, emb_owned, "model.token_embd.weight", (size_t)vocab * D);
            emb = u16p(emb_owned.data());
        }
        final_norm = f32("model.embedding_norm.weight", D);
        for (uint32_t l = 0; l < layers.size(); l++) {
            layer& L = layers[l];
            const std::string p = "model.layers." + std::to_string(l) + ".";
            L.op_norm = f32(p + "operator_norm.weight", D);
            L.ffn_norm = f32(p + "ffn_norm.weight", D);
            if (!L.attn) {
                q4k_one(L.w_in, p + "conv.in_proj.q4k", D, W_IN);
                q4k_one(L.w_o, p + "conv.out_proj.q4k", D, D);
                const std::vector<float> c = f32(p + "conv.conv.weight", (size_t)D * 3);
                L.taps.resize((size_t)3 * D);
                for (uint32_t d = 0; d < D; d++)
                    for (int k = 0; k < 3; k++) L.taps[(size_t)k * D + d] = c[(size_t)d * 3 + k];
            } else {
                L.in_w16 = q4nx.has_tensor(p + "self_attn.qkv_proj.w16");
                if (L.in_w16) {
                    w16_one(L.w_in, p + "self_attn.qkv_proj.w16", D, W_QKV);
                } else {
                    new_bo(L.w_in, d1_acc16q::q4k_bytes(D, W_QKV));
                    q4k_into(L.w_in, 0, p + "self_attn.q_proj.q4k", D, NH * HD);
                    q4k_into(L.w_in, d1_acc16q::q4k_bytes(D, NH * HD), p + "self_attn.k_proj.q4k", D, NKV * HD);
                    q4k_into(L.w_in, d1_acc16q::q4k_bytes(D, (NH + NKV) * HD), p + "self_attn.v_proj.q4k", D, NKV * HD);
                    L.w_in.sync_to_device();
                    owned.clear();
                }
                q4k_one(L.w_o, p + "self_attn.out_proj.q4k", D, D);
                L.q_norm = f32(p + "self_attn.q_layernorm.weight", HD);
                for (float& v : L.q_norm) v *= std::sqrt(2.0f);
                L.k_norm = f32(p + "self_attn.k_layernorm.weight", HD);
            }
            // GLU slabs: per 512 hidden channels the up (w3) rows, then the gate (w1) rows
            new_bo(L.w_glu, d1_acc16q::q4k_bytes(D, 2 * I));
            const uint8_t* up = bytes_of(p + "feed_forward.w3.q4k", d1_acc16q::q4k_bytes(D, I));
            const uint8_t* gate = bytes_of(p + "feed_forward.w1.q4k", d1_acc16q::q4k_bytes(D, I));
            for (uint32_t s = 0; s < I / 512; s++) {
                d1_acc16q::reorder(L.w_glu.data() + d1_acc16q::q4k_bytes(D, 1024 * s), up + d1_acc16q::q4k_bytes(D, 512 * s), D, 512);
                d1_acc16q::reorder(L.w_glu.data() + d1_acc16q::q4k_bytes(D, 1024 * s + 512), gate + d1_acc16q::q4k_bytes(D, 512 * s), D, 512);
            }
            L.w_glu.sync_to_device();
            owned.clear();
            L.down_w16 = q4nx.has_tensor(p + "feed_forward.w2.w16");
            if (L.down_w16) w16_one(L.w_down, p + "feed_forward.w2.w16", I, D);
            else q4k_one(L.w_down, p + "feed_forward.w2.q4k", I, D);
        }
    }

    // ---- NPU calls ----
#if defined(FLM_USE_HRX)
    using npu_run = hrx::run;
#else
    using npu_run = xrt::run;
#endif
    struct job { int app; npu_run run; };
    /// one submission in flight: started runs, or (switches) a runlist
    struct submission {
        std::vector<npu_run> runs;
#if !defined(FLM_USE_HRX)
        std::vector<xrt::runlist> lists;
#endif
        void wait() {
            for (npu_run& r : runs) flm::npu::wait_for_completion(r, "d1_lfm2 matmul");
#if !defined(FLM_USE_HRX)
            for (xrt::runlist& rl : lists) rl.wait();
#endif
            runs.clear();
#if !defined(FLM_USE_HRX)
            lists.clear();
#endif
        }
    };

    static const char* switch_name(int from, int to) {
        static const char* to_names[3] = {nullptr, "mmq_then_mm16", "mmq_then_attn"};
        static const char* back_names[3] = {nullptr, "mm16_then_mmq", "attn_then_mmq"};
        return from == APP_MMQ ? to_names[to] : back_names[from];
    }

    /// start the jobs in order: on the switches mmq-only jobs start as they are, others go as one runlist
    /// (cold_mmq, a switch at every change of app (through mmq), back to mmq); without, the jobs of one app start
    /// together and a change of app waits for the jobs before it
    submission submit(std::vector<job>& jobs) {
        submission s;
        if (jobs.empty()) return s;
        const bool mixed = std::any_of(jobs.begin(), jobs.end(), [](const job& j) { return j.app != APP_MMQ; });
#if !defined(FLM_USE_HRX)
        if (ll.ready && mixed) {
            xrt::runlist rl = mgr[APP_MMQ]->create_runlist();
            rl.add(ll.make_run("cold_mmq"));
            int cur = APP_MMQ;
            for (job& j : jobs) {
                if (j.app != cur) {
                    if (cur != APP_MMQ) rl.add(ll.make_run(switch_name(cur, APP_MMQ)));
                    if (j.app != APP_MMQ) rl.add(ll.make_run(switch_name(APP_MMQ, j.app)));
                    cur = j.app;
                }
                rl.add(j.run);
            }
            if (cur != APP_MMQ) rl.add(ll.make_run(switch_name(cur, APP_MMQ)));
            rl.execute();
            s.lists.push_back(std::move(rl));
            return s;
        }
#endif
        (void)mixed;
        for (size_t i = 0; i < jobs.size(); i++) {
            if (i > 0 && jobs[i].app != jobs[i - 1].app && !ll.ready) s.wait();
            jobs[i].run.start();
            s.runs.push_back(jobs[i].run);
        }
        return s;
    }

    npu_app& mm_app(int kind, uint32_t rows) {
        auto it = mm_apps.find({kind, rows});
        if (it != mm_apps.end()) return it->second;
        const int app = kind == W_QKV_16 || kind == W_DOWN_16 ? APP_MM16 : APP_MMQ;
        npu_app& a = mm_apps.emplace(std::make_pair(kind, rows), mgr[app]->create_app()).first->second;
        switch (kind) {
            case Q_IN:      d1_acc16q::gen_mm(a.seq(), rows, D, W_IN, 0, 0, 0); break;
            case Q_QKV:     d1_acc16q::gen_mm(a.seq(), rows, D, W_QKV, 0, 0, 0); break;
            case Q_O:       d1_acc16q::gen_mm(a.seq(), rows, D, D, 0, 0, 0); break;
            case Q_GLU:     d1_acc16q::gen_mm(a.seq(), rows, D, 2 * I, 0, 0, 5); break;
            case Q_DOWN:    d1_acc16q::gen_mm(a.seq(), rows, I, D, 0, 0, 0, 0, 0, true); break;
            case W_QKV_16:  d1_acc16::gen_mm(a.seq(), rows, D, W_QKV, 0, 0, 0); break;
            case W_DOWN_16: d1_acc16::gen_mm(a.seq(), rows, I, D, 0, 0, 0, 0, 0, true); break;
        }
        return a;
    }

    npu_app& attn_app(uint32_t Lp, const d1_attn::set_pack& set) {
        std::vector<int> key = {(int)Lp, set.n, set.ng};
        for (int g = 0; g <= set.ng; g++) key.push_back(set.e[g]);
        for (auto it = set_apps.begin(); it != set_apps.end(); ++it)
            if (it->key == key) {
                set_apps.splice(set_apps.begin(), set_apps, it);
                return set_apps.front().app;
            }
        if (set_apps.size() >= 32) set_apps.pop_back();
        set_apps.push_front(set_entry{key, mgr[APP_ATTN]->create_app()});
        npu_app& a = set_apps.front().app;
        d1_attn::gen_seq(a.seq(), 0, Lp, (int)Lp, 0, false, &set);
        return a;
    }

    // ---- the pass ----
    struct seq_rows { uint32_t r0, n, Lp; d1_attn::set_pack set; };
    struct part { uint32_t r0, rows, y0; };
    struct step {
        std::function<submission()> npu;   // starts the matmul(s); empty: none
        std::function<void()> host;        // after they completed; empty: none
        const char* npu_name;              // profile names (the wait, the host stage)
        const char* host_name;
        bool barrier = false;              // npu needs every earlier host stage
    };

    std::vector<std::vector<buffer<bf16>>> run(const std::vector<d1_sequence>& seqs) {
        if (!emb) throw std::runtime_error("d1_lfm2: weights not loaded");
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
            sr.set.tree = true;
            if (s.edges.empty()) {
                sr.set.ng = 1; sr.set.e[0] = 0; sr.set.e[1] = n;
            } else {
                const int ng = (int)s.edges.size() - 1;
                if (ng < 1 || ng > 16 || s.edges[0] < 0 || s.edges.back() != n)
                    throw std::invalid_argument("d1_npu: bad question edges (the last edge must be the sequence length)");
                sr.set.ng = ng;
                for (int g = 0; g <= ng; g++) {
                    if (g && s.edges[g] < s.edges[g - 1]) throw std::invalid_argument("d1_npu: edges must not decrease");
                    sr.set.e[g] = s.edges[g];
                }
            }
            for (int id : s.ids)
                if (id < 0 || (uint32_t)id >= vocab) throw std::invalid_argument("d1_npu: token id out of range");
            for (const d1_embed_span& e : s.embeds)
                if (!e.data || e.pos < 0 || e.rows < 0 || e.pos + e.rows > n)
                    throw std::invalid_argument("d1_npu: embedding rows out of range");
            R += sr.Lp;
            longest = std::max(longest, n);
        }
        const uint32_t Rp = (R + 511) / 512 * 512;
        grow(Rp);
        ensure_rope(longest);
        // per row: its sequence (-1: padding), index in it, RoPE position and the conv's previous two rows
        // (absolute, -1: none). Trunk rows follow each other; a branch's first row follows the trunk's last.
        std::vector<int> row_seq(Rp, -1), row_idx(Rp, 0), row_pos(Rp, 0), prv(Rp, -1), prv2(Rp, -1);
        for (size_t b = 0; b < S.size(); b++) {
            const seq_rows& s = S[b];
            const int st = s.set.e[0];
            for (uint32_t p = 0; p < s.Lp; p++) { row_seq[s.r0 + p] = (int)b; row_idx[s.r0 + p] = (int)p; }
            for (int p = 0; p < st; p++) { row_pos[s.r0 + p] = p; prv[s.r0 + p] = p ? (int)s.r0 + p - 1 : -1; }
            for (int g = 1; g <= s.set.ng; g++)
                for (int p = s.set.e[g - 1]; p < s.set.e[g]; p++) {
                    row_pos[s.r0 + p] = st + p - s.set.e[g - 1];
                    const int pp = p == s.set.e[g - 1] ? st - 1 : p - 1;
                    prv[s.r0 + p] = pp >= 0 ? (int)s.r0 + pp : -1;
                }
            for (int p = 0; p < (int)s.n; p++) {
                const int a = prv[s.r0 + p];
                prv2[s.r0 + p] = a >= 0 ? prv[a] : -1;
            }
        }
        auto real = [&](uint32_t r) { return row_seq[r] >= 0 && (uint32_t)row_idx[r] < S[row_seq[r]].n; };
        const int nt = host_threads();

        // embeddings: the token's row, or a media row
        std::vector<const uint16_t*> src(Rp, nullptr);
        for (size_t b = 0; b < S.size(); b++) {
            const d1_sequence& s = seqs[b];
            for (uint32_t p = 0; p < S[b].n; p++) src[S[b].r0 + p] = emb + (size_t)s.ids[p] * D;
            for (const d1_embed_span& e : s.embeds)
                for (int p = 0; p < e.rows; p++) src[S[b].r0 + e.pos + p] = u16p(e.data) + (size_t)p * D;
        }
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int r = 0; r < (int)Rp; r++) {
            float* x = &X[(size_t)r * D];
            if (!src[r]) { std::fill(x, x + D, 0.0f); continue; }
            for (uint32_t i = 0; i < D; i++) x[i] = bf2f(src[r][i]);
        }
        norm_pack(Rp, real, layers[0].op_norm);
        T.tick("embed+norm");

        const std::vector<part> P = parts_of(Rp);
        std::vector<step> steps;
        for (uint32_t l = 0; l < layers.size(); l++) {
            layer& L = layers[l];
            const std::vector<float>* next = l + 1 == layers.size() ? nullptr : &layers[l + 1].op_norm;
            if (!L.attn) {
                for (const part& pt : P)
                    steps.push_back({[this, &L, pt]() { return mm_start(Q_IN, L, pt); },
                                     [this, &L, pt, &prv, &prv2, &real, nt]() { conv_host(L, pt, prv, prv2, real, nt); },
                                     "mm_in", "conv"});
            } else {
                for (const part& pt : P)
                    steps.push_back({[this, &L, pt]() { return mm_start(L.in_w16 ? W_QKV_16 : Q_QKV, L, pt); },
                                     [this, &L, pt, &S, &row_seq, &row_idx, &row_pos, nt]() { qk_host(L, pt, S, row_seq, row_idx, row_pos, nt); },
                                     "mm_qkv", "qk_rope"});
                step a{[this, &S]() { attention(S); return submission(); }, nullptr, "attn", nullptr};
                a.barrier = true;
                steps.push_back(std::move(a));
                for (const part& pt : P)
                    steps.push_back({nullptr, [this, pt, &real, nt]() { o_host(pt, real, nt); }, nullptr, "o_host"});
            }
            for (const part& pt : P)
                steps.push_back({[this, &L, pt]() { return mm_start(Q_O, L, pt); },
                                 [this, &L, pt, &real, nt]() { res_host(pt, &L.ffn_norm, real, nt); },
                                 L.attn ? "mm_o_attn" : "mm_o", "res_mix"});
            for (const part& pt : P)
                steps.push_back({[this, &L, pt]() { return mm_start(Q_GLU, L, pt); },
                                 [this, pt, next, &real, nt]() { res_host(pt, next, real, nt); },
                                 "mm_ffn", "res_ffn"});
        }
        pipeline(steps, P.size());

        std::vector<std::vector<buffer<bf16>>> out(seqs.size());
        for (size_t b = 0; b < seqs.size(); b++) {
            std::vector<int> rows = seqs[b].rows;
            if (rows.empty()) rows.push_back((int)S[b].n - 1);
            for (int p : rows) {
                if (p < 0 || p >= (int)S[b].n) throw std::invalid_argument("d1_npu: row out of range");
                buffer<bf16> v(D);
                norm_f32_to_bf(u16p(v.data()), &X[(size_t)(S[b].r0 + p) * D], final_norm.data(), D, eps);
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
                if (real(r)) norm_f32_to_bf(h, &X[(size_t)r * D], w.data(), D, eps);
                else std::fill(h, h + D, (uint16_t)0);
            }
            d1_acc16::pack_group(xp.data() + d1_acc16::x_bytes(8 * g, D), &H[(size_t)8 * g * D], D, D);
        }
    }

    // ---- the pipeline (as d1_npu's) ----
    // The rows go in parts of whole 512-row rounds, at most CHUNK / 2 rows each and an even number of them when
    // there are two or more; part p's matmul outputs sit at row (p % 2) CHUNK / 2 of y_in / y_o / hid. The next
    // step's matmul starts before this step's host stage. Rows are independent everywhere but in the attention
    // (a barrier step) and the conv, which reads earlier rows only (the trunk's for a branch's first rows).
    std::vector<part> parts_of(uint32_t Rp) {
        const uint32_t blocks = Rp / 512, n = blocks >= 2 ? 2 * ((Rp + CHUNK - 1) / CHUNK) : 1;
        std::vector<part> P;
        for (uint32_t p = 0; p < n; p++) {
            const uint32_t b0 = blocks * p / n, b1 = blocks * (p + 1) / n;
            P.push_back({512 * b0, 512 * (b1 - b0), (p % 2) * (CHUNK / 2)});
        }
        return P;
    }

    /// start the part's matmul: x rows from xp, y at the part's output row; Q_GLU also runs the down projection
    submission mm_start(int kind, layer& L, const part& pt) {
        const size_t off = d1_acc16::x_bytes(pt.r0, D);
        xp.sync_range_to_device_exact(off, d1_acc16::x_bytes(pt.rows, D));
        const bound_arg x{&xp, off};
        std::vector<job> jobs;
        if (kind == Q_GLU) {
            const bound_arg h{&hid, d1_acc16::hid_bytes(pt.y0, I)};
            jobs.push_back({APP_MMQ, mm_app(Q_GLU, pt.rows).create_run(h, x, L.w_glu)});
            const int dk = L.down_w16 ? W_DOWN_16 : Q_DOWN;
            jobs.push_back({L.down_w16 ? APP_MM16 : APP_MMQ,
                            mm_app(dk, pt.rows).create_run(bound_arg{&y_o, (size_t)pt.y0 * D * 2}, h, L.w_down)});
            return submit(jobs);
        }
        const uint32_t W = kind == Q_O ? D : kind == Q_IN ? W_IN : W_QKV;
        buffer<bf16>& y = kind == Q_O ? y_o : y_in;
        buffer<uint8_t>& w = kind == Q_O ? L.w_o : L.w_in;
        jobs.push_back({kind == W_QKV_16 ? APP_MM16 : APP_MMQ,
                        mm_app(kind, pt.rows).create_run(bound_arg{&y, (size_t)pt.y0 * W * 2}, x, w)});
        return submit(jobs);
    }

    void pipeline(std::vector<step>& steps, size_t nparts) {
        static const bool serial = [] { const char* e = std::getenv("D1_NO_OVERLAP"); return e && e[0] == '1'; }();
        submission cur, next;
        if (!steps.empty() && steps[0].npu) cur = steps[0].npu();
        for (size_t j = 0; j < steps.size(); j++) {
            cur.wait();
            if (steps[j].npu_name) T.tick(steps[j].npu_name);
            const bool has_next = j + 1 < steps.size() && steps[j + 1].npu;
            const bool early = has_next && !serial && nparts > 1 && !steps[j + 1].barrier;
            if (early) next = steps[j + 1].npu();
            if (steps[j].host) { steps[j].host(); T.tick(steps[j].host_name); }
            if (has_next && !early) next = steps[j + 1].npu();
            cur = std::move(next);
            next = submission();
        }
    }

    /// in_proj rows [B | C | x] of a conv layer: B * x, the 3-tap conv over the rows before (prv, prv2), times C, packed
    template <typename F>
    void conv_host(layer& L, const part& pt, const std::vector<int>& prv, const std::vector<int>& prv2, F&& real, int nt) {
        y_in.sync_range_from_device_exact((size_t)pt.y0 * W_IN * 2, (size_t)pt.rows * W_IN * 2);
        const uint16_t* y = u16p(y_in.data()) + (size_t)pt.y0 * W_IN;
        const uint32_t c0 = pt.r0;
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int i = 0; i < (int)pt.rows; i++) {
            const uint32_t r = c0 + i;
            if (!real(r)) continue;
            const uint16_t* row = y + (size_t)i * W_IN;
            float* bx = &BX[(size_t)r * D];
            for (uint32_t d = 0; d < D; d += 16)
                _mm512_storeu_ps(bx + d, _mm512_mul_ps(ld_bf(row + d), ld_bf(row + 2 * D + d)));
        }
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int g = 0; g < (int)pt.rows / 8; g++) {
            for (uint32_t r = c0 + 8 * g; r < c0 + 8 * g + 8; r++) {
                uint16_t* h = &H[(size_t)r * D];
                if (!real(r)) { std::fill(h, h + D, (uint16_t)0); continue; }
                const uint16_t* C = y + (size_t)(r - c0) * W_IN + D;
                const float* b0 = prv2[r] >= 0 ? &BX[(size_t)prv2[r] * D] : nullptr;
                const float* b1 = prv[r] >= 0 ? &BX[(size_t)prv[r] * D] : nullptr;
                const float* b2 = &BX[(size_t)r * D];
                for (uint32_t d = 0; d < D; d += 16) {
                    __m512 acc = _mm512_mul_ps(_mm512_loadu_ps(&L.taps[2 * D + d]), _mm512_loadu_ps(b2 + d));
                    if (b1) acc = _mm512_fmadd_ps(_mm512_loadu_ps(&L.taps[D + d]), _mm512_loadu_ps(b1 + d), acc);
                    if (b0) acc = _mm512_fmadd_ps(_mm512_loadu_ps(&L.taps[d]), _mm512_loadu_ps(b0 + d), acc);
                    st_bf(h + d, _mm512_mul_ps(acc, ld_bf(C + d)));
                }
            }
            d1_acc16::pack_group(xp.data() + d1_acc16::x_bytes(c0 + 8 * g, D), &H[(size_t)(c0 + 8 * g) * D], D, D);
        }
    }

    /// qkv rows of an attention layer: q / k norm + RoPE, v, into the calls' slots: q head h to call h / 16,
    /// slot h % 16; KV head j to call j / 4, slot j % 4 (dims 64..127 stay zero)
    void qk_host(layer& L, const part& pt, const std::vector<seq_rows>& S, const std::vector<int>& row_seq,
                 const std::vector<int>& row_idx, const std::vector<int>& row_pos, int nt) {
        const size_t cap = cap_rows;
        uint16_t* qh = u16p(q.data());
        uint16_t* kvh = u16p(kv.data());
        y_in.sync_range_from_device_exact((size_t)pt.y0 * W_QKV * 2, (size_t)pt.rows * W_QKV * 2);
        const uint16_t* y = u16p(y_in.data()) + (size_t)pt.y0 * W_QKV;
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int i = 0; i < (int)pt.rows; i++) {
            const uint32_t r = pt.r0 + i;
            const int b = row_seq[r];
            const bool live = b >= 0 && (uint32_t)row_idx[r] < S[b].n;
            const uint16_t* row = y + (size_t)i * W_QKV;
            const float* cs = live ? &rope_cos[(size_t)row_pos[r] * 32] : nullptr;
            const float* sn = live ? &rope_sin[(size_t)row_pos[r] * 32] : nullptr;
            for (uint32_t c = 0; c < CALLS; c++) {
                uint16_t* qr = qh + ((size_t)c * cap + r) * QW;
                for (uint32_t s = 0; s < d1_attn::HEADS; s++) {
                    uint16_t* dst = qr + s * d1_attn::DH;
                    if (live) norm_rope_head64(dst, row + (c * d1_attn::HEADS + s) * HD, L.q_norm.data(), cs, sn, eps);
                    else std::fill(dst, dst + HD, (uint16_t)0);
                }
                if (b < 0) continue;
                const seq_rows& sq = S[b];
                uint16_t* kr = kvh + (size_t)c * 2 * cap * KW + (size_t)2 * sq.r0 * KW + (size_t)row_idx[r] * KW;
                uint16_t* vr = kr + (size_t)sq.Lp * KW;
                for (uint32_t s = 0; s < d1_attn::KV_HEADS; s++) {
                    const uint32_t j = c * d1_attn::KV_HEADS + s;
                    uint16_t* kd = kr + s * d1_attn::DH;
                    uint16_t* vd = vr + s * d1_attn::DH;
                    if (live) {
                        norm_rope_head64(kd, row + (NH + j) * HD, L.k_norm.data(), cs, sn, eps);
                        std::memcpy(vd, row + (NH + NKV + j) * HD, HD * 2);
                    } else {
                        std::fill(kd, kd + HD, (uint16_t)0);
                        std::fill(vd, vd + HD, (uint16_t)0);
                    }
                }
            }
        }
    }

    /// K / V of every sequence and call into kvp
    void pack_seqs(const std::vector<seq_rows>& S) {
        const size_t cap = cap_rows;
        std::vector<std::array<int, 3>> jobs;   // (call, sequence, 16-key block)
        for (int c = 0; c < (int)CALLS; c++)
            for (int b = 0; b < (int)S.size(); b++)
                for (int k = 0; k < (int)S[b].Lp / 16; k++) jobs.push_back({c, b, k});
        const uint16_t* kvh = u16p(kv.data());
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (int j = 0; j < (int)jobs.size(); j++) {
            const int c = jobs[j][0], blk = jobs[j][2];
            const seq_rows& s = S[jobs[j][1]];
            const uint16_t* k = kvh + (size_t)c * 2 * cap * KW + (size_t)2 * s.r0 * KW;
            d1_attn::pack_kv(kvp.data() + c * d1_attn::kv_bytes((int)cap) + d1_attn::kv_bytes((int)s.r0), k,
                             k + (size_t)s.Lp * KW, (int)s.Lp, blk, blk + 1);
        }
    }

    /// the attention of every sequence (the tree mask), o synced back
    void attention(const std::vector<seq_rows>& S) {
        const size_t cap = cap_rows;
        uint32_t R = 0;
        for (auto& s : S) R = std::max(R, s.r0 + s.Lp);
        for (uint32_t c = 0; c < CALLS; c++) q.sync_range_to_device_exact((size_t)c * cap * QW * 2, (size_t)R * QW * 2);
        pack_seqs(S);
        for (uint32_t c = 0; c < CALLS; c++)
            kvp.sync_range_to_device_exact(c * d1_attn::kv_bytes((int)cap), d1_attn::kv_bytes((int)R));
        T.tick("attn_sync");
#if !defined(FLM_USE_HRX)
        // on the switches the runs go into windows (cold_mmq, mmq_then_attn, runs, attn_then_mmq) of at most 16
        // runs: set_apps evicts only past its 32 most recent, so no app of a pending window dies
        std::vector<d1_launch::hop> hops(1);
        hops[0].to = "mmq_then_attn";
        auto flush = [&]() {
            if (hops[0].runs.empty()) return;
            ll.window(mgr[APP_MMQ], hops, "attn_then_mmq");
            hops[0].runs.clear();
        };
#endif
        for (const seq_rows& s : S) {
            npu_app& a = attn_app(s.Lp, s.set);
            for (uint32_t c = 0; c < CALLS; c++) {
                const size_t qo = ((size_t)c * cap + s.r0) * QW * 2;
                const bound_arg ob{&o, qo}, qb{&q, qo},
                    kb{&kvp, c * d1_attn::kv_bytes((int)cap) + d1_attn::kv_bytes((int)s.r0)};
#if !defined(FLM_USE_HRX)
                if (ll.ready) {
                    hops[0].runs.push_back(a.create_run(ob, qb, kb));
                    if (hops[0].runs.size() == 16) flush();
                    continue;
                }
#endif
                a(ob, qb, kb);
            }
        }
#if !defined(FLM_USE_HRX)
        flush();
#endif
        for (uint32_t c = 0; c < CALLS; c++) o.sync_range_from_device_exact((size_t)c * cap * QW * 2, (size_t)R * QW * 2);
    }

    /// the part's attention output (per q head its call's slot), packed
    template <typename F>
    void o_host(const part& pt, F&& real, int nt) {
        const size_t cap = cap_rows;
        const uint16_t* oh = u16p(o.data());
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int g = 0; g < (int)pt.rows / 8; g++) {
            const uint32_t r8 = pt.r0 + 8 * g;
            for (uint32_t r = r8; r < r8 + 8; r++) {
                uint16_t* h = &H[(size_t)r * D];
                if (!real(r)) { std::fill(h, h + D, (uint16_t)0); continue; }
                for (uint32_t hd = 0; hd < NH; hd++) {
                    const uint32_t c = hd / d1_attn::HEADS, s = hd % d1_attn::HEADS;
                    std::memcpy(h + hd * HD, oh + ((size_t)c * cap + r) * QW + s * d1_attn::DH, HD * 2);
                }
            }
            d1_acc16::pack_group(xp.data() + d1_acc16::x_bytes(r8, D), &H[(size_t)r8 * D], D, D);
        }
    }

    /// X += y_o rows, then the next matmul's x = norm(X) (weight next; none: the last layer)
    template <typename F>
    void res_host(const part& pt, const std::vector<float>* next, F&& real, int nt) {
        y_o.sync_range_from_device_exact((size_t)pt.y0 * D * 2, (size_t)pt.rows * D * 2);
        const uint16_t* y = u16p(y_o.data()) + (size_t)pt.y0 * D;
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int g = 0; g < (int)pt.rows / 8; g++) {
            const uint32_t r8 = pt.r0 + 8 * g;
            for (uint32_t r = r8; r < r8 + 8; r++) {
                uint16_t* h = &H[(size_t)r * D];
                if (!real(r)) { std::fill(h, h + D, (uint16_t)0); continue; }
                float* x = &X[(size_t)r * D];
                const uint16_t* yr = y + (size_t)(r - pt.r0) * D;
                for (uint32_t i = 0; i < D; i += 16) _mm512_storeu_ps(x + i, _mm512_add_ps(_mm512_loadu_ps(x + i), ld_bf(yr + i)));
                if (next) norm_f32_to_bf(h, x, next->data(), D, eps);
            }
            if (next) d1_acc16::pack_group(xp.data() + d1_acc16::x_bytes(r8, D), &H[(size_t)r8 * D], D, D);
        }
    }
};

d1_lfm2::d1_lfm2(LM_Config config, npu_xclbin_manager* npu, int max_len) : _impl(new Impl(config, npu, max_len)) {}
d1_lfm2::~d1_lfm2() = default;
void d1_lfm2::load_weights(Q4NX& q4nx) { _impl->load_weights(q4nx); }
std::vector<std::vector<buffer<bf16>>> d1_lfm2::run(const std::vector<d1_sequence>& seqs) { return _impl->run(seqs); }
const bf16* d1_lfm2::embedding_row(int id) const { return reinterpret_cast<const bf16*>(_impl->emb + (size_t)id * D); }
int d1_lfm2::hidden_size() const { return (int)D; }
