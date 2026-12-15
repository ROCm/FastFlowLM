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
#include <cstdint>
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

// the vision tower (SigLIP2 so400m) and the projector: widths padded to the bfp16 kernel's (Din a multiple of 256,
// Dout of 512 and >= 1536)
constexpr uint32_t VC = 1152, VCP = 1280, VCO = 1536, VNH = 16, VHD = 72, VFF = 4304, VFFK = 4352, VFFO = 4608,
                   VQKV = 3584, VPATCH = 768, VMERGED = 4 * VC, VPROJ = 2048, VGRID = 16;
constexpr float VEPS = 1e-6f;
constexpr float VQ_SCALE = 4.0f / 3.0f;   // sqrt(128 / 72): the attention kernel scales by 1 / sqrt(128)
constexpr size_t VIS_GROUP = 12288;       // patch rows per tower call (vis_rows; a 10-tile picture and its thumbnail: 11264)

enum lfm2_mm_kind { Q_IN, Q_QKV, Q_O, Q_GLU, Q_DOWN, W_QKV_16, W_DOWN_16, V_PATCH, V_QKV, V_O, V_FC1, V_FC2, V_P1, V_P2 };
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
        const int app = kind >= W_QKV_16 ? APP_MM16 : APP_MMQ;
        npu_app& a = mm_apps.emplace(std::make_pair(kind, rows), mgr[app]->create_app()).first->second;
        switch (kind) {
            case Q_IN:      d1_acc16q::gen_mm(a.seq(), rows, D, W_IN, 0, 0, 0); break;
            case Q_QKV:     d1_acc16q::gen_mm(a.seq(), rows, D, W_QKV, 0, 0, 0); break;
            case Q_O:       d1_acc16q::gen_mm(a.seq(), rows, D, D, 0, 0, 0); break;
            case Q_GLU:     d1_acc16q::gen_mm(a.seq(), rows, D, 2 * I, 0, 0, 5); break;
            case Q_DOWN:    d1_acc16q::gen_mm(a.seq(), rows, I, D, 0, 0, 0, 0, 0, true); break;
            case W_QKV_16:  d1_acc16::gen_mm(a.seq(), rows, D, W_QKV, 0, 0, 0); break;
            case W_DOWN_16: d1_acc16::gen_mm(a.seq(), rows, I, D, 0, 0, 0, 0, 0, true); break;
            case V_PATCH:   d1_acc16::gen_mm(a.seq(), rows, VPATCH, VCO, 0, 0, 0); break;
            case V_QKV:     d1_acc16::gen_mm(a.seq(), rows, VCP, VQKV, 0, 0, 0); break;
            case V_O:       d1_acc16::gen_mm(a.seq(), rows, VCP, VCO, 0, 0, 0); break;
            case V_FC1:     d1_acc16::gen_mm(a.seq(), rows, VCP, VFFO, 0, 0, 2); break;
            case V_FC2:     d1_acc16::gen_mm(a.seq(), rows, VFFK, VCO, 0, 0, 0); break;
            case V_P1:      d1_acc16::gen_mm(a.seq(), rows, VMERGED, VPROJ, 0, 0, 0); break;
            case V_P2:      d1_acc16::gen_mm(a.seq(), rows, VPROJ, D, 0, 0, 0); break;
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

    // ---- the vision tower (SigLIP2 so400m: LayerNorm, 16 heads x 72, tanh GELU MLP) and the projector ----
    // The patches of one call's crops sit back to back, padded to 512 rows. Every linear runs on the NPU as bfp16
    // tiles with its bias in the kernel (mm16.xclbin), the widths zero-padded (VCP, VCO, VFFK, VFFO); fc1 also
    // applies the GELU there. The host keeps the fp32 residual and does the positions, the LayerNorms, the q / K / V
    // scatter, the projector's pixel unshuffle and its erf GELU. The attention (bidirectional per crop) runs on the
    // set kernel with one question over every patch: a call holds 4 heads (72 dims zero-padded to 128, q scaled by
    // sqrt(128 / 72)), its 16 q slots those heads over the 4 quarters of the patches, so 4 calls per crop and layer.
    struct vis_layer {
        buffer<uint8_t> w_qkv, w_o, w_fc1, w_fc2;
        std::vector<float> ln1_w, ln1_b, ln2_w, ln2_b;
    };
    std::vector<vis_layer> vis;
    buffer<uint8_t> vw_patch, vw_p1, vw_p2;
    std::vector<float> v_pos, v_post_w, v_post_b;   // the position grid [16 x 16][VC]; post_layernorm
    std::map<std::pair<int, int>, std::vector<float>> v_pos_cache;   // resized: [ph x pw][VC]
    size_t v_cap = 0, v_xcap = 0, v_qcap = 0, v_kvcap = 0;
    buffer<uint8_t> vxp, vxf;           // bfp16 x of the group's rows: the next matmul's; fc2's (or linear_2's, one chunk)
    buffer<bf16> vy;                    // the layers' matmul outputs: a stream's rows from r0 x VFFO, at the kind's width
    std::vector<int> v_row;             // per row of the group: its crop, -1 padding
    buffer<bf16> vq, vo;                // per crop at q0: 4 calls x [Lq][16 slots x 128]
    buffer<uint8_t> vkvp;               // per crop at kv0 x 9 / 8: per call pack_kv of its K / V
    std::vector<uint16_t> VKV;          // per crop at kv0: per call K [Lp][4 x 128], then V
    std::vector<float> VX;              // residual [rows][VC]
    std::vector<uint16_t> VH, VS;       // bf16: the next matmul's x [rows][<= VCP] or [tokens][VMERGED]; staging
    std::list<set_entry> vattn_apps;

    void load_vision(const std::string& path) {
        if (!std::filesystem::exists(path)) throw std::runtime_error("d1_lfm2: no vision weights at " + path);
        SafeTensors st(path);
        auto f32 = [&](const std::string& name, size_t n) {
            buffer<bf16> b;
            load_bf16(st, b, name, n);
            return to_f32(b);
        };
        // linears <name>.weight [rows][din] / .bias [rows] stacked, zero-padded to [Dout][Din], packed with the biases
        struct lin_part { std::string name; uint32_t rows, din; };
        auto lin = [&](buffer<uint8_t>& dst, uint32_t Din, uint32_t Dout, const std::vector<lin_part>& parts) {
            std::vector<uint16_t> W((size_t)Dout * Din, 0), B(Dout, 0);
            uint32_t r0 = 0;
            for (const lin_part& p : parts) {
                buffer<bf16> w, b;
                load_bf16(st, w, p.name + ".weight", (size_t)p.rows * p.din);
                load_bf16(st, b, p.name + ".bias", p.rows);
                for (uint32_t r = 0; r < p.rows; r++)
                    std::memcpy(&W[(size_t)(r0 + r) * Din], u16p(w.data()) + (size_t)r * p.din, (size_t)p.din * 2);
                std::memcpy(&B[r0], u16p(b.data()), (size_t)p.rows * 2);
                r0 += p.rows;
            }
            dst = bo_maker.create_bo_buffer<uint8_t>(d1_acc16::w16_bytes(Din, Dout));
            d1_acc16::pack_w16(dst.data(), [&](uint32_t r, uint32_t k) { return &W[(size_t)r * Din + k]; }, Din, Dout, B.data());
            dst.sync_to_device();
        };
        const std::string t = "model.vision_tower.vision_model.";
        lin(vw_patch, VPATCH, VCO, {{t + "embeddings.patch_embedding", VC, VPATCH}});
        v_pos = f32(t + "embeddings.position_embedding.weight", (size_t)VGRID * VGRID * VC);
        std::vector<vis_layer> L;
        for (int l = 0; st.has_tensor(t + "encoder.layers." + std::to_string(l) + ".layer_norm1.weight"); l++) {
            const std::string p = t + "encoder.layers." + std::to_string(l) + ".";
            vis_layer v;
            v.ln1_w = f32(p + "layer_norm1.weight", VC);
            v.ln1_b = f32(p + "layer_norm1.bias", VC);
            v.ln2_w = f32(p + "layer_norm2.weight", VC);
            v.ln2_b = f32(p + "layer_norm2.bias", VC);
            lin(v.w_qkv, VCP, VQKV, {{p + "self_attn.q_proj", VC, VC}, {p + "self_attn.k_proj", VC, VC}, {p + "self_attn.v_proj", VC, VC}});
            lin(v.w_o, VCP, VCO, {{p + "self_attn.out_proj", VC, VC}});
            lin(v.w_fc1, VCP, VFFO, {{p + "mlp.fc1", VFF, VC}});
            lin(v.w_fc2, VFFK, VCO, {{p + "mlp.fc2", VC, VFF}});
            L.push_back(std::move(v));
        }
        if (L.empty()) throw std::runtime_error("d1_lfm2: no vision tower layers in " + path);
        v_post_w = f32(t + "post_layernorm.weight", VC);
        v_post_b = f32(t + "post_layernorm.bias", VC);
        const std::string m = "model.multi_modal_projector.";
        lin(vw_p1, VMERGED, VPROJ, {{m + "linear_1", VPROJ, VMERGED}});
        lin(vw_p2, VPROJ, D, {{m + "linear_2", D, VPROJ}});
        vis = std::move(L);
    }

    /// the position grid resized to ph x pw (F.interpolate bilinear, align_corners=False, antialias=True, in fp32):
    /// the columns, then the rows
    const std::vector<float>& positions(int ph, int pw) {
        auto it = v_pos_cache.find({ph, pw});
        if (it != v_pos_cache.end()) return it->second;
        if (v_pos_cache.size() >= 32) v_pos_cache.clear();
        auto weights = [](int n) {   // [n][VGRID]
            std::vector<float> w((size_t)n * VGRID, 0.f);
            const float scale = (float)VGRID / n, support = std::max(scale, 1.f);
            for (int i = 0; i < n; ++i) {
                const float center = (i + 0.5f) * scale - 0.5f;
                float total = 0;
                for (int s = 0; s < (int)VGRID; ++s)
                    total += w[(size_t)i * VGRID + s] = std::max(0.f, 1.f - std::abs((float)s - center) / support);
                for (int s = 0; s < (int)VGRID; ++s) w[(size_t)i * VGRID + s] /= total;
            }
            return w;
        };
        const auto wr = weights(ph), wc = weights(pw);
        std::vector<float> cols((size_t)VGRID * pw * VC, 0.f);   // [grid row][output column][VC]
        std::vector<float> out((size_t)ph * pw * VC, 0.f);
        #pragma omp parallel for num_threads(host_threads())
        for (int a = 0; a < (int)VGRID; ++a)
            for (int j = 0; j < pw; ++j) {
                float* o = &cols[((size_t)a * pw + j) * VC];
                for (int b = 0; b < (int)VGRID; ++b) {
                    const float wt = wc[(size_t)j * VGRID + b];
                    if (wt == 0.f) continue;
                    const float* src = &v_pos[((size_t)a * VGRID + b) * VC];
                    for (uint32_t k = 0; k < VC; ++k) o[k] += wt * src[k];
                }
            }
        #pragma omp parallel for num_threads(host_threads())
        for (int i = 0; i < ph; ++i)
            for (int a = 0; a < (int)VGRID; ++a) {
                const float wt = wr[(size_t)i * VGRID + a];
                if (wt == 0.f) continue;
                for (int j = 0; j < pw; ++j) {
                    float* o = &out[((size_t)i * pw + j) * VC];
                    const float* src = &cols[((size_t)a * pw + j) * VC];
                    for (uint32_t k = 0; k < VC; ++k) o[k] += wt * src[k];
                }
            }
        return v_pos_cache.emplace(std::make_pair(ph, pw), std::move(out)).first->second;
    }

    void vis_grow(size_t rows, size_t tok_rows) {
        if (rows > v_cap) {
            v_cap = rows;
            VX.assign(rows * VC, 0.0f);
            VS.assign(rows * VC, 0);
            vy = bo_maker.create_bo_buffer<bf16>(rows * VFFO);
            vxf = bo_maker.create_bo_buffer<uint8_t>(d1_acc16::x_bytes(std::max<size_t>(rows, CHUNK), VFFK));
        }
        const size_t hb = std::max(rows * VCP, tok_rows * VMERGED);
        if (VH.size() < hb) VH.assign(hb, 0);
        const size_t xb = std::max(d1_acc16::x_bytes(rows, VCP), d1_acc16::x_bytes(tok_rows, VMERGED));
        if (xb > v_xcap) {
            v_xcap = xb;
            vxp = bo_maker.create_bo_buffer<uint8_t>(xb);
        }
    }

    /// one bfp16 matmul of `rows` rows (x at byte xo, Din columns) into y, waited for
    void vmm(int kind, uint32_t rows, uint32_t Din, buffer<bf16>& y, buffer<uint8_t>& x, size_t xo, buffer<uint8_t>& w) {
        x.sync_range_to_device_exact(xo, d1_acc16::x_bytes(rows, Din));
        std::vector<job> jobs;
        jobs.push_back({APP_MM16, mm_app(kind, rows).create_run(bound_arg{&y, 0}, bound_arg{&x, xo}, w)});
        submit(jobs).wait();
    }

    /// fp32 LayerNorm of one row of VC
    static void ln_row(float* y, const float* x, const float* w, const float* b) {
        __m512 s = _mm512_setzero_ps();
        for (uint32_t d = 0; d < VC; d += 16) s = _mm512_add_ps(s, _mm512_loadu_ps(x + d));
        const __m512 mean = _mm512_set1_ps(_mm512_reduce_add_ps(s) / (float)VC);
        __m512 v = _mm512_setzero_ps();
        for (uint32_t d = 0; d < VC; d += 16) {
            const __m512 c = _mm512_sub_ps(_mm512_loadu_ps(x + d), mean);
            v = _mm512_fmadd_ps(c, c, v);
        }
        const __m512 inv = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(v) / (float)VC + VEPS));
        for (uint32_t d = 0; d < VC; d += 16) {
            const __m512 c = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(x + d), mean), inv);
            _mm512_storeu_ps(y + d, _mm512_fmadd_ps(c, _mm512_loadu_ps(w + d), _mm512_loadu_ps(b + d)));
        }
    }

    /// VH = bf16(LayerNorm(VX)) of rows [r0, r1) (zero on padding rows and past column VC), packed into vxp
    void vis_ln_pack(uint32_t r0, uint32_t r1, const std::vector<float>& w, const std::vector<float>& b) {
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (int g = 0; g < (int)(r1 - r0) / 8; g++) {
            const uint32_t r8 = r0 + 8u * g;
            float tmp[VC];
            for (uint32_t r = r8; r < r8 + 8; r++) {
                uint16_t* h = &VH[(size_t)r * VCP];
                std::fill(h + VC, h + VCP, (uint16_t)0);
                if (v_row[r] < 0) { std::fill(h, h + VC, (uint16_t)0); continue; }
                ln_row(tmp, &VX[(size_t)r * VC], w.data(), b.data());
                for (uint32_t d = 0; d < VC; d += 16) st_bf(h + d, _mm512_loadu_ps(tmp + d));
            }
            d1_acc16::pack_group(vxp.data() + d1_acc16::x_bytes(r8, VCP), &VH[(size_t)r8 * VCP], VCP, VCP);
        }
    }

    struct vis_img { uint32_t r0, n, ph, pw, Lq, Lp, t0; size_t q0, kv0; };   // t0: the first token row
    /// a stream: crops [b0, b1) at rows [r0, r0 + rows) (whole 512-row rounds), their q / o and K / V elements
    struct vis_stream { uint32_t r0, rows; size_t b0, b1, q0, q_n, kv0, kv_n; };

    npu_app& vattn_app(const vis_img& v) {
        std::vector<int> key = {(int)v.n, (int)v.Lq, (int)v.Lp};
        for (auto it = vattn_apps.begin(); it != vattn_apps.end(); ++it)
            if (it->key == key) {
                vattn_apps.splice(vattn_apps.begin(), vattn_apps, it);
                return vattn_apps.front().app;
            }
        if (vattn_apps.size() >= 32) vattn_apps.pop_back();
        vattn_apps.push_front(set_entry{key, mgr[APP_ATTN]->create_app()});
        npu_app& a = vattn_apps.front().app;
        d1_attn::set_pack set;
        set.n = (int)v.n; set.ng = 0; set.e[0] = (int)v.n;
        d1_attn::gen_seq(a.seq(), 0, v.Lq, (int)v.Lp, 0, false, &set);
        return a;
    }

    /// start a stream's matmul (x: Din columns from row s.r0) as jobs of at most CHUNK rows in one submission; the
    /// outputs at vy from row s.r0 (pitch VFFO), back to back at the kind's width W
    submission vis_mm(int kind, const vis_stream& s, uint32_t Din, uint32_t W, buffer<uint8_t>& x, buffer<uint8_t>& w) {
        x.sync_range_to_device_exact(d1_acc16::x_bytes(s.r0, Din), d1_acc16::x_bytes(s.rows, Din));
        std::vector<job> jobs;
        for (uint32_t c0 = 0; c0 < s.rows; c0 += CHUNK) {
            const uint32_t rows = std::min(CHUNK, s.rows - c0);
            jobs.push_back({APP_MM16, mm_app(kind, rows).create_run(bound_arg{&vy, ((size_t)s.r0 * VFFO + (size_t)c0 * W) * 2},
                                                                    bound_arg{&x, d1_acc16::x_bytes(s.r0 + c0, Din)}, w)});
        }
        return submit(jobs);
    }

    /// a stream's matmul output rows (width W), synced back
    const uint16_t* vis_y(const vis_stream& s, uint32_t W) {
        vy.sync_range_from_device_exact((size_t)s.r0 * VFFO * 2, (size_t)s.rows * W * 2);
        return u16p(vy.data()) + (size_t)s.r0 * VFFO;
    }

    /// a stream's q / K / V into its crops' call slots (head 4 c + s: KV slot s of call c, q slot 4 s + quarter),
    /// K / V packed, both synced
    void vis_qkv_host(const vis_stream& s, const std::vector<vis_img>& V, int nt) {
        const uint16_t* y = vis_y(s, VQKV);
        uint16_t* qh = u16p(vq.data());
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int i = 0; i < (int)s.rows; i++) {
            const uint32_t r = s.r0 + i;
            if (v_row[r] < 0) continue;
            const vis_img& v = V[v_row[r]];
            const uint32_t p = r - v.r0, u = p / v.Lq, qi = p % v.Lq;
            const uint16_t* row = y + (size_t)i * VQKV;
            for (uint32_t h = 0; h < VNH; h++) {
                const uint32_t c = h / 4, sl = h % 4;
                uint16_t* qd = qh + v.q0 + ((size_t)c * v.Lq + qi) * 2048 + (4 * sl + u) * 128;
                const uint16_t* qs = row + h * VHD;
                for (uint32_t d = 0; d < VHD; d++) qd[d] = f2bf(bf2f(qs[d]) * VQ_SCALE);
                uint16_t* kd = &VKV[v.kv0 + (size_t)c * 2 * v.Lp * 512 + (size_t)p * 512 + sl * 128];
                std::memcpy(kd, row + VC + h * VHD, VHD * 2);
                std::memcpy(kd + (size_t)v.Lp * 512, row + 2 * VC + h * VHD, VHD * 2);
            }
        }
        std::vector<std::array<uint32_t, 3>> jobs;   // (crop, call, 16-key block)
        for (size_t b = s.b0; b < s.b1; b++)
            for (uint32_t c = 0; c < 4; c++)
                for (uint32_t k = 0; k < V[b].Lp / 16; k++) jobs.push_back({(uint32_t)b, c, k});
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int j = 0; j < (int)jobs.size(); j++) {
            const vis_img& v = V[jobs[j][0]];
            const size_t e = v.kv0 + (size_t)jobs[j][1] * 2 * v.Lp * 512;
            d1_attn::pack_kv(vkvp.data() + e * 9 / 8, &VKV[e], &VKV[e + (size_t)v.Lp * 512], (int)v.Lp,
                             (int)jobs[j][2], (int)jobs[j][2] + 1);
        }
        vq.sync_range_to_device_exact(s.q0 * 2, s.q_n * 2);
        vkvp.sync_range_to_device_exact(s.kv0 * 9 / 8, s.kv_n * 9 / 8);
    }

    /// start a stream's attention, 4 calls per crop. On the switches the calls go into windows of at most 16 apps
    /// (vattn_apps keeps 32, so no app of the pending window dies); the last window is left running.
    submission vis_attn(const vis_stream& s, const std::vector<vis_img>& V) {
        submission sub;
#if !defined(FLM_USE_HRX)
        std::vector<d1_launch::hop> hops(1);
        hops[0].to = "mmq_then_attn";
        std::vector<const npu_app*> apps;
#endif
        for (size_t b = s.b0; b < s.b1; b++) {
            const vis_img& v = V[b];
            npu_app& a = vattn_app(v);
#if !defined(FLM_USE_HRX)
            if (ll.ready && std::find(apps.begin(), apps.end(), &a) == apps.end()) {
                if (apps.size() == 16) {
                    ll.window(mgr[APP_MMQ], hops, "attn_then_mmq");
                    hops[0].runs.clear();
                    apps.clear();
                }
                apps.push_back(&a);
            }
#endif
            for (uint32_t c = 0; c < 4; c++) {
                const size_t qo = (v.q0 + (size_t)c * v.Lq * 2048) * 2;
                const bound_arg ob{&vo, qo}, qb{&vq, qo}, kb{&vkvp, (v.kv0 + (size_t)c * 2 * v.Lp * 512) * 9 / 8};
#if !defined(FLM_USE_HRX)
                if (ll.ready) {
                    hops[0].runs.push_back(a.create_run(ob, qb, kb));
                    continue;
                }
#endif
                a(ob, qb, kb);
            }
        }
#if !defined(FLM_USE_HRX)
        if (!hops[0].runs.empty()) sub.lists.push_back(ll.submit(mgr[APP_MMQ], hops, "attn_then_mmq"));
#endif
        return sub;
    }

    /// a stream's attention output (per head its call's slot), packed as the o matmul's x
    void vis_o_host(const vis_stream& s, const std::vector<vis_img>& V, int nt) {
        vo.sync_range_from_device_exact(s.q0 * 2, s.q_n * 2);
        const uint16_t* oh = u16p(vo.data());
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int g = 0; g < (int)s.rows / 8; g++) {
            const uint32_t r8 = s.r0 + 8u * g;
            for (uint32_t r = r8; r < r8 + 8; r++) {
                uint16_t* h = &VH[(size_t)r * VCP];
                std::fill(h + VC, h + VCP, (uint16_t)0);
                if (v_row[r] < 0) { std::fill(h, h + VC, (uint16_t)0); continue; }
                const vis_img& v = V[v_row[r]];
                const uint32_t p = r - v.r0, u = p / v.Lq, qi = p % v.Lq;
                for (uint32_t hd = 0; hd < VNH; hd++) {
                    const uint32_t c = hd / 4, sl = hd % 4;
                    std::memcpy(h + hd * VHD, oh + v.q0 + ((size_t)c * v.Lq + qi) * 2048 + (4 * sl + u) * 128, VHD * 2);
                }
            }
            d1_acc16::pack_group(vxp.data() + d1_acc16::x_bytes(r8, VCP), &VH[(size_t)r8 * VCP], VCP, VCP);
        }
    }

    /// VX += a stream's matmul output (width VCO); then (ln_w) the next matmul's x = LayerNorm(VX), packed
    void vis_res_host(const vis_stream& s, const std::vector<float>* ln_w, const std::vector<float>* ln_b, int nt) {
        const uint16_t* y = vis_y(s, VCO);
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int g = 0; g < (int)s.rows / 8; g++) {
            const uint32_t r8 = s.r0 + 8u * g;
            float tmp[VC];
            for (uint32_t r = r8; r < r8 + 8; r++) {
                uint16_t* h = &VH[(size_t)r * VCP];
                std::fill(h + VC, h + VCP, (uint16_t)0);
                if (v_row[r] < 0) { std::fill(h, h + VC, (uint16_t)0); continue; }
                float* x = &VX[(size_t)r * VC];
                const uint16_t* yr = y + (size_t)(r - s.r0) * VCO;
                for (uint32_t d = 0; d < VC; d += 16) _mm512_storeu_ps(x + d, _mm512_add_ps(_mm512_loadu_ps(x + d), ld_bf(yr + d)));
                if (!ln_w) continue;
                ln_row(tmp, x, ln_w->data(), ln_b->data());
                for (uint32_t d = 0; d < VC; d += 16) st_bf(h + d, _mm512_loadu_ps(tmp + d));
            }
            if (ln_w) d1_acc16::pack_group(vxp.data() + d1_acc16::x_bytes(r8, VCP), &VH[(size_t)r8 * VCP], VCP, VCP);
        }
    }

    /// a stream's fc1 output (GELU applied on the cores) packed as fc2's x
    void vis_fc_host(const vis_stream& s, int nt) {
        const uint16_t* y = vis_y(s, VFFO);
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int g = 0; g < (int)s.rows / 8; g++)
            d1_acc16::pack_group(vxf.data() + d1_acc16::x_bytes(s.r0 + 8 * g, VFFK), y + (size_t)8 * g * VFFO, VFFO, VFFK);
    }

    /// a crop's patch rows in a tower call: the matmul rounds its outputs by the row's place in its 512-row round, so
    /// each crop starts a round (and its tokens one of the projector) and so does not depend on the other crops
    static uint32_t vis_rows(size_t n) { return (uint32_t)(n + 511) / 512 * 512; }

    /// one tower + projector call over crops: each crop's tokens, and its tower output. The crops sit in two streams
    /// (whole crops, about half the rows each) that take turns as run()'s parts do: one stream's matmul or attention
    /// runs on the NPU while the host does the other's stage.
    void vis_group(const std::vector<d1_image>& imgs, const std::vector<size_t>& idx, std::vector<buffer<bf16>>& out,
                   std::vector<std::vector<float>>* tower) {
        const int nt = host_threads();
        size_t split = idx.size();
        {
            size_t total = 0, acc = 0, best = SIZE_MAX;
            for (size_t j : idx) total += vis_rows((size_t)imgs[j].grid_h * imgs[j].grid_w);
            for (size_t k = 1; k < idx.size(); k++) {
                acc += vis_rows((size_t)imgs[idx[k - 1]].grid_h * imgs[idx[k - 1]].grid_w);
                const size_t d = acc * 2 > total ? acc * 2 - total : total - acc * 2;
                if (d < best) { best = d; split = k; }
            }
        }
        std::vector<vis_img> V;
        std::vector<vis_stream> ST;
        uint32_t R = 0, Tp = 0;
        size_t q_el = 0, kv_el = 0;
        for (size_t k = 0; k < idx.size(); k++) {
            if (k == 0 || k == split) ST.push_back({R, 0, k, k, q_el, 0, kv_el, 0});
            vis_img v;
            v.ph = (uint32_t)imgs[idx[k]].grid_h; v.pw = (uint32_t)imgs[idx[k]].grid_w;
            v.r0 = R; v.n = v.ph * v.pw;
            v.t0 = Tp;
            v.Lp = (v.n + 127) / 128 * 128;
            v.Lq = ((v.n + 3) / 4 + d1_attn::ROWS - 1) / d1_attn::ROWS * d1_attn::ROWS;
            v.q0 = q_el; v.kv0 = kv_el;
            q_el += (size_t)4 * v.Lq * 2048;
            kv_el += (size_t)4 * 2 * v.Lp * 512;
            R += vis_rows(v.n);
            Tp += vis_rows(v.n / 4);
            V.push_back(v);
            vis_stream& s = ST.back();
            s.b1 = k + 1;
            s.rows = R - s.r0;
            s.q_n = q_el - s.q0;
            s.kv_n = kv_el - s.kv0;
        }
        const uint32_t Rp = R;
        vis_grow(Rp, Tp);
        if (q_el > v_qcap) { v_qcap = q_el; vq = bo_maker.create_bo_buffer<bf16>(q_el); vo = bo_maker.create_bo_buffer<bf16>(q_el); }
        if (kv_el > v_kvcap) { v_kvcap = kv_el; vkvp = bo_maker.create_bo_buffer<uint8_t>(kv_el * 9 / 8); }
        if (VKV.size() < kv_el) VKV.resize(kv_el);
        // the padding (dims 72..127, q slots past the crop) stays zero over the layers
        std::memset(vq.data(), 0, q_el * 2);
        std::memset(VKV.data(), 0, kv_el * 2);
        v_row.assign(Rp, -1);
        for (size_t b = 0; b < V.size(); b++)
            std::fill(v_row.begin() + V[b].r0, v_row.begin() + V[b].r0 + V[b].n, (int)b);

        // patch embedding (+ bias), then the resized positions
        std::vector<const float*> pos(V.size());
        for (size_t b = 0; b < V.size(); b++) pos[b] = positions((int)V[b].ph, (int)V[b].pw).data();
        {
            uint16_t* P = VH.data();
            for (const vis_img& v : V) {
                std::memcpy(P + (size_t)v.r0 * VPATCH, imgs[idx[&v - V.data()]].patches, (size_t)v.n * VPATCH * 2);
                std::fill(P + (size_t)(v.r0 + v.n) * VPATCH, P + (size_t)(v.r0 + vis_rows(v.n)) * VPATCH, (uint16_t)0);
            }
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int g = 0; g < (int)Rp / 8; g++)
                d1_acc16::pack_group(vxp.data() + d1_acc16::x_bytes(8 * g, VPATCH), P + (size_t)8 * g * VPATCH, VPATCH, VPATCH);
        }
        T.tick("v_prep");
        for (uint32_t c0 = 0; c0 < Rp; c0 += CHUNK) {
            const uint32_t rows = std::min(CHUNK, Rp - c0);
            vmm(V_PATCH, rows, VPATCH, y_o, vxp, d1_acc16::x_bytes(c0, VPATCH), vw_patch);
            y_o.sync_range_from_device_exact(0, (size_t)rows * VCO * 2);
            const uint16_t* y = u16p(y_o.data());
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int i = 0; i < (int)rows; i++) {
                const uint32_t r = c0 + i;
                float* x = &VX[(size_t)r * VC];
                if (v_row[r] < 0) { std::fill(x, x + VC, 0.0f); continue; }
                const vis_img& v = V[v_row[r]];
                const float* pr = pos[v_row[r]] + (size_t)(r - v.r0) * VC;
                const uint16_t* yr = y + (size_t)i * VCO;
                for (uint32_t d = 0; d < VC; d += 16) _mm512_storeu_ps(x + d, _mm512_add_ps(ld_bf(yr + d), _mm512_loadu_ps(pr + d)));
            }
        }
        T.tick("v_patch");
        vis_ln_pack(0, Rp, vis[0].ln1_w, vis[0].ln1_b);
        T.tick("v_ln");

        // the layers: attention (q / K / V to the calls' slots, the calls, o), then the MLP (fc1 + GELU on the
        // cores, its output repacked as fc2's x); each residual add makes the next matmul's x
        std::vector<step> steps;
        for (size_t l = 0; l < vis.size(); l++) {
            vis_layer& L = vis[l];
            const vis_layer* nx = l + 1 < vis.size() ? &vis[l + 1] : nullptr;
            for (const vis_stream& s : ST)
                steps.push_back({[this, &L, s]() { return vis_mm(V_QKV, s, VCP, VQKV, vxp, L.w_qkv); },
                                 [this, s, &V, nt]() { vis_qkv_host(s, V, nt); }, "v_mm_qkv", "v_qkv_host"});
            for (const vis_stream& s : ST)
                steps.push_back({[this, s, &V]() { return vis_attn(s, V); },
                                 [this, s, &V, nt]() { vis_o_host(s, V, nt); }, "v_attn", "v_o_host"});
            for (const vis_stream& s : ST)
                steps.push_back({[this, &L, s]() { return vis_mm(V_O, s, VCP, VCO, vxp, L.w_o); },
                                 [this, &L, s, nt]() { vis_res_host(s, &L.ln2_w, &L.ln2_b, nt); }, "v_mm_o", "v_res_host"});
            for (const vis_stream& s : ST)
                steps.push_back({[this, &L, s]() { return vis_mm(V_FC1, s, VCP, VFFO, vxp, L.w_fc1); },
                                 [this, s, nt]() { vis_fc_host(s, nt); }, "v_mm_fc1", "v_fc_host"});
            for (const vis_stream& s : ST)
                steps.push_back({[this, &L, s]() { return vis_mm(V_FC2, s, VFFK, VCO, vxf, L.w_fc2); },
                                 [this, s, nx, nt]() { vis_res_host(s, nx ? &nx->ln1_w : nullptr, nx ? &nx->ln1_b : nullptr, nt); },
                                 "v_mm_fc2", "v_res_host"});
        }
        pipeline(steps, ST.size());

        // post_layernorm, then the projector: pixel unshuffle (token (i, j) = patches (2 i + b, 2 j + a) at block
        // 2 b + a), linear_1, erf GELU, linear_2
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int r = 0; r < (int)Rp; r++) {
            if (v_row[r] < 0) continue;
            float* x = &VX[(size_t)r * VC];
            ln_row(x, x, v_post_w.data(), v_post_b.data());
            for (uint32_t d = 0; d < VC; d += 16) st_bf(&VS[(size_t)r * VC + d], _mm512_loadu_ps(x + d));
        }
        if (tower)
            for (size_t b = 0; b < V.size(); b++)
                (*tower)[idx[b]].assign(VX.begin() + (size_t)V[b].r0 * VC, VX.begin() + (size_t)(V[b].r0 + V[b].n) * VC);
        std::vector<int> t_row(Tp, -1);   // a token row's crop, -1 on padding
        for (size_t b = 0; b < V.size(); b++)
            std::fill(t_row.begin() + V[b].t0, t_row.begin() + V[b].t0 + V[b].n / 4, (int)b);
        auto tok_real = [&](uint32_t t) { return t_row[t] >= 0; };
        uint16_t* P = VH.data();
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int t = 0; t < (int)Tp; t++) {
            uint16_t* o = P + (size_t)t * VMERGED;
            if (!tok_real(t)) { std::fill(o, o + VMERGED, (uint16_t)0); continue; }
            const vis_img& v = V[t_row[t]];
            const uint32_t k = t - v.t0, i = k / (v.pw / 2), j = k % (v.pw / 2);
            for (uint32_t blk = 0; blk < 4; blk++) {
                const uint32_t a = blk % 2, b = blk / 2;
                std::memcpy(o + blk * VC, &VS[(size_t)(v.r0 + (2 * i + b) * v.pw + 2 * j + a) * VC], VC * 2);
            }
        }
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int g = 0; g < (int)Tp / 8; g++)
            d1_acc16::pack_group(vxp.data() + d1_acc16::x_bytes(8 * g, VMERGED), P + (size_t)8 * g * VMERGED, VMERGED, VMERGED);
        T.tick("v_post");
        for (size_t b = 0; b < V.size(); b++) out[idx[b]] = buffer<bf16>((size_t)(V[b].n / 4) * D);
        std::vector<uint16_t> G((size_t)std::min(CHUNK, Tp) * VPROJ);
        for (uint32_t c0 = 0; c0 < Tp; c0 += CHUNK) {
            const uint32_t rows = std::min(CHUNK, Tp - c0);
            vmm(V_P1, rows, VMERGED, y_o, vxp, d1_acc16::x_bytes(c0, VMERGED), vw_p1);
            y_o.sync_range_from_device_exact(0, (size_t)rows * VPROJ * 2);
            T.tick("v_mm_p1");
            const uint16_t* y = u16p(y_o.data());
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int g = 0; g < (int)rows / 8; g++) {
                for (uint32_t i = 8u * g; i < 8u * g + 8; i++)
                    for (uint32_t d = 0; d < VPROJ; d++) {
                        const float v = tok_real(c0 + i) ? bf2f(y[(size_t)i * VPROJ + d]) : 0.0f;
                        G[(size_t)i * VPROJ + d] = f2bf(0.5f * v * (1.0f + std::erf(v * 0.70710678118654752f)));
                    }
                d1_acc16::pack_group(vxf.data() + d1_acc16::x_bytes(8 * g, VPROJ), &G[(size_t)8 * g * VPROJ], VPROJ, VPROJ);
            }
            T.tick("v_gelu");
            vmm(V_P2, rows, VPROJ, y_o, vxf, 0, vw_p2);
            y_o.sync_range_from_device_exact(0, (size_t)rows * D * 2);
            const uint16_t* y2 = u16p(y_o.data());
            for (size_t b = 0; b < V.size(); b++) {
                const uint32_t t0 = V[b].t0, tn = V[b].n / 4;
                const uint32_t lo = std::max(t0, c0), hi = std::min(t0 + tn, c0 + rows);
                if (lo < hi)
                    std::memcpy(u16p(out[idx[b]].data()) + (size_t)(lo - t0) * D, y2 + (size_t)(lo - c0) * D, (size_t)(hi - lo) * D * 2);
            }
            T.tick("v_mm_p2");
        }
    }

    std::vector<buffer<bf16>> encode_images(const std::vector<d1_image>& imgs, std::vector<std::vector<float>>* tower) {
        if (vis.empty()) throw std::runtime_error("d1_lfm2: the vision tower is not loaded");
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
            if (!group.empty() && n + vis_rows(np) > VIS_GROUP) { vis_group(imgs, group, out, tower); group.clear(); n = 0; }
            group.push_back(j);
            n += vis_rows(np);
            patches += np;
        }
        if (!group.empty()) vis_group(imgs, group, out, tower);
        T.print((int)patches, (int)patches / 4);
        return out;
    }
};

d1_lfm2::d1_lfm2(LM_Config config, npu_xclbin_manager* npu, int max_len) : _impl(new Impl(config, npu, max_len)) {}
d1_lfm2::~d1_lfm2() = default;
void d1_lfm2::load_weights(Q4NX& q4nx) { _impl->load_weights(q4nx); }
std::vector<std::vector<buffer<bf16>>> d1_lfm2::run(const std::vector<d1_sequence>& seqs) { return _impl->run(seqs); }
const bf16* d1_lfm2::embedding_row(int id) const { return reinterpret_cast<const bf16*>(_impl->emb + (size_t)id * D); }
int d1_lfm2::hidden_size() const { return (int)D; }
void d1_lfm2::load_vision(const std::string& path) { _impl->load_vision(path); }
bool d1_lfm2::has_vision() const { return !_impl->vis.empty(); }
std::vector<buffer<bf16>> d1_lfm2::encode_images(const std::vector<d1_image>& images,
                                                 std::vector<std::vector<float>>* tower) {
    return _impl->encode_images(images, tower);
}
