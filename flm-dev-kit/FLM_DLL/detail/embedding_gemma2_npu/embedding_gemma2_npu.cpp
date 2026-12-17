// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file embedding_gemma2_npu.cpp
/// \brief embedding_gemma2_npu: one sequence per pass, padded to a whole 512-row matmul round. The linears run on
///        the NPU (mm.xclbin: bfp16 weight tiles retiled at load from the package's bfp16 blocks, bfp16 x; y the
///        host only reads back as bfp16 x too (act 6), bf16 for the per-layer gate and the per-layer model):
///        per layer q/k/v fused, o, gate/up with the tanh GELU product (act 5) into down, the per-layer gate with
///        tanh GELU (act 2) and the per-layer projection; once per pass the per-layer model projection (4 calls of
///        3072 columns). The attention is bidirectional: sliding layers (|i - j| <= 512) run the fused attention
///        (attn_sliding.xclbin) on bf16 Q / K / V, as a guest in mm's hardware context on the control-packet
///        switches of eg2.switches (eg2_launch.hpp), else in its own context; global layers two of those matmuls around a host softmax: S = Q K^T
///        (K as the weight), then O^T = V^T P^T (V^T as x, P as the weight, so the head size fills the 512 rows of a
///        round). EMBEDDING_GEMMA2_SLIDING_MM=1: sliding layers the same way per 512-query block over its 1536-key
///        window; EMBEDDING_GEMMA2_HOST_ATTN=1: all on the host. The host keeps the fp32 residual and does the norms,
///        q / k / v norm + RoPE, the softmax, the per-layer input product, the layer scalar, the mean over the
///        tokens and, on that mean, the 512 -> 768 projection (linear, so pooling first is exact).
#include "models/embedding_gemma2/embedding_gemma2_npu.hpp"
#include "eg2_acc16.hpp"
#include "eg2_audio.hpp"
#include "eg2_global.hpp"
#include "eg2_host.hpp"
#include "eg2_launch.hpp"
#include "eg2_swa.hpp"
#include "eg2_vision.hpp"
#include "tensor_utils/safe_tensors.hpp"
#include "utils/utils.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>

using namespace eg2_host;

namespace {

constexpr int MAX_TOKENS = 8192;
constexpr uint32_t D = 512, I = 2048, DP = 512, OUT_DIM = 768, PLE_CALL = 3072;
constexpr uint32_t NH = 4, DH_S = 256, NKV_S = 2, DH_G = 512, NKV_G = 1;
constexpr int WINDOW = 512;
// attention: scores per call at most S_BUDGET (bf16); sliding layers SLB query blocks of 512 per call, each over
// the 1536 keys of its window, the 2 query heads of a kv head as 1024 rows
constexpr uint32_t S_BUDGET = 16u << 20, SLB = 4, QB_ROWS = 512, KWIN = 1536;

enum mm_kind { MM_QKV_S, MM_QKV_G, MM_O_S, MM_O_G, MM_MLP, MM_PLE_GATE, MM_PLE_PROJ, MM_PLE_MODEL,
               MM_AS_G, MM_AO_G, MM_AS_S, MM_AO_S };

/// global attention: query rows (head-major, 4 Rp) per call
uint32_t g_chunk(uint32_t Rp) { return std::min(NH * Rp, std::max(1024u, S_BUDGET / Rp / 1024 * 1024)); }

} // namespace

extern "C" int flm_embedding_gemma2_max_input_tokens() noexcept { return MAX_TOKENS; }

struct embedding_gemma2_npu::Impl {
    LM_Config config;
    npu_xclbin_manager* npu;
    uint32_t L = 0;
    float eps = 1e-6f;

    npu_app_manager* mm_mgr = nullptr;
    npu_app bo_maker;
    npu_app_manager* swa_mgr = nullptr;  // sliding attention (nullptr: the matmul path; mm_mgr: a guest)
    npu_app swa_bo_maker;
    eg2_launch ll{{"cold_mm", "mm_then_attn", "attn_then_mm"}, "EMBEDDING_GEMMA2",
                  {"mm_then_gattn", "gattn_then_mm", "mm_then_vattn", "vattn_then_mm"}};
    npu_app_manager* gattn_mgr = nullptr; // global attention (nullptr: the matmul path; mm_mgr: a guest)
    npu_app gattn_bo_maker;

    struct layer {
        bool global = false;
        float scalar = 1.0f;
        buffer<uint8_t> w_qkv, w_o, w_glu, w_down, w_gate, w_proj;   // w16 tiles
        std::vector<float> in_norm, post_attn_norm, pre_ff_norm, post_ff_norm, post_ple_norm, q_norm, k_norm;
    };
    std::vector<layer> layers;
    buffer<bf16> emb;                   // [vocab][512], raw (times sqrt(512) here)
    buffer<uint8_t> w_ple;              // per_layer_model_projection, w16 [12288 x 512]
    std::vector<float> ple_norm, final_norm;
    std::vector<float> w_out;           // embedding_projection [768][512], fp32 from its bfp16 blocks
    rope_table rope_s, rope_g;

    // device buffers (grown on demand)
    size_t cap_rows = 0;
    buffer<uint8_t> xp, xo, hid;        // bfp16 x of Din 512 / of the o projection (Din up to 2048) / GEGLU channels
    buffer<bf16> y_wide, y_d, y_g;      // bf16 [rows][3072] or bfp16 x of q / k / v; bfp16 x of 512; bf16 [rows][512]
    buffer<uint8_t> xq, wk, wp, xv;     // attention: Q as x, K as the weight, P as the weight, V^T as x
    buffer<bf16> ys, yo;                // scores, O^T
    buffer<uint8_t> aq, akv;            // sliding attention: q, K then V^T bfp16 tiles (eg2_swa layouts)
    buffer<uint8_t> ao;                 // and its o as the o projection's x, when it has its own context (else it writes xo)
    buffer<uint8_t> gq, gkv;            // global attention: q, K then V^T bfp16 tiles (eg2_global layouts)
    buffer<bf16> go;                    // and its o

    // host
    std::vector<float> X;               // residual fp32 [rows][512]
    std::vector<uint16_t> H;            // bf16 [rows][2048]: the next matmul's x before packing
    std::vector<float> Q, K, V;         // [n][heads][dh]
    std::vector<uint16_t> P;            // per-layer inputs, bf16 [L][n][512]
    std::vector<uint16_t> QB, VT;       // attention staging: Q rows, V^T rows (bf16)
    bool host_attn = false;

    using npu_run = decltype(std::declval<npu_app&>().create_run(std::declval<buffer<bf16>&>(), std::declval<buffer<uint8_t>&>(),
                                                                  std::declval<buffer<uint8_t>&>()));
    std::map<std::pair<int, uint32_t>, npu_app> mm_apps;
    std::map<std::tuple<int, uint32_t, uint32_t>, npu_app> chunk_apps;   // (kind, first row, rows)
    uint32_t chunk_rows = 1024;         // the layers' pipeline chunk (a multiple of 512; 0: the whole pass)
    std::map<uint32_t, npu_app> swa_apps;   // by the real rows
    std::map<uint32_t, npu_app> gattn_apps; // by the real rows
    stage_timer T;

    // the media towers (the gemma4-it e4b kernels): built when the package names their weights
    std::string xclbin_dir;
    eg2_tower::eg2_tower_cfg tower_cfg;
    std::unique_ptr<eg2_tower::EG2_VisionTower> vision;
    std::unique_ptr<eg2_tower::EG2_AudioTower> audio;

    Impl(LM_Config c, npu_xclbin_manager* n) : config(c), npu(n) {
        const nlohmann::json& tc = config.sub("text_config");
        L = cfg_get<uint32_t>(tc, "num_hidden_layers", 0);
        eps = cfg_get<float>(tc, "rms_norm_eps", 1e-6f);
        if (cfg_get<uint32_t>(tc, "hidden_size", 0) != D || cfg_get<uint32_t>(tc, "intermediate_size", 0) != I ||
            cfg_get<uint32_t>(tc, "num_attention_heads", 0) != NH || cfg_get<uint32_t>(tc, "num_key_value_heads", 0) != NKV_S ||
            cfg_get<uint32_t>(tc, "head_dim", 0) != DH_S || cfg_get<uint32_t>(tc, "hidden_size_per_layer_input", 0) != DP ||
            cfg_get<uint32_t>(tc, "embedding_dim", 0) != OUT_DIM || cfg_get<int>(tc, "sliding_window", 0) != WINDOW ||
            L * DP % PLE_CALL != 0)
            throw std::runtime_error("embedding_gemma2: unsupported shape");
        const nlohmann::json& types = tc.at("layer_types");
        if (types.size() != L) throw std::runtime_error("embedding_gemma2: layer_types");
        layers.resize(L);
        for (uint32_t i = 0; i < L; i++) layers[i].global = types[i].get<std::string>() == "full_attention";
        const nlohmann::json& rp = cfg_sub(tc, "rope_parameters");
        rope_s.dh = DH_S;
        rope_s.theta = cfg_get<float>(cfg_sub(rp, "sliding_attention"), "rope_theta", 10000.0f);
        rope_g.dh = DH_G;
        rope_g.theta = cfg_get<float>(cfg_sub(rp, "full_attention"), "rope_theta", 1000000.0f);

        const std::string dir = utils::path_join(config.exec_path, "xclbins", config.model_name);
        const char* xd = std::getenv("EMBEDDING_GEMMA2_XCLBIN_DIR");
        const std::string d = xd ? std::string(xd) : dir;
        xclbin_dir = d;
        // a hardware context created while another process runs a pass on the switches disturbs that pass (and ours):
        // create them under the array lock (eg2_launch.hpp)
        eg2_array_lock array(true);
        mm_mgr = npu->register_xclbin(utils::path_join(d, "mm.xclbin"));
        bo_maker = mm_mgr->create_app();
        const char* sm = std::getenv("EMBEDDING_GEMMA2_SLIDING_MM");
        if (!(sm && sm[0] == '1')) {
            // eg2.switches (FLM_Xclbin/Embedding_Gemma2/eg2_switches, built against this mm.xclbin): the sliding
            // attention runs in mm's context; runlists need preemption off
            if (!npu->is_preemption_enabled() && ll.ensure(mm_mgr, utils::path_join(d, "eg2.switches"))) {
                header_print("embedding_gemma2", "sliding attention shares the mm hardware context (control-packet switches)");
                swa_mgr = mm_mgr;
            } else {
                swa_mgr = npu->register_xclbin(utils::path_join(d, "attn_sliding.xclbin"));
            }
            swa_bo_maker = swa_mgr->create_app();
        }
        const char* gm = std::getenv("EMBEDDING_GEMMA2_GLOBAL_MM");
        if (!(gm && gm[0] == '1')) {
            // the fused global attention: a guest in mm's context when eg2.switches has its switches, else its own
            // context (attn_global.xclbin), else (no xclbin) the matmul path
            const std::string gx = utils::path_join(d, "attn_global.xclbin");
#if !defined(FLM_USE_HRX)
            if (swa_mgr == mm_mgr && ll.has("mm_then_gattn") && ll.has("gattn_then_mm")) gattn_mgr = mm_mgr;
            else
#endif
            if (std::filesystem::exists(gx)) gattn_mgr = npu->register_xclbin(gx);
            if (gattn_mgr) gattn_bo_maker = gattn_mgr->create_app();
        }
        if (const char* e = std::getenv("EMBEDDING_GEMMA2_NO_GROUP")) eg2_acc16::group_rounds = e[0] != '1';
        if (const char* e = std::getenv("EMBEDDING_GEMMA2_HOST_ATTN")) host_attn = e[0] == '1';
        if (const char* e = std::getenv("EMBEDDING_GEMMA2_CHUNK")) chunk_rows = (uint32_t)std::atoi(e) / 512 * 512;
    }

    void grow(size_t rows) {
        if (rows <= cap_rows) return;
        size_t c = std::max<size_t>(cap_rows ? cap_rows : 1024, 1024);
        while (c < rows) c *= 2;
        cap_rows = c;
        xp = bo_maker.create_bo_buffer<uint8_t>(eg2_acc16::x_bytes(c, D));
        xo = bo_maker.create_bo_buffer<uint8_t>(eg2_acc16::x_bytes(c, NH * DH_G));
        hid = bo_maker.create_bo_buffer<uint8_t>(eg2_acc16::x_bytes(c, I));
        y_wide = bo_maker.create_bo_buffer<bf16>(eg2_acc16::x_bytes(c, PLE_CALL));   // two bfp16 y of PLE_CALL
        y_d = bo_maker.create_bo_buffer<bf16>(eg2_acc16::x_bytes(c, D) / 2);
        y_g = bo_maker.create_bo_buffer<bf16>(c * DP);
        using eg2_acc16::w16_bytes;
        xq = bo_maker.create_bo_buffer<uint8_t>(eg2_acc16::x_bytes(NH * c, DH_G));
        wk = bo_maker.create_bo_buffer<uint8_t>(std::max(w16_bytes(DH_G, (uint32_t)c), NKV_S * w16_bytes(DH_S, (uint32_t)c + 2 * WINDOW)));
        // w16 bytes are linear in Din x Dout: the global chunks' P is at most S_BUDGET entries
        wp = bo_maker.create_bo_buffer<uint8_t>(std::max(w16_bytes(1024, S_BUDGET / 1024), SLB * w16_bytes(KWIN, NH * QB_ROWS)));
        xv = bo_maker.create_bo_buffer<uint8_t>(eg2_acc16::x_bytes(NKV_S * DH_S, (uint32_t)c + 2 * WINDOW));
        ys = bo_maker.create_bo_buffer<bf16>(S_BUDGET);
        yo = bo_maker.create_bo_buffer<bf16>(std::max<size_t>((size_t)DH_G * NH * c, (size_t)SLB * NKV_S * DH_S * NH * QB_ROWS));
        if (swa_mgr) {
            aq = swa_bo_maker.create_bo_buffer<uint8_t>(eg2_swa::q_bytes((int)c));
            akv = swa_bo_maker.create_bo_buffer<uint8_t>(eg2_swa::kv_bytes((int)c));
            if (swa_mgr != mm_mgr) ao = swa_bo_maker.create_bo_buffer<uint8_t>(eg2_acc16::x_bytes(c, NH * DH_S));
        }
        if (gattn_mgr) {
            gq = gattn_bo_maker.create_bo_buffer<uint8_t>(eg2_global::q_bytes((int)c));
            gkv = gattn_bo_maker.create_bo_buffer<uint8_t>(eg2_global::kv_bytes((int)c));
            go = gattn_bo_maker.create_bo_buffer<bf16>(c * NH * DH_G);
        }
        X.assign(c * D, 0.0f);
        H.assign(c * NH * DH_G, 0);
    }

    // ---- weights ----
    /// a matmul weight: the package's bfp16 rows (src(r): the [Din / 8][9] blocks of row r) into a new w16 BO
    template <typename S>
    void retile(buffer<uint8_t>& dst, uint32_t Din, uint32_t Dout, S&& src) {
        dst = bo_maker.create_bo_buffer<uint8_t>(eg2_acc16::w16_bytes(Din, Dout));
        eg2_acc16::retile_w16(dst.data(), src, Din, Dout);
        dst.sync_to_device();
    }

    void load_weights(Q4NX& q4nx) {
        check_tensor(q4nx, "model.embed_tokens.weight", "BF16", (size_t)cfg_get<uint32_t>(config.sub("text_config"), "vocab_size", 0) * D * 2);
        q4nx.load_weights(emb, "model.embed_tokens.weight");
        final_norm = load_f32(q4nx, "model.norm.weight", D);
        ple_norm = load_f32(q4nx, "model.ple.per_layer_projection_norm.weight", DP);
        auto rows_of = [](const buffer<uint8_t>& b, uint32_t Din) {
            return [&b, Din](uint32_t r) { return b.data() + (size_t)r * (Din / 8) * 9; };
        };
        {
            buffer<uint8_t> w;
            load_bfp16(q4nx, w, "model.ple.per_layer_model_projection.weight", (size_t)L * DP, D);
            retile(w_ple, D, L * DP, rows_of(w, D));
            load_bfp16(q4nx, w, "model.embedding_projection.weight", OUT_DIM, D);
            w_out.resize((size_t)OUT_DIM * D);
            for (uint32_t r = 0; r < OUT_DIM; r++)
                for (uint32_t k = 0; k < D; k++)
                    w_out[(size_t)r * D + k] = eg2_acc16::block_value(w.data() + ((size_t)r * D + k) / 8 * 9, k % 8);
        }
        for (uint32_t l = 0; l < L; l++) {
            layer& Y = layers[l];
            const std::string p = "model.layers." + std::to_string(l) + ".";
            const uint32_t dh = Y.global ? DH_G : DH_S, nkv = Y.global ? NKV_G : NKV_S;
            const uint32_t DQ = NH * dh, DK = nkv * dh;
            Y.in_norm = load_f32(q4nx, p + "input_layernorm.weight", D);
            Y.post_attn_norm = load_f32(q4nx, p + "post_attention_layernorm.weight", D);
            Y.pre_ff_norm = load_f32(q4nx, p + "pre_feedforward_layernorm.weight", D);
            Y.post_ff_norm = load_f32(q4nx, p + "post_feedforward_layernorm.weight", D);
            Y.post_ple_norm = load_f32(q4nx, p + "ple_block.post_per_layer_input_norm.weight", D);
            Y.q_norm = load_f32(q4nx, p + "self_attn.q_norm.weight", dh);
            Y.k_norm = load_f32(q4nx, p + "self_attn.k_norm.weight", dh);
            Y.scalar = load_f32(q4nx, p + "layer_scalar", 1)[0];
            buffer<uint8_t> wq, wk, wv;
            load_bfp16(q4nx, wq, p + "self_attn.q_proj.weight", DQ, D);
            load_bfp16(q4nx, wk, p + "self_attn.k_proj.weight", DK, D);
            load_bfp16(q4nx, wv, p + "self_attn.v_proj.weight", DK, D);
            retile(Y.w_qkv, D, DQ + 2 * DK, [&](uint32_t r) {
                const buffer<uint8_t>& m = r < DQ ? wq : r < DQ + DK ? wk : wv;
                const uint32_t rr = r < DQ ? r : r < DQ + DK ? r - DQ : r - DQ - DK;
                return m.data() + (size_t)rr * (D / 8) * 9;
            });
            buffer<uint8_t> w;
            load_bfp16(q4nx, w, p + "self_attn.o_proj.weight", D, DQ);
            retile(Y.w_o, DQ, D, rows_of(w, DQ));
            buffer<uint8_t> wg, wu;
            load_bfp16(q4nx, wg, p + "mlp.gate_proj.weight", I, D);
            load_bfp16(q4nx, wu, p + "mlp.up_proj.weight", I, D);
            retile(Y.w_glu, D, 2 * I, [&](uint32_t r) {
                const auto [is_gate, ch] = eg2_acc16::glu_row(r);
                return (is_gate ? wg : wu).data() + (size_t)ch * (D / 8) * 9;
            });
            load_bfp16(q4nx, w, p + "mlp.down_proj.weight", D, I);
            retile(Y.w_down, I, D, rows_of(w, I));
            load_bfp16(q4nx, w, p + "ple_block.per_layer_input_gate.weight", DP, D);
            retile(Y.w_gate, D, DP, rows_of(w, D));
            load_bfp16(q4nx, w, p + "ple_block.per_layer_projection.weight", D, DP);
            retile(Y.w_proj, DP, D, rows_of(w, DP));
        }
        load_towers();
    }

    /// a tower's weight file from the config key (absolute, or relative to the package), "" when not named
    std::string tower_weight_path(const char* key) const {
        const std::string rel = config.get<std::string>(key, "");
        if (rel.empty()) return "";
        if (std::filesystem::path(rel).is_absolute() || std::filesystem::exists(rel)) return rel;
        return utils::path_join(config.model_path, rel);
    }

    void load_towers() {
        const std::string vp = tower_weight_path("vision_model_weight"), ap = tower_weight_path("audio_model_weight");
        if (vp.empty() && ap.empty()) return;
        tower_cfg = eg2_tower::eg2_tower_cfg::from(config);
        if (!vp.empty()) {
            if (!std::filesystem::exists(vp)) throw std::runtime_error("embedding_gemma2: missing vision weights " + vp);
            {
                eg2_array_lock array(true);   // its hardware contexts (see the constructor)
                vision = std::make_unique<eg2_tower::EG2_VisionTower>(config, npu, tower_cfg, xclbin_dir, mm_mgr, &ll);
            }
            SafeTensors st(vp);
            vision->init_weights(st);
        }
        if (!ap.empty()) {
            if (!std::filesystem::exists(ap)) throw std::runtime_error("embedding_gemma2: missing audio weights " + ap);
            {
                eg2_array_lock array(true);
                audio = std::make_unique<eg2_tower::EG2_AudioTower>(config, npu, tower_cfg, xclbin_dir, mm_mgr);
            }
            SafeTensors st(ap);
            audio->init_weights(st);
        }
    }

    std::vector<float> encode_images(const eg2_image_payload_t& p) {
        if (!vision) throw std::runtime_error("embedding_gemma2: the package has no vision tower");
        if (p.num_images == 0) return {};
        if (p.pixel_values.size() != p.num_images || p.valid_patch_size_per_image.size() != p.num_images ||
            p.image_grid_pairs_per_image.size() != p.num_images || p.num_soft_tokens_per_image.size() != p.num_images ||
            p.image_patch__element_per_patch.size() != p.num_images)
            throw std::runtime_error("embedding_gemma2: image payload sizes");
        size_t rows = 0;
        for (unsigned int n : p.num_soft_tokens_per_image) rows += n;
        eg2_array_lock array(ll.ready || vision->attn_guest());   // the attention's windows (eg2_launch.hpp)
        pin_threads pin(host_threads());
        ll.begin_pass();
        const std::vector<bf16> y = vision->encode(p);   // the images' soft tokens back to back, then padding
        if (y.size() < rows * D) throw std::runtime_error("embedding_gemma2: vision tower output size");
        std::vector<float> out(rows * D);
        for (size_t i = 0; i < out.size(); i++) out[i] = (float)y[i];
        return out;
    }

    std::vector<float> encode_audios(const eg2_audio_payload_t& p) {
        if (!audio) throw std::runtime_error("embedding_gemma2: the package has no audio tower");
        if (p.num_audios == 0) return {};
        if (p.mel_spectrograms.size() != p.num_audios || p.mel_spectrogram_frames_per_audio.size() != p.num_audios ||
            p.mel_spectrogram_bins_per_audio.size() != p.num_audios || p.num_soft_tokens_per_audio.size() != p.num_audios)
            throw std::runtime_error("embedding_gemma2: audio payload sizes");
        eg2_array_lock array(ll.ready);   // no switches here, but the lock keeps other processes' context churn out
        pin_threads pin(host_threads());
        const std::vector<bf16> y = audio->encode(p);
        size_t rows = 0;
        for (unsigned int n : p.num_soft_tokens_per_audio) rows += n;
        std::vector<float> out(rows * D, 0.0f);
        float* o = out.data();
        for (unsigned int i = 0; i < p.num_audios; i++) {
            // the clip's frames after the two stride-2 convolutions; the frontend's soft-token count is the same
            const int have = audio->last_seq_len_per_audio.at(i), want = (int)p.num_soft_tokens_per_audio[i];
            if (have != want)
                std::fprintf(stderr, "embedding_gemma2: audio %u: %d tower frames for %d soft tokens\n", i, have, want);
            const int n = std::min(have, want);
            const size_t src = (size_t)audio->last_start_per_audio.at(i) * D;
            for (size_t k = 0; k < (size_t)n * D; k++) o[k] = (float)y.at(src + k);
            o += (size_t)want * D;
        }
        return out;
    }

    // ---- NPU calls ----
    npu_app& mm_app(int kind, uint32_t rows, uint32_t arg = 0) {
        const int key = kind * 64 + (int)arg;
        auto it = mm_apps.find({key, rows});
        if (it != mm_apps.end()) return it->second;
        npu_app& a = mm_apps.emplace(std::make_pair(key, rows), mm_mgr->create_app()).first->second;
        switch (kind) {
            // per-layer inputs, columns PLE_CALL (arg % 32) ..: y as bfp16 x (act 6) into half arg / 32 of y_wide
            case MM_PLE_MODEL: eg2_acc16::gen_mm(a.seq(), rows, D, PLE_CALL, eg2_acc16::w16_col_offset(D, PLE_CALL * (arg % 32)),
                                                 arg / 32 * eg2_acc16::x_bytes(rows, PLE_CALL) / 2, 6); break;
            // attention, rows = Rp: global, query rows chunk `arg`; sliding, query block group `arg`
            case MM_AS_G: case MM_AO_G: {
                const uint32_t C = g_chunk(rows), c0 = C * arg, len = std::min(C, NH * rows - c0);
                if (kind == MM_AS_G) eg2_acc16::gen_mm(a.seq(), len, DH_G, rows, 0, 0, 0, eg2_acc16::x_bytes(c0, DH_G));
                else eg2_acc16::gen_mm(a.seq(), DH_G, rows, len, 0, c0, 0, 0, NH * rows);
                break;
            }
            case MM_AS_S: case MM_AO_S: {
                const uint32_t nb = rows / QB_ROWS, b0 = SLB * arg, b1 = std::min(nb, b0 + SLB);
                uint32_t round = 0;
                if (kind == MM_AS_S) {
                    eg2_acc16::mm_begin(a.seq(), DH_S, 0);
                    for (uint32_t b = b0; b < b1; b++)
                        for (uint32_t g = 0; g < NKV_S; g++)
                            eg2_acc16::mm_body(a.seq(), round, 2 * QB_ROWS, DH_S, KWIN,
                                               g * eg2_acc16::w16_bytes(DH_S, rows + 2 * WINDOW) + eg2_acc16::w16_col_offset(DH_S, QB_ROWS * b),
                                               (size_t)((b - b0) * NKV_S + g) * 2 * QB_ROWS * KWIN, 0,
                                               eg2_acc16::x_bytes((size_t)(g * nb + b) * 2 * QB_ROWS, DH_S));
                } else {
                    eg2_acc16::mm_begin(a.seq(), KWIN, 0);
                    for (uint32_t b = b0; b < b1; b++)
                        eg2_acc16::mm_body(a.seq(), round, NKV_S * DH_S, KWIN, NH * QB_ROWS,
                                           (b - b0) * eg2_acc16::w16_bytes(KWIN, NH * QB_ROWS), (size_t)(b - b0) * NKV_S * DH_S * NH * QB_ROWS, 0,
                                           (size_t)QB_ROWS * b / 8 * eg2_acc16::TILE_BYTES, 0, rows + 2 * WINDOW);
                }
                eg2_acc16::mm_end(a.seq());
                break;
            }
        }
        return a;
    }

    /// a layer's linear over rows r0 .. r0 + rows of the pass (a pipeline chunk), at the chunk's offsets in the
    /// pass's buffers (x, y and GEGLU channels are row-major in 512-row rounds, so a chunk is a contiguous part)
    npu_app& chunk_app(int kind, uint32_t r0, uint32_t rows) {
        using namespace eg2_acc16;
        const auto key = std::make_tuple(kind, r0, rows);
        auto it = chunk_apps.find(key);
        if (it != chunk_apps.end()) return it->second;
        npu_app& a = chunk_apps.emplace(key, mm_mgr->create_app()).first->second;
        const uint32_t WS = NH * DH_S + 2 * NKV_S * DH_S, WG = NH * DH_G + 2 * NKV_G * DH_G;
        switch (kind) {
            // y as bfp16 x (act 6) at byte x_bytes(r0, Dout): y_offset counts bf16
            case MM_QKV_S:    gen_mm(a.seq(), rows, D, WS, 0, x_bytes(r0, WS) / 2, 6, x_bytes(r0, D)); break;
            case MM_QKV_G:    gen_mm(a.seq(), rows, D, WG, 0, x_bytes(r0, WG) / 2, 6, x_bytes(r0, D)); break;
            case MM_O_S:      gen_mm(a.seq(), rows, NH * DH_S, D, 0, x_bytes(r0, D) / 2, 6, x_bytes(r0, NH * DH_S)); break;
            case MM_O_G:      gen_mm(a.seq(), rows, NH * DH_G, D, 0, x_bytes(r0, D) / 2, 6, x_bytes(r0, NH * DH_G)); break;
            case MM_MLP: {
                // the GEGLU into the hidden channels (arg 3), then the down projection (weights arg 4) reading them
                uint32_t round = 0;
                mm_begin(a.seq(), D, 5);
                mm_body(a.seq(), round, rows, D, 2 * I, 0, x_bytes(r0, I) / 2, 5, x_bytes(r0, D), 0, 0, {3, 1, 2});
                mm_next(a.seq(), round, I, 6);
                mm_body(a.seq(), round, rows, I, D, 0, x_bytes(r0, D) / 2, 6, x_bytes(r0, I), 0, 0, {0, 3, 4});
                mm_end(a.seq());
                break;
            }
            case MM_PLE_GATE: gen_mm(a.seq(), rows, D, DP, 0, (size_t)r0 * DP, 2, x_bytes(r0, D)); break;
            case MM_PLE_PROJ: gen_mm(a.seq(), rows, DP, D, 0, x_bytes(r0, D) / 2, 6, x_bytes(r0, DP)); break;
            default: throw std::logic_error("embedding_gemma2: not a chunked linear");
        }
        return a;
    }

    template <typename Y, typename X, typename W>
    void mm_run(npu_app& a, Y&& y, X&& x, W&& w) {
        auto run = a.create_run(y, x, w);
        run.start();
        flm::npu::wait_for_completion(run, "embedding_gemma2 matmul");
    }

    /// x of Din for rows r0 .. r1 into dst: the real rows r0 .. re of src (default H, pitch Din), re .. r1 as zeros
    void pack(buffer<uint8_t>& dst, uint32_t r0, uint32_t re, uint32_t r1, uint32_t Din, int nt, const uint16_t* src = nullptr) {
        if (!src) src = H.data();
        #pragma omp parallel num_threads(nt)
        {
            std::vector<uint16_t> t;
            #pragma omp for schedule(guided)
            for (int g = (int)r0 / 8; g < (int)r1 / 8; g++) {
                const uint16_t* s = src + (size_t)8 * g * Din;
                if (8 * (uint32_t)g + 8 > re) {   // the group with the last real rows, or a padding one
                    t.assign((size_t)8 * Din, 0);
                    if (8 * (uint32_t)g < re) std::copy(s, s + (size_t)(re - 8 * g) * Din, t.begin());
                    s = t.data();
                }
                eg2_acc16::pack_group(dst.data() + eg2_acc16::x_bytes(8 * g, Din), s, Din, Din);
            }
        }
        dst.sync_range_to_device_exact(eg2_acc16::x_bytes(r0, Din), eg2_acc16::x_bytes(r1 - r0, Din));
    }

    /// sliding layer, fused attention: aq / akv (rows 0 .. padded(n), zero from n, written by the caller) -> xo, the o
    /// projection's x (rows from n hold the attention of the zero q rows: the o projection's rows past n are unused)
    void swa_attention(uint32_t n) {
        const uint32_t Lp = (uint32_t)eg2_swa::padded((int)n);
        buffer<uint8_t>& o = swa_mgr == mm_mgr ? xo : ao;
        aq.sync_range_to_device_exact(0, eg2_swa::q_bytes((int)Lp));
        akv.sync_range_to_device_exact(0, eg2_swa::kv_bytes((int)Lp));
        T.tick("att_pack");
        auto it = swa_apps.find(n);
        if (it == swa_apps.end()) {
            if (swa_apps.size() >= 32) swa_apps.clear();
            it = swa_apps.emplace(n, swa_mgr->create_app()).first;
            eg2_swa::gen_seq(it->second.seq(), (int)n, (int)Lp, WINDOW);
        }
#if !defined(FLM_USE_HRX)
        if (ll.ready) {   // cold_mm, mm_then_attn, the attention, attn_then_mm: one submission
            std::vector<eg2_launch::hop> hops(1);
            hops[0].to = "mm_then_attn";
            hops[0].runs.push_back(it->second.create_run(o, aq, akv));
            ll.window(mm_mgr, hops, "attn_then_mm");
        } else
#endif
        {
            auto run = it->second.create_run(o, aq, akv);
            run.start();
            flm::npu::wait_for_completion(run, "embedding_gemma2 sliding attention");
        }
        if (swa_mgr != mm_mgr) {   // its own context: through the host
            const size_t b = eg2_acc16::x_bytes(Lp, NH * DH_S);
            ao.sync_range_from_device_exact(0, b);
            std::memcpy(xo.data(), ao.data(), b);
            xo.sync_range_to_device_exact(0, b);
        }
        T.tick("att_swa");
    }

    /// global layer, fused attention: gq / gkv (rows 0 .. padded(n), zero from n, written by the caller) -> go
    void global_attention(uint32_t n) {
        const int Lp = eg2_global::padded((int)n);
        gq.sync_range_to_device_exact(0, eg2_global::q_bytes(Lp));
        gkv.sync_range_to_device_exact(0, eg2_global::kv_bytes(Lp));
        T.tick("att_pack");
        auto it = gattn_apps.find(n);
        if (it == gattn_apps.end()) {
            if (gattn_apps.size() >= 32) gattn_apps.clear();
            it = gattn_apps.emplace(n, gattn_mgr->create_app()).first;
            eg2_global::gen_seq(it->second.seq(), (int)n, Lp);
        }
#if !defined(FLM_USE_HRX)
        if (gattn_mgr == mm_mgr) {   // cold_mm, mm_then_gattn, the attention, gattn_then_mm: one submission
            std::vector<eg2_launch::hop> hops(1);
            hops[0].to = "mm_then_gattn";
            hops[0].runs.push_back(it->second.create_run(go, gq, gkv));
            ll.window(mm_mgr, hops, "gattn_then_mm");
        } else
#endif
        {
            auto run = it->second.create_run(go, gq, gkv);
            run.start();
            flm::npu::wait_for_completion(run, "embedding_gemma2 global attention");
        }
        go.sync_range_from_device_exact(0, (size_t)n * NH * DH_G * 2);
        T.tick("att_global");
    }

    /// H = bf16(w * norm(X)) (w nullptr: X as it is) of the real rows r0 .. re, then the x of Din 512 of rows
    /// r0 .. r1 into xp
    void norm_pack(uint32_t r0, uint32_t re, uint32_t r1, const std::vector<float>* w, int nt) {
        #pragma omp parallel for num_threads(nt) schedule(guided)
        for (int r = (int)r0; r < (int)re; r++) {
            uint16_t* h = &H[(size_t)r * D];
            const float* x = &X[(size_t)r * D];
            if (w) norm_f32_to_bf(h, x, w->data(), D, eps);
            else for (uint32_t i = 0; i < D; i += 16) st_bf(h + i, _mm512_loadu_ps(x + i));
        }
        pack(xp, r0, re, r1, D, nt);
    }

    /// one pass per 8-row group, X and the x tiles staying in cache: for the real rows r0 .. re, X += w_add norm(y)
    /// (y nullptr: none; y the bfp16 x of D act 6 writes) times `scale`, then, unless only_x, the x of Din 512 of
    /// bf16(w norm(X)) (w nullptr: X as it is) into xp; rows re .. r1 zero
    void fused_pack(uint32_t r0, uint32_t re, uint32_t r1, const uint8_t* y, const float* w_add, float scale,
                    const float* w, int nt, bool only_x = false) {
        #pragma omp parallel num_threads(nt)
        {
            alignas(64) uint16_t t[8 * D], yt[8 * D];
            const __m512 s = _mm512_set1_ps(scale);
            #pragma omp for schedule(guided)
            for (int g = (int)r0 / 8; g < (int)r1 / 8; g++) {
                if (y && 8 * (uint32_t)g < re) eg2_acc16::unpack_group(yt, D, y + eg2_acc16::x_bytes(8 * (size_t)g, D), D);
                for (uint32_t j = 0; j < 8; j++) {
                    const uint32_t r = 8 * (uint32_t)g + j;
                    uint16_t* h = t + j * D;
                    if (r >= re) { std::memset(h, 0, D * 2); continue; }
                    float* x = &X[(size_t)r * D];
                    if (y) add_norm_bf(x, yt + j * D, w_add, D, eps);
                    if (scale != 1.0f)
                        for (uint32_t i = 0; i < D; i += 16) _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), s));
                    if (only_x) continue;
                    if (w) norm_f32_to_bf(h, x, w, D, eps);
                    else for (uint32_t i = 0; i < D; i += 16) st_bf(h + i, _mm512_loadu_ps(x + i));
                }
                if (!only_x) eg2_acc16::pack_group(xp.data() + eg2_acc16::x_bytes(8 * (size_t)g, D), t, D, D);
            }
        }
        if (!only_x) xp.sync_range_to_device_exact(eg2_acc16::x_bytes(r0, D), eg2_acc16::x_bytes(r1 - r0, D));
    }

    /// the act 6 y of rows r0 .. re (whole 8-row groups) of Dout channels from the device
    static void sync_y(buffer<bf16>& y, uint32_t r0, uint32_t re, uint32_t Dout) {
        y.sync_range_from_device_exact(eg2_acc16::x_bytes(r0, Dout), eg2_acc16::x_bytes((re + 7) / 8 * 8 - r0, Dout));
    }

    /// the per-layer input product of layer l, gate (bf16 [row][DP]) x P, packed per 8-row group as the x of DP into
    /// xp; rows re .. r1 zero
    void ple_pack(uint32_t l, uint32_t n, uint32_t r0, uint32_t re, uint32_t r1, const uint16_t* gate, int nt) {
        #pragma omp parallel num_threads(nt)
        {
            alignas(64) uint16_t t[8 * DP];
            #pragma omp for schedule(guided)
            for (int g = (int)r0 / 8; g < (int)r1 / 8; g++) {
                for (uint32_t j = 0; j < 8; j++) {
                    const uint32_t r = 8 * (uint32_t)g + j;
                    uint16_t* h = t + j * DP;
                    if (r >= re) { std::memset(h, 0, DP * 2); continue; }
                    const uint16_t* a = gate + (size_t)r * DP;
                    const uint16_t* p = &P[((size_t)l * n + r) * DP];
                    for (uint32_t i = 0; i < DP; i += 16) st_bf(h + i, _mm512_mul_ps(ld_bf(a + i), ld_bf(p + i)));
                }
                eg2_acc16::pack_group(xp.data() + eg2_acc16::x_bytes(8 * (size_t)g, DP), t, DP, DP);
            }
        }
        xp.sync_range_to_device_exact(eg2_acc16::x_bytes(r0, DP), eg2_acc16::x_bytes(r1 - r0, DP));
    }

    /// the attention of one layer on the NPU: Q / K / V (fp32, after norm + RoPE) -> H [n][NH dh] bf16
    void npu_attention(bool global, uint32_t n, uint32_t Rp, int nt) {
        using namespace eg2_acc16;
        const uint32_t dh = global ? DH_G : DH_S, nkv = global ? NKV_G : NKV_S, DQ = NH * dh, DK = nkv * dh;
        const uint32_t nb = Rp / QB_ROWS, qrows = NH * Rp;
        // Q as x: global row h Rp + i; sliding row ((g nb + b) 2 + hh) 512 + q for query 512 b + q, head 2 g + hh
        QB.resize((size_t)qrows * dh);
        #pragma omp parallel for num_threads(nt) schedule(guided)
        for (int r = 0; r < (int)qrows; r++) {
            uint32_t h, i;
            if (global) {
                h = r / Rp;
                i = r % Rp;
            } else {
                const uint32_t q = r % QB_ROWS, hh = r / QB_ROWS % 2, b = r / (2 * QB_ROWS) % nb, g = r / (2 * QB_ROWS * nb);
                h = 2 * g + hh;
                i = QB_ROWS * b + q;
            }
            uint16_t* d = &QB[(size_t)r * dh];
            if (i >= n) { std::fill(d, d + dh, (uint16_t)0); continue; }
            const float* src = &Q[(size_t)i * DQ + h * dh];
            for (uint32_t k = 0; k < dh; k += 16) st_bf(d + k, _mm512_loadu_ps(src + k));
        }
        #pragma omp parallel for num_threads(nt) schedule(guided)
        for (int g8 = 0; g8 < (int)qrows / 8; g8++) pack_group(xq.data() + x_bytes((size_t)8 * g8, dh), &QB[(size_t)8 * g8 * dh], dh, dh);
        xq.sync_range_to_device_exact(0, x_bytes(qrows, dh));
        T.tick("att_pack_q");
        // K as the weight (row = key; sliding: per kv head, key j at row j + 512, zero rows around), V^T as x (row
        // g dh + d, k = key at the same shift)
        const uint32_t kcols = global ? Rp : Rp + 2 * WINDOW, shift = global ? 0 : WINDOW;
        const size_t kbytes = w16_bytes(dh, kcols);
        #pragma omp parallel num_threads(nt)
        {
            std::vector<uint16_t> t(dh);
            #pragma omp for schedule(guided)
            for (int gc = 0; gc < (int)(nkv * kcols); gc++) {
                const uint32_t g = gc / kcols, c = gc % kcols;
                const int64_t j = (int64_t)c - shift;
                if (j >= 0 && j < n) {
                    const float* src = &K[(size_t)j * DK + g * dh];
                    for (uint32_t k = 0; k < dh; k += 16) st_bf(&t[k], _mm512_loadu_ps(src + k));
                } else {
                    std::fill(t.begin(), t.end(), (uint16_t)0);
                }
                pack_w16_row(wk.data() + g * kbytes, dh, c, t.data());
            }
        }
        for (uint32_t g = 0; g < nkv; g++) zero_w16_bias(wk.data() + g * kbytes, dh, kcols);
        wk.sync_range_to_device_exact(0, nkv * kbytes);
        T.tick("att_pack_k");
        VT.resize((size_t)nkv * dh * kcols);
        #pragma omp parallel for num_threads(nt) schedule(guided)
        for (int row = 0; row < (int)(nkv * dh); row++) {
            uint16_t* t = &VT[(size_t)row * kcols];
            std::fill(t, t + shift, (uint16_t)0);
            std::fill(t + shift + n, t + kcols, (uint16_t)0);
        }
        transpose(&VT[shift], kcols, V.data(), DK, (int)n, (int)DK, f2bf, nt);
        #pragma omp parallel for num_threads(nt) schedule(guided)
        for (int g8 = 0; g8 < (int)(nkv * dh / 8); g8++)
            pack_group(xv.data() + x_bytes((size_t)8 * g8, kcols), &VT[(size_t)8 * g8 * kcols], kcols, kcols);
        xv.sync_range_to_device_exact(0, x_bytes(nkv * dh, kcols));
        T.tick("att_pack");

        if (global) {
            const uint32_t C = g_chunk(Rp);
            for (uint32_t ci = 0, c0 = 0; c0 < qrows; ci++, c0 += C) {
                const uint32_t len = std::min(C, qrows - c0);
                mm_run(mm_app(MM_AS_G, Rp, ci), ys, xq, wk);
                ys.sync_range_from_device_exact(0, (size_t)len * Rp * 2);
                T.tick("att_s");
                #pragma omp parallel num_threads(nt)
                {
                    std::vector<float> f(Rp);
                    std::vector<uint16_t> pr(Rp);
                    #pragma omp for schedule(guided)
                    for (int r = 0; r < (int)len; r++) {
                        if ((c0 + r) % Rp >= n) std::fill(pr.begin(), pr.end(), (uint16_t)0);
                        else softmax_row(pr.data(), u16p(ys.data()) + (size_t)r * Rp, 0, (int)n, (int)Rp, f.data());
                        pack_w16_row(wp.data(), Rp, r, pr.data());
                    }
                }
                zero_w16_bias(wp.data(), Rp, len);
                wp.sync_range_to_device_exact(0, w16_bytes(Rp, len));
                T.tick("att_softmax");
                mm_run(mm_app(MM_AO_G, Rp, ci), yo, xv, wp);
                T.tick("att_o");
            }
            yo.sync_range_from_device_exact(0, (size_t)DH_G * qrows * 2);
            // O^T [d][h Rp + i] -> H [i][h 512 + d]
            auto same = [](uint16_t v) { return v; };
            for (uint32_t h = 0; h < NH; h++)
                transpose(&H[h * DH_G], DQ, u16p(yo.data()) + h * Rp, qrows, (int)DH_G, (int)n, same, nt);
            T.tick("att_unpack");
            return;
        }
        const size_t pbytes = w16_bytes(KWIN, NH * QB_ROWS), ob = (size_t)NKV_S * DH_S * NH * QB_ROWS;
        for (uint32_t gi = 0, b0 = 0; b0 < nb; gi++, b0 += SLB) {
            const uint32_t b1 = std::min(nb, b0 + SLB);
            mm_run(mm_app(MM_AS_S, Rp, gi), ys, xq, wk);
            ys.sync_range_from_device_exact(0, (size_t)(b1 - b0) * NKV_S * 2 * QB_ROWS * KWIN * 2);
            T.tick("att_s");
            // S rows ((b - b0) 2 + g) 1024 + hh 512 + q over window keys c (key 512 b - 512 + c, valid c in [q, q + 1024])
            #pragma omp parallel num_threads(nt)
            {
                std::vector<float> f(KWIN);
                std::vector<uint16_t> pr(KWIN);
                #pragma omp for schedule(guided)
                for (int t = 0; t < (int)((b1 - b0) * NH * QB_ROWS); t++) {
                    const uint32_t bl = t / (NH * QB_ROWS), rr = t % (NH * QB_ROWS), q = rr % QB_ROWS;
                    const int64_t base = (int64_t)QB_ROWS * (b0 + bl) - WINDOW;   // key of window column 0
                    if (QB_ROWS * (b0 + bl) + q >= n) {
                        std::fill(pr.begin(), pr.end(), (uint16_t)0);
                    } else {
                        const int lo = (int)std::max<int64_t>(q, -base), hi = (int)std::min<int64_t>(q + 2 * WINDOW + 1, (int64_t)n - base);
                        softmax_row(pr.data(), u16p(ys.data()) + ((size_t)bl * NH * QB_ROWS + rr) * KWIN, lo, hi, KWIN, f.data());
                    }
                    pack_w16_row(wp.data() + bl * pbytes, KWIN, rr, pr.data());   // rr = (2 g + hh) 512 + q: head-major
                }
            }
            for (uint32_t bl = 0; bl < b1 - b0; bl++) zero_w16_bias(wp.data() + bl * pbytes, KWIN, NH * QB_ROWS);
            wp.sync_range_to_device_exact(0, (b1 - b0) * pbytes);
            T.tick("att_softmax");
            mm_run(mm_app(MM_AO_S, Rp, gi), yo, xv, wp);
            yo.sync_range_from_device_exact(0, (b1 - b0) * ob * 2);
            T.tick("att_o");
            // per block O^T [g 256 + d][h 512 + q] (kv head g = h / 2 the useful one) -> H [512 b + q][h 256 + d]
            auto same = [](uint16_t v) { return v; };
            for (uint32_t bl = 0; bl < b1 - b0 && QB_ROWS * (b0 + bl) < n; bl++) {
                const uint32_t i0 = QB_ROWS * (b0 + bl), cnt = std::min(QB_ROWS, n - i0);
                for (uint32_t h = 0; h < NH; h++)
                    transpose(&H[(size_t)i0 * DQ + h * DH_S], DQ, u16p(yo.data()) + bl * ob + (size_t)(h / 2) * DH_S * NH * QB_ROWS + h * QB_ROWS,
                              NH * QB_ROWS, (int)DH_S, (int)cnt, same, nt);
            }
            T.tick("att_unpack");
        }
    }

    std::vector<float> run(const std::vector<int>& ids, const std::vector<eg2_embed_span>& spans,
                           std::vector<std::vector<float>>* hidden) {
        const int n = (int)ids.size();
        if (n < 1 || n > MAX_TOKENS) throw std::invalid_argument("embedding_gemma2: input length out of range");
        const uint32_t vocab = (uint32_t)(emb.size() / D);
        for (int id : ids)
            if (id < 0 || (uint32_t)id >= vocab) throw std::invalid_argument("embedding_gemma2: token id out of range");
        for (const eg2_embed_span& e : spans)
            if (!e.data || e.pos < 0 || e.rows < 0 || e.pos + e.rows > n)
                throw std::invalid_argument("embedding_gemma2: embedding rows out of range");
        // warm switches need the array to themselves from the first layer to the last (eg2_launch.hpp)
        eg2_array_lock array(ll.ready);
        pin_threads pin(host_threads());
        ll.begin_pass();
        T.start();
        const uint32_t Rp = ((uint32_t)n + 511) / 512 * 512;
        grow(Rp);
        rope_s.ensure(n);
        rope_g.ensure(n);
        const int nt = host_threads();
        if (hidden) hidden->clear();
        auto keep = [&]() {
            if (hidden) hidden->emplace_back(X.begin(), X.begin() + (size_t)n * D);
        };

        // embeddings: the token's row times sqrt(512), or a media row
        std::vector<const float*> media((size_t)n, nullptr);
        for (const eg2_embed_span& e : spans)
            for (int p = 0; p < e.rows; p++) media[e.pos + p] = e.data + (size_t)p * D;
        const float scale = std::sqrt((float)D);
        #pragma omp parallel for num_threads(nt) schedule(guided)
        for (int r = 0; r < n; r++) {
            float* x = &X[(size_t)r * D];
            if (media[r]) { std::memcpy(x, media[r], D * sizeof(float)); continue; }
            const uint16_t* e = u16p(emb.data()) + (size_t)ids[r] * D;
            for (uint32_t i = 0; i < D; i++) x[i] = bf2f(e[i]) * scale;
        }
        keep();
        T.tick("embed");

        // per-layer inputs: norm(reshape(x W_ple^T / sqrt(512), [L][512])); call c writes its y into half c % 2 of
        // y_wide, so the host normalises call c while the NPU runs call c + 1
        norm_pack(0, (uint32_t)n, Rp, nullptr, nt);
        P.resize((size_t)n * L * DP);
        const float ple_scale = 1.0f / std::sqrt((float)D);
        const uint32_t ple_calls = L * DP / PLE_CALL, per = PLE_CALL / DP;
        const size_t ple_half = eg2_acc16::x_bytes(Rp, PLE_CALL);
        auto ple_run = [&](uint32_t c) {
            npu_run r = mm_app(MM_PLE_MODEL, Rp, c + 32 * (c % 2)).create_run(y_wide, xp, w_ple);
            r.start();
            return r;
        };
        npu_run ple = ple_run(0);
        for (uint32_t c = 0; c < ple_calls; c++) {
            flm::npu::wait_for_completion(ple, "embedding_gemma2 matmul");
            if (c + 1 < ple_calls) ple = ple_run(c + 1);
            y_wide.sync_range_from_device_exact(c % 2 * ple_half, eg2_acc16::x_bytes((size_t)(n + 7) / 8 * 8, PLE_CALL));
            const uint8_t* y = u8p(y_wide.data()) + c % 2 * ple_half;
            #pragma omp parallel num_threads(nt)
            {
                std::vector<uint16_t> yt((size_t)8 * PLE_CALL);
                #pragma omp for schedule(guided)
                for (int g = 0; g < (n + 7) / 8; g++) {
                    eg2_acc16::unpack_group(yt.data(), PLE_CALL, y + eg2_acc16::x_bytes((size_t)8 * g, PLE_CALL), PLE_CALL);
                    for (int r = 8 * g; r < std::min(8 * g + 8, n); r++)
                        for (uint32_t j = 0; j < per; j++)
                            norm_bf_to_bf(&P[((size_t)(c * per + j) * n + r) * DP], &yt[(size_t)(r - 8 * g) * PLE_CALL + j * DP],
                                          ple_scale, ple_norm.data(), DP, eps);
                }
            }
        }
        T.tick("ple_model");

        // the layers as a host / NPU pipeline over row chunks: the NPU runs one chunk's matmul while the host works
        // on the rows of another; the attention, over every row, is a layer's one barrier
        const uint32_t R = chunk_rows ? std::min(Rp, chunk_rows) : Rp;
        std::vector<std::pair<uint32_t, uint32_t>> chunks;   // (first row, rows)
        for (uint32_t r0 = 0; r0 < Rp; r0 += R) chunks.emplace_back(r0, std::min(R, Rp - r0));
        std::vector<std::vector<npu_run>> busy(chunks.size());
        auto launch = [&](size_t c, int kind, auto&... args) {
            busy[c].push_back(chunk_app(kind, chunks[c].first, chunks[c].second).create_run(args...));
            busy[c].back().start();
        };
        // per chunk: its matmuls done, then host(first row, end of the real rows, end of the rows), then npu(chunk)
        // queues its next ones
        auto stage = [&](auto&& host, auto&& npu) {
            for (size_t c = 0; c < chunks.size(); c++) {
                for (npu_run& r : busy[c]) flm::npu::wait_for_completion(r, "embedding_gemma2 matmul");
                busy[c].clear();
                const uint32_t r0 = chunks[c].first, r1 = r0 + chunks[c].second;
                host(r0, std::min(r1, (uint32_t)n), r1);
                npu(c);
            }
        };

        for (uint32_t l = 0; l <= L; l++) {
            // the tail of layer l - 1 (its per-layer input added, times the layer scalar), the head of layer l (the
            // input norm, then q / k / v)
            layer* Y = l < L ? &layers[l] : nullptr;
            const layer* Z = l > 0 ? &layers[l - 1] : nullptr;
            stage([&](uint32_t r0, uint32_t re, uint32_t r1) {
                if (Z) {
                    sync_y(y_d, r0, re, D);
                    fused_pack(r0, re, r1, u8p(y_d.data()), Z->post_ple_norm.data(), Z->scalar, Y ? Y->in_norm.data() : nullptr, nt, !Y);
                } else {
                    fused_pack(r0, re, r1, nullptr, nullptr, 1.0f, Y->in_norm.data(), nt);
                }
            }, [&](size_t c) { if (Y) launch(c, Y->global ? MM_QKV_G : MM_QKV_S, y_wide, xp, Y->w_qkv); });
            if (Z) keep();
            if (!Y) break;
            T.tick("qkv");

            // attention
            const uint32_t dh = Y->global ? DH_G : DH_S, nkv = Y->global ? NKV_G : NKV_S;
            const uint32_t DQ = NH * dh, DK = nkv * dh, W = DQ + 2 * DK;
            const rope_table& rt = Y->global ? rope_g : rope_s;
            const bool swa = !Y->global && swa_mgr && !host_attn;
            const bool gl = Y->global && gattn_mgr && !host_attn;
            const int Lp = gl ? eg2_global::padded(n) : eg2_swa::padded(n);
            if (!swa && !gl) {
                Q.resize((size_t)n * DQ);
                K.resize((size_t)n * DK);
                V.resize((size_t)n * DK);
            }
            stage([&, nt](uint32_t r0, uint32_t re, uint32_t r1) {
                sync_y(y_wide, r0, re, W);
                const uint8_t* yq = u8p(y_wide.data());
                if (swa) {
                    // bfp16 tiles straight into the fused attention's q / kv, 8 rows (a V^T block) a task; rows n .. Lp zero
                    uint8_t* qb = aq.data();
                    uint8_t* kvb = akv.data();
                    #pragma omp parallel num_threads(nt)
                    {
                        std::vector<float> f(dh), v((size_t)8 * DK);
                        std::vector<uint16_t> yt((size_t)8 * W);
                        #pragma omp for schedule(guided)
                        for (int g = (int)r0 / 8; g < (int)std::min<uint32_t>(r1, (uint32_t)Lp) / 8; g++) {
                            if (g * 8 < n) eg2_acc16::unpack_group(yt.data(), W, yq + eg2_acc16::x_bytes((size_t)8 * g, W), W);
                            for (int j = 0; j < 8; j++) {
                                const int r = g * 8 + j;
                                if (r >= n) {
                                    for (uint32_t h = 0; h < NH; h++) eg2_swa::encode_q(eg2_swa::q_head(qb, Lp, h), r, nullptr);
                                    for (uint32_t h = 0; h < nkv; h++) eg2_swa::encode_k(eg2_swa::kv_head(kvb, Lp, h), r, nullptr);
                                    continue;
                                }
                                const uint16_t* y = &yt[(size_t)j * W];
                                const float* cs = &rt.cs[(size_t)r * dh / 2];
                                const float* sn = &rt.sn[(size_t)r * dh / 2];
                                for (uint32_t h = 0; h < NH; h++) {
                                    norm_rope_head(f.data(), y + h * dh, Y->q_norm.data(), cs, sn, (int)dh, eps);
                                    eg2_swa::encode_q(eg2_swa::q_head(qb, Lp, h), r, f.data());
                                }
                                for (uint32_t h = 0; h < nkv; h++) {
                                    norm_rope_head(f.data(), y + DQ + h * dh, Y->k_norm.data(), cs, sn, (int)dh, eps);
                                    eg2_swa::encode_k(eg2_swa::kv_head(kvb, Lp, h), r, f.data());
                                    norm_rope_head(&v[(size_t)j * DK + h * dh], y + DQ + DK + h * dh, nullptr, nullptr, nullptr, (int)dh, eps);
                                }
                            }
                            for (uint32_t h = 0; h < nkv; h++)
                                eg2_swa::encode_vt(eg2_swa::kv_head(kvb, Lp, h), g * 8, [&](int j) -> const float* {
                                    return g * 8 + j < n ? &v[(size_t)j * DK + h * dh] : nullptr;
                                });
                        }
                    }
                } else if (gl) {
                    // the same for the global attention's q / K / V^T (one kv head)
                    uint8_t* qb = gq.data();
                    uint8_t* kvb = gkv.data();
                    #pragma omp parallel num_threads(nt)
                    {
                        std::vector<float> f(dh), v((size_t)8 * DK);
                        std::vector<uint16_t> yt((size_t)8 * W);
                        #pragma omp for schedule(guided)
                        for (int g = (int)r0 / 8; g < (int)std::min<uint32_t>(r1, (uint32_t)Lp) / 8; g++) {
                            if (g * 8 < n) eg2_acc16::unpack_group(yt.data(), W, yq + eg2_acc16::x_bytes((size_t)8 * g, W), W);
                            for (int j = 0; j < 8; j++) {
                                const int r = g * 8 + j;
                                if (r >= n) {
                                    for (uint32_t h = 0; h < NH; h++) eg2_global::encode_q(qb, r, (int)h, nullptr);
                                    eg2_global::encode_k(kvb, r, nullptr);
                                    continue;
                                }
                                const uint16_t* y = &yt[(size_t)j * W];
                                const float* cs = &rt.cs[(size_t)r * dh / 2];
                                const float* sn = &rt.sn[(size_t)r * dh / 2];
                                for (uint32_t h = 0; h < NH; h++) {
                                    norm_rope_head(f.data(), y + h * dh, Y->q_norm.data(), cs, sn, (int)dh, eps);
                                    eg2_global::encode_q(qb, r, (int)h, f.data());
                                }
                                norm_rope_head(f.data(), y + DQ, Y->k_norm.data(), cs, sn, (int)dh, eps);
                                eg2_global::encode_k(kvb, r, f.data());
                                norm_rope_head(&v[(size_t)j * DK], y + DQ + DK, nullptr, nullptr, nullptr, (int)dh, eps);
                            }
                            eg2_global::encode_vt(kvb, Lp, g * 8, [&](int j) -> const float* {
                                return g * 8 + j < n ? &v[(size_t)j * DK] : nullptr;
                            });
                        }
                    }
                } else {
                    #pragma omp parallel num_threads(nt)
                    {
                        std::vector<uint16_t> yt((size_t)8 * W);
                        #pragma omp for schedule(guided)
                        for (int g = (int)r0 / 8; g < (int)(re + 7) / 8; g++) {
                            eg2_acc16::unpack_group(yt.data(), W, yq + eg2_acc16::x_bytes((size_t)8 * g, W), W);
                            for (int r = g * 8; r < std::min(g * 8 + 8, (int)re); r++) {
                                const uint16_t* y = &yt[(size_t)(r - g * 8) * W];
                                const float* cs = &rt.cs[(size_t)r * dh / 2];
                                const float* sn = &rt.sn[(size_t)r * dh / 2];
                                for (uint32_t h = 0; h < NH; h++)
                                    norm_rope_head(&Q[(size_t)r * DQ + h * dh], y + h * dh, Y->q_norm.data(), cs, sn, (int)dh, eps);
                                for (uint32_t h = 0; h < nkv; h++) {
                                    norm_rope_head(&K[(size_t)r * DK + h * dh], y + DQ + h * dh, Y->k_norm.data(), cs, sn, (int)dh, eps);
                                    norm_rope_head(&V[(size_t)r * DK + h * dh], y + DQ + DK + h * dh, nullptr, nullptr, nullptr, (int)dh, eps);
                                }
                            }
                        }
                    }
                }
            }, [](size_t) {});
            T.tick("qkv_norm_rope");
            if (swa) {
                swa_attention((uint32_t)n);
            } else if (gl) {
                global_attention((uint32_t)n);
            } else if (host_attn) {
                attention(H.data(), Q.data(), K.data(), V.data(), n, (int)NH, (int)nkv, (int)dh, Y->global ? -1 : WINDOW, nt);
                T.tick(Y->global ? "attn_global" : "attn_sliding");
            } else {
                npu_attention(Y->global, (uint32_t)n, Rp, nt);
            }

            // o, then the MLP, then the per-layer input: gelu(h W_gate^T) * ple[:, l] -> W_proj (its norm and the
            // layer scalar in the next layer's first stage)
            // (the sliding attention wrote xo)
            stage([&](uint32_t r0, uint32_t re, uint32_t r1) { if (!swa) pack(xo, r0, re, r1, DQ, nt, gl ? u16p(go.data()) : nullptr); },
                  [&](size_t c) { launch(c, Y->global ? MM_O_G : MM_O_S, y_d, xo, Y->w_o); });
            T.tick("o");
            stage([&](uint32_t r0, uint32_t re, uint32_t r1) {
                sync_y(y_d, r0, re, D);
                fused_pack(r0, re, r1, u8p(y_d.data()), Y->post_attn_norm.data(), 1.0f, Y->pre_ff_norm.data(), nt);
            }, [&](size_t c) {
                launch(c, MM_MLP, y_d, xp, Y->w_glu, hid, Y->w_down);
            });
            T.tick("mlp");
            stage([&](uint32_t r0, uint32_t re, uint32_t r1) {
                sync_y(y_d, r0, re, D);
                fused_pack(r0, re, r1, u8p(y_d.data()), Y->post_ff_norm.data(), 1.0f, nullptr, nt);
            }, [&](size_t c) { launch(c, MM_PLE_GATE, y_g, xp, Y->w_gate); });
            T.tick("ple_gate");
            stage([&](uint32_t r0, uint32_t re, uint32_t r1) {
                y_g.sync_range_from_device_exact((size_t)r0 * DP * 2, (size_t)(re - r0) * DP * 2);
                ple_pack(l, (uint32_t)n, r0, re, r1, u16p(y_g.data()), nt);
            }, [&](size_t c) { launch(c, MM_PLE_PROJ, y_d, xp, Y->w_proj); });
            T.tick("ple_proj");
        }

        // mean over the tokens of norm(X), then the projection, L2-normalised
        std::vector<double> mean(D, 0.0);
        std::vector<float> t(D);
        for (int r = 0; r < n; r++) {
            const float* x = &X[(size_t)r * D];
            const float rs = 1.0f / std::sqrt(sum_sq_f32(x, D) / (float)D + eps);
            for (uint32_t i = 0; i < D; i++) mean[i] += (double)(x[i] * rs * final_norm[i]);
        }
        for (uint32_t i = 0; i < D; i++) t[i] = (float)(mean[i] / n);
        std::vector<float> out(OUT_DIM);
        double ss = 0;
        for (uint32_t o = 0; o < OUT_DIM; o++) {
            out[o] = dot_f32(&w_out[(size_t)o * D], t.data(), D);
            ss += (double)out[o] * out[o];
        }
        const float inv = ss > 0 ? (float)(1.0 / std::sqrt(ss)) : 0.0f;
        for (float& v : out) v *= inv;
        T.tick("pool");
        T.print((int)Rp, n);
        return out;
    }
};

embedding_gemma2_npu::embedding_gemma2_npu(LM_Config config, npu_xclbin_manager* npu_instance)
    : _impl(new Impl(config, npu_instance)) {}

embedding_gemma2_npu::~embedding_gemma2_npu() { delete _impl; }

void embedding_gemma2_npu::load_weights(Q4NX& q4nx) { _impl->load_weights(q4nx); }

buffer<bf16> embedding_gemma2_npu::embed(std::vector<int>& tokens) {
    const std::vector<float> v = _impl->run(tokens, {}, nullptr);
    buffer<bf16> out(v.size());
    for (size_t i = 0; i < v.size(); i++) out[i] = bf16(v[i]);
    return out;
}

std::vector<float> embedding_gemma2_npu::embed_f32(const std::vector<int>& ids, const std::vector<eg2_embed_span>& spans,
                                                   std::vector<std::vector<float>>* hidden) {
    return _impl->run(ids, spans, hidden);
}

int embedding_gemma2_npu::max_input_tokens() const { return MAX_TOKENS; }

std::vector<float> embedding_gemma2_npu::encode_images(const eg2_image_payload_t& images) { return _impl->encode_images(images); }

std::vector<float> embedding_gemma2_npu::encode_audios(const eg2_audio_payload_t& audios) { return _impl->encode_audios(audios); }

bool embedding_gemma2_npu::has_vision() const { return _impl->vision != nullptr; }

bool embedding_gemma2_npu::has_audio() const { return _impl->audio != nullptr; }

int embedding_gemma2_npu::embedding_dim() const { return (int)OUT_DIM; }
