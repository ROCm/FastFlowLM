// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file bonsai27b_npu.cpp
/// \brief Ternary Bonsai 2.5 27B AIE2P NPU engine (single-context decode + block prefill).
#include "models/bonsai27b/bonsai27b_npu.hpp"

#include <omp.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "bonsai27b_decode_seq.hpp"
#include "bonsai27b_host.hpp"
#include "bonsai27b_prefill_attn_seq.hpp"
#include "bonsai27b_prefill_mm_seq.hpp"
#include "bonsai27b_txn_patch.hpp"
#include "launch/txn/elf.hpp"
#include "npu_utils/runtime_wait.hpp"

namespace {

using namespace bonsai27b;

// Compact per-layer BO layout (matches FLM_Xclbin/Bonsai27B/{decoding,prefill_mm})
constexpr size_t kPoolFfnUp = 0;
constexpr size_t kPoolFfnGate = 23674880;
constexpr size_t kPoolFfnDown = 47349760;

// Linear layer pool (94,351,360 B)
constexpr size_t kPoolQkv = 71024640;
constexpr size_t kPoolZ = 84951040;
constexpr size_t kPoolT2ab = 93306880;
constexpr size_t kPoolLinBytes = 94351360;

// Full-attention layer pool (98,877,440 B)
constexpr size_t kPoolQ = 71024640;
constexpr size_t kPoolK = 79380480;
constexpr size_t kPoolV = 80773120;
constexpr size_t kPoolGate = 82165760;
constexpr size_t kPoolO = 90521600;
constexpr size_t kPoolFullBytes = 98877440;

// Linear layer consts (9,777,152 B)
constexpr size_t kCLnw = 0;
constexpr size_t kCSide = 10240;
constexpr size_t kSideAlpha = 0;
constexpr size_t kSideBeta = 655360;
constexpr size_t kSideSmall = 1310720;
constexpr size_t kSideConv = 1314816;
constexpr size_t kCNw = 1406976;
constexpr size_t kCPostLn = 1411072;
constexpr size_t kCWout = 1421312;
constexpr size_t kConstsLinBytes = 9777152;

// Full-attention layer consts (22,528 B)
constexpr size_t kCaLnw = 0;
constexpr size_t kCaPostLn = 10240;
constexpr size_t kCaMeta = 20480;
constexpr size_t kConstsFullBytes = 22528;

// LM head & activation scratch
constexpr size_t kLmPoolBytes = 337715200;  // 3880 * 40 * 2176
constexpr size_t kActBytes = 376832;
constexpr size_t kStateSOff = 61440;        // 3 * 10240 * 2 B bf16 conv state
constexpr size_t kStateBytes = 3207296;     // conv + 48 * 128 * 128 * 4 + 128 B guard
constexpr size_t kKvSlackRows = 4;          // RB = 4 slack rows for KV-slice walk

// Prefill BO sizes (T=256)
constexpr size_t kMmXMaxBytes = kFF * kBlockT * 9 / 8;         // 5,013,504 B (K=17408)
constexpr size_t kMmYMaxBytes = (2 * kFF) * kBlockT * 4;       // 35,651,584 B (N=34816)
constexpr size_t kFaQBytes = 24 * (64 + kBlockT) * 256 * 2;    // 3,932,160 B
constexpr size_t kFaOBytes = kBlockT * 24 * 256 * 4;           // 6,291,456 B

constexpr double kRopeTheta = 10000000.0;
constexpr double kNormEps = 1e-6;
constexpr size_t kRotDim = 64;

constexpr int kFaTiers[] = {
    256,  512,  768,  1024, 1280, 1536, 1792, 2048,
    2304, 2560, 2816, 3072, 3328, 3584, 3840, 4096,
    6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536,
};

inline bool is_full_layer(size_t l) { return (l % 4) == 3; }

int pick_fa_tier(size_t rows) {
    for (int t : kFaTiers) {
        if (static_cast<size_t>(t) >= rows) return t;
    }
    return 0;
}

void attach_txn_elf_writer(npu_app& app) {
    app.set_elf_writer([](const uint32_t* w, size_t n) {
        return launch::txn::to_elf(std::vector<uint32_t>(w, w + n));
    });
}

void load_seq(npu_app& app, const uint32_t* data, size_t n) {
    app.seq()->from_vector(std::vector<uint32_t>(data, data + n));
    app.update_ctrl_seq();
}

void run_single_app(npu_app& app, const char* what,
                    bytes& a0, bytes& a1, bytes& a2) {
    flm_rt::run r = app.create_run(a0, a1, a2);
    r.start();
    ert_cmd_state st = ERT_CMD_STATE_COMPLETED;
    try {
        st = r.wait();
    } catch (...) {
        flm::npu::release_failed_run(r);
        throw;
    }
    if (st != ERT_CMD_STATE_COMPLETED) flm::npu::release_failed_run(r);
    flm::npu::require_completed_ert_state(flm::npu::to_ert_cmd_state(st), what);
}

void run_decode_app(npu_app& app, const char* what,
                    bytes& a0, bytes& a1, bytes& a2, bytes& a3, bytes& a4) {
    flm_rt::run r = app.create_run(a0, a1, a2, a3, a4);
    r.start();
    ert_cmd_state st = ERT_CMD_STATE_COMPLETED;
    try {
        st = r.wait();
    } catch (...) {
        flm::npu::release_failed_run(r);
        throw;
    }
    if (st != ERT_CMD_STATE_COMPLETED) flm::npu::release_failed_run(r);
    flm::npu::require_completed_ert_state(flm::npu::to_ert_cmd_state(st), what);
}

inline float bf16_u16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

struct bonsai27b_npu::Impl {
    LM_Config config;
    npu_xclbin_manager* npu = nullptr;
    uint32_t max_l = 4096;
    uint32_t kv_rows_alloc = 4096;
    int current_ctx = 0;

    // Checkpoint snapshot (48 linear layers' recurrent states)
    bool has_checkpoint = false;
    int checkpoint_ctx = 0;
    std::vector<std::vector<uint8_t>> checkpoint_linear_states;

    // XCLBIN managers & apps
    npu_app_manager* layer_mgr = nullptr;
    npu_app_manager* mm_mgr = nullptr;
    npu_app_manager* fa_mgr = nullptr;

    npu_app lx_app;
    npu_app lm_app;
    std::vector<AttnPatch> ax_patches;

    struct DecodeSlot {
        npu_app ax_app;
        std::vector<uint32_t> ax_words;
        flm_rt::runlist rl_step;
        flm_rt::runlist rl_logits;
        int L = -1;
    };
    DecodeSlot slots[2];
    int active_slot = 0;

    // Prefill MM apps (6 shapes)
    npu_app mm_ug, mm_down, mm_qkvz_ab, mm_qkvg, mm_ssm_out, mm_attn_o;
    std::map<int, npu_app> fa_apps;

    // NPU device buffers
    std::vector<buffer<u8>> pool_bo;     // 64 layers (94.35 MB lin / 98.88 MB full)
    std::vector<buffer<u8>> consts_bo;   // 64 layers (9.78 MB lin / 22.5 KB full)
    std::vector<buffer<u8>> state_bo;    // 64 layers (3.21 MB lin / kv_rows_alloc * 4096 full)
    buffer<u8> lm_pool_bo;               // 337.7 MB
    buffer<u8> final_norm_bo;            // 10,240 B
    buffer<u8> xres_bo;                  // 20,480 B (5120 f32)
    buffer<u8> logits_f32_bo;            // 993,280 B (248320 f32)
    buffer<u8> act_bo;                   // kActPtabOff + kv_rows_alloc * 2048 B (act scratch + ptab)

    // Prefill NPU scratch BOs
    buffer<u8> mm_x_bo;
    buffer<u8> mm_y_bo;
    buffer<u8> fa_q_bo;
    buffer<u8> fa_o_bo;

    // Host copies needed for embedding & block prefill
    std::vector<uint8_t> embed_pq2;      // 248320 * 1360 B (~337.7 MB)
    std::vector<float> hidden_signs;     // 5120
    std::vector<float> og_signs;         // 6144
    std::vector<double> inv_freq;        // 32

    struct HostLayerConsts {
        std::vector<float> ln_in;        // 5120
        std::vector<float> ln_post;      // 5120
        // Linear layers
        std::vector<float> convw;        // 4 * 10240
        std::vector<float> ssm_a;        // 48
        std::vector<float> ssm_dt_bias;  // 48
        std::vector<float> ssm_norm;     // 128
        // Full layers
        std::vector<float> q_norm;       // 256
        std::vector<float> k_norm;       // 256
    };
    std::vector<HostLayerConsts> hconsts;

    // Reusable host prefill scratch
    std::vector<float> pf_xres, pf_xn, pf_qkv, pf_z, pf_ab, pf_q, pf_k, pf_v, pf_gate, pf_og, pf_Q;

    // Returned logits view (bf16, kVocab elements; padding tail masked to -inf-like sentinel)
    buffer<bf16> logits_bf16;

    bool force_step_prefill = false;

    Impl(LM_Config cfg, npu_xclbin_manager* npu_inst, int MAX_L)
        : config(cfg), npu(npu_inst), max_l(static_cast<uint32_t>(std::max(MAX_L, 256))) {
        const char* sp = std::getenv("BONSAI27B_STEP_PREFILL");
        force_step_prefill = (sp && std::atoi(sp) != 0);

        const int tier = pick_fa_tier(max_l);
        kv_rows_alloc = tier > 0 ? static_cast<uint32_t>(tier) : ((max_l + 255u) / 256u) * 256u;

        inv_freq.resize(kRotDim / 2);
        for (size_t i = 0; i < kRotDim / 2; ++i) {
            inv_freq[i] = std::pow(kRopeTheta, -static_cast<double>(2 * i) / static_cast<double>(kRotDim));
        }

        // Register the 3 XCLBINs
        const std::string xdir = utils::path_join(config.exec_path, "xclbins", config.model_name);
        layer_mgr = npu->register_xclbin(utils::path_join(xdir, "layer.xclbin"));
        mm_mgr = npu->register_xclbin(utils::path_join(xdir, "prefill_mm.xclbin"));
        fa_mgr = npu->register_xclbin(utils::path_join(xdir, "prefill_attn.xclbin"));

        // Setup decode apps (lx, lm, and 2 ping-pong ax slots)
        lx_app = layer_mgr->create_app();
        lm_app = layer_mgr->create_app();
        attach_txn_elf_writer(lx_app);
        attach_txn_elf_writer(lm_app);
        load_seq(lx_app, bonsai27b_decode_seq::lx().data(), bonsai27b_decode_seq::lx().size());
        load_seq(lm_app, bonsai27b_decode_seq::lm().data(), bonsai27b_decode_seq::lm().size());

        const auto ax_span = bonsai27b_decode_seq::ax();
        ax_patches = parse_attn_patches(ax_span.data(), ax_span.size());
        for (int s = 0; s < 2; ++s) {
            slots[s].ax_app = layer_mgr->create_app();
            attach_txn_elf_writer(slots[s].ax_app);
            slots[s].ax_words.assign(ax_span.begin(), ax_span.end());
            if (!npu->is_preemption_enabled()) {
                slots[s].rl_step = layer_mgr->create_runlist();
                slots[s].rl_logits = layer_mgr->create_runlist();
            }
            slots[s].L = -1;
        }

        // Setup prefill_mm apps
        auto init_mm = [&](npu_app& app, const std::vector<uint32_t>& seq) {
            app = mm_mgr->create_app();
            attach_txn_elf_writer(app);
            load_seq(app, seq.data(), seq.size());
        };
        init_mm(mm_ug, bonsai27b_prefill_mm_seq::ug());
        init_mm(mm_down, bonsai27b_prefill_mm_seq::down());
        init_mm(mm_qkvz_ab, bonsai27b_prefill_mm_seq::qkvz_ab());
        init_mm(mm_qkvg, bonsai27b_prefill_mm_seq::qkvg());
        init_mm(mm_ssm_out, bonsai27b_prefill_mm_seq::ssm_out());
        init_mm(mm_attn_o, bonsai27b_prefill_mm_seq::attn_o());

        // Allocate NPU BOs
        pool_bo.resize(kNumLayers);
        consts_bo.resize(kNumLayers);
        state_bo.resize(kNumLayers);
        hconsts.resize(kNumLayers);

        for (size_t l = 0; l < kNumLayers; ++l) {
            if (is_full_layer(l)) {
                pool_bo[l] = npu->create_bo_buffer<u8>(kPoolFullBytes);
                consts_bo[l] = npu->create_bo_buffer<u8>(kConstsFullBytes);
                state_bo[l] = npu->create_bo_buffer<u8>((static_cast<size_t>(kv_rows_alloc) + kKvSlackRows) * kKvRowBytes);
            } else {
                pool_bo[l] = npu->create_bo_buffer<u8>(kPoolLinBytes);
                consts_bo[l] = npu->create_bo_buffer<u8>(kConstsLinBytes);
                state_bo[l] = npu->create_bo_buffer<u8>(kStateBytes);
            }
            consts_bo[l].memset(0);
            state_bo[l].memset(0);
            state_bo[l].sync_to_device();
        }

        lm_pool_bo = npu->create_bo_buffer<u8>(kLmPoolBytes);
        final_norm_bo = npu->create_bo_buffer<u8>(kHidden * 2);
        xres_bo = npu->create_bo_buffer<u8>(kHidden * 4);
        logits_f32_bo = npu->create_bo_buffer<u8>(kVocab * 4);
        act_bo = npu->create_bo_buffer<u8>(kActPtabOff + static_cast<size_t>(kv_rows_alloc) * kPtabRowBytes);
        std::memset(act_bo.data(), 0, kActPtabOff);
        build_ptab(act_bo.data() + kActPtabOff, kv_rows_alloc, kRotDim, kRopeTheta);
        act_bo.sync_to_device();

        mm_x_bo = npu->create_bo_buffer<u8>(kMmXMaxBytes);
        mm_y_bo = npu->create_bo_buffer<u8>(kMmYMaxBytes);
        fa_q_bo = npu->create_bo_buffer<u8>(kFaQBytes);
        fa_o_bo = npu->create_bo_buffer<u8>(kFaOBytes);

        logits_bf16 = buffer<bf16>(kVocab);
        logits_bf16.memset(static_cast<bf16>(0.0f));
    }

    npu_app& get_fa_app(int tier) {
        auto it = fa_apps.find(tier);
        if (it != fa_apps.end()) return it->second;
        auto [ins, _] = fa_apps.emplace(tier, fa_mgr->create_app());
        attach_txn_elf_writer(ins->second);
        const auto& seq = bonsai27b_prefill_attn_seq::for_tier(tier);
        load_seq(ins->second, seq.data(), seq.size());
        return ins->second;
    }

    void load_weights(Q4NX& q4nx) {
        auto read_host_bytes = [&](const std::string& name) -> bytes {
            const auto meta = q4nx.get_tensor_metadata(name);
            bytes buf(meta.byte_size);
            q4nx.load_weights(buf, name, 0);
            return buf;
        };

        // Hadamard sign vectors
        {
            bytes hs = read_host_bytes("model.hadamard.hidden_signs");
            hidden_signs.resize(kHidden);
            const auto* p = reinterpret_cast<const int8_t*>(hs.data());
            for (size_t i = 0; i < kHidden; ++i) hidden_signs[i] = static_cast<float>(p[i]);

            bytes os = read_host_bytes("model.hadamard.og_signs");
            og_signs.resize(kOutK);
            const auto* q = reinterpret_cast<const int8_t*>(os.data());
            for (size_t i = 0; i < kOutK; ++i) og_signs[i] = static_cast<float>(q[i]);
        }

        // PQ2_0 embeddings kept in host RAM
        {
            const auto meta = q4nx.get_tensor_metadata("model.embed_tokens.pq2_0");
            bytes eb(meta.byte_size);
            q4nx.load_weights(eb, "model.embed_tokens.pq2_0", 0);
            embed_pq2.assign(eb.data(), eb.data() + meta.byte_size);
        }

        // Final norm + rotated ternary LM head
        q4nx.load_weights(final_norm_bo, "model.norm.weight", 0);
        final_norm_bo.sync_to_device();
        q4nx.load_weights(lm_pool_bo, "lm_head.weight", 0);
        lm_pool_bo.sync_to_device();

        // 64 layers (zero-duplicate compact BOs)
        for (size_t l = 0; l < kNumLayers; ++l) {
            const std::string pre = "model.layers." + std::to_string(l) + ".";
            HostLayerConsts& hc = hconsts[l];

            // Shared FFN weights into pool_bo[l]
            q4nx.load_weights(pool_bo[l], pre + "mlp.up_proj.weight", kPoolFfnUp);
            q4nx.load_weights(pool_bo[l], pre + "mlp.gate_proj.weight", kPoolFfnGate);
            q4nx.load_weights(pool_bo[l], pre + "mlp.down_proj.weight", kPoolFfnDown);

            if (!is_full_layer(l)) {
                q4nx.load_weights(pool_bo[l], pre + "linear_attn.qkv_proj.weight", kPoolQkv);
                q4nx.load_weights(pool_bo[l], pre + "linear_attn.z_proj.weight", kPoolZ);
                q4nx.load_weights(pool_bo[l], pre + "linear_attn.ssm_ab.t2", kPoolT2ab);

                q4nx.load_weights(consts_bo[l], pre + "input_layernorm.weight", kCLnw);
                q4nx.load_weights(consts_bo[l], pre + "linear_attn.ssm_alpha_proj.weight", kCSide + kSideAlpha);
                q4nx.load_weights(consts_bo[l], pre + "linear_attn.ssm_beta_proj.weight", kCSide + kSideBeta);
                q4nx.load_weights(consts_bo[l], pre + "linear_attn.ssm_a", kCSide + kSideSmall);
                q4nx.load_weights(consts_bo[l], pre + "linear_attn.ssm_dt.bias", kCSide + kSideSmall + 48 * 4);
                q4nx.load_weights(consts_bo[l], pre + "linear_attn.ssm_norm.weight", kCNw);
                q4nx.load_weights(consts_bo[l], pre + "post_attention_layernorm.weight", kCPostLn);
                q4nx.load_weights(consts_bo[l], pre + "linear_attn.ssm_out_proj.weight", kCWout);

                // Tile conv1d bf16 [4, 10240] -> [groups=10][taps=4][width=1024] into C_SIDE + SIDE_CONV
                bytes conv_raw = read_host_bytes(pre + "linear_attn.ssm_conv1d.weight");
                const auto* c_bf16 = reinterpret_cast<const uint16_t*>(conv_raw.data());
                auto* dst_conv = reinterpret_cast<uint16_t*>(consts_bo[l].data() + kCSide + kSideConv);
                for (size_t g = 0; g < 10; ++g) {
                    for (size_t tp = 0; tp < 4; ++tp) {
                        std::memcpy(dst_conv + (g * 4 + tp) * 1024,
                                    c_bf16 + tp * 10240 + g * 1024, 1024 * sizeof(uint16_t));
                    }
                }

                // Host copies for block prefill
                hc.convw.resize(4 * 10240);
                for (size_t i = 0; i < 4 * 10240; ++i) hc.convw[i] = bf16_u16_to_f32(c_bf16[i]);
                hc.ssm_a.resize(48);
                std::memcpy(hc.ssm_a.data(), consts_bo[l].data() + kCSide + kSideSmall, 48 * 4);
                hc.ssm_dt_bias.resize(48);
                std::memcpy(hc.ssm_dt_bias.data(), consts_bo[l].data() + kCSide + kSideSmall + 48 * 4, 48 * 4);
                hc.ssm_norm.resize(128);
                const auto* nw_p = reinterpret_cast<const uint16_t*>(consts_bo[l].data() + kCNw);
                for (size_t i = 0; i < 128; ++i) hc.ssm_norm[i] = bf16_u16_to_f32(nw_p[i]);
                hc.ln_in.resize(kHidden);
                hc.ln_post.resize(kHidden);
                const auto* lni_p = reinterpret_cast<const uint16_t*>(consts_bo[l].data() + kCLnw);
                const auto* lnp_p = reinterpret_cast<const uint16_t*>(consts_bo[l].data() + kCPostLn);
                for (size_t i = 0; i < kHidden; ++i) {
                    hc.ln_in[i] = bf16_u16_to_f32(lni_p[i]);
                    hc.ln_post[i] = bf16_u16_to_f32(lnp_p[i]);
                }
            } else {
                q4nx.load_weights(pool_bo[l], pre + "self_attn.q_proj.weight", kPoolQ);
                q4nx.load_weights(pool_bo[l], pre + "self_attn.k_proj.weight", kPoolK);
                q4nx.load_weights(pool_bo[l], pre + "self_attn.v_proj.weight", kPoolV);
                q4nx.load_weights(pool_bo[l], pre + "self_attn.gate_proj.weight", kPoolGate);
                q4nx.load_weights(pool_bo[l], pre + "self_attn.o_proj.weight", kPoolO);

                q4nx.load_weights(consts_bo[l], pre + "input_layernorm.weight", kCaLnw);
                q4nx.load_weights(consts_bo[l], pre + "post_attention_layernorm.weight", kCaPostLn);
                q4nx.load_weights(consts_bo[l], pre + "self_attn.q_norm.weight", kCaMeta);
                q4nx.load_weights(consts_bo[l], pre + "self_attn.k_norm.weight", kCaMeta + 256 * 2);

                hc.ln_in.resize(kHidden);
                hc.ln_post.resize(kHidden);
                const auto* lni_p = reinterpret_cast<const uint16_t*>(consts_bo[l].data() + kCaLnw);
                const auto* lnp_p = reinterpret_cast<const uint16_t*>(consts_bo[l].data() + kCaPostLn);
                for (size_t i = 0; i < kHidden; ++i) {
                    hc.ln_in[i] = bf16_u16_to_f32(lni_p[i]);
                    hc.ln_post[i] = bf16_u16_to_f32(lnp_p[i]);
                }
                hc.q_norm.resize(256);
                hc.k_norm.resize(256);
                const auto* qn_p = reinterpret_cast<const uint16_t*>(consts_bo[l].data() + kCaMeta);
                const auto* kn_p = reinterpret_cast<const uint16_t*>(consts_bo[l].data() + kCaMeta + 256 * 2);
                for (size_t i = 0; i < 256; ++i) {
                    hc.q_norm[i] = bf16_u16_to_f32(qn_p[i]);
                    hc.k_norm[i] = bf16_u16_to_f32(kn_p[i]);
                }
            }

            pool_bo[l].sync_to_device();
            consts_bo[l].sync_to_device();
        }
        invalidate_slots();
    }

    void invalidate_slots() {
        slots[0].L = -1;
        slots[1].L = -1;
    }

    void build_slot(int slot, int pos) {
        DecodeSlot& s = slots[slot];
        if (s.L == pos) return;
        patch_attn_pos(s.ax_words.data(), ax_patches, static_cast<uint64_t>(pos));
        s.ax_app.seq()->from_vector(s.ax_words);
        s.ax_app.update_ctrl_seq();
        if (!npu->is_preemption_enabled()) {
            auto add_layers = [&](flm_rt::runlist& rl) {
                rl.reset();
                for (size_t l = 0; l < kNumLayers; ++l) {
                    npu_app& app = is_full_layer(l) ? s.ax_app : lx_app;
                    rl.add(app.create_run(pool_bo[l], xres_bo, consts_bo[l], state_bo[l], act_bo));
                }
            };
            add_layers(s.rl_step);
            add_layers(s.rl_logits);
            s.rl_logits.add(lm_app.create_run(lm_pool_bo, xres_bo, final_norm_bo, logits_f32_bo, act_bo));
        }
        s.L = pos;
    }

    int select_slot(int pos) {
        int slot = active_slot;
        if (slots[slot].L != pos && slots[slot ^ 1].L == pos) slot ^= 1;
        build_slot(slot, pos);
        active_slot = slot;
        return slot;
    }

    void fill_logits_bf16() {
        logits_f32_bo.sync_from_device();
        const auto* src = reinterpret_cast<const float*>(logits_f32_bo.data());
        auto* dst = reinterpret_cast<uint16_t*>(logits_bf16.data());
        f32_to_bf16_vec(src, dst, kRealVocab);
        constexpr uint16_t kNegInfBf16 = 0xFF80u;  // -inf in IEEE bf16
        for (size_t i = kRealVocab; i < kVocab; ++i) dst[i] = kNegInfBf16;
    }

    buffer<bf16> forward_step(int token_id, bool need_logits) {
        if (static_cast<uint32_t>(current_ctx) + 1u > max_l) {
            throw std::runtime_error("bonsai27b_npu: context length exceeds MAX_L=" + std::to_string(max_l));
        }
        if (token_id < 0 || static_cast<size_t>(token_id) >= kVocab) {
            throw std::runtime_error("bonsai27b_npu: token id out of range: " + std::to_string(token_id));
        }
        const int pos = current_ctx;
        const int slot = select_slot(pos);
        DecodeSlot& s = slots[slot];

        embed_pq2_row(embed_pq2.data() + static_cast<size_t>(token_id) * kPq2RowBytes,
                      hidden_signs.data(), reinterpret_cast<float*>(xres_bo.data()));
        xres_bo.sync_to_device();

        if (!npu->is_preemption_enabled()) {
            flm_rt::runlist& rl = need_logits ? s.rl_logits : s.rl_step;
            rl.execute();
            if (static_cast<uint32_t>(pos + 1) < max_l) {
                build_slot(slot ^ 1, pos + 1);
            }
            flm::npu::wait_for_completion(rl, need_logits ? "bonsai27b decode+lm" : "bonsai27b decode");
        } else {
            for (size_t l = 0; l < kNumLayers; ++l) {
                npu_app& app = is_full_layer(l) ? s.ax_app : lx_app;
                run_decode_app(app, is_full_layer(l) ? "bonsai27b ax" : "bonsai27b lx",
                               pool_bo[l], xres_bo, consts_bo[l], state_bo[l], act_bo);
            }
            if (need_logits) {
                run_decode_app(lm_app, "bonsai27b lm",
                               lm_pool_bo, xres_bo, final_norm_bo, logits_f32_bo, act_bo);
            }
        }

        current_ctx = pos + 1;
        if (need_logits) fill_logits_bf16();
        return logits_bf16;
    }

    const float* run_mm(npu_app& app, const char* what, bytes& w_bo, size_t K, size_t N) {
        mm_x_bo.sync_to_device_bytes(K * kBlockT * 9 / 8);
        run_single_app(app, what, w_bo, mm_x_bo, mm_y_bo);
        mm_y_bo.sync_from_device_bytes(N * kBlockT * sizeof(float));
        return reinterpret_cast<const float*>(mm_y_bo.data());
    }

    void prefill_block_256(const int* ids, size_t t_real) {
        const size_t pos0 = static_cast<size_t>(current_ctx);
        const int fa_tier = pick_fa_tier(pos0 + t_real);
        if (fa_tier <= 0 || static_cast<uint32_t>(fa_tier) > kv_rows_alloc) {
            throw std::runtime_error("bonsai27b_npu: prefill_attn tier unavailable for rows=" +
                                     std::to_string(pos0 + t_real));
        }

        pf_xres.assign(kBlockT * kHidden, 0.0f);
        pf_xn.resize(kBlockT * kHidden);
        pf_qkv.resize(kBlockT * 10240);
        pf_z.resize(kBlockT * kOutK);
        pf_ab.resize(kBlockT * 768);
        pf_q.resize(kBlockT * kOutK);
        pf_k.resize(kBlockT * 1024);
        pf_v.resize(kBlockT * 1024);
        pf_gate.resize(kBlockT * kOutK);
        pf_og.resize(kBlockT * kOutK);
        pf_Q.resize(kBlockT * kOutK);

#pragma omp parallel for
        for (long long t = 0; t < static_cast<long long>(t_real); ++t) {
            const int id = ids[t];
            if (id < 0 || static_cast<size_t>(id) >= kVocab) continue;
            embed_pq2_row(embed_pq2.data() + static_cast<size_t>(id) * kPq2RowBytes,
                          hidden_signs.data(), pf_xres.data() + static_cast<size_t>(t) * kHidden);
        }

        npu_app& fa_app = get_fa_app(fa_tier);

        for (size_t l = 0; l < kNumLayers; ++l) {
            const HostLayerConsts& hc = hconsts[l];

            // 1. Input RMSNorm -> Hadamard + bfp16ebs8 tile
            rmsnorm_rows(pf_xres.data(), kBlockT, kHidden, hc.ln_in.data(), kNormEps, pf_xn.data());
            hadamard_tile_x_bfp(pf_xn.data(), kBlockT, kHidden, nullptr, mm_x_bo.data());

            if (!is_full_layer(l)) {
                // 2a. Linear-attention: qkvz_ab GEMM -> DeltaNet -> ssm_out GEMM
                const float* yf = run_mm(mm_qkvz_ab, "bonsai27b qkvz_ab", pool_bo[l], kHidden, 17152);
                const SplitPart parts[3] = {
                    {pf_qkv.data(), 0, 10240},
                    {pf_z.data(), 10240, 6144},
                    {pf_ab.data(), 16384, 768},
                };
                split_rows(yf, kBlockT, 17152, parts, 3);

                state_bo[l].sync_from_device();
                auto* conv_st = reinterpret_cast<uint16_t*>(state_bo[l].data());
                auto* s_st = reinterpret_cast<float*>(state_bo[l].data() + kStateSOff);
                deltanet_block(kBlockT, t_real,
                               pf_qkv.data(), pf_z.data(), pf_ab.data(), 768,
                               hc.convw.data(), hc.ssm_a.data(), hc.ssm_dt_bias.data(), hc.ssm_norm.data(),
                               conv_st, s_st, pf_og.data());
                state_bo[l].sync_to_device();

                hadamard_tile_x_bfp(pf_og.data(), kBlockT, kOutK, og_signs.data(), mm_x_bo.data());
                const float* yo = run_mm(mm_ssm_out, "bonsai27b ssm_out", consts_bo[l], kOutK, kHidden);
                for (size_t i = 0; i < t_real * kHidden; ++i) pf_xres[i] += yo[i];
            } else {
                // 2b. Full-attention: qkvg GEMM -> Q/K norm+RoPE+KV write -> fa256 -> gate -> attn_o GEMM
                const float* yf = run_mm(mm_qkvg, "bonsai27b qkvg", pool_bo[l], kHidden, 14336);
                const SplitPart parts[4] = {
                    {pf_q.data(), 0, 6144},
                    {pf_k.data(), 6144, 1024},
                    {pf_v.data(), 7168, 1024},
                    {pf_gate.data(), 8192, 6144},
                };
                split_rows(yf, kBlockT, 14336, parts, 4);

                auto* kv_ptr = reinterpret_cast<uint16_t*>(state_bo[l].data());
                attention_prep(kBlockT, t_real, pos0,
                               pf_q.data(), pf_k.data(), pf_v.data(),
                               hc.q_norm.data(), hc.k_norm.data(), inv_freq.data(),
                               kv_ptr, pf_Q.data());
                state_bo[l].sync_range_to_device_exact(pos0 * kKvRowBytes, t_real * kKvRowBytes);

                pack_fa256_q(pf_Q.data(), pos0, reinterpret_cast<uint16_t*>(fa_q_bo.data()));
                fa_q_bo.sync_to_device();
                run_single_app(fa_app, "bonsai27b prefill_attn", fa_q_bo, state_bo[l], fa_o_bo);
                fa_o_bo.sync_from_device();

                apply_attn_gate(reinterpret_cast<const float*>(fa_o_bo.data()),
                                pf_gate.data(), kBlockT, t_real, pf_og.data());

                hadamard_tile_x_bfp(pf_og.data(), kBlockT, kOutK, og_signs.data(), mm_x_bo.data());
                const float* yo = run_mm(mm_attn_o, "bonsai27b attn_o", pool_bo[l], kOutK, kHidden);
                for (size_t i = 0; i < t_real * kHidden; ++i) pf_xres[i] += yo[i];
            }

            // 3. Post-attention RMSNorm -> ug GEMM -> SwiGLU+Hadamard+bfp16 -> down GEMM -> residual
            rmsnorm_rows(pf_xres.data(), kBlockT, kHidden, hc.ln_post.data(), kNormEps, pf_xn.data());
            hadamard_tile_x_bfp(pf_xn.data(), kBlockT, kHidden, nullptr, mm_x_bo.data());
            const float* yug = run_mm(mm_ug, "bonsai27b ug", pool_bo[l], kHidden, 2 * kFF);
            hadamard_tile_swiglu_bfp(yug, kBlockT, kFF, 2 * kFF, mm_x_bo.data());
            const float* ydn = run_mm(mm_down, "bonsai27b down", pool_bo[l], kFF, kHidden);
            for (size_t i = 0; i < t_real * kHidden; ++i) pf_xres[i] += ydn[i];
        }

        current_ctx += static_cast<int>(t_real);
        // Copy last real token's hidden state into xres_bo so caller can run lm_app if needed
        std::memcpy(xres_bo.data(), pf_xres.data() + (t_real - 1) * kHidden, kHidden * sizeof(float));
    }

    buffer<bf16> prefill(std::vector<int>& ids) {
        if (ids.empty()) return logits_bf16;
        if (static_cast<size_t>(current_ctx) + ids.size() > static_cast<size_t>(max_l)) {
            throw std::runtime_error("bonsai27b_npu: prefill exceeds MAX_L=" + std::to_string(max_l));
        }

        size_t off = 0;
        const size_t total = ids.size();
        bool ran_block_last = false;

        if (!force_step_prefill) {
            while (total - off >= 16) {
                const size_t chunk = std::min<size_t>(total - off, kBlockT);
                const int tier = pick_fa_tier(static_cast<size_t>(current_ctx) + chunk);
                if (tier <= 0 || static_cast<uint32_t>(tier) > kv_rows_alloc) break;
                prefill_block_256(ids.data() + off, chunk);
                off += chunk;
                ran_block_last = (off == total);
            }
        }

        if (off < total) {
            for (; off < total; ++off) {
                forward_step(ids[off], off + 1 == total);
            }
            return logits_bf16;
        }

        if (ran_block_last) {
            xres_bo.sync_to_device();
            run_decode_app(lm_app, "bonsai27b lm (prefill)",
                           lm_pool_bo, xres_bo, final_norm_bo, logits_f32_bo, act_bo);
            fill_logits_bf16();
        }
        return logits_bf16;
    }

    void clear_context() {
        for (size_t l = 0; l < kNumLayers; ++l) {
            if (!is_full_layer(l)) {
                state_bo[l].memset(0);
                state_bo[l].sync_to_device();
            } else if (current_ctx > 0) {
                const size_t rows = std::min<size_t>(static_cast<size_t>(current_ctx) + kKvSlackRows,
                                                     static_cast<size_t>(kv_rows_alloc) + kKvSlackRows);
                std::memset(state_bo[l].data(), 0, rows * kKvRowBytes);
                state_bo[l].sync_to_device_bytes(rows * kKvRowBytes);
            }
        }
        current_ctx = 0;
        has_checkpoint = false;
        checkpoint_ctx = 0;
    }

    void update_max_length(uint32_t new_max_l) {
        if (new_max_l <= kv_rows_alloc) {
            max_l = new_max_l;
            return;
        }
        max_l = new_max_l;
        const int tier = pick_fa_tier(max_l);
        const uint32_t new_alloc = tier > 0 ? static_cast<uint32_t>(tier) : ((max_l + 255u) / 256u) * 256u;
        for (size_t l = 0; l < kNumLayers; ++l) {
            if (!is_full_layer(l)) continue;
            buffer<u8> nb = npu->create_bo_buffer<u8>((static_cast<size_t>(new_alloc) + kKvSlackRows) * kKvRowBytes);
            nb.memset(0);
            if (current_ctx > 0) {
                state_bo[l].sync_from_device_bytes(static_cast<size_t>(current_ctx) * kKvRowBytes);
                std::memcpy(nb.data(), state_bo[l].data(), static_cast<size_t>(current_ctx) * kKvRowBytes);
            }
            nb.sync_to_device();
            state_bo[l] = std::move(nb);
        }
        act_bo = npu->create_bo_buffer<u8>(kActPtabOff + static_cast<size_t>(new_alloc) * kPtabRowBytes);
        std::memset(act_bo.data(), 0, kActPtabOff);
        build_ptab(act_bo.data() + kActPtabOff, new_alloc, kRotDim, kRopeTheta);
        act_bo.sync_to_device();
        kv_rows_alloc = new_alloc;
        invalidate_slots();
    }

    int checkpoint() {
        checkpoint_linear_states.resize(kNumLayers);
        for (size_t l = 0; l < kNumLayers; ++l) {
            if (is_full_layer(l)) continue;
            state_bo[l].sync_from_device();
            checkpoint_linear_states[l].assign(state_bo[l].data(), state_bo[l].data() + kStateBytes);
        }
        checkpoint_ctx = current_ctx;
        has_checkpoint = true;
        return current_ctx;
    }

    int restore() {
        if (!has_checkpoint) return -1;
        for (size_t l = 0; l < kNumLayers; ++l) {
            if (is_full_layer(l)) continue;
            std::memcpy(state_bo[l].data(), checkpoint_linear_states[l].data(), kStateBytes);
            state_bo[l].sync_to_device();
        }
        current_ctx = checkpoint_ctx;
        return current_ctx;
    }

    std::unique_ptr<hybrid_engine_state> new_state() const {
        return std::make_unique<hybrid_engine_state>(48 * kStateBytes, 16 * kKvRowBytes);
    }

    int read_state(hybrid_engine_state& st, int kv_from) {
        if (kv_from < 0 || kv_from > current_ctx) return -1;
        const size_t nrows = static_cast<size_t>(current_ctx - kv_from);
        st.context_length = current_ctx;
        st.kv_from = kv_from;
        st.general_token_idx = current_ctx;
        st.state.assign(kNumLayers, buffer<bf16>());
        st.kv_k.assign(kNumLayers, buffer<bf16>());
        st.kv_v.assign(kNumLayers, buffer<bf16>());

        for (size_t l = 0; l < kNumLayers; ++l) {
            if (!is_full_layer(l)) {
                state_bo[l].sync_from_device();
                st.state[l] = buffer<bf16>(kStateBytes / 2);
                std::memcpy(st.state[l].data(), state_bo[l].data(), kStateBytes);
            } else if (nrows > 0) {
                state_bo[l].sync_range_from_device_exact(static_cast<size_t>(kv_from) * kKvRowBytes, nrows * kKvRowBytes);
                st.kv_k[l] = buffer<bf16>(nrows * 1024);
                st.kv_v[l] = buffer<bf16>(nrows * 1024);
                const auto* src = reinterpret_cast<const uint16_t*>(state_bo[l].data() + static_cast<size_t>(kv_from) * kKvRowBytes);
                auto* dk = reinterpret_cast<uint16_t*>(st.kv_k[l].data());
                auto* dv = reinterpret_cast<uint16_t*>(st.kv_v[l].data());
                for (size_t r = 0; r < nrows; ++r) {
                    std::memcpy(dk + r * 1024, src + r * 2048, 1024 * sizeof(uint16_t));
                    std::memcpy(dv + r * 1024, src + r * 2048 + 1024, 1024 * sizeof(uint16_t));
                }
            }
        }
        st.filled = true;
        return current_ctx;
    }

    int write_state_kv(const hybrid_engine_state& st) {
        if (!st.filled || st.state.size() != kNumLayers) return -1;
        if (static_cast<uint32_t>(st.context_length) > max_l) update_max_length(static_cast<uint32_t>(st.context_length));
        const size_t nrows = static_cast<size_t>(st.context_length - st.kv_from);
        if (nrows == 0) return 0;
        for (size_t l = 0; l < kNumLayers; ++l) {
            if (!is_full_layer(l)) continue;
            if (st.kv_k[l].size() < nrows * 1024 || st.kv_v[l].size() < nrows * 1024) return -1;
            auto* dst = reinterpret_cast<uint16_t*>(state_bo[l].data() + static_cast<size_t>(st.kv_from) * kKvRowBytes);
            const auto* sk = reinterpret_cast<const uint16_t*>(st.kv_k[l].data());
            const auto* sv = reinterpret_cast<const uint16_t*>(st.kv_v[l].data());
            for (size_t r = 0; r < nrows; ++r) {
                std::memcpy(dst + r * 2048, sk + r * 1024, 1024 * sizeof(uint16_t));
                std::memcpy(dst + r * 2048 + 1024, sv + r * 1024, 1024 * sizeof(uint16_t));
            }
            state_bo[l].sync_range_to_device_exact(static_cast<size_t>(st.kv_from) * kKvRowBytes, nrows * kKvRowBytes);
        }
        return 0;
    }

    int write_state(const hybrid_engine_state& st) {
        if (write_state_kv(st) != 0) return -1;
        for (size_t l = 0; l < kNumLayers; ++l) {
            if (is_full_layer(l)) continue;
            if (st.state[l].size() * 2 < kStateBytes) return -1;
            std::memcpy(state_bo[l].data(), st.state[l].data(), kStateBytes);
            state_bo[l].sync_to_device();
        }
        current_ctx = st.context_length;
        return current_ctx;
    }
};

bonsai27b_npu::bonsai27b_npu(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L)
    : _impl(new Impl(config, npu_instance, MAX_L)) {}

bonsai27b_npu::~bonsai27b_npu() { delete _impl; }

buffer<bf16> bonsai27b_npu::forward(int ids) { return _impl->forward_step(ids, true); }

buffer<bf16> bonsai27b_npu::prefill(std::vector<int>& ids, void*) { return _impl->prefill(ids); }

void bonsai27b_npu::set_context_length(int L) { _impl->current_ctx = L; }

void bonsai27b_npu::load_weights(Q4NX& q4nx) { _impl->load_weights(q4nx); }

void bonsai27b_npu::clear_context() { _impl->clear_context(); }

buffer<bf16> bonsai27b_npu::get_k_cache(int layer_idx, int idx) {
    buffer<bf16> out(1024);
    out.memset(static_cast<bf16>(0.0f));
    if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= kNumLayers || !is_full_layer(static_cast<size_t>(layer_idx))) {
        return out;
    }
    if (idx < 0 || static_cast<uint32_t>(idx) >= _impl->kv_rows_alloc) return out;
    _impl->state_bo[layer_idx].sync_range_from_device_exact(static_cast<size_t>(idx) * kKvRowBytes, kKvRowBytes);
    std::memcpy(out.data(), _impl->state_bo[layer_idx].data() + static_cast<size_t>(idx) * kKvRowBytes, 1024 * 2);
    return out;
}

buffer<bf16> bonsai27b_npu::get_v_cache(int layer_idx, int idx) {
    buffer<bf16> out(1024);
    out.memset(static_cast<bf16>(0.0f));
    if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= kNumLayers || !is_full_layer(static_cast<size_t>(layer_idx))) {
        return out;
    }
    if (idx < 0 || static_cast<uint32_t>(idx) >= _impl->kv_rows_alloc) return out;
    _impl->state_bo[layer_idx].sync_range_from_device_exact(static_cast<size_t>(idx) * kKvRowBytes, kKvRowBytes);
    std::memcpy(out.data(), _impl->state_bo[layer_idx].data() + static_cast<size_t>(idx) * kKvRowBytes + 1024 * 2, 1024 * 2);
    return out;
}

void bonsai27b_npu::update_max_length(uint32_t MAX_L) { _impl->update_max_length(MAX_L); }

int bonsai27b_npu::get_current_context_length() { return _impl->current_ctx; }

int bonsai27b_npu::checkpoint() { return _impl->checkpoint(); }

int bonsai27b_npu::restore() { return _impl->restore(); }

std::unique_ptr<hybrid_engine_state> bonsai27b_npu::new_state() const { return _impl->new_state(); }

int bonsai27b_npu::read_state(hybrid_engine_state& st, int kv_from) { return _impl->read_state(st, kv_from); }

int bonsai27b_npu::write_state(const hybrid_engine_state& st) { return _impl->write_state(st); }

int bonsai27b_npu::write_state_kv(const hybrid_engine_state& st) { return _impl->write_state_kv(st); }

extern "C" const flm_state_api* bonsai27b_npu_state_api(void* engine) {
    return hybrid_state_api<bonsai27b_npu>(engine);
}
