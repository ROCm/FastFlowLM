// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "qwen3_tts_npu_cp.hpp"

#include <filesystem>
#include <stdexcept>
#include <vector>

#include "../cpu/qwen3_tts_cpu_math.hpp"
#include "qwen3_tts_npu_decode.hpp"

namespace qwen3_tts::npu {

namespace {

constexpr int groups = 15;
constexpr int positions = groups + 1;

class npu_code_predictor : public code_predictor_part {
public:
    npu_code_predictor(npu_xclbin_manager* npu, const cp_options& o, const mapped_safetensors& model, const dims& d)
        : d_(d), lay_(make_layout(d, false)), seq_(d, lay_, positions, cp_rtp()), threads_(o.threads),
          mu_(o.npu_mu ? *o.npu_mu : own_mu_) {
        mgr_ = npu->register_xclbin((std::filesystem::path(o.xclbin_dir) / "cp.xclbin").string());
        for (int p = 0; p < positions; ++p) {
            rtp_[p] = mgr_->create_app();
            layer_[p] = mgr_->create_app();
            seq_.rtp(rtp_[p].seq(), (uint32_t)p + 1);
            seq_.layer(layer_[p].seq(), (uint32_t)p + 1);
        }
        head_ = mgr_->create_app();
        seq_.lm_head(head_.seq());
        load(model);
        build_runlists();
    }

    const char* where() const override { return "npu"; }
    void set_threads(int n) override { threads_ = n > 0 ? n : 1; }

    /// Submission 0 runs position 0 (the projected talker row, in x) and position 1 (code 0's input row, in x2), then
    /// head 0; submission s runs position s + 1 and head s. The host picks each code between submissions.
    void frame(const float* talker_hidden, int code0, const std::function<int(int, const float*)>& pick,
               int* codes15) override {
        std::lock_guard<std::mutex> lock(mu_);
        cpu::matmul(talker_hidden, 1, projection_, projected_.data(), threads_);
        uint16_t* x = (uint16_t*)x_.data();
        for (uint32_t c = 0; c < d_.D; ++c) x[c] = to_bf16(projected_[c] + projection_bias_[c]);
        x_.sync_to_device();
        clear_cache();
        int code = code0;
        for (int g = 1; g <= groups; ++g) {
            input_row(g - 1, code);
            subs_[g - 1].execute();
            subs_[g - 1].wait();
            logits_.sync_from_device();
            const uint16_t* y = (const uint16_t*)logits_.data();
            for (uint32_t i = 0; i < d_.vocab; ++i) logit_row_[i] = bf16f(y[i]);
            code = pick(g, logit_row_.data());
            codes15[g - 1] = code;
        }
    }

private:
    static rtp_addresses cp_rtp() {
        rtp_addresses a;
        a.rms = 51200;
        return a;
    }

    void load(const mapped_safetensors& model) {
        const std::string base = "code_predictor.model.";
        auto weight = [&](const std::string& name, bool) -> const mapped_tensor& {
            if (!model.has(name)) throw std::runtime_error("qwen3_tts: " + name + " missing (model.q4nx)");
            return model.get(name);
        };
        auto bf16_vector = [&](const std::string& name, size_t n) {
            const mapped_tensor& t = model.get(name);
            if (t.dtype != "BF16" || t.bytes != n * 2) throw std::runtime_error("qwen3_tts: " + name + " has an unexpected shape");
            return (const uint16_t*)t.data;
        };
        for (uint32_t l = 0; l < d_.layers; ++l) {
            const std::string p = base + "layers." + std::to_string(l) + ".";
            proj_.push_back(head_.create_bo_buffer<u8>(lay_.total));
            pack_layer(proj_[l].data(), lay_, p, weight);
            proj_[l].sync_to_device();
            rms_.push_back(head_.create_bo_buffer<bf16>(2 * d_.D));
            std::memcpy((void*)rms_[l].data(), bf16_vector(p + "input_layernorm.weight", d_.D), d_.D * 2);
            std::memcpy((uint16_t*)rms_[l].data() + d_.D, bf16_vector(p + "post_attention_layernorm.weight", d_.D), d_.D * 2);
            rms_[l].sync_to_device();
            kv_.push_back(head_.create_bo_buffer<bf16>(seq_.kv_elems()));
            const uint16_t* q_norm = bf16_vector(p + "self_attn.q_norm.weight", d_.DH);
            const uint16_t* k_norm = bf16_vector(p + "self_attn.k_norm.weight", d_.DH);
            std::vector<float> c(d_.DH), s(d_.DH);
            for (int pos = 0; pos < positions; ++pos) {
                rope_rms_[pos].push_back(head_.create_bo_buffer<bf16>(3 * d_.DH));
                uint16_t* r = (uint16_t*)rope_rms_[pos][l].data();
                cpu::rope_table(pos, (int)d_.DH, d_.theta, c.data(), s.data());
                for (uint32_t j = 0; j < d_.DH / 2; ++j) {
                    r[j] = to_bf16(c[j]);
                    r[j + d_.DH / 2] = to_bf16(s[j]);
                }
                std::memcpy(r + d_.DH, q_norm, d_.DH * 2);
                std::memcpy(r + 2 * d_.DH, k_norm, d_.DH * 2);
                rope_rms_[pos][l].sync_to_device();
            }
        }
        final_rms_ = head_.create_bo_buffer<bf16>(d_.D);
        std::memcpy((void*)final_rms_.data(), bf16_vector(base + "norm.weight", d_.D), d_.D * 2);
        final_rms_.sync_to_device();
        for (int g = 0; g < groups; ++g) {
            head_w_.push_back(head_.create_bo_buffer<u8>(seq_.head.bytes()));
            pack_units(head_w_[g].data(), weight("code_predictor.lm_head." + std::to_string(g) + ".weight", false), false, Q80_BLOCK,
                       (int)(d_.vocab_padded / ROW_BLOCK));
            head_w_[g].sync_to_device();
            const mapped_tensor& t = model.get("code_predictor.input_embedding." + std::to_string(g) + ".weight");
            if (t.dtype != "BF16" || t.shape.size() != 2 || t.shape[1] != d_.D)
                throw std::runtime_error("qwen3_tts: code_predictor.input_embedding." + std::to_string(g) + " has an unexpected shape");
            inputs_[g] = {(const uint16_t*)t.data, (int)t.shape[0]};
        }
        projection_ = cpu::load_matrix(model.get("code_predictor.small_to_mtp_projection.weight"), threads_);
        if (projection_.rows != (int)d_.D) throw std::runtime_error("qwen3_tts: small_to_mtp_projection has an unexpected shape");
        projection_bias_ = cpu::load_vector(model.get("code_predictor.small_to_mtp_projection.bias"));
        x_ = head_.create_bo_buffer<bf16>(d_.D);
        x2_ = head_.create_bo_buffer<bf16>(d_.D);
        logits_ = head_.create_bo_buffer<bf16>(d_.vocab_padded);
        projected_.resize(d_.D);
        logit_row_.resize(d_.vocab);
    }

    void build_runlists() {
        auto add_position = [&](flm_rt::runlist& rl, int p, buffer<bf16>& x) {
            rl.add(rtp_[p].create_run());
            for (uint32_t l = 0; l < d_.layers; ++l) rl.add(layer_[p].create_run(x, proj_[l], rms_[l], rope_rms_[p][l], kv_[l]));
        };
        for (int s = 0; s < groups; ++s) {
            subs_[s] = mgr_->create_runlist();
            if (s == 0) add_position(subs_[s], 0, x_);
            add_position(subs_[s], s + 1, x2_);
            subs_[s].add(head_.create_run(logits_, head_w_[s], x2_, final_rms_));
        }
    }

    /// The attention reads whole 16-row chunks, so the rows a frame has not written yet must not hold the last frame's.
    void clear_cache() {
        for (auto& kv : kv_) {
            std::memset(kv.data(), 0, seq_.kv_elems() * sizeof(bf16));
            kv.sync_to_device();
        }
    }

    void input_row(int table, int code) {
        const table_ref& t = inputs_[table];
        if (code < 0 || code >= t.rows) throw std::invalid_argument("qwen3_tts: code " + std::to_string(code) + " out of range");
        std::memcpy(x2_.data(), t.data + (size_t)code * d_.D, d_.D * sizeof(uint16_t));
        x2_.sync_to_device();
    }

    struct table_ref {
        const uint16_t* data = nullptr;
        int rows = 0;
    };

    dims d_;
    layer_layout lay_;
    sequences seq_;
    int threads_ = 1;
    std::mutex own_mu_;
    std::mutex& mu_;
    npu_app_manager* mgr_ = nullptr;
    npu_app rtp_[positions], layer_[positions], head_;
    flm_rt::runlist subs_[groups];
    std::vector<buffer<u8>> proj_, head_w_;
    std::vector<buffer<bf16>> rms_, kv_, rope_rms_[positions];
    buffer<bf16> x_, x2_, logits_, final_rms_;
    table_ref inputs_[groups];
    cpu::bf16_matrix projection_;
    std::vector<float> projection_bias_, projected_, logit_row_;
};

}  // namespace

std::unique_ptr<code_predictor_part> make_code_predictor(npu_xclbin_manager* npu, const cp_options& options,
                                                         const mapped_safetensors& model, const nlohmann::json& talker,
                                                         std::string& why) {
    if (!npu) {
        why = "no NPU device";
        return nullptr;
    }
    if (npu->is_preemption_enabled()) {
        why = "preemption is on (the code predictor needs runlists)";
        return nullptr;
    }
    if (!std::filesystem::exists(std::filesystem::path(options.xclbin_dir) / "cp.xclbin")) {
        why = "cp.xclbin not found in " + options.xclbin_dir;
        return nullptr;
    }
    const nlohmann::json& c = talker.at("code_predictor_config");
    dims d;
    d.layers = c.at("num_hidden_layers").get<uint32_t>();
    d.D = c.at("hidden_size").get<uint32_t>();
    d.DH = c.at("head_dim").get<uint32_t>();
    d.H = c.at("num_attention_heads").get<uint32_t>();
    d.KVH = c.at("num_key_value_heads").get<uint32_t>();
    d.I = c.at("intermediate_size").get<uint32_t>();
    d.vocab = c.at("vocab_size").get<uint32_t>();
    d.eps = c.at("rms_norm_eps").get<float>();
    d.theta = c.at("rope_theta").get<double>();
    d.DQ = d.H * d.DH;
    d.DK = d.KVH * d.DH;
    d.vocab_padded = (d.vocab + d.D - 1) / d.D * d.D;
    if (d.D != 1024 || d.DH != 128 || d.KVH != 8 || d.H != 16 || d.I != 3072 || d.vocab != 2048 ||
        c.value("num_code_groups", groups + 1) != groups + 1) {
        why = "the code predictor's shape is not the one cp.xclbin is built for";
        return nullptr;
    }
    return std::make_unique<npu_code_predictor>(npu, options, model, d);
}

}  // namespace qwen3_tts::npu
