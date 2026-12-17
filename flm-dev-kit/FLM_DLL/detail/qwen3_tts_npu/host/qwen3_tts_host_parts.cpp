// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "qwen3_tts_host_parts.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "qwen3_tts_host_stack.hpp"

namespace qwen3_tts::host {

namespace {

stack_config read_config(const nlohmann::json& j) {
    stack_config c;
    c.layers = j.at("num_hidden_layers").get<int>();
    c.hidden = j.at("hidden_size").get<int>();
    c.heads = j.at("num_attention_heads").get<int>();
    c.kv_heads = j.at("num_key_value_heads").get<int>();
    c.head_dim = j.at("head_dim").get<int>();
    c.intermediate = j.at("intermediate_size").get<int>();
    c.eps = j.at("rms_norm_eps").get<float>();
    c.rope_theta = j.at("rope_theta").get<double>();
    return c;
}

void check_shape(const bf16_matrix& m, int rows, int cols, const std::string& name) {
    if (m.rows != rows || m.cols != cols)
        throw std::runtime_error("qwen3_tts: " + name + " is " + std::to_string(m.rows) + " x " + std::to_string(m.cols) +
                                 ", expected " + std::to_string(rows) + " x " + std::to_string(cols));
}

/// the layers under prefix ("model." or "code_predictor.model."); a projection comes from q41 when it is there
decoder_stack load_stack(const stack_config& c, const std::string& prefix, const mapped_safetensors& model,
                         const mapped_safetensors* q41, int threads) {
    auto matrix = [&](const std::string& name, int rows, int cols) {
        const mapped_safetensors& file = (q41 && q41->has(name)) ? *q41 : model;
        bf16_matrix m = load_matrix(file.get(name), threads);
        check_shape(m, rows, cols, name);
        return m;
    };
    auto vector = [&](const std::string& name) { return load_vector(model.get(name)); };
    std::vector<layer_weights> layers((size_t)c.layers);
    const int q_rows = c.heads * c.head_dim, kv_rows = c.kv_heads * c.head_dim;
    for (int l = 0; l < c.layers; ++l) {
        const std::string p = prefix + "layers." + std::to_string(l) + ".";
        layer_weights& w = layers[(size_t)l];
        w.q = matrix(p + "self_attn.q_proj.weight", q_rows, c.hidden);
        w.k = matrix(p + "self_attn.k_proj.weight", kv_rows, c.hidden);
        w.v = matrix(p + "self_attn.v_proj.weight", kv_rows, c.hidden);
        w.o = matrix(p + "self_attn.o_proj.weight", c.hidden, q_rows);
        w.gate = matrix(p + "mlp.gate_proj.weight", c.intermediate, c.hidden);
        w.up = matrix(p + "mlp.up_proj.weight", c.intermediate, c.hidden);
        w.down = matrix(p + "mlp.down_proj.weight", c.hidden, c.intermediate);
        w.input_norm = vector(p + "input_layernorm.weight");
        w.post_norm = vector(p + "post_attention_layernorm.weight");
        w.q_norm = vector(p + "self_attn.q_norm.weight");
        w.k_norm = vector(p + "self_attn.k_norm.weight");
    }
    decoder_stack stack(c, std::move(layers), vector(prefix + "norm.weight"));
    stack.set_threads(threads);
    return stack;
}

class host_talker : public talker_part {
public:
    host_talker(const mapped_safetensors& model, const mapped_safetensors* q41, const nlohmann::json& config, int threads)
        : stack_(load_stack(read_config(config), "model.", model, q41, threads)) {
        const int vocab = config.at("vocab_size").get<int>();
        head_ = load_matrix(model.get("lm_head.weight"), threads);
        check_shape(head_, vocab, stack_.config().hidden, "lm_head.weight");
    }
    const char* where() const override { return "host"; }
    void set_threads(int n) override { stack_.set_threads(n); }
    void reset() override { stack_.reset(); }
    int position() const override { return stack_.position(); }

    void prefill(const float* rows, int count, float* hidden, float* logits) override {
        const size_t D = (size_t)stack_.config().hidden;
        out_.resize((size_t)count * D);
        stack_.forward(rows, count, out_.data());
        std::copy(out_.end() - (ptrdiff_t)D, out_.end(), hidden);
        matmul(hidden, 1, head_, logits, stack_.threads());
    }
    void step(const float* row, float* hidden, float* logits) override {
        stack_.forward(row, 1, hidden);
        matmul(hidden, 1, head_, logits, stack_.threads());
    }

private:
    decoder_stack stack_;
    bf16_matrix head_;
    std::vector<float> out_;
};

class host_code_predictor : public code_predictor_part {
public:
    static constexpr int groups = 15;

    host_code_predictor(const mapped_safetensors& model, const nlohmann::json& talker_config, int threads)
        : stack_(load_stack(read_config(talker_config.at("code_predictor_config")), "code_predictor.model.", model,
                            nullptr, threads)) {
        const int D = stack_.config().hidden;
        const int talker_hidden = talker_config.at("hidden_size").get<int>();
        const int vocab = talker_config.at("code_predictor_config").at("vocab_size").get<int>();
        projection_ = load_matrix(model.get("code_predictor.small_to_mtp_projection.weight"), threads);
        check_shape(projection_, D, talker_hidden, "small_to_mtp_projection.weight");
        projection_bias_ = load_vector(model.get("code_predictor.small_to_mtp_projection.bias"));
        for (int g = 0; g < groups; ++g) {
            const std::string i = std::to_string(g);
            inputs_[g] = load_matrix(model.get("code_predictor.input_embedding." + i + ".weight"), threads);
            heads_[g] = load_matrix(model.get("code_predictor.lm_head." + i + ".weight"), threads);
            check_shape(heads_[g], vocab, D, "code_predictor.lm_head." + i + ".weight");
            if (inputs_[g].cols != D) throw std::runtime_error("qwen3_tts: code_predictor.input_embedding width != hidden");
        }
        x_.resize((size_t)D);
        hidden_.resize((size_t)D);
        logits_.resize((size_t)vocab);
    }
    const char* where() const override { return "host"; }
    void set_threads(int n) override { stack_.set_threads(n); }

    /// position 0: the projected talker row; position g (1..15): the folded input row of code g - 1, whose
    /// output gives code g through head g - 1
    void frame(const float* talker_hidden, int code0, const std::function<int(int, const float*)>& pick,
               int* codes15) override {
        const int D = stack_.config().hidden;
        stack_.reset();
        matmul(talker_hidden, 1, projection_, x_.data(), stack_.threads());
        for (int c = 0; c < D; ++c) x_[(size_t)c] += projection_bias_[(size_t)c];
        stack_.forward(x_.data(), 1, hidden_.data());
        int code = code0;
        for (int g = 1; g <= groups; ++g) {
            input_row(g - 1, code);
            stack_.forward(x_.data(), 1, hidden_.data());
            matmul(hidden_.data(), 1, heads_[g - 1], logits_.data(), stack_.threads());
            code = pick(g, logits_.data());
            codes15[g - 1] = code;
        }
    }

private:
    void input_row(int table, int code) {
        const bf16_matrix& t = inputs_[table];
        if (code < 0 || code >= t.rows) throw std::invalid_argument("qwen3_tts: code " + std::to_string(code) + " out of range");
        const uint16_t* src = t.row(code);
        for (int c = 0; c < t.cols; ++c) x_[(size_t)c] = bf16_to_float(src[c]);
    }

    decoder_stack stack_;
    bf16_matrix projection_;
    std::vector<float> projection_bias_;
    bf16_matrix inputs_[groups], heads_[groups];
    std::vector<float> x_, hidden_, logits_;
};

}  // namespace

std::unique_ptr<talker_part> make_talker(const mapped_safetensors& model, const mapped_safetensors* q41,
                                         const nlohmann::json& talker_config, int threads) {
    return std::make_unique<host_talker>(model, q41, talker_config, threads);
}

std::unique_ptr<code_predictor_part> make_code_predictor(const mapped_safetensors& model,
                                                         const nlohmann::json& talker_config, int threads) {
    return std::make_unique<host_code_predictor>(model, talker_config, threads);
}

}  // namespace qwen3_tts::host
