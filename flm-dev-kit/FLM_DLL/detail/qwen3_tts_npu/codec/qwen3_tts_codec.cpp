// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "qwen3_tts_codec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "../mapped_safetensors.hpp"
#include "nlohmann/json.hpp"

namespace qwen3_tts {

namespace {

constexpr int unit_dilations[3] = {1, 3, 9};

struct snake_param {
    std::vector<float> alpha, inv_beta;
};

struct residual_unit {
    snake_param act1, act2;
    packed_conv conv1, conv2;
    int slot = 0;
};

struct decoder_block {
    snake_param act;
    std::vector<packed_conv> phases;
    int rate = 0, cin = 0, cout = 0, slot = 0;
    residual_unit units[3];
};

struct convnext_stage {
    std::vector<packed_conv> phases;
    std::vector<float> dw_w, dw_b, norm_w, norm_b, gamma;
    packed_conv pw1, pw2;
    int slot = 0;
};

struct transformer_layer {
    std::vector<float> in_norm, post_norm, attn_scale, mlp_scale;
    packed_conv q, k, v, o, gate, up, down;
};

class tensor_reader {
public:
    explicit tensor_reader(const std::string& path) : file_(path) {}

    const std::vector<size_t>& shape(const std::string& name) const { return file_.get("decoder." + name).shape; }

    std::vector<float> get(const std::string& name) const {
        const mapped_tensor& t = file_.get("decoder." + name);
        if (t.dtype != "F32") throw std::runtime_error("codec decoder: " + name + " is " + t.dtype + ", not F32");
        std::vector<float> out(t.bytes / sizeof(float));
        std::memcpy(out.data(), t.data, t.bytes);
        return out;
    }

    packed_conv conv(const std::string& prefix, int dilation = 1) const {
        const auto& s = shape(prefix + "weight");
        const std::vector<float> w = get(prefix + "weight");
        const std::vector<float> b = file_.has("decoder." + prefix + "bias") ? get(prefix + "bias") : std::vector<float>();
        const int k = s.size() == 3 ? (int)s[2] : 1;
        return pack_conv(w.data(), b.empty() ? nullptr : b.data(), (int)s[0], (int)s[1], k, dilation);
    }

    std::vector<packed_conv> transposed(const std::string& prefix, int stride) const {
        const auto& s = shape(prefix + "weight");
        const std::vector<float> w = get(prefix + "weight");
        const std::vector<float> b = get(prefix + "bias");
        std::vector<packed_conv> phases;
        for (int p = 0; p < stride; ++p)
            phases.push_back(pack_transposed_phase(w.data(), b.data(), (int)s[0], (int)s[1], (int)s[2], stride, p));
        return phases;
    }

    snake_param snake(const std::string& prefix) const {
        snake_param p;
        p.alpha = get(prefix + "alpha");
        p.inv_beta = get(prefix + "beta");
        for (float& a : p.alpha) a = std::exp(a);
        for (float& b : p.inv_beta) b = 1.0f / (std::exp(b) + 1e-9f);
        return p;
    }

private:
    mapped_safetensors file_;
};

void history_in(const std::vector<float>& history, int C, int H, float* pad, size_t stride) {
    if (H == 0) return;
    for (int c = 0; c < C; ++c) std::memcpy(pad + (size_t)c * stride, history.data() + (size_t)c * H, sizeof(float) * H);
}

void history_out(std::vector<float>& history, int C, int H, const float* pad, size_t stride, int T) {
    if (H == 0) return;
    for (int c = 0; c < C; ++c)
        std::memcpy(history.data() + (size_t)c * H, pad + (size_t)c * stride + T, sizeof(float) * H);
}

void interleave(const float* src, int C, int T, int stride, int phase, float* dst, size_t dst_stride, int threads) {
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int c = 0; c < C; ++c) {
        const float* s = src + (size_t)c * T;
        float* d = dst + (size_t)c * dst_stride + phase;
        for (int m = 0; m < T; ++m) d[(size_t)m * stride] = s[m];
    }
}

/// QWEN3_TTS_PROF=1: milliseconds per stage of each step, to stderr
class stage_timer {
public:
    stage_timer() : on_(std::getenv("QWEN3_TTS_PROF") != nullptr), last_(clock::now()) {}
    void mark(const char* name) {
        if (!on_) return;
        const auto now = clock::now();
        std::fprintf(stderr, "%s %.2f ", name, std::chrono::duration<double, std::milli>(now - last_).count());
        last_ = now;
    }
    ~stage_timer() {
        if (on_) std::fprintf(stderr, "\n");
    }

private:
    using clock = std::chrono::steady_clock;
    bool on_;
    clock::time_point last_;
};

void add_scaled(float* x, const float* scale, const float* y, int C, int T) {
    for (int c = 0; c < C; ++c)
        for (int t = 0; t < T; ++t) x[(size_t)c * T + t] += scale[c] * y[(size_t)c * T + t];
}

}  // namespace

struct codec_decoder::weights {
    int hidden = 0, heads = 0, head_dim = 0, window = 0, codebook_dim = 0;
    float eps = 1e-5f;
    std::vector<double> inv_freq;
    std::vector<std::vector<float>> codebooks;
    packed_conv proj_first, proj_rest, pre_conv, in_proj, out_proj, dec0, final_conv;
    std::vector<float> final_norm;
    std::vector<transformer_layer> layers;
    std::vector<convnext_stage> upsample;
    std::vector<decoder_block> blocks;
    snake_param final_act;
    int pre_slot = 0, dec0_slot = 0, final_slot = 0;
    std::vector<int> slot_channels, slot_columns;
    size_t big_buffer = 0;

    int add_slot(int channels, int columns) {
        slot_channels.push_back(channels);
        slot_columns.push_back(columns);
        return (int)slot_channels.size() - 1;
    }
};

struct codec_decoder::stream {
    std::vector<std::vector<float>> history;
    std::vector<std::vector<float>> keys, values;
    std::vector<int> kv_rows;
    std::vector<float> buf[5];
    std::vector<float> res, norm, q, k, v, attn, proj, gate, up, all_k, all_v, rot_q, rot_k, cosines, sines, probs;
    bool convs_off = false;   ///< prime(): stop each step after the transformer
};

codec_decoder::codec_decoder(const std::string& dir) : w_(new weights) {
    std::ifstream config_file(dir + "/config.json");
    if (!config_file) throw std::runtime_error("codec decoder: cannot open " + dir + "/config.json");
    const nlohmann::json config = nlohmann::json::parse(config_file)["decoder_config"];
    tensor_reader r(dir + "/model.safetensors");
    weights& w = *w_;
    w.hidden = config["hidden_size"].get<int>();
    w.heads = config["num_attention_heads"].get<int>();
    w.head_dim = config["head_dim"].get<int>();
    w.window = config["sliding_window"].get<int>();
    w.eps = config["rms_norm_eps"].get<float>();
    const double theta = config["rope_theta"].get<double>();
    for (int f = 0; f < w.head_dim / 2; ++f) w.inv_freq.push_back(1.0 / std::pow(theta, 2.0 * f / w.head_dim));

    for (int g = 0; g < groups; ++g) {
        const std::string p = g == 0 ? "quantizer.rvq_first.vq.layers.0._codebook."
                                     : "quantizer.rvq_rest.vq.layers." + std::to_string(g - 1) + "._codebook.";
        std::vector<float> table = r.get(p + "embedding_sum");
        const std::vector<float> usage = r.get(p + "cluster_usage");
        const int dim = (int)(table.size() / usage.size());
        for (size_t row = 0; row < usage.size(); ++row)
            for (int c = 0; c < dim; ++c) table[row * dim + c] /= std::max(usage[row], 1e-5f);
        w.codebook_dim = dim;
        w.codebooks.push_back(std::move(table));
    }
    w.proj_first = r.conv("quantizer.rvq_first.output_proj.");
    w.proj_rest = r.conv("quantizer.rvq_rest.output_proj.");
    w.pre_conv = r.conv("pre_conv.conv.");
    w.pre_slot = w.add_slot(w.pre_conv.ci, w.pre_conv.history());

    w.in_proj = r.conv("pre_transformer.input_proj.");
    w.out_proj = r.conv("pre_transformer.output_proj.");
    w.final_norm = r.get("pre_transformer.norm.weight");
    const int layer_count = config["num_hidden_layers"].get<int>();
    for (int l = 0; l < layer_count; ++l) {
        const std::string p = "pre_transformer.layers." + std::to_string(l) + ".";
        transformer_layer layer;
        layer.in_norm = r.get(p + "input_layernorm.weight");
        layer.post_norm = r.get(p + "post_attention_layernorm.weight");
        layer.attn_scale = r.get(p + "self_attn_layer_scale.scale");
        layer.mlp_scale = r.get(p + "mlp_layer_scale.scale");
        layer.q = r.conv(p + "self_attn.q_proj.");
        layer.k = r.conv(p + "self_attn.k_proj.");
        layer.v = r.conv(p + "self_attn.v_proj.");
        layer.o = r.conv(p + "self_attn.o_proj.");
        layer.gate = r.conv(p + "mlp.gate_proj.");
        layer.up = r.conv(p + "mlp.up_proj.");
        layer.down = r.conv(p + "mlp.down_proj.");
        w.layers.push_back(std::move(layer));
    }

    for (size_t i = 0; i < config["upsampling_ratios"].size(); ++i) {
        const int ratio = config["upsampling_ratios"][i].get<int>();
        const std::string p = "upsample." + std::to_string(i) + ".";
        convnext_stage stage;
        stage.phases = r.transposed(p + "0.conv.", ratio);
        stage.dw_w = r.get(p + "1.dwconv.conv.weight");
        stage.dw_b = r.get(p + "1.dwconv.conv.bias");
        stage.norm_w = r.get(p + "1.norm.weight");
        stage.norm_b = r.get(p + "1.norm.bias");
        stage.gamma = r.get(p + "1.gamma");
        stage.pw1 = r.conv(p + "1.pwconv1.");
        stage.pw2 = r.conv(p + "1.pwconv2.");
        const int channels = (int)stage.dw_b.size();
        stage.slot = w.add_slot(channels, (int)(stage.dw_w.size() / channels) - 1);
        w.upsample.push_back(std::move(stage));
    }

    w.dec0 = r.conv("decoder.0.conv.");
    w.dec0_slot = w.add_slot(w.dec0.ci, w.dec0.history());
    const auto& rates = config["upsample_rates"];
    for (size_t b = 0; b < rates.size(); ++b) {
        const std::string p = "decoder." + std::to_string(b + 1) + ".block.";
        decoder_block block;
        block.rate = rates[b].get<int>();
        block.act = r.snake(p + "0.");
        block.phases = r.transposed(p + "1.conv.", block.rate);
        block.cin = block.phases[0].ci;
        block.cout = block.phases[0].co;
        block.slot = w.add_slot(block.cin, block.phases[0].history());
        for (int u = 0; u < 3; ++u) {
            const std::string q = p + std::to_string(u + 2) + ".";
            residual_unit& unit = block.units[u];
            unit.act1 = r.snake(q + "act1.");
            unit.act2 = r.snake(q + "act2.");
            unit.conv1 = r.conv(q + "conv1.conv.", unit_dilations[u]);
            unit.conv2 = r.conv(q + "conv2.conv.");
            unit.slot = w.add_slot(block.cout, unit.conv1.history());
        }
        w.blocks.push_back(std::move(block));
    }
    const std::string last = "decoder." + std::to_string(rates.size() + 1) + ".";
    w.final_act = r.snake(last);
    w.final_conv = r.conv("decoder." + std::to_string(rates.size() + 2) + ".conv.");
    w.final_slot = w.add_slot(w.final_conv.ci, w.final_conv.history());

    size_t biggest = 0;
    int columns = step_frames;
    for (const auto& stage : w.upsample) {
        columns *= (int)stage.phases.size();
        biggest = std::max(biggest, (size_t)stage.pw1.co * columns);
    }
    for (const auto& block : w.blocks) {
        columns *= block.rate;
        biggest = std::max(biggest, (size_t)block.cin * (columns / block.rate + 1));
        biggest = std::max(biggest, (size_t)block.cout * (columns + block.units[2].conv1.history()));
    }
    w.big_buffer = biggest + w.final_conv.ci * (size_t)(w.final_conv.history() + 16);
}

codec_decoder::~codec_decoder() = default;

void codec_decoder::stream_deleter::operator()(stream* s) const { delete s; }

codec_decoder::stream_ptr codec_decoder::new_stream() const {
    const weights& w = *w_;
    stream_ptr s(new stream);
    for (size_t i = 0; i < w.slot_channels.size(); ++i)
        s->history.emplace_back((size_t)w.slot_channels[i] * w.slot_columns[i], 0.0f);
    const int width = w.heads * w.head_dim;
    const int rows = w.window - 1 + step_frames;
    s->keys.assign(w.layers.size(), std::vector<float>((size_t)(w.window - 1) * width));
    s->values = s->keys;
    s->kv_rows.assign(w.layers.size(), 0);
    for (auto& b : s->buf) b.assign(w.big_buffer, 0.0f);
    const size_t n = step_frames;
    s->res.resize(w.hidden * n);
    s->norm.resize(w.hidden * n);
    s->proj.resize(w.hidden * n);
    for (auto* v : {&s->q, &s->k, &s->v, &s->attn, &s->gate, &s->up, &s->rot_q}) v->resize((size_t)std::max(width, w.layers[0].gate.co) * n);
    s->all_k.resize((size_t)rows * width);
    s->all_v.resize((size_t)rows * width);
    s->rot_k.resize((size_t)rows * width);
    s->cosines.resize((size_t)rows * w.head_dim / 2);
    s->sines.resize((size_t)rows * w.head_dim / 2);
    s->probs.resize((size_t)w.heads * n * rows);
    return s;
}

void codec_decoder::reset(stream& s) const {
    for (auto& h : s.history) std::fill(h.begin(), h.end(), 0.0f);
    std::fill(s.kv_rows.begin(), s.kv_rows.end(), 0);
}

void codec_decoder::push(stream& s, const int* codes, int frames, std::vector<float>& out) const {
    for (int start = 0; start < frames; start += step_frames)
        step(s, codes + (size_t)start * groups, std::min(step_frames, frames - start), out);
}

int codec_decoder::conv_reach_frames() const {
    const weights& w = *w_;
    double reach = 0.0, columns_per_frame = 1.0;
    for (const convnext_stage& stage : w.upsample) {
        reach += stage.phases[0].history() / columns_per_frame;
        columns_per_frame *= (double)stage.phases.size();
        reach += (double)(stage.dw_w.size() / stage.pw2.co - 1) / columns_per_frame;
    }
    reach += w.dec0.history() / columns_per_frame;
    for (const decoder_block& block : w.blocks) {
        reach += block.phases[0].history() / columns_per_frame;
        columns_per_frame *= block.rate;
        for (const residual_unit& unit : block.units) reach += unit.conv1.history() / columns_per_frame;
    }
    reach += w.final_conv.history() / columns_per_frame;
    return (int)std::ceil(reach);
}

void codec_decoder::prime(stream& s, const int* codes, int frames) const {
    const int tail = std::min(frames, conv_reach_frames() + 1);
    std::vector<float> unused;
    s.convs_off = true;
    push(s, codes, frames - tail, unused);
    s.convs_off = false;
    push(s, codes + (size_t)(frames - tail) * groups, tail, unused);
}

std::vector<float> codec_decoder::decode_whole(const int* codes, int frames) const {
    std::vector<float> out;
    out.reserve((size_t)frames * samples_per_frame);
    auto s = new_stream();
    push(*s, codes, frames, out);
    return out;
}

std::vector<float> codec_decoder::decode_windows(const int* codes, int frames, int window, int context) const {
    std::vector<float> out;
    out.reserve((size_t)frames * samples_per_frame);
    auto s = new_stream();
    std::vector<float> piece;
    for (int start = 0; start < frames; start += window) {
        const int stop = std::min(start + window, frames);
        const int left = start - context > 0 ? context : start;
        reset(*s);
        piece.clear();
        push(*s, codes + (size_t)(start - left) * groups, stop - start + left, piece);
        out.insert(out.end(), piece.begin() + (size_t)left * samples_per_frame, piece.end());
    }
    return out;
}

void codec_decoder::step(stream& s, const int* codes, int n, std::vector<float>& out) const {
    const weights& w = *w_;
    const int th = threads_;
    stage_timer timer;
    float* A = s.buf[0].data();
    float* B = s.buf[1].data();
    float* C = s.buf[2].data();
    float* D = s.buf[3].data();
    float* E = s.buf[4].data();

    // quantizer: the first group and the sum of the other 15, each through its output projection
    const int cd = w.codebook_dim;
    float* part_first = E;
    float* part_rest = E + (size_t)cd * n;
    std::fill(part_rest, part_rest + (size_t)cd * n, 0.0f);
    for (int t = 0; t < n; ++t) {
        const float* row = w.codebooks[0].data() + (size_t)codes[t * groups] * cd;
        for (int c = 0; c < cd; ++c) part_first[(size_t)c * n + t] = row[c];
    }
    for (int g = 1; g < groups; ++g)
        for (int t = 0; t < n; ++t) {
            const float* row = w.codebooks[(size_t)g].data() + (size_t)codes[t * groups + g] * cd;
            for (int c = 0; c < cd; ++c) part_rest[(size_t)c * n + t] += row[c];
        }
    int H = w.pre_conv.history();
    size_t stride = (size_t)H + n;
    history_in(s.history[(size_t)w.pre_slot], w.pre_conv.ci, H, B, stride);
    conv_run(w.proj_first, part_first, n, n, B + H, stride, false, th);
    conv_run(w.proj_rest, part_rest, n, n, B + H, stride, true, th);
    history_out(s.history[(size_t)w.pre_slot], w.pre_conv.ci, H, B, stride, n);
    conv_run(w.pre_conv, B + H, stride, n, A, n, false, th);
    timer.mark("quantizer");

    // transformer over the n new positions (sliding window: the last window - 1 keys and values are kept)
    const int width = w.heads * w.head_dim;
    const int half = w.head_dim / 2;
    float* res = s.res.data();
    conv_run(w.in_proj, A, n, n, res, n, false, th);
    for (size_t l = 0; l < w.layers.size(); ++l) {
        const transformer_layer& layer = w.layers[l];
        rms_norm_columns(res, n, w.hidden, n, layer.in_norm.data(), w.eps, s.norm.data(), n, th);
        conv_run(layer.q, s.norm.data(), n, n, s.q.data(), n, false, th);
        conv_run(layer.k, s.norm.data(), n, n, s.k.data(), n, false, th);
        conv_run(layer.v, s.norm.data(), n, n, s.v.data(), n, false, th);

        const int kept = s.kv_rows[l];
        const int total = kept + n;
        std::copy(s.keys[l].begin(), s.keys[l].begin() + (size_t)kept * width, s.all_k.begin());
        std::copy(s.values[l].begin(), s.values[l].begin() + (size_t)kept * width, s.all_v.begin());
        for (int t = 0; t < n; ++t)
            for (int c = 0; c < width; ++c) {
                s.all_k[(size_t)(kept + t) * width + c] = s.k[(size_t)c * n + t];
                s.all_v[(size_t)(kept + t) * width + c] = s.v[(size_t)c * n + t];
            }
        for (int pos = 0; pos < total; ++pos)
            for (int f = 0; f < half; ++f) {
                const double angle = pos * w.inv_freq[(size_t)f];
                s.cosines[(size_t)pos * half + f] = (float)std::cos(angle);
                s.sines[(size_t)pos * half + f] = (float)std::sin(angle);
            }
        auto rotate = [&](const float* x, size_t x_step, int pos, float* y) {
            const float* cs = s.cosines.data() + (size_t)pos * half;
            const float* sn = s.sines.data() + (size_t)pos * half;
            for (int h = 0; h < w.heads; ++h)
                for (int f = 0; f < half; ++f) {
                    const float x1 = x[(size_t)(h * w.head_dim + f) * x_step];
                    const float x2 = x[(size_t)(h * w.head_dim + f + half) * x_step];
                    y[h * w.head_dim + f] = x1 * cs[f] - x2 * sn[f];
                    y[h * w.head_dim + f + half] = x2 * cs[f] + x1 * sn[f];
                }
        };
        for (int j = 0; j < total; ++j) rotate(s.all_k.data() + (size_t)j * width, 1, j, s.rot_k.data() + (size_t)j * width);
        for (int t = 0; t < n; ++t) rotate(s.q.data() + t, n, kept + t, s.rot_q.data() + (size_t)t * width);

        const float scale = 1.0f / std::sqrt((float)w.head_dim);
        const int pairs = w.heads * n;
#pragma omp parallel for schedule(static) num_threads(th)
        for (int index = 0; index < pairs; ++index) {
            const int h = index / n, t = index % n;
            const int query = kept + t;
            const int first = std::max(0, query - (w.window - 1));
            const float* qv = s.rot_q.data() + (size_t)t * width + h * w.head_dim;
            float* p = s.probs.data() + (size_t)index * (w.window - 1 + step_frames);
            float top = -INFINITY;
            for (int j = first; j <= query; ++j) {
                const float* kv = s.rot_k.data() + (size_t)j * width + h * w.head_dim;
                float dot = 0;
                for (int d = 0; d < w.head_dim; ++d) dot += qv[d] * kv[d];
                p[j - first] = dot * scale;
                top = std::max(top, p[j - first]);
            }
            float sum = 0;
            for (int j = first; j <= query; ++j) {
                p[j - first] = std::exp(p[j - first] - top);
                sum += p[j - first];
            }
            for (int d = 0; d < w.head_dim; ++d) {
                float acc = 0;
                for (int j = first; j <= query; ++j) acc += p[j - first] * s.all_v[(size_t)j * width + h * w.head_dim + d];
                s.attn[(size_t)(h * w.head_dim + d) * n + t] = acc / sum;
            }
        }
        const int keep = std::min(w.window - 1, total);
        std::copy(s.all_k.begin() + (size_t)(total - keep) * width, s.all_k.begin() + (size_t)total * width, s.keys[l].begin());
        std::copy(s.all_v.begin() + (size_t)(total - keep) * width, s.all_v.begin() + (size_t)total * width, s.values[l].begin());
        s.kv_rows[l] = keep;

        conv_run(layer.o, s.attn.data(), n, n, s.proj.data(), n, false, th);
        add_scaled(res, layer.attn_scale.data(), s.proj.data(), w.hidden, n);
        rms_norm_columns(res, n, w.hidden, n, layer.post_norm.data(), w.eps, s.norm.data(), n, th);
        conv_run(layer.gate, s.norm.data(), n, n, s.gate.data(), n, false, th);
        conv_run(layer.up, s.norm.data(), n, n, s.up.data(), n, false, th);
        const size_t inner = (size_t)layer.gate.co * n;
        for (size_t i = 0; i < inner; ++i) {
            const float g = s.gate[i];
            s.gate[i] = g / (1.0f + std::exp(-g)) * s.up[i];
        }
        conv_run(layer.down, s.gate.data(), n, n, s.proj.data(), n, false, th);
        add_scaled(res, layer.mlp_scale.data(), s.proj.data(), w.hidden, n);
    }
    rms_norm_columns(res, n, w.hidden, n, w.final_norm.data(), w.eps, s.norm.data(), n, th);
    conv_run(w.out_proj, s.norm.data(), n, n, C, n, false, th);
    timer.mark("transformer");
    if (s.convs_off) return;

    // upsampling: transposed conv, then a ConvNeXt block (causal depthwise conv, LayerNorm, GELU MLP, gamma, residual)
    float* current = C;
    float* spare = A;
    int T = n;
    for (size_t i = 0; i < w.upsample.size(); ++i) {
        const convnext_stage& stage = w.upsample[i];
        const int channels = stage.pw2.co;
        const int ratio = (int)stage.phases.size();
        const int T2 = T * ratio;
        const int K = (int)(stage.dw_w.size() / channels);
        H = K - 1;
        stride = (size_t)H + T2;
        history_in(s.history[(size_t)stage.slot], channels, H, B, stride);
        for (int p = 0; p < ratio; ++p) {
            conv_run(stage.phases[(size_t)p], current, T, T, D, T, false, th);
            interleave(D, channels, T, ratio, p, B + H, stride, th);
        }
        history_out(s.history[(size_t)stage.slot], channels, H, B, stride, T2);
        depthwise_run(stage.dw_w.data(), stage.dw_b.data(), channels, K, B + H, stride, T2, E, T2, th);
        layer_norm_columns(E, T2, channels, T2, stage.norm_w.data(), stage.norm_b.data(), 1e-6f, th);
        conv_run(stage.pw1, E, T2, T2, D, T2, false, th);
        const int inner = stage.pw1.co;
#pragma omp parallel for schedule(static) num_threads(th)
        for (int c = 0; c < inner; ++c)
            for (int t = 0; t < T2; ++t) {
                float& x = D[(size_t)c * T2 + t];
                x = 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752440f));
            }
        conv_run(stage.pw2, D, T2, T2, E, T2, false, th);
        const bool to_decoder = i + 1 == w.upsample.size();
        const int next_h = to_decoder ? w.dec0.history() : 0;
        const size_t next_stride = (size_t)next_h + T2;
        float* next = spare;
        for (int c = 0; c < channels; ++c)
            for (int t = 0; t < T2; ++t)
                next[(size_t)c * next_stride + next_h + t] =
                    B[(size_t)c * stride + H + t] + stage.gamma[(size_t)c] * E[(size_t)c * T2 + t];
        std::swap(current, spare);
        T = T2;
        timer.mark("upsample");
    }

    // decoder.0: causal conv into the decoder blocks' width
    H = w.dec0.history();
    stride = (size_t)H + T;
    history_in(s.history[(size_t)w.dec0_slot], w.dec0.ci, H, current, stride);
    history_out(s.history[(size_t)w.dec0_slot], w.dec0.ci, H, current, stride, T);
    conv_run(w.dec0, current + H, stride, T, spare, T, false, th);
    std::swap(current, spare);
    timer.mark("decoder0");

    // decoder blocks: SnakeBeta, transposed conv (x rate), three residual units (dilations 1, 3, 9)
    for (const decoder_block& block : w.blocks) {
        H = block.phases[0].history();
        stride = (size_t)H + T;
        history_in(s.history[(size_t)block.slot], block.cin, H, B, stride);
        snake_run(block.act.alpha.data(), block.act.inv_beta.data(), block.cin, current, T, T, B + H, stride, th);
        history_out(s.history[(size_t)block.slot], block.cin, H, B, stride, T);
        const int T2 = T * block.rate;
        for (int p = 0; p < block.rate; ++p) {
            conv_run(block.phases[(size_t)p], B + H, stride, T, D, T, false, th);
            interleave(D, block.cout, T, block.rate, p, spare, T2, th);
        }
        std::swap(current, spare);
        T = T2;
        timer.mark("block_up");
        for (const residual_unit& unit : block.units) {
            H = unit.conv1.history();
            stride = (size_t)H + T;
            history_in(s.history[(size_t)unit.slot], block.cout, H, B, stride);
            snake_run(unit.act1.alpha.data(), unit.act1.inv_beta.data(), block.cout, current, T, T, B + H, stride, th);
            history_out(s.history[(size_t)unit.slot], block.cout, H, B, stride, T);
            conv_run(unit.conv1, B + H, stride, T, E, T, false, th);
            snake_run(unit.act2.alpha.data(), unit.act2.inv_beta.data(), block.cout, E, T, T, E, T, th);
            conv_run(unit.conv2, E, T, T, current, T, true, th);
        }
        timer.mark("block_units");
    }

    // last SnakeBeta and the conv to one channel, clamped to [-1, 1]
    H = w.final_conv.history();
    stride = (size_t)H + T;
    history_in(s.history[(size_t)w.final_slot], w.final_conv.ci, H, B, stride);
    snake_run(w.final_act.alpha.data(), w.final_act.inv_beta.data(), w.final_conv.ci, current, T, T, B + H, stride, th);
    history_out(s.history[(size_t)w.final_slot], w.final_conv.ci, H, B, stride, T);
    conv_run(w.final_conv, B + H, stride, T, D, T, false, th);
    const size_t base = out.size();
    out.resize(base + (size_t)T);
    for (int t = 0; t < T; ++t) out[base + t] = std::min(1.0f, std::max(-1.0f, D[t]));
    timer.mark("final");
}

}  // namespace qwen3_tts
