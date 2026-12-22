// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "qwen3_tts_codec_encoder.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

#include "nlohmann/json.hpp"

namespace qwen3_tts {

namespace {

const std::string E = "encoder.";

float dot64(const float* a, const float* b) {
    __m512 acc = _mm512_mul_ps(_mm512_loadu_ps(a), _mm512_loadu_ps(b));
    for (int i = 16; i < 64; i += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
    return _mm512_reduce_add_ps(acc);
}

/// a stack of 1x1 convs (Linear layers) packed as one conv: rows of each weight in turn
packed_conv linear_from(const mapped_safetensors& file, const std::vector<std::string>& names) {
    std::vector<float> w;
    int rows = 0, cols = 0;
    for (const std::string& name : names) {
        const mapped_tensor& t = file.get(name);
        cols = (int)t.shape[1];
        rows += (int)t.shape[0];
        const std::vector<float> part = tensor_f32(t);
        w.insert(w.end(), part.begin(), part.end());
    }
    return pack_conv(w.data(), nullptr, rows, cols, 1, 1);
}

struct codebook {
    int size = 0, dim = 0;
    std::vector<float> embed;     // [size][dim] = embed_sum / max(cluster_usage, 1e-5)
    std::vector<double> norm2;    // |embed|^2 per entry
};

codebook codebook_from(const mapped_safetensors& file, const std::string& prefix) {
    const mapped_tensor& sum = file.get(prefix + "embed_sum");
    const std::vector<float> s = tensor_f32(sum);
    const std::vector<float> usage = tensor_f32(file.get(prefix + "cluster_usage"));
    codebook c;
    c.size = (int)sum.shape[0];
    c.dim = (int)sum.shape[1];
    c.embed.resize(s.size());
    c.norm2.resize(c.size);
    for (int i = 0; i < c.size; ++i) {
        const float u = std::max(usage[(size_t)i], 1e-5f);
        double n2 = 0.0;
        for (int d = 0; d < c.dim; ++d) {
            const float e = s[(size_t)i * c.dim + d] / u;
            c.embed[(size_t)i * c.dim + d] = e;
            n2 += (double)e * e;
        }
        c.norm2[(size_t)i] = n2;
    }
    return c;
}

/// the nearest entry by Euclidean distance (|e|^2 - 2 x.e, summed in double)
int nearest(const codebook& c, const float* x) {
    int best = 0;
    double best_d = 0.0;
    for (int i = 0; i < c.size; ++i) {
        const float* e = &c.embed[(size_t)i * c.dim];
        double xe = 0.0;
        for (int d = 0; d < c.dim; ++d) xe += (double)x[d] * e[d];
        const double dist = c.norm2[(size_t)i] - 2.0 * xe;
        if (i == 0 || dist < best_d) {
            best_d = dist;
            best = i;
        }
    }
    return best;
}

}  // namespace

struct codec_encoder::weights {
    struct resnet {
        packed_conv conv3, conv1;
    };
    struct layer {
        std::vector<float> ln1_w, ln1_b, ln2_w, ln2_b, attn_scale, mlp_scale;
        packed_conv qkv, o, fc1, fc2;
    };
    packed_conv first;
    resnet res[4];
    strided_conv down[4];
    packed_conv last;
    std::vector<layer> layers;
    int heads = 8, head_dim = 64;
    float eps = 1e-5f;
    double theta = 10000.0;
    strided_conv downsample;
    packed_conv proj_semantic, proj_acoustic;
    std::vector<codebook> books;   // semantic, then acoustic 0..14
};

codec_encoder::codec_encoder(const std::string& dir)
    : file_(new mapped_safetensors(dir + "/model.safetensors")), w_(new weights) {
    const mapped_safetensors& f = *file_;
    weights& w = *w_;
    std::ifstream cf(dir + "/config.json");
    if (!cf) throw std::runtime_error("qwen3_tts: no " + dir + "/config.json");
    const nlohmann::json enc = nlohmann::json::parse(cf).at("encoder_config");
    w.heads = enc.at("num_attention_heads").get<int>();
    w.head_dim = enc.at("head_dim").get<int>();
    w.eps = enc.at("norm_eps").get<float>();
    w.theta = enc.at("rope_theta").get<double>();
    if (w.head_dim != 64 || enc.at("num_key_value_heads").get<int>() != w.heads || enc.at("hidden_act") != "gelu" ||
        enc.at("use_conv_shortcut").get<bool>() || enc.at("num_residual_layers").get<int>() != 1 ||
        enc.at("upsampling_ratios") != nlohmann::json::array({8, 6, 5, 4}))
        throw std::runtime_error("qwen3_tts: codec encoder config differs from the one this port was written for");

    const std::string conv = E + "encoder.layers.";
    w.first = conv_from(f, conv + "0.conv.");
    for (int b = 0; b < 4; ++b) {
        const int at = 1 + 3 * b;
        w.res[b].conv3 = conv_from(f, conv + std::to_string(at) + ".block.1.conv.");
        w.res[b].conv1 = conv_from(f, conv + std::to_string(at) + ".block.3.conv.");
        w.down[b] = strided_conv_from(f, conv + std::to_string(at + 2) + ".conv.", true);
    }
    w.last = conv_from(f, conv + "14.conv.");

    const int n = enc.at("num_hidden_layers").get<int>();
    for (int i = 0; i < n; ++i) {
        const std::string p = E + "encoder_transformer.layers." + std::to_string(i) + ".";
        weights::layer l;
        l.ln1_w = tensor_f32(f.get(p + "input_layernorm.weight"));
        l.ln1_b = tensor_f32(f.get(p + "input_layernorm.bias"));
        l.ln2_w = tensor_f32(f.get(p + "post_attention_layernorm.weight"));
        l.ln2_b = tensor_f32(f.get(p + "post_attention_layernorm.bias"));
        l.attn_scale = tensor_f32(f.get(p + "self_attn_layer_scale.scale"));
        l.mlp_scale = tensor_f32(f.get(p + "mlp_layer_scale.scale"));
        l.qkv = linear_from(f, {p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"});
        l.o = linear_from(f, {p + "self_attn.o_proj.weight"});
        l.fc1 = linear_from(f, {p + "mlp.fc1.weight"});
        l.fc2 = linear_from(f, {p + "mlp.fc2.weight"});
        w.layers.push_back(std::move(l));
    }
    w.downsample = strided_conv_from(f, E + "downsample.conv.", false);
    const std::string q = E + "quantizer.";
    w.proj_semantic = linear_from(f, {q + "semantic_residual_vector_quantizer.input_proj.weight"});
    w.proj_acoustic = linear_from(f, {q + "acoustic_residual_vector_quantizer.input_proj.weight"});
    w.books.push_back(codebook_from(f, q + "semantic_residual_vector_quantizer.layers.0.codebook."));
    for (int g = 0; g < groups - 1; ++g)
        w.books.push_back(codebook_from(f, q + "acoustic_residual_vector_quantizer.layers." + std::to_string(g) + ".codebook."));
}

codec_encoder::~codec_encoder() = default;

void codec_encoder::transformer(columns& h) const {
    const weights& w = *w_;
    const int C = h.C, T = h.T, th = threads_, H = w.heads, D = w.head_dim, half = D / 2;
    std::vector<float> cosv((size_t)T * half), sinv((size_t)T * half);
    for (int i = 0; i < half; ++i) {
        const float inv = 1.0f / std::pow((float)w.theta, (float)(2 * i) / (float)D);
        for (int t = 0; t < T; ++t) {
            const float angle = inv * (float)t;
            cosv[(size_t)t * half + i] = std::cos(angle);
            sinv[(size_t)t * half + i] = std::sin(angle);
        }
    }
    columns n(C, T), qkv(3 * C, T), attn(C, T), o(C, T), mid((int)w.layers[0].fc1.co, T);
    std::vector<float> q((size_t)H * T * D), k((size_t)H * T * D), v((size_t)H * T * D);
    const float scale = 1.0f / std::sqrt((float)D);
    for (const weights::layer& l : w.layers) {
        n.v = h.v;
        layer_norm_columns(n.row(0), n.stride, C, T, l.ln1_w.data(), l.ln1_b.data(), w.eps, th);
        conv_run(l.qkv, n.row(0), n.stride, T, qkv.row(0), qkv.stride, false, th);
#pragma omp parallel for num_threads(th)
        for (int hh = 0; hh < H; ++hh)
            for (int t = 0; t < T; ++t) {
                float* qr = &q[((size_t)hh * T + t) * D];
                float* kr = &k[((size_t)hh * T + t) * D];
                float* vr = &v[((size_t)hh * T + t) * D];
                for (int d = 0; d < D; ++d) {
                    qr[d] = qkv.row(hh * D + d)[t];
                    kr[d] = qkv.row(C + hh * D + d)[t];
                    vr[d] = qkv.row(2 * C + hh * D + d)[t];
                }
                for (int i = 0; i < half; ++i) {
                    const float c = cosv[(size_t)t * half + i], s = sinv[(size_t)t * half + i];
                    const float q0 = qr[i], q1 = qr[i + half], k0 = kr[i], k1 = kr[i + half];
                    qr[i] = q0 * c - q1 * s;
                    qr[i + half] = q1 * c + q0 * s;
                    kr[i] = k0 * c - k1 * s;
                    kr[i + half] = k1 * c + k0 * s;
                }
            }
#pragma omp parallel num_threads(th)
        {
            std::vector<float> p(T);
            std::vector<float> acc(D);
#pragma omp for
            for (int job = 0; job < H * T; ++job) {
                const int hh = job / T, t = job % T;
                const float* qr = &q[((size_t)hh * T + t) * D];
                float top = -INFINITY;
                for (int j = 0; j <= t; ++j) {
                    p[j] = dot64(qr, &k[((size_t)hh * T + j) * D]) * scale;
                    top = std::max(top, p[j]);
                }
                float z = 0.0f;
                for (int j = 0; j <= t; ++j) {
                    p[j] = std::exp(p[j] - top);
                    z += p[j];
                }
                std::fill(acc.begin(), acc.end(), 0.0f);
                for (int j = 0; j <= t; ++j) {
                    const float a = p[j] / z;
                    const float* vr = &v[((size_t)hh * T + j) * D];
                    for (int d = 0; d < D; ++d) acc[d] += a * vr[d];
                }
                for (int d = 0; d < D; ++d) attn.row(hh * D + d)[t] = acc[d];
            }
        }
        conv_run(l.o, attn.row(0), attn.stride, T, o.row(0), o.stride, false, th);
        for (int c = 0; c < C; ++c)
            for (int t = 0; t < T; ++t) h.row(c)[t] += l.attn_scale[(size_t)c] * o.row(c)[t];
        n.v = h.v;
        layer_norm_columns(n.row(0), n.stride, C, T, l.ln2_w.data(), l.ln2_b.data(), w.eps, th);
        conv_run(l.fc1, n.row(0), n.stride, T, mid.row(0), mid.stride, false, th);
        gelu_inplace(mid.v.data(), mid.v.size(), th);
        conv_run(l.fc2, mid.row(0), mid.stride, T, o.row(0), o.stride, false, th);
        for (int c = 0; c < C; ++c)
            for (int t = 0; t < T; ++t) h.row(c)[t] += l.mlp_scale[(size_t)c] * o.row(c)[t];
    }
}

std::vector<int> codec_encoder::encode(const float* samples, size_t count, int& frames) const {
    const weights& w = *w_;
    const int th = threads_;
    if (count == 0) throw std::invalid_argument("qwen3_tts: empty reference clip");
    frames = (int)((count + samples_per_frame - 1) / samples_per_frame);

    columns x(1, (int)count, 6, 0);
    std::copy(samples, samples + count, x.row(0));
    columns h(w.first.co, x.T, 2, 0);
    conv_run(w.first, x.row(0), x.stride, x.T, h.row(0), h.stride, false, th);
    for (int b = 0; b < 4; ++b) {
        const weights::resnet& r = w.res[b];
        columns a(h.C, h.T, 2, 0);
        elu(h, a, th);
        columns mid(r.conv3.co, h.T);
        conv_run(r.conv3, a.row(0), a.stride, h.T, mid.row(0), mid.stride, false, th);
        columns mid_act(mid.C, mid.T);
        elu(mid, mid_act, th);
        conv_run(r.conv1, mid_act.row(0), mid_act.stride, h.T, h.row(0), h.stride, true, th);
        elu(h, a, th);
        columns next(0, 0, 2, 0);
        conv_strided(w.down[b], a, false, next, th);
        h = std::move(next);
    }
    columns a(h.C, h.T, 2, 0);
    elu(h, a, th);
    columns emb(w.last.co, h.T);
    conv_run(w.last, a.row(0), a.stride, h.T, emb.row(0), emb.stride, false, th);
    if (debug) debug("conv_out", emb);
    transformer(emb);
    if (debug) debug("tf_out", emb);
    columns down;
    conv_strided(w.downsample, emb, true, down, th);
    if (debug) debug("down_out", down);
    if (down.T < frames) throw std::runtime_error("qwen3_tts: codec encoder made fewer frames than expected");

    const int dim = w.books[0].dim;
    columns sem(dim, down.T), ac(dim, down.T);
    conv_run(w.proj_semantic, down.row(0), down.stride, down.T, sem.row(0), sem.stride, false, th);
    conv_run(w.proj_acoustic, down.row(0), down.stride, down.T, ac.row(0), ac.stride, false, th);
    std::vector<int> codes((size_t)frames * groups);
#pragma omp parallel for num_threads(th)
    for (int t = 0; t < frames; ++t) {
        std::vector<float> residual(dim);
        for (int d = 0; d < dim; ++d) residual[d] = sem.row(d)[t];
        codes[(size_t)t * groups] = nearest(w.books[0], residual.data());
        for (int d = 0; d < dim; ++d) residual[d] = ac.row(d)[t];
        for (int g = 1; g < groups; ++g) {
            const codebook& book = w.books[(size_t)g];
            const int idx = nearest(book, residual.data());
            codes[(size_t)t * groups + g] = idx;
            const float* e = &book.embed[(size_t)idx * dim];
            for (int d = 0; d < dim; ++d) residual[d] -= e[d];
        }
    }
    return codes;
}

}  // namespace qwen3_tts
