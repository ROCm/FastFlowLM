// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "qwen3_tts_speaker_encoder.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>

namespace qwen3_tts {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int bins = speaker_encoder::n_fft / 2 + 1;

double hz_to_mel(double hz) {
    const double f_sp = 200.0 / 3.0, min_log_hz = 1000.0, min_log_mel = min_log_hz / f_sp;
    const double logstep = std::log(6.4) / 27.0;
    return hz >= min_log_hz ? min_log_mel + std::log(hz / min_log_hz) / logstep : hz / f_sp;
}

double mel_to_hz(double mel) {
    const double f_sp = 200.0 / 3.0, min_log_hz = 1000.0, min_log_mel = min_log_hz / f_sp;
    const double logstep = std::log(6.4) / 27.0;
    return mel >= min_log_mel ? min_log_hz * std::exp(logstep * (mel - min_log_mel)) : f_sp * mel;
}

/// librosa.filters.mel(sr, n_fft, n_mels, fmin = 0, fmax = sr / 2), Slaney scale and norm: [n_mels][bins]
std::vector<float> mel_filters() {
    const int n = speaker_encoder::mel_bins;
    const double fmax = speaker_encoder::sample_rate / 2.0;
    std::vector<double> points(n + 2);
    const double lo = hz_to_mel(0.0), hi = hz_to_mel(fmax);
    for (int i = 0; i < n + 2; ++i) points[i] = mel_to_hz(lo + (hi - lo) * i / (n + 1));
    std::vector<float> out((size_t)n * bins);
    for (int m = 0; m < n; ++m) {
        const double enorm = 2.0 / (points[m + 2] - points[m]);
        for (int k = 0; k < bins; ++k) {
            const double f = fmax * k / (bins - 1);
            const double lower = (f - points[m]) / (points[m + 1] - points[m]);
            const double upper = (points[m + 2] - f) / (points[m + 2] - points[m + 1]);
            out[(size_t)m * bins + k] = (float)(std::max(0.0, std::min(lower, upper)) * enorm);
        }
    }
    return out;
}

/// in-place radix-2 FFT of n_fft complex values
void fft(std::vector<std::complex<double>>& a, const std::vector<std::complex<double>>& twiddle) {
    const int n = (int)a.size();
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        const int step = n / len;
        for (int i = 0; i < n; i += len)
            for (int j = 0; j < len / 2; ++j) {
                const std::complex<double> u = a[i + j], v = a[i + j + len / 2] * twiddle[(size_t)j * step];
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
            }
    }
}

struct dense {
    int rows = 0, cols = 0;
    std::vector<float> w, b;
};

dense dense_from(const mapped_safetensors& file, const std::string& prefix) {
    const mapped_tensor& t = file.get(prefix + "weight");
    dense d;
    d.rows = (int)t.shape[0];
    d.cols = (int)t.shape[1];
    d.w = tensor_f32(t);
    d.b = tensor_f32(file.get(prefix + "bias"));
    return d;
}

void dense_apply(const dense& d, const float* x, float* y) {
    for (int o = 0; o < d.rows; ++o) {
        const float* w = &d.w[(size_t)o * d.cols];
        float acc = 0.0f;
        for (int i = 0; i < d.cols; ++i) acc += w[i] * x[i];
        y[o] = acc + d.b[(size_t)o];
    }
}

}  // namespace

struct speaker_encoder::weights {
    struct res2net_block {
        int dilation = 1;
        packed_conv tdnn1, tdnn2;
        std::vector<packed_conv> parts;   // 7 convs of 64 channels, kernel 3
        dense se1, se2;
    };
    std::vector<float> filters;   // [128][513]
    std::vector<double> window;
    std::vector<std::complex<double>> twiddle;
    packed_conv first;            // 128 -> 512, kernel 5
    res2net_block blocks[3];
    packed_conv mfa;              // 1536 -> 1536
    packed_conv asp_tdnn_x;       // the first 1536 inputs of asp.tdnn (no bias)
    std::vector<float> asp_tdnn_w, asp_tdnn_b;   // [128][4608], [128]
    packed_conv asp_conv;         // 128 -> 1536
    dense fc;                     // 3072 -> enc_dim
};

speaker_encoder::speaker_encoder(const mapped_safetensors& package) : w_(new weights) {
    weights& w = *w_;
    const std::string p = "speaker_encoder.";
    w.filters = mel_filters();
    w.window.resize(n_fft);
    for (int i = 0; i < n_fft; ++i) w.window[i] = 0.5 - 0.5 * std::cos(2.0 * kPi * i / n_fft);
    w.twiddle.resize(n_fft / 2);
    for (int i = 0; i < n_fft / 2; ++i) w.twiddle[i] = std::polar(1.0, -2.0 * kPi * i / n_fft);
    w.first = conv_from(package, p + "blocks.0.conv.");
    const int dilations[3] = {2, 3, 4};
    for (int b = 0; b < 3; ++b) {
        const std::string q = p + "blocks." + std::to_string(b + 1) + ".";
        weights::res2net_block& blk = w.blocks[b];
        blk.dilation = dilations[b];
        blk.tdnn1 = conv_from(package, q + "tdnn1.conv.");
        blk.tdnn2 = conv_from(package, q + "tdnn2.conv.");
        for (int i = 0; i < 7; ++i)
            blk.parts.push_back(conv_from(package, q + "res2net_block.blocks." + std::to_string(i) + ".conv.", blk.dilation));
        blk.se1 = dense_from(package, q + "se_block.conv1.");
        blk.se2 = dense_from(package, q + "se_block.conv2.");
    }
    w.mfa = conv_from(package, p + "mfa.conv.");
    const mapped_tensor& tdnn = package.get(p + "asp.tdnn.conv.weight");
    w.asp_tdnn_w = tensor_f32(tdnn);
    w.asp_tdnn_b = tensor_f32(package.get(p + "asp.tdnn.conv.bias"));
    const int att = (int)tdnn.shape[0], wide = (int)tdnn.shape[1], ch = wide / 3;
    std::vector<float> x_part((size_t)att * ch);
    for (int o = 0; o < att; ++o)
        std::copy(&w.asp_tdnn_w[(size_t)o * wide], &w.asp_tdnn_w[(size_t)o * wide] + ch, &x_part[(size_t)o * ch]);
    w.asp_tdnn_x = pack_conv(x_part.data(), nullptr, att, ch, 1, 1);
    w.asp_conv = conv_from(package, p + "asp.conv.");
    w.fc = dense_from(package, p + "fc.");
}

speaker_encoder::~speaker_encoder() = default;

int speaker_encoder::dim() const { return w_->fc.rows; }

std::vector<float> speaker_encoder::mel(const float* samples, size_t count, int& frames) const {
    const weights& w = *w_;
    const int pad = (n_fft - hop) / 2;
    const long long n = (long long)count;
    if (n <= pad) throw std::invalid_argument("qwen3_tts: the reference clip is too short");
    frames = (int)((n + 2 * pad - n_fft) / hop + 1);
    auto sample = [&](long long i) -> double {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * n - 2 - i;
        return samples[i];
    };
    std::vector<float> out((size_t)mel_bins * frames);
#pragma omp parallel num_threads(threads_)
    {
        std::vector<std::complex<double>> a(n_fft);
        std::vector<float> mag(bins);
#pragma omp for
        for (int f = 0; f < frames; ++f) {
            const long long start = (long long)f * hop - pad;
            for (int i = 0; i < n_fft; ++i) a[i] = std::complex<double>(sample(start + i) * w.window[i], 0.0);
            fft(a, w.twiddle);
            for (int k = 0; k < bins; ++k) mag[k] = (float)std::sqrt(std::norm(a[k]) + 1e-9);
            for (int m = 0; m < mel_bins; ++m) {
                const float* row = &w.filters[(size_t)m * bins];
                float acc = 0.0f;
                for (int k = 0; k < bins; ++k) acc += row[k] * mag[k];
                out[(size_t)m * frames + f] = std::log(std::max(acc, 1e-5f));
            }
        }
    }
    return out;
}

std::vector<float> speaker_encoder::embed(const float* samples, size_t count) const {
    int frames = 0;
    const std::vector<float> m = mel(samples, count, frames);
    return embed_mel(m.data(), frames);
}

std::vector<float> speaker_encoder::embed_mel(const float* mel, int frames) const {
    const weights& w = *w_;
    const int T = frames, th = threads_;
    const int C = 512, part = C / 8;
    if (T < 5) throw std::invalid_argument("qwen3_tts: the reference clip is too short");

    columns x(mel_bins, T, 2, 2);
    for (int c = 0; c < mel_bins; ++c) std::copy(mel + (size_t)c * T, mel + (size_t)(c + 1) * T, x.row(c));
    columns h(C, T);
    conv_same_reflect(w.first, 1, 5, x, h, th);
    relu_inplace(h, th);
    if (debug) debug("block0", h);

    columns cat(3 * C, T);
    columns a(C, T), r(C, T), tmp(part, T, 4, 4), se_scaled(C, T);
    const columns* in = &h;
    for (int b = 0; b < 3; ++b) {
        const weights::res2net_block& blk = w.blocks[b];
        conv_run(blk.tdnn1, in->row(0), in->stride, T, a.row(0), a.stride, false, th);
        relu_inplace(a, th);
        for (int c = 0; c < part; ++c) std::copy(a.row(c), a.row(c) + T, r.row(c));
        for (int i = 1; i < 8; ++i) {
            for (int c = 0; c < part; ++c) {
                const float* src = a.row(i * part + c);
                float* dst = tmp.row(c);
                if (i == 1) {
                    std::copy(src, src + T, dst);
                } else {
                    const float* prev = r.row((i - 1) * part + c);
                    for (int t = 0; t < T; ++t) dst[t] = src[t] + prev[t];
                }
            }
            columns out(part, T);
            conv_same_reflect(blk.parts[(size_t)i - 1], blk.dilation, 3, tmp, out, th);
            relu_inplace(out, th);
            for (int c = 0; c < part; ++c) std::copy(out.row(c), out.row(c) + T, r.row(i * part + c));
        }
        columns& h2 = a;
        conv_run(blk.tdnn2, r.row(0), r.stride, T, h2.row(0), h2.stride, false, th);
        relu_inplace(h2, th);
        std::vector<float> mean(C), s1(blk.se1.rows), s2(C);
        for (int c = 0; c < C; ++c) {
            float acc = 0.0f;
            for (int t = 0; t < T; ++t) acc += h2.row(c)[t];
            mean[c] = acc / T;
        }
        dense_apply(blk.se1, mean.data(), s1.data());
        for (float& v : s1) v = v > 0.0f ? v : 0.0f;
        dense_apply(blk.se2, s1.data(), s2.data());
        for (int c = 0; c < C; ++c) {
            const float gate = 1.0f / (1.0f + std::exp(-s2[c]));
            const float* src = h2.row(c);
            const float* res = in->row(c);
            float* dst = cat.row(b * C + c);
            for (int t = 0; t < T; ++t) dst[t] = src[t] * gate + res[t];
        }
        for (int c = 0; c < C; ++c) std::copy(cat.row(b * C + c), cat.row(b * C + c) + T, se_scaled.row(c));
        in = &se_scaled;
        if (debug) {
            columns view(C, T);
            for (int c = 0; c < C; ++c) std::copy(cat.row(b * C + c), cat.row(b * C + c) + T, view.row(c));
            debug("block" + std::to_string(b + 1), view);
        }
    }

    const int wide = 3 * C;
    columns m(wide, T);
    conv_run(w.mfa, cat.row(0), cat.stride, T, m.row(0), m.stride, false, th);
    relu_inplace(m, th);
    if (debug) debug("block4", m);

    std::vector<double> mean(wide), stdev(wide);
    for (int c = 0; c < wide; ++c) {
        const float* row = m.row(c);
        double s = 0.0;
        for (int t = 0; t < T; ++t) s += row[t];
        mean[c] = s / T;
        double v = 0.0;
        for (int t = 0; t < T; ++t) v += (row[t] - mean[c]) * (row[t] - mean[c]);
        stdev[c] = std::sqrt(std::max(v / T, 1e-12));
    }
    // asp.tdnn over [x; mean; std]: mean and std are the same in every column, so their part is a per-row bias
    const int att = (int)w.asp_tdnn_b.size();
    std::vector<float> row_bias(att);
    for (int o = 0; o < att; ++o) {
        const float* wr = &w.asp_tdnn_w[(size_t)o * 3 * wide];
        double acc = w.asp_tdnn_b[(size_t)o];
        for (int c = 0; c < wide; ++c) acc += (double)wr[wide + c] * mean[c] + (double)wr[2 * wide + c] * stdev[c];
        row_bias[o] = (float)acc;
    }
    columns g(att, T);
    conv_run(w.asp_tdnn_x, m.row(0), m.stride, T, g.row(0), g.stride, false, th);
    for (int o = 0; o < att; ++o) {
        float* row = g.row(o);
        for (int t = 0; t < T; ++t) {
            const float v = row[t] + row_bias[o];
            row[t] = std::tanh(v > 0.0f ? v : 0.0f);
        }
    }
    columns e(wide, T);
    conv_run(w.asp_conv, g.row(0), g.stride, T, e.row(0), e.stride, false, th);

    std::vector<float> pooled(2 * wide);
#pragma omp parallel for num_threads(th)
    for (int c = 0; c < wide; ++c) {
        const float* score = e.row(c);
        const float* row = m.row(c);
        float top = score[0];
        for (int t = 1; t < T; ++t) top = std::max(top, score[t]);
        double z = 0.0;
        for (int t = 0; t < T; ++t) z += std::exp((double)score[t] - top);
        double mu = 0.0;
        for (int t = 0; t < T; ++t) mu += std::exp((double)score[t] - top) / z * row[t];
        double var = 0.0;
        for (int t = 0; t < T; ++t) var += std::exp((double)score[t] - top) / z * (row[t] - mu) * (row[t] - mu);
        pooled[(size_t)c] = (float)mu;
        pooled[(size_t)wide + c] = (float)std::sqrt(std::max(var, 1e-12));
    }
    std::vector<float> out(w.fc.rows);
    dense_apply(w.fc, pooled.data(), out.data());
    return out;
}

}  // namespace qwen3_tts
