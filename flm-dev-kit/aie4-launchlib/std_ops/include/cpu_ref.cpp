// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
/// \file cpu_functions.cpp
/// \brief CPU reference ops for the aie4 Qwen3.6 engine (test only: bench check).
#include "cpu_ref.hpp"
#include "qwen_model.hpp"
#include "q4nx/aie4/q4k_chunk.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <numeric>

namespace cpux {


namespace {
constexpr int kThreads = CPU_THREADS;

inline __m512 load16_bf16(const uint16_t *bf16_values) {
    return _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)bf16_values)), 16));
}

/// dot of 256 bf16 x (pre-expanded to f32) against a f32 row
inline float dot256(const float *left, const float *right) {
    __m512 sum_even = _mm512_setzero_ps(), sum_odd = _mm512_setzero_ps();
    for (int k = 0; k < 256; k += 32) {
        sum_even = _mm512_fmadd_ps(_mm512_loadu_ps(left + k), _mm512_loadu_ps(right + k), sum_even);
        sum_odd = _mm512_fmadd_ps(_mm512_loadu_ps(left + k + 16), _mm512_loadu_ps(right + k + 16), sum_odd);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(sum_even, sum_odd));
}

inline float silu(float value) { return value / (1.0f + std::exp(-value)); }
}  // namespace

void dequant_pair(const uint8_t *pair, float *weights) {
    const uint8_t *scales = pair + PAIR_SCALES_OFF, *mins = pair + PAIR_MINS_OFF, *nibbles = pair + PAIR_QS_OFF;
    const uint16_t *super_scales = (const uint16_t *)(pair + PAIR_S_OFF);
    const uint16_t *super_mins = (const uint16_t *)(pair + PAIR_M_OFF);
    for (int n = 0; n < PAIR_N; n++) {
        const float super_scale = from_bf16(super_scales[n]), super_min = from_bf16(super_mins[n]);
        for (int group = 0; group < Q4_GROUPS; group++) {
            const float scale = round_to_bf16((float)scales[group * PAIR_N + n] * super_scale);
            const float min = round_to_bf16((float)mins[group * PAIR_N + n] * super_min);
            const float offset = min - 128.0f * scale;
            const uint8_t *row = nibbles + (size_t)(group * PAIR_N + n) * 16;
            float *dst = weights + (size_t)n * Q4_COLS + group * Q4_GROUP;
            for (int byte = 0; byte < 16; byte++) {
                dst[2 * byte] = round_to_bf16((float)(128 + (row[byte] & 15)) * scale + offset);
                dst[2 * byte + 1] = round_to_bf16((float)(128 + (row[byte] >> 4)) * scale + offset);
            }
        }
    }
}

void q4_matmul(const uint8_t *weights, int rows, int K, const uint16_t *x, int L, uint16_t *y) {
    const int panels = rows / PAIR_N, k_chunks = K / Q4_COLS;
    std::vector<float> x_float((size_t)L * K);
    for (size_t i = 0; i < x_float.size(); i++) x_float[i] = from_bf16(x[i]);
#pragma omp parallel num_threads(kThreads)
    {
        std::vector<float> tile(PAIR_N * Q4_COLS), sum((size_t)L * PAIR_N);
        std::vector<uint8_t> pair(PAIR_BYTES);
#pragma omp for schedule(dynamic, 4)
        for (int panel = 0; panel < panels; panel++) {
            std::fill(sum.begin(), sum.end(), 0.0f);
            for (int k_chunk = 0; k_chunk < k_chunks; k_chunk++) {
                q4kc::chunk_to_pair(pair.data(), weights + ((size_t)panel * k_chunks + k_chunk) * PAIR_BYTES);
                dequant_pair(pair.data(), tile.data());
                for (int token = 0; token < L; token++) {
                    const float *x_chunk = x_float.data() + (size_t)token * K + k_chunk * Q4_COLS;
                    for (int n = 0; n < PAIR_N; n++)
                        sum[(size_t)token * PAIR_N + n] += dot256(x_chunk, tile.data() + n * Q4_COLS);
                }
            }
            for (int token = 0; token < L; token++)
                for (int n = 0; n < PAIR_N; n++)
                    y[(size_t)token * rows + panel * PAIR_N + n] = to_bf16(sum[(size_t)token * PAIR_N + n]);
        }
    }
}

void q4k_mvm(const uint8_t *weights, int rows, int K, const uint16_t *x, uint16_t *y) {
    constexpr int PANEL_ROWS = 64, CHUNK_K = 256;
    const int chunks = K / CHUNK_K;
    const size_t chunk_bytes = q4kc::chunk_bytes(PANEL_ROWS, CHUNK_K);
#pragma omp parallel for num_threads(kThreads) schedule(static)
    for (int panel = 0; panel < rows / PANEL_ROWS; panel++) {
        std::vector<float> w((size_t)PANEL_ROWS * CHUNK_K);
        double sum[PANEL_ROWS] = {};
        for (int chunk = 0; chunk < chunks; chunk++) {
            q4kc::dequant(weights + ((size_t)panel * chunks + chunk) * chunk_bytes, w.data());
            for (int n = 0; n < PANEL_ROWS; n++)
                for (int k = 0; k < CHUNK_K; k++)
                    sum[n] += (double)w[(size_t)n * CHUNK_K + k] * from_bf16(x[chunk * CHUNK_K + k]);
        }
        for (int n = 0; n < PANEL_ROWS; n++) y[panel * PANEL_ROWS + n] = to_bf16((float)sum[n]);
    }
}

void expert_ffn(const uint8_t *stream, const uint16_t *x, int rows, const float *row_scales, uint16_t *y) {
    std::vector<float> x_float((size_t)rows * D), hidden((size_t)rows * MOE_I);
    for (size_t i = 0; i < x_float.size(); i++) x_float[i] = from_bf16(x[i]);
    std::vector<float> tile(PAIR_N * Q4_COLS), sum((size_t)rows * PAIR_N);
    std::vector<uint8_t> pair(PAIR_BYTES);
    // phase A: panel p = gate rows 32p.. | up rows 32p..
    for (int panel = 0; panel < MOE_A_PANELS; panel++) {
        std::fill(sum.begin(), sum.end(), 0.0f);
        for (int k_chunk = 0; k_chunk < MOE_A_CHUNKS; k_chunk++) {
            q4kc::chunk_to_pair(pair.data(), stream + ((size_t)panel * MOE_A_CHUNKS + k_chunk) * PAIR_BYTES);
            dequant_pair(pair.data(), tile.data());
            for (int row = 0; row < rows; row++)
                for (int col = 0; col < PAIR_N; col++)
                    sum[(size_t)row * PAIR_N + col] +=
                        dot256(x_float.data() + (size_t)row * D + k_chunk * Q4_COLS, tile.data() + col * Q4_COLS);
        }
        for (int row = 0; row < rows; row++)
            for (int col = 0; col < Q4_ROWS; col++) {
                const float gate = round_to_bf16(sum[(size_t)row * PAIR_N + col]);
                const float up = round_to_bf16(sum[(size_t)row * PAIR_N + Q4_ROWS + col]);
                hidden[(size_t)row * MOE_I + panel * Q4_ROWS + col] = round_to_bf16(round_to_bf16(silu(gate)) * up);
            }
    }
    // phase B: panel p = down rows 64p..64p+63, K = 512 in 2 chunks
    const uint8_t *down = stream + (size_t)MOE_A_PANELS * MOE_A_CHUNKS * PAIR_BYTES;
    for (int panel = 0; panel < MOE_B_PANELS; panel++) {
        std::fill(sum.begin(), sum.end(), 0.0f);
        for (int k_chunk = 0; k_chunk < MOE_B_CHUNKS; k_chunk++) {
            q4kc::chunk_to_pair(pair.data(), down + ((size_t)panel * MOE_B_CHUNKS + k_chunk) * PAIR_BYTES);
            dequant_pair(pair.data(), tile.data());
            for (int row = 0; row < rows; row++)
                for (int col = 0; col < PAIR_N; col++)
                    sum[(size_t)row * PAIR_N + col] += dot256(
                        hidden.data() + (size_t)row * MOE_I + k_chunk * Q4_COLS, tile.data() + col * Q4_COLS);
        }
        for (int row = 0; row < rows; row++)
            for (int col = 0; col < PAIR_N; col++)
                y[(size_t)row * D + panel * PAIR_N + col] =
                    to_bf16(round_to_bf16(sum[(size_t)row * PAIR_N + col]) * row_scales[row]);
    }
}

void matmul_kn(const uint16_t *x, const float *weights, int L, int K, int N, float *y) {
#pragma omp parallel for num_threads(kThreads) if (L > 1)
    for (int token = 0; token < L; token++) {
        float *y_row = y + (size_t)token * N;
        std::fill(y_row, y_row + N, 0.0f);
        for (int k = 0; k < K; k++) {
            const float x_k = from_bf16(x[(size_t)token * K + k]);
            const float *weight_row = weights + (size_t)k * N;
            for (int n = 0; n < N; n++) y_row[n] += x_k * weight_row[n];
        }
    }
}

void rms_add(const uint16_t *x, const uint16_t *residual_in, const uint16_t *norm_weight, int L, uint16_t *y,
             uint16_t *h) {
#pragma omp parallel for num_threads(kThreads) if (L > 4)
    for (int token = 0; token < L; token++) {
        float residual_row[D];
        double sum_squares = 0;
        for (int i = 0; i < D; i++) {
            float value = from_bf16(x[(size_t)token * D + i]);
            if (residual_in) value = round_to_bf16(value + from_bf16(residual_in[(size_t)token * D + i]));
            residual_row[i] = value;
            sum_squares += (double)value * value;
        }
        const double inv_rms = 1.0 / std::sqrt(sum_squares / D + qwen3_5_spec::rms_norm_eps);
        for (int i = 0; i < D; i++) {
            y[(size_t)token * D + i] = to_bf16((float)((double)residual_row[i] * from_bf16(norm_weight[i]) * inv_rms));
            if (h) h[(size_t)token * D + i] = to_bf16(residual_row[i]);
        }
    }
}

void gated_norm(const uint16_t *o, const uint16_t *z, const uint16_t *norm_weight, int L, uint16_t *y) {
#pragma omp parallel for num_threads(kThreads) if (L > 4)
    for (int token = 0; token < L; token++)
        for (int head = 0; head < LIN_V_HEADS; head++) {
            const size_t head_at = (size_t)token * LIN_O + head * LIN_DV;
            double sum_squares = 0;
            for (int i = 0; i < LIN_DV; i++) sum_squares += (double)from_bf16(o[head_at + i]) * from_bf16(o[head_at + i]);
            const double inv_rms = 1.0 / std::sqrt(sum_squares / LIN_DV + qwen3_5_spec::rms_norm_eps);
            for (int i = 0; i < LIN_DV; i++) {
                const double z_value = from_bf16(z[head_at + i]);
                const double gate = z_value / (1.0 + std::exp(-z_value));
                y[head_at + i] = to_bf16((float)(from_bf16(o[head_at + i]) * (double)from_bf16(norm_weight[i]) *
                                                 inv_rms * gate));
            }
        }
}

void conv1d_silu(const uint16_t *x, const uint16_t *conv_weights, int L, uint16_t *state, uint16_t *y) {
    const int channels = LIN_QKV;
    std::vector<uint16_t> state_and_x((size_t)(L + qwen3_5_spec::linear_conv_state) * channels);
    std::memcpy(state_and_x.data(), state, (size_t)qwen3_5_spec::linear_conv_state * channels * 2);
    std::memcpy(state_and_x.data() + (size_t)qwen3_5_spec::linear_conv_state * channels, x, (size_t)L * channels * 2);
#pragma omp parallel for num_threads(kThreads) if (L > 4)
    for (int token = 0; token < L; token++)
        for (int channel = 0; channel < channels; channel++) {
            float sum = 0.0f;
            for (int tap = 0; tap < qwen3_5_spec::linear_conv_kernel_dim; tap++)
                sum += from_bf16(conv_weights[(size_t)tap * channels + channel]) *
                       from_bf16(state_and_x[(size_t)(token + tap) * channels + channel]);
            y[(size_t)token * channels + channel] = to_bf16(silu(sum));
        }
    std::memcpy(state, state_and_x.data() + (size_t)L * channels, (size_t)qwen3_5_spec::linear_conv_state * channels * 2);
}

void alpha_beta(const uint16_t *x, const uint16_t *alpha_w, const uint16_t *beta_w, int L, float *alpha, float *beta) {
    for (int token = 0; token < L; token++) {
        float a[LIN_V_HEADS] = {}, b[LIN_V_HEADS] = {};
        for (int k = 0; k < D; k++) {
            const float xk = from_bf16(x[(size_t)token * D + k]);
            for (int head = 0; head < LIN_V_HEADS; head++) {
                a[head] += xk * from_bf16(alpha_w[(size_t)k * LIN_V_HEADS + head]);
                b[head] += xk * from_bf16(beta_w[(size_t)k * LIN_V_HEADS + head]);
            }
        }
        for (int head = 0; head < LIN_V_HEADS; head++) {
            alpha[(size_t)token * LIN_V_HEADS + head] = round_to_bf16(a[head]);
            beta[(size_t)token * LIN_V_HEADS + head] = round_to_bf16(b[head]);
        }
    }
}

void decay_beta(const float *alpha, const float *beta, const float *A, const float *dt_bias, int L, float *ab) {
    for (int token = 0; token < L; token++)
        for (int head = 0; head < LIN_V_HEADS; head++) {
            const float dt = alpha[(size_t)token * LIN_V_HEADS + head] + dt_bias[head];
            const float softplus = dt > 20.0f ? dt : std::log1p(std::exp(dt));
            const float decay = std::exp(A[head] * softplus);
            float *entry = ab + ((size_t)token * LIN_V_HEADS + head) * 3;
            entry[0] = decay;
            entry[1] = 1.0f / (1.0f + std::exp(-beta[(size_t)token * LIN_V_HEADS + head]));
            const float inv_decay = 1.0f / decay;
            entry[2] = decay > 0.0f && finite_f32(inv_decay) ? inv_decay : 0.0f;
        }
}

void gdn_recurrence(const uint16_t *qkv, const float *ab, int L, bool scaled, float *S, uint16_t *o) {
    constexpr float kScaleMin = 5.421010862427522e-20f;  // 2^-64
    constexpr float kQScale = 0.08837890625f;            // bf16(1/sqrt(128))
    const int v_heads_per_qk_head = LIN_V_HEADS / qwen3_5_spec::linear_num_key_heads;
#pragma omp parallel for num_threads(kThreads) schedule(static)
    for (int head = 0; head < LIN_V_HEADS; head++) {
        const int qk_head = head / v_heads_per_qk_head;
        float *state = S + (size_t)head * LIN_DK * LIN_DV;
        // the state is held as state * scale; inv_scale = 1 / scale
        float scale = 1.0f, inv_scale = 1.0f;
        float q[LIN_DK], k[LIN_DK], update[LIN_DV], state_k[LIN_DV], out[LIN_DV];
        for (int token = 0; token < L; token++) {
            const uint16_t *row = qkv + (size_t)token * LIN_QKV;
            for (int is_k = 0; is_k < 2; is_k++) {
                const uint16_t *src = row + is_k * qwen3_5_spec::linear_num_key_heads * LIN_DK + qk_head * LIN_DK;
                // sum of squares in 32 lanes, then a tree, as the core adds them
                float lane[32];
                for (int lane_index = 0; lane_index < 32; lane_index++) {
                    lane[lane_index] = 0.0f;
                    for (int i = lane_index; i < LIN_DK; i += 32)
                        lane[lane_index] = std::fma(from_bf16(src[i]), from_bf16(src[i]), lane[lane_index]);
                }
                for (int width = 16; width >= 1; width /= 2)
                    for (int lane_index = 0; lane_index < width; lane_index++) lane[lane_index] += lane[lane_index + width];
                const float inv_norm = 1.0f / std::sqrt(lane[0] + 1e-6f);
                float *dst = is_k ? k : q;
                for (int i = 0; i < LIN_DK; i++) {
                    float value = round_to_bf16(from_bf16(src[i]) * inv_norm);
                    if (!is_k) value = round_to_bf16(value * kQScale);
                    dst[i] = value;
                }
            }
            const float *entry = ab + ((size_t)token * LIN_V_HEADS + head) * 3;
            const float decay = entry[0], beta = entry[1], inv_decay = entry[2];
            const uint16_t *v = row + 2 * qwen3_5_spec::linear_num_key_heads * LIN_DK + head * LIN_DV;
            for (int j = 0; j < LIN_DV; j++) {
                state_k[j] = 0.0f;
                out[j] = 0.0f;
            }
            for (int i = 0; i < LIN_DK; i++)
                for (int j = 0; j < LIN_DV; j++) state_k[j] = std::fma(state[i * LIN_DV + j], k[i], state_k[j]);
            for (int j = 0; j < LIN_DV; j++)
                update[j] = std::fma(-(state_k[j] * scale), beta * decay, beta * from_bf16(v[j]));
            const float next_scale = scale * decay;
            if (scaled && next_scale >= kScaleMin) {
                inv_scale = inv_scale * inv_decay;
                scale = next_scale;
                for (int j = 0; j < LIN_DV; j++) update[j] = update[j] * inv_scale;
                for (int i = 0; i < LIN_DK; i++)
                    for (int j = 0; j < LIN_DV; j++) {
                        float &cell = state[i * LIN_DV + j];
                        cell = std::fma(update[j], k[i], cell);
                        out[j] = std::fma(cell, q[i], out[j]);
                    }
                for (int j = 0; j < LIN_DV; j++) out[j] = out[j] * next_scale;
            } else {
                scale = inv_scale = 1.0f;
                for (int i = 0; i < LIN_DK; i++)
                    for (int j = 0; j < LIN_DV; j++) {
                        float &cell = state[i * LIN_DV + j];
                        cell = std::fma(update[j], k[i], next_scale * cell);
                        out[j] = std::fma(cell, q[i], out[j]);
                    }
            }
            for (int j = 0; j < LIN_DV; j++) o[(size_t)token * LIN_O + head * LIN_DV + j] = to_bf16(out[j]);
        }
        for (int i = 0; i < LIN_DK * LIN_DV; i++) state[i] *= scale;
    }
}

void qk_norm_rope(const uint16_t *qkv, const uint16_t *q_norm, const uint16_t *k_norm, const int *pos, int L,
                  uint16_t *q, uint16_t *k) {
    constexpr int half = qwen3_5_spec::rope_dim / 2;
    float inv_freq[half];
    for (int j = 0; j < half; j++) inv_freq[j] = 1.0f / std::pow(qwen3_5_spec::rope_theta, (float)(2 * j) / (float)qwen3_5_spec::rope_dim);
#pragma omp parallel for num_threads(kThreads) if (L > 4)
    for (int token = 0; token < L; token++) {
        float cosines[half], sines[half];
        for (int j = 0; j < half; j++) {
            const float angle = inv_freq[j] * (float)pos[token];
            cosines[j] = round_to_bf16((float)std::cos((double)angle));
            sines[j] = round_to_bf16((float)std::sin((double)angle));
        }
        for (int is_k = 0; is_k < 2; is_k++) {
            const int heads = is_k ? ATT_KV_HEADS : qwen3_5_spec::num_attention_heads;
            const uint16_t *src = qkv + (size_t)token * ATT_QKV + (is_k ? qwen3_5_spec::attn_k_at : qwen3_5_spec::attn_q_at);
            const uint16_t *norm_weight = is_k ? k_norm : q_norm;
            uint16_t *dst = (is_k ? k : q) + (size_t)token * heads * HEAD_DIM;
            for (int head = 0; head < heads; head++) {
                const uint16_t *head_in = src + head * HEAD_DIM;
                double sum_squares = 0;
                for (int i = 0; i < HEAD_DIM; i++) sum_squares += (double)from_bf16(head_in[i]) * from_bf16(head_in[i]);
                const float inv_rms = (float)(1.0 / std::sqrt(sum_squares / HEAD_DIM + qwen3_5_spec::rms_norm_eps));
                float normed[HEAD_DIM];
                for (int i = 0; i < HEAD_DIM; i++) normed[i] = from_bf16(head_in[i]) * from_bf16(norm_weight[i]) * inv_rms;
                uint16_t *head_out = dst + head * HEAD_DIM;
                for (int i = 0; i < half; i++) {
                    head_out[i] = to_bf16(normed[i] * cosines[i] - normed[i + half] * sines[i]);
                    head_out[i + half] = to_bf16(normed[i + half] * cosines[i] + normed[i] * sines[i]);
                }
                for (int i = qwen3_5_spec::rope_dim; i < HEAD_DIM; i++) head_out[i] = to_bf16(normed[i]);
            }
        }
    }
}

void attention(const uint16_t *q, const uint16_t *gate, int gate_row_stride, const uint16_t *k_cache,
               const uint16_t *v_cache, int L, int offset, uint16_t *out) {
    const int q_heads_per_kv_head = qwen3_5_spec::num_attention_heads / ATT_KV_HEADS;
    const int rows_max = offset + L;
    // K and V once as f32
    std::vector<float> k_float((size_t)rows_max * DK), v_float((size_t)rows_max * DV);
    for (size_t i = 0; i < k_float.size(); i++) {
        k_float[i] = from_bf16(k_cache[i]);
        v_float[i] = from_bf16(v_cache[i]);
    }
#pragma omp parallel num_threads(kThreads)
    {
        std::vector<float> scores(rows_max);
#pragma omp for schedule(dynamic)
        for (int token_head = 0; token_head < L * qwen3_5_spec::num_attention_heads; token_head++) {
            const int token = token_head / qwen3_5_spec::num_attention_heads, head = token_head % qwen3_5_spec::num_attention_heads;
            const int kv_head = head / q_heads_per_kv_head;
            const int rows = offset + token + 1;   // causal: the cache up to this token
            float q_row[HEAD_DIM];
            for (int d = 0; d < HEAD_DIM; d++) q_row[d] = from_bf16(q[((size_t)token * qwen3_5_spec::num_attention_heads + head) * HEAD_DIM + d]);
            float max_score = -1e30f;
            for (int row = 0; row < rows; row++) {
                scores[row] = dot256(q_row, &k_float[(size_t)row * DK + kv_head * HEAD_DIM]) / 16.0f;
                max_score = std::max(max_score, scores[row]);
            }
            double sum = 0;
            for (int row = 0; row < rows; row++) sum += (scores[row] = std::exp(scores[row] - max_score));
            float weighted[HEAD_DIM] = {};
            for (int row = 0; row < rows; row++) {
                const float *v_row = &v_float[(size_t)row * DV + kv_head * HEAD_DIM];
                for (int d = 0; d < HEAD_DIM; d++) weighted[d] += scores[row] * v_row[d];
            }
            for (int d = 0; d < HEAD_DIM; d++) {
                const float gate_value = from_bf16(gate[(size_t)token * gate_row_stride + head * HEAD_DIM + d]);
                out[((size_t)token * qwen3_5_spec::num_attention_heads + head) * HEAD_DIM + d] =
                    to_bf16((float)(weighted[d] / sum) / (1.0f + std::exp(-gate_value)));
            }
        }
    }
}

routing route(const uint16_t *x, int L, const float *router, const float *shared_expert_gate) {
    routing result;
    result.ids.assign((size_t)L * TOPK, 0);
    result.weight.assign((size_t)L * TOPK, 0.0f);
    result.shared.assign(L, 0.0f);
    std::vector<float> logits((size_t)L * EXPERTS);
    matmul_kn(x, router, L, D, EXPERTS, logits.data());
    for (int token = 0; token < L; token++) {
        const float *token_logits = &logits[(size_t)token * EXPERTS];
        std::vector<int> ranked(EXPERTS);
        std::iota(ranked.begin(), ranked.end(), 0);
        std::partial_sort(ranked.begin(), ranked.begin() + TOPK, ranked.end(),
                          [&](int left, int right) { return token_logits[left] > token_logits[right]; });
        const double max_logit = token_logits[ranked[0]];
        double sum = 0;
        for (int pick = 0; pick < TOPK; pick++) sum += std::exp((double)token_logits[ranked[pick]] - max_logit);
        for (int pick = 0; pick < TOPK; pick++) {
            result.ids[(size_t)token * TOPK + pick] = ranked[pick];
            result.weight[(size_t)token * TOPK + pick] =
                round_to_bf16((float)(std::exp((double)token_logits[ranked[pick]] - max_logit) / sum));
        }
        double shared_logit = 0;
        for (int k = 0; k < D; k++) shared_logit += (double)from_bf16(x[(size_t)token * D + k]) * shared_expert_gate[k];
        result.shared[token] = round_to_bf16((float)(1.0 / (1.0 + std::exp(-shared_logit))));
    }
    return result;
}

}  // namespace cpux
