// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include <cstdlib>
#include "eg2_audio_attention.hpp"
#include "eg2_tower_ops.hpp"
#include "eg2_avx512.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <vector>
#include <immintrin.h>
#include <omp.h>

namespace eg2_tower {

void create_sliding_window_attention_mask(
    int seq_len,
    int sliding_window_left,
    int sliding_window_right,
    std::vector<int> &mask

){
    mask.assign((size_t)seq_len * seq_len, 0);
    for (int q_idx = 0; q_idx < seq_len; ++q_idx) {
        for (int kv_idx = 0; kv_idx < seq_len; ++kv_idx) {
            int dist = q_idx - kv_idx;
            bool left_mask = (dist >= 0) && (dist < sliding_window_left);
            bool right_mask = (dist < 0) && (-dist < sliding_window_right);

            if (left_mask || right_mask) {
                mask[q_idx * seq_len + kv_idx] = 1;
            } else {
                mask[q_idx * seq_len + kv_idx] = 0;
            }
        }
    }
}
void convert_mask_to_blocked(
    std::vector<int> &input_mask, // [seq_len, seq_len]
    int chunk_size,
    int attention_context_left,
    int attention_context_right,
    std::vector<int> &blocked_mask, // [num_chunks, chunk_size, context_size],
    int &num_blocks,
    int &context_size
) {
    int seq_len = std::round(std::sqrt(input_mask.size()));
    int max_past_horizon = attention_context_left - 1;
    int max_future_horizon = attention_context_right;

    num_blocks = (seq_len + chunk_size - 1) / chunk_size;
    context_size = chunk_size + max_past_horizon + max_future_horizon;

    blocked_mask.assign((size_t)num_blocks * chunk_size * context_size, 0);

    for (int b = 0; b < num_blocks; ++b) {
        for (int c = 0; c < chunk_size; ++c) {
            int q_idx = b * chunk_size + c;
            for (int ctx = 0; ctx < context_size; ++ctx) {
                int kv_idx = b * chunk_size + ctx - max_past_horizon;
                int out_idx = b * chunk_size * context_size + c * context_size + ctx;

                if (q_idx >= 0 && q_idx < seq_len && kv_idx >= 0 && kv_idx < seq_len) {
                    blocked_mask[out_idx] = input_mask[q_idx * seq_len + kv_idx];
                } else {
                    blocked_mask[out_idx] = 0;
                }
            }
        }
    }
}

// ============================================================================
// AVX512 dot product of bf16 vectors (returns float32)
// ============================================================================
static inline float avx512_dot_bf16(const bf16* a, const bf16* b, int len) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    int k = 0;
    for (; k + 32 <= len; k += 32) {
        acc0 = _mm512_fmadd_ps(load_bfloat16_to_m512(a + k),
                                load_bfloat16_to_m512(b + k), acc0);
        acc1 = _mm512_fmadd_ps(load_bfloat16_to_m512(a + k + 16),
                                load_bfloat16_to_m512(b + k + 16), acc1);
    }
    __m512 acc = _mm512_add_ps(acc0, acc1);
    for (; k + 16 <= len; k += 16) {
        acc = _mm512_fmadd_ps(load_bfloat16_to_m512(a + k),
                               load_bfloat16_to_m512(b + k), acc);
    }
    float sum = _mm512_reduce_add_ps(acc);
    for (; k < len; k++) {
        sum += (float)a[k] * (float)b[k];
    }
    return sum;
}

void audio_attention(
    const bf16* q,
    const bf16* k,
    const bf16* v,
    const bf16* rel_keys,
    const std::vector<std::vector<int>>& block_attention_mask_per_audio,
    const std::vector<int>& num_blocks_per_audio,
    const std::vector<int>& seq_len_per_audio,
    const std::vector<int>& start_per_audio,
    bf16* output,
    int chunk_size,
    int context_left,
    int context_right,
    int num_heads,
    int head_dim,
    int hidden_size,
    int num_positions,
    float softcap,
    float invalid_logits_value,
    int threads,
    int row_lo,
    int row_hi
) {
    const int past = context_left - 1;
    const int cs = chunk_size + past + context_right;
    const int P = num_positions, C = chunk_size, H = hidden_size;
    const int hd_vecs = head_dim / 16;
    const float inv_softcap = 1.0f / softcap;
    // the tasks: (clip, block, head) of the blocks with rows in [row_lo, row_hi), from block blk0[i] of clip i
    const size_t NA = block_attention_mask_per_audio.size();
    std::vector<int> task0(NA + 1, 0), blk0(NA, 0);
    for (size_t i = 0; i < NA; i++) {
        const int s = start_per_audio[i], lo = std::max(0, row_lo - s), hi = std::min(seq_len_per_audio[i], row_hi - s);
        blk0[i] = lo / chunk_size;
        const int nb = hi > lo ? std::min(num_blocks_per_audio[i], (hi + chunk_size - 1) / chunk_size) - blk0[i] : 0;
        task0[i + 1] = task0[i] + std::max(0, nb) * num_heads;
    }
    static const std::vector<bf16> zero_row(4096, bf16(0));
    if (H > (int)zero_row.size() || hd_vecs > 16 || head_dim % 16) throw std::runtime_error("audio_attention: unsupported shape");

    #pragma omp parallel num_threads(threads)
    {
        std::vector<float> bd((size_t)C * P), w((size_t)C * cs);
        #pragma omp for schedule(dynamic, 4)
        for (int t = 0; t < task0.back(); t++) {
            const int i = (int)(std::upper_bound(task0.begin(), task0.end(), t) - task0.begin()) - 1;
            const int blk = blk0[i] + (t - task0[i]) / num_heads, h = (t - task0[i]) % num_heads;
            // rows from row_hi are not there yet: they read as zeros (the rows before them attend no later row)
            const int n = std::min(seq_len_per_audio[i], row_hi - start_per_audio[i]), ho = h * head_dim;
            const int c_lo = std::max(0, row_lo - start_per_audio[i] - blk * C);
            const bf16* qa = q + (size_t)start_per_audio[i] * H;
            const bf16* ka = k + (size_t)start_per_audio[i] * H;
            const bf16* va = v + (size_t)start_per_audio[i] * H;
            const int* mask = block_attention_mask_per_audio[i].data() + (size_t)blk * C * cs;
            auto row = [&](const bf16* a, int r) { return (r >= 0 && r < n) ? a + (size_t)r * H + ho : zero_row.data(); };
            const int rows = std::min(C, n - blk * C);

            // the query rows against the relative keys; the shift reads row f / (cs + 1), column f % (cs + 1) of
            // them (zero past column P) for the flat index f = c cs + ctx
            const int bd_rows = std::min(C, (rows * cs - 1) / (cs + 1) + 1);
            for (int c = 0; c < bd_rows; c++)
                for (int p = 0; p < P; p++) bd[c * P + p] = avx512_dot_bf16(row(qa, blk * C + c), rel_keys + (size_t)p * H + ho, head_dim);

            for (int c = 0; c < rows; c++) {
                const bf16* q_row = row(qa, blk * C + c);
                float* wr = &w[(size_t)c * cs];
                for (int ctx = 0; ctx < cs; ctx++) {
                    float s = avx512_dot_bf16(q_row, row(ka, blk * C + ctx - past), head_dim);
                    const int f = c * cs + ctx, col = f % (cs + 1);
                    s += col < P ? bd[(f / (cs + 1)) * P + col] : 0.0f;
                    s = std::tanh(s * inv_softcap) * softcap;
                    wr[ctx] = mask[c * cs + ctx] ? s : invalid_logits_value;
                }

                __m512 max_vec = _mm512_set1_ps(-1e30f);
                int ctx = 0;
                for (; ctx + 16 <= cs; ctx += 16) max_vec = _mm512_max_ps(max_vec, _mm512_loadu_ps(wr + ctx));
                float max_val = _mm512_reduce_max_ps(max_vec);
                for (; ctx < cs; ctx++) max_val = std::max(max_val, wr[ctx]);
                __m512 sum_vec = _mm512_setzero_ps();
                const __m512 max_broadcast = _mm512_set1_ps(max_val);
                ctx = 0;
                for (; ctx + 16 <= cs; ctx += 16) {
                    __m512 e = _mm512_exp_ps_corrected(_mm512_sub_ps(_mm512_loadu_ps(wr + ctx), max_broadcast));
                    _mm512_storeu_ps(wr + ctx, e);
                    sum_vec = _mm512_add_ps(sum_vec, e);
                }
                float sum_exp = _mm512_reduce_add_ps(sum_vec);
                for (; ctx < cs; ctx++) {
                    wr[ctx] = std::exp(wr[ctx] - max_val);
                    sum_exp += wr[ctx];
                }
                const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
                const __m512 inv_sum_vec = _mm512_set1_ps(inv_sum);
                ctx = 0;
                for (; ctx + 16 <= cs; ctx += 16) _mm512_storeu_ps(wr + ctx, _mm512_mul_ps(_mm512_loadu_ps(wr + ctx), inv_sum_vec));
                for (; ctx < cs; ctx++) wr[ctx] *= inv_sum;

                __m512 acc[16];
                for (int x = 0; x < hd_vecs; x++) acc[x] = _mm512_setzero_ps();
                for (ctx = 0; ctx < cs; ctx++) {
                    const __m512 wb = _mm512_set1_ps(wr[ctx]);
                    const bf16* v_row = row(va, blk * C + ctx - past);
                    for (int x = 0; x < hd_vecs; x++) acc[x] = _mm512_fmadd_ps(wb, load_bfloat16_to_m512(v_row + x * 16), acc[x]);
                }
                if (c < c_lo) continue;
                bf16* out_ptr = output + (size_t)(start_per_audio[i] + blk * C + c) * H + ho;
                for (int x = 0; x < hd_vecs; x++) store_m512_to_bfloat16(out_ptr + x * 16, acc[x]);
            }
        }
    }
}


} // namespace eg2_tower
