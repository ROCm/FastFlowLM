// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __SWEEP_NEXT_EDIT_PREFILL_HPP__
#define __SWEEP_NEXT_EDIT_PREFILL_HPP__
#include <cmath>
#include <cstring>
#include <vector>
#include "npu_utils/npu_utils.hpp"
#include "sweep_next_edit_model_def.hpp"
#include "sweep_next_edit_mm_bfp16.hpp"
#include "sweep_next_edit_launch.hpp"
#include "utils/avx512_util.hpp"

// #define SWEEP_NEXT_EDIT_PREFILL_PROFILE
#ifdef SWEEP_NEXT_EDIT_PREFILL_PROFILE
#define PREFILL_PROF_INIT() time_utils::time_point __prof_t = time_utils::now()
#define PREFILL_PROF_TICK(name)                                                \
    do {                                                                       \
        time_utils::time_point __prof_now = time_utils::now();                 \
        time_utils::time_with_unit __prof_d =                                  \
            time_utils::re_unit(time_utils::duration_us(__prof_t, __prof_now));\
        header_print("prefill-prof", name << ": " << __prof_d.first << " "     \
                                          << __prof_d.second);                 \
        __prof_t = __prof_now;                                                 \
    } while (0)
#else
#define PREFILL_PROF_INIT() do {} while (0)
#define PREFILL_PROF_TICK(name) do {} while (0)
#endif

/// The prefill attention sequences for attn.xclbin (FLM_Xclbin generic_prefill_attention).
/// 1.5B, DH 128, 3 q heads per kv head: a copy of detail/mha MHA::Impl::_gen_mha_seq_d128_q3, which is written for
/// 24 q / 8 kv heads: there the fourth compute unit starts at q head 18 and kv head 6. Here those are 3 * Heads / 4
/// and Heads / 4.
/// 0.5B, DH 64, 4 q heads per kv head: a copy of detail/mha MHA::Impl::_gen_mha_seq_d64_q4.
namespace sne_mha {

static constexpr uint32_t L_BEGIN_ADDR = 15360;
static constexpr uint32_t L_END_ADDR = 25088;
static constexpr uint32_t WINDOW_SIZE_ADDR = 36992;
static constexpr int CT_CHUNK = 16;
static constexpr int CHUNK = CT_CHUNK * 8;
static constexpr int HEAD_DIM = 128;

inline void gen_mha_seq_d128_q3(npu_sequence* seq, const int num_kv_heads, const uint32_t L_begin, const uint32_t L_end, const uint32_t MAX_L, const bool is_sliding_window, const int WINDOW_SIZE){
    static constexpr npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    // some renames for brief
    const int lc = CT_CHUNK; // length per CT, renamed for clarity
    const int Heads = num_kv_heads * 3;
    const int DH = HEAD_DIM;
    const int Num_of_d_in_KV_cache = num_kv_heads / 2;
    //
    const uint32_t KV_CACHE_SIZE = MAX_L * DH * num_kv_heads * 2;
    const int cu3_first_head = 3 * Heads / 4;
    const int cu3_first_kv_head = Heads / 4;
    if (Heads % 12 != 0 || L_begin >= L_end || L_begin % CHUNK != 0 || L_end % CHUNK != 0 || is_sliding_window){
        throw std::runtime_error("sweep_next_edit_npu: mha parameter check failed");
    }
    seq->clear_cmds();

    int using_window_size = is_sliding_window ? WINDOW_SIZE : (L_end);
    for (int row = 2; row < 6; row++){
        for (int col = 0; col < 8; col++){
            npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, L_BEGIN_ADDR, L_begin);
            seq->rtp_write(tile, L_END_ADDR, L_end);
            seq->rtp_write(tile, WINDOW_SIZE_ADDR, using_window_size);
        }
    }
    // each CU has 8 CTs and works on 1 head.
    int all_data_size = L_end - L_begin;
    // each round, each CU works on 1 head and lc * 8 of l, total_cols / 2 is corresponding to the number of CUs
    const int data_per_round = lc * 8;
    // zero padding the last round if necessary
    const int down_rounds = (all_data_size + data_per_round - 1) / data_per_round;
    for (int head = 0; head < Heads / 4; head++){
        for (int round = 0; round < down_rounds; round++){
            int Lq_current = L_begin + round * data_per_round;
            int kv_begin = ((Lq_current - using_window_size) > 0) ? (Lq_current - using_window_size) : 0;
            int kv_length = Lq_current - kv_begin + data_per_round;
            LOG_VERBOSE(1, "Round " << round << " Lq_current " << Lq_current << " kv_begin " << kv_begin << " kv_length " << kv_length << std::endl);

            int bd_offset = (round % 2) * 8;
            LOG_VERBOSE(1, "bd_offset: " << bd_offset << std::endl);

            // cu 0, 1, 2
            for (int cu = 0; cu < 3; cu++){
                int head_offset = head * 3 + cu;
                LOG_VERBOSE(1, "head_offset: " << head_offset << std::endl);
                for (int col = 0; col < 2; col++){
                    // receive y
                    size_t y_offset = head_offset * DH + round * data_per_round * DH * Heads + col * lc * 4 * DH * Heads;
                    seq->npu_dma_memcpy_nd(
                        2, 0,
                        S2MM, IT[cu][col],
                        (npu_bd_id)(bd_offset + 0), it_channel_0,
                        {0, 0, 0, (uint32_t)y_offset},
                        {1, 1, (uint32_t)4 * lc, (uint32_t)(DH)},
                        {0, 0, (uint32_t)DH * Heads, 1},
                        -1, 0, true
                    );
                }
                // send q
                size_t q_offset = head_offset * DH + round * data_per_round * DH * Heads;
                seq->npu_dma_memcpy_nd(
                    2, 1,
                    MM2S, IT[cu][0],
                    (npu_bd_id)(bd_offset + 1), it_channel_0,
                    {0, 0, 0, (uint32_t)q_offset},
                    {1, 1, (uint32_t)lc * 4, (uint32_t)(DH)},
                    {0, 0, (uint32_t)DH * Heads, 1},
                    -1, 0, false
                );
                seq->npu_dma_memcpy_nd(
                    2, 1,
                    MM2S, IT[cu][0],
                    (npu_bd_id)(bd_offset + 2), it_channel_1,
                    {0, 0, 0, (uint32_t)(q_offset + (size_t)lc * 4 * DH * Heads)},
                    {1, 1, (uint32_t)lc * 4, (uint32_t)(DH)},
                    {0, 0, (uint32_t)DH * Heads, 1},
                    -1, 0, false
                );
            } // cu
            int kv_chunk_offset = head / Num_of_d_in_KV_cache;
            int kv_head_offset = head % Num_of_d_in_KV_cache;
            LOG_VERBOSE(1, "kv_chunk_offset: " << kv_chunk_offset << " kv_head_offset: " << kv_head_offset << std::endl);
            // send k
            size_t k_offset = kv_chunk_offset * MAX_L * Num_of_d_in_KV_cache * DH + kv_head_offset * DH + kv_begin * DH * Num_of_d_in_KV_cache;
            seq->npu_dma_memcpy_nd(
                2, 2,
                MM2S, IT[0][1],
                (npu_bd_id)(bd_offset + 3), it_channel_0,
                {0, 0, 0, (uint32_t)k_offset},
                {1, (uint32_t)kv_length / 128, (uint32_t)128, (uint32_t)(DH)},
                {0, (uint32_t)128 * DH * Num_of_d_in_KV_cache, (uint32_t)DH * Num_of_d_in_KV_cache, 1},
                -1, 0, false
            );
            // send v
            size_t v_offset = kv_chunk_offset * MAX_L * Num_of_d_in_KV_cache * DH + kv_head_offset * DH + kv_begin * DH * Num_of_d_in_KV_cache + KV_CACHE_SIZE / 2;
            seq->npu_dma_memcpy_nd(
                2, 2,
                MM2S, IT[0][1],
                (npu_bd_id)(bd_offset + 4), it_channel_1,
                {0, 0, 0, (uint32_t)v_offset},
                {1, (uint32_t)kv_length / 128, (uint32_t)128, (uint32_t)(DH)},
                {0, (uint32_t)128 * DH * Num_of_d_in_KV_cache, (uint32_t)DH * Num_of_d_in_KV_cache, 1},
                -1, 0, false
            );
            // cu 3
            int head_offset = head + cu3_first_head;
            LOG_VERBOSE(1, "head_offset: " << head_offset << std::endl);
            for (int col = 0; col < 2; col++){
                // receive y
                size_t y_offset = head_offset * DH + round * data_per_round * DH * Heads + col * lc * 4 * DH * Heads;
                seq->npu_dma_memcpy_nd(
                    2, 0,
                    S2MM, IT[3][col],
                    (npu_bd_id)(bd_offset + 0), it_channel_0,
                    {0, 0, 0, (uint32_t)y_offset},
                    {1, 1, (uint32_t)4 * lc, (uint32_t)(DH)},
                    {0, 0, (uint32_t)DH * Heads, 1},
                    -1, 0, true
                );
            }
            // send q
            size_t q_offset = head_offset * DH + round * data_per_round * DH * Heads;
            seq->npu_dma_memcpy_nd(
                2, 1,
                MM2S, IT[3][0],
                (npu_bd_id)(bd_offset + 1), it_channel_0,
                {0, 0, 0, (uint32_t)q_offset},
                {1, 1, (uint32_t)lc * 4, (uint32_t)(DH)},
                {0, 0, (uint32_t)DH * Heads, 1},
                -1, 0, false
            );
            seq->npu_dma_memcpy_nd(
                2, 1,
                MM2S, IT[3][0],
                (npu_bd_id)(bd_offset + 2), it_channel_1,
                {0, 0, 0, (uint32_t)(q_offset + (size_t)lc * 4 * DH * Heads)},
                {1, 1, (uint32_t)lc * 4, (uint32_t)(DH)},
                {0, 0, (uint32_t)DH * Heads, 1},
                -1, 0, false
            );
            kv_head_offset = (head / 3 + cu3_first_kv_head) % Num_of_d_in_KV_cache;
            kv_chunk_offset = (head / 3 + cu3_first_kv_head) / Num_of_d_in_KV_cache;
            LOG_VERBOSE(1, "kv_chunk_offset: " << kv_chunk_offset << " kv_head_offset: " << kv_head_offset << std::endl);
            // send k
            k_offset = kv_chunk_offset * MAX_L * Num_of_d_in_KV_cache * DH + kv_head_offset * DH + kv_begin * DH * Num_of_d_in_KV_cache;
            seq->npu_dma_memcpy_nd(
                2, 2,
                MM2S, IT[3][1],
                (npu_bd_id)(bd_offset + 3), it_channel_0,
                {0, 0, 0, (uint32_t)k_offset},
                {1, (uint32_t)kv_length / 128, (uint32_t)128, (uint32_t)(DH)},
                {0, (uint32_t)128 * DH * Num_of_d_in_KV_cache, (uint32_t)DH * Num_of_d_in_KV_cache, 1},
                -1, 0, false
            );
            // send v
            v_offset = kv_chunk_offset * MAX_L * Num_of_d_in_KV_cache * DH + kv_head_offset * DH + kv_begin * DH * Num_of_d_in_KV_cache + KV_CACHE_SIZE / 2;
            seq->npu_dma_memcpy_nd(
                2, 2,
                MM2S, IT[3][1],
                (npu_bd_id)(bd_offset + 4), it_channel_1,
                {0, 0, 0, (uint32_t)v_offset},
                {1, (uint32_t)kv_length / 128, (uint32_t)128, (uint32_t)(DH)},
                {0, (uint32_t)128 * DH * Num_of_d_in_KV_cache, (uint32_t)DH * Num_of_d_in_KV_cache, 1},
                -1, 0, false
            );
            if (round > 0){
                for (int cu = 0; cu < 4; cu++){
                    for (int col = 0; col < 2; col++){
                        seq->npu_dma_wait(
                            IT[cu][col],
                            S2MM,
                            it_channel_0
                        );
                    } // col
                } // cu
            }// round > 0
        }// round
        for (int cu = 0; cu < 4; cu++){
            for (int col = 0; col < 2; col++){
                seq->npu_dma_wait(
                    IT[cu][col],
                    S2MM,
                    it_channel_0
                );
            } // col
        } // cu
    } // head
    seq->cmds2seq();
}

static constexpr uint32_t D64_L_BEGIN_ADDR = 59392;
static constexpr uint32_t D64_L_END_ADDR = 12416;
static constexpr uint32_t D64_WINDOW_SIZE_ADDR = 45184;
static constexpr int D64_CT_CHUNK = 32;
static constexpr int D64_CHUNK = D64_CT_CHUNK * 8;
static constexpr int D64_HEAD_DIM = 64;

inline void gen_mha_seq_d64_q4(npu_sequence* seq, const int num_kv_heads, const uint32_t L_begin, const uint32_t L_end, const uint32_t MAX_L, const bool is_sliding_window, const int WINDOW_SIZE){
    static constexpr npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    static constexpr int num_cu = 4;
    const int lc = D64_CT_CHUNK;
    const int Heads = num_kv_heads * 4;
    const int DH = D64_HEAD_DIM;
    const int Num_of_d_in_KV_cache = num_kv_heads / 2;
    const uint32_t KV_CACHE_SIZE = MAX_L * DH * num_kv_heads * 2;
    if (L_begin >= L_end || L_begin % D64_CHUNK != 0 || L_end % D64_CHUNK != 0 || is_sliding_window){
        throw std::runtime_error("sweep_next_edit_npu: mha parameter check failed");
    }
    seq->clear_cmds();

    int using_window_size = is_sliding_window ? WINDOW_SIZE : (L_end);
    for (int row = 2; row < 6; row++){
        for (int col = 0; col < 8; col++){
            npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, D64_L_BEGIN_ADDR, L_begin);
            seq->rtp_write(tile, D64_L_END_ADDR, L_end);
            seq->rtp_write(tile, D64_WINDOW_SIZE_ADDR, using_window_size);
        }
    }
    int all_data_size = L_end - L_begin;
    const int data_per_round = D64_CHUNK;
    const int down_rounds = (all_data_size + data_per_round - 1) / data_per_round;

    for (int head = 0; head < Heads / num_cu; head++){
        for (int round = 0; round < down_rounds; round++){
            int Lq_current = L_begin + round * data_per_round;
            int kv_begin = ((Lq_current - using_window_size) > 0) ? (Lq_current - using_window_size) : 0;
            int kv_length = Lq_current - kv_begin + data_per_round;
            int bd_offset = (round % 2) * 8;

            for (int cu = 0; cu < num_cu; cu++){
                int head_offset = head * num_cu + cu;
                for (int col = 0; col < 2; col++){
                    // receive y
                    size_t y_offset = head_offset * DH + (round * data_per_round + col * lc * 4) * DH * Heads;
                    seq->npu_dma_memcpy_nd(
                        2, 0,
                        S2MM, IT[cu][col],
                        (npu_bd_id)(bd_offset + 0), it_channel_0,
                        {0, 0, 0, (uint32_t)y_offset},
                        {1, 1, (uint32_t)4 * lc, (uint32_t)(DH)},
                        {0, 0, (uint32_t)DH * Heads, 1},
                        -1, 0, true
                    );
                }
                // send q
                size_t q_offset = head_offset * DH + round * data_per_round * DH * Heads;
                seq->npu_dma_memcpy_nd(
                    2, 1,
                    MM2S, IT[cu][0],
                    (npu_bd_id)(bd_offset + 1), it_channel_0,
                    {0, 0, 0, (uint32_t)q_offset},
                    {1, 1, (uint32_t)lc * 4, (uint32_t)(DH)},
                    {0, 0, (uint32_t)DH * Heads, 1},
                    -1, 0, false
                );
                seq->npu_dma_memcpy_nd(
                    2, 1,
                    MM2S, IT[cu][0],
                    (npu_bd_id)(bd_offset + 2), it_channel_1,
                    {0, 0, 0, (uint32_t)(q_offset + (size_t)lc * 4 * DH * Heads)},
                    {1, 1, (uint32_t)lc * 4, (uint32_t)(DH)},
                    {0, 0, (uint32_t)DH * Heads, 1},
                    -1, 0, false
                );
            } // cu

            int kv_head_offset = head;
            int kv_chunk_offset = kv_head_offset / Num_of_d_in_KV_cache;
            int kv_head_offset_in_chunk = kv_head_offset % Num_of_d_in_KV_cache;
            size_t k_offset = kv_chunk_offset * MAX_L * DH * Num_of_d_in_KV_cache + kv_head_offset_in_chunk * DH + kv_begin * DH * Num_of_d_in_KV_cache;
            seq->npu_dma_memcpy_nd(
                2, 2,
                MM2S, IT[1][1],
                (npu_bd_id)(bd_offset + 3), it_channel_0,
                {0, 0, 0, (uint32_t)k_offset},
                {1, (uint32_t)kv_length / 256, (uint32_t)256, (uint32_t)(DH)},
                {0, (uint32_t)256 * DH * Num_of_d_in_KV_cache, (uint32_t)DH * Num_of_d_in_KV_cache, 1},
                -1, 0, false
            );
            size_t v_offset = kv_chunk_offset * MAX_L * DH * Num_of_d_in_KV_cache + kv_head_offset_in_chunk * DH + kv_begin * DH * Num_of_d_in_KV_cache + KV_CACHE_SIZE / 2;
            seq->npu_dma_memcpy_nd(
                2, 2,
                MM2S, IT[1][1],
                (npu_bd_id)(bd_offset + 4), it_channel_1,
                {0, 0, 0, (uint32_t)v_offset},
                {1, (uint32_t)kv_length / 256, (uint32_t)256, (uint32_t)(DH)},
                {0, (uint32_t)256 * DH * Num_of_d_in_KV_cache, (uint32_t)DH * Num_of_d_in_KV_cache, 1},
                -1, 0, false
            );
            if (round > 0){
                for (int cu = 0; cu < num_cu; cu++){
                    for (int col = 0; col < 2; col++){
                        seq->npu_dma_wait(
                            IT[cu][col],
                            S2MM,
                            it_channel_0
                        );
                    } // col
                } // cu
            }// round > 0
        }// round
        for (int cu = 0; cu < num_cu; cu++){
            for (int col = 0; col < 2; col++){
                seq->npu_dma_wait(
                    IT[cu][col],
                    S2MM,
                    it_channel_0
                );
            } // col
        } // cu
    } // head
    seq->cmds2seq();
}

/// @brief chunk of the attention kernel: L_begin / L_end of a call are multiples of it
inline int chunk_of(mha_type_t t) { return t == mha_d64_q4 ? D64_CHUNK : CHUNK; }

inline void gen_mha_seq(mha_type_t t, npu_sequence* seq, const int num_kv_heads, const uint32_t L_begin, const uint32_t L_end, const uint32_t MAX_L){
    if (t == mha_d64_q4) {
        gen_mha_seq_d64_q4(seq, num_kv_heads, L_begin, L_end, MAX_L, false, -1);
    } else {
        gen_mha_seq_d128_q3(seq, num_kv_heads, L_begin, L_end, MAX_L, false, -1);
    }
}

}  // namespace sne_mha

inline bf16 sne_bf16_rne(f32 f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        u |= 0x00400000u;
    } else {
        u += 0x7FFFu + ((u >> 16) & 1u);
    }
    const uint16_t h = (uint16_t)(u >> 16);
    bf16 b;
    std::memcpy(static_cast<void*>(&b), &h, 2);
    return b;
}

inline void sne_store_bf16x16_rne(uint16_t* dst, __m512 v) {
    const __m512i u = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    const __m512i rounded = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst), _mm512_cvtepi32_epi16(_mm512_srli_epi32(rounded, 16)));
}

inline __m512 sne_load_bf16x16(const bf16* src) {
    return bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src)));
}

/// @brief Row geometry of one prefill call.
///
/// The gemms run over the L_in new tokens only. The attention kernel works in
/// whole chunks, so its q / output rows start L_offset rows before the first
/// new token and run to L_end_chunked.
struct sweep_next_edit_prefill_shape {
    int L_in = 0;             ///< tokens handed to this call
    int L_begin = 0;          ///< context length before this call
    int L_offset = 0;         ///< attention rows in front of the first new token
    int L_padded = 0;         ///< attention rows
    int L_begin_chunked = 0;  ///< chunk-aligned start fed to the mha kernel
    int L_end_chunked = 0;    ///< chunk-aligned end fed to the mha kernel
};

/// @brief One prefill pass over the model, one layer at a time.
///
/// Projections: bfp16 gemms on mm_bfp16.xclbin with weights packed once at load.
/// Attention: attn.xclbin over the layer's kv cache. Norms, biases, RoPE and
/// SiLU run on the host in fp32; the residual stream stays fp32.
struct sweep_next_edit_prefill_context {
    using mm_t = sweep_next_edit_mm_bfp16;

    sweep_next_edit_desc* desc;
    npu_xclbin_manager* npu;
    npu_app_manager* mm_app_manager;
    npu_app_manager* mha_app_manager;
    mm_t mm;
    npu_app mha_engine;
    sne_launch ll;
#if !defined(FLM_USE_HRX)
    std::vector<std::unique_ptr<xrt::runlist>> attn_rl;
    std::vector<const void*> attn_rl_kv;
#endif

    std::vector<buffer<u8>> w;
    std::vector<std::vector<f32>> bq;
    std::vector<std::vector<f32>> bv;

    static constexpr int L_MIN = 256;
    static constexpr int GROUP_ROUNDS = 3;
    static constexpr double ATTN_CPU_MAX_WORK = 6.0e5;
    static constexpr double ATTN_CPU_MAX_WORK_SWITCH = 4.0e4;

    uint32_t MAX_L = 0;
    size_t K03_offset = 0;
    size_t K47_offset = 0;
    size_t V03_offset = 0;
    size_t V47_offset = 0;
    int L_begin_chunked_old = -1;
    int L_end_chunked_old = -1;
    int rows_cap = 0;

    std::vector<f32> residual;
    std::vector<bf16> x;
    std::vector<f32> rope_cos;
    std::vector<f32> rope_sin;
    std::vector<f32> rms_inv;
    std::vector<f32> k_f32;
    std::vector<f32> v_f32;

    buffer<bf16> y_qkv;
    buffer<bf16> y_o;
    buffer<bf16> y_down;
    buffer<bf16> y_ug[4];
    buffer<bf16> q;
    buffer<bf16> attn_out;

    sweep_next_edit_prefill_context() {}
    sweep_next_edit_prefill_context(
        npu_xclbin_manager* npu,
        sweep_next_edit_desc* model_desc,
        LM_Config& config,
        uint32_t MAX_L
    ) : desc(model_desc), npu(npu), MAX_L(MAX_L) {
        this->mm_app_manager = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "mm_bfp16.xclbin"));
        // runlists need preemption off
        if (!npu->is_preemption_enabled()
            && this->ll.ensure(this->mm_app_manager, utils::path_join(config.exec_path, "xclbins", config.model_name, "sne_prefill.switches"))) {
            header_print("sne prefill", "attention shares the GEMM hardware context (control-packet switches)");
            this->mha_app_manager = this->mm_app_manager;
        } else {
            this->mha_app_manager = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "attn.xclbin"));
        }
        this->mm.init(npu, this->mm_app_manager, desc->D, desc->DQ, desc->DK, desc->DV, desc->intermediate_size);
        this->mha_engine = this->mha_app_manager->create_app();
        const bool d128_q3 = desc->mha_type == mha_d128_q3 && desc->DH == (uint32_t)sne_mha::HEAD_DIM && desc->num_heads == 3 * desc->num_kv_heads;
        const bool d64_q4 = desc->mha_type == mha_d64_q4 && desc->DH == (uint32_t)sne_mha::D64_HEAD_DIM && desc->num_heads == 4 * desc->num_kv_heads;
        if (!d128_q3 && !d64_q4) {
            throw std::runtime_error("sweep_next_edit_npu: no prefill attention kernel for this head_dim / q heads per kv head");
        }
        this->w.resize(desc->num_hidden_layers);
        this->bq.resize(desc->num_hidden_layers);
        this->bv.resize(desc->num_hidden_layers);
#if !defined(FLM_USE_HRX)
        this->attn_rl.resize(desc->num_hidden_layers);
        this->attn_rl_kv.assign(desc->num_hidden_layers, nullptr);
#endif
    }

    uint32_t get_chunk_size() { return sne_mha::chunk_of(desc->mha_type); }

    void set_max_length(uint32_t MAX_L) {
        this->MAX_L = MAX_L;
        this->L_begin_chunked_old = -1;
    }

    void set_kv_layout(size_t K03, size_t K47, size_t V03, size_t V47) {
        const size_t plane = (size_t)this->MAX_L * desc->DK / 2;
        if (K03 != 0 || K47 != plane || V03 != 2 * plane || V47 != 3 * plane) {
            throw std::runtime_error("sweep_next_edit_npu: the prefill attention sequence expects the K03 | K47 | V03 | V47 cache layout");
        }
        this->K03_offset = K03;
        this->K47_offset = K47;
        this->V03_offset = V03;
        this->V47_offset = V47;
        this->L_begin_chunked_old = -1;
    }

    /// @brief packs one layer's projections and keeps its q / v biases
    /// @param rope_rms_weights the decode rope buffer, already loaded: bq and bv sit behind the per-token part
    void load_layer(int layer_idx, Q4NX& q4nx, buffer<bf16>& rope_rms_weights) {
        sweep_next_edit_layer_weight_def& wd = *desc->weight_desc[layer_idx];
        this->w[layer_idx] = npu->create_bo_buffer<u8>(mm.layer_bytes);
        mm.pack_layer(wd, layer_idx, q4nx, this->w[layer_idx]);
        const u8* rope_base = reinterpret_cast<const u8*>(rope_rms_weights.data());
        const bf16* q_bias = reinterpret_cast<const bf16*>(rope_base + wd.attn_q_bias.offset);
        const bf16* v_bias = reinterpret_cast<const bf16*>(rope_base + wd.attn_v_bias.offset);
        this->bq[layer_idx].assign(desc->DQ, 0.0f);
        this->bv[layer_idx].assign(desc->DV, 0.0f);
        for (uint32_t i = 0; i < desc->DQ; i++) this->bq[layer_idx][i] = (f32)q_bias[i];
        for (uint32_t i = 0; i < desc->DV; i++) this->bv[layer_idx][i] = (f32)v_bias[i];
    }

    /// @brief one small gemm right after load: the first run on mm_bfp16.xclbin pays a one-time ~120 ms
    void warm_up() {
        this->setup(L_MIN, 0);
        mm.pack_x(mm_t::X_IN, this->x.data(), desc->D, 0, 1, desc->D);
        mm.run(mm_t::QKV, this->w[0], this->y_qkv, 0, 1);
    }

    /// @brief Computes the row geometry of a prefill call and readies the buffers.
    sweep_next_edit_prefill_shape setup(int L_in, int L_begin) {
        sweep_next_edit_prefill_shape s;
        s.L_in = L_in;
        s.L_begin = L_begin;
        const int chunk = sne_mha::chunk_of(desc->mha_type);
        s.L_begin_chunked = (L_begin / chunk) * chunk;
        s.L_offset = L_begin - s.L_begin_chunked;
        s.L_end_chunked = s.L_begin_chunked + (L_in + s.L_offset + L_MIN - 1) / L_MIN * L_MIN;
        s.L_padded = s.L_end_chunked - s.L_begin_chunked;

        const uint32_t D = desc->D;
        const uint32_t DQ = desc->DQ;
        const int rows = std::max(s.L_padded, (int)mm_t::rounds_of(L_in) * 256);
        if (rows > this->rows_cap) {
            this->rows_cap = rows;
            this->residual.assign((size_t)rows * D, 0.0f);
            this->x.assign((size_t)rows * D, bf16(0.0f));
            this->rms_inv.assign(rows, 0.0f);
            this->y_qkv = npu->create_bo_buffer<bf16>((size_t)rows * mm.proj[mm_t::QKV].N);
            this->y_o = npu->create_bo_buffer<bf16>((size_t)rows * mm.proj[mm_t::O].N);
            this->y_down = npu->create_bo_buffer<bf16>((size_t)rows * mm.proj[mm_t::DOWN].N);
            for (uint32_t u = 0; u < mm.ug_parts; u++) {
                this->y_ug[u] = npu->create_bo_buffer<bf16>((size_t)rows * mm.proj[mm_t::UG0 + u].N);
            }
            this->q = this->mha_engine.create_bo_buffer<bf16>((size_t)rows * DQ);
            this->attn_out = this->mha_engine.create_bo_buffer<bf16>((size_t)rows * DQ);
            mm.reserve_x(rows);
            this->_drop_attn_runlists();
        }
        this->q.memset(bf16(0.0f));
        this->q.sync_to_device();

        if (this->L_begin_chunked_old != s.L_begin_chunked || this->L_end_chunked_old != s.L_end_chunked) {
            sne_mha::gen_mha_seq(desc->mha_type, this->mha_engine.seq(), (int)desc->num_kv_heads,
                s.L_begin_chunked, s.L_end_chunked, this->MAX_L);
            this->L_begin_chunked_old = s.L_begin_chunked;
            this->L_end_chunked_old = s.L_end_chunked;
            this->_drop_attn_runlists();
        }

        const uint32_t half = desc->DH / 2;
        this->rope_cos.resize((size_t)L_in * half);
        this->rope_sin.resize((size_t)L_in * half);
        for (int t = 0; t < L_in; t++) {
            for (uint32_t i = 0; i < half; i++) {
                const double angle = (double)desc->inv_freq[i] * (double)(L_begin + t);
                this->rope_cos[(size_t)t * half + i] = (f32)std::cos(angle);
                this->rope_sin[(size_t)t * half + i] = (f32)std::sin(angle);
            }
        }
        return s;
    }

    /// @brief bf16 row t, where the embedding of new token t is written before begin()
    buffer<bf16> embed_row(int t) { return buffer<bf16>(this->x.data() + (size_t)t * desc->D, desc->D); }

    /// @brief the embeddings become the fp32 residual stream
    void begin(const sweep_next_edit_prefill_shape& s) {
        const size_t n = (size_t)s.L_in * desc->D;
        for (size_t i = 0; i < n; i++) this->residual[i] = (f32)this->x[i];
    }

    /// @brief the last token's hidden state, bf16, for the lm head (which applies the final norm)
    buffer<bf16> last_hidden(const sweep_next_edit_prefill_shape& s) {
        const uint32_t D = desc->D;
        bf16* dst = this->x.data();
        const f32* src = this->residual.data() + (size_t)(s.L_in - 1) * D;
        for (uint32_t i = 0; i < D; i++) dst[i] = sne_bf16_rne(src[i]);
        return buffer<bf16>(dst, D);
    }

    /// @brief rows [r0, r0 + n) of the new tokens; r0 % 256 == 0 so a group is whole gemm rounds
    struct rows_t {
        int r0 = 0;
        int n = 0;
    };

    /// @brief splits the new tokens into groups of about GROUP_ROUNDS gemm rounds: the host works on one group
    ///        while the NPU runs the next group's gemm
    std::vector<rows_t> _groups(int L_in) const {
        const int group_rounds = GROUP_ROUNDS;
        const int T = (int)mm_t::rounds_of(L_in);
        const int G = (T + group_rounds - 1) / group_rounds;
        std::vector<rows_t> g;
        int round = 0;
        for (int i = 0; i < G; i++) {
            const int rounds = T / G + (i < T % G ? 1 : 0);
            const int r0 = round * 256;
            const int r1 = std::min(L_in, (round + rounds) * 256);
            g.push_back({r0, r1 - r0});
            round += rounds;
        }
        return g;
    }

    /// @brief rms_norm(residual) * weight for rows g, packed straight into X slot `slot`
    void _rms_pack(rows_t g, const bf16* weight, mm_t::xslot_t slot) {
        const uint32_t D = desc->D;
        const f32 eps = desc->rms_eps;
        #pragma omp parallel for num_threads(sne_host_threads()) schedule(static)
        for (int t = g.r0; t < g.r0 + g.n; t++) {
            const f32* r = this->residual.data() + (size_t)t * D;
            __m512 acc = _mm512_setzero_ps();
            for (uint32_t i = 0; i < D; i += 16) {
                const __m512 v = _mm512_loadu_ps(r + i);
                acc = _mm512_fmadd_ps(v, v, acc);
            }
            this->rms_inv[t] = 1.0f / std::sqrt(_mm512_reduce_add_ps(acc) / (f32)D + eps);
        }
        const f32* res = this->residual.data();
        const f32* inv = this->rms_inv.data();
        mm.pack_x_with(slot, g.r0, g.n, D, [res, inv, weight, D](int t, uint32_t k, uint16_t* out) {
            const __m512 v = _mm512_loadu_ps(res + (size_t)t * D + k);
            const __m512 w = sne_load_bf16x16(weight + k);
            sne_store_bf16x16_rne(out, _mm512_mul_ps(_mm512_mul_ps(v, _mm512_set1_ps(inv[t])), w));
            return (const uint16_t*)out;
        });
    }

    /// @brief residual rows g += the first D columns of y (row pitch ldy)
    void _add_rows(rows_t g, buffer<bf16>& y, uint32_t ldy) {
        const uint32_t D = desc->D;
        sne_npu::sync_from_device_range(y, (size_t)g.r0 * ldy, (size_t)g.n * ldy);
        #pragma omp parallel for num_threads(sne_host_threads()) schedule(static)
        for (int t = g.r0; t < g.r0 + g.n; t++) {
            f32* r = this->residual.data() + (size_t)t * D;
            const bf16* src = y.data() + (size_t)t * ldy;
            for (uint32_t i = 0; i < D; i += 16) {
                _mm512_storeu_ps(r + i, _mm512_add_ps(_mm512_loadu_ps(r + i), sne_load_bf16x16(src + i)));
            }
        }
    }

    /// @brief for rows g: q = RoPE(q + bq) into the attention rows; K = RoPE(k + bk) - bk and V = v + bv into the
    ///        kv cache (the same rule as the decode layer, see README "K bias")
    void _qkv_to_cache(int layer_idx, const sweep_next_edit_prefill_shape& s, rows_t g, buffer<bf16>& kv_cache) {
        const uint32_t DH = desc->DH;
        const uint32_t half = DH / 2;
        const uint32_t DQ = desc->DQ;
        const uint32_t DK = desc->DK;
        const uint32_t DV = desc->DV;
        const uint32_t ldy = mm.proj[mm_t::QKV].N;
        const f32* bqv = this->bq[layer_idx].data();
        const f32* bkv = desc->k_bias[layer_idx].data();
        const f32* bvv = this->bv[layer_idx].data();
        sne_npu::sync_from_device_range(this->y_qkv, (size_t)g.r0 * ldy, (size_t)g.n * ldy);
        bf16* cache = kv_cache.data();
        #pragma omp parallel for num_threads(sne_host_threads()) schedule(static)
        for (int t = g.r0; t < g.r0 + g.n; t++) {
            const bf16* yrow = this->y_qkv.data() + (size_t)t * ldy;
            const f32* c = this->rope_cos.data() + (size_t)t * half;
            const f32* sn = this->rope_sin.data() + (size_t)t * half;
            bf16* qrow = this->q.data() + (size_t)(s.L_offset + t) * DQ;
            for (uint32_t h = 0; h < DQ / DH; h++) {
                const bf16* a = yrow + h * DH;
                const f32* ba = bqv + h * DH;
                for (uint32_t i = 0; i < half; i++) {
                    const f32 l = (f32)a[i] + ba[i];
                    const f32 r = (f32)a[i + half] + ba[i + half];
                    qrow[h * DH + i] = sne_bf16_rne(l * c[i] - r * sn[i]);
                    qrow[h * DH + i + half] = sne_bf16_rne(l * sn[i] + r * c[i]);
                }
            }
            const size_t pos = (size_t)(s.L_begin + t);
            bf16* k_lo = cache + this->K03_offset + pos * (DK / 2);
            bf16* k_hi = cache + this->K47_offset + pos * (DK / 2);
            bf16* v_lo = cache + this->V03_offset + pos * (DV / 2);
            bf16* v_hi = cache + this->V47_offset + pos * (DV / 2);
            const bf16* krow = yrow + DQ;
            for (uint32_t h = 0; h < DK / DH; h++) {
                bf16* dst = (h < DK / DH / 2 ? k_lo : k_hi) + (h % (DK / DH / 2)) * DH;
                const bf16* a = krow + h * DH;
                const f32* ba = bkv + h * DH;
                for (uint32_t i = 0; i < half; i++) {
                    const f32 l = (f32)a[i] + ba[i];
                    const f32 r = (f32)a[i + half] + ba[i + half];
                    dst[i] = sne_bf16_rne(l * c[i] - r * sn[i] - ba[i]);
                    dst[i + half] = sne_bf16_rne(l * sn[i] + r * c[i] - ba[i + half]);
                }
            }
            const bf16* vrow = yrow + DQ + DK;
            for (uint32_t i = 0; i < DV; i++) {
                bf16* dst = i < DV / 2 ? v_lo + i : v_hi + (i - DV / 2);
                *dst = sne_bf16_rne((f32)vrow[i] + bvv[i]);
            }
        }
        const size_t first = (size_t)(s.L_begin + g.r0);
        const size_t n = (size_t)g.n;
        sne_npu::sync_to_device_range(kv_cache, this->K03_offset + first * (DK / 2), n * (DK / 2));
        sne_npu::sync_to_device_range(kv_cache, this->K47_offset + first * (DK / 2), n * (DK / 2));
        sne_npu::sync_to_device_range(kv_cache, this->V03_offset + first * (DV / 2), n * (DV / 2));
        sne_npu::sync_to_device_range(kv_cache, this->V47_offset + first * (DV / 2), n * (DV / 2));
        sne_npu::sync_to_device_range(this->q, (size_t)(s.L_offset + g.r0) * DQ, n * DQ);
    }

    /// @brief rows g: hid = SiLU(gate) * up from the up|gate parts (512-row slabs: up, then gate), packed straight into X_HID
    void _glu_pack(rows_t g) {
        const uint32_t I = desc->intermediate_size;
        const uint32_t part_n = mm.proj[mm_t::UG0].N;
        const uint32_t part_k = part_n / 2;
        const uint32_t slab = mm_t::SLAB;
        for (uint32_t u = 0; u < mm.ug_parts; u++) {
            sne_npu::sync_from_device_range(this->y_ug[u], (size_t)g.r0 * part_n, (size_t)g.n * part_n);
        }
        const bf16* parts[4] = {nullptr, nullptr, nullptr, nullptr};
        for (uint32_t u = 0; u < mm.ug_parts; u++) parts[u] = this->y_ug[u].data();
        mm.pack_x_with(mm_t::X_HID, g.r0, g.n, I, [&parts, part_n, part_k, slab](int t, uint32_t k, uint16_t* out) {
            const uint32_t u = k / part_k;
            const uint32_t kk = k % part_k;
            const bf16* up = parts[u] + (size_t)t * part_n + 2 * slab * (kk / slab) + kk % slab;
            const __m512 g = sne_load_bf16x16(up + slab);
            const __m512 e = _mm512_exp_ps_corrected(_mm512_sub_ps(_mm512_setzero_ps(), g));
            const __m512 silu = _mm512_div_ps(g, _mm512_add_ps(_mm512_set1_ps(1.0f), e));
            sne_store_bf16x16_rne(out, _mm512_mul_ps(silu, sne_load_bf16x16(up)));
            return (const uint16_t*)out;
        });
    }

    /// @brief attention on the host for small batches: skips the two xclbin switches of the NPU attention.
    ///        fp32, causal, G q heads per kv head (G <= 4, DH <= 128, DH % 16 == 0); output rows as the NPU kernel
    ///        writes them.
    void _attn_cpu(const sweep_next_edit_prefill_shape& s, buffer<bf16>& kv_cache) {
        const int DH = (int)desc->DH;
        const int DQ = (int)desc->DQ;
        const int DK = (int)desc->DK;
        const int n_kv = (int)desc->num_kv_heads;
        const int G = (int)(desc->num_heads / desc->num_kv_heads);
        const int NI = DH / 16;
        const int per_plane = n_kv / 2;
        const int L_total = s.L_begin + s.L_in;
        const f32 scale = 1.0f / std::sqrt((f32)DH);
        if (G > 4 || NI > 8 || DH % 16 != 0) {
            throw std::runtime_error("sweep_next_edit_npu: host attention takes at most 4 q heads per kv head and DH <= 128");
        }
        if (s.L_begin > 0) {
            const size_t n = (size_t)s.L_begin * (DK / 2);
            sne_npu::sync_from_device_range(kv_cache, this->K03_offset, n);
            sne_npu::sync_from_device_range(kv_cache, this->K47_offset, n);
            sne_npu::sync_from_device_range(kv_cache, this->V03_offset, n);
            sne_npu::sync_from_device_range(kv_cache, this->V47_offset, n);
        }
        this->k_f32.resize((size_t)L_total * DK);
        this->v_f32.resize((size_t)L_total * DK);
        const bf16* cache = kv_cache.data();
        f32* kf = this->k_f32.data();
        f32* vf = this->v_f32.data();
        #pragma omp parallel for num_threads(sne_host_threads()) schedule(static)
        for (int j = 0; j < L_total; j++) {
            for (int kh = 0; kh < n_kv; kh++) {
                const size_t in_row = (size_t)j * (DK / 2) + (size_t)(kh % per_plane) * DH;
                const bf16* ks = cache + (kh < per_plane ? this->K03_offset : this->K47_offset) + in_row;
                const bf16* vs = cache + (kh < per_plane ? this->V03_offset : this->V47_offset) + in_row;
                f32* kd = kf + ((size_t)kh * L_total + j) * DH;
                f32* vd = vf + ((size_t)kh * L_total + j) * DH;
                for (int i = 0; i < DH; i += 16) {
                    _mm512_storeu_ps(kd + i, sne_load_bf16x16(ks + i));
                    _mm512_storeu_ps(vd + i, sne_load_bf16x16(vs + i));
                }
            }
        }
        const int items = n_kv * s.L_in;
        #pragma omp parallel num_threads(sne_host_threads())
        {
            std::vector<f32> sc((size_t)G * L_total);
            #pragma omp for schedule(dynamic, 4)
            for (int idx = items - 1; idx >= 0; idx--) {
                const int kh = idx % n_kv;
                const int t = idx / n_kv;
                const int P = s.L_begin + t + 1;
                const bf16* qrow = this->q.data() + (size_t)(s.L_offset + t) * DQ + (size_t)G * kh * DH;
                const f32* kbase = kf + (size_t)kh * L_total * DH;
                const f32* vbase = vf + (size_t)kh * L_total * DH;
                __m512 qv[4][8];
                for (int h = 0; h < G; h++) {
                    for (int i = 0; i < NI; i++) qv[h][i] = sne_load_bf16x16(qrow + h * DH + 16 * i);
                }
                for (int j = 0; j < P; j++) {
                    const f32* kr = kbase + (size_t)j * DH;
                    __m512 a[4];
                    for (int h = 0; h < G; h++) a[h] = _mm512_setzero_ps();
                    for (int i = 0; i < NI; i++) {
                        const __m512 kv = _mm512_loadu_ps(kr + 16 * i);
                        for (int h = 0; h < G; h++) a[h] = _mm512_fmadd_ps(qv[h][i], kv, a[h]);
                    }
                    for (int h = 0; h < G; h++) sc[(size_t)h * L_total + j] = _mm512_reduce_add_ps(a[h]) * scale;
                }
                for (int h = 0; h < G; h++) {
                    f32* sh = sc.data() + (size_t)h * L_total;
                    f32 mx = sh[0];
                    for (int j = 1; j < P; j++) mx = std::max(mx, sh[j]);
                    const __m512 mxv = _mm512_set1_ps(mx);
                    __m512 sumv = _mm512_setzero_ps();
                    for (int j = 0; j < P; j += 16) {
                        const __mmask16 m = P - j >= 16 ? (__mmask16)0xFFFF : (__mmask16)((1u << (P - j)) - 1);
                        const __m512 e = _mm512_exp_ps_corrected(_mm512_sub_ps(_mm512_maskz_loadu_ps(m, sh + j), mxv));
                        _mm512_mask_storeu_ps(sh + j, m, e);
                        sumv = _mm512_add_ps(sumv, _mm512_maskz_mov_ps(m, e));
                    }
                    const f32 inv = 1.0f / _mm512_reduce_add_ps(sumv);
                    __m512 o[8];
                    for (int i = 0; i < NI; i++) o[i] = _mm512_setzero_ps();
                    for (int j = 0; j < P; j++) {
                        const __m512 pj = _mm512_set1_ps(sh[j]);
                        const f32* vr = vbase + (size_t)j * DH;
                        for (int i = 0; i < NI; i++) o[i] = _mm512_fmadd_ps(pj, _mm512_loadu_ps(vr + 16 * i), o[i]);
                    }
                    bf16* out = this->attn_out.data() + (size_t)(s.L_offset + t) * DQ + (size_t)(G * kh + h) * DH;
                    const __m512 invv = _mm512_set1_ps(inv);
                    alignas(64) uint16_t tmp[16];
                    for (int i = 0; i < NI; i++) {
                        sne_store_bf16x16_rne(tmp, _mm512_mul_ps(o[i], invv));
                        std::memcpy(static_cast<void*>(out + 16 * i), tmp, sizeof(tmp));
                    }
                }
            }
        }
    }

    /// @brief host attention when L_in * (keys per query, on average) is at most this
    bool _attn_on_cpu(const sweep_next_edit_prefill_shape& s) const {
        const double work = (double)s.L_in * ((double)s.L_begin + 0.5 * s.L_in);
        return work <= (this->ll.ready ? ATTN_CPU_MAX_WORK_SWITCH : ATTN_CPU_MAX_WORK);
    }

    /// @brief True when this pass runs the attention on the switches (sweep_next_edit_launch.hpp): the caller then
    ///        holds the array lock from the first layer to the last.
    bool needs_array_lock(const sweep_next_edit_prefill_shape& s) {
        return this->ll.ready && !this->_attn_on_cpu(s);
    }

    void _drop_attn_runlists() {
#if !defined(FLM_USE_HRX)
        for (auto& rl : this->attn_rl) rl.reset();
        std::fill(this->attn_rl_kv.begin(), this->attn_rl_kv.end(), nullptr);
#endif
    }

    /// @brief The NPU attention of one layer: with the switches one runlist (cold_mm on layer 0 only,
    ///        mm_then_attn, attention, attn_then_mm) in the GEMM's context, kept per layer until the sequence or a
    ///        buffer changes.
    void _attn_npu(int layer_idx, buffer<bf16>& kv_cache) {
#if !defined(FLM_USE_HRX)
        if (this->ll.ready) {
            std::unique_ptr<xrt::runlist>& rl = this->attn_rl[layer_idx];
            if (!rl || this->attn_rl_kv[layer_idx] != kv_cache.data()) {
                std::vector<sne_launch::hop> hops(1);
                hops[0].to = "mm_then_attn";
                hops[0].runs.push_back(this->mha_engine.create_run(this->attn_out, this->q, kv_cache));
                // a pass runs the attention on every layer or on none, so layer 0 opens the pass's windows
                const bool cold = layer_idx == 0;
                rl = std::make_unique<xrt::runlist>(this->ll.build(this->mm_app_manager, hops, "attn_then_mm", cold));
                this->attn_rl_kv[layer_idx] = kv_cache.data();
            }
            rl->execute();
            rl->wait();
            return;
        }
#endif
        this->mha_engine(this->attn_out, this->q, kv_cache);
    }

    /// @brief Runs one decoder layer over the new tokens, in place on the residual.
    ///
    /// Each gemm runs per row group, and the host step that feeds or follows it works on another group meanwhile.
    void forward(
        int layer_idx,
        const sweep_next_edit_prefill_shape& s,
        buffer<bf16>& rms_weights,
        buffer<bf16>& kv_cache
    ) {
        PREFILL_PROF_INIT();
        sweep_next_edit_layer_weight_def& wd = *desc->weight_desc[layer_idx];
        const u8* rms_base = reinterpret_cast<const u8*>(rms_weights.data());
        const bf16* w_in = reinterpret_cast<const bf16*>(rms_base + wd.input_layer_norm.offset);
        const bf16* w_post = reinterpret_cast<const bf16*>(rms_base + wd.post_attntion_norm.offset);
        buffer<u8>& wl = this->w[layer_idx];
        const uint32_t DQ = desc->DQ;
        const std::vector<rows_t> groups = this->_groups(s.L_in);
        const size_t G = groups.size();
        std::vector<mm_t::pending_t> pend(G);
        std::vector<std::vector<mm_t::pending_t>> pend_ug(G);

        for (size_t i = 0; i < G; i++) {
            this->_rms_pack(groups[i], w_in, mm_t::X_IN);
            pend[i] = mm.start(mm_t::QKV, wl, this->y_qkv, groups[i].r0, groups[i].n);
        }
        for (size_t i = 0; i < G; i++) {
            mm.wait(pend[i]);
            this->_qkv_to_cache(layer_idx, s, groups[i], kv_cache);
        }
        PREFILL_PROF_TICK("rms+qkv+rope");

        if (this->_attn_on_cpu(s)) {
            this->_attn_cpu(s, kv_cache);
            sne_npu::sync_to_device_range(this->attn_out, (size_t)s.L_offset * DQ, (size_t)s.L_in * DQ);
        } else {
            this->_attn_npu(layer_idx, kv_cache);
            sne_npu::sync_from_device_range(this->attn_out, (size_t)s.L_offset * DQ, (size_t)s.L_in * DQ);
        }
        PREFILL_PROF_TICK("mha");
        const bf16* attn_rows = this->attn_out.data() + (size_t)s.L_offset * DQ;
        for (size_t i = 0; i < G; i++) {
            mm.pack_x(mm_t::X_ATT, attn_rows, DQ, groups[i].r0, groups[i].n, DQ);
            pend[i] = mm.start(mm_t::O, wl, this->y_o, groups[i].r0, groups[i].n);
        }
        for (size_t i = 0; i < G; i++) {
            mm.wait(pend[i]);
            this->_add_rows(groups[i], this->y_o, mm.proj[mm_t::O].N);
            this->_rms_pack(groups[i], w_post, mm_t::X_MLP);
            for (uint32_t u = 0; u < mm.ug_parts; u++) {
                pend_ug[i].push_back(mm.start((mm_t::proj_t)(mm_t::UG0 + u), wl, this->y_ug[u], groups[i].r0, groups[i].n));
            }
        }
        PREFILL_PROF_TICK("o+post_rms");
        for (size_t i = 0; i < G; i++) {
            for (auto& p : pend_ug[i]) mm.wait(p);
            this->_glu_pack(groups[i]);
            pend[i] = mm.start(mm_t::DOWN, wl, this->y_down, groups[i].r0, groups[i].n);
        }
        PREFILL_PROF_TICK("upgate+glu");
        for (size_t i = 0; i < G; i++) {
            mm.wait(pend[i]);
            this->_add_rows(groups[i], this->y_down, mm.proj[mm_t::DOWN].N);
        }
        PREFILL_PROF_TICK("down");
    }
};

#endif
