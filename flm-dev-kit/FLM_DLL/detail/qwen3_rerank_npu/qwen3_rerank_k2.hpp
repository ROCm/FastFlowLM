// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __QWEN3_RERANK_K2_HPP__
#define __QWEN3_RERANK_K2_HPP__
/// \file qwen3_rerank_k2.hpp
/// \brief K2: the rows of several prompts (the documents of one rerank request) in one K1 weight pass.
///
/// Norms, rope and the five K1 projections work row by row, so all prompts share them. Attention runs once per prompt, with
/// the mha call a prefill of that prompt alone would make (same shape, same q rows, same kv rows), in the caller's order.
/// Included by qwen3_rerank_prefill.hpp after its profile macros and qwen3_rerank_shape_for().

#include <cstring>
#include <map>
#include <utility>
#include <vector>
#include "modules/mha.hpp"
#include "qwen3_rerank_cpu_functions.hpp"
#include "qwen3_rerank_k1.hpp"
#include "qwen3_rerank_model_def.hpp"

/// \brief One prompt of a K2 pass: its rows in the pass and where its positions start.
struct qwen3_rerank_k2_segment {
    int row0 = 0;     ///< first row in the pass
    int len = 0;      ///< tokens
    int L_begin = 0;  ///< context length before its first token
};

struct qwen3_rerank_k2_block {
    qwen3_rerank_k2_block(qwen3_rerank_desc* desc, qwen3_rerank_k1_block* k1, MHA* mha_seq_gen,
                          npu_app_manager* mha_app_manager, int L_min)
        : desc(desc), k1(k1), mha_seq_gen(mha_seq_gen), mha_app_manager(mha_app_manager), L_min(L_min) {}

    void set_max_length(uint32_t MAX_L) {
        this->MAX_L = MAX_L;
        mha_apps.clear();
    }

    void set_kv_layout(size_t K03, size_t K47, size_t V03, size_t V47) {
        K03_offset = K03;
        K47_offset = K47;
        V03_offset = V03;
        V47_offset = V47;
        mha_apps.clear();
    }

    /// Readies a pass over `segs` (back to back from row 0).  Called between passes only, when no run is in flight.
    void begin_pass(const std::vector<qwen3_rerank_k2_segment>& segs) {
        this->segs = segs;
        rows = segs.empty() ? 0 : segs.back().row0 + segs.back().len;
        if (rows > rows_cap) {
            const size_t D = desc->D, DQ = desc->DQ, DK = desc->DK, DV = desc->DV;
            residual = buffer<bf16>((size_t)rows * D);
            x = buffer<bf16>((size_t)rows * D);
            q = buffer<bf16>((size_t)rows * DQ);
            k = buffer<bf16>((size_t)rows * DK);
            v = buffer<bf16>((size_t)rows * DV);
            attn = buffer<bf16>((size_t)rows * DQ);
            rows_cap = rows;
        }
        positions.resize(rows);
        for (const qwen3_rerank_k2_segment& seg : segs) {
            for (int l = 0; l < seg.len; l++) positions[seg.row0 + l] = seg.L_begin + l;
        }
        k1->setup(qwen3_rerank_k1_block::rows_for(rows));
    }

    /// row `row` of the residual stream, where the embeddings go and the last hidden state is read
    buffer<bf16> residual_row(int row) { return buffer<bf16>(residual.data() + (size_t)row * desc->D, desc->D); }

    /// One decoder layer over all rows of the pass, in place on the residual.
    void forward(buffer<u8>& proj_weights, buffer<bf16>& rms_weights, buffer<bf16>& rope_rms_weights, buffer<bf16>& kv_cache) {
        PREFILL_PROF_INIT();
        using kind = qwen3_rerank_k1_block;
        const size_t D = desc->D;
        buffer<bf16> input_norm(rms_weights.data(), D);
        buffer<bf16> post_attn_norm(rms_weights.data() + D, D);

        norm_rows(input_norm);
        k1->pack(k1->x_hidden, x, 0, rows, D);
        PREFILL_PROF_TICK("k2:input_norm+pack");
        k1->run(kind::QKV, k1->y_qkv, k1->x_hidden, proj_weights);
        PREFILL_PROF_TICK("k2:qkv_gemm");
        split_qkv(rope_rms_weights);
        PREFILL_PROF_TICK("k2:qkv_split+norm+rope");
        for (const qwen3_rerank_k2_segment& seg : segs) {
            attention(seg, kv_cache);
        }
        PREFILL_PROF_TICK("k2:attention (all prompts)");
        k1->pack(k1->x_attn, attn, 0, rows, desc->DQ);
        k1->run(kind::O, k1->y_out, k1->x_attn, proj_weights);
        residual_add(k1->y_out);
        PREFILL_PROF_TICK("k2:o_pack+gemm+residual");

        norm_rows(post_attn_norm);
        k1->pack(k1->x_hidden, x, 0, rows, D);
        PREFILL_PROF_TICK("k2:post_attn_norm+pack");
        k1->run(kind::GATE, k1->y_gate, k1->x_hidden, proj_weights);
        k1->run(kind::UP, k1->y_up, k1->x_hidden, proj_weights);
        PREFILL_PROF_TICK("k2:gate+up_gemm");
        k1->pack_glu(0, rows);
        PREFILL_PROF_TICK("k2:glu_pack");
        k1->run(kind::DOWN, k1->y_out, k1->x_mlp, proj_weights);
        residual_add(k1->y_out);
        PREFILL_PROF_TICK("k2:down_gemm+residual");
    }

private:
    qwen3_rerank_desc* desc;
    qwen3_rerank_k1_block* k1;
    MHA* mha_seq_gen;
    npu_app_manager* mha_app_manager;
    int L_min;
    uint32_t MAX_L = 0;
    size_t K03_offset = 0;
    size_t K47_offset = 0;
    size_t V03_offset = 0;
    size_t V47_offset = 0;

    std::vector<qwen3_rerank_k2_segment> segs;
    int rows = 0;
    int rows_cap = 0;
    std::vector<int> positions;  ///< position of every row

    /// host rows of the pass: residual and normed input [rows, D], q normed and rotated [rows, DQ], k [rows, DK], v [rows, DV],
    /// attention output [rows, DQ]
    buffer<bf16> residual;
    buffer<bf16> x;
    buffer<bf16> q;
    buffer<bf16> k;
    buffer<bf16> v;
    buffer<bf16> attn;

    /// one mha app per (L_begin_chunked, L_end_chunked): a new sequence per call would rebuild the kernel every time
    std::map<std::pair<int, int>, npu_app> mha_apps;
    /// device q and attention output of one mha call, [L_padded, DQ] of the largest shape so far
    buffer<bf16> q_mha;
    buffer<bf16> attn_out;
    size_t mha_elems = 0;

    void norm_rows(buffer<bf16>& weight) {
        const size_t D = desc->D;
        #pragma omp parallel for schedule(static) num_threads(qwen3_rerank_bfp::PACK_THREADS)
        for (int r = 0; r < rows; r++) {
            buffer<bf16> x_row(x.data() + (size_t)r * D, D);
            buffer<bf16> res_row(residual.data() + (size_t)r * D, D);
            qwen3_rerank_cpu_func::_rms_norm(x_row, res_row, weight, desc->rms_eps);
        }
    }

    void residual_add(buffer<bf16>& y) {
        const size_t D = desc->D;
        #pragma omp parallel for schedule(static) num_threads(qwen3_rerank_bfp::PACK_THREADS)
        for (int r = 0; r < rows; r++) {
            buffer<bf16> y_row(y.data() + (size_t)r * D, D);
            buffer<bf16> res_row(residual.data() + (size_t)r * D, D);
            qwen3_rerank_cpu_func::_residual_add(res_row, y_row, res_row);
        }
    }

    /// splits the fused [rows, K | V | Q] projection into k, v and q, and norms and rotates q and k at each row's position
    void split_qkv(buffer<bf16>& rope_rms_weights) {
        const size_t DK = desc->DK, DV = desc->DV, DQ = desc->DQ, DH = desc->DH;
        const size_t width = DK + DV + DQ;
        buffer<bf16> q_norm(rope_rms_weights.data() + DH, DH);
        buffer<bf16> k_norm(rope_rms_weights.data() + 2 * DH, DH);
        #pragma omp parallel for schedule(static) num_threads(qwen3_rerank_bfp::PACK_THREADS)
        for (int r = 0; r < rows; r++) {
            const bf16* src = k1->y_qkv.data() + (size_t)r * width;
            buffer<bf16> k_row(k.data() + (size_t)r * DK, DK);
            buffer<bf16> q_row(q.data() + (size_t)r * DQ, DQ);
            memcpy(k_row.data(), src, DK * sizeof(bf16));
            memcpy(v.data() + (size_t)r * DV, src + DK, DV * sizeof(bf16));
            memcpy(q_row.data(), src + DK + DV, DQ * sizeof(bf16));
            qwen3_rerank_cpu_func::_rope_rms(q_row, positions[r], q_norm, DH, desc->inv_freq, desc->rms_eps);
            qwen3_rerank_cpu_func::_rope_rms(k_row, positions[r], k_norm, DH, desc->inv_freq, desc->rms_eps);
        }
    }

    npu_app& mha_app(const qwen3_rerank_prefill_shape& s) {
        const std::pair<int, int> key(s.L_begin_chunked, s.L_end_chunked);
        auto it = mha_apps.find(key);
        if (it == mha_apps.end()) {
            it = mha_apps.emplace(key, mha_app_manager->create_app()).first;
            mha_seq_gen->generate_mha_sequence(it->second.seq(), s.L_begin_chunked, s.L_end_chunked, MAX_L, false);
        }
        return it->second;
    }

    /// The mha call of one prompt as a prefill of it alone makes it: its k/v rows go into the cache at its positions, its q rows
    /// sit L_offset rows into the q buffer, the kernel runs over [L_begin_chunked, L_end_chunked).
    void attention(const qwen3_rerank_k2_segment& seg, buffer<bf16>& kv_cache) {
        const size_t DK = desc->DK, DV = desc->DV, DQ = desc->DQ;
        const qwen3_rerank_prefill_shape s = qwen3_rerank_shape_for(seg.len, seg.L_begin, mha_seq_gen->get_chunk_size(), L_min);
        const size_t elems = (size_t)s.L_padded * DQ;
        if (elems > mha_elems) {
            q_mha = mha_app_manager->create_bo_buffer<bf16>(elems);
            attn_out = mha_app_manager->create_bo_buffer<bf16>(elems);
            mha_elems = elems;
        }

        // Zero padding rows [0, L_offset) and [L_offset + seg.len, L_padded) so MHA never sees uninitialized or stale Q rows.
        if (s.L_offset > 0) {
            std::memset(q_mha.data(), 0, (size_t)s.L_offset * DQ * sizeof(bf16));
        }
        memcpy(q_mha.data() + (size_t)s.L_offset * DQ, q.data() + (size_t)seg.row0 * DQ, (size_t)seg.len * DQ * sizeof(bf16));
        const int tail_begin = s.L_offset + seg.len;
        if (tail_begin < s.L_padded) {
            std::memset(q_mha.data() + (size_t)tail_begin * DQ, 0, (size_t)(s.L_padded - tail_begin) * DQ * sizeof(bf16));
        }
        q_mha.sync_to_device(elems);

        // the cache splits each row into two half-rows, one per core pair; only the rows written here are flushed (the NPU never
        // writes the cache in prefill, and every earlier host write to it was flushed when it was made)
        bf16* k_03 = kv_cache.data() + K03_offset + (size_t)seg.L_begin * DK / 2;
        bf16* k_47 = kv_cache.data() + K47_offset + (size_t)seg.L_begin * DK / 2;
        bf16* v_03 = kv_cache.data() + V03_offset + (size_t)seg.L_begin * DV / 2;
        bf16* v_47 = kv_cache.data() + V47_offset + (size_t)seg.L_begin * DV / 2;
        for (int l = 0; l < seg.len; l++) {
            const bf16* k_row = k.data() + ((size_t)seg.row0 + l) * DK;
            const bf16* v_row = v.data() + ((size_t)seg.row0 + l) * DV;
            memcpy(k_03 + (size_t)l * DK / 2, k_row, DK / 2 * sizeof(bf16));
            memcpy(k_47 + (size_t)l * DK / 2, k_row + DK / 2, DK / 2 * sizeof(bf16));
            memcpy(v_03 + (size_t)l * DV / 2, v_row, DV / 2 * sizeof(bf16));
            memcpy(v_47 + (size_t)l * DV / 2, v_row + DV / 2, DV / 2 * sizeof(bf16));
        }
        const size_t k_bytes = (size_t)seg.len * DK / 2 * sizeof(bf16);
        const size_t v_bytes = (size_t)seg.len * DV / 2 * sizeof(bf16);
        kv_cache.sync_range_to_device_exact((size_t)(k_03 - kv_cache.data()) * sizeof(bf16), k_bytes);
        kv_cache.sync_range_to_device_exact((size_t)(k_47 - kv_cache.data()) * sizeof(bf16), k_bytes);
        kv_cache.sync_range_to_device_exact((size_t)(v_03 - kv_cache.data()) * sizeof(bf16), v_bytes);
        kv_cache.sync_range_to_device_exact((size_t)(v_47 - kv_cache.data()) * sizeof(bf16), v_bytes);

        // the host read attn_out after the last call: flush it before the NPU rewrites it (as forward_k1 does)
        attn_out.sync_to_device(elems);
        mha_app(s)(attn_out, q_mha, kv_cache);
        attn_out.sync_from_device(elems);
        memcpy(attn.data() + (size_t)seg.row0 * DQ, attn_out.data() + (size_t)s.L_offset * DQ, (size_t)seg.len * DQ * sizeof(bf16));
    }
};

#endif  // __QWEN3_RERANK_K2_HPP__
