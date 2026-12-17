// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file bonsai_host.hpp
/// \brief the decoder layer on the host, over L new tokens (the prefill; also the decode of the
///        all-host build). It writes the K/V rows in the array's layout, so the NPU decode reads
///        what the host prefill left.
#ifndef __BONSAI_HOST_HPP__
#define __BONSAI_HOST_HPP__
#include <vector>
#include "bonsai_cpu.hpp"
#include "bonsai_bfp16.hpp"
#include "bonsai_npu_sequence.hpp"

struct bonsai_host_graph {
    const bonsai::bonsai_desc* desc;
    const bonsai_npu_sequence* seq;

    std::vector<bf16> xn;
    std::vector<bf16> qkv;
    std::vector<bf16> attn;
    std::vector<bf16> proj_out;
    std::vector<bf16> upgate;
    std::vector<bf16> hid;
    std::vector<bf16> rope_tab;

    bonsai_host_graph(const bonsai::bonsai_desc* d, const bonsai_npu_sequence* s) : desc(d), seq(s) {}

    void reserve(int L) {
        const size_t l = (size_t)L;
        if (xn.size() < l * desc->D) {
            xn.resize(l * desc->D);
            qkv.resize(l * (desc->DK + desc->DV + desc->DQ));
            attn.resize(l * desc->DQ);
            proj_out.resize(l * desc->D);
            upgate.resize(l * 2 * desc->intermediate_size);
            hid.resize(l * desc->intermediate_size);
            rope_tab.resize(l * desc->DH);
        }
    }

    /// @brief one layer over the L rows of hidden (row stride D) at positions L_begin ..
    /// @param proj, rms, norms  the layer's weight BO, its two RMSNorm weights, the rope BO (q/k norm at DH, 2 DH)
    void layer(bf16* hidden, int L, int L_begin, const u8* proj, const bf16* rms, const bf16* norms,
               buffer<bf16>& cache) {
        using namespace bonsai_cpu;
        const bonsai::bonsai_desc& d = *desc;
        reserve(L);
        const int QKV = (int)(d.DK + d.DV + d.DQ);

        rms_norm(xn.data(), hidden, rms, (int)d.D, L, d.rms_norm_eps);
        q1_matmul(qkv.data(), QKV, proj + d.off_k, xn.data(), L, (int)d.D, QKV);
        _norm_rope(L, L_begin, norms);
        _write_cache(L, L_begin, cache);
        _attention(L, L_begin, cache);
        q1_matmul(proj_out.data(), d.D, proj + d.off_o, attn.data(), L, (int)d.DQ, (int)d.D);
        residual_add(hidden, hidden, proj_out.data(), (size_t)L * d.D);

        rms_norm(xn.data(), hidden, rms + d.D, (int)d.D, L, d.rms_norm_eps);
        q1_matmul(upgate.data(), 2 * (size_t)d.intermediate_size, proj + d.off_upgate, xn.data(), L, (int)d.D,
                  2 * (int)d.intermediate_size);
        glu(hid.data(), upgate.data(), L, (int)d.intermediate_size, bonsai::bonsai_desc::UP_GATE_SLAB);
        q1_matmul(proj_out.data(), d.D, proj + d.off_down, hid.data(), L, (int)d.intermediate_size, (int)d.D);
        residual_add(hidden, hidden, proj_out.data(), (size_t)L * d.D);
    }

    /// @brief q/k norm then RoPE on the K and Q heads of every row (V stays raw)
    void _norm_rope(int L, int L_begin, const bf16* norms) {
        const bonsai::bonsai_desc& d = *desc;
        const int QKV = (int)(d.DK + d.DV + d.DQ);
        const int DH = (int)d.DH;
        for (int l = 0; l < L; l++) {
            d.rope_row(L_begin + l, rope_tab.data() + (size_t)l * DH, rope_tab.data() + (size_t)l * DH + DH / 2);
        }
        const int heads = (int)(d.num_kv_heads + d.num_heads);
        const int64_t total = (int64_t)L * heads;
        #pragma omp parallel for num_threads(bonsai::host_threads()) schedule(static)
        for (int64_t t = 0; t < total; t++) {
            const int l = (int)(t / heads);
            const int h = (int)(t % heads);
            const bf16* cs = rope_tab.data() + (size_t)l * DH;
            bf16* row = qkv.data() + (size_t)l * QKV;
            if (h < (int)d.num_kv_heads) {
                bonsai_cpu::norm_rope_head(row + (size_t)h * DH, norms + 2 * DH, cs, cs + DH / 2, DH, d.rms_norm_eps);
            } else {
                bf16* q = row + d.DK + d.DV + (size_t)(h - d.num_kv_heads) * DH;
                bonsai_cpu::norm_rope_head(q, norms + DH, cs, cs + DH / 2, DH, d.rms_norm_eps);
            }
        }
    }

    /// @brief rows [L_begin, L_begin + L) of the four quadrants, then a ranged flush of each
    void _write_cache(int L, int L_begin, buffer<bf16>& cache) {
        const bonsai::bonsai_desc& d = *desc;
        const size_t QKV = d.DK + d.DV + d.DQ;
        const size_t row = seq->quadrant_row();
        const size_t quad[4] = {seq->K03_offset, seq->K47_offset, seq->V03_offset, seq->V47_offset};
        const size_t src[4] = {0, row, d.DK, d.DK + row};
        for (int q = 0; q < 4; q++) {
            bf16* dst = cache.data() + quad[q] + (size_t)L_begin * row;
            for (int l = 0; l < L; l++) {
                std::memcpy(dst + (size_t)l * row, qkv.data() + (size_t)l * QKV + src[q], row * sizeof(bf16));
            }
            bonsai_bfp16::flush_bytes(cache, (quad[q] + (size_t)L_begin * row) * sizeof(bf16), (size_t)L * row * sizeof(bf16));
        }
    }

    /// @brief host attention per attention column (kv heads [0, n/2) and [n/2, n)); rows the NPU
    ///        wrote are invalidated first
    void _attention(int L, int L_begin, buffer<bf16>& cache) {
        const bonsai::bonsai_desc& d = *desc;
        const size_t QKV = d.DK + d.DV + d.DQ;
        const size_t row = seq->quadrant_row();
        const size_t quad[4] = {seq->K03_offset, seq->K47_offset, seq->V03_offset, seq->V47_offset};
        if (L_begin > 0) {
            for (int q = 0; q < 4; q++) {
                bonsai_bfp16::invalidate_bytes(cache, quad[q] * sizeof(bf16), (size_t)L_begin * row * sizeof(bf16));
            }
        }
        const int half_heads = (int)d.num_heads / 2;
        for (int c = 0; c < 2; c++) {
            const size_t q_off = (size_t)c * half_heads * d.DH;
            bonsai_cpu::attention(attn.data() + q_off, d.DQ, qkv.data() + d.DK + d.DV + q_off, QKV,
                                  cache.data() + quad[c], cache.data() + quad[2 + c], L, L_begin, half_heads,
                                  (int)d.num_kv_heads / 2, (int)d.DH, row, d.attn_scale);
        }
    }
};

#endif  // __BONSAI_HOST_HPP__
