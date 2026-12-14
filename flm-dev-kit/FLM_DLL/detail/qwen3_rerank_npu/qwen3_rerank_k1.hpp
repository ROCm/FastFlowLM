// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __QWEN3_RERANK_K1_HPP__
#define __QWEN3_RERANK_K1_HPP__
/// \file qwen3_rerank_k1.hpp
/// \brief K1: the prefill projections of every layer on the Q4_1 block-float kernel (dequant_mm_bfp.xclbin).
///
/// The kernel reads the packed Q4_1 weights of the layer buffer as they are (the buffer the decode layer reads), so prefill needs
/// no bf16 copy of the weights.  Five calls per layer: q/k/v in one (the band is K | V | Q), o, gate (SiLU on the NPU), up, down.

#include <cstdlib>
#include <cstring>
#include "qwen3_rerank_bfp_gemm.hpp"
#include "qwen3_rerank_model_def.hpp"

/// \brief true unless FLM_RERANK_NO_K1=1: then the engine prefills on the old dequant + bf16 gemm path
inline bool qwen3_rerank_use_k1() {
    const char* e = std::getenv("FLM_RERANK_NO_K1");
    return !(e && e[0] == '1');
}

struct qwen3_rerank_k1_block {
    enum kind_t { QKV = 0, O, GATE, UP, DOWN, NUM_KINDS };

    qwen3_rerank_desc* desc;
    npu_app_manager* manager;
    npu_app apps[NUM_KINDS];

    buffer<uint8_t> x_hidden;   ///< packed input of q/k/v, gate and up: width D
    buffer<uint8_t> x_attn;     ///< packed input of o: width DQ
    buffer<uint8_t> x_mlp;      ///< packed input of down: width I
    buffer<bf16> y_qkv;         ///< [rows, DK + DV + DQ], K | V | Q
    buffer<bf16> y_gate;        ///< [rows, I], SiLU already applied
    buffer<bf16> y_up;          ///< [rows, I]
    buffer<bf16> y_out;         ///< [rows, D]: o, then down

    qwen3_rerank_k1_block(qwen3_rerank_desc* desc, npu_app_manager* manager) : desc(desc), manager(manager) {
        for (int kind = 0; kind < NUM_KINDS; kind++) apps[kind] = manager->create_app();
    }

    /// rows of a K1 call for a batch of `L_padded` rows: the kernel works on whole passes of 512 rows
    static int rows_for(int L_padded) {
        const int pass = (int)qwen3_rerank_bfp::ROWS_PER_PASS;
        return (L_padded + pass - 1) / pass * pass;
    }

    int rows() const { return rows_; }

    /// Sizes the buffers and rebuilds the five sequences for `rows` rows (a multiple of 512).  Called between prefill calls only,
    /// when no run is in flight, so replacing a buffer is safe.
    void setup(int rows) {
        if (rows == rows_) return;
        using namespace qwen3_rerank_bfp;
        const size_t D = desc->D, DQ = desc->DQ, I = desc->intermediate_size, QKV_OUT = desc->get_qkv_out_dim();

        x_hidden = manager->create_bo_buffer<uint8_t>(x_bytes(rows, D));
        x_attn   = manager->create_bo_buffer<uint8_t>(x_bytes(rows, DQ));
        x_mlp    = manager->create_bo_buffer<uint8_t>(x_bytes(rows, I));
        y_qkv    = manager->create_bo_buffer<bf16>((size_t)rows * QKV_OUT);
        y_gate   = manager->create_bo_buffer<bf16>((size_t)rows * I);
        y_up     = manager->create_bo_buffer<bf16>((size_t)rows * I);
        y_out    = manager->create_bo_buffer<bf16>((size_t)rows * D);

        // the bytes of 512 output rows of a matrix with `din` inputs: the step from one pass over the outputs to the next
        auto band = [](size_t din) { return get_quantization_byte_size((size_t)OUT_PER_PASS * din, flm_q41); };
        generate_sequence(apps[QKV].seq(), rows, D, QKV_OUT, desc->get_qkv_offset(), band(D), ACT_NONE);
        generate_sequence(apps[O].seq(), rows, DQ, D, desc->get_attn_o_offset(), band(DQ), ACT_NONE);
        // up and gate alternate in 512-row slices: [up 0][gate 0][up 1][gate 1] ... (qwen3_rerank_desc::load_layer_weights)
        generate_sequence(apps[UP].seq(), rows, D, I, desc->get_upgate_offset(), 2 * band(D), ACT_NONE);
        generate_sequence(apps[GATE].seq(), rows, D, I, desc->get_upgate_offset() + band(D), 2 * band(D), ACT_SILU);
        generate_sequence(apps[DOWN].seq(), rows, I, D, desc->get_down_offset(), band(I), ACT_NONE);
        rows_ = rows;
    }

    /// Packs rows [row_begin, row_end) of a bf16 matrix [rows, width] into a packed buffer (other rows zero) for the NPU.
    void pack(buffer<uint8_t>& dst, buffer<bf16>& src, int row_begin, int row_end, size_t width) {
        qwen3_rerank_bfp::pack_tiles<false>(dst.data(), reinterpret_cast<const uint16_t*>(src.data()), nullptr,
                                            row_begin, row_end, rows_, width, width, true);
        dst.sync_to_device();
    }

    /// Packs silu(gate) * up of rows [row_begin, row_end) into the input of down.
    void pack_glu(int row_begin, int row_end) {
        const size_t I = desc->intermediate_size;
        qwen3_rerank_bfp::pack_glu(x_mlp.data(), reinterpret_cast<const uint16_t*>(y_gate.data()),
                                   reinterpret_cast<const uint16_t*>(y_up.data()), row_begin, row_end, rows_, I);
        x_mlp.sync_to_device();
    }

    /// One projection: Y = act(X W^T), then Y is read back to the host.  The host read Y after its last run, so its lines are
    /// flushed before the NPU writes it again (else the read-back can return a stale first cache line).
    void run(kind_t kind, buffer<bf16>& y, buffer<uint8_t>& x, buffer<u8>& proj_weights) {
        y.sync_to_device();
        apps[kind](y, x, proj_weights);
        y.sync_from_device();
    }

private:
    int rows_ = -1;
};

#endif  // __QWEN3_RERANK_K1_HPP__
