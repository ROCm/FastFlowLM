// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_npu_detail.hpp
/// \brief Private implementation header for qwen4_moe_npu (Qwen4-35B-A3B).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "models/qwen4_moe/qwen4_moe_npu.hpp"
#include "tensor_utils/mapped_file.hpp"
#include "utils/hybrid_state.hpp"
#include "qwen4_moe_model_def.hpp"
#include "qwen4_moe_npu_sequence.hpp"
#include "qwen4_moe_prefill.hpp"
#include "qwen4_moe_ops.hpp"
#include "qwen4_avx512_kernels.hpp"
#include "qwen4_mm8.hpp"
#include "qwen4_moe_vnni.hpp"

/// Extended hybrid_engine_state carrying Qwen4-specific QSA indexer and PLE recurrent state
/// alongside the standard DeltaNet state and full-attention KV cache rows.
class qwen4_engine_state : public hybrid_engine_state {
public:
    qwen4_engine_state(size_t fixed_bytes, size_t row_bytes)
        : hybrid_engine_state(fixed_bytes, row_bytes) {}

    // QSA Indexer state per layer (non-empty for full-attention layers)
    std::vector<std::vector<float>> qsa_compressed_k;
    std::vector<std::vector<float>> qsa_tail_k;
    std::vector<std::vector<float>> qsa_tail_cos;
    std::vector<std::vector<float>> qsa_tail_sin;
    std::vector<int> qsa_tail_len;

    // PLE recurrent state per layer (non-empty for PLE layers)
    std::vector<std::vector<float>> ple_conv_state;
    std::vector<std::vector<int64_t>> ple_token_ctx;
};

/// File-mapped token embedding table (`model.embed_tokens.weight`), supporting BF16 and F32,
/// with automatic fallback to an in-memory buffer when mmap is unavailable.
class MappedTokenEmbedding {
public:
    enum class DType : uint8_t { NONE = 0, BF16, F32 };

private:
    size_t vocab_size_ = 0;
    size_t d_model_ = 0;
    size_t elem_bytes_ = 0;
    DType dtype_ = DType::NONE;
    mapped_file mapped_;
    std::vector<uint8_t> owned_;
    const uint8_t* base_ = nullptr;

public:
    bool valid() const { return base_ != nullptr && vocab_size_ > 0 && d_model_ > 0; }
    size_t vocab_size() const { return vocab_size_; }
    size_t d_model() const { return d_model_; }
    bool is_mapped() const { return static_cast<bool>(mapped_); }

    void init_weights(Q4NX& q4nx, const std::string& q4nx_path, const std::string& name,
                      size_t vocab_size, size_t d_model) {
        mapped_ = mapped_file();
        owned_.clear();
        base_ = nullptr;
        vocab_size_ = vocab_size;
        d_model_ = d_model;

        tensor_metadata meta = q4nx.get_tensor_metadata(name);
        if (meta.dtype == "F32") {
            dtype_ = DType::F32;
            elem_bytes_ = 4;
        } else {
            dtype_ = DType::BF16;
            elem_bytes_ = 2;
        }
        const size_t expected_bytes = vocab_size_ * d_model_ * elem_bytes_;
        const size_t nbytes = (meta.offsets.size() >= 2 && meta.offsets[1] > meta.offsets[0])
                                  ? (meta.offsets[1] - meta.offsets[0])
                                  : meta.byte_size;

        if (!q4nx_path.empty() && nbytes >= expected_bytes &&
            mapped_.open(q4nx_path, meta.offsets[0], nbytes)) {
            base_ = mapped_.data();
        } else {
            buffer<u8> tmp;
            q4nx.load_weights(tmp, name);
            owned_.assign(tmp.data(), tmp.data() + tmp.size());
            base_ = owned_.data();
        }
    }

    void prefetch(const int* ids, size_t n) const {
        if (!mapped_) return;
        const size_t row_bytes = d_model_ * elem_bytes_;
        for (size_t i = 0; i < n; ++i) {
            if (ids[i] >= 0 && static_cast<size_t>(ids[i]) < vocab_size_) {
                mapped_.will_need(static_cast<size_t>(ids[i]) * row_bytes, row_bytes);
            }
        }
    }

    void lookup_f32(int token_id, float* dst) const {
        if (!base_ || token_id < 0 || static_cast<size_t>(token_id) >= vocab_size_) {
            std::memset(dst, 0, d_model_ * sizeof(float));
            return;
        }
        const uint8_t* row = base_ + static_cast<size_t>(token_id) * d_model_ * elem_bytes_;
        if (dtype_ == DType::F32) {
            std::memcpy(dst, row, d_model_ * sizeof(float));
        } else {
            for (size_t d = 0; d < d_model_; ++d) {
                uint16_t b;
                std::memcpy(&b, row + d * 2, 2);
                dst[d] = qwen4_cpu::bf16_bits_to_f32(b);
            }
        }
    }
};

struct Qwen4HCWeights {
    std::vector<float> hc_norm;              // [hc_hidden]
    std::vector<uint16_t> input_mix_down;    // [hc_lowrank, hc_hidden] BF16 (small/fallback)
    std::vector<uint16_t> input_mix_up;      // [hc_hidden, hc_lowrank] BF16 (small/fallback)
    std::vector<uint16_t> block_inject;      // [hc_count, hc_hidden] BF16 (empty for final mixer)
    qwen4_avx512::I8Block256Matrix down_i8;  // [hc_lowrank, hc_hidden] INT8 blk-256 (35B default)
    qwen4_avx512::I8Block256Matrix up_i8;    // [hc_hidden, hc_lowrank] INT8 blk-256 (35B default)
    qwen4_avx512::Q4Block32Matrix down_q4;   // [hc_lowrank, hc_hidden] INT4 blk-32 (optional 4.5 bpw)
    qwen4_avx512::Q4Block32Matrix up_q4;     // [hc_hidden, hc_lowrank] INT4 blk-32 (optional 4.5 bpw)
};

struct Qwen4PLELayerWeights {
    bool enabled = false;
    int ple_layer_index = -1;
    std::vector<uint16_t> key_proj_bf16;    // [hc_hidden, ple_embed_dim] BF16 (DPBF16 fast path)
    std::vector<uint16_t> value_proj_bf16;  // [D, ple_embed_dim] BF16 (DPBF16 fast path)
    std::vector<float> norm_key;            // [hc_hidden]
    std::vector<float> norm_query;          // [hc_hidden]
    std::vector<float> norm_conv;           // [hc_hidden]
    std::vector<float> conv1d;              // [hc_hidden, ple_conv_kernel_size]
    qwen4_cpu::NgramHasher hasher;
};

struct Qwen4LayerData {
    bool is_attn = false;
    Qwen4HCWeights attn_hc;
    Qwen4HCWeights mlp_hc;
    Qwen4PLELayerWeights ple;

    // Linear attention (GatedDeltaNet) weights
    qwen4_cpu::QuantLinearWeight lin_qkv_proj;   // [Linear_DQKV, D]
    qwen4_cpu::QuantLinearWeight lin_z_proj;     // [Linear_DV, D]
    qwen4_cpu::QuantLinearWeight lin_out_proj;   // [D, Linear_DV]
    std::vector<float> lin_alpha_proj;           // [linear_num_v_heads, D]
    std::vector<float> lin_beta_proj;            // [linear_num_v_heads, D]
    std::vector<float> lin_conv1d;               // [Linear_DQKV, conv_kernel_size]
    std::vector<float> lin_ssm_a;                // [linear_num_v_heads]
    std::vector<float> lin_ssm_dt;               // [linear_num_v_heads]
    std::vector<float> lin_ssm_norm;             // [linear_v_head_dim]
    bool lin_a_is_neg_exp = false;

    // Full attention (QSA) weights
    qwen4_cpu::QuantLinearWeight attn_q_proj;    // [2 * DQ, D] (first DQ = Q, second DQ = gate)
    qwen4_cpu::QuantLinearWeight attn_k_proj;    // [DK, D]
    qwen4_cpu::QuantLinearWeight attn_v_proj;    // [DV, D]
    qwen4_cpu::QuantLinearWeight attn_o_proj;    // [D, DQ]
    std::vector<float> attn_q_norm;              // [DH]
    std::vector<float> attn_k_norm;              // [DH]
    std::vector<float> idx_q_proj;               // [indexer_n_heads * indexer_head_dim, D]
    std::vector<float> idx_k_proj;               // [indexer_kv_heads * indexer_head_dim, D]
    std::vector<float> idx_q_norm;               // [indexer_head_dim]
    std::vector<float> idx_k_norm;               // [indexer_head_dim]
    bool attn_q_gate_interleaved = false;

    // MoE weights
    std::vector<float> moe_router;               // [num_experts, D]
    std::vector<float> moe_shared_gate_inp;      // [D]
    qwen4_cpu::QuantLinearWeight moe_gate_exps;  // [num_experts * inter, D]
    qwen4_cpu::QuantLinearWeight moe_up_exps;    // [num_experts * inter, D]
    qwen4_cpu::QuantLinearWeight moe_down_exps;  // [num_experts * D, inter]
    qwen4_cpu::QuantLinearWeight moe_gate_shexp; // [shared_inter, D]
    qwen4_cpu::QuantLinearWeight moe_up_shexp;   // [shared_inter, D]
    qwen4_cpu::QuantLinearWeight moe_down_shexp; // [D, shared_inter]
};

struct qwen4_moe_npu::Impl {
    LM_Config config;
    npu_xclbin_manager* npu = nullptr;
    qwen4_moe_npu* parent_ptr = nullptr;
    qwen4_moe_desc desc;

    uint32_t MAX_L = 4096;
    int current_context_length = 0;
    int general_token_idx = 0;
    bool weights_loaded = false;

    // Execution mode flags & NPU xclbin hooks (safely gated when xclbins/NPU absent)
    bool use_cpu_ref = true;
    bool use_npu_lm_head = false;
    bool use_npu_lm_head_q4k = false;
    bool use_npu_prefill = false;
    bool has_npu_decode_layer = false;
    bool npu_layer_bos_ready = false;
    bool npu_decode_force_full_attn = false;

    // Lazy host <-> NPU BO state coherence flags
    bool npu_state_dirty = false;
    bool host_state_dirty = false;

    // Sequence generator & NPU prefill pipeline (5 shared xclbins)
    std::unique_ptr<qwen4_moe_npu_sequence> sequence;
    std::unique_ptr<qwen4_moe_prefill_context> pctx;

    // NPU LM head (lm_head.xclbin with RMSNorm neutralization)
    npu_app_manager* lm_head_app_manager = nullptr;
    npu_app lm_head_app;
    flm_rt::run lm_head_run;
    buffer<u8> lm_head_weights_bo;
    buffer<bf16> lm_head_x_bo;
    buffer<bf16> lm_head_logits_bo;

    // Native Qwen4 decode (xclbins/<model_name>/layer.xclbin, Option B two-phase host-passthrough)
    npu_app_manager* decode_layer_app_manager = nullptr;
    npu_app decode_set_ctx_app;
    npu_app decode_lin_phase1_app;
    npu_app decode_attn_phase1_app;
    npu_app decode_moe_phase2_app;
    std::vector<flm_rt::run> decode_p1_lin_runs;
    std::vector<flm_rt::run> decode_p2_moe_runs;
    bool decode_runs_ready = false;
    buffer<bf16> decode_xy_bo;
    int decode_attn_seq_len = -1;
    bool decode_static_seqs_ready = false;

    // General 8-token Q4_K NPU GEMM (`q4k_mm8.xclbin`) for batch-K verify + lm_head8 + pruned draft head
    npu_app_manager* mm8_app_manager = nullptr;
    qwen4_mm8::Q4kMM8Runner mm8_runner;
    bool has_npu_mm8 = false;

    // MTP Speculative Decoding (blk.40 loaded from sibling `mtp.q4nx`)
    struct MTPState {
        bool loaded = false;
        std::vector<float> enorm;            // [D]
        std::vector<float> hnorm;            // [hc_hidden]
        std::vector<uint16_t> eh_proj_bf16;  // [D, 2*D]
        Qwen4HCWeights hc_head;
        Qwen4LayerData layer;

        // Compact ~18 MB NPU BO for blk.40 dense/shared Q4_K weights (mm8_app_manager)
        // + swappable host buffer for blk.40 256 routed experts (~465 MB, CPU VNNI only — avoids pinning 465 MB kernel RAM!)
        buffer<u8> dense_bo;
        size_t bo_attn_q_off = 0;
        size_t bo_attn_o_off = 0;
        size_t bo_sh_ug_off = 0;
        size_t bo_sh_dn_off = 0;
        std::vector<u8> routed_exps;
        size_t routed_down_off = 0;
        qwen4_vnni::LayerQ3A64Experts routed_q3;  // used when FLM_QWEN4_MOE_QUANT=q2* (-108 MiB RAM & faster draft!)
        // Host BF16 KV cache for blk.40 [MAX_L * DK] / [MAX_L * DV] (O(1) rollback via kv_len)
        std::vector<bf16> k_cache;
        std::vector<bf16> v_cache;

        int kv_len = 0;
        int pos_base = 1;

        // Pending (token_id, h_trunk) pairs waiting to be absorbed by MTP head
        std::vector<int> pending_ids;
        std::vector<float> pending_h;  // [pending_ids.size() * hc_hidden]
        std::vector<float> last_h;     // [hc_hidden] most recent trunk hyper-state

        // Optional multilingual frequency-ordered top-64K draft LM head (~74 MiB Q4_K BO -> ~2.1 ms/draft!)
        buffer<u8> draft_lm_head_bo;
        std::vector<int> draft_vocab_ids;
        int draft_vocab_size = 0;

        // Speculation hooks & telemetry
        std::vector<int> stop_tokens;
        qwen4_moe_npu::speculation_chooser_t chooser;
        qwen4_moe_npu::speculation_sampling_params sampling;
        uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
        uint64_t cycles = 0;
        uint64_t total_drafted = 0;
        uint64_t total_accepted = 0;
        uint64_t total_committed = 0;
        double draft_ms = 0.0;
        double verify_ms = 0.0;
        double prime_ms = 0.0;
        uint64_t last_prime_us = 0;
    } mtp;

    // Reusable DeltaNet rollback backup for batch-K verify (allocated lazily on first speculate)
    std::vector<std::vector<float>> verify_S_backup;

    // Per-layer NPU BOs (shared by NPU prefill and native NPU layer.xclbin decode)
    std::vector<buffer<u8>> npu_proj_weights;
    std::vector<buffer<bf16>> npu_rms_weights;
    std::vector<buffer<bf16>> npu_rope_ssm_weights;
    std::vector<buffer<bf16>> npu_kv_caches;

    // Mixed-precision quality-preserving MoE quantization (`FLM_QWEN4_MOE_QUANT`):
    //   - `q3` / `q3_mid`: layers 4..35 Q3_A64 (3.50 bpw), edge 0..3 & 36..39 Q4_K (~16.4 GiB total, ~4.9 GiB pinned)
    //   - `q3_all`:        all 40 layers Q3_A64 (~15.5 GiB total, ~1.3 GiB pinned)
    //   - `q2`:            16GB Sweet-Spot: edge 0..3 & 36..39 + MTP in Q3_A64, middle 4..35 in Q2_A32_256 (2.625 bpw, MSE-ALS group-32) -> ~12.8 GiB total, ~1.3 GiB pinned!
    //   - `q2_hq`:         16GB Max-Quality: same as `q2`, plus middle `down_proj` protected in Q3_A64 -> ~13.7 GiB total, ~1.3 GiB pinned!
    //   - `q2_ultra`:      16GB Ultra-Light: edge 0, 39 + MTP in Q3_A64, layers 1..38 in Q2_A32_256 -> ~12.3 GiB total, ~1.3 GiB pinned!
    enum class MoeQuantMode : uint8_t {
        NONE = 0,
        Q3_MID = 1,
        Q3_ALL = 2,
        Q2_SWEET = 3,
        Q2_HQ = 4,
        Q2_ULTRA = 5,
    };
    enum class LayerMoeFormat : uint8_t {
        Q4_K = 0,
        Q3_A64 = 1,
        Q2_A32 = 2,
        Q2_A32_DOWN_Q3 = 3,
    };
    MoeQuantMode moe_quant_mode = MoeQuantMode::NONE;
    bool use_moe_q3 = false;  // true whenever ANY layer uses host quantized MoE (Q3 or Q2) -> routes prefill/decode via mm8
    bool has_prequant_moe = false;  // true when model.q4nx already contains pre-quantized .q3_a64 / .q2_a32 tensors!
    std::vector<LayerMoeFormat> prequant_layer_formats;
    std::vector<qwen4_vnni::LayerQ3A64Experts> moe_q3_experts;
    std::vector<qwen4_vnni::LayerQ2A32Experts> moe_q2_experts;
    std::vector<size_t> layer_bo_offset_delta;
    inline LayerMoeFormat get_layer_moe_format(int lid) const {
        if (has_prequant_moe && lid >= 0 && static_cast<size_t>(lid) < prequant_layer_formats.size()) {
            return prequant_layer_formats[static_cast<size_t>(lid)];
        }
        const int nl = static_cast<int>(desc.num_hidden_layers);
        switch (moe_quant_mode) {
            case MoeQuantMode::NONE:
                return LayerMoeFormat::Q4_K;
            case MoeQuantMode::Q3_MID:
                return (nl >= 12) ? ((lid >= 4 && lid < nl - 4) ? LayerMoeFormat::Q3_A64 : LayerMoeFormat::Q4_K)
                                  : LayerMoeFormat::Q3_A64;
            case MoeQuantMode::Q3_ALL:
                return LayerMoeFormat::Q3_A64;
            case MoeQuantMode::Q2_SWEET:
                if (nl >= 12 && (lid < 4 || lid >= nl - 4)) return LayerMoeFormat::Q3_A64;
                return LayerMoeFormat::Q2_A32;
            case MoeQuantMode::Q2_HQ:
                if (nl >= 12 && (lid < 4 || lid >= nl - 4)) return LayerMoeFormat::Q3_A64;
                return LayerMoeFormat::Q2_A32_DOWN_Q3;
            case MoeQuantMode::Q2_ULTRA:
                if (nl >= 12 && (lid == 0 || lid == nl - 1)) return LayerMoeFormat::Q3_A64;
                return LayerMoeFormat::Q2_A32;
        }
        return LayerMoeFormat::Q4_K;
    }
    inline bool is_layer_moe_q3(int lid) const {
        return get_layer_moe_format(lid) != LayerMoeFormat::Q4_K;
    }
    inline bool is_q2_mode() const {
        if (has_prequant_moe) {
            for (const auto f : prequant_layer_formats) {
                if (f == LayerMoeFormat::Q2_A32 || f == LayerMoeFormat::Q2_A32_DOWN_Q3) return true;
            }
            return false;
        }
        return moe_quant_mode == MoeQuantMode::Q2_SWEET ||
               moe_quant_mode == MoeQuantMode::Q2_HQ ||
               moe_quant_mode == MoeQuantMode::Q2_ULTRA;
    }

    // Optional offline calibration collector (`FLM_QWEN4_DUMP_IMATRIX=/path/to/imatrix.bin`)
    struct ImatrixCollector {
        bool active = false;
        std::string out_path;
        uint32_t num_layers = 0;
        uint32_t D = 0;
        uint32_t inter = 0;
        uint32_t num_experts = 0;
        uint64_t tokens_seen = 0;
        std::vector<std::vector<double>> up_gate_sq;  // [num_layers][D]
        std::vector<std::vector<double>> down_sq;     // [num_layers][inter]
    } imatrix;

    // Embeddings & tables (mmap-backed with fallback)
    MappedTokenEmbedding token_embedding;
    qwen4_cpu::MappedNgramTable ngram_table;

    // Per-layer weights & final HC mixer + LM head
    std::vector<Qwen4LayerData> layers;
    Qwen4HCWeights final_hc_mixer;
    qwen4_cpu::QuantLinearWeight lm_head_weight;
    bool lm_head_tied_to_embedding = false;

    // Runtime recurrent & KV cache states
    std::vector<qwen4_cpu::GatedDeltaNetState> delta_states;
    std::vector<qwen4_cpu::QSAIndexerState> qsa_states;
    std::vector<qwen4_cpu::PLEState> ple_states;
    std::vector<buffer<bf16>> k_caches;  // [MAX_L * DK] for attention layers
    std::vector<buffer<bf16>> v_caches;  // [MAX_L * DV] for attention layers

    // Output logits buffer (host-backed, returned as view)
    buffer<bf16> logits_valid;

    // Reusable zero-alloc AVX512-BF16 scratch for Hyper-Connections & Decode/PLE
    qwen4_avx512::GatedResidualScratch hc_scratch;
    std::vector<float> dec_hyper_states;
    std::vector<float> dec_tok_emb;
    std::vector<float> dec_mixed;
    std::vector<float> dec_inject_w;
    std::vector<float> dec_final_hidden;
    std::vector<float> dec_ple_embeds;
    std::vector<float> dec_ple_delta;
    std::vector<uint16_t> dec_ple_bf16;
    std::vector<float> dec_ple_key_raw;
    std::vector<float> dec_ple_key_normed;
    std::vector<float> dec_ple_value;
    std::vector<float> dec_ple_query_normed;
    std::vector<float> dec_ple_gated_val;
    std::vector<float> dec_ple_gated_val_normed;
    std::vector<float> dec_ple_full;

    inline void run_hc_mix(
        float* mixed_out,
        float* inject_out,
        const float* hyper_in,
        const Qwen4HCWeights& hc,
        int seq_len
    ) {
        if (hc.down_q4.valid() && hc.up_q4.valid()) {
            qwen4_avx512::qwen4_gated_residual_mix_q4_avx512(
                mixed_out,
                inject_out,
                hyper_in,
                hc.hc_norm.data(),
                hc.down_q4,
                hc.up_q4,
                hc.block_inject.empty() ? nullptr : hc.block_inject.data(),
                seq_len,
                static_cast<int>(desc.D),
                static_cast<int>(desc.hc_count),
                static_cast<int>(desc.hc_lowrank),
                hc_scratch,
                desc.rms_norm_eps
            );
            return;
        }
        if (hc.down_i8.valid() && hc.up_i8.valid()) {
            qwen4_avx512::qwen4_gated_residual_mix_i8_avx512(
                mixed_out,
                inject_out,
                hyper_in,
                hc.hc_norm.data(),
                hc.down_i8,
                hc.up_i8,
                hc.block_inject.empty() ? nullptr : hc.block_inject.data(),
                seq_len,
                static_cast<int>(desc.D),
                static_cast<int>(desc.hc_count),
                static_cast<int>(desc.hc_lowrank),
                hc_scratch,
                desc.rms_norm_eps
            );
            return;
        }
        qwen4_avx512::qwen4_gated_residual_mix_avx512(
            mixed_out,
            inject_out,
            hyper_in,
            hc.hc_norm.data(),
            hc.input_mix_down.data(),
            hc.input_mix_up.data(),
            hc.block_inject.empty() ? nullptr : hc.block_inject.data(),
            seq_len,
            static_cast<int>(desc.D),
            static_cast<int>(desc.hc_count),
            static_cast<int>(desc.hc_lowrank),
            hc_scratch,
            desc.rms_norm_eps
        );
    }

    /// Stage 1 of PLE: compute key_normed & value from token n-gram embeddings alone.
    /// Has ZERO dependency on Layer 0 hidden states, so during decode it overlaps Layer 0 NPU execution!
    inline void prepare_ple_kv(
        const float* ple_embeds,
        const Qwen4PLELayerWeights& ple,
        int seq_len
    ) {
        const int D = static_cast<int>(desc.D);
        const int hc_hidden = static_cast<int>(desc.hc_hidden_size);
        const int ple_dim = static_cast<int>(desc.ple_embed_dim);

        const size_t need_ple = static_cast<size_t>(seq_len) * ple_dim;
        const size_t need_hc = static_cast<size_t>(seq_len) * hc_hidden;
        const size_t need_d = static_cast<size_t>(seq_len) * D;
        if (dec_ple_bf16.size() < need_ple) dec_ple_bf16.resize(need_ple);
        if (dec_ple_key_raw.size() < need_hc) dec_ple_key_raw.resize(need_hc);
        if (dec_ple_key_normed.size() < need_hc) dec_ple_key_normed.resize(need_hc);
        if (dec_ple_value.size() < need_d) dec_ple_value.resize(need_d);

        qwen4_avx512::convert_f32_to_bf16(dec_ple_bf16.data(), ple_embeds, need_ple);
        if (seq_len == 1) {
            qwen4_avx512::bf16_gemv_dpbf16(dec_ple_key_raw.data(), dec_ple_bf16.data(), ple.key_proj_bf16.data(), ple_dim, hc_hidden);
            qwen4_avx512::bf16_gemv_dpbf16(dec_ple_value.data(), dec_ple_bf16.data(), ple.value_proj_bf16.data(), ple_dim, D);
        } else {
            qwen4_avx512::bf16_gemm_dpbf16(dec_ple_key_raw.data(), dec_ple_bf16.data(), ple.key_proj_bf16.data(), seq_len, ple_dim, hc_hidden);
            qwen4_avx512::bf16_gemm_dpbf16(dec_ple_value.data(), dec_ple_bf16.data(), ple.value_proj_bf16.data(), seq_len, ple_dim, D);
        }
        qwen4_avx512::rms_norm_1plus_avx512(dec_ple_key_normed.data(), dec_ple_key_raw.data(), ple.norm_key.data(), seq_len, hc_hidden, D, desc.rms_norm_eps, false);
    }

    /// Stage 2 of PLE: query norm, gated dot, norm_conv, dilated causal conv1d + residual.
    /// Uses precomputed `dec_ple_key_normed` and `dec_ple_value` from `prepare_ple_kv`.
    inline void finish_ple_layer(
        float* out,
        const float* hidden_states,
        const Qwen4PLELayerWeights& ple,
        float* conv_state,
        int seq_len
    ) {
        const int D = static_cast<int>(desc.D);
        const int hc_count = static_cast<int>(desc.hc_count);
        const int hc_hidden = static_cast<int>(desc.hc_hidden_size);
        const int k_sz = static_cast<int>(desc.ple_conv_kernel_size);
        const int dilation = static_cast<int>(desc.ngram_size);
        const int state_len = (k_sz - 1) * dilation;
        const int full_len = state_len + seq_len;

        const size_t need_hc = static_cast<size_t>(seq_len) * hc_hidden;
        const size_t need_full = static_cast<size_t>(full_len) * hc_hidden;
        if (dec_ple_query_normed.size() < need_hc) dec_ple_query_normed.resize(need_hc);
        if (dec_ple_gated_val.size() < need_hc) dec_ple_gated_val.resize(need_hc);
        if (dec_ple_gated_val_normed.size() < need_hc) dec_ple_gated_val_normed.resize(need_hc);
        if (dec_ple_full.size() < need_full) dec_ple_full.resize(need_full);

        qwen4_avx512::rms_norm_1plus_avx512(dec_ple_query_normed.data(), hidden_states, ple.norm_query.data(), seq_len, hc_hidden, D, desc.rms_norm_eps, false);

        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
        #pragma omp parallel for schedule(static) if (seq_len >= 4)
        for (int t = 0; t < seq_len; ++t) {
            const float* kt = dec_ple_key_normed.data() + static_cast<size_t>(t) * hc_hidden;
            const float* qt = dec_ple_query_normed.data() + static_cast<size_t>(t) * hc_hidden;
            const float* vt = dec_ple_value.data() + static_cast<size_t>(t) * D;
            float* gt = dec_ple_gated_val.data() + static_cast<size_t>(t) * hc_hidden;
            for (int c = 0; c < hc_count; ++c) {
                const float* kc = kt + static_cast<size_t>(c) * D;
                const float* qc = qt + static_cast<size_t>(c) * D;
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += static_cast<double>(kc[d]) * static_cast<double>(qc[d]);
                float g = static_cast<float>(dot) * inv_sqrt_d;
                float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
                g = std::sqrt(std::max(std::fabs(g), 1e-6f)) * sgn;
                const float sig = qwen4_cpu::sigmoid_f32(g);
                float* gc = gt + static_cast<size_t>(c) * D;
                for (int d = 0; d < D; ++d) gc[d] = sig * vt[d];
            }
        }

        qwen4_avx512::rms_norm_1plus_avx512(dec_ple_gated_val_normed.data(), dec_ple_gated_val.data(), ple.norm_conv.data(), seq_len, hc_hidden, D, desc.rms_norm_eps, false);

        if (state_len > 0 && conv_state != nullptr) {
            std::memcpy(dec_ple_full.data(), conv_state, static_cast<size_t>(state_len) * hc_hidden * sizeof(float));
        }
        std::memcpy(dec_ple_full.data() + static_cast<size_t>(state_len) * hc_hidden, dec_ple_gated_val_normed.data(),
                    static_cast<size_t>(seq_len) * hc_hidden * sizeof(float));
        if (state_len > 0 && conv_state != nullptr) {
            std::memcpy(conv_state, dec_ple_full.data() + static_cast<size_t>(full_len - state_len) * hc_hidden,
                        static_cast<size_t>(state_len) * hc_hidden * sizeof(float));
        }

        #pragma omp parallel for schedule(static) num_threads(qwen4_avx512::hc_decode_threads()) if (seq_len * hc_hidden >= 4096)
        for (int t = 0; t < seq_len; ++t) {
            const float* gvt = dec_ple_gated_val.data() + static_cast<size_t>(t) * hc_hidden;
            float* ot = out + static_cast<size_t>(t) * hc_hidden;
            const int cur_idx = state_len + t;
            for (int ch = 0; ch < hc_hidden; ++ch) {
                const float* wch = ple.conv1d.data() + static_cast<size_t>(ch) * k_sz;
                float acc = 0.0f;
                for (int k = 0; k < k_sz; ++k) {
                    const int src_t = cur_idx - (k_sz - 1 - k) * dilation;
                    acc += wch[k] * dec_ple_full[static_cast<size_t>(src_t) * hc_hidden + ch];
                }
                ot[ch] = gvt[ch] + qwen4_cpu::silu_f32(acc);
            }
        }
    }

    inline void run_ple_layer(
        float* out,
        const float* hidden_states,
        const float* ple_embeds,
        const Qwen4PLELayerWeights& ple,
        float* conv_state,
        int seq_len
    ) {
        prepare_ple_kv(ple_embeds, ple, seq_len);
        finish_ple_layer(out, hidden_states, ple, conv_state, seq_len);
    }

    // Legacy checkpoint slot
    std::unique_ptr<qwen4_engine_state> legacy_checkpoint;

    Impl(LM_Config config, npu_xclbin_manager* npu_instance, qwen4_moe_npu* parent_ptr, int MAX_L = 4096);
    ~Impl();

    buffer<bf16> forward(int ids);
    buffer<bf16> prefill(std::vector<int>& ids, void* payload = nullptr);
    void set_context_length(int L);
    void load_weights(Q4NX& q4nx);
    void update_max_length(uint32_t MAX_L);
    void clear_context();

    buffer<bf16> get_k_cache(int layer_idx, int idx);
    buffer<bf16> get_v_cache(int layer_idx, int idx);
    int get_current_context_length();

    std::unique_ptr<hybrid_engine_state> new_state();
    int read_state(hybrid_engine_state& state, int kv_from);
    int write_state(const hybrid_engine_state& state);
    int write_state_kv(const hybrid_engine_state& state);

    // Speculative decoding (defined in qwen4_moe_speculate.cpp)
    bool supports_speculation() const;
    std::vector<int> speculate(int last_token, int max_draft);
    uint64_t last_speculation_prime_us() const { return mtp.last_prime_us; }
    void set_stop_tokens(std::vector<int> ids) { mtp.stop_tokens = std::move(ids); }
    void set_speculation_chooser(qwen4_moe_npu::speculation_chooser_t chooser) { mtp.chooser = std::move(chooser); }
    void set_speculation_sampling(qwen4_moe_npu::speculation_sampling_params params) {
        mtp.sampling = params;
        if (params.seed != 0) mtp.rng_state = params.seed;
    }
    uint64_t speculation_cycles() const { return mtp.cycles; }
    std::string speculation_stats() const;
    void init_mtp_xclbin();
    void load_mtp_weights(int hc_mode_int);
    void reset_mtp_state();
    void record_trunk_hidden(const int* ids, const float* hyper_states, int seq_len);

private:
    std::string resolve_q4nx_path() const;
    void init_optional_npu_hooks();
    void allocate_runtime_states();
    void allocate_npu_layer_bos();
    void pack_layer_npu_bos(int lid, Q4NX& q4nx, const Qwen4LayerData& L, bool is_attn);
    void update_decode_rope_weights(int pos);
    void sync_host_states_to_npu_bos();
    void sync_npu_bos_to_host_states();
    void prefetch_ple_for_tokens(const std::vector<int64_t>& ids_i64, std::vector<std::vector<int64_t>>& cached_ngram_ids);
    buffer<bf16> run_sequence_cpu(const std::vector<int>& ids);
    buffer<bf16> run_prefill_npu(const std::vector<int>& ids);
    buffer<bf16> run_chunk8_mm8_sequence(const std::vector<int>& ids);
    buffer<bf16> run_decode_npu_layer(int token_id);
    buffer<bf16> run_decode_host_reordered(int token_id);
    void compute_logits_f32(const float* hidden_last, bf16* logits_out);
    void run_mtp_batch_mm8(const int* tokens, const float* h_prev, int T, int mtp_kv_pos0, int rope_pos0, float* h_out, float* embd_out);
    void draft_eval_logits(const float* embd, std::vector<bf16>& logits_out, const int*& vocab_map_out, int& vocab_len_out);
    void verify_batch_k(
        const std::vector<int>& tokens,
        std::vector<bf16>& logits_out,
        std::vector<float>& h_trunk_out,
        int& out_accepted_max,
        const std::function<int(const std::vector<bf16>&)>& decide_accept
    );
    size_t state_row_bytes() const;
    size_t state_fixed_bytes() const;
    bool state_fits(const qwen4_engine_state* st) const;
};
