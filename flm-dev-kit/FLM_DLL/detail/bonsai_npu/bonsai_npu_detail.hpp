// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file bonsai_npu_detail.hpp
/// \brief bonsai_npu::Impl
#ifndef __BONSAI_NPU_DETAIL_HPP__
#define __BONSAI_NPU_DETAIL_HPP__
#include <functional>
#include <memory>
#include "models/bonsai/bonsai_npu.hpp"
#include "bonsai_model_def.hpp"
#include "bonsai_npu_sequence.hpp"
#include "bonsai_bfp16.hpp"
#include "bonsai_host.hpp"
#include "bonsai_prefill.hpp"

struct bonsai_npu::Impl {
    LM_Config config;
    npu_xclbin_manager* npu;
    bonsai::bonsai_desc desc;
    std::unique_ptr<bonsai_npu_sequence> sequence;
    std::unique_ptr<bonsai_host_graph> host;

    uint32_t MAX_L;
    int current_context_length = 0;
    /// @brief decode and lm_head on the array; false with BONSAI_HOST=1 (no xclbin is loaded)
    bool on_npu = true;
    /// @brief BONSAI_PREFILL=host runs the prefill on the host (the reference); default: on the array
    bool prefill_on_npu = true;
    /// @brief the matmul and the attention in one xclbin (prefill_overlay.xclbin); BONSAI_PREFILL_OVERLAY=0 runs
    ///        them as two xclbins (context switches)
    bool prefill_overlay = true;
    /// @brief BONSAI_PREFILL_ATTN=host keeps the prefill attention on the host (debug; also past 16K keys)
    bool prefill_attn_host = false;
    /// @brief rows per NPU prefill piece (BONSAI_PREFILL_PIECE, a multiple of 512)
    int prefill_piece = 2048;
    /// @brief BONSAI_PF_OVERLAP=0 runs the prefill serially; default (XRT): each piece of at least 1024 rows is
    ///        split into row parts, and the host works on one part while a matmul runs on another. Off by default
    ///        in the HRX build (not tested there yet).
    bool pf_overlap = true;
    /// @brief BONSAI_PF_PARTS: row parts of the overlapped prefill (2..bonsai_pf_apps::MAX_PARTS)
    int pf_parts = 2;
    /// @brief BONSAI_PROFILE=1: print the prefill stage times of every call
    bool profile = false;
    /// @brief BONSAI_PF_CHECK=1: each prefill stage against a host reference from the same inputs (slow)
    bool pf_check = false;
    std::unique_ptr<bonsai_prefill_state> pf;

    bool is_checkpoint_valid = false;
    int checkpoint_context_length = 0;

    npu_app_manager* layer_app_manager = nullptr;
    /// @brief one half of the decode ping-pong (hunyuan_npu): the sequences, runlists and rope
    ///        table of one context length, built while the other slot's token is on the array
    struct decode_slot_t {
        npu_app layer;
        npu_app set_layer_rtp;
        flm_rt::runlist run;
        flm_rt::runlist run_logits;
        std::vector<buffer<bf16>> rope;
        int L = -1;
    };
    decode_slot_t decode_slots[2];
    int active_slot = 0;
    npu_app lm_head;
    flm_rt::run lm_head_run;

    /// @brief per layer: the weight BO (bonsai_desc offsets), [input_ln | post_ln], and
    ///        cos | sin | q_norm | k_norm (the host reads q_norm / k_norm from here)
    std::vector<buffer<u8>> proj_weights;
    std::vector<buffer<bf16>> rms_weights;
    std::vector<buffer<bf16>> rope_rms_weights;
    /// @brief per layer: four bf16 quadrants, then the bfp16 copy of the finished 16-key chunks
    std::vector<buffer<bf16>> kv_caches;
    int bfp16_chunks = 0;
    /// @brief rows [0, kv_rows_used) of the bf16 cache may be non-zero
    int kv_rows_used = 0;

    buffer<bf16> x;
    buffer<bf16> final_rms_weight;
    buffer<bf16> decode_hidden;
    buffer<u8> embed_table;
    buffer<u8> lm_head_weights;
    buffer<bf16> logits;
    buffer<bf16> logits_valid;

    double prof_before_us = 0.0;
    double prof_wait_us = 0.0;
    double prof_after_us = 0.0;
    long prof_tokens = 0;
    /// @brief time of the load-time scale check
    double scale_check_ms = 0.0;

    Impl(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L);
    ~Impl();

    buffer<bf16> forward(int ids, bool need_logits = true);
    buffer<bf16> _forward_npu(int ids, bool need_logits);
    buffer<bf16> _forward_host(int ids, bool need_logits);
    buffer<bf16> prefill(std::vector<int>& ids);
    buffer<bf16> _prefill_host(std::vector<int>& ids);
    buffer<bf16> _prefill_npu(std::vector<int>& ids);
    bool _prefill_uses_npu() const;
    void _pf_setup();
    void _pf_open(bool overlay);
    bool _pf_prepare(const std::function<void(bonsai_pf_apps&, bool)>& build);
    void _pf_overlay_failed(const char* what, const std::string& why);
    void _pf_probe_overlay();
    void _pf_build_mm(std::array<npu_app, bonsai_pf_apps::MM_KINDS>& apps, bool overlay, int rows);
    void _pf_build_attn_app(npu_app& app, bool overlay, int begin, int rows);
    void _pf_build_attn(bonsai_pf_apps& a, bool overlay, int L, int L0);
    void _pf_build(bonsai_pf_apps& a, bool overlay, int L, int L0, bool attn);
    void _pf_build_parts(bonsai_pf_apps& a, bool overlay, const int* begin, int np, int L0, bool attn);
    void _pf_piece(int L, int L0);
    void _pf_piece_overlap(int L, int L0, int np);
    buffer<bf16> get_logits(const bf16* hidden);
    void _run_lm_head();

    void embed(int id, bf16* out);
    void _check_scales();
    void set_context_length(int L);
    void load_weights(Q4NX& q4nx);
    void update_max_length(uint32_t MAX_L);
    void clear_context();
    void _check_kv_index(int layer_idx, int idx) const;
    buffer<bf16> get_k_cache(int layer_idx, int idx);
    buffer<bf16> get_v_cache(int layer_idx, int idx);
    int checkpoint();
    int restore();
    void _zero_stale_kv(int first);

    void _allocate_kv();
    void _set_rope(int pos, std::vector<buffer<bf16>>& rope);
    void _build_slot(int slot, int L);
    int _select_slot(int L);
    void _invalidate_slots();
    void _sync_slot_norms();

    void _update_bfp16(int context_len);
    void _update_bfp16_layer(uint32_t layer_idx, int first, int target);
};

#endif  // __BONSAI_NPU_DETAIL_HPP__
