// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
#include "models/muse_glimmer/muse_glimmer_npu.hpp"
#include "muse_glimmer_model_def.hpp"
#include "muse_glimmer_npu_sequence.hpp"
#include "muse_glimmer_prefill.hpp"
#include "muse_glimmer_speculate.hpp"
#include "muse_glimmer_vision.hpp"
#include "utils/kv_rows_state.hpp"

/// @brief a layer's KV cache as kv_rows_state.hpp sees it: a host-only buffer
///        (MUSE_HOST=1) has no device side to sync
struct muse_kv_ref {
    buffer<bf16>* b;
    void sync_from_device() { if (b->has_bo()) b->sync_from_device(); }
    void sync_to_device() { if (b->has_bo()) b->sync_to_device(); }
    bf16* data() { return b->data(); }
};

/// @brief everything the engine owns
/// @note  One token on the NPU: the normed embedding into x, then one runlist of 52
///        layer runs on layer.xclbin, all reading and writing the same x buffer (two
///        sequences: sliding-window layers and full-attention ones), then the final
///        norm + lm_head on lm_head.xclbin (its own hw context and BOs: the last
///        hidden row is copied into lm_x; on the host when that xclbin is missing),
///        and the soft cap on the host. The prompt runs through the host prefill
///        (muse_glimmer_prefill_context), which writes the decode KV caches in place.
///        MUSE_HOST=1 (or no NPU): every buffer is plain host memory and a token is
///        muse_glimmer_prefill_context::forward of one row, then the lm_head on the
///        host too.
struct muse_glimmer_npu::Impl{
    LM_Config config;
    npu_xclbin_manager *npu;
    muse_glimmer_desc desc;
    bool host_only;
    std::unique_ptr<muse_glimmer_prefill_context> pctx;   // the batched prefill
    std::unique_ptr<muse_glimmer_npu_sequence> sequence;  // the decode overlay's (NPU only)
    uint32_t MAX_L;
    // tokens per batched prefill chunk: bounds the scratch (~420 KB a token, ~1.7 GB a chunk)
    static constexpr int PREFILL_CHUNK = 4096;

    // ---- NPU decode (not used host-only) ----
    npu_app_manager* layer_app_manager = nullptr;   // layer.xclbin
    npu_app layer_swa;                              // sliding-window layers
    npu_app layer_full;                             // full-attention layers
    buffer<bf16> x;                                 // the hidden state, every layer's in and out
    flm_rt::runlist layer_runlist;                  // the 52 layer runs of the next token
    // lm_head.xclbin: final norm + lm_head on the NPU when the file is there (and
    // MUSE_LMHEAD_HOST is not set); lm_x, lm_head_weights and logits are then its BOs
    bool npu_lm_head = false;
    npu_app_manager* lm_head_app_manager = nullptr;
    npu_app lm_head_app;
    buffer<bf16> lm_x;                              // [hidden | final_norm], 2 D
    flm_rt::run lm_head_run;

    // per layer
    std::vector<buffer<u8>> proj_weights;
    std::vector<buffer<bf16>> rms_weights;
    std::vector<buffer<bf16>> rope_rms_weights;   // [cos | sin | q_norm | k_norm]
    std::vector<buffer<bf16>> kv_caches;          // [K col 0][K col 1][V col 0][V col 1]

    std::vector<bf16> final_norm;                 // model.norm.weight
    buffer<u8> lm_head_weights;                   // Q4_K, vocab_size_padded rows: pairs order
                                                  // (host) or lm_head_npu_layout (npu_lm_head)
    buffer<bf16> logits;
    buffer<bf16> logits_valid;                    // vocab_size soft capped logits (host)
    std::unique_ptr<Embedding> embedding;
    std::vector<bf16> hidden;                     // the prefill's rows, then the last one's state

    // ---- vision (muse_glimmer_vision.hpp) ----
    std::unique_ptr<muse_vision::tower> vision;   // null: no vision_weight.q4nx (or MUSE_VISION=0)
    bool vision_npu_tried = false;                // the NPU accel is set up on the first image
    // the current prompt's tower rows (bf16 [n][D]) and how many of each its earlier chunks used
    std::vector<uint16_t> image_rows, video_rows;
    size_t image_next = 0, video_next = 0;

    int current_context_length;
    int checkpoint_context_length;
    bool is_checkpoint_valid;
    /// @brief highest context length reached since the rows were last known to be zero
    size_t dirty_rows = 0;

    Impl(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L);
    ~Impl();

    buffer<bf16> forward(int ids);
    buffer<bf16> prefill(std::vector<int>& ids, void* payload = nullptr);
    void set_context_length(int L);
    void load_weights(Q4NX& q4nx);
    void update_max_length(uint32_t MAX_L);
    void clear_context();
    buffer<bf16> get_k_cache(int layer_idx, int idx);
    buffer<bf16> get_v_cache(int layer_idx, int idx);
    int get_current_context_length() { return current_context_length; }
    int checkpoint();
    int restore();

    kv_row_layout kv_layout() const;
    std::vector<muse_kv_ref> kv_refs();
    std::unique_ptr<hybrid_engine_state> new_state();
    int read_state(hybrid_engine_state& state, int kv_from);
    int write_state(const hybrid_engine_state& state);
    int write_state_kv(const hybrid_engine_state& state);

    /// @brief round a requested KV length up to a power of two in [4096, MAX_CONTEXT]
    static uint32_t _normalize_max_length(uint32_t requested);
    /// @brief a buffer of n elements: a BO on the NPU, plain memory host-only
    template <class T> buffer<T> _alloc(size_t n);
    /// @brief the decode buffers of every layer, as the prefill reads them
    std::vector<muse_glimmer_layer_buffers> _layer_buffers();
    /// @brief n tokens at the context length through every layer (the normed
    ///        embeddings in `hidden`); `hidden` keeps the last row's output
    void _run_tokens(const int* ids, int n);
    /// @brief the tower rows of a payload into image_rows / video_rows (checked against the prompt's placeholders)
    void _encode_vision(const muse_glimmer_payload_t& payload, const std::vector<int>& ids);
    /// @brief set up the tower's NPU half (once; the host path when that fails or is turned off)
    void _vision_accel();
    /// @brief hidden's last row -> final norm -> lm_head -> soft cap -> logits, in two
    ///        halves: starts the final norm + lm_head on h (on the NPU it runs while the host
    ///        prepares the next token; on the host it is done on return)
    void _lm_head_start(const bf16* h);
    /// @brief waits for _lm_head_start, then the soft cap from logits into logits_valid
    void _lm_head_finish();
    /// @brief the app layer `l` runs on
    npu_app& _layer_app(uint32_t l) { return desc.is_sliding(l) ? layer_swa : layer_full; }
    /// @brief sequences + runs for the token at position current_context_length
    void _prepare_decode();
    /// @brief cos / sin of position `pos` into every RoPE layer's rope buffer
    void _set_rope(int pos);
    /// @brief normed embedding of `id` into x, then all layers on the NPU; x holds
    ///        the last layer's output
    void _run_layers_npu(int id);
    buffer<bf16> _gather_kv_row(int layer_idx, int kv, int idx);

    // ---- DFlash2 speculation (muse_glimmer_speculate_impl.hpp; null: no drafter) ----
    /// @brief the drafter of config.json's draft_model_path (FLM_DFLASH_PATH; FLM_DFLASH=0: none) and the verify
    void spec_load(Q4NX& q4nx);
    /// @brief the verify's context and BOs (once) and its per-MAX_L state (again after update_max_length)
    bool spec_make_verify();
    /// @brief whether the prefill keeps layer `layer_idx`'s output rows (a drafter tap)
    bool spec_tapped(int layer_idx);
    /// @brief the prefill's output rows of a tapped layer: positions pos0 .. pos0 + L_in into the tap ring
    void spec_taps(int layer_idx, const bf16* hs, int L_in, int pos0);
    /// @brief the taps end at L (tokens ran without them); reset: the drafter starts over too (a new context)
    void spec_forget(int L, bool reset);
    /// @brief the drafter's context up to `pos` (the anchor), as a cycle at pos starts: the taps of the positions run
    ///        since its last extend, or a restart at pos; the rows extended
    int spec_sync_drafter(int pos);
    /// @brief read_state: the drafter's context at the context length into the state (a muse_saved_state)
    void spec_save_drafter(hybrid_engine_state& state);
    /// @brief write_state, after the K/V rows: the saved drafter context back when it is at the context length, else
    ///        spec_forget(reset)
    void spec_load_drafter(const hybrid_engine_state& state);
    /// @brief waits for the last cycle's commit job
    void spec_wait();
    /// @brief before anything else uses the caches: spec_wait, the verify rows past the context zeroed again and
    ///        (sequence) the decode sequence of the context length rebuilt
    void spec_settle(bool sequence = true);
    /// @brief one draft + verify + commit: the committed tokens into out (none: declined, decode one token)
    void speculate_cycle(int last_token, int max_draft, std::vector<int>& out);
    std::string spec_stats_line() const;
    std::string spec_timing_block() const;
    std::unique_ptr<muse_spec> spec;              // last: its commit worker ends before the BOs it uses
};
