// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file inkling2_npu.hpp
/// \brief inkling2_npu class
/// \author FastFlowLM Team
/// \date 2026-11-21
/// \note The engine for Inkling-2-Mini (inkling2_loop), text only: 24 weight layers, layers
///       6-17 run three times (48 layer applications), 128-expert top-8 MoE in every layer,
///       relative-position attention (no RoPE), sliding window 1024 except every 6th layer.
///       Q4_K body, Q4_1 expert down projections, Q8_0 lm_head.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include "lm_config.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "utils/utils.hpp"
#include "causal_lm.hpp"
#include "utils/hybrid_state.hpp"


/// \brief one image for the engine's own vision tower
/// \note rgb is height x width x 3 bytes (RGB, row-major, no padding), exactly as decoded: the tower pads it to whole
///       40 x 40 pixel cells and normalizes it itself. Borrowed; only read during the call.
struct inkling2_image_t {
    const uint8_t* rgb = nullptr;
    int            height = 0;
    int            width = 0;
};

/// \brief the optional payload of prefill(): the images the prompt's image placeholder tokens (one per cell,
///        inkling2_npu::image_token_id) stand for, in prompt order
/// \note The engine counts the placeholders of the window and throws if they differ from the cells of the images: a
///       mismatch would put one image's rows into another's places. The payload goes with the first window of a prompt,
///       which must hold all the placeholders of its images.
struct inkling2_payload_t {
    const inkling2_image_t* images = nullptr;
    int                     num_images = 0;
};

class inkling2_npu : public causal_lm{
public:
    /// \brief  initialize the inkling2_npu
    /// \param config the configuration
    /// \param npu_instance the npu instance
    /// \param MAX_L context length in tokens (the global layers' K/V grow with it)
    inkling2_npu(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L = 65536);
    ~inkling2_npu();

    /// \brief decode one token
    /// \param ids the token
    /// \return the logits (vocab_size)
    buffer<bf16> forward(int ids) override;

    /// \brief run the prompt into the caches
    /// \return the logits of the last prompt token
    buffer<bf16> prefill(std::vector<int>& ids, void* payload = nullptr) override;

    /// \brief set the context length
    /// \note The convolution state and the sliding-window rows only hold the latest
    ///       position: going back needs restore() or write_state() first.
    /// \param L the context length
    void set_context_length(int L) override;

    /// \brief load the weights
    /// \param q4nx the q4nx
    void load_weights(Q4NX& q4nx) override;

    /// \brief clear the context
    void clear_context() override;

    /// \brief get the k cache
    /// \param layer_idx the cache slot (0-47: layers 0-23, then layers 6-17 of loop passes 2 and 3)
    /// \param idx the token index
    /// \return K of that token, all KV heads in head order
    buffer<bf16> get_k_cache(int layer_idx, int idx) override;

    /// \brief get the v cache
    /// \param layer_idx the cache slot (as get_k_cache)
    /// \param idx the token index
    /// \return V of that token, all KV heads in head order
    buffer<bf16> get_v_cache(int layer_idx, int idx) override;

    /// \brief resize the caches, keeping the conversation
    /// \param MAX_L the max length
    void update_max_length(uint32_t MAX_L) override;

    /// \brief get the current context length
    /// \return the current context length
    int get_current_context_length() override;
    int checkpoint() override;
    int restore() override;

    // ---- speculation (DFlash2 drafter): verify of a block of VERIFY_ROWS tokens ------------------------------------------
    /// \brief rows of one verify: the anchor token plus 7 drafted ones (the drafter's block); fixed, so that batched
    ///        kernels can be built for exactly this many rows
    static constexpr int VERIFY_ROWS = 8;
    /// \brief taps per position: the hidden states at layer visits 5, 23, 41 (what the visit reads) and 48 (after the
    ///        final mix and norm), visits counted over the 48 layer applications (layers 6-17 three times)
    static constexpr int NUM_TAPS = 4;
    static constexpr int TAP_DIM = 2304;

    /// \brief keep the taps of the latest `window` positions of everything run from now on (prompt, verify): 0 switches
    ///        them off. Call before prefill(). Tokens run by forward() leave no taps (a gap the next verify tolerates,
    ///        read_taps() refuses it)
    void enable_taps(int window);

    /// \brief run VERIFY_ROWS tokens as the next positions and keep their state; the result is equal to VERIFY_ROWS
    ///        forward() calls
    /// \param ids    the tokens: ids[0] is the one the context's last accepted position produced, ids[1..7] the draft
    /// \param logits [VERIFY_ROWS][vocab_size()] floats: row i = logits after ids[i] (VOCAB_PAD - VOCAB tail = -1e30)
    /// \note The state before the block is kept for rollback() until the next verify / forward / prefill.
    void verify(const int* ids, float* logits);

    /// \brief cut the last verify() back to its first `keep` tokens (0..VERIFY_ROWS): the position, convolution
    ///        states, K/V rows and taps are exactly those of never having run the others
    void rollback(int keep);

    /// \brief copy the taps of positions [pos, pos + n) to dst ([n][NUM_TAPS][TAP_DIM] floats)
    /// \return false if any of them is not kept
    bool read_taps(int pos, int n, float* dst);

    /// \brief whether the last verify() ran on the NPU (until the following rollback()), and whether forward() decodes
    ///        on the NPU; false means the host model ran it (measurement guard)
    bool last_verify_on_npu() const;
    bool decode_on_npu() const;

    // ---- speculative decoding with the DFlash2 drafter (causal_lm hooks) -------------------------------------------------
    // The drafter is the config's draft_model_path package (dflash_weight.q4nx + draft_vocab.txt, the ids its pruned head
    // scores); its matrix products and attention run on <xclbins>/dflash2.xclbin. Without them the engine decodes one
    // token at a time. Every function below but the two causal_lm overrides is non-virtual: no vtable slot is added.

    /// \brief true once the drafter is loaded and the NPU decode and verify are there
    bool supports_speculation() const override;

    /// \brief draft 7 tokens after `last_token`, verify the block of 8 on the NPU, commit the agreeing prefix
    /// \param last_token the token the caller would otherwise pass to forward()
    /// \param max_draft drafts that may be accepted, clamped to 7 (the drafter always drafts 7, the verify runs 8 rows)
    /// \return the committed tokens (1 .. max_draft + 1), or {} to decline (no drafter, a context too close to MAX_L for
    ///         another 8 rows, a failed drafter): the caller then runs forward()
    /// \note All but the LAST returned token are in the caches; the last one has no K/V row yet, like a token out of
    ///       forward(). Row i's token is the argmax of the verify's row i unless set_speculation_chooser() picks it.
    std::vector<int> speculate(int last_token, int max_draft) override;

    /// \brief microseconds of the last speculate() spent bringing the prompt's taps into the drafter (prompt-phase
    ///        work, nonzero only on the first cycle after a prefill): the caller moves them from decode to prefill time
    uint64_t last_speculation_prime_us() const override;

    /// \brief the token ids that end a generation: a block is committed up to and including the first of them
    void set_stop_tokens(const std::vector<int>& ids);

    /// \brief pick each verify row's token under the caller's constraint or sampler
    /// \param chooser (row, that row's logits [vocab], vocab) -> the token taken at that row; empty clears it
    /// \note Rows are asked in order and the asking stops at the first row whose token differs from the draft it checks
    ///       (or is a stop token), so the chooser sees exactly the tokens that are committed, in order.
    void set_speculation_chooser(std::function<int(int, const float*, int)> chooser);

    /// \brief drafts accepted per cycle (add 1 for the tokens per cycle), and accepted / offered drafts, since load or
    ///        the last reset_speculation_stats(); blind to stop tokens
    double mean_accepted_length() const;
    double draft_hit_rate() const;
    uint64_t speculation_cycles() const;
    /// \brief "DFlash acceptance length: ..., hit rate: ...%" or "" before the first cycle; report_ prints it
    std::string speculation_stats() const;
    void report_speculation_stats() const;
    /// \brief the per-phase time breakdown (indented for show_profile()'s statistics block), "" before the first cycle
    std::string speculation_timing() const;
    /// \brief (extend + draft + verify + commit) / cycle time; 0 before the first cycle
    double speculation_phase_fraction() const;
    /// \brief the verify logits [rows][vocab] the last speculate()'s tokens were taken from (rows = tokens returned);
    ///        nullptr if it declined. Valid until the next speculate()
    const float* last_speculation_logits(int& rows, int& vocab) const;
    void reset_speculation_stats();

    /// \brief the placeholder token the prompt repeats once per image cell
    static constexpr int image_token_id = 200054;

    /// \brief whether vision_weight.q4nx is in the model folder and the image tower is enabled (INKLING2_VISION=0 turns it off)
    bool has_vision_tower() const;

    /// \brief the image tokens (cells of 40 x 40 pixels) an image of this size takes
    int image_tokens_for(int height, int width) const;

    // ---- saved states (see flm_state_api.h) --------------------------------
    // state[0] holds every convolution state and the last 1023 K/V rows of the
    // sliding-window layers; kv_k / kv_v hold the rows of the 8 global cache slots.
    std::unique_ptr<hybrid_engine_state> new_state();
    int read_state(hybrid_engine_state& state, int kv_from);
    int write_state(const hybrid_engine_state& state);
    int write_state_kv(const hybrid_engine_state& state);

private:
    struct Impl;
    Impl* _impl;
};

/// \brief the saved-state table of this engine (flm_state_api.h); nullptr if `engine` is not an inkling2_npu
extern "C" const flm_state_api* inkling2_npu_state_api(void* engine);
