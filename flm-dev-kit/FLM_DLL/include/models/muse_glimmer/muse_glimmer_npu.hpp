// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_glimmer_npu.hpp
/// \brief muse_glimmer_npu class
/// \author FastFlowLM Team
/// \date 2026-12-18
/// \note The engine for Muse-Glimmer-1.5-30B (text): 52 dense layers (6656 wide,
///       SwiGLU 19968), gated attention (sigmoid output gate), q/k norms, 32 q / 2
///       KV heads, a 2048-token sliding window on 3 layers of 4 and no RoPE on the
///       4th (full) one, sandwich norms, a soft-capped Q4_K lm_head. Q4_K body.
///       MUSE_HOST=1 runs everything on the host (bring-up and comparisons).
///       Images and video go through the engine's own vision tower (prefill()'s
///       muse_glimmer_payload_t, contract below).
#pragma once
#include "lm_config.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "modules/embedding.hpp"
#include "tensor_2d.hpp"
#include "utils/utils.hpp"
#include "causal_lm.hpp"
#include "utils/hybrid_state.hpp"
#include <cstdint>
#include <functional>
#include <string>
#include <vector>


// ---- images and video (the engine's own vision tower, vision_weight.q4nx) ------------------------------------------
//
// Contract with the frontend:
//   * Pixels: RGB8, height x width x 3 bytes, row-major, no padding, exactly as decoded. Borrowed: read only during
//     prefill(). The engine resizes (Pillow's Lanczos), normalizes (u8 / 127.5 - 1) and patchifies itself.
//   * Image: gh x gw cells of 28 x 28 pixels, one <|patch|> token (muse_glimmer_npu::image_token_id) per cell, raster
//     order. image_grid_for() gives the grid: the one closest to the image's aspect ratio with at most max_tokens cells
//     (0: 1024, the engine's default; at most 4096, the model's cap); a tie takes the grid with more cells. grid_h /
//     grid_w > 0 force a grid (the frontend's own smart resize, e.g. to match another processor).
//   * Video: frames paired in order (0, 1), (2, 3), ..; an odd count repeats the last frame. Every pair is gh x gw cells
//     of 56 x 56 pixels (at most 256 per pair; the 2 x 2 patches of a 28-pixel cell are pooled), one <|video|> token
//     (video_token_id) per cell, raster order, pair after pair. All frames of a video have one size.
//   * The prompt holds exactly the placeholders of the payload: the n-th <|patch|> of the prompt takes the n-th image
//     row (images in payload order), the n-th <|video|> the n-th video row. prefill() throws on any other count. The
//     text around them (image / frame markers, timestamps) is the frontend's.
//   * The rows replace the placeholders' embeddings before the model's first (weightless) RMS norm.
//   * The tower runs on the NPU (vision_mm_acc16.xclbin + vision_attn.xclbin, set up on the first image) or on the
//     host (MUSE_VISION_NPU=0, MUSE_HOST=1, or the xclbins missing). MUSE_VISION=0 leaves the tower out.

/// \brief one image
struct muse_glimmer_image_t {
    const uint8_t* rgb = nullptr;   ///< height x width x 3
    int height = 0;
    int width = 0;
    int max_tokens = 0;             ///< cap on the cells (0: 1024; at most 4096)
    int grid_h = 0, grid_w = 0;     ///< > 0: this grid of 28-pixel cells instead (grid_h * grid_w <= 4096)
};

/// \brief one video
struct muse_glimmer_video_t {
    const uint8_t* const* frames = nullptr;   ///< num_frames pointers to height x width x 3
    int num_frames = 0;
    int height = 0;
    int width = 0;
    int grid_h = 0, grid_w = 0;               ///< > 0: this grid of 56-pixel cells per pair instead (<= 256 cells)
};

/// \brief the optional payload of prefill()
struct muse_glimmer_payload_t {
    const muse_glimmer_image_t* images = nullptr;
    int num_images = 0;
    const muse_glimmer_video_t* videos = nullptr;
    int num_videos = 0;
};

class muse_glimmer_npu : public causal_lm{
public:
    /// \brief  initialize the muse_glimmer_npu
    /// \param config the configuration
    /// \param npu_instance the npu instance
    /// \param MAX_L KV cache length in tokens; rounded up to a power of two in
    ///        [4096, 131072]
    muse_glimmer_npu(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L = 16384);
    ~muse_glimmer_npu();

    /// \brief decode one token
    /// \param ids the token
    /// \return the logits (vocab_size)
    buffer<bf16> forward(int ids) override;

    /// \brief run the prompt into the KV cache
    /// \return the logits of the last prompt token
    buffer<bf16> prefill(std::vector<int>& ids, void* payload = nullptr) override;

    /// \brief set the context length
    /// \param L the context length
    void set_context_length(int L) override;

    /// \brief load the weights
    /// \param q4nx the q4nx
    void load_weights(Q4NX& q4nx) override;

    /// \brief clear the context
    void clear_context() override;

    /// \brief get the k cache
    /// \param layer_idx the layer index
    /// \param idx the token index
    /// \return K of that token, all KV heads in head order
    buffer<bf16> get_k_cache(int layer_idx, int idx) override;

    /// \brief get the v cache
    /// \param layer_idx the layer index
    /// \param idx the token index
    /// \return V of that token, all KV heads in head order
    buffer<bf16> get_v_cache(int layer_idx, int idx) override;

    /// \brief grow the KV caches, keeping the conversation
    /// \param MAX_L the max length
    void update_max_length(uint32_t MAX_L) override;

    /// \brief get the current context length
    /// \return the current context length
    int get_current_context_length() override;
    int checkpoint() override;
    int restore() override;

    // ---- vision (see the contract above) -------------------------------------
    static constexpr int image_token_id = 200092;   ///< <|patch|>: one per image cell
    static constexpr int video_token_id = 200091;   ///< <|video|>: one per video cell of a frame pair
    static constexpr int image_cell_pixels = 28;
    static constexpr int video_cell_pixels = 56;
    static constexpr int max_image_tokens = 4096;
    static constexpr int default_image_tokens = 1024;
    static constexpr int max_video_pair_tokens = 256;

    /// \brief vision_weight.q4nx is in the model folder and the tower is on (MUSE_VISION=0 turns it off)
    bool has_vision_tower() const;
    /// \brief the cells of an image (grid_h x grid_w); max_tokens 0: 1024
    static void image_grid_for(int height, int width, int max_tokens, int& grid_h, int& grid_w);
    /// \brief the <|patch|> tokens of an image
    static int image_tokens_for(int height, int width, int max_tokens = 0);
    /// \brief the cells of one frame pair of a video (grid_h x grid_w)
    static void video_grid_for(int height, int width, int& grid_h, int& grid_w);
    /// \brief the <|video|> tokens of a video: (num_frames + 1) / 2 pairs of video_grid_for cells
    static int video_tokens_for(int height, int width, int num_frames);

    // ---- saved states (see flm_state_api.h) --------------------------------
    // The engine holds no copy of its own context: read_state() copies the live K/V
    // rows into a caller's state, write_state() puts one back. How many states exist
    // and which one is used is the caller's business (PrefixSlotCache).
    // checkpoint()/restore() keep the legacy single-checkpoint path, which is only a
    // remembered context length.
    std::unique_ptr<hybrid_engine_state> new_state();
    int read_state(hybrid_engine_state& state, int kv_from);
    int write_state(const hybrid_engine_state& state);
    int write_state_kv(const hybrid_engine_state& state);

    // ---- speculative decoding with the DFlash2 drafter (causal_lm hooks) -------------------------------------------------
    // The drafter is the config's draft_model_path package (muse-glimmer1.5-dflash2:30b: dflash_weight.q4nx,
    // draft_vocab.txt); the block of 8 is verified on <xclbins>/verify.xclbin (muse_verify.switches). Without them the
    // engine decodes one token at a time. Every function below but the three causal_lm overrides is non-virtual: no
    // vtable slot is added.

    /// \brief true once the drafter is loaded and the NPU decode and verify are there
    bool supports_speculation() const override;

    /// \brief draft 7 tokens after `last_token`, verify the block of 8 on the NPU, commit the agreeing prefix
    /// \param last_token the token the caller would otherwise pass to forward()
    /// \param max_draft drafts that may be accepted, clamped to 7 (the drafter always drafts 7, the verify runs 8 rows)
    /// \return the committed tokens (1 .. max_draft + 1), or {} to decline (no drafter, a context too close to MAX_L for
    ///         another 8 rows, a reply whose drafts are accepted too rarely, an NPU run that failed): the caller then
    ///         runs forward()
    /// \note All but the LAST returned token are in the caches; the last one has no K/V row yet, like a token out of
    ///       forward(). Row i's token is the argmax of the verify's row i unless set_speculation_chooser() picks it.
    std::vector<int> speculate(int last_token, int max_draft) override;

    /// \brief microseconds of the last speculate() spent bringing the prompt's taps into the drafter (nonzero only on
    ///        the first cycle after a prefill): the caller moves them from decode to prefill time
    uint64_t last_speculation_prime_us() const override;

    /// \brief the token ids that end a generation: a block is committed up to and including the first of them
    void set_stop_tokens(const std::vector<int>& ids);

    /// \brief pick each verify row's token under the caller's constraint or sampler
    /// \param chooser (row, that row's logits [vocab] after the soft cap, vocab) -> the token taken at that row; empty
    ///        clears it
    /// \note Rows are asked in order and the asking stops at the first row whose token differs from the draft it checks
    ///       (or is a stop token), so the chooser sees exactly the tokens that are committed, in order.
    void set_speculation_chooser(std::function<int(int, const float*, int)> chooser);

    /// \brief drafts accepted per cycle, and accepted / offered drafts, since load or reset_speculation_stats()
    double mean_accepted_length() const;
    double draft_hit_rate() const;
    uint64_t speculation_cycles() const;
    /// \brief "DFlash acceptance length: ..., hit rate: ...%" or "" before the first cycle
    std::string speculation_stats() const;
    /// \brief the per-phase time breakdown (indented for show_profile()'s statistics block), "" before the first cycle
    std::string speculation_timing() const;
    /// \brief the verify logits [rows][vocab] the last speculate()'s tokens were taken from (rows = tokens returned);
    ///        nullptr if it declined. Valid until the next speculate()
    const float* last_speculation_logits(int& rows, int& vocab) const;
    void reset_speculation_stats();

private:
    struct Impl;
    Impl* _impl;
};

/// \brief the saved-state table of this engine (flm_state_api.h); nullptr if `engine` is not a muse_glimmer_npu
extern "C" const flm_state_api* muse_glimmer_npu_state_api(void* engine);
