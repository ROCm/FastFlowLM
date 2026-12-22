// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_glimmer_vision.hpp
/// \brief the Muse-Glimmer-1.5 vision tower (vision_weight.q4nx -> one 6656-wide row per image / video token)
///
///   Input. An image is resized (Lanczos, antialiased, as Pillow) to gh x gw cells of 28 x 28 pixels, one language
///   model token per cell; a video is cut into pairs of frames, each pair resized to gh x gw cells of 56 x 56 pixels,
///   one token per cell. A cell holds 2 x 2 patches of 14 x 14 pixels (a video cell 4 x 4, pooled 2 x 2 at the end).
///   A patch row is 1176 values (t, c, py, px): two frames (an image repeats its one frame), 3 channels, 14 x 14,
///   each u8 / 127.5 - 1.
///
///   Tower (per image or video pair, N = H x W patches): patch linear (1176 -> 1536, no bias) + a position embedding
///   resampled bilinearly from a learned 32 x 32 table (half-pixel centres, row over H, column over W, taps outside
///   the table weigh 0), ln_pre, then 50 pre-LN layers (16 heads x 96, bidirectional, axial 2D rotary position on q
///   and k, exact-GELU MLP of 8960). Layers 3, 7, .., 47 and 49 attend over all N rows ("full"); the others inside
///   windows of 32 x 32 patches (the rows are reordered window by window for the whole tower). Then ln_post; a video
///   pair averages 2 x 2 patches. Each cell's 4 rows are interleaved channel-major (row u, value d * 4 + k for
///   patch k = 2 iy + ix of the cell) into 6144 values, then the adapter (6144 -> 4096 -> 4096, GELU after each,
///   no bias) and the projection to 6656 (no bias).
///
///   The rows replace the embeddings of the placeholder tokens (<|patch|> 200092 for an image, <|video|> 200091 for
///   a video) before the language model's own weightless RMSNorm, which they get like every other row.
///
///   The host path here is the reference (fp32 activations, bf16 weights read in place, row major [N][K]).
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace muse_vision {

using u16 = uint16_t;

constexpr int PATCH = 14;                    // patch edge in pixels
constexpr int MERGE = 2;                     // patches per cell edge (before the video pool)
constexpr int TPATCH = 2;                    // frames per patch row
constexpr int PATCH_K = TPATCH * 3 * PATCH * PATCH;   // 1176
constexpr int DIM = 1536;
constexpr int NHEAD = 16;
constexpr int HDIM = 96;
constexpr int FFN = 8960;
constexpr int NLAYER = 50;
constexpr int POS_SIDE = 32;                 // the learned position table is 32 x 32
constexpr int WINDOW = 32;                   // window edge in patches
constexpr int MERGED = MERGE * MERGE * DIM;  // 6144
constexpr int ADAPT = 4096;
constexpr int OUT_DIM = 6656;                // the text model's width
constexpr int IMAGE_UNIT = PATCH * MERGE;    // 28 pixels per image cell
constexpr int VIDEO_UNIT = 2 * IMAGE_UNIT;   // 56 pixels per video cell
constexpr int MAX_IMAGE_TOKENS = 4096;       // the model's cap per image
constexpr int DEFAULT_IMAGE_TOKENS = 1024;   // the engine's default cap per image
constexpr int VIDEO_PAIR_TOKENS = 256;       // the cap per video frame pair (after the pool)
constexpr int IMAGE_TOKEN_ID = 200092;       // <|patch|>: one per image cell
constexpr int VIDEO_TOKEN_ID = 200091;       // <|video|>: one per video cell of a frame pair

/// \brief layer l attends over the whole frame (else inside 32 x 32 windows)
inline bool full_layer(int l) { return l % 4 == 3 || l == NLAYER - 1; }

/// \brief one image's or one video pair's cells: gh x gw tokens, raster order
struct grid {
    int gh = 0, gw = 0;
    bool video = false;
    int unit() const { return video ? VIDEO_UNIT : IMAGE_UNIT; }
    int H() const { return gh * unit() / PATCH; }   // patch rows
    int W() const { return gw * unit() / PATCH; }   // patch columns
    int patches() const { return H() * W(); }
    int tokens() const { return gh * gw; }
    int height_px() const { return gh * unit(); }
    int width_px() const { return gw * unit(); }
};

/// \brief the cells of an image of height x width pixels: the grid closest to its aspect ratio with at most
///        max_tokens cells (the model's smart resize; a tie takes the grid with more cells)
grid image_grid(int height, int width, int max_tokens = DEFAULT_IMAGE_TOKENS);
/// \brief the cells of a video frame pair of height x width pixels (at most VIDEO_PAIR_TOKENS)
grid video_grid(int height, int width);

/// \brief RGB8 src (h x w x 3) -> dst (oh x ow x 3): Pillow's Lanczos (a = 3, antialiased when shrinking, 8-bit
///        fixed-point coefficients, horizontal pass then vertical, each rounded to u8)
void resize_lanczos(const uint8_t* src, int h, int w, uint8_t* dst, int oh, int ow);

/// \brief frames already at g.height_px() x g.width_px() (RGB8) -> patches[g.patches()][PATCH_K] (raster);
///        f1 null: an image (f0 used for both temporal slots)
void patchify(const uint8_t* f0, const uint8_t* f1, const grid& g, float* patches);

/// \brief the device half of the tower: the matrix products and the attention, behind the host flow of
///        tower::encode (layer norms, residuals, position embeddings and the rotary tables stay on the host).
///        The weights are bf16 row major [N][K] (the file's own tensors); activations cross as fp32 rows; an output
///        may alias the input of the same call.
struct accel {
    struct mat {
        const u16* w = nullptr;      // [N][K]
        int N = 0, K = 0;
        const u16* bias = nullptr;   // [N] or null
    };
    struct layer_mats {
        mat q, k, v, proj, fc1, fc2;
    };
    virtual ~accel() = default;
    /// \brief take every matrix (packed into device buffers; the pointers need not outlive the call)
    virtual void bind(const mat& patch, const std::vector<layer_mats>& layers, const mat& adapter1, const mat& adapter2,
                      const mat& out) = 0;
    /// \brief y[N][DIM] = patches[N][PATCH_K] W^T
    virtual void embed(const float* patches, int N, float* y) = 0;
    /// \brief delta[L][DIM] = proj(attention(rotate(q, k), v)) of the layer-normed rows h [L][DIM], attention inside
    ///        each segment [seg[i], seg[i + 1]) of the rows; cos / sin [L][HDIM / 2]: value j of a head turns with
    ///        value j + 48 (rotate-half)
    virtual void attention(int layer, const float* h, int L, const float* cos, const float* sin,
                           const std::vector<int>& seg, float* delta) = 0;
    /// \brief delta[L][DIM] = fc2(gelu(fc1(h)))
    virtual void mlp(int layer, const float* h, int L, float* delta) = 0;
    /// \brief out[N][OUT_DIM] = out(gelu(adapter2(gelu(adapter1(rows))))), rows [N][MERGED]
    virtual void merge(const float* rows, int N, float* out) = 0;
    /// \brief optional whole blocks, the layer norm (weight ln_w, bias ln_b, eps 1e-5) and the residual add included:
    ///        x += attention(layer_norm(x)) / x += mlp(layer_norm(x)) on x [L][DIM]. false: not done (the tower then
    ///        calls layer_norm + attention / mlp itself)
    virtual bool attention_block(int, float*, const float*, const float*, int, const float*, const float*,
                                 const std::vector<int>&) { return false; }
    virtual bool mlp_block(int, float*, const float*, const float*, int) { return false; }
};

class tower {
public:
    tower();
    ~tower();
    tower(const tower&) = delete;
    tower& operator=(const tower&) = delete;

    /// \brief map vision_weight.q4nx and locate every tensor; throws on a missing or misshapen one
    void load(const std::string& vision_q4nx);

    /// \brief run the matrix products and the attention on a device from now on (nullptr: back to the host path)
    void set_accel(std::unique_ptr<accel> a);
    bool has_accel() const;

    /// \brief the tokens of one image or video pair: patches as patchify makes them -> out_bf16[tokens][OUT_DIM]
    ///        (round to nearest even); with out_f32, the same rows in fp32 before that rounding
    void encode(const float* patches, const grid& g, u16* out_bf16, float* out_f32 = nullptr) const;

    /// \brief DIAG: set, it sees "embed" (patch + position, raster), "layer<i>" (window order) and "ln_post"
    ///        (raster, after the video pool); rows x cols fp32
    std::function<void(const char* tag, const float* x, int rows, int cols)> trace;

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

}  // namespace muse_vision
