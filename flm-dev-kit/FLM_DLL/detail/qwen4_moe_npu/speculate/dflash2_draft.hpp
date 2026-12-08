// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file dflash2_draft.hpp
/// \brief the DFlash2 block-diffusion drafter of Qwen4-35B-A3B (RadixArk/Qwen4-35B-A3B-Dflash2), on the host or with its matrix
///        products and context attention on the NPU
/// \note Host only. Reads dflash_weight.q4nx (Q4_K or bfp16 matrices, bf16 norms / convolutions / selector) in place. One sequence.
///       Per cycle: draft() = 8 rows (the anchor token + 7 mask tokens, the target's token embeddings), 5 sliding-window
///       (2048) layers with two-tap grouped dynamic convolutions around attention and MLP, attending to the context's K/V
///       (computed from the target's 5 taps by extend()) and to the block (causal), then the low-rank candidate
///       selector over the top 16 raw target logits (the tied embedding) of each drafted row.
///       The shapes are the 35B-A3B draft's (head dim 128, 2 kv heads, FFN 6144, rope theta 1e7).
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace q4m_dflash2 {

constexpr int D = 2048, NTAP = 5, BLOCK = 8, NDRAFT = BLOCK - 1;
constexpr int VOCAB = 248320;   // the tied embedding's rows (= the selector codebooks' rows)

/// \brief the target's lm_head on T final-normed rows hn[T][D]: raw logits[T][VOCAB]
using lm_head_fn = std::function<void(const float* hn, int T, float* logits)>;

class drafter {
public:
    drafter();
    ~drafter();
    drafter(const drafter&) = delete;
    drafter& operator=(const drafter&) = delete;

    /// \brief map PKG_DIR/dflash_weight.q4nx (or a .q4nx file path); throws on a missing or misshapen tensor
    void load(const std::string& path);
    /// \brief the context is empty again
    void reset();
    /// \brief the context is empty again and the next draft() is at position `pos` (the target ran the tokens before it
    ///        without taps): draft() then attends to the block only, extend() goes on from `pos`
    void restart(int pos);
    /// \brief positions whose K/V are known: [0, context_length())
    int context_length() const;
    /// \brief the taps of positions [pos0, pos0 + n) ([n][NTAP][D] fp32, the target's) into the context K/V.
    ///        pos0 <= context_length(): rows from it on are recomputed (a rollback); a pos0 beyond it drops the older
    ///        context (the taps kept by the target are a window)
    void extend(int pos0, int n, const float* taps);

    /// \brief a copy of the context: the K/V of positions [base, filled), the last window's at most ([NL][K, V][n][KVD] fp32)
    struct context {
        int base = 0, filled = -1;   // filled < 0: none
        std::vector<float> kv;
    };
    void save_context(context& c) const;
    /// \brief c becomes the context (draft() then attends to what it would have at c.filled)
    void load_context(const context& c);
    /// \brief bytes of a saved context of a sequence of `length` positions
    static size_t context_bytes(int length);

    /// \brief draft the 7 tokens after `anchor` (token id; the first token of the block, at position `pos`, which is
    ///        context_length()). anchor_emb / mask_emb: the block's input rows (the target's token embeddings), [D] each.
    ///        Greedy: out[j] is the selector's pick for the token after block position j (j = 0 .. 6)
    void draft(int pos, int anchor, const float* anchor_emb, const float* mask_emb, const lm_head_fn& lm, int* out);

    /// \brief seconds of the last draft() call by phase: dyn (the convolutions' kernel projections), attn (q/k norms,
    ///        rope, attention over the context), mm (matrix products), elem (everything else in the layers), lm (the
    ///        target's lm_head callback or the pruned head), sel (the selector without it)
    struct phases { double dyn = 0, attn = 0, mm = 0, elem = 0, lm = 0, sel = 0; };
    const phases& last_phases() const;
    /// \brief DIAG: the last draft's final-normed rows [8][D]
    const float* last_hidden() const;

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

}  // namespace q4m_dflash2
