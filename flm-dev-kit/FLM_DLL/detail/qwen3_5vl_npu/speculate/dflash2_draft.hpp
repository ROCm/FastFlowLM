// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file dflash2_draft.hpp
/// \brief the DFlash2 block-diffusion drafter of Qwen3.5-4B (vllm/Qwen3.5-4B-DFlash2) or Qwen3.5-9B
///        (SpaceB-Lab/Qwen3.5-9B-DFlash2), on the host or with its matrix products and context attention on the NPU
/// \note Reads dflash_weight.q4nx (Q4_K or bfp16 matrices, bf16 norms / convolutions / selector) in place. One sequence.
///       Per cycle: draft() = 8 rows (the anchor token + 7 mask tokens, the target's token embeddings), NL sliding-window
///       (2048) layers with two-tap grouped dynamic convolutions around attention and MLP, attending to the context's K/V
///       (computed from the target's NTAP taps by extend()) and to the block (non-causal), then the low-rank candidate
///       selector over the top 16 raw target logits (the target's lm_head) of each drafted row.
///       A package without the convolutions and the selector is a DFlash (v1) drafter (ornith-ai/Ornith-1.5-9B-DFlash):
///       the same layers without the convolutions, each drafted row the argmax of the (pruned) head.
///       The interface is inkling2_npu's dflash2::drafter; the shapes are the package's (dims()): the 4B's 5 layers of
///       16 heads x 256 (4 kv heads) on 5 taps, the 9B's 6 layers of 32 heads x 128 (8 kv heads) on 8 taps.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace qwen35_dflash2 {

constexpr int BLOCK = 8, NDRAFT = BLOCK - 1;
constexpr int VOCAB = 248320;   // the target's lm_head rows (= the selector codebooks' rows)

/// \brief the drafter's shapes (load() reads them off the package's tensors and config.json); the defaults are the 4B's
struct shape {
    int D = 2560;      //!< hidden size (= the target's)
    int NTAP = 5;      //!< target taps (fc: [D][NTAP D])
    int NL = 5;        //!< layers
    int H = 16, KVH = 4, HD = 256, FF = 9216;
    float theta = 10000.0f;   //!< rope
    int QD() const { return H * HD; }
    int KVD() const { return KVH * HD; }
    int KV_ROW() const { return NL * 2 * KVD(); }   //!< a position's k / v projections of all layers: [layer][k, v][KVD]
    int KP() const { return 4 * D / 16; }           //!< a convolution's kernel projection rows: [conv 2][tap 2][D / 16 groups]
};

/// \brief a block of rows of a package matrix: uint8 [N][K/8][9] (bfp16ebs8) or, q4k, the FLM q4_k blocks
///        [N/32][K/256][4736] (N a multiple of 32)
struct mm_part {
    const uint8_t* data;
    int N;
    bool q4k = false;
};

/// \brief the matrix products of the drafter on another device: Y[t][0 .. N) = W X[t] for the rows of the parts one
///        after the other, T <= 8 token rows (npu_matmul, dflash2_matmul.hpp)
class matmul_backend {
public:
    virtual ~matmul_backend() = default;
    virtual int add(const std::vector<mm_part>& parts, int K) = 0;   //!< before commit(); returns the matrix id
    virtual void commit() = 0;
    virtual void run(int id, const float* X, int T, float* Y, int ldy) = 0;

    /// \brief the attention over the context ring (2048 slots, non-causal, bfp16 K and V^T caches on the device). Optional:
    ///        attn_init(layers, head dim) before commit() asks for it (q width 4096, kv width 1024); has_attention() says
    ///        whether it will be there
    virtual void attn_init(int layers, int hd) { (void)layers; (void)hd; }
    virtual bool has_attention() const { return false; }
    /// \brief position pos's K / V rows [KVD] (after k_norm and rope) of a layer into the ring slot pos % 2048; attn_flush()
    ///        sends what changed
    virtual void attn_store(int layer, int pos, const float* k, const float* v) { (void)layer; (void)pos; (void)k; (void)v; }
    virtual void attn_flush() {}
    /// \brief the ring is empty again: forget every slot's V row, so that the next stores encode their groups of 8 slots
    ///        exactly as in a fresh ring (V^T shares an exponent over 8 slots; stale slots would change it)
    virtual void attn_reset() {}
    /// \brief the context part of the attention of T <= 8 query rows Q[T][QD] (roped, times qscale): the keys at distance
    ///        1 .. L_t = min(a - base, 2047 - t) before position a. m[t][H]: the max score (log2 domain), l: the sum of 2^(s - m),
    ///        O[t][QD]: the sum of 2^(s - m) v, unnormalised; l = 0 when no key is visible
    virtual void attn_ctx(int layer, const float* Q, int T, float qscale, int a, int base, float* m, float* l, float* O) {
        (void)layer; (void)Q; (void)T; (void)qscale; (void)a; (void)base; (void)m; (void)l; (void)O;
    }
};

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
    /// \brief the loaded drafter's shapes
    const shape& dims() const;
    /// \brief the matrix products (all of the layers' projections, the MLPs, fc) on `mm` from now on (after load();
    ///        the backend outlives the drafter's use of it); nullptr: the host. extend() takes longer chunks than 8 rows
    ///        on the host
    void set_backend(matmul_backend* mm);
    /// \brief the drafter-only pruned lm_head: draft() scores only the vocabulary ids `ids` (sorted, unique, a multiple of
    ///        32 of them), row(id, dst[D]) giving their rows of the target's tied embedding (kept as bfp16ebs8; on the
    ///        backend when there is one); draft() does not call its lm callback then. Before set_backend(). Empty: the
    ///        full head. q4k: re-quantized to FLM q4_k instead (half the bytes streamed per draft)
    void set_vocab(const std::vector<int>& ids, const std::function<void(int id, float* dst)>& row, bool q4k = false);
    /// \brief the context is empty again
    void reset();
    /// \brief the context is empty again and the next draft() is at position `pos` (the target ran the tokens before it
    ///        without taps): draft() then attends to the block only, extend() goes on from `pos`
    void restart(int pos);
    /// \brief positions whose K/V are known: [0, context_length())
    int context_length() const;
    /// \brief the taps of positions [pos0, pos0 + n) ([n][NTAP][D] fp32, the target's; dims()) into the context K/V.
    ///        pos0 <= context_length(): rows from it on are recomputed (a rollback); a pos0 beyond it drops the older
    ///        context (the taps kept by the target are a window)
    void extend(int pos0, int n, const float* taps);
    /// \brief the Q4_K blocks of fc ([D][NTAP D]) and of the layers' k / v projections ([KVD][D] each, l0 k, l0 v, l1 k
    ///        ..., KV_ROW() rows together) for a prime on another matmul; false when one of them is not Q4_K
    bool prime_weights(const uint8_t** fc, std::vector<const uint8_t*>* kv) const;
    /// \brief x[n][D] = rms(x) hidden_norm: fc's output into the k / v projections' input
    void hidden_norm(float* x, int n) const;
    /// \brief hidden_norm weights [D] (fp32; eps = 1e-6)
    const float* hidden_norm_weights() const;
    /// \brief extend() with fc, the hidden norm and the k / v projections done elsewhere: row(t) is position pos0 + t's
    ///        k / v projections, bf16 [KV_ROW()] (before k_norm and rope)
    void extend_kv(int pos0, int n, const std::function<const uint16_t*(int t)>& row);
    /// \brief DIAG: the context K (v = false) or V row [KVD] of a layer at a position in [base, context_length())
    const float* ctx_row(int layer, int pos, bool v) const;
    /// \brief draft the 7 tokens after `anchor` (token id; the first token of the block, at position `pos`, which is
    ///        context_length()). anchor_emb / mask_emb: the block's input rows (the target's token embeddings), [D] each.
    ///        Greedy: out[j] is the selector's pick (a DFlash drafter: the head's argmax) for the token after block
    ///        position j (j = 0 .. 6)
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

}  // namespace qwen35_dflash2
