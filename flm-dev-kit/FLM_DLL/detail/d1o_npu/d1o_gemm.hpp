// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1o_gemm.hpp
/// \brief The d1-omni-600M matrix products on the NPU (gemm.xclbin, built from FLM_Xclbin/bfp16_gemm).
///
/// Weights come as bf16 ([N][K], the safetensors layout), or already encoded (the add_*_bfp16 functions), and are packed
/// to bfp16 once, at load, one BO each (K padded to
/// 128, or 512 when the weights stream; N padded to 1024). A product packs A into the X BO once, then runs every weight
/// that reads the same A (the FFN's two gate+up weights) as many calls as its rows need: a call takes at most 31 rounds
/// of 256 rows, 256 / KC rounds when the weights stream. The cores add the bias and return bf16; the host finishes each
/// output while unpacking it (store, add to the residual, ReLU, GELU, or SwiGLU).
///
/// bfp16 keeps about 7 bits of an activation (fewer for values well below the largest of their block of 8). Two ways to
/// keep more, both chosen per weight at load:
///  - perm: an order of the K channels (calibrated offline: by mean square) applied to both A and W. The product is the
///    same, but each block of 8 then holds channels of similar size, so few of them lose bits to a large neighbour.
///  - exact_a: the rest of A (bf16(A) - its bfp16 value, scaled up) is packed as more rows of the same call and the host
///    adds the two results, so A keeps its bf16 precision for twice the rows.
/// The weights lose bits the same way (a small weight next to a large one of its block of 8). add_exact_weight keeps them:
/// the weight's rest (W - its bfp16 value) is a second bfp16 weight along K, and A is packed twice along K (the second copy
/// a byte copy of the first), so the cores sum both products in fp32 for twice the K.
/// Calls are serialized on the NPU lock.
#pragma once
#include <immintrin.h>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"

class d1o_gemm {
public:
    /// row r of A (K floats): a pointer into the caller's data, or tmp (K floats) filled by the function
    using rows_fn = std::function<const float*(int r, float* tmp)>;
    enum class epi {
        store,    ///< C = y
        add,      ///< C += y (the residual)
        relu,     ///< C = max(y, 0)
        gelu_tanh,   ///< C = GELU(y), the tanh form
        gelu_erf,    ///< C = GELU(y), the exact (erf) form
        silu,        ///< C = y sigmoid(y)
        swiglu,   ///< C = silu(gate) * up, N / 2 columns (an add_swiglu weight)
        raw,      ///< no C: each row's N bf16 values go to out_t::raw as they are (a weight without exact_a)
    };
    /// epi::raw's sink: row r of the product, N bf16 values (called from several threads at once)
    using raw_fn = std::function<void(int r, const uint16_t* y)>;
    struct out_t {
        int weight;
        float* C;
        int ldc;
        epi e = epi::store;
        raw_fn raw = nullptr;
    };

    /// \param mgr the app manager of gemm.xclbin
    /// \param npu_lock held during each product: the engine's lock of the NPU (nullptr: a lock of its own)
    explicit d1o_gemm(npu_app_manager* mgr, std::mutex* npu_lock = nullptr);

    /// \param W bf16 [N][K]; \param bias N floats (nullptr: none); \param perm K channel indices (nullptr: in order)
    /// \return the weight's id
    int add_weight(const uint16_t* W, int N, int K, const float* bias = nullptr, const int32_t* perm = nullptr, bool exact_a = false);
    /// a weight kept to about 16 bits: W fp32 [N][K], K a multiple of 128; no perm. Twice the NPU work and memory of add_weight.
    int add_exact_weight(const float* W, int N, int K, const float* bias = nullptr, bool exact_a = false);
    /// the hidden columns [n0, n1) of a SwiGLU FFN: W1 (gate) and W3 (up), each bf16 [hidden][K]. Each 128-column group
    /// (one core pair's columns) holds 64 gate columns then the same 64 up columns, so the cores can apply SwiGLU.
    int add_swiglu(const uint16_t* W1, const uint16_t* W3, int n0, int n1, int K, const int32_t* perm = nullptr, bool exact_a = false);
    /// The same three with the weights already in bfp16, as package_d1_omni.py --bfp16 stores them: uint8 rows of K / 8
    /// blocks of 9 B (an exact weight's 2K / 8: its bfp16, then its rest's), each row already in perm order. They are
    /// copied as they are; perm still orders A.
    int add_weight_bfp16(const uint8_t* W, int N, int K, const float* bias = nullptr, const int32_t* perm = nullptr, bool exact_a = false);
    int add_exact_weight_bfp16(const uint8_t* W, int N, int K, const float* bias = nullptr, bool exact_a = false);
    int add_swiglu_bfp16(const uint8_t* W1, const uint8_t* W3, int n0, int n1, int K, const int32_t* perm = nullptr, bool exact_a = false);

    /// C of every out = A [M][K] times its weight; the weights must share K, perm and exact_a
    void run(const rows_fn& A, int M, std::initializer_list<out_t> outs);
    /// A as rows of lda floats
    void run(const float* A, int lda, int M, std::initializer_list<out_t> outs) {
        run([A, lda](int r, float*) { return A + (size_t)r * lda; }, M, outs);
    }
    /// C [M][ldc] += w2(silu(gate) * up): the FFN in one go. ffn0 and ffn1 are the add_swiglu weights of consecutive hidden
    /// columns (a multiple of 128 each), w2 an add_weight that reads them in order (no perm, no exact_a). The cores apply
    /// SwiGLU and write w2's packed A themselves (kernel act 2) when the gate+up weights have no exact_a, their hidden
    /// columns are multiples of 512 and w2 is not exact; otherwise, or with D1O_HOST_GLU=1, the host unpacks y into it.
    void run_ffn(const rows_fn& A, int M, int ffn0, int ffn1, int w2, float* C, int ldc);
    /// C [M][ldc] += w2(act(w1 A)): the MLP in one go, as run_ffn. w1 an add_weight of N a multiple of 128, w2 one of K
    /// w1's N (no perm, no exact_a); act one of relu, gelu_tanh, gelu_erf, silu, store (none).
    void run_mlp(const rows_fn& A, int M, int w1, epi act, int w2, float* C, int ldc);
    void run_mlp(const float* A, int lda, int M, int w1, epi act, int w2, float* C, int ldc) {
        run_mlp([A, lda](int r, float*) { return A + (size_t)r * lda; }, M, w1, act, w2, C, ldc);
    }

private:
    struct weight_t {
        buffer<u8> w;
        int N = 0, K = 0, n_pad = 0, k_pad = 0;
        bool exact_a = false, swiglu = false;
        int dup = 0;   // add_exact_weight: chunks [dup, 2 dup) of A repeat chunks [0, dup) (dup = K / 128)
        std::vector<int32_t> perm;   // empty: in order
        std::vector<float> bias;     // bf16 values, what the cores add (the rest of A gets it too)
    };
    /// the add_* functions: W bf16 rows, or (encoded) bfp16 rows
    int add(const void* W, bool encoded, int N, int K, const float* bias, const int32_t* perm, bool exact_a);
    int add_exact(const void* W, bool encoded, int N, int K, const float* bias, bool exact_a);
    int add_glu(const void* W1, const void* W3, bool encoded, int n0, int n1, int K, const int32_t* perm, bool exact_a);
    using shape_t = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, size_t, size_t>;   // + ldx, y_elems, x_words
    /// act 2 (SwiGLU into the next product's x): ldx its 16-row block pitch in words, y_elems 2 x its first chunk's word offset;
    /// x_words: x's first 16-row block
    npu_app& app_for(uint32_t rounds, uint32_t kc, uint32_t nb, uint32_t act = 0, uint32_t ldx = 0, size_t y_elems = 0, size_t x_words = 0);
    void grow(size_t x_bytes, size_t y_elems, int k);
    void unpack(const weight_t& w, const out_t& o, int m0, int rows, size_t lo_elems);
    static __m512 y_at(const weight_t& w, const uint16_t* yh, const uint16_t* yl, int n);
    /// act (SwiGLU for an add_swiglu weight) of y_ (weight w, `rows` rows) -> x (bfp16, KC chunks per 16-row block) at
    /// chunks [kc0, kc0 + w.N / 128)
    void pack_hidden(uint8_t* x, const weight_t& w, epi act, int rows, size_t lo_elems, int KC, int kc0);
    /// run_ffn and run_mlp (mu_ held): hidden = act(g[i] A) for each g, consecutive, into w2's A; then C += w2 hidden
    void run_fused(const rows_fn& A, int M, const std::vector<weight_t*>& g, epi act, weight_t& d, float* C, int ldc);

    npu_app_manager* mgr_;
    std::vector<std::unique_ptr<weight_t>> weights_;   // never moved: a copied XRT buffer does not own its BO
    std::map<shape_t, std::unique_ptr<npu_app>> apps_;
    npu_app io_app_;   // owns no sequence: creates the X and Y buffers
    buffer<u8> x_;     // A in bfp16, then its rest (exact_a)
    buffer<u8> x2_;    // run_ffn: w2's A
    bool npu_glu_ = true;   // run_ffn: SwiGLU on the cores (D1O_HOST_GLU=1: on the host)
    buffer<u16> y_;
    std::vector<float> tmp_;   // 2 x 16 rows of A per thread (the row, and the row in perm order)
    std::mutex own_mu_;
    std::mutex& mu_;
};
