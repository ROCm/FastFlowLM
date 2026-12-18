// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file q4m_vgemm.hpp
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
/// Calls are serialized on the NPU lock. Lanes (lane_scope) let threads that own different rows run products at once:
/// each lane has its own X and Y buffers and takes the lock only to start a call, so one lane packs and unpacks on the host
/// while the NPU runs the other's call.
#pragma once
#include <immintrin.h>

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"

class q4m_vgemm {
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
        keep,     ///< no C: the rows stay as they are for kept() (a weight without exact_a; the only output of its run)
        add_later,   ///< C += y, by the caller: the rows stay pending (see pending()); the only output of its run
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
    explicit q4m_vgemm(npu_app_manager* mgr, std::mutex* npu_lock = nullptr);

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

    /// C of every out = A [M][K] times its weight; the weights must share K, perm and exact_a. late (rows >= 0): A's rows
    /// late[0] and late[1] are read last, after before_late() returns (the rest of A is packed before them). late_from
    /// (a multiple of 16, one call's rows): rows [late_from, M) are late too; the rows before it, and the output's flush,
    /// go to the device before before_late()
    void run(const rows_fn& A, int M, std::initializer_list<out_t> outs, std::array<int, 2> late = {-1, -1},
             const std::function<void()>& before_late = nullptr, int late_from = -1);
    /// A as rows of lda floats
    void run(const float* A, int lda, int M, std::initializer_list<out_t> outs) {
        run([A, lda](int r, float*) { return A + (size_t)r * lda; }, M, outs);
    }
    /// C [M][ldc] += w2(silu(gate) * up): the FFN in one go. ffn0 and ffn1 (-1: none) are the add_swiglu weights of consecutive
    /// hidden columns (a multiple of 128 each), w2 an add_weight that reads them in order (no perm, no exact_a). The cores apply
    /// SwiGLU and write w2's packed A themselves (kernel act 2) when the gate+up weights have no exact_a, their hidden
    /// columns are multiples of 512 and w2 is not exact; otherwise, or with Q4MV_HOST_GLU=1, the host unpacks y into it.
    /// later: w2's add is left pending, as epi::add_later
    void run_ffn(const rows_fn& A, int M, int ffn0, int ffn1, int w2, float* C, int ldc, bool later = false);
    /// C [M][ldc] += w2(act(w1 A)): the MLP in one go, as run_ffn. w1 an add_weight of N a multiple of 128, w2 one of K
    /// w1's N (no perm, no exact_a); act one of relu, gelu_tanh, gelu_erf, silu, store (none).
    void run_mlp(const rows_fn& A, int M, int w1, epi act, int w2, float* C, int ldc);
    /// the same with w2 split along K: w2[i] reads the hidden columns after w2[i - 1]'s (the same N; the bias on one only).
    /// Parts of K <= 3072 keep their weights resident (read once per call) where the whole w2 would stream them per round;
    /// each part's product is added to C on its own
    void run_mlp(const rows_fn& A, int M, int w1, epi act, const std::vector<int>& w2, float* C, int ldc);
    /// epi::keep's rows (N bf16 values each, row r at y + r * ld): the lane's Y buffer, or a copy when the product took
    /// more than one call. Valid until the lane's next product.
    struct kept_t {
        const uint16_t* y;
        size_t ld;
    };
    kept_t kept() const { return io_[lane_].kept; }
    /// epi::add_later's rows, when its product took one call (y null otherwise: the run added them itself). The caller
    /// adds each row once with add_pending, before the lane's next product is called: from that product's A (its pack),
    /// for instance, which also saves a pass over C. The lane's next product clears it once packed. The address is the
    /// lane's for good: rows_fn threads read it.
    struct pending_t {
        const uint16_t* y = nullptr;
        size_t ld = 0, lo = 0, elems = 0;   // row pitch, offset of the rest of A's product (exact_a), elements held
        int weight = -1;
    };
    const pending_t* pending() const { return &io_[lane_].pending; }
    /// forget the lane's pending rows (added already, or never to be)
    void drop_pending() { io_[lane_].pending = {}; }
    /// C row += product row r (of the pending run): what epi::add would have stored
    void add_pending(const pending_t* p, int r, float* c) const;
    struct conv_t {
        const uint8_t* bx = nullptr;   // b * x: bfp16 in the x layout of kc chunks (bx_row)
        uint32_t kc = 0;
        const uint16_t* c = nullptr;   // row r at c + r * ldc
        size_t ldc = 0;
    };
    /// A gated conv's in_proj in one run: bu an add_swiglu weight of its b (as the gate) and x (as the up) rows, c an
    /// add_weight of its c rows; the same K and perm, no exact_a, as many columns each, a multiple of 512. The cores write
    /// b * x in bfp16 (kernel act 3) and c in bf16; conv() reads them until the lane's next product. early (one call's
    /// rows only): runs right after the NPU, with the b x of rows early_rows (of [0, M)) synced and c not yet (null)
    void run_conv(const rows_fn& A, int M, int bu, int c, const std::function<void(const conv_t&)>& early = nullptr,
                  std::array<int, 2> early_rows = {-1, -1});
    conv_t conv() const { return io_[lane_].conv; }
    /// row r of v.bx: v.kc * 128 floats
    static void bx_row(const conv_t& v, int r, float* out);
    /// run_conv takes the shape (Q4MV_CONV_PAIR=0: no, the weights stay one)
    bool conv_pair() const { return conv_pair_; }
    /// SwiGLU on the cores in run_ffn (then one add_swiglu weight may hold more than 4096 hidden columns)
    bool npu_glu() const { return npu_glu_; }
    void run_mlp(const float* A, int lda, int M, int w1, epi act, int w2, float* C, int ldc) {
        run_mlp([A, lda](int r, float*) { return A + (size_t)r * lda; }, M, w1, act, w2, C, ldc);
    }

    /// the lanes besides the default one (lane 0: the lock held for a whole product, as for a caller with no scope)
    static constexpr int LANES = 4;
    /// this thread's products run on lane `lane` (1..LANES) for the scope's life
    struct lane_scope {
        int prev;
        explicit lane_scope(int lane) : prev(lane_) { lane_ = lane; }
        ~lane_scope() { lane_ = prev; }
    };

private:
    static inline thread_local int lane_ = 0;
    /// a lane's buffers
    struct io_t {
        buffer<u8> x;     // A in bfp16, then its rest (exact_a)
        buffer<u8> x2;    // run_ffn: w2's A (on a lane the host only writes it, on its path, and flushes what it wrote)
        buffer<u8> bx;    // run_conv: b x (the host reads it: flushed before every call)
        buffer<u16> y;
        // a lane: each product writes the other Y (the last one's rows stay readable for its A), and the bytes the host
        // read of the idle one leave its cache while the NPU runs the product's last call
        buffer<u16> y2;
        size_t y_hot = 0, y2_hot = 0;   // [0, hot) bytes the host may hold in its cache (0: none since the last flush)
        bool y2_free = false;           // the next call flushes y2's hot bytes once started
        std::vector<float> tmp;   // 2 x 16 rows of A per thread (the row, and the row in perm order)
        kept_t kept{nullptr, 0};
        std::vector<uint16_t> kept_rows;   // epi::keep over more than one call
        pending_t pending;
        std::vector<uint16_t> pending_rows;   // the pending rows, when y had to grow under them
        conv_t conv;
        std::vector<uint8_t> conv_bx;     // run_conv over more than one call: copies
        std::vector<uint16_t> conv_c;
        buffer<u8> ht;    // run_fused transposed: the hidden as w2's w (only the NPU writes it; its biases stay zero)
        uint32_t ht_nb = 0;   // the N blocks of ht's layout (another layout puts hidden where its biases are: zeroed again)
        buffer<u8> at;    // run transposed: A as the w (its biases stay zero)
        uint32_t at_nb = 0, at_kc = 0;   // at's layout
    };
    struct weight_t {
        buffer<u8> w;
        int N = 0, K = 0, n_pad = 0, k_pad = 0;
        bool exact_a = false, swiglu = false;
        int dup = 0;   // add_exact_weight: chunks [dup, 2 dup) of A repeat chunks [0, dup) (dup = K / 128)
        std::vector<int32_t> perm;   // empty: in order
        std::vector<float> bias;     // bf16 values, what the cores add (the rest of A gets it too)
        buffer<u8> xt;               // run_fused transposed: W as the x of a product (its rows in whole rounds), made once
    };
    /// w.xt from w.w: a 16-column sub-block of a W chunk is a 16-row x block, byte for byte
    void make_xt(weight_t& w);
    /// the add_* functions: W bf16 rows, or (encoded) bfp16 rows
    int add(const void* W, bool encoded, int N, int K, const float* bias, const int32_t* perm, bool exact_a);
    int add_exact(const void* W, bool encoded, int N, int K, const float* bias, bool exact_a);
    int add_glu(const void* W1, const void* W3, bool encoded, int n0, int n1, int K, const int32_t* perm, bool exact_a);
    // rounds, kc, nb, act, ldx, y_elems, x_words, xp, w_words
    using shape_t = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, size_t, size_t, uint32_t, size_t>;
    /// act 2 (SwiGLU into the next product's x) / 4 (GELU into it): ldx its 16-row block pitch in words, y_elems 2 x its first
    /// chunk's word offset; x_words: x's first 16-row block; xp: x's 16-row block pitch in words (0: kc chunks)
    npu_app& app_for(const shape_t& s);
    /// one call of app_for(shape) on bufs: lane 0 runs it under the lock its caller holds; a lane takes the lock to start it
    /// and waits without it
    template <class... B>
    void call(const shape_t& s, B&... bufs);
    /// gen_chain's app: product s1 (act 2) then w2's product s2 on the hidden it made, in one run; gen_pair's when s1 is act 3
    npu_app& chain_for(const shape_t& s1, const shape_t& s2);
    /// chain_for(s1, s2) on bufs (see gen_chain), started and waited as call does
    template <class... B>
    void call_chain(const shape_t& s1, const shape_t& s2, B&... bufs);
    void grow(io_t& io, size_t x_bytes, size_t y_elems, int k);
    /// a lane product's start: the other Y becomes io.y (Q4MV_Y2=0: one Y)
    void swap_y(io_t& io);
    /// io.y's first `bytes` out of the host cache before a call writes them (skipped when the host read none since a flush)
    void out_y(io_t& io, size_t bytes);
    /// io.y's first `bytes` from the device, for the host to read
    void from_y(io_t& io, size_t bytes);
    /// io.y2 out of the host cache during the next call: A read the last of it (a product's last chunk is packed)
    void free_y2(io_t& io) { io.y2_free = lane_ && io.y2_hot; }
    /// a lane call's start: the freed buffers out of the host cache
    void flush_idle(io_t& io);
    /// io.x2's first `bytes` out of the host cache before a call writes them (not on a lane: see io_t::x2)
    void out_x2(io_t& io, size_t bytes);
    void unpack(const io_t& io, const weight_t& w, const out_t& o, int m0, int rows, size_t lo_elems);
    static __m512 y_at(const weight_t& w, const uint16_t* yh, const uint16_t* yl, int n);
    /// w2's A split along K (run_mlp with w2 parts): part i's chunks [kc[i], kc[i + 1]) as an x of their own at byte off[i]
    struct x_parts {
        int n = 1;
        int kc[5] = {};
        size_t off[4] = {};
    };
    /// act (SwiGLU for an add_swiglu weight) of io.y (weight w, `rows` rows) -> x (bfp16, KC chunks per 16-row block) at
    /// chunks [kc0, kc0 + w.N / 128); xp (n > 1): the chunks go to the parts' x instead
    void pack_hidden(const io_t& io, uint8_t* x, const weight_t& w, epi act, int rows, size_t lo_elems, int KC, int kc0,
                     const x_parts* xp = nullptr);
    /// run_ffn and run_mlp (mu_ held on lane 0): hidden = act(g[i] A) for each g, consecutive, into w2's A; then C += w2 hidden
    /// (w2 the parts d along K: one unless run_mlp's split). later >= 0 (d's id): its add is left pending, as epi::add_later
    void run_fused(const rows_fn& A, int M, const std::vector<weight_t*>& g, epi act, const std::vector<weight_t*>& d, float* C,
                   int ldc, int later);

    npu_app_manager* mgr_;
    std::vector<std::unique_ptr<weight_t>> weights_;   // never moved: a copied XRT buffer does not own its BO
    std::map<shape_t, std::unique_ptr<npu_app>> apps_;
    std::map<std::pair<shape_t, shape_t>, std::unique_ptr<npu_app>> chains_;
    npu_app io_app_;   // owns no sequence: creates the X and Y buffers
    io_t io_[LANES + 1];
    bool npu_glu_ = true;   // run_ffn: SwiGLU on the cores (Q4MV_HOST_GLU=1: on the host)
    bool chain_ = true;     // ... and w2's product in the same run, when it is one call (Q4MV_CHAIN=0: a run each)
    bool conv_pair_ = true;
    std::mutex own_mu_;
    std::mutex& mu_;
};
