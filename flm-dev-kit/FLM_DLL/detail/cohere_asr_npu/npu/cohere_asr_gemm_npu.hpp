// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_gemm_npu.hpp
/// \brief The audio encoder's matrix products on the NPU: audio_gemm.xclbin (FLM_Xclbin/bfp16_gemm), or gemm_bf16.xclbin
///        (FLM_Xclbin/cohere_asr/gemm_bf16) when constructed with bf16_x.
///
/// gemm_bf16: A goes to the X BO as bf16 rows and the cores convert it to bfp16 (no packing on the host); exact_a runs on
/// the cores (the rest of A multiplied into the same accumulators: no extra rows, no combining here); y comes back dense.
/// The weights are packed as for audio_gemm. The rest of this comment is about audio_gemm.
///
/// Weights are packed to bfp16 once, at load, one BO each (K padded to 128, or 512 when the weights stream; N padded
/// to 1024). A product packs A into the X BO, runs as many calls as its rows need (a call takes at most 31 rounds of
/// 256 rows, and 256 / KC rounds when the weights stream) and unpacks the bf16 result. The bias is added on the cores;
/// the erf GELU runs on the host while unpacking (the cores' tanh form costs too much accuracy). K is not cut into
/// parts added on the host: the conv stack's partial sums over kernel positions nearly cancel on quiet input, and
/// rounding each to bf16 costs accuracy there.
///
/// bfp16 keeps about 7 bits of an activation, less for values well below the largest of their block of 8. For a product
/// added with exact_a, the rest of A (scaled up) is packed as more rows of the same call and the host adds the two
/// results: A then keeps its bf16 precision. For a weight added with exact_w, the rest of W (scaled up) is packed as N
/// more output columns, so the same call also returns A times the rest; where N is at most 512 those columns are padding
/// anyway (conv2 and conv3). Both keep the encoder as close to its bf16 reference as the host path; without them the
/// conv stack drifts on quiet input, where its output is a small signal over the bias.
/// Calls are serialized: the engine encodes in the foreground and in the background.
#pragma once
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "cohere_asr_gemm.hpp"

class cohere_asr_gemm_npu : public cohere_asr_gemm {
public:
    /// \param mgr the app manager of audio_gemm.xclbin
    /// \param npu_lock held during each call: the engine's lock of the NPU (nullptr: a lock of its own)
    /// \param bf16_x mgr holds gemm_bf16.xclbin (bf16 x, exact_a on the cores), not audio_gemm.xclbin
    explicit cohere_asr_gemm_npu(npu_app_manager* mgr, std::mutex* npu_lock = nullptr, bool bf16_x = false);
    int add_weight(const float* W, int N, int K, const float* bias, bool exact_a, bool exact_w) override;
    void run(int weight, const rows_fn& A, int M, float* C, bool gelu) override;
    /// gemm_bf16 as an app of a launchlib package (cohere_enc.xclbin, cohere_asr_chain): each call then runs as one window,
    /// the runlist [window(), the call] (window: the switch that loads the gemm app, cold_gemm), under the array lock
    void set_window(std::function<flm_rt::run()> window) { window_ = std::move(window); }
    /// the packed weights of add_weight's id (the encoder chain's products read them)
    buffer<u8>& weight_buffer(int id) { return weights_.at(id)->w; }

private:
    struct weight_t {
        buffer<u8> w;   // [W; rest of W] when split_w
        int N = 0, K = 0, n_pad = 0, k_pad = 0;
        bool split = false, split_w = false;
        std::vector<float> bias;   // bf16 values, what the cores add
    };
    using shape_t = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, bool>;   // rounds, kc, nb (gemm_bf16: n, exact_a)
    npu_app& app_for(uint32_t rounds, uint32_t kc, uint32_t nb, uint32_t n = 0, bool exact_a = false);
    void run_bf16(weight_t& w, const rows_fn& A, int M, float* C, bool gelu);
    void grow(size_t x_bytes, size_t y_elems, int k);
    /// packs rows [r0, r0 + rows) of A into hi (and their rest into lo when lo is given), KC chunks of 128 k
    using pack_fn = std::function<void(uint8_t* hi, uint8_t* lo, int r0, int rows, int KC)>;
    void run_packed(weight_t& w, int M, float* C, bool gelu, const pack_fn& pack);

    npu_app_manager* mgr_;
    bool bf16_x_;
    std::vector<std::unique_ptr<weight_t>> weights_;   // never moved: a copied XRT buffer does not own its BO
    std::map<shape_t, std::unique_ptr<npu_app>> apps_;
    npu_app io_app_;   // owns no sequence: creates the X and Y buffers
    buffer<u8> x_;    // A rounded to bfp16, then its rest (split weights)
    buffer<u16> y_;
    std::vector<float> tmp_;   // 16 rows of A per thread
    std::mutex own_mu_;
    std::mutex& mu_;
    std::function<flm_rt::run()> window_;
};
