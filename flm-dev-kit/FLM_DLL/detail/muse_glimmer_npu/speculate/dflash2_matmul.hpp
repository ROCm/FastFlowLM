// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file dflash2_matmul.hpp
/// \brief the drafter's matrix products on the NPU: bfp16ebs8 (OP_GEMMB) or Q4_K (OP_PROJ8, dequant shared by the 8
///        rows) weights x up to 8 token rows of the verify overlay, the native 8x8x8 mmul with the weights streamed once,
///        see FLM_Xclbin/Qwen3_5/dflash2_layer
#pragma once
#include <array>   // before npu_utils.hpp, which uses std::array
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "dflash2_draft.hpp"
#include "npu_utils/npu_utils.hpp"

namespace muse_dflash2 {

class npu_matmul : public matmul_backend {
public:
    using part = mm_part;
    npu_matmul(npu_xclbin_manager* npu, const std::string& xclbin);
    /// \brief a guest of another kernel's hw_context (aie2p-launchlib): the runs go to that context, and the caller
    ///        switches the array to the drafter overlay before them (<x>_then_draft) and away after
    explicit npu_matmul(npu_app_manager* guest);
    ~npu_matmul();
    /// \brief a matrix of the parts' rows one after the other (all K columns); returns its id. Before commit()
    int add(const std::vector<part>& parts, int K) override;
    /// \brief lay the weights out for the cores and upload them; after the last add()
    void commit() override;
    /// \brief Y[t][0 .. N) = W X[t] (X [T][K] fp32, T <= 8), one run. Y rows are ldy apart
    void run(int id, const float* X, int T, float* Y, int ldy) override;
    void attn_init(int layers, int hd) override;
    bool has_attention() const override;
    void attn_store(int layer, int pos, const float* k, const float* v) override;
    void attn_flush() override;
    void attn_reset() override;
    void attn_ctx(int layer, const float* Q, int T, float qscale, int a, int base, float* m, float* l, float* O) override;
    /// \brief per matrix (add() order): runs, device seconds, host prep seconds, bytes of weights streamed
    struct matrix_stats { long long runs = 0; double dev = 0, prep = 0, bytes = 0; int N = 0, K = 0; double sync = 0; };   // sync: of dev, the output read-back
    matrix_stats stats(int id) const;
    void reset_stats();   //!< all counters (per matrix, totals, attention) to zero
    void count_stats(bool on);   //!< off: runs leave the counters alone (untimed warm-up runs)
    int matrices() const;
    double seconds_attn() const;   //!< attn_ctx(): wall seconds
    long long attn_runs() const;
    double attn_run_bytes() const;   //!< bytes streamed per attn_ctx() run (mean since the last reset_stats)
    /// \brief runs, wall seconds in them (all of run()), and the bytes of weights streamed
    double seconds() const;
    double seconds_prep() const;   //!< x conversion + sync
    double seconds_seq() const;    //!< sequence building
    double seconds_dev() const;    //!< run on the NPU incl. wait and the sync of y
    long long runs() const;
    double weight_bytes() const;
    size_t device_bytes() const;   //!< the weights BO (all matrices) plus the attention caches, bytes

private:
    void run_q4k(int id, const float* X, int T, float* Y, int ldy);
    struct impl;
    std::unique_ptr<impl> p_;
};

}  // namespace muse_dflash2
