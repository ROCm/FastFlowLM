// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file image/npu/vision_overlay_ctl.hpp
/// \brief FLM_MINICPM_V_VISION_V2 >= 3: which op vision_overlay.xclbin is set up for, the switch to the matmul
///        setup, and the run-again-on-failure rule. Owned by the factory, shared by the design-P matmuls and the
///        attention. See FLM_Xclbin/MiniCPM_V_Q80/vision_overlay/README.md.
#ifndef __MINICPM_V_4_7_Q80_NPU_VISION_OVERLAY_CTL_HPP__
#define __MINICPM_V_4_7_Q80_NPU_VISION_OVERLAY_CTL_HPP__

#include "image/npu/vision_overlay.hpp"
#include "image/npu/vision_overlay2.hpp"

#include "npu_utils/npu_utils.hpp"
#include "utils/debug_utils.hpp"
#include "buffer.hpp"
#include "typedef.hpp"

#include <atomic>
#include <chrono>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace mcv_q80_npu {

class vision_overlay_ctl {
public:
    static constexpr int OP_NONE = 0;
    static constexpr int OP_MM = mcv_q80_overlay::OP_MM;
    static constexpr int OP_ATTN = mcv_q80_overlay::OP_ATTN;

    static_assert(mcv_q80_overlay::OP_MM == mcv_q80_overlay2::OP_MM && mcv_q80_overlay::OP_ATTN == mcv_q80_overlay2::OP_ATTN &&
                      mcv_q80_overlay::OP_ATTN48 == mcv_q80_overlay2::OP_ATTN48,
                  "both overlays number their ops alike");

    /// v2 (FLM_MINICPM_V_VISION_V2 >= 9): mgr is vision_overlay2.xclbin (design P2, k_slice 128) and its tables are used
    explicit vision_overlay_ctl(npu_app_manager* mgr, bool v2 = false) : mgr_(mgr), v2_(v2) {
        if (!mgr_) throw std::runtime_error("vision_overlay_ctl: null overlay app manager");
        dummy_ = mgr_->create_bo_buffer<bf16>(64);
    }

    ~vision_overlay_ctl() {
        header_print_r("INFO", "minicpm_v: vision overlay: " << switches_.load() << " switches to the matmul setup, "
                                 << retries_.load() << " failed runs redone");
    }

    npu_app_manager* mgr() const { return mgr_; }
    bool v2() const { return v2_; }

    /// the switch and go words of this overlay's tables
    void gen_switch(npu_sequence& seq, int to, int from) const {
        if (v2_) mcv_q80_overlay2::gen_switch(seq, to, from);
        else mcv_q80_overlay::gen_switch(seq, to, from);
    }
    void gen_go(npu_sequence& seq, int op, uint32_t calls) const {
        if (v2_) mcv_q80_overlay2::gen_go(seq, op, calls);
        else mcv_q80_overlay::gen_go(seq, op, calls);
    }
    /// v2: runs of consecutive register writes in the prefix / suffix become blockwrites (same registers and values)
    void join(npu_sequence& op_seq, npu_sequence* prefix, npu_sequence* suffix) const {
        if (v2_) mcv_q80_overlay2::join(op_seq, prefix, suffix);
        else mcv_q80_overlay::join(op_seq, prefix, suffix);
    }

    /// The array must be in the matmul setup before a matmul run or an attention run that enters: switch now if it is not.
    void ensure_mm() {
        std::lock_guard<std::mutex> g(mu_);
        if (current_ == OP_MM) return;
        const int from = current_;
        npu_app& app = from == OP_ATTN ? to_mm_from_attn_ : to_mm_full_;
        bool& built = from == OP_ATTN ? built_from_attn_ : built_full_;
        if (!built) {
            app = mgr_->create_app();
            app.seq()->clear_cmds();
            gen_switch(*app.seq(), OP_MM, from == OP_ATTN ? OP_ATTN : mcv_q80_overlay::OP_NONE);
            if (v2_) mcv_q80_overlay2::merge_sequence(*app.seq());
            built = true;
        }
        current_ = OP_NONE;
        const ert_cmd_state st = app.run_for_state(dummy_);
        if (st != ERT_CMD_STATE_COMPLETED)
            throw std::runtime_error("vision overlay: switch to the matmul setup ended with state " + std::to_string((int)st));
        current_ = OP_MM;
        switches_++;
    }

    void set(int op) {
        std::lock_guard<std::mutex> g(mu_);
        current_ = op;
    }
    int current() {
        std::lock_guard<std::mutex> g(mu_);
        return current_;
    }
    /// Another xclbin ran, or a run failed: the host-written setup may be gone, so the next run switches fully.
    void invalidate() { set(OP_NONE); }

    /// A run that did not complete: the driver ended it and reset the array, so the setup is gone. Forget it and run
    /// `again` (the same work, from a full switch to the matmul setup, which `again` must expect). Right after a timeout
    /// the driver may still be restarting the context and the next run fails at once, so a fast failure is tried again
    /// after a pause; a second timeout is not. Returns the last state; the caller throws on failure.
    template <typename Again>
    ert_cmd_state recover(const std::string& what, ert_cmd_state st, Again again) {
        invalidate();
        retries_++;
        static constexpr int PAUSE_MS[] = {0, 100, 1000};
        for (int pause_ms : PAUSE_MS) {
            if (st == ERT_CMD_STATE_TIMEOUT && pause_ms > 0) break;
            header_print_r("WARNING", "minicpm_v: vision overlay run " << what << " ended with state " << (int)st
                                       << ", running it again from a full switch after " << pause_ms << " ms");
            std::this_thread::sleep_for(std::chrono::milliseconds(pause_ms));
            try {
                ensure_mm();
                st = again();
            } catch (const std::exception& e) {
                header_print_r("WARNING", "minicpm_v: vision overlay run " << what << " again threw: " << e.what());
                st = ERT_CMD_STATE_ERROR;
            }
            if (st == ERT_CMD_STATE_COMPLETED) return st;
            invalidate();
        }
        return st;
    }

private:
    npu_app_manager*  mgr_ = nullptr;
    bool              v2_ = false;
    std::mutex        mu_;
    int               current_ = OP_NONE;
    npu_app           to_mm_full_, to_mm_from_attn_;
    bool              built_full_ = false, built_from_attn_ = false;
    buffer<bf16>      dummy_;
    std::atomic<long> switches_{0};
    std::atomic<long> retries_{0};
};

}  // namespace mcv_q80_npu

#endif  // __MINICPM_V_4_7_Q80_NPU_VISION_OVERLAY_CTL_HPP__
