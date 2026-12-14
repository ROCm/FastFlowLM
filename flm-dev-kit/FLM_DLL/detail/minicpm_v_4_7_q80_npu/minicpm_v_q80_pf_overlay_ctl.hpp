// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file minicpm_v_q80_pf_overlay_ctl.hpp
/// \brief FLM_MINICPM_V_PREFILL_V2 >= 6: which op prefill_overlay.xclbin is set up for, the switch to the matmul setup,
///        and the run-again-on-failure rule. Owned by the prefill context, shared by the bfp16 matmul runs and the
///        attention. See FLM_Xclbin/MiniCPM_V_Q80/prefill_overlay/README.md.
#ifndef __MINICPM_V_Q80_PF_OVERLAY_CTL_HPP__
#define __MINICPM_V_Q80_PF_OVERLAY_CTL_HPP__

#include "minicpm_v_q80_pf_overlay.hpp"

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

class prefill_overlay_ctl {
public:
    static constexpr int OP_NONE = mcv_q80_pf_overlay::OP_NONE;
    static constexpr int OP_MM = mcv_q80_pf_overlay::OP_MM;
    static constexpr int OP_ATTN = mcv_q80_pf_overlay::OP_ATTN;

    explicit prefill_overlay_ctl(npu_app_manager* mgr) : mgr_(mgr) {
        if (!mgr_) throw std::runtime_error("prefill_overlay_ctl: null overlay app manager");
        dummy_ = mgr_->create_bo_buffer<bf16>(64);
    }

    ~prefill_overlay_ctl() {
        header_print_r("INFO", "minicpm_v: prefill overlay: " << switches_.load() << " full switches to the matmul setup, "
                                 << attn_runs_.load() << " attention runs, " << retries_.load() << " failed runs redone");
    }

    /// The array must be in the matmul setup before a matmul run or an attention run: switch now if it is not. A switch
    /// that does not complete is tried again after a pause (the driver may still be restarting the context).
    void ensure_mm() {
        std::lock_guard<std::mutex> g(mu_);
        if (current_ == OP_MM) return;
        if (!built_) {
            to_mm_ = mgr_->create_app();
            to_mm_.seq()->clear_cmds();
            mcv_q80_pf_overlay::gen_switch(*to_mm_.seq(), OP_MM, OP_NONE);
            built_ = true;
        }
        current_ = OP_NONE;
        static constexpr int PAUSE_MS[] = {0, 100, 1000};
        ert_cmd_state st = ERT_CMD_STATE_ERROR;
        for (int pause_ms : PAUSE_MS) {
            std::this_thread::sleep_for(std::chrono::milliseconds(pause_ms));
            try {
                st = to_mm_.run_for_state(dummy_);
            } catch (const std::exception& e) {
                header_print_r("WARNING", "minicpm_v: prefill overlay switch to the matmul setup threw: " << e.what());
                st = ERT_CMD_STATE_ERROR;
            }
            if (st == ERT_CMD_STATE_COMPLETED) break;
            header_print_r("WARNING", "minicpm_v: prefill overlay switch to the matmul setup ended with state " << (int)st);
        }
        if (st != ERT_CMD_STATE_COMPLETED)
            throw std::runtime_error("prefill overlay: switch to the matmul setup ended with state " + std::to_string((int)st));
        current_ = OP_MM;
        switches_++;
    }

    void set(int op) {
        std::lock_guard<std::mutex> g(mu_);
        current_ = op;
    }
    /// Another xclbin ran, a prefill starts, or a run failed: the host-written setup may be gone, so the next run
    /// switches fully.
    void invalidate() { set(OP_NONE); }
    void count_attention() { attn_runs_++; }

    /// A run that did not complete: the driver ended it and reset the array, so the setup is gone. Forget it and run
    /// `again` (the same work, after a full switch to the matmul setup). Right after a timeout the driver may still be
    /// restarting the context and the next run fails at once, so a fast failure is tried again after a pause; a second
    /// timeout is not. Returns the last state; the caller throws on failure.
    template <typename Again>
    ert_cmd_state recover(const std::string& what, ert_cmd_state st, Again again) {
        invalidate();
        retries_++;
        static constexpr int PAUSE_MS[] = {0, 100, 1000};
        for (int pause_ms : PAUSE_MS) {
            if (st == ERT_CMD_STATE_TIMEOUT && pause_ms > 0) break;
            header_print_r("WARNING", "minicpm_v: prefill overlay run " << what << " ended with state " << (int)st
                                       << ", running it again from a full switch after " << pause_ms << " ms");
            std::this_thread::sleep_for(std::chrono::milliseconds(pause_ms));
            try {
                ensure_mm();
                st = again();
            } catch (const std::exception& e) {
                header_print_r("WARNING", "minicpm_v: prefill overlay run " << what << " again threw: " << e.what());
                st = ERT_CMD_STATE_ERROR;
            }
            if (st == ERT_CMD_STATE_COMPLETED) return st;
            invalidate();
        }
        return st;
    }

private:
    npu_app_manager*  mgr_ = nullptr;
    std::mutex        mu_;
    int               current_ = OP_NONE;
    npu_app           to_mm_;
    bool              built_ = false;
    buffer<bf16>      dummy_;
    std::atomic<long> switches_{0};
    std::atomic<long> attn_runs_{0};
    std::atomic<long> retries_{0};
};

}  // namespace mcv_q80_npu

#endif  // __MINICPM_V_Q80_PF_OVERLAY_CTL_HPP__
