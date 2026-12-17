// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file parakeet_tdt_npu_stuck.hpp
/// \brief The error of an array command that is still not done 2 s after its abort, how its parked run is freed, and the
///        test knob that fakes one.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>

#include "npu_utils/runtime_wait.hpp"

/// thrown instead of a retry: the command may still run in its hardware context, so nothing more goes to the array
struct parakeet_tdt_npu_stuck : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// frees a parked run only if its command is done; a run still busy is kept for the process's life, because
/// xrt::run aborts the process when it is freed while its command still runs
template <class Run>
void parakeet_tdt_drop_parked_run(std::unique_ptr<Run>& r, const char* part) {
    if (!r) return;
    using S = flm::npu::ErtCmdState;
    const S st = flm::npu::to_ert_cmd_state(r->state());
    const bool busy = st == S::New || st == S::Queued || st == S::Running || st == S::Submitted;
    if (!busy) {
        r.reset();
        return;
    }
    std::fprintf(stderr, "parakeet_tdt: the stuck %s run is still in state %d; it is kept, not freed\n", part, (int)st);
    (void)r.release();
}

namespace parakeet_tdt_test {

/// PARAKEET_NPU_TEST_STUCK=enc:N or dec:N (test only, unset by default): the encoder's array run N or the decoder's
/// launch N (counted from 0 since load) is aborted at once and then looks as if it never ends; -1: none
inline long stuck_at(const char* part) {
    const char* e = std::getenv("PARAKEET_NPU_TEST_STUCK");
    if (!e) return -1;
    const std::string v(e), prefix = std::string(part) + ":";
    if (v.rfind(prefix, 0) != 0) return -1;
    return std::atol(v.c_str() + prefix.size());
}

}  // namespace parakeet_tdt_test
