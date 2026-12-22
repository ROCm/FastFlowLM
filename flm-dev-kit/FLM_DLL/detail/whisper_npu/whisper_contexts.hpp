// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#pragma once

#include "npu_utils/npu_utils.hpp"

// The NPU has 16 hardware contexts for every process together, and an engine holds one per
// xclbin. An idle engine can give them back and keep its weights: the buffers belong to the
// device, not to a context. A context lives as long as anything made from it (an app's kernel,
// a run, a runlist), so those are dropped first, by the caller. An app is dropped by putting a
// new one from its manager in its place, which has no kernel yet. Not a default-constructed
// npu_app: that one leaves its context pointer and its preemption flag unset, and assigning
// from it reads them.
#ifndef FLM_USE_HRX
static inline void release_context(npu_app_manager* manager){
    *manager->get_context() = xrt::hw_context();
}
static inline void acquire_context(npu_app_manager* manager){
    if (*manager->get_context()) return;
    *manager->get_context() = xrt::hw_context(*manager->get_device(),
                                              xrt::xclbin(manager->get_xclbin_name()).get_uuid());
}
#endif
