// SPDX-License-Identifier: MIT
// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __BERT_FUSED_AIE_KERNEL_UTILS_H__
#define __BERT_FUSED_AIE_KERNEL_UTILS_H__

#include <aie_api/aie.hpp>

#if defined(__chess__)
#define AIE_LOOP_MIN_ITERATION_COUNT(x) [[chess::min_loop_count(x)]]
#define AIE_LOOP_NO_UNROLL [[chess::no_unroll]]
#define AIE_LOCK_LOOP_CTR int
#else
#ifndef __STRINGIFY
#define __STRINGIFY(a) #a
#endif
#define AIE_LOOP_MIN_ITERATION_COUNT(x) \
    _Pragma(__STRINGIFY(clang loop min_iteration_count(x)))
#define AIE_LOOP_NO_UNROLL _Pragma("clang loop unroll(disable)")
#define AIE_LOCK_LOOP_CTR volatile int
#endif

static inline void bf_lock_acquire(int lock_id, int count = 1) {
    ::acquire_greater_equal(lock_id + 48, count);
}

static inline void bf_lock_release(int lock_id, int count = 1) {
    ::release(lock_id + 48, count);
}

#endif // __BERT_FUSED_AIE_KERNEL_UTILS_H__
