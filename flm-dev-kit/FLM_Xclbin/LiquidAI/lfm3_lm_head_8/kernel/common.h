// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#ifndef COMMON_H
#define COMMON_H

#include <aie_api/aie.hpp>
typedef bfloat16 bf16;

inline void _lock_acquire(int lock_id) {
    acquire_greater_equal(lock_id + 48, 1);
}

inline void _lock_release(int lock_id) {
    release(lock_id + 48, 1);
}

#endif
