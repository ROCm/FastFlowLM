// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#ifndef COMMON_H
#define COMMON_H

#include <aie_api/aie.hpp>
typedef bfloat16 bf16;

// Runtime trip counts: tell Peano's pipeliner the minimum (dh >= 256), so the loops
// keep the schedule they had with compile-time bounds.
#if defined(__chess__)
#define ATTN_MIN_ITERS(n)
#define ATTN_NO_UNROLL
#else
#define ATTN_PRAGMA(x) _Pragma(#x)
#define ATTN_MIN_ITERS(n) ATTN_PRAGMA(clang loop min_iteration_count(n))
// Keep a loop rolled. Used where the body is one call into a kernel that runs
// for hundreds of cycles, so an unrolled copy buys almost nothing and costs
// program memory that the core does not have.
#define ATTN_NO_UNROLL ATTN_PRAGMA(clang loop unroll(disable))
#endif

inline void _lock_acquire(int lock_id){
    acquire_greater_equal(lock_id + 48, 1);
}

inline void _lock_release(int lock_id){
    release(lock_id + 48, 1);
}

inline void _left_lock_acquire(int lock_id){
    acquire_greater_equal(lock_id + 16, 1);
}

inline void _left_lock_release(int lock_id){
    release(lock_id + 16, 1);
}

inline void _up_lock_acquire(int lock_id){
    acquire_greater_equal(lock_id + 32, 1);
}

inline void _up_lock_release(int lock_id){
    release(lock_id + 32, 1);
}

inline void _down_lock_acquire(int lock_id){
    acquire_greater_equal(lock_id, 1);
}

inline void _down_lock_release(int lock_id){
    release(lock_id, 1);
}

template <typename T, int M>
void zero_vectorized(T *__restrict c) {
    constexpr int r = 16; // one 256 bit store unit
    static_assert((M) % r == 0);
    const aie::vector<T, r> zeros = aie::zeros<T, r>();
    const T *__restrict c_end = c + M;
    for (; c < c_end; c += r) {
        aie::store_v(c, zeros);
    }
}



// runtime length, a multiple of 16
template <typename T>
void zero_vectorized_n(T *__restrict c, int n) {
    constexpr int r = 16;
    const aie::vector<T, r> zeros = aie::zeros<T, r>();
    ATTN_MIN_ITERS(16)
    for (int i = 0; i < n; i += r) {
        aie::store_v(c + i, zeros);
    }
}

template <typename T_in, typename T_out>
void passThrough_aie(T_in *restrict in, T_out *restrict out) {
    event0();
    const int vec_factor = 64;

    aie::accum<accfloat, vec_factor> c_acc_in;
    c_acc_in.from_vector(aie::load_v<vec_factor>(in));
    aie::store_v(out, c_acc_in.template to_vector<T_out>());
    event1();
}



constexpr int lq = 16;
constexpr int lk = 16;
// Gemma 4: q and k RMS-normed, so no 1/sqrt(dh) scale on q.k (scale 1.0: _attn_qk
// applies none). The head dim is a runtime argument of attn(): 256 on the sliding
// layers, 512 on the global ones (a multiple of 32).
constexpr int dh_max = 512;

constexpr bf16 exp_scale = (bf16)1.4426950408889634f;

#endif
