// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

///@file typedef.hpp
///@brief Define the typedefs for the kernels
#ifndef __TYPEDEF_HPP__
#define __TYPEDEF_HPP__

#include <type_traits>
#include <aie_api/aie.hpp>

typedef bfloat16 bf16;

// Rounding of every fp32 -> bf16 store, per kernel: bit id of KERNEL_RNE_MASK set = nearest even, clear = floor.
// Every kernel sets it on entry (a core keeps the mode the previous design left). See README.md, section 0.
#ifndef KERNEL_RNE_MASK
#define KERNEL_RNE_MASK 63
#endif
#define KERNEL_RNE_ID_RMS_RESIDUAL 0
#define KERNEL_RNE_ID_PROJ 1
#define KERNEL_RNE_ID_GLU 2
#define KERNEL_RNE_ID_ROPE 3
#define KERNEL_RNE_ID_ATTN_QK 4
#define KERNEL_RNE_ID_ATTN_KV 5
#define KERNEL_SET_ROUNDING(id)                                                                  \
    aie::set_rounding((((KERNEL_RNE_MASK) >> (id)) & 1) ? aie::rounding_mode::conv_even      \
                                                          : aie::rounding_mode::floor)


#endif // __TYPEDEF_HPP__