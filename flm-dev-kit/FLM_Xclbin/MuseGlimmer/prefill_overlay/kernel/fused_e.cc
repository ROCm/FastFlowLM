// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Overlay core program for the even core rows (2, 4): dequant_mm_e + attention.
//
// Trick: both kernel sources go into one object, each inside its own namespace,
// so their same-named helpers (_lock_acquire, passThrough_aie, zero_vectorized,
// the ping / pong globals, ...) don't clash. System headers come first: their
// include guards then keep them out of the namespaces.
#include <aie_api/aie.hpp>
#include <type_traits>
#include <math.h>
#include "overlay_layout.h"

#if !defined(MUSE_ATTN_ONLY)
namespace dq {
#include "dequant_mm_e.cc"
}
#endif

namespace at {
#include "attn.cc"
}

#define DQ_EVEN 1
#include "dispatch.h"
