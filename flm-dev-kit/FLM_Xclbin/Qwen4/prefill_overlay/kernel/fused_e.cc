// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Overlay core program for the even core rows (2, 4): dequant_mm_e.
//
// The kernel sits in a namespace so its helpers (_lock_acquire, passThrough_aie, ...)
// stay out of the dispatcher's way when more ops join. System headers come first:
// their include guards then keep them out of the namespace.
#include <aie_api/aie.hpp>
#include <type_traits>
#include <math.h>
#include "overlay_layout.h"

namespace dq {
#include "dequant_mm_e.cc"
#include "sx.h"
}

#define DQ_EVEN 1
#define FUSED_SYMBOL fused_e
#include "dispatch.h"
