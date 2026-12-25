// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "moe_core.h"

extern "C" void moe_entry_o(int32_t* my_arena, int32_t* other_arena, int32_t* rtp) {
    q4m_moe::moe_main<false>(my_arena, other_arena, rtp);
}
