// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "aie_kernel_utils.h"
#include "aie_array_layout.h"
#include "lut_based_ops.h"

// pseduo_glu and the lock pattern: the decode's glu.cc, unchanged. A slice is [up | gate], GLU_SLICE values.
template<int L>
void pseduo_glu(bf16 * y, const bf16 * x) {
    bf16* gate_ptr = const_cast<bf16*>(x) + (L / 2);
    bf16* hid_ptr = const_cast<bf16*>(x);
    bf16* y_ptr = y;
    for (int i = 0; i < L / 2; i += 16) {
        aie::vector<bf16, 16> gate_vec = aie::load_v<16>(gate_ptr + i);
        aie::vector<bf16, 16> hid_vec = aie::load_v<16>(hid_ptr + i);
        gate_vec = getActivationBf16(gate_vec);

        aie::vector<bf16, 16> y_vec = aie::mul(gate_vec, hid_vec);
        aie::store_v(y_ptr + i, y_vec);
    }
}

constexpr int x_prod_lock = 0;
constexpr int x_cons_lock = 1;
constexpr int y_prod_lock = 2;
constexpr int y_cons_lock = 3;

extern "C" {

void cl_glu(
    bf16 * y_ping,
    bf16 * y_pong,
    const bf16 * x_ping,
    const bf16 * x_pong
)
{
    _lock_acquire(x_cons_lock);
    _lock_acquire(y_prod_lock);

    pseduo_glu<GLU_SLICE>(y_ping, x_ping);

    _lock_release(y_cons_lock);
    _lock_release(x_prod_lock);

    _lock_acquire(x_cons_lock);
    _lock_acquire(y_prod_lock);

    pseduo_glu<GLU_SLICE>(y_pong, x_pong);

    _lock_release(y_cons_lock);
    _lock_release(x_prod_lock);
}

}
