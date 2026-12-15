/// \file dispatch.hpp
/// \brief POD shared by the host adapter and the single HIP translation unit.
#pragma once

namespace flm::hybrid::v1::hip_moe {
struct Pick { unsigned id; float weight; };
static_assert(sizeof(Pick) == 8 && sizeof(float) == 4);

// The three projections point directly into the selected region's encoded
// weights. No device descriptor table, unpacked constants or activation mirror.
struct Dispatch {
    unsigned d, f, experts, k, rows;
    const float *x, *router, *scalar;
    const unsigned char *gate, *up, *down;
    float *r, *g, *s, *y;
    unsigned* invalid;
    float* hidden;
    float* scores;
    Pick* picks;
};
} // namespace flm::hybrid::v1::hip_moe
