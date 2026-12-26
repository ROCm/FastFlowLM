// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file kernel/tq4_aie.h
/// \brief Inkling2 plane4 adapter over common/kernel/tq4_aie_common.h.
///
/// Geometry: head_dim=128, KEYS=16, DB=8, L_ROWS=8, 4-byte rms slots,
/// ROTARY_DIM=0 (Inkling2 has no RoPE: only the full-DH WHT codec domain
/// transform applies). A column owns 2 KV heads, so the 8 KV heads make 4
/// packed columns: one 2176-B chunk per column per plane
/// ([16 keys][2 heads][64 B codes] then [2 heads][16 keys][4 B rms]).
///
/// The domain transform is the shared flm::tq4::wht / apply_signs, but kept in
/// ONE noinline 128-point function per direction: glue_up calls it for the
/// query rows, for every packed K/V row and for the attention output, and
/// inlining the 7-stage butterfly at every site would not fit the 16 KiB
/// program memory.
#ifndef __INKLING2_TQ4_AIE_H__
#define __INKLING2_TQ4_AIE_H__

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "flm_rsqrt.h"

// The packer below calls the unit's flm_rsqrt().
#define TQ4_AIE_HAS_RSQRT 1
#include "tq4_aie_common.h"

namespace inkling2_tq4 {

constexpr int DIM = 128;
constexpr int P4_CODE_BYTES = DIM / 2;      // 64 B per key row per head
constexpr int P4_RMS_SLOT_BYTES = 4;        // u16 in the low half, upper 2 B zero
constexpr int P4_KEYS = 16;
constexpr int P4_HEADS_PER_COL = 2;
constexpr int P4_COLS = 4;                  // 8 kv heads / 2 heads per column
constexpr int P4_CHUNK_BYTES = P4_KEYS * P4_HEADS_PER_COL * P4_CODE_BYTES +
                               P4_HEADS_PER_COL * P4_KEYS * P4_RMS_SLOT_BYTES;   // 2176
constexpr int P4_CARRIER_BYTES = 2 * P4_CHUNK_BYTES + 384;                      // 4736
constexpr uint32_t P4_SEED = 0x1234u;       // codebook sign seed (host packer)

constexpr int P4_COL_CODE_BYTES = 2048;          ///< 16 keys x 2 heads x 64 B
constexpr int P4_HEAD_RMS_BYTES = 64;             ///< 16 keys x 4 B per head
constexpr int P4_SLOT_STRIDE_BYTES = 128;         ///< both heads' codes of one key
constexpr int p4_code_off(int slot, int hi) { return slot * P4_SLOT_STRIDE_BYTES + hi * P4_CODE_BYTES; }
constexpr int p4_rms_off(int slot, int hi) { return 2048 + hi * 64 + slot * 4; }

using geom = flm::tq4::geometry<DIM, P4_KEYS, 8, 8, P4_RMS_SLOT_BYTES, 0>;
using rope_geom = flm::tq4::rope_geometry<DIM, 0, 16>;

static_assert(geom::ROTARY_DIM == 0, "Inkling2 plane4 has no RoPE");
static_assert(rope_geom::ROTARY_DIM == 0, "rope_geometry must accept ROTARY_DIM=0");
static_assert(rope_geom::ROTARY_VECS == 0 && rope_geom::BYPASS_VECS == DIM / 16,
              "ROTARY_DIM=0 must be an all-bypass rope_geometry");
static_assert(geom::CHUNK_CODE_BYTES == 1024 && geom::CHUNK_RMS_BYTES == 64,
              "one head's 16-key CU chunk must be 1024 B codes + 64 B rms");
static_assert(P4_CHUNK_BYTES == P4_HEADS_PER_COL * (geom::CHUNK_CODE_BYTES + geom::CHUNK_RMS_BYTES),
              "the 2176-B chunk is 2 heads' CU chunks");
static_assert(P4_CARRIER_BYTES == 4736, "K chunk + V chunk + 384 B pad is one stream carrier");
static_assert(geom::RMS_SLOT_BYTES == 4, "plane4 keeps 4-byte word-aligned rms slots");
static_assert(geom::INV_SQRT == 0.08838834764831845f, "1/sqrt(128)");

static_assert(flm::tq4::CB4_BITS[0] == 0xC02F && flm::tq4::CB4_BITS[15] == 0x402F,
              "codebook must match the shared bf16 Lloyd-Max table");

/// Lloyd-Max codebook as floats: exactly the bf16 values of flm::tq4::CB4_BITS
/// (the host `tq4_cb`), so the nearest-code decision boundaries sit on the
/// centroids the decoder returns.
constexpr float CB4[16] = {
    -2.734375f, -2.0625f, -1.6171875f, -1.2578125f, -0.94140625f, -0.65625f,
    -0.388671875f, -0.1279296875f, 0.1279296875f, 0.388671875f, 0.65625f,
    0.94140625f, 1.2578125f, 1.6171875f, 2.0625f, 2.734375f,
};
static_assert(CB4[0] == -2.734375f && CB4[7] == -0.1279296875f &&
                  CB4[8] == 0.1279296875f && CB4[15] == 2.734375f,
              "CB4 must stay the bf16 values of the shared codebook");
/// Per-index sign * 1/sqrt(DH) of the codec domain transform (seed 0x1234),
/// folded into one vector multiply before (forward) or after (inverse) WHT.
struct alignas(64) sign_scale_table {
    float v[DIM];
    constexpr sign_scale_table() : v() {
        uint32_t s = P4_SEED;
        for (int i = 0; i < DIM; ++i) {
            s = s * 1664525u + 1013904223u;
            v[i] = (s & 0x80000000u) ? -(float)geom::INV_SQRT : (float)geom::INV_SQRT;
        }
    }
};
inline constexpr sign_scale_table SIGN_SCALE{};

/// fp32 product from bf16 products (the low-accuracy 3-product form): the
/// API's exact fp32 multiply is 9 products, and a scalar fp32 op is a libcall.
inline __attribute__((always_inline)) aie::vector<float, 16> fpmul(aie::vector<float, 16> a,
                                                                   aie::vector<float, 16> b) {
    return ::mul_elem_16_accuracy_low(a, b);
}

// ---------------------------------------------------------------------------
// Domain transform: one noinline 128-point WHT shared by every call site.
// ---------------------------------------------------------------------------

/// The 128-point WHT of the shared codec (flm::tq4::wht), one copy.
__attribute__((noinline, minsize)) void wht128(float* a) {
    flm::tq4::wht(a, geom::DH);
}

/// a[c] *= s over the 128 dims (vector products: scalar float math on AIE is
/// a libcall, and every libcall's body lands in the ELF).
inline __attribute__((always_inline)) void scale128(float* a, float s) {
#pragma clang loop unroll(disable)
    for (int c = 0; c < geom::DH; c += 16)
        aie::store_v(a + c, fpmul(aie::load_v<16>(a + c), aie::broadcast<float, 16>(s)));
}

/// One function for both directions (fwd: signs/sqrt before WHT; inv: after).
/// The sign sequence and 1/sqrt(DH) are one rodata table, so each direction
/// is one vector loop plus the shared WHT.
__attribute__((noinline, minsize)) void domain128(float* a, int inverse) {
    if (!inverse) {
#pragma clang loop unroll(disable)
        for (int c = 0; c < geom::DH; c += 16)
            aie::store_v(a + c, fpmul(aie::load_v<16>(a + c), aie::load_v<16>(SIGN_SCALE.v + c)));
        wht128(a);
        return;
    }
    wht128(a);
#pragma clang loop unroll(disable)
    for (int c = 0; c < geom::DH; c += 16)
        aie::store_v(a + c, fpmul(aie::load_v<16>(a + c), aie::load_v<16>(SIGN_SCALE.v + c)));
}
inline __attribute__((always_inline)) void to_domain128(float* a) { domain128(a, 0); }
inline __attribute__((always_inline)) void from_domain128(float* a) { domain128(a, 1); }

// ---------------------------------------------------------------------------
// 4-bit codec
// ---------------------------------------------------------------------------

/// One 4-bit code -> bf16 centroid, bit-exact to the common LUT table.
inline __attribute__((always_inline)) bf16 centroid_bf16(uint8_t code) {
    return __builtin_bit_cast(bf16, flm::tq4::CB4_BITS[code & 0xF]);
}

/// Fill the two IRON LUT buffers with the codebook.  The tables are IRON
/// buffers pinned to memory banks 0 and 3: aie::parallel_lookup reads both
/// halves in the same cycle, so they must sit in different banks.
__attribute__((always_inline)) inline void init_lut(uint16_t* ab, uint16_t* cd) {
    const aie::vector<uint16_t, 16> v = aie::load_unaligned_v<16>(flm::tq4::CB4_BITS, 2);
    aie::store_v(ab, v);
    aie::store_v(ab + 16, v);
    aie::store_v(cd, v);
    aie::store_v(cd + 16, v);
}

__attribute__((always_inline)) static inline aie::vector<bf16, 32> lut_fetch32(
    aie::vector<uint8_t, 32> idx, const uint16_t* ab, const uint16_t* cd) {
    using lut_t = aie::lut<4, bf16>;
    const lut_t lut(16, (const bf16*)ab, (const bf16*)cd);
    aie::parallel_lookup<uint8_t, lut_t, aie::lut_oor_policy::truncate> lookup(lut, 0);
    return lookup.fetch(idx);
}
__attribute__((always_inline)) static inline aie::vector<bf16, 64> decode64(
    const uint8_t* p, const uint16_t* ab, const uint16_t* cd) {
    const aie::vector<uint8_t, 32> raw32 = aie::load_v<32>(p);
    const aie::vector<uint8_t, 64> raw = raw32.template grow<64>();
    const auto lo = aie::bit_and(raw, aie::broadcast<uint8_t, 64>((uint8_t)0x0F));
    const auto hi = aie::downshift(raw, 4);
    const auto zip = aie::interleave_zip(lo, hi, 1u);
    const aie::vector<uint8_t, 64> nib = zip.first;
    return aie::concat(lut_fetch32(nib.template extract<32>(0), ab, cd),
                       lut_fetch32(nib.template extract<32>(1), ab, cd));
}

/// Order-preserving unsigned key of a float: key(a) < key(b) iff a < b.
/// Scalar float compares are libcalls on AIE; integer compares are native.
inline __attribute__((always_inline)) uint32_t fkey(float x) {
    const uint32_t b = __builtin_bit_cast(uint32_t, x);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
/// Ordered keys of the 16 centroids and the 15 nearest-neighbour midpoints
/// (CB4_MID_KEY[i] separates centroid i-1 and i; index 0 unused). Constant so
/// the scalar nearest search does integer compares with no float compares.
inline constexpr uint32_t CB4_KEY[16] = {
    0x3fd0ffffu, 0x3ffbffffu, 0x4030ffffu, 0x405effffu, 0x408effffu, 0x40d7ffffu, 0x4138ffffu, 0x41fcffffu,
    0xbe030000u, 0xbec70000u, 0xbf280000u, 0xbf710000u, 0xbfa10000u, 0xbfcf0000u, 0xc0040000u, 0xc02f0000u};
inline constexpr uint32_t CB4_MID_KEY[16] = {
    0u,          0x3fe67fffu, 0x40147fffu, 0x4047ffffu, 0x40733fffu, 0x40b37fffu, 0x40fa3fffu, 0x417bbfffu,
    0x80000000u, 0xbe844000u, 0xbf05c000u, 0xbf4c8000u, 0xbf8cc000u, 0xbfb80000u, 0xbfeb8000u, 0xc0198000u};

/// Nearest centroid, out of line (the packer calls it twice per code byte).
/// Exactly flm::tq4::nearest_code's search and tie rule, with the float
/// compares done on ordered integer keys.
__attribute__((noinline, minsize)) int nearest_code_p4(float x) {
    int lo = 0, hi = 15;
    const uint32_t kx = fkey(x);
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (kx > CB4_KEY[mid]) lo = mid + 1; else hi = mid;
    }
    if (lo > 0 && kx < CB4_MID_KEY[lo]) lo--;   // tie stays at lo, like host nearest
    return lo;
}

/// Pack one 128-dim bf16 row into 64 B of codes + its u16 rms word (upper half
/// zero). Same body as FLM_TQ4_PACK_ROW_PLANE4 (rms, normalise, full-DH WHT /
/// signs / 1/sqrt(DH), nearest centroid, low nibble = even dim), with the
/// shared noinline to_domain128 so every call site reuses one WHT.
__attribute__((noinline, minsize)) void pack_row_p4(const bf16* __restrict row, uint8_t* __restrict codes,
                                                    uint32_t* __restrict rms_word, float* __restrict w) {
    aie::accum<accfloat, 16> sacc = aie::zeros<accfloat, 16>();
#pragma clang loop unroll(disable)
    for (int c = 0; c < geom::DH; c += 16) {
        const aie::vector<bf16, 16> rv = aie::load_v<16>(row + c);
        sacc = aie::mac(sacc, rv, rv);
        const aie::vector<float, 16> sg = aie::load_v<16>(SIGN_SCALE.v + c);
        aie::store_v(w + c, fpmul(aie::accum<accfloat, 16>(rv).to_vector<float>(), sg));
    }
    const float ss = aie::reduce_add(sacc.to_vector<float>());
    const uint32_t sb = __builtin_bit_cast(uint32_t, ss);
    constexpr uint32_t DH_SHIFT = (uint32_t)(flm::tq4::log2_int(geom::DH) << 23);
    const float mean = __builtin_bit_cast(float, sb > DH_SHIFT ? sb - DH_SHIFT : 0u);
    const float inv = __builtin_bit_cast(uint32_t, mean) != 0u ? flm_rsqrt(mean) : 0.0f;
    const aie::vector<float, 16> meanv = aie::broadcast<float, 16>(mean);
    const aie::vector<float, 16> invv = aie::broadcast<float, 16>(inv);
    const aie::vector<float, 16> qf = fpmul(fpmul(meanv, invv), aie::broadcast<float, 16>(65535.0f / 16.0f));
    // round-to-nearest via the 2^23 mantissa trick; no vector float->int conversion
    const int q16 = aie::add(qf, aie::broadcast<float, 16>(8388608.0f)).cast_to<int32>().get(0) & 0xFFFF;
    *rms_word = (uint32_t)q16;
#pragma clang loop unroll(disable)
    for (int c = 0; c < geom::DH; c += 16)
        aie::store_v(w + c, fpmul(aie::load_v<16>(w + c), invv));
    wht128(w);
#pragma clang loop unroll(disable)
    for (int c = 0; c < geom::DH / 2; ++c)
        codes[c] = (uint8_t)(nearest_code_p4(w[2 * c]) | (nearest_code_p4(w[2 * c + 1]) << 4));
}

/// uint16_t rms_slot facade over pack_row_p4 (also zeroes the upper half of the word).
inline __attribute__((always_inline)) void pack_row_plane4_into(const bf16* row, uint8_t* codes64,
                                                               uint16_t* rms_slot, float* w) {
    pack_row_p4(row, codes64, (uint32_t*)rms_slot, w);
}

}  // namespace inkling2_tq4

#endif  // __INKLING2_TQ4_AIE_H__
