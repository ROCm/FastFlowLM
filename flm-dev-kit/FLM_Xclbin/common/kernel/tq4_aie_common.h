// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file common/kernel/tq4_aie_common.h
/// \brief Geometry-parameterised 4-bit TurboQuant primitives shared by AIE
///        attention kernels.
///
/// A model's `tq4_aie.h` is a thin adapter: it owns the geometry constants,
/// the codebook tables and the scratch buffers (so its emitted symbols, static
/// storage and .bss layout stay exactly what they were) and forwards here.
/// Every function below is `always_inline`: it must fold into the adapter
/// function and never become a symbol of its own, which is what keeps the
/// generated kernel `.o` byte-identical to the pre-refactor one.
///
/// Geometry (`geometry` below): head_dim `DH`, `KEYS = 16` keys per packed
/// chunk, `DB = 8` dims per code block, `L_TOKENS = 8` query rows per pass, a
/// 4-byte rms slot (u16 in the low half so every DMA run stays word-aligned)
/// and `ROTARY_DIM` for partial RoPE.
///
/// Partial RoPE and the codec domain: RoPE rotates only the first
/// `ROTARY_DIM` dims of a head, using NeoX/rotate-half pairs
/// `(i, i + ROTARY_DIM/2)` (`ROTARY_HALF`), while the codec's WHT/sign
/// transform spans the whole `DH` row -- that is what `rotate_row_f32` and
/// `from_domain_rows` do, and the host packer does exactly the same (partial
/// rope, then the full-DH WHT). `ROTARY_DIM` is therefore metadata for the
/// rope kernel and the host contract; every codec function here still
/// transforms `DH` dims. Qwen3.8 is `DH = 256`, `ROTARY_DIM = 64`; a full-RoPE
/// model sets `ROTARY_DIM = DH`.
///
/// LUT banks: the two 16-entry bf16 LUT tables (`ab`, `cd`) must live in
/// different memory banks -- IRON places them in bank 0 and bank 3. That is a
/// buffer-placement requirement of the `aie::lut` gather, not something this
/// header can check.
///
/// The packers call `flm_rsqrt()`: a TU that wants them includes the unit's
/// `flm_rsqrt.h` and defines `TQ4_AIE_HAS_RSQRT` before this header. A kernel
/// that only dequantises (prefill) leaves it off.

#ifndef FLM_TQ4_AIE_COMMON_H
#define FLM_TQ4_AIE_COMMON_H

#include <aie_api/aie.hpp>
#include <aie_api/operators.hpp>
#include <math.h>
#include <stdint.h>

// Most kernel TUs alias bfloat16 as bf16. Redeclare it so this header is
// self-contained; repeating an alias to the same type is allowed.
using bf16 = bfloat16;

namespace flm {
namespace tq4 {

/// 1/sqrt(n) as a compile-time float (DH is a power of two, so Newton in
/// float converges to the exact value for exact squares, e.g. 0.0625 at 256).
constexpr float sqrt_approx(float x) {
    float r = x > 1.0f ? x : 1.0f;
    for (int i = 0; i < 32; i++) r = 0.5f * (r + x / r);
    return r;
}
constexpr float inv_sqrt_dim(int n) { return 1.0f / sqrt_approx((float)n); }

/// floor(log2(n)) for a positive power of two.
constexpr int log2_int(int n) {
    int l = 0;
    while ((1 << (l + 1)) <= n) l++;
    return l;
}

/// One TQ4 codec geometry.
///   DH              head_dim of the attention layer = WHT size of the domain
///   KEYS            keys per packed chunk (the plane format's 16)
///   DB              dims per code block (the 8x8 mmul block's 8)
///   L_ROWS          query rows per pass (L_TOKENS; not named that because the
///                   build passes -DL_TOKENS, a macro that would substitute it)
///   RMS_SLOT_BYTES  bytes per rms slot (a u16 in a 4-byte word)
///   ROTARY_DIM      rotated prefix of a head (partial RoPE), <= DH
template <int DH_, int KEYS_ = 16, int DB_ = 8, int L_ROWS_ = 8,
          int RMS_SLOT_BYTES_ = 4, int ROTARY_DIM_ = DH_>
struct geometry {
    static constexpr int DH = DH_;
    static constexpr int KEYS = KEYS_;
    static constexpr int DB = DB_;
    static constexpr int L_ROWS = L_ROWS_;
    static constexpr int RMS_SLOT_BYTES = RMS_SLOT_BYTES_;
    static constexpr int ROTARY_DIM = ROTARY_DIM_;
    static constexpr float INV_SQRT = inv_sqrt_dim(DH);

    static constexpr int DB8 = DH / DB;            ///< 8-dim blocks in a head
    static constexpr int DB16 = DH / (2 * DB);     ///< 16-dim code groups
    static constexpr int KEYS_LOG2 = log2_int(KEYS);
    static constexpr int RMS_SLOT_U16 = RMS_SLOT_BYTES / 2;
    static constexpr int CHUNK_CODE_BYTES = KEYS * DH / 2;  ///< one head's codes
    static constexpr int CHUNK_RMS_BYTES = KEYS * RMS_SLOT_BYTES;

    static_assert(DH > 0 && (DH & (DH - 1)) == 0, "DH must be a power of two (WHT)");
    static_assert(DH % (2 * DB) == 0, "DH must be a multiple of 2*DB");
    static_assert(KEYS % 2 == 0, "KEYS must be even (the expanders step two at a time)");
    static_assert(DB % 2 == 0, "DB must be even (two codes per source byte)");
    static_assert(RMS_SLOT_BYTES % 2 == 0, "the rms slot holds a u16");
    static_assert(ROTARY_DIM > 0 && ROTARY_DIM <= DH && ROTARY_DIM % 2 == 0,
                  "ROTARY_DIM is an even prefix of DH");
};

// ---------------------------------------------------------------------------
// Domain transform and scalar helpers
// ---------------------------------------------------------------------------

__attribute__((always_inline)) inline uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

__attribute__((always_inline)) inline void wht(float* a, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += len << 1) {
            for (int j = 0; j < len; ++j) {
                const float u = a[i + j], v = a[i + j + len];
                a[i + j] = u + v;
                a[i + j + len] = u - v;
            }
        }
    }
}

__attribute__((always_inline)) inline void apply_signs(float* a, int n, uint32_t seed) {
    uint32_t s = seed;
    for (int i = 0; i < n; ++i)
        if (lcg(s) & 0x80000000u) a[i] = -a[i];
}

/// g = (signs, WHT, 1/sqrt(n)), the domain the centroids are stored in.
__attribute__((always_inline)) inline void to_domain(float* a, int n, uint32_t seed,
                                                    float inv_sqrt) {
    apply_signs(a, n, seed);
    wht(a, n);
    for (int i = 0; i < n; ++i) a[i] *= inv_sqrt;
}

/// Lloyd-Max 4-bit codebook, N(0,1), as bf16 bit patterns in code order.
/// Constant across models: it is the N(0,1) optimum of the WHT-domain values,
/// not a model parameter. An adapter that keeps its own table asserts it
/// matches this one.
inline constexpr uint16_t CB4_BITS[16] = {
    0xC02F, 0xC004, 0xBFCF, 0xBFA1, 0xBF71, 0xBF28, 0xBEC7, 0xBE03,
    0x3E03, 0x3EC7, 0x3F28, 0x3F71, 0x3FA1, 0x3FCF, 0x4004, 0x402F,
};

/// Index of the centroid nearest to `x`, matching the host `tq4::nearest`.
///
/// The binary search alone finds the first centroid above `x`
/// (lower_bound), which rounds every value up to the next code; when `x` lies
/// just under a centroid boundary that is not the nearest one. One comparison
/// against the previous centroid fixes it (and keeps the tie rule: a tie with
/// `lo - 1` stays at `lo`, like the host's strict `<`).
__attribute__((always_inline)) inline int nearest_code(float x, const float* cb) {
    int lo = 0, hi = 15;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (x > cb[mid]) lo = mid + 1; else hi = mid;
    }
    if (lo > 0 && fabsf(x - cb[lo - 1]) < fabsf(x - cb[lo])) lo--;
    return lo;
}

/// 12-bit rms quantisation for the 16-bit slot format: rms = q * step.
__attribute__((always_inline)) inline uint16_t rms_to_q(float rms, float rms_step) {
    int q = (int)(rms / rms_step + 0.5f);
    q = q < 0 ? 0 : (q > 4095 ? 4095 : q);
    return (uint16_t)q;
}

// ---------------------------------------------------------------------------
// LUT dequant
// ---------------------------------------------------------------------------

/// Fill the 16-entry table pair used by both planes: [v0..v15][v0..v15].
__attribute__((always_inline)) inline void init_lut(uint16_t* ab, uint16_t* cd,
                                                   const uint16_t* cb_bits) {
    for (int i = 0; i < 16; i++) {
        ab[i] = ab[i + 16] = cb_bits[i];
        cd[i] = cd[i + 16] = cb_bits[i];
    }
}

/// The LUT dequant body, shared between the template facade below and an
/// adapter that must keep its emitted function byte-identical: a macro expands
/// to the caller's own statements, so no extra inlining layer can perturb the
/// generated code. `G` is unused (the LUT is 4-bit, 16 entries).
#define FLM_TQ4_DEQUANT_SLOTS_LUT(buf, n, ab, cd)                            \
    do {                                                                     \
        constexpr int V = 32;                                                \
        using lut_t = aie::lut<4, bf16>;                                     \
        const lut_t lut(16, (const bf16*)(ab), (const bf16*)(cd));           \
        aie::parallel_lookup<uint16_t, lut_t, aie::lut_oor_policy::truncate> \
            lookup(lut, /*step_bits=*/0);                                    \
        const uint16_t* slots = (const uint16_t*)(buf);                      \
        for (int i = 0; i < (n); i += V) {                                   \
            const aie::vector<uint16_t, V> s = aie::load_v<V>(slots + i);    \
            const aie::vector<uint16_t, V> code =                            \
                aie::bit_and(s, aie::broadcast<uint16_t, V>((uint16_t)0xF)); \
            aie::store_v((buf) + i, lookup.fetch(code));                     \
        }                                                                    \
    } while (0)

/// 4-bit K dequant via the 16-entry LUT (codebook only; the qk core applies
/// the key's rms to its scores, one multiply per key instead of one per dim).
template <class G>
__attribute__((always_inline)) inline void dequant_slots_lut(bf16* buf, int n,
                                                             const uint16_t* ab,
                                                             const uint16_t* cd) {
    FLM_TQ4_DEQUANT_SLOTS_LUT(buf, n, ab, cd);
}

/// The KEYS key RMS values of a packed tile.
///
/// The plane is laid out as [dim block 8][KEYS keys][8 dims], and every slot
/// of a key carries the same [rms|code] header, so the first slot of each
/// key's 8-dim group is enough. Returns the scale for that key's scores (K)
/// or probabilities (V).
template <class G>
__attribute__((always_inline)) inline aie::vector<bf16, 16> slot_rms16(
    const bf16* buf, int shift, float step) {
    const uint16_t* slots = (const uint16_t*)buf;
    float f[16];
    for (int j = 0; j < G::KEYS; j++)
        f[j] = (float)(slots[j * G::DB] >> shift) * step;
    aie::accum<accfloat, 16> acc;
    acc.from_vector(aie::load_v<16>(f));
    return acc.to_vector<bf16>();
}

/// V dequant via the same 16-entry LUT as K (both planes are 4-bit now).
#define FLM_TQ4_DEQUANT_SLOTS_V(buf, n, ab, cd) FLM_TQ4_DEQUANT_SLOTS_LUT(buf, n, ab, cd)

template <class G>
__attribute__((always_inline)) inline void dequant_slots_v(bf16* buf, int n,
                                                           const uint16_t* ab,
                                                           const uint16_t* cd) {
    FLM_TQ4_DEQUANT_SLOTS_V(buf, n, ab, cd);
}

// ---------------------------------------------------------------------------
// Inverse domain transform
// ---------------------------------------------------------------------------

/// f = g^-1 = (WHT, 1/sqrt(n), signs).
///
/// Standalone reference; the kernel's row-wise inverse is from_domain_rows()
/// below, which maps the transform through the blocked y/o layout instead of
/// assuming contiguous DH-float rows.
__attribute__((always_inline)) inline void from_domain(float* a, int n, uint32_t seed,
                                                      float inv_sqrt) {
    wht(a, n);
    for (int i = 0; i < n; ++i) a[i] *= inv_sqrt;
    apply_signs(a, n, seed);
}

/// The row-wise inverse transform body (see the template facade below). A
/// macro so an adapter's emitted function expands to its own statements and
/// no extra inlining layer can perturb block layout; `G` is unused, `n` is
/// the runtime head_dim.
#define FLM_TQ4_FROM_DOMAIN_ROWS(y, rows, n, seed, inv_sqrt)                    \
    do {                                                                       \
        for (int r = 0; r < (rows); ++r) {                                      \
            float* base = (y) + (r >> 3) * 8 * (n) + (r & 7) * 8;               \
            /* len = 1, 2, 4: an 8-point WHT inside every dimension block. */   \
            for (int q = 0; q < (n) / 8; ++q) {                                 \
                float* a = base + q * 64;                                       \
                for (int len = 1; len < 8; len <<= 1)                           \
                    for (int i = 0; i < 8; i += len << 1)                       \
                        for (int j = 0; j < len; ++j) {                         \
                            const float u = a[i + j], v = a[i + j + len];       \
                            a[i + j] = u + v;                                   \
                            a[i + j + len] = u - v;                             \
                        }                                                      \
            }                                                                  \
            /* len = 8 .. n/2: butterflies across dimension blocks. */         \
            for (int len = 8; len < (n); len <<= 1) {                           \
                const int blk = len >> 3;                                       \
                for (int q = 0; q < (n) / 8; q += blk << 1)                     \
                    for (int j = 0; j < blk; ++j) {                             \
                        float* a = base + (q + j) * 64;                         \
                        float* b = base + (q + j + blk) * 64;                   \
                        for (int c = 0; c < 8; ++c) {                           \
                            const float u = a[c], v = b[c];                     \
                            a[c] = u + v;                                      \
                            b[c] = u - v;                                      \
                        }                                                      \
                    }                                                          \
            }                                                                  \
            for (int d = 0; d < (n); ++d)                                       \
                base[(d >> 3) * 64 + (d & 7)] *= (inv_sqrt);                    \
            uint32_t s = (seed);                                               \
            for (int d = 0; d < (n); ++d)                                       \
                if (lcg(s) & 0x80000000u) {                                     \
                    float* p = base + (d >> 3) * 64 + (d & 7);                  \
                    *p = -*p;                                                  \
                }                                                              \
        }                                                                      \
    } while (0)

/// Inverse transform for one logical row of the attention `y`/`o` buffer.
///
/// `y` is NOT plain [row][dim]: the kernel's o path stores it as 8x8 blocks,
/// `y[o_col*64 + r*8 + c]` being row `r`, dimension `o_col*8 + c` (that is what
/// `scale_div_aie` consumes: eight rows of eight dimensions, with l[0..7]).
/// A contiguous WHT would therefore mix eight different query rows, so the
/// butterflies are mapped through the layout:
///   - len 1/2/4 stay inside one 8-dim block (contiguous),
///   - len 8..n/2 pair blocks, which are 64 floats apart.
/// The scale and the sign pattern are still applied in natural dimension
/// order. `n` is the runtime head_dim; the 8x8 block shape is the DB=8 plane
/// layout contract.
template <class G>
__attribute__((always_inline)) inline void from_domain_rows(float* y, int rows, int n,
                                                           uint32_t seed,
                                                           float inv_sqrt) {
    FLM_TQ4_FROM_DOMAIN_ROWS(y, rows, n, seed, inv_sqrt);
}

/// Packed indices -> centroids, still in the rotated domain.
__attribute__((always_inline)) inline void unpack(const uint8_t* packed, int n,
                                                 const bf16* lut, float* out) {
    for (int i = 0; i < n; ++i)
        out[i] = (float)lut[(packed[i >> 1] >> (4 * (i & 1))) & 0xF];
}

/// s[i][j] *= rms[j]: the per-key RMS the score needs in the rotated domain.
__attribute__((always_inline)) inline void scale_scores(float* s, int lq, int lk,
                                                       const float* rms) {
    for (int i = 0; i < lq; ++i)
        for (int j = 0; j < lk; ++j)
            s[i * lk + j] *= rms[j];
}

// ---------------------------------------------------------------------------
// Packing
// ---------------------------------------------------------------------------

/// bf16 in-place WHT (one rounding per stage, like a bf16 add).
/// Used by the decode/verify rope kernel, which has a 1 KB stack: a float
/// scratch would not fit, and the 4-bit quantization noise dominates the
/// ~1% rotation rounding anyway.
__attribute__((always_inline)) inline void wht_bf16(bf16* a, int n) {
    for (int len = 1; len < n; len <<= 1)
        for (int i = 0; i < n; i += len << 1)
            for (int j = 0; j < len; ++j) {
                const float u = (float)a[i + j], v = (float)a[i + j + len];
                a[i + j] = (bf16)(u + v);
                a[i + j + len] = (bf16)(u - v);
            }
}

/// to_domain in bf16: signs, WHT, 1/sqrt(n).
template <class G>
__attribute__((always_inline)) inline void rotate_row_bf16(bf16* a, uint32_t seed,
                                                          float inv_sqrt) {
    uint32_t s = seed;
    for (int i = 0; i < G::DH; ++i)
        if (lcg(s) & 0x80000000u) a[i] = (bf16)(-(float)a[i]);
    wht_bf16(a, G::DH);
    for (int i = 0; i < G::DH; ++i)
        a[i] = (bf16)((float)a[i] * inv_sqrt);
}

/// Float scratch (one DH-vector) for the decode rope kernel: the .bss has
/// room, and a 1 KB stack local would not fit the 1 KB core stack. The
/// scratch is owned by the adapter so its symbol and .bss size stay put.
template <class G>
__attribute__((always_inline)) inline void rotate_row_f32(bf16* row, float* w,
                                                         uint32_t seed,
                                                         float inv_sqrt) {
    for (int c = 0; c < G::DH; ++c) w[c] = (float)row[c];
    to_domain(w, G::DH, seed, inv_sqrt);
    for (int c = 0; c < G::DH; ++c) row[c] = (bf16)w[c];
}

#if defined(TQ4_AIE_HAS_RSQRT)
// The packers need 1/sqrt; the TU provides the unit's flm_rsqrt().

/// Pack one DH-dim bf16 row into 4-bit codes + a 12-bit rms header (see the
/// template facades below). A macro for the same reason as the dequant: an
/// adapter's emitted packer must expand to its own statements. `G` is a type
/// (e.g. a geometry), `w` the caller's DH-float scratch.
#define FLM_TQ4_PACK_ROW_F32(G, row, w, seed, inv_sqrt, rms_step, cb)             \
    do {                                                                         \
        float ss = 0.0f;                                                         \
        for (int c = 0; c < G::DH; ++c) { w[c] = (float)row[c]; ss += w[c] * w[c]; } \
        const float rms = ss > 0.0f ? 1.0f / flm_rsqrt(ss * (1.0f / (float)(G::DH))) : 0.0f; \
        const float inv = rms > 0.0f ? 1.0f / rms : 0.0f;                         \
        for (int c = 0; c < G::DH; ++c) w[c] *= inv;                              \
        ::flm::tq4::to_domain(w, G::DH, seed, inv_sqrt);                          \
        const uint16_t rq = ::flm::tq4::rms_to_q(rms, rms_step);                  \
        uint16_t* slots = reinterpret_cast<uint16_t*>(row);                       \
        for (int c = 0; c < G::DH; ++c)                                           \
            slots[c] = (uint16_t)((rq << 4) |                                    \
                                 (uint16_t)::flm::tq4::nearest_code(w[c], cb)); \
    } while (0)

/// Pack one DH-dim bf16 row in place: rms header + 4-bit codes in the rotated
/// domain, exactly the layout `dequant_slots_lut` reads back.
template <class G>
__attribute__((always_inline)) inline void pack_row_bf16(bf16* row, uint32_t seed,
                                                        float inv_sqrt,
                                                        float rms_step,
                                                        const float* cb) {
    float ss = 0.0f;
    for (int c = 0; c < G::DH; ++c) {
        const float v = (float)row[c];
        ss += v * v;
    }
    const float rms = ss > 0.0f ? 1.0f / flm_rsqrt(ss * (1.0f / (float)G::DH)) : 0.0f;
    const float inv = rms > 0.0f ? 1.0f / rms : 0.0f;
    for (int c = 0; c < G::DH; ++c) row[c] = (bf16)((float)row[c] * inv);
    rotate_row_bf16<G>(row, seed, inv_sqrt);
    const uint16_t rq = rms_to_q(rms, rms_step);
    uint16_t* slots = reinterpret_cast<uint16_t*>(row);
    for (int c = 0; c < G::DH; ++c)
        slots[c] = (uint16_t)((rq << 4) | (uint16_t)nearest_code((float)row[c], cb));
}

/// Pack one V row exactly like a K row: 4-bit codes and a 12-bit rms.
template <class G>
__attribute__((always_inline)) inline void pack_row_f32_v(bf16* row, float* w,
                                                         uint32_t seed,
                                                         float inv_sqrt,
                                                         float rms_step,
                                                         const float* cb) {
    FLM_TQ4_PACK_ROW_F32(G, row, w, seed, inv_sqrt, rms_step, cb);
}

template <class G>
__attribute__((always_inline)) inline void pack_row_f32(bf16* row, float* w,
                                                       uint32_t seed,
                                                       float inv_sqrt,
                                                       float rms_step,
                                                       const float* cb) {
    FLM_TQ4_PACK_ROW_F32(G, row, w, seed, inv_sqrt, rms_step, cb);
}
#endif  // TQ4_AIE_HAS_RSQRT

// ---------------------------------------------------------------------------
// The true 4-bit plane (TQ4_4BIT_PLAN.md, Fix A layout)
//
// The CT receives one CU's head slice as code bytes plus a rms vector. The
// memtile has already transposed the head's codes to [db16][key][8 B], so
// `expand_codes` walks KEYS x KEYS groups and writes the [db8][key][8] bf16
// tile the mmuls consume. rms slots are 32-bit words (u16 in the low half) so
// every append offset and run stays word-aligned.
// ---------------------------------------------------------------------------

constexpr float RMS_STEP16 = 16.0f / 65535.0f;   ///< plane4 u16 rms step

/// round(rms / (16/65535)), clamped to [0, 65535] -- the host rms_to_q16.
__attribute__((always_inline)) inline uint16_t rms_to_q16(float rms) {
    int q = (int)(rms * (65535.0f / 16.0f) + 0.5f);
    q = q < 0 ? 0 : (q > 65535 ? 65535 : q);
    return (uint16_t)q;
}

/// The KEYS key rms values of one chunk, as the score/probability scale.
template <class G>
__attribute__((always_inline)) inline aie::vector<bf16, 16> rms16_plane4(
    const uint16_t* q, float step) {
    float f[16];
    for (int j = 0; j < G::KEYS; j++) f[j] = (float)q[2 * j] * step;
    aie::accum<accfloat, 16> acc;
    acc.from_vector(aie::load_v<16>(f));
    return acc.to_vector<bf16>();
}

/// One source byte (two 4-bit codes: low nibble = even dim) as the two bf16
/// centroids it expands to, packed low half first. The destination pair is
/// always *adjacent* (dims 2b, 2b+1 of the same 8-dim block), so a byte
/// becomes one 32-bit store and a 16-B destination run one 4-word vector store.
__attribute__((always_inline)) constexpr uint32_t cb_pair(uint8_t v,
                                                         const uint16_t* cb_bits) {
    return (uint32_t)cb_bits[v & 0xF] | ((uint32_t)cb_bits[v >> 4] << 16);
}

/// The 1 KiB byte -> centroid-pair table, built at compile time so it lands in
/// .rodata: no init code and no reliance on a zeroed .bss (Peano's CDO loader
/// does not zero it, see the ping/pong selectors in the kernels).
struct cb_pair_table {
    uint32_t v[256];
    constexpr cb_pair_table() : v() {
        for (int i = 0; i < 256; i++) v[i] = cb_pair((uint8_t)i, CB4_BITS);
    }
};

/// Packed codes -> bf16 `[db8][key][dim8]` (the K tile `_attn_qk` walks).
///
/// Byte `b` of key `t`'s DB-B group holds dims `16g+2b` (low nibble) and
/// `16g+2b+1` (high nibble); `db8 = 2g + b/4`. Two keys are merged into one
/// native 256-bit store.
#define FLM_TQ4_EXPAND_CODES(G, codes, out, pairs)                               \
    do {                                                                         \
        constexpr int DB16 = G::DH / 16;                                          \
        uint32_t* out32 = (uint32_t*)out;                                         \
        for (int g = 0; g < DB16; g++) {                                          \
            for (int t = 0; t < G::KEYS; t += 2) {                                \
                const uint8_t* key = codes + g * (G::KEYS * G::DB) + t * G::DB;   \
                for (int h = 0; h < 2; h++) {                                     \
                    const uint32_t s0 = *(const uint32_t*)(key + h * 4);          \
                    const uint32_t s1 = *(const uint32_t*)(key + G::DB + h * 4);  \
                    const aie::vector<uint32_t, 8> w(                             \
                        pairs[s0 & 0xFF], pairs[(s0 >> 8) & 0xFF],                \
                        pairs[(s0 >> 16) & 0xFF], pairs[s0 >> 24],                \
                        pairs[s1 & 0xFF], pairs[(s1 >> 8) & 0xFF],                \
                        pairs[(s1 >> 16) & 0xFF], pairs[s1 >> 24]);               \
                    aie::store_v(out32 + (2 * g + h) * (int)(G::KEYS * G::DB / 2) + \
                                     t * (G::DB / 2), w);                         \
                }                                                                \
            }                                                                    \
        }                                                                        \
    } while (0)

template <class G>
__attribute__((always_inline)) inline void expand_codes(const uint8_t* __restrict codes,
                                                       bf16* __restrict out,
                                                       const uint32_t* __restrict pairs) {
    FLM_TQ4_EXPAND_CODES(G, codes, out, pairs);
}

/// Packed codes -> bf16 in the **V tile layout** `[half][db8][key8][8]`.
///
/// `expand_codes` above writes the K tile, which is what `_attn_qk` walks: it
/// transposes keys 0..7 and 8..15 of one dim block. `attn_fv` does not -- it
/// walks v in half-chunk planes with the key half at `+size_B*colQ`, the
/// layout the V4 memtile's `v_order` produces. Feeding it the K order pairs
/// each output dim block with the wrong source block *and* the wrong key
/// half, which reads as an attenuated, directionless attention output.
#define FLM_TQ4_EXPAND_CODES_V(G, codes, out, pairs)                             \
    do {                                                                         \
        constexpr int DB16 = G::DH / 16;                                          \
        constexpr int HALF32 = G::DH * G::KEYS / 4;   /* words per key half */    \
        uint32_t* out32 = (uint32_t*)out;                                         \
        for (int g = 0; g < DB16; g++) {                                          \
            for (int t = 0; t < G::KEYS; t += 2) {                                \
                const uint8_t* key = codes + g * (G::KEYS * G::DB) + t * G::DB;   \
                const int half = t >> (G::KEYS_LOG2 - 1);                         \
                const int k8 = t & (G::KEYS / 2 - 1);                             \
                for (int h = 0; h < 2; h++) {                                     \
                    const uint32_t s0 = *(const uint32_t*)(key + h * 4);          \
                    const uint32_t s1 = *(const uint32_t*)(key + G::DB + h * 4);  \
                    const aie::vector<uint32_t, 8> w(                             \
                        pairs[s0 & 0xFF], pairs[(s0 >> 8) & 0xFF],                \
                        pairs[(s0 >> 16) & 0xFF], pairs[s0 >> 24],                \
                        pairs[s1 & 0xFF], pairs[(s1 >> 8) & 0xFF],                \
                        pairs[(s1 >> 16) & 0xFF], pairs[s1 >> 24]);               \
                    aie::store_v(out32 + half * HALF32 +                         \
                                     (2 * g + h) * (G::DB * G::DB / 2) +          \
                                     k8 * (G::DB / 2),                           \
                                 w);                                             \
                }                                                                \
            }                                                                    \
        }                                                                        \
    } while (0)

template <class G>
__attribute__((always_inline)) inline void expand_codes_v(const uint8_t* __restrict codes,
                                                         bf16* __restrict out,
                                                         const uint32_t* __restrict pairs) {
    FLM_TQ4_EXPAND_CODES_V(G, codes, out, pairs);
}

#if defined(TQ4_AIE_HAS_RSQRT)
/// Pack one DH-dim bf16 row into DH/2 B of codes + its u16 rms.
/// Mirrors the host `pack_row_k4`: rms of the row, normalise, rotate with
/// `to_domain`, nearest centroid, low nibble = even dim.
#define FLM_TQ4_PACK_ROW_PLANE4(G, row, codes, rms_slot, w, seed, inv_sqrt, cb)   \
    do {                                                                         \
        float ss = 0.0f;                                                         \
        for (int c = 0; c < G::DH; ++c) { w[c] = (float)row[c]; ss += w[c] * w[c]; } \
        const float rms = ss > 0.0f ? 1.0f / flm_rsqrt(ss * (1.0f / (float)(G::DH))) : 0.0f; \
        const float inv = rms > 0.0f ? 1.0f / rms : 0.0f;                         \
        for (int c = 0; c < G::DH; ++c) w[c] *= inv;                              \
        ::flm::tq4::to_domain(w, G::DH, seed, inv_sqrt);                          \
        *rms_slot = ::flm::tq4::rms_to_q16(rms);                                  \
        for (int c = 0; c < G::DH / 2; ++c)                                       \
            codes[c] = (uint8_t)(::flm::tq4::nearest_code(w[2 * c], cb) |         \
                                (::flm::tq4::nearest_code(w[2 * c + 1], cb) << 4)); \
    } while (0)

template <class G>
__attribute__((always_inline)) inline void pack_row_plane4(
    const bf16* row, uint8_t* codes, uint16_t* rms_slot, float* w,
    uint32_t seed, float inv_sqrt, const float* cb) {
    FLM_TQ4_PACK_ROW_PLANE4(G, row, codes, rms_slot, w, seed, inv_sqrt, cb);
}
#endif  // TQ4_AIE_HAS_RSQRT

// ---------------------------------------------------------------------------
// Score / probability rms inserts
// ---------------------------------------------------------------------------

/// Fold the key rms into one head's 16 scores before the softmax: one bf16
/// multiply per score, the same rounding the old per-dimension dequant had.
template <class G>
__attribute__((always_inline)) inline aie::vector<bf16, 16> scale_scores_by_rms(
    aie::vector<bf16, 16> s, const aie::vector<bf16, 16>& rms) {
    return aie::mul(s, rms).template to_vector<bf16>(0);
}

/// Repeat one 8-key rms vector across the query rows of an MMUL A operand.
template <int A>
__attribute__((always_inline)) inline aie::vector<bf16, A> repeat_key_rms(
    aie::vector<bf16, 8> r) {
    if constexpr (A == 128) return aie::concat(r, r, r, r, r, r, r, r, r, r, r, r, r, r, r, r);
    else if constexpr (A == 64) return aie::concat(r, r, r, r, r, r, r, r);
    else if constexpr (A == 32) return aie::concat(r, r, r, r);
    else if constexpr (A == 16) return aie::concat(r, r);
    else return r;
}

/// Fold the key rms into the probability operands before the P*V mmul:
/// S0 is keys 0..7 and S1 keys 8..15 (filter_even/odd take contiguous
/// 8-chunks), each repeated across the query heads.
template <class G, int A>
__attribute__((always_inline)) inline void scale_probs_by_rms(
    aie::vector<bf16, A>& S0, aie::vector<bf16, A>& S1,
    const aie::vector<bf16, 16>& rms) {
    S0 = aie::mul(S0, repeat_key_rms<A>(rms.template extract<8>(0)))
             .template to_vector<bf16>(0);
    S1 = aie::mul(S1, repeat_key_rms<A>(rms.template extract<8>(8)))
             .template to_vector<bf16>(0);
}

// ---------------------------------------------------------------------------
// RoPE geometry
// ---------------------------------------------------------------------------

/// RoPE view of one head. The rotation covers [0, ROTARY_DIM) in NeoX/rotate-
/// half pairs `(i, i + ROTARY_HALF)`; [ROTARY_DIM, DH) is copied through. The
/// codec domain transform is a separate, full-DH WHT (`rotate_row_f32`)
/// applied after the rotation -- see the file comment.
template <int DH_, int ROTARY_DIM_, int VEC = 16>
struct rope_geometry {
    static constexpr int DH = DH_;
    static constexpr int ROTARY_DIM = ROTARY_DIM_;
    static constexpr int ROTARY_HALF = ROTARY_DIM / 2;
    static constexpr int BYPASS = DH - ROTARY_DIM;
    static constexpr int ROTARY_VECS = ROTARY_HALF / VEC;
    static constexpr int BYPASS_VECS = BYPASS / VEC;

    static_assert(ROTARY_DIM > 0 && ROTARY_DIM <= DH, "ROTARY_DIM must be a prefix of DH");
    static_assert(ROTARY_DIM % 2 == 0, "RoPE rotates pairs");
    static_assert(ROTARY_HALF % VEC == 0, "the rotated half must be a whole number of vectors");
    static_assert(BYPASS % VEC == 0, "the bypass tail must be a whole number of vectors");
};

}  // namespace tq4
}  // namespace flm

#endif  // FLM_TQ4_AIE_COMMON_H
