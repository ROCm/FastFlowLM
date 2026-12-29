// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "aie_array_layout.h"
#include "aie_kernel_utils.h"
#include "model_spec.h"

#ifdef GLOBAL_KVBFP
#ifndef KVBFP_KVH
#error "KVBFP_KVH must be defined as a preprocessor macro (1 or 2)"
#endif
#include "kvbfp_quant.h"

static constexpr unsigned kKVBF_HD = DH;
static constexpr unsigned kKVBF_NH = NUM_ATTN_HEADS;
static constexpr unsigned kKVBF_KVH = NUM_KV_HEADS;
static constexpr unsigned kKVBF_BH = kKVBF_NH / kKVBF_KVH;
static constexpr unsigned kKVBF_BC = kKVBF_HD / 8;
static constexpr unsigned kKVBF_OL = 8 * kKVBF_BH;
#if KVBFP_KVH == 1
static constexpr unsigned kKVBF_MG = 512;
static constexpr unsigned kKVBF_MGN = (kKVBF_BC * kKVBF_OL) / kKVBF_MG;
#endif

extern "C" {
void kvbfp_quant_q_impl(const bf16 *__restrict q_all, uint8_t *__restrict qa, unsigned h0);
void kvbfp_init_impl(float *__restrict oacc, float *__restrict ml);
void kvbfp_block_impl(
    const uint8_t *__restrict e,
    unsigned n,
    const uint8_t *__restrict qa,
    float *__restrict oacc,
    float *__restrict ml
);
void kvbfp_merge_full_impl(const float *__restrict st_south, float *__restrict oacc, float *__restrict ml);
void kvbfp_fin_all_impl(const float *__restrict oacc, const float *__restrict ml, bf16 *__restrict og);
#if KVBFP_KVH == 1
void kvbfp_send_impl(float *__restrict e, const float *__restrict oacc, const float *__restrict ml, int k);
void kvbfp_merge_piece_impl(const float *__restrict e, float *__restrict oacc, float *__restrict ml, int k);
#else
void kvbfp_copy_pair_impl(bf16 *__restrict dst, const bf16 *__restrict src);
#endif
}

#if !defined(KVBFP_PART_CTRL)
namespace {

static constexpr unsigned kHD = kKVBF_HD;
static constexpr unsigned kNH = kKVBF_NH;
static constexpr unsigned kKVH = kKVBF_KVH;
static constexpr unsigned kBH = kKVBF_BH;     // 8 on E2B (1 KV head), 4 on E4B (2 KV heads)
static constexpr unsigned kBC = kKVBF_BC;     // 64 chunks of 8 dims
static constexpr unsigned kRegion = 8 * (kHD + 8);  // 4160 bytes per K or V half of an 8-token block
static constexpr unsigned kOL = kKVBF_OL;     // 64 floats on E2B, 32 floats on E4B
static constexpr float kLog2e = 1.4426950408889634f;
static constexpr int32_t kMInit = -16384;

using acc64f = aie::accum<accfloat, 64>;
using bf64 = aie::vector<bf16, 64>;

template <unsigned N> using vfN = aie::vector<float, N>;
template <unsigned N> using vbN = aie::vector<bf16, N>;
template <unsigned N> using accN = aie::accum<accfloat, N>;

template <unsigned N>
static inline void splitN(const vfN<N> &v, vbN<N> &h, vbN<N> &l) {
    accN<N> a;
    a.from_vector(v);
    h = a.template to_vector<bf16>();
    l = aie::sub(a, h).template to_vector<bf16>();
}

template <unsigned N>
static inline vfN<N> fmulN(const vfN<N> &a, const vfN<N> &b) {
    vbN<N> ah, al, bh, bl;
    splitN<N>(a, ah, al);
    splitN<N>(b, bh, bl);
    accN<N> acc = aie::mul(ah, bh);
    acc = aie::mac(acc, ah, bl);
    acc = aie::mac(acc, al, bh);
    return acc.template to_vector<float>();
}

template <unsigned N>
static inline vfN<N> faddN(const vfN<N> &a, const vfN<N> &b) {
    accN<N> x, y;
    x.from_vector(a);
    y.from_vector(b);
    return aie::add(x, y).template to_vector<float>();
}

template <unsigned N>
static inline vfN<N> fsubN(const vfN<N> &a, const vfN<N> &b) {
    accN<N> x, y;
    x.from_vector(a);
    y.from_vector(b);
    return aie::sub(x, y).template to_vector<float>();
}

template <unsigned N>
__attribute__((noinline)) static vfN<N> vrecipN(const vfN<N> &d) {
    vfN<N> r = aie::inv(d);
    const vfN<N> two = aie::broadcast<float, N>(2.0f);
    r = fmulN<N>(r, fsubN<N>(two, fmulN<N>(d, r)));
    r = fmulN<N>(r, fsubN<N>(two, fmulN<N>(d, r)));
    return r;
}

static inline v64bfp16ebs8 kvb_bfp(const acc64f &a) {
    return ::to_v64bfp16ebs8((v64accfloat)a);
}

static inline v8int8 kvb_exp(uint32_t lo, uint32_t hi) {
    const v2int32 x = {(int)lo, (int)hi};
    return (v8int8)x;
}

static inline v64bfp16ebs8 kvb_tile(const int8_t *m, v8int8 e) {
    v64bfp16ebs8 b;
    b.mantissa = aie::load_v<64>(m);
    b.exponent = e;
    return b;
}

// Quantize local Q heads [h0 .. h0 + kBH - 1] (already QK-normed & RoPE-rotated by rope.cc)
// scaled by kLog2e into 8x8 BFP16 tiles qa[0 .. kBC*72 - 1].
static inline void kvb_quant_q(const bf16 *__restrict q_all, uint8_t *__restrict qa, unsigned h0) {
    aie::set_rounding(aie::rounding_mode::conv_even);
    aie::set_saturation(aie::saturation_mode::saturate);
    int8_t *qm = (int8_t *)qa;
    uint8_t *qx = qa + kBC * 64;
    for (unsigned j = 0; j < kBC * 64; j += 64) {
        aie::store_v(qm + j, aie::zeros<int8, 64>());
    }
    ((uint32_t *)qx)[0] = 0;
    ((uint32_t *)qx)[1] = 0;

    alignas(64) bf16 row[kHD];
    alignas(64) int8_t mt[kHD];
    const bf16 sh = (bf16)kLog2e;
    const bf16 sl = (bf16)(kLog2e - (float)sh);
    for (unsigned r = 0; r < kBH; ++r) {
        const bf16 *qh = q_all + (h0 + r) * kHD;
        for (unsigned j = 0; j < kHD; j += 32) {
            const aie::vector<bf16, 32> qv = aie::load_v<32>(qh + j);
            aie::accum<accfloat, 32> acc = aie::mul(qv, sh);
            acc = aie::mac(acc, qv, sl);
            aie::store_v(row + j, acc.template to_vector<bf16>());
        }
        qx[r] = kvb_quant_row(row, mt);
        for (unsigned c = 0; c < kBC; ++c) {
            ((uint32_t *)(qm + c * 64 + r * 8))[0] = ((const uint32_t *)(mt + c * 8))[0];
            ((uint32_t *)(qm + c * 64 + r * 8))[1] = ((const uint32_t *)(mt + c * 8))[1];
        }
    }
}

static inline void kvb_init_impl(float *__restrict oacc, float *__restrict ml) {
    aie::set_rounding(aie::rounding_mode::conv_even);
    for (unsigned j = 0; j < kBC * kOL; j += 16) {
        aie::store_v(oacc + j, aie::zeros<float, 16>());
    }
    aie::store_v((int32_t *)ml, aie::broadcast<int32_t, 16>(kMInit));
    aie::store_v(ml + 16, aie::zeros<float, 16>());
}

// 2^(x - m) per lane, m an integer.
static inline acc64f kvb_exp2(const acc64f &x, const aie::vector<int16, 64> &m) {
    const bf64 one = aie::broadcast<bf16, 64>(1.f);
    const acc64f t = aie::mac(x, one, aie::broadcast<bf16, 64>(12582912.f));
    const acc64f r = aie::mac(t, one, aie::broadcast<bf16, 64>(-12582912.f));
    const acc64f f = aie::sub(x, r);
    const aie::vector<int16, 64> n = aie::filter_even(t.template to_vector<float>().template cast_to<int16>(), 1);
    aie::accum<acc32, 64> n23;
    n23.from_vector(aie::max(aie::sub(n, m), (int16)-126), 23);
    const bf64 fh = f.template to_vector<bf16>();
    const bf16 c1h = (bf16)0.69328289f, c1l = (bf16)(0.69328289f - (float)c1h);
    acc64f lo = aie::mul(fh, aie::broadcast<bf16, 64>(c1h));
    lo = aie::mac(lo, fh, aie::broadcast<bf16, 64>(c1l));
    lo = aie::mac(lo, one, one);
    acc64f hi = aie::mul(fh, aie::broadcast<bf16, 64>((bf16)0.05500855f));
    hi = aie::mac(hi, one, aie::broadcast<bf16, 64>((bf16)0.24221029f));
    const acc64f pf = aie::mac(lo, aie::mul(fh, fh).template to_vector<bf16>(), hi.template to_vector<bf16>());
    return aie::accum<acc32, 64>(::add((v64acc32)pf.template cast_to<acc32>(), (v64acc32)n23)).template cast_to<accfloat>();
}

// x * 2^d exactly (f holds 2^d as bf16, exact power of two): three bf16 parts carry all 24 bits of x.
template <unsigned N>
static inline aie::vector<float, N> kvb_scale(const aie::vector<float, N> &x, const aie::vector<bf16, N> &f) {
    aie::accum<accfloat, N> w;
    w.from_vector(x);
    const aie::vector<bf16, N> wh = w.template to_vector<bf16>();
    const aie::accum<accfloat, N> rest = aie::sub(w, wh);
    const aie::vector<bf16, N> wm = rest.template to_vector<bf16>();
    const aie::vector<bf16, N> wl = aie::sub(rest, wm).template to_vector<bf16>();
    return aie::mac(aie::mac(aie::mul(wh, f), wm, f), wl, f).template to_vector<float>();
}

template <typename T>
static inline aie::vector<T, 64> kvb_rows(const aie::vector<T, 16> &v) {
    aie::vector<T, 64> o;
    for (unsigned r = 0; r < 8; ++r) {
        o.insert(r, aie::broadcast<T, 8>(v[r]));
    }
    return o;
}

__attribute__((noinline)) static void kvb_block(
    const uint8_t *__restrict e,
    unsigned n,
    const uint8_t *__restrict qa,
    float *__restrict oacc,
    float *__restrict ml
) {
    const int8_t *b = (const int8_t *)e;
    const uint32_t *ekv = (const uint32_t *)(e + kBC * 64);
    const int8_t *qm = (const int8_t *)qa;
    const uint32_t *qx = (const uint32_t *)(qa + kBC * 64);

    uint32_t k0 = 0, k1 = 0;
    alignas(64) float sc[16];
    for (unsigned i = 0; i < 8; ++i) {
        const uint32_t w = ekv[i * 2];
        if (i < 4) {
            k0 |= (w & 0xFFu) << (8 * i);
        } else {
            k1 |= (w & 0xFFu) << (8 * (i - 4));
        }
        const int32_t ev = (int32_t)((w >> 8) & 0xFFu) - 6;  // 2^(Ev - 133) as f32 exponent bits
        ((int32_t *)sc)[i] = (ev < 1 ? 1 : ev) << 23;
    }
    const v8int8 kx = kvb_exp(k0, k1);
    const v8int8 qe8 = kvb_exp(qx[0], qx[1]);

    acc64f s0 = aie::zeros<accfloat, 64>();
    acc64f s1 = s0;
    for (unsigned c = 0; c < kBC; c += 2) {
        s0 = acc64f(::mac_8x8_8x8T(kvb_tile(qm + c * 64, qe8), kvb_tile(b + c * 64, kx), (v64accfloat)s0));
        s1 = acc64f(::mac_8x8_8x8T(kvb_tile(qm + (c + 1) * 64, qe8), kvb_tile(b + (c + 1) * 64, kx), (v64accfloat)s1));
    }
    acc64f sa = aie::add(s0, s1);

    alignas(64) static const int16_t kKey[64] = {
        0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7,
        0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7,
        0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7,
        0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7
    };
    const auto real = aie::lt(aie::load_v<64>(kKey), (int16)n);
    const aie::vector<float, 64> sv = aie::select(aie::broadcast<float, 64>(-16384.f), sa.template to_vector<float>(), real);

    acc64f sx;
    sx.from_vector(sv);
    const bf64 sb = sx.template to_vector<bf16>();
    const aie::vector<bf16, 32> t4 = aie::max(aie::filter_even(sb, 1), aie::filter_odd(sb, 1));
    const aie::vector<bf16, 16> t2 = aie::max(aie::filter_even(t4, 1), aie::filter_odd(t4, 1));
    const aie::vector<bf16, 16> t1 = aie::max(
        aie::concat(aie::filter_even(t2, 1), aie::filter_even(t2, 1)),
        aie::concat(aie::filter_odd(t2, 1), aie::filter_odd(t2, 1))
    );
    aie::vector<int32, 16> next(::bfloat16_to_int((v16bfloat16)t1, 0));
    int32_t *rowmax = (int32_t *)ml;
    const aie::vector<int32, 16> prev = aie::load_v<16>(rowmax);
    next = aie::max(next, prev);
    aie::vector<float, 16> l = aie::load_v<16>(ml + 16);
    if (aie::reduce_max(aie::sub(next, prev)) > 0) {
        const aie::vector<float, 16> rf =
            aie::upshift(aie::max(aie::add(aie::sub(prev, next), (int32)127), (int32)0), 23).template cast_to<float>();
        acc64f fa;
        fa.from_vector(kvb_rows<float>(rf));
        aie::accum<accfloat, 16> r16;
        r16.from_vector(rf);
        l = kvb_scale<16>(l, r16.template to_vector<bf16>());
        const aie::vector<bf16, kOL> fo = fa.template to_vector<bf16>().template extract<kOL>(0);
        for (unsigned c = 0; c < kBC; ++c) {
            aie::store_v(oacc + c * kOL, kvb_scale<kOL>(aie::load_v<kOL>(oacc + c * kOL), fo));
        }
    }
    aie::store_v(rowmax, next);

    aie::vector<int16, 64> rowm;
    for (unsigned r = 0; r < 8; ++r) {
        rowm.insert(r, aie::broadcast<int16, 8>((int16)next[r]));
    }
    const bf64 p = aie::select(aie::zeros<bf16, 64>(), kvb_exp2(sx, rowm).template to_vector<bf16>(), real);
    {
        acc64f pa;
        pa.from_vector(p);
        const aie::vector<float, 64> pf = pa.template to_vector<float>();
        const aie::vector<float, 32> a = faddN<32>(aie::filter_even(pf, 1), aie::filter_odd(pf, 1));
        const aie::vector<float, 16> b2 = faddN<16>(aie::filter_even(a, 1), aie::filter_odd(a, 1));
        const aie::vector<float, 16> rs = faddN<16>(
            aie::concat(aie::filter_even(b2, 1), aie::filter_even(b2, 1)),
            aie::concat(aie::filter_odd(b2, 1), aie::filter_odd(b2, 1))
        );
        l = faddN<16>(l, rs);
    }
    aie::store_v(ml + 16, l);

    const aie::vector<float, 8> s8 = aie::load_v<8>(sc);
    const bf64 scb = aie::accum<accfloat, 64>(aie::concat(aie::concat(s8, s8, s8, s8), aie::concat(s8, s8, s8, s8)))
                         .template to_vector<bf16>();
    const v64bfp16ebs8 pp = kvb_bfp(aie::mul(p, scb));
    const v8int8 vx = kvb_exp(0x85858585u, 0x85858585u);
    const int8_t *vb = b + kRegion;
    const auto pv = [&](unsigned c) {
        v64bfp16ebs8 bt;
        bt.mantissa = aie::transpose(aie::vector<int8, 64>(aie::load_v<64>(vb + c * 64)), 8, 8);
        bt.exponent = vx;
        aie::vector<float, 64> o0 = aie::zeros<float, 64>();
        o0.insert(0, aie::load_v<kOL>(oacc + c * kOL));
        acc64f o;
        o.from_vector(o0);
        return acc64f(::mac_8x8_8x8T(pp, bt, (v64accfloat)o));
    };
    for (unsigned c = 0; c < kBC; c += 4) {
        const acc64f o0 = pv(c), o1 = pv(c + 1), o2 = pv(c + 2), o3 = pv(c + 3);
        aie::store_v(oacc + c * kOL, o0.template to_vector<float>().template extract<kOL>(0));
        aie::store_v(oacc + (c + 1) * kOL, o1.template to_vector<float>().template extract<kOL>(0));
        aie::store_v(oacc + (c + 2) * kOL, o2.template to_vector<float>().template extract<kOL>(0));
        aie::store_v(oacc + (c + 3) * kOL, o3.template to_vector<float>().template extract<kOL>(0));
    }
}

static inline aie::vector<float, 16> kvb_pow2(const aie::vector<int32, 16> &d) {
    return aie::upshift(aie::max(aie::add(d, (int32)127), (int32)0), 23).template cast_to<float>();
}

// Merge south neighbor's full [ml(32) | oacc(kBC*kOL)] buffer directly in L1.
static inline void kvb_merge_full(const float *__restrict st_south, float *__restrict oacc, float *__restrict ml) {
    aie::set_rounding(aie::rounding_mode::conv_even);
    const aie::vector<int32, 16> ma = aie::load_v<16>((const int32_t *)ml);
    const aie::vector<int32, 16> mb = aie::load_v<16>((const int32_t *)st_south);
    const aie::vector<int32, 16> m = aie::max(ma, mb);
    const aie::vector<float, 16> fa = kvb_pow2(aie::sub(ma, m));
    const aie::vector<float, 16> fb = kvb_pow2(aie::sub(mb, m));
    alignas(64) float fal[kOL], fbl[kOL];
    for (unsigned h = 0; h < kBH; ++h) {
        aie::store_v(fal + 8 * h, aie::broadcast<float, 8>(fa[h]));
        aie::store_v(fbl + 8 * h, aie::broadcast<float, 8>(fb[h]));
    }
    const float *__restrict ob = st_south + 32;
    for (unsigned j = 0; j < kBC * kOL; j += kOL) {
        for (unsigned i = 0; i < kOL; i += 16) {
            float *o = oacc + j + i;
            aie::store_v(o, faddN<16>(
                fmulN<16>(aie::load_v<16>(o), aie::load_v<16>(fal + i)),
                fmulN<16>(aie::load_v<16>(ob + j + i), aie::load_v<16>(fbl + i))
            ));
        }
    }
    const aie::vector<float, 16> l =
        faddN<16>(fmulN<16>(aie::load_v<16>(ml + 16), fa), fmulN<16>(aie::load_v<16>(st_south + 16), fb));
    aie::store_v((int32_t *)ml, m);
    aie::store_v(ml + 16, l);
}

// Normalize kBH local heads into head-major bf16 [kBH][kHD].
static inline void kvb_fin_all_impl(const float *__restrict oacc, const float *__restrict ml, bf16 *__restrict og) {
    aie::set_rounding(aie::rounding_mode::conv_even);
    const aie::vector<float, 16> l = aie::max(aie::load_v<16>(ml + 16), aie::broadcast<float, 16>(1e-30f));
    const aie::vector<float, 16> inv = vrecipN<16>(l);
    for (unsigned h = 0; h < kBH; ++h) {
        const aie::vector<float, 16> f = aie::broadcast<float, 16>(inv[h]);
        for (unsigned c = 0; c < kBC; c += 2) {
            const aie::vector<float, 16> x = aie::concat(
                aie::load_v<8>(oacc + c * kOL + 8 * h),
                aie::load_v<8>(oacc + (c + 1) * kOL + 8 * h)
            );
            aie::accum<accfloat, 16> y;
            y.from_vector(fmulN<16>(x, f));
            aie::store_v(og + h * kHD + c * 8, y.template to_vector<bf16>());
        }
    }
}

#if KVBFP_KVH == 1
static constexpr unsigned kMG = 512;
static constexpr unsigned kMGN = (kBC * kOL) / kMG;  // 8 pieces of 512 floats

static inline void kvb_send_impl(float *__restrict e, const float *__restrict oacc, const float *__restrict ml, int k) {
    aie::store_v(e, aie::load_v<16>(ml));
    aie::store_v(e + 16, aie::load_v<16>(ml + 16));
    for (unsigned j = 0; j < kMG; j += 16) {
        aie::store_v(e + 32 + j, aie::load_v<16>(oacc + k * kMG + j));
    }
}

static inline void kvb_merge_impl(const float *__restrict e, float *__restrict oacc, float *__restrict ml, int k) {
    aie::set_rounding(aie::rounding_mode::conv_even);
    const aie::vector<int32, 16> ma = aie::load_v<16>((const int32_t *)ml);
    const aie::vector<int32, 16> mb = aie::load_v<16>((const int32_t *)e);
    const aie::vector<int32, 16> m = aie::max(ma, mb);
    const aie::vector<float, 16> fa = kvb_pow2(aie::sub(ma, m));
    const aie::vector<float, 16> fb = kvb_pow2(aie::sub(mb, m));
    alignas(64) float fal[kOL], fbl[kOL];
    for (unsigned h = 0; h < kBH; ++h) {
        aie::store_v(fal + 8 * h, aie::broadcast<float, 8>(fa[h]));
        aie::store_v(fbl + 8 * h, aie::broadcast<float, 8>(fb[h]));
    }
    for (unsigned j = 0; j < kMG; j += kOL) {
        for (unsigned i = 0; i < kOL; i += 16) {
            float *o = oacc + k * kMG + j + i;
            aie::store_v(o, faddN<16>(
                fmulN<16>(aie::load_v<16>(o), aie::load_v<16>(fal + i)),
                fmulN<16>(aie::load_v<16>(e + 32 + j + i), aie::load_v<16>(fbl + i))
            ));
        }
    }
    if (k == (int)kMGN - 1) {
        const aie::vector<float, 16> l =
            faddN<16>(fmulN<16>(aie::load_v<16>(ml + 16), fa), fmulN<16>(aie::load_v<16>(e + 16), fb));
        aie::store_v((int32_t *)ml, m);
        aie::store_v(ml + 16, l);
    }
}
#endif

}  // namespace

extern "C" {

void kvbfp_quant_q_impl(const bf16 *__restrict q_all, uint8_t *__restrict qa, unsigned h0) {
    kvb_quant_q(q_all, qa, h0);
}

void kvbfp_init_impl(float *__restrict oacc, float *__restrict ml) {
    kvb_init_impl(oacc, ml);
}

void kvbfp_block_impl(
    const uint8_t *__restrict e,
    unsigned n,
    const uint8_t *__restrict qa,
    float *__restrict oacc,
    float *__restrict ml
) {
    kvb_block(e, n, qa, oacc, ml);
}

void kvbfp_merge_full_impl(const float *__restrict st_south, float *__restrict oacc, float *__restrict ml) {
    kvb_merge_full(st_south, oacc, ml);
}

void kvbfp_fin_all_impl(const float *__restrict oacc, const float *__restrict ml, bf16 *__restrict og) {
    kvb_fin_all_impl(oacc, ml, og);
}

#if KVBFP_KVH == 1
void kvbfp_send_impl(float *__restrict e, const float *__restrict oacc, const float *__restrict ml, int k) {
    kvb_send_impl(e, oacc, ml, k);
}

void kvbfp_merge_piece_impl(const float *__restrict e, float *__restrict oacc, float *__restrict ml, int k) {
    kvb_merge_impl(e, oacc, ml, k);
}
#else
void kvbfp_copy_pair_impl(bf16 *__restrict dst, const bf16 *__restrict src) {
    copy_bf16_to_bf16<kBH * kHD>(dst, src);
}
#endif

}  // extern "C"
#endif  // !defined(KVBFP_PART_CTRL)

#if !defined(KVBFP_PART_MATH)
namespace {

// Lock IDs on south tiles (CT[0][2] and CT[2][4])
static constexpr int s_q_prod_lock  = 0;
static constexpr int s_q_cons_lock  = 1;
static constexpr int s_kv_prod_lock = 2;
static constexpr int s_kv_cons_lock = 3;
static constexpr int s_qa_prod_lock = 4;
static constexpr int s_qa_cons_lock = 5;
static constexpr int s_st_prod_lock = 6;
static constexpr int s_st_cons_lock = 7;

// Lock IDs on north_a (CT[1][2])
static constexpr int na_o_prod_lock    = 0;
static constexpr int na_o_cons_lock    = 1;
static constexpr int na_kv_prod_lock   = 2;
static constexpr int na_kv_cons_lock   = 3;
static constexpr int na_pair_prod_lock = 4;
static constexpr int na_pair_cons_lock = 5;

// Lock IDs on north_b (CT[3][4])
static constexpr int nb_pair_prod_lock = 0;
static constexpr int nb_pair_cons_lock = 1;
static constexpr int nb_kv_prod_lock   = 2;
static constexpr int nb_kv_cons_lock   = 3;

static inline void run_south(
    const bf16 *__restrict q_buf,
    const uint8_t *__restrict kv_0,
    const uint8_t *__restrict kv_1,
    uint8_t *__restrict qa_shared,
    float *__restrict st_shared,
    const volatile int *__restrict L,
    bool &is_kv_ping,
    unsigned h0
) {
    _lock_acquire(s_q_cons_lock);
    const uint32_t ctl = (uint32_t)L[0];
    const int nblk = (int)(ctl & 0xFFFFFFu);
    const unsigned tail_n = (unsigned)(ctl >> 24);

    _lock_acquire(s_qa_prod_lock);
    kvbfp_quant_q_impl(q_buf, qa_shared, h0);
    _lock_release(s_q_prod_lock);
    _lock_release(s_qa_cons_lock);

    _lock_acquire(s_st_prod_lock);
    float *st_ml = st_shared;
    float *st_oacc = st_shared + 32;
    kvbfp_init_impl(st_oacc, st_ml);

    for (AIE_LOCK_LOOP_CTR b = 0; b < nblk; ++b) {
        _lock_acquire(s_kv_cons_lock);
        is_kv_ping = !is_kv_ping;
        const uint8_t *blk = is_kv_ping ? kv_0 : kv_1;
        const unsigned valid = (b == nblk - 1) ? tail_n : 8u;
        kvbfp_block_impl(blk, valid, qa_shared, st_oacc, st_ml);
        _lock_release(s_kv_prod_lock);
    }
    _lock_release(s_st_cons_lock);
}

}  // namespace

extern "C" {

void attn_kvbfp_south_a(
    bf16 *__restrict q_buf,
    uint8_t *__restrict kv_0,
    uint8_t *__restrict kv_1,
    uint8_t *__restrict qa_shared,
    float *__restrict st_shared,
    int *__restrict L
) {
    AIE_PERSIST_ZERO static bool is_kv_ping = false;
    run_south(q_buf, kv_0, kv_1, qa_shared, st_shared, L, is_kv_ping, 0u);
}

void attn_kvbfp_south_b(
    bf16 *__restrict q_buf,
    uint8_t *__restrict kv_0,
    uint8_t *__restrict kv_1,
    uint8_t *__restrict qa_shared,
    float *__restrict st_shared,
    int *__restrict L
) {
    AIE_PERSIST_ZERO static bool is_kv_ping = false;
#if KVBFP_KVH == 1
    run_south(q_buf, kv_0, kv_1, qa_shared, st_shared, L, is_kv_ping, 0u);
#else
    run_south(q_buf, kv_0, kv_1, qa_shared, st_shared, L, is_kv_ping, 4u);
#endif
}

#if KVBFP_KVH == 1
void attn_kvbfp_north_b(
    uint8_t *__restrict kv_0,
    uint8_t *__restrict kv_1,
    const uint8_t *__restrict qa_shared,
    const float *__restrict st_shared,
    float *__restrict state_buf,
    float *__restrict pair_0,
    float *__restrict pair_1,
    int *__restrict L
) {
    AIE_PERSIST_ZERO static bool is_kv_ping = false;
    AIE_PERSIST_ZERO static bool is_pair_ping = false;

    _down_lock_acquire(s_qa_cons_lock);
    const uint32_t ctl = (uint32_t)((const volatile int *)L)[0];
    const int nblk = (int)(ctl & 0xFFFFFFu);
    const unsigned tail_n = (unsigned)(ctl >> 24);

    float *ml = state_buf;
    float *oacc = state_buf + 32;
    kvbfp_init_impl(oacc, ml);

    for (AIE_LOCK_LOOP_CTR b = 0; b < nblk; ++b) {
        _lock_acquire(nb_kv_cons_lock);
        is_kv_ping = !is_kv_ping;
        const uint8_t *blk = is_kv_ping ? kv_0 : kv_1;
        const unsigned valid = (b == nblk - 1) ? tail_n : 8u;
        kvbfp_block_impl(blk, valid, qa_shared, oacc, ml);
        _lock_release(nb_kv_prod_lock);
    }
    _down_lock_release(s_qa_prod_lock);

    _down_lock_acquire(s_st_cons_lock);
    kvbfp_merge_full_impl(st_shared, oacc, ml);
    _down_lock_release(s_st_prod_lock);

    for (AIE_LOCK_LOOP_CTR k = 0; k < (int)kKVBF_MGN; ++k) {
        _lock_acquire(nb_pair_prod_lock);
        is_pair_ping = !is_pair_ping;
        float *p = is_pair_ping ? pair_0 : pair_1;
        kvbfp_send_impl(p, oacc, ml, k);
        _lock_release(nb_pair_cons_lock);
    }
}

void attn_kvbfp_north_a(
    uint8_t *__restrict kv_0,
    uint8_t *__restrict kv_1,
    const uint8_t *__restrict qa_shared,
    const float *__restrict st_shared,
    float *__restrict state_buf,
    const float *__restrict pair_0,
    const float *__restrict pair_1,
    bf16 *__restrict o_buf,
    int *__restrict L
) {
    AIE_PERSIST_ZERO static bool is_kv_ping = false;
    AIE_PERSIST_ZERO static bool is_pair_ping = false;

    _down_lock_acquire(s_qa_cons_lock);
    const uint32_t ctl = (uint32_t)((const volatile int *)L)[0];
    const int nblk = (int)(ctl & 0xFFFFFFu);
    const unsigned tail_n = (unsigned)(ctl >> 24);

    float *ml = state_buf;
    float *oacc = state_buf + 32;
    kvbfp_init_impl(oacc, ml);

    for (AIE_LOCK_LOOP_CTR b = 0; b < nblk; ++b) {
        _lock_acquire(na_kv_cons_lock);
        is_kv_ping = !is_kv_ping;
        const uint8_t *blk = is_kv_ping ? kv_0 : kv_1;
        const unsigned valid = (b == nblk - 1) ? tail_n : 8u;
        kvbfp_block_impl(blk, valid, qa_shared, oacc, ml);
        _lock_release(na_kv_prod_lock);
    }
    _down_lock_release(s_qa_prod_lock);

    _down_lock_acquire(s_st_cons_lock);
    kvbfp_merge_full_impl(st_shared, oacc, ml);
    _down_lock_release(s_st_prod_lock);

    for (AIE_LOCK_LOOP_CTR k = 0; k < (int)kKVBF_MGN; ++k) {
        _lock_acquire(na_pair_cons_lock);
        is_pair_ping = !is_pair_ping;
        const float *p = is_pair_ping ? pair_0 : pair_1;
        kvbfp_merge_piece_impl(p, oacc, ml, k);
        _lock_release(na_pair_prod_lock);
    }

    _lock_acquire(na_o_prod_lock, O_DOWN_REPEATS);
    kvbfp_fin_all_impl(oacc, ml, o_buf);
    _lock_release(na_o_cons_lock, O_DOWN_REPEATS);
}

#else  // KVBFP_KVH == 2 (E4B)

void attn_kvbfp_north_b(
    uint8_t *__restrict kv_0,
    uint8_t *__restrict kv_1,
    const uint8_t *__restrict qa_shared,
    const float *__restrict st_shared,
    float *__restrict state_buf,
    bf16 *__restrict pair_out,
    int *__restrict L
) {
    AIE_PERSIST_ZERO static bool is_kv_ping = false;

    _down_lock_acquire(s_qa_cons_lock);
    const uint32_t ctl = (uint32_t)((const volatile int *)L)[0];
    const int nblk = (int)(ctl & 0xFFFFFFu);
    const unsigned tail_n = (unsigned)(ctl >> 24);

    float *ml = state_buf;
    float *oacc = state_buf + 32;
    kvbfp_init_impl(oacc, ml);

    for (AIE_LOCK_LOOP_CTR b = 0; b < nblk; ++b) {
        _lock_acquire(nb_kv_cons_lock);
        is_kv_ping = !is_kv_ping;
        const uint8_t *blk = is_kv_ping ? kv_0 : kv_1;
        const unsigned valid = (b == nblk - 1) ? tail_n : 8u;
        kvbfp_block_impl(blk, valid, qa_shared, oacc, ml);
        _lock_release(nb_kv_prod_lock);
    }
    _down_lock_release(s_qa_prod_lock);

    _down_lock_acquire(s_st_cons_lock);
    kvbfp_merge_full_impl(st_shared, oacc, ml);
    _down_lock_release(s_st_prod_lock);

    _lock_acquire(nb_pair_prod_lock);
    kvbfp_fin_all_impl(oacc, ml, pair_out);
    _lock_release(nb_pair_cons_lock);
}

void attn_kvbfp_north_a(
    uint8_t *__restrict kv_0,
    uint8_t *__restrict kv_1,
    const uint8_t *__restrict qa_shared,
    const float *__restrict st_shared,
    float *__restrict state_buf,
    const bf16 *__restrict pair_in,
    bf16 *__restrict o_buf,
    int *__restrict L
) {
    AIE_PERSIST_ZERO static bool is_kv_ping = false;

    _down_lock_acquire(s_qa_cons_lock);
    const uint32_t ctl = (uint32_t)((const volatile int *)L)[0];
    const int nblk = (int)(ctl & 0xFFFFFFu);
    const unsigned tail_n = (unsigned)(ctl >> 24);

    float *ml = state_buf;
    float *oacc = state_buf + 32;
    kvbfp_init_impl(oacc, ml);

    for (AIE_LOCK_LOOP_CTR b = 0; b < nblk; ++b) {
        _lock_acquire(na_kv_cons_lock);
        is_kv_ping = !is_kv_ping;
        const uint8_t *blk = is_kv_ping ? kv_0 : kv_1;
        const unsigned valid = (b == nblk - 1) ? tail_n : 8u;
        kvbfp_block_impl(blk, valid, qa_shared, oacc, ml);
        _lock_release(na_kv_prod_lock);
    }
    _down_lock_release(s_qa_prod_lock);

    _down_lock_acquire(s_st_cons_lock);
    kvbfp_merge_full_impl(st_shared, oacc, ml);
    _down_lock_release(s_st_prod_lock);

    _lock_acquire(na_o_prod_lock, O_DOWN_REPEATS);
    kvbfp_fin_all_impl(oacc, ml, o_buf);
    _lock_acquire(na_pair_cons_lock);
    kvbfp_copy_pair_impl(o_buf + kKVBF_BH * kKVBF_HD, pair_in);
    _lock_release(na_pair_prod_lock);
    _lock_release(na_o_cons_lock, O_DOWN_REPEATS);
}

#endif  // KVBFP_KVH

}  // extern "C"
#endif  // !defined(KVBFP_PART_MATH)

#endif  // GLOBAL_KVBFP
