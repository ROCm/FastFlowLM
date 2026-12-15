// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
#include <aie_api/aie.hpp>

using vf = aie::vector<float, 32>;
using vi = aie::vector<int32, 32>;
using accf = aie::accum<accfloat, 32>;

// vadd.f -> vsub.32
extern "C" void m1(const float *restrict a, const float *restrict b, const int32_t *restrict m, int32_t *restrict o) {
  vf e = aie::load_v<32>(a), one = aie::load_v<32>(b);
  vi magic = aie::load_v<32>(m);
  vf d = aie::add(e, one);
  aie::store_v(o, aie::sub(magic, d.cast_to<int32>()));
}

// vsub.32 -> vmul.f (vector x vector)
extern "C" void m2(const float *restrict a, const int32_t *restrict m, const float *restrict c, float *restrict o) {
  vf d = aie::load_v<32>(a), cc = aie::load_v<32>(c);
  vi magic = aie::load_v<32>(m);
  vf r = aie::sub(magic, d.cast_to<int32>()).cast_to<float>();
  aie::store_v(o, aie::mul(r, cc).to_vector<float>());
}

// vmin -> vmax -> vexp2 -> vadd
extern "C" void m3(const float *restrict a, const float *restrict hi, const float *restrict lo, const float *restrict b,
                   float *restrict o) {
  vf t = aie::load_v<32>(a), h = aie::load_v<32>(hi), l = aie::load_v<32>(lo), one = aie::load_v<32>(b);
  t = aie::min(t, h);
  t = aie::max(t, l);
  accf e(::exp2_bf20_hw((v32accfloat)accf(t)));
  aie::store_v(o, aie::add(e, accf(one)).to_vector<float>());
}

// vmul.f -> vmul.f -> vmsc.f -> vmac.f chain
extern "C" void m4(const float *restrict a, const float *restrict b, float *restrict o) {
  vf d = aie::load_v<32>(a), r = aie::load_v<32>(b);
  accf one(aie::broadcast<float, 32>(1.0f));
  accf c = aie::msc(one, d, r);
  vf r1 = aie::mac(accf(r), r, c.to_vector<float>()).to_vector<float>();
  vf c2 = aie::mul(c.to_vector<float>(), c.to_vector<float>()).to_vector<float>();
  aie::store_v(o, aie::mac(accf(r1), r1, c2).to_vector<float>());
}
