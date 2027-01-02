// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "bert_wide.h"
// A slot's new states in two packets, in x's own layout: one packet of bytes, then the rest.
extern "C" void bws_out(const float *x,uint8 *e,int half) {
#ifdef BF_STUB
  return;
#endif
  const float *src=x+half*kPacketFloats;
  float *o=(float *)e;
  const int n=half ? kD*8-kPacketFloats : kPacketFloats;
#pragma clang loop unroll(disable)
  for(int k=0;k<n;k+=64) {
    aie::store_v(o+k,aie::load_v<16>(src+k));aie::store_v(o+k+16,aie::load_v<16>(src+k+16));
    aie::store_v(o+k+32,aie::load_v<16>(src+k+32));aie::store_v(o+k+48,aie::load_v<16>(src+k+48));
  }
}
