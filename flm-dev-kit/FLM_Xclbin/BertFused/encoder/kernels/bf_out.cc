// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "bert_fused.h"
// The final states in two packets: half h carries tokens 4h .. 4h + 3, [4][384] fp32.
extern "C" void bf_out(const float *x,uint8 *e,int half) {
#ifdef BF_STUB
  return;
#endif
  float *o=(float *)e;
#pragma clang loop unroll(disable)
  for(int t=0;t<4;++t)
    for(int k=0;k<48;++k) aie::store_v(o+t*384+k*8,aie::load_v<8>(x+k*64+(4*half+t)*8));
}
