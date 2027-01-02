// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "bert_fused.h"
// One element of a slot's state load on stream A: control (slot, first-layer flag, segment IDs), 48 of states, LayerNorm.
extern "C" void bs_load(const uint8 *a,float *x,int32 *seg,int32 *st,int core) {
#ifdef BF_STUB
  return;
#endif
  const int i=st[1];
  st[1]=i==49 ? 0 : i+1;
  if(i==0) {
    const int32 *c=(const int32 *)a;
    st[0]=0;st[2]=c[0];st[3]=c[1];
    AIE_LOOP_MIN_ITERATION_COUNT(32)
    for(int k=0;k<512;k+=16) aie::store_v(seg+k,aie::load_v<16>(c+16+k));
  } else if(i==49) {
    if(st[3]) norm(x,(const float *)a);
  } else {
    const int own=i-1-3*(core&15);
    if(own<0 || own>2) return;
    const float *src=(const float *)a;
    float *dst=x+own*1024;
    AIE_LOOP_MIN_ITERATION_COUNT(16)
    for(int k=0;k<1024;k+=64) {
      aie::store_v(dst+k,aie::load_v<16>(src+k));aie::store_v(dst+k+16,aie::load_v<16>(src+k+16));
      aie::store_v(dst+k+32,aie::load_v<16>(src+k+32));aie::store_v(dst+k+48,aie::load_v<16>(src+k+48));
    }
  }
}
