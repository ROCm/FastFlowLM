// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "bert_wide.h"
// One element of a slot's state load on stream A: control (slot, flag, the slot's segment IDs), states, rotary tables, a spare.
extern "C" void bws_load(const uint8 *a,float *x,int32 *seg,int32 *st,uint8 *aux,int core) {
#ifdef BF_STUB
  return;
#endif
  const int i=st[1],states=kD/16,last=1+states+(BW_ROPE ? 8 : 0);
  st[1]=i==last ? 0 : i+1;
  if(i==0) {
    const int32 *c=(const int32 *)a;
    st[0]=0;st[2]=c[0];st[3]=c[1];
    aie::store_v(seg,aie::load_v<8>(c+16+8*core));
  } else if(i>states) {
    if(i==last || i-1-states!=(core&7)) return;
    AIE_LOOP_MIN_ITERATION_COUNT(64)
    for(int k=0;k<4096;k+=64) aie::store_v(aux+kAuxRope+k,aie::load_v<64>(a+k));
  } else {
    const int own=i-1-(kD/128)*(core&7);
    if(own<0 || own>=kD/128) return;
    const float *src=(const float *)a;
    float *dst=x+own*1024;
    AIE_LOOP_MIN_ITERATION_COUNT(16)
    for(int k=0;k<1024;k+=64) {
      aie::store_v(dst+k,aie::load_v<16>(src+k));aie::store_v(dst+k+16,aie::load_v<16>(src+k+16));
      aie::store_v(dst+k+32,aie::load_v<16>(src+k+32));aie::store_v(dst+k+48,aie::load_v<16>(src+k+48));
    }
  }
}
