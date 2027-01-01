// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "bert_fused.h"
// The dispatch preamble, one element pair a call: mask, input states, input LayerNorm (bert_fused).
extern "C" void bf_pre(const uint8 *a,const uint8 *b,float *x,bfloat16 *bias,int32 *st,int core) {
#ifdef BF_STUB
  return;
#endif
  const int i=st[1];
  st[1]=i==kPreamble-1 ? 0 : i+1;
  if(i==0) {
    st[0]=0;
    for(int el=0;el<8;++el) bias_element((const int32 *)a+el*32,(const int32 *)a+8*core,bias+el*256);
  } else if(i==kPreamble-1) {
    norm(x,(const float *)a);
  } else {
    for(int p=0;p<4;++p) {
      const int own=4*(i-1)+p-6*(core&15);
      if(own<0 || own>5) continue;
      const float *src=(const float *)(p<2 ? a+p*2048 : b+(p-2)*2048);
      float *dst=x+own*512;
      AIE_LOOP_MIN_ITERATION_COUNT(8)
      for(int k=0;k<512;k+=64) {
        aie::store_v(dst+k,aie::load_v<16>(src+k));aie::store_v(dst+k+16,aie::load_v<16>(src+k+16));
        aie::store_v(dst+k+32,aie::load_v<16>(src+k+32));aie::store_v(dst+k+48,aie::load_v<16>(src+k+48));
      }
    }
  }
}
