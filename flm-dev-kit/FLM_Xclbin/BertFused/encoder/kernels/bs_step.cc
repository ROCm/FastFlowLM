// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "bert_fused.h"
// A slot phase, one element pair a call (bert_fused, Slots): phase 0 is K and V, phase 1 the rest of the layer.
enum : uint16 { kProject=0,kAttend=1,kNorm=2, kQuantX=1<<12,kQuantQ=1<<13,kFromQ=1<<14 };
static constexpr int kSteps0=48,kSteps1=338;
static constexpr uint16 entry0(int i) { return kProject|(i/24+1)<<2|(2*(i%24))<<6|(i==0 ? kQuantX : 0); }
static constexpr uint16 entry1(int i) {
  if(i<24) return kProject|0<<2|(2*i)<<6|(i==0 ? kQuantX : 0);
  if(i<120) return kAttend|(2*((i-24)%8))<<2|((i-24)/8)<<6;
  if(i<144) return kProject|3<<2|(2*(i-120))<<6|kFromQ|(i==120 ? kQuantQ : 0);
  if(i==144) return kNorm;
  if(i<337) {
    const int r=(i-145)%48;
    return r<24 ? kProject|4<<2|(2*r)<<6|(i==145 ? kQuantX : 0) : kProject|3<<2|(2*(r-24))<<6|kFromQ|(r==24 ? kQuantQ : 0);
  }
  return kNorm;
}
struct Plan {
  uint16 v[kSteps0+kSteps1];
  constexpr Plan() : v() {
    for(int i=0;i<kSteps0;++i) v[i]=entry0(i);
    for(int i=0;i<kSteps1;++i) v[kSteps0+i]=entry1(i);
  }
};
static constexpr Plan kPlan;

// tag = 2 * core + phase; st[0] counts the phase's steps (bs_load resets it), st[2] is the slot.
extern "C" void bs_step(const uint8 *a,const uint8 *b,float *x,bfloat16 *q,float *w,float *ml,
                        const int32 *seg,bfloat16 *bt,int8 *aq,int32 *pat,uint8 *kv,int32 *st,int tag) {
#ifdef BF_STUB
  return;
#endif
  const int i=st[0];
  st[0]=i+1;
  const unsigned e=kPlan.v[(tag&1 ? kSteps0 : 0)+i];
  const int op=e&3,kind=(e>>2)&15,j=(e>>6)&63;
  if(e&kQuantX) quant(x,aq,pat,0);
  if(e&kQuantQ) quant(q,(int8*)q,pat+128,1);
  if(op==kProject) {
    const int8 *src=e&kFromQ ? (const int8*)q : aq;
    const int32 *p=e&kFromQ ? pat+128 : pat;
    project((const int8*)a,src,p,x,q,kv,j,kind);
    project((const int8*)b,src,p,x,q,kv,j+1,kind);
  } else if(op==kAttend) {
    const int32 *rs=seg+st[2]*256+8*(tag>>1);
    bias_element(seg+kind*32,rs,bt);
    attend(q,a,w,ml,bt,j,kind,0);
    bias_element(seg+kind*32+32,rs,bt);
    attend(q,b,w,ml,bt,j,kind+1,kind==14);
  } else {
    norm(x,(const float *)a);
  }
}
