// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "bert_fused.h"
// A layer, one element pair a call (bert_fused, Dataflow); the plan is a table, so the core does no divisions.
enum : uint16 { kProject=0,kAttend=1,kNorm=2, kQuantX=1<<11,kQuantQ=1<<12,kFromQ=1<<13 };
static constexpr uint16 plan_entry(int i) {
  if(i<72) return kProject|((i/24+1)%3)<<2|(2*(i%24))<<5|(i==0 ? kQuantX : 0);
  if(i<120) return kAttend|(2*((i-72)%4))<<2|((i-72)/4)<<5;
  if(i<144) return kProject|3<<2|(2*(i-120))<<5|kFromQ|(i==120 ? kQuantQ : 0);
  if(i==144) return kNorm;
  if(i<337) {
    const int r=(i-145)%48;
    return r<24 ? kProject|4<<2|(2*r)<<5|(i==145 ? kQuantX : 0) : kProject|3<<2|(2*(r-24))<<5|kFromQ|(r==24 ? kQuantQ : 0);
  }
  return kNorm;
}
struct Plan {
  uint16 v[kSteps];
  constexpr Plan() : v() { for(int i=0;i<kSteps;++i) v[i]=plan_entry(i); }
};
static constexpr Plan kPlan;

extern "C" void bf_step(const uint8 *a,const uint8 *b,float *x,bfloat16 *q,float *w,float *ml,
                        const bfloat16 *bias,int8 *aq,int32 *pat,uint8 *kv,int32 *st) {
#ifdef BF_STUB
  return;
#endif
  const int i=st[0];
  st[0]=i==kSteps-1 ? 0 : i+1;
  const unsigned e=kPlan.v[i];
  const int op=e&3,kind=(e>>2)&7,j=(e>>5)&63;
  if(e&kQuantX) quant(x,aq,pat,0);
  if(e&kQuantQ) quant(q,(int8*)q,pat+128,1);
  if(op==kProject) {
    const int8 *src=e&kFromQ ? (const int8*)q : aq;
    const int32 *p=e&kFromQ ? pat+128 : pat;
    project((const int8*)a,src,p,x,q,kv,j,kind);
    project((const int8*)b,src,p,x,q,kv,j+1,kind);
  } else if(op==kAttend) {
    attend(q,a,w,ml,bias+kind*256,j,kind,0);
    attend(q,b,w,ml,bias+kind*256+256,j,kind+1,kind==6);
  } else {
    norm(x,(const float *)a);
  }
}
