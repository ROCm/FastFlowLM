// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "bert_wide.h"
// A slot phase, one element pair a call (bert_fused, Wide): phase 0 is K and V, phase 1 the rest of the layer.
enum : uint8 { kProject=0,kAttend=1,kNorm=2,kFirstNorm=3, kQuantX=1,kQuantQ=2,kFromQ=4 };
struct Seg { uint16 start; uint8 op,kind,flags; };
static constexpr int kP=kChunks+kParams,kAtt=BW_HEADS*4*BW_SLOTS,kHeadShift=BW_SLOTS==16 ? 6 : BW_SLOTS==8 ? 5 : BW_SLOTS==4 ? 4 : 3;
// Both phases start with the input LayerNorm's pair, which acts in the first layer only.
static constexpr Seg kSegs0[]={{0,kFirstNorm,0,0},{1,kProject,1,kQuantX},{1+kP,kProject,2,0},{1+2*kP,kNorm,0,0}};
// Phase 1: Q, attention, O, LayerNorm, the FFN groups (a gated group is gate, up, down), LayerNorm.
struct Plan {
  Seg v[20];
  constexpr Plan() : v() {
    int n=0,at=0;
    auto add=[&](uint8 op,uint8 kind,uint8 flags,int length) { v[n++]={(uint16)at,op,kind,flags}; at+=length; };
    add(kFirstNorm,0,0,1);add(kProject,0,kQuantX,kP);add(kAttend,0,0,kAtt);
    add(kProject,3,kFromQ|kQuantQ,kP);add(kNorm,0,0,1);
    for(int g=0;g<4;++g) {
      if(BW_GATE) add(kProject,5,g==0 ? kQuantX : 0,kP);
      add(kProject,4,!BW_GATE && g==0 ? kQuantX : 0,kP);
      add(kProject,3,kFromQ|kQuantQ,kP);
    }
    add(kNorm,0,0,1);
    v[n]={(uint16)at,kNorm,0,0};
  }
};
static constexpr Plan kPlan1;
static constexpr const Seg *kSegs1=kPlan1.v;

// tag = 2 * core + phase; st[0] counts the phase's steps (bws_load resets it), st[3] is the first-layer flag; seg: the core's rows.
extern "C" void bws_step(const uint8 *a,const uint8 *b,float *x,bfloat16 *q,float *w,float *ml,
                         const int32 *seg,bfloat16 *bt,int8 *aq,int32 *pat,uint8 *kv,int32 *st,uint8 *pc,int tag) {
#ifdef BF_STUB
  return;
#endif
  const int i=st[0];
  st[0]=i+1;
  const Seg *segs=tag&1 ? kSegs1 : kSegs0;
  int s=i ? st[4] : 0;
  if(i==segs[s+1].start) ++s;
  st[4]=s;
  const Seg g=segs[s];
  const int r=i-g.start;
  if(r==0 && (g.flags&kQuantX)) quant(x,aq,pat,0);
  if(r==0 && (g.flags&kQuantQ)) quant(q,(int8*)q,pat+128,1);
  if(g.op==kProject) {
    const int8 *src=g.flags&kFromQ ? (const int8*)q : aq;
    if(kParams && r==0) params(a,b,pc);
    else project((const int8*)a,(const int8*)b,src,g.flags&kFromQ ? pat+128 : pat,x,q,kv,pc,r-kParams,g.kind);
  } else if(g.op==kAttend) {
    const int el=2*(r&(4*BW_SLOTS-1));
    bias_element((const int32*)(a+kKeySeg),(const int32*)(a+kPlace+kKeySeg),seg,bt);
    attend(q,a,w,ml,bt,r>>kHeadShift,el,0);
    bias_element((const int32*)(b+kKeySeg),(const int32*)(b+kPlace+kKeySeg),seg,bt);
    attend(q,b,w,ml,bt,r>>kHeadShift,el+1,el==8*BW_SLOTS-2);
  } else if(g.op==kNorm || st[3]) {
    norm(x,(const bfloat16 *)a,(const float *)b);
  }
}
