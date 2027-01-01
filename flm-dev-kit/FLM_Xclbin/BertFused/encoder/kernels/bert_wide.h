// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
// Wide BERT layers (width 768 or 1024, heads of 64) on 16 cores, eight token rows a core; see bert_fused, Wide.
#include "vecmath.h"
#ifndef BW_D
#define BW_D 768
#endif
#ifndef BW_HEADS
#define BW_HEADS 12
#endif
// Geometry: chunks of 8 channels, a head's chunks, a packet's K blocks in its first element (bert_wide.py).
static constexpr int kD=BW_D,kChunks=kD/8,kHeadChunks=8,kBlocksA=64,kStatePairs=kD/32;
#ifndef BW_ROPE
#define BW_ROPE 0
#endif
#ifndef BW_GATE
#define BW_GATE 0
#endif
// At width 1024 a packet fills its pair, so a projection starts with a pair of its biases and scales.
static constexpr int kParams=BW_D==1024,kPacketFloats=BW_HEADS*288;
// The core's aux buffer: the width-1024 cache, the rotary table and its parked chunks, the gate's activations.
static constexpr int kAuxRope=kParams ? 6144 : 0,kAuxPark=kAuxRope+(BW_ROPE ? 4096 : 0),kAuxGate=kAuxPark+(BW_ROPE ? 1024 : 0);
// A head's K/V in a core's output packet: K, V, their exponents; a producer's place in a K/V element.
static constexpr int kVOff=kHeadChunks*64,kKExp=2*kVOff,kVExp=kKExp+kHeadChunks*8,kHeadBytes=kVExp+kHeadChunks*8,kPlace=2048;
// Attention work (floats): outputs, row sums, scores of two producers, queries and probabilities as bfp16.
static constexpr int kSums=kHeadChunks*64,kScores=kSums+64,kQm=kScores+128,kPm=kQm+kHeadChunks*18;
using acc64i = aie::accum<acc32,64>;
using acc64f = aie::accum<accfloat,64>;
using bf64 = aie::vector<bfloat16,64>;
static inline v64bfp16ebs8 bfp64(const acc64f &a) { return ::to_v64bfp16ebs8((v64accfloat)a); }
static inline acc64f ups64(bf64 v) { acc64f a; a.from_vector(v); return a; }
// 8 per-token values -> [t][8]; 8 per-channel values -> [t][8] (the same 8 for every token).
static inline aie::vector<float,64> rows8(const float *p) {
  return aie::concat(aie::concat(aie::broadcast<float,8>(p[0]),aie::broadcast<float,8>(p[1]),
                                 aie::broadcast<float,8>(p[2]),aie::broadcast<float,8>(p[3])),
                     aie::concat(aie::broadcast<float,8>(p[4]),aie::broadcast<float,8>(p[5]),
                                 aie::broadcast<float,8>(p[6]),aie::broadcast<float,8>(p[7])));
}
static inline aie::vector<float,64> rep8(const float *p) {
  const auto v=aie::load_v<8>(p);
  return aie::concat(aie::concat(v,v,v,v),aie::concat(v,v,v,v));
}
static inline bf64 rep8b(const bfloat16 *p) {
  const auto v=aie::load_v<8>(p);
  return aie::concat(aie::concat(v,v,v,v),aie::concat(v,v,v,v));
}
// bfp16 operands kept in memory as their two parts: 64 mantissa bytes, 8 exponent bytes.
static inline void store_bfp(int8 *m,uint32 *e,const v64bfp16ebs8 &b) {
  aie::store_v(m,aie::vector<int8,64>(b.mantissa));
  const v2int32 x=(v2int32)b.exponent;
  e[0]=x[0];e[1]=x[1];
}
static inline v64bfp16ebs8 load_bfp(const int8 *m,const uint32 *e) {
  v64bfp16ebs8 b;
  b.mantissa=aie::load_v<64>(m);
  const v2int32 x={(int)e[0],(int)e[1]};
  b.exponent=(v8int8)x;
  return b;
}

// 16-bit activation codes per token as two int8 digits, and the epilogue patterns (bert_fused, Codes).
template <typename T>
static inline void quant_codes(const T *a,int8 *q,acc64f mf,acc64i mi) {
  AIE_LOOP_MIN_ITERATION_COUNT(48)
  for(int kb=0;kb<kChunks;++kb) {
    acc64f x;
    x.from_vector(aie::load_v<64>(a+kb*64));
    const acc64i c(::sub((v64acc32)aie::add(x,mf).template cast_to<acc32>(),(v64acc32)mi));
    const aie::vector<int8,64> hi=c.template to_vector<int8>(8);
    acc64i h;
    h.from_vector(hi,8);
    aie::store_v(q+kb*128,hi);
    aie::store_v(q+kb*128+64,acc64i(::sub((v64acc32)c,(v64acc32)h)).template to_vector<int8>());
  }
}
inline __attribute__((noinline)) void quant(const void *a,int8 *q,int32 *pat,int isbf) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);
  alignas(64) int32 tmp[64];
  if(isbf) {
    aie::vector<int16,64> mx=aie::zeros<int16,64>();
    AIE_LOOP_MIN_ITERATION_COUNT(48)
    for(int kb=0;kb<kChunks;++kb) mx=aie::max(mx,aie::bit_and((int16)0x7fff,aie::load_v<64>((const int16*)a+kb*64)));
    aie::store_v(tmp,aie::upshift(mx.unpack(),16));
  } else {
    aie::vector<int32,64> mx=aie::zeros<int32,64>();
    AIE_LOOP_MIN_ITERATION_COUNT(48)
    for(int kb=0;kb<kChunks;++kb) mx=aie::max(mx,aie::bit_and((int32)0x7fffffff,aie::load_v<64>((const int32*)a+kb*64)));
    aie::store_v(tmp,mx);
  }
  for(int t=0;t<8;++t) {
    int32 bits=aie::reduce_max(aie::load_v<8>(tmp+t*8));
    bits=bits>0x3727c5ac?bits:0x3727c5ac;                     // 1e-5f
    const int32 e=(bits>>23)-141+((bits&0x7fffff)>0x7e0000);
    const int32 m=(e+150)*(1<<23)+0x400000;                    // 1.5 * 2^(23+e)
    aie::store_v(pat+t*8,aie::broadcast<int32,8>(m));
    aie::store_v(pat+64+t*8,aie::broadcast<int32,8>(m+(8<<23)));
  }
  const aie::vector<int32,64> mv=aie::load_v<64>(pat);
  acc64f mf;
  mf.from_vector(mv.cast_to<float>());
  const acc64i mi(mv);
  if(isbf) quant_codes((const bfloat16*)a,q,mf,mi);
  else quant_codes((const float*)a,q,mf,mi);
}

#if BW_GATE==1
#include "silu_lut.h"
#else
#include "gelu_lut.h"
#endif
// erf GELU by a 128-piece table: linear_approx without its delay line, which Peano spills at each call.
static inline v16accfloat gelu16_acc(v16bfloat16 x) {
  const int8 *ab=(const int8*)gelu_lut_ab+(kGeluPieces/2)*16,*cd=(const int8*)gelu_lut_cd+(kGeluPieces/2)*16;
  v16int32 idx=::bfloat16_to_int(x,kGeluShift);
  idx=::min(::max(idx,::broadcast_to_v16int32(-(int)(kGeluPieces/2)*16)),::broadcast_to_v16int32((int)(kGeluPieces/2)*16-1));
  v32bfloat16 c0,c1;
  ::load_lut_2x_float(ab,cd,idx,c0,c1);
  v32accfloat acc=::set_v32accfloat(1,(v16accfloat)::shuffle(c0,c1,T32_16x2_hi));
  acc=::mac_elem_32(::shuffle(c0,c1,T16_16x4_lo),::set_v32bfloat16(1,x),acc);
  return ::extract_v16accfloat(acc,1);
}
static inline v16bfloat16 gelu16(v16bfloat16 x) {
  return ::to_v16bfloat16(gelu16_acc(x));
}
static inline bf64 gelu64(acc64f y) {
  const bf64 x=y.to_vector<bfloat16>();
  return aie::concat(aie::vector<bfloat16,16>(gelu16(x.extract<16>(0))),aie::vector<bfloat16,16>(gelu16(x.extract<16>(1))),
                     aie::vector<bfloat16,16>(gelu16(x.extract<16>(2))),aie::vector<bfloat16,16>(gelu16(x.extract<16>(3))));
}

static constexpr int kPreamble=2+kStatePairs+(BW_ROPE ? 4 : 0);
// A projection's biases (fp32 [packet][8]) and scales (bf16, at byte 4096) into the core's cache.
inline __attribute__((noinline)) void params(const uint8 *a,const uint8 *b,uint8 *pc) {
  AIE_LOOP_MIN_ITERATION_COUNT(32)
  for(int k=0;k<6144;k+=64) aie::store_v(pc+k,aie::load_v<64>(k<4096 ? a+k : b+k-4096));
}

// A packet's 64 outputs to their place: Q and activations to q, K and V to the head slot, the residual to x.
inline __attribute__((noinline)) void emit(const acc64f &y,float *__restrict x,bfloat16 *__restrict q,uint8 *__restrict kv,
    uint8 *__restrict pc,int j,int kind) {
  uint8 *head=kv+(j/kHeadChunks)*kHeadBytes;
  const int c=j%kHeadChunks;
  switch(kind) {
  case 0:
    aie::store_v(q+j*64,y.to_vector<bfloat16>());
    break;
  case 1:
    store_bfp((int8*)head+c*64,(uint32*)(head+kKExp)+c*2,bfp64(y));
    break;
  case 2: {
    // V transposed: [8 dims][8 tokens].
    const aie::vector<float,64> f=y.to_vector<float>();
    auto [t0,t1]=aie::interleave_zip(aie::transpose(f.extract<32>(0),4,8),aie::transpose(f.extract<32>(1),4,8),4);
    acc64f k;
    k.from_vector(aie::concat(t0,t1));
    store_bfp((int8*)head+kVOff+c*64,(uint32*)(head+kVExp)+c*2,bfp64(k));
    break;
  }
  case 3: {
    acc64f r;
    r.from_vector(aie::load_v<64>(x+j*64));
    aie::store_v(x+j*64,aie::add(r,y).to_vector<float>());
    break;
  }
#if BW_GATE
  case 5:
    aie::store_v((bfloat16*)(pc+kAuxGate)+j*64,gelu64(y));
    break;
  default: {
    // Gated FFN: the up path times the gate's activation.
    const bf64 g=aie::load_v<64>((const bfloat16*)(pc+kAuxGate)+j*64);
    const bf64 yh=y.to_vector<bfloat16>(),yl=aie::sub(y,yh).to_vector<bfloat16>();
    aie::store_v(q+j*64,aie::mac(aie::mul(yh,g),yl,g).to_vector<bfloat16>());
  }
#else
  default:
    aie::store_v(q+j*64,gelu64(y));
#endif
  }
}

// One 8-channel weight packet (two elements: w, then w2) against the codes; pc is the core's aux buffer.
inline __attribute__((noinline)) void project(const int8 *__restrict w,const int8 *__restrict w2,const int8 *__restrict aq,
    const int32 *__restrict pat,float *__restrict x,bfloat16 *__restrict q,uint8 *__restrict kv,uint8 *__restrict pc,int j,int kind) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  v64acc32 h=aie::zeros<acc32,64>(),l=aie::zeros<acc32,64>();
  AIE_LOOP_MIN_ITERATION_COUNT(32)
  for(int kb=0;kb<kBlocksA;++kb) {
    const v64int8 b=aie::load_v<64>(w+kb*64);
    h=::mac_8x8_8x8((v64int8)aie::load_v<64>(aq+kb*128),b,h);
    l=::mac_8x8_8x8((v64int8)aie::load_v<64>(aq+kb*128+64),b,l);
  }
  const int8 *__restrict aq2=aq+kBlocksA*128;
  AIE_LOOP_MIN_ITERATION_COUNT(32)
  for(int kb=0;kb<kChunks-kBlocksA;++kb) {
    const v64int8 b=aie::load_v<64>(w2+kb*64);
    h=::mac_8x8_8x8((v64int8)aie::load_v<64>(aq2+kb*128),b,h);
    l=::mac_8x8_8x8((v64int8)aie::load_v<64>(aq2+kb*128+64),b,l);
  }
  const aie::vector<int32,64> pl=aie::load_v<64>(pat),ph=aie::load_v<64>(pat+64);
  acc64f cl,ch;
  cl.from_vector(pl.cast_to<float>());
  ch.from_vector(ph.cast_to<float>());
  const acc64f fl=aie::sub(acc64i(::add(l,(v64acc32)acc64i(pl))).cast_to<accfloat>(),cl);
  const acc64f fh=aie::sub(acc64i(::add(h,(v64acc32)acc64i(ph))).cast_to<accfloat>(),ch);
  const acc64f u=aie::add(fh,fl);
  const bf64 uh=u.to_vector<bfloat16>();
  const bf64 ul=aie::sub(u,uh).to_vector<bfloat16>();
#if BW_D==1024
  const bf64 ws=rep8b((const bfloat16*)(pc+4096)+j*8);
  acc64f y;
  y.from_vector(rep8((const float*)pc+j*8));
#else
  const bf64 ws=aie::load_v<64>((const bfloat16*)(w2+3328));
  acc64f y;
  y.from_vector(aie::load_v<64>((const float*)(w2+3072)));
#endif
  y=aie::mac(y,uh,ws);
  y=aie::mac(y,ul,ws);
#if BW_ROPE
  if(kind<2) {
    // Rotary positions: a head's dims rotate in pairs (i, i + 32), so chunk c waits for chunk c + 4.
    const int c=j%kHeadChunks;
    float *park=(float*)(pc+kAuxPark)+(c&3)*64;
    if(c<4) {
      aie::store_v(park,y.to_vector<float>());
      return;
    }
    // Table per chunk: cos hi, cos lo, sin hi, sin lo, -sin hi, -sin lo (bf16 [t][8] each).
    const bfloat16 *r=(const bfloat16*)(pc+kAuxRope)+(c-4)*384;
    acc64f x1;
    x1.from_vector(aie::load_v<64>(park));
    const bf64 ah=x1.to_vector<bfloat16>(),al=aie::sub(x1,ah).to_vector<bfloat16>();
    const bf64 bh=y.to_vector<bfloat16>(),bl=aie::sub(y,bh).to_vector<bfloat16>();
    const bf64 kh=aie::load_v<64>(r),kl=aie::load_v<64>(r+64),sh=aie::load_v<64>(r+128),sl=aie::load_v<64>(r+192);
    const bf64 nh=aie::load_v<64>(r+256),nl=aie::load_v<64>(r+320);
    acc64f o1=aie::mul(ah,kh),o2=aie::mul(bh,kh);
    o1=aie::mac(o1,ah,kl);o1=aie::mac(o1,al,kh);o1=aie::mac(o1,bh,nh);o1=aie::mac(o1,bh,nl);o1=aie::mac(o1,bl,nh);
    o2=aie::mac(o2,bh,kl);o2=aie::mac(o2,bl,kh);o2=aie::mac(o2,ah,sh);o2=aie::mac(o2,ah,sl);o2=aie::mac(o2,al,sh);
    emit(o1,x,q,kv,pc,j-4,kind);
    emit(o2,x,q,kv,pc,j,kind);
    return;
  }
#endif
  emit(y,x,q,kv,pc,j,kind);
}

inline __attribute__((noinline)) v16f rsqrt(v16f x) {
  auto r=aie::sub(aie::broadcast<int32,16>(0x5f3759df),aie::downshift(x.cast_to<int32>(),1)).cast_to<float>();
  auto half=fscaleN<16>(x,.5f);
  for(int i=0;i<4;++i) r=fmulN<16>(r,fsubN<16>(aie::broadcast<float,16>(1.5f),fmulN<16>(half,fmulN<16>(r,r))));
  return r;
}

// LayerNorm (eps 1e-12) of each token's channels: chunks [8 tokens][8].
inline __attribute__((noinline)) void norm_sum(const float *x,float *tmp) {
  acc64f s=aie::zeros<accfloat,64>();
  for(int k=0;k<kChunks;++k) s=aie::add(s,aie::load_v<64>(x+k*64));
  aie::store_v(tmp,s.to_vector<float>());
}
// Row sums of the [8][8] partial sums, / width, + eps, into dest[0..7] (dest[8..15] repeat them).
inline __attribute__((noinline)) void norm_rows(const float *tmp,float *dest,float eps) {
  const aie::vector<float,64> v=aie::load_v<64>(tmp);
  const aie::vector<float,32> a=faddN<32>(aie::filter_even(v,1),aie::filter_odd(v,1));
  const aie::vector<float,16> b=faddN<16>(aie::filter_even(a,1),aie::filter_odd(a,1));
  const aie::vector<float,8> c=faddN<16>(aie::concat(aie::filter_even(b,1),aie::filter_even(b,1)),
                                         aie::concat(aie::filter_odd(b,1),aie::filter_odd(b,1))).extract<8>(0);
  aie::store_v(dest,faddN<16>(fscaleN<16>(aie::concat(c,c),1.f/kD),aie::broadcast<float,16>(eps)));
}
// fp32 squares from bf16 hi/lo halves: d * d = dh dh + 2 dh dl (dl dl is below the rounding).
inline __attribute__((noinline)) void norm_sq(const float *__restrict x,const float *__restrict mean,float *__restrict tmp) {
  const auto m=rows8(mean);
  acc64f s0=aie::zeros<accfloat,64>(),s1=aie::zeros<accfloat,64>();
  for(int k=0;k<kChunks;k+=2) {
    acc64f d0,d1;
    d0.from_vector(fsubN<64>(aie::load_v<64>(x+k*64),m));
    d1.from_vector(fsubN<64>(aie::load_v<64>(x+k*64+64),m));
    const bf64 dh0=d0.to_vector<bfloat16>(),dl0=aie::sub(d0,dh0).to_vector<bfloat16>();
    const bf64 dh1=d1.to_vector<bfloat16>(),dl1=aie::sub(d1,dh1).to_vector<bfloat16>();
    s0=aie::mac(s0,dh0,dh0);s0=aie::mac(s0,dh0,dl0);s0=aie::mac(s0,dl0,dh0);
    s1=aie::mac(s1,dh1,dh1);s1=aie::mac(s1,dh1,dl1);s1=aie::mac(s1,dl1,dh1);
  }
  aie::store_v(tmp,aie::add(s0,s1).to_vector<float>());
}
// y = (x - mean) r gamma + beta, each product from bf16 hi/lo halves.
inline __attribute__((noinline)) void norm_out(float *__restrict x,const bfloat16 *__restrict g,const float *__restrict p,const float *__restrict mean,const float *__restrict var) {
  const auto m=rows8(mean);
  acc64f ra;
  ra.from_vector(rows8(var));
  const bf64 rh=ra.to_vector<bfloat16>(),rl=aie::sub(ra,rh).to_vector<bfloat16>();
  for(int k=0;k<kChunks;k+=2) {      // two chunks a pass, loaded before either is stored, so they overlap
    acc64f d0,d1;
    d0.from_vector(fsubN<64>(aie::load_v<64>(x+k*64),m));
    d1.from_vector(fsubN<64>(aie::load_v<64>(x+k*64+64),m));
    const bf64 dh0=d0.to_vector<bfloat16>(),dl0=aie::sub(d0,dh0).to_vector<bfloat16>();
    const bf64 dh1=d1.to_vector<bfloat16>(),dl1=aie::sub(d1,dh1).to_vector<bfloat16>();
    acc64f t0=aie::mul(dh0,rh),t1=aie::mul(dh1,rh);
    t0=aie::mac(t0,dh0,rl);t0=aie::mac(t0,dl0,rh);
    t1=aie::mac(t1,dh1,rl);t1=aie::mac(t1,dl1,rh);
    const bf64 th0=t0.to_vector<bfloat16>(),tl0=aie::sub(t0,th0).to_vector<bfloat16>();
    const bf64 th1=t1.to_vector<bfloat16>(),tl1=aie::sub(t1,th1).to_vector<bfloat16>();
    acc64f y0,y1;
    y0.from_vector(rep8(p+k*8));y1.from_vector(rep8(p+8+k*8));
    const bf64 gh0=rep8b(g+k*8),gl0=rep8b(g+kD+k*8),gh1=rep8b(g+8+k*8),gl1=rep8b(g+kD+8+k*8);
    y0=aie::mac(y0,th0,gh0);y0=aie::mac(y0,th0,gl0);y0=aie::mac(y0,tl0,gh0);
    y1=aie::mac(y1,th1,gh1);y1=aie::mac(y1,th1,gl1);y1=aie::mac(y1,tl1,gh1);
    aie::store_v(x+k*64,y0.to_vector<float>());
    aie::store_v(x+k*64+64,y1.to_vector<float>());
  }
}
inline __attribute__((noinline)) void norm(float *x,const bfloat16 *g,const float *p) {
  aie::set_rounding(aie::rounding_mode::conv_even);   // the input LayerNorm is a dispatch's first arithmetic
  alignas(64) float tmp[64],mean[16],var[16];
  norm_sum(x,tmp);norm_rows(tmp,mean,0.f);norm_sq(x,mean,tmp);norm_rows(tmp,var,1e-12f);
  aie::store_v(var,rsqrt(aie::load_v<16>(var)));
  norm_out(x,g,p,mean,var);
}

// A K/V place has room after its head: in the slot graphs the host puts the 8 keys' segment IDs there.
static constexpr int kKeySeg=kHeadBytes;
// Score bias of one element's keys (8 at k0, 8 at k1) for 8 rows: 0 inside the row segment, else -1000.
inline __attribute__((noinline)) void bias_element(const int32 *k0,const int32 *k1,const int32 *rs,bfloat16 *bias) {
  // Lanes [row][key] for rows 0-3 (r0) and 4-7 (r1): each row's segment ID repeated over the 8 keys.
  aie::vector<int32,32> r0,r1;
  for(int r=0;r<4;++r) {
    r0.insert(r,aie::broadcast<int32,8>(rs[r]));
    r1.insert(r,aie::broadcast<int32,8>(rs[4+r]));
  }
  const aie::vector<bfloat16,32> zero=aie::zeros<bfloat16,32>(),off=aie::broadcast<bfloat16,32>((bfloat16)-1000.f);
#pragma clang loop unroll(disable)
  for(int kb=0;kb<2;++kb) {
    const aie::vector<int32,8> k8=aie::load_v<8>(kb ? k1 : k0);
    const aie::vector<int32,32> kv=aie::concat(k8,k8,k8,k8);
    const auto real=aie::neq(kv,(int32)0);
    aie::store_v(bias+kb*64,aie::select(off,zero,aie::eq(kv,r0) & real));
    aie::store_v(bias+kb*64+32,aie::select(off,zero,aie::eq(kv,r1) & real));
  }
}

// Scores are in the log2 domain: the 1/sqrt(64) scale and log2(e) are one constant in the queries.
static constexpr float kScoreLog2 = .125f * 1.4426950408889634f;
// 2^(x - m) per lane: round by the 1.5 * 2^23 constant, a cubic for the fraction, exponent floor -126.
static inline acc64f exp2_64(const acc64f &x,const aie::vector<int16,64> &m) {
  const bf64 one=aie::broadcast<bfloat16,64>(1.f);
  const acc64f t=aie::mac(x,one,aie::broadcast<bfloat16,64>(12582912.f));
  const acc64f r=aie::mac(t,one,aie::broadcast<bfloat16,64>(-12582912.f));
  const acc64f f=aie::sub(x,r);
  const aie::vector<int16,64> n=aie::filter_even(t.to_vector<float>().cast_to<int16>(),1);
  acc64i n23;
  n23.from_vector(aie::max(aie::sub(n,m),(int16)-126),23);
  const bf64 fh=f.to_vector<bfloat16>();
  const bfloat16 c1h=(bfloat16)0.69328289f,c1l=(bfloat16)(0.69328289f-(float)c1h);
  acc64f lo=aie::mul(fh,aie::broadcast<bfloat16,64>(c1h));
  lo=aie::mac(lo,fh,aie::broadcast<bfloat16,64>(c1l));
  lo=aie::mac(lo,one,one);
  acc64f hi=aie::mul(fh,aie::broadcast<bfloat16,64>((bfloat16)0.05500855f));
  hi=aie::mac(hi,one,aie::broadcast<bfloat16,64>((bfloat16)0.24221029f));
  const acc64f pf=aie::mac(lo,aie::mul(fh,fh).to_vector<bfloat16>(),hi.to_vector<bfloat16>());
  return acc64i(::add((v64acc32)pf.cast_to<acc32>(),(v64acc32)n23)).cast_to<accfloat>();
}

// out = o / row sums into the chunks of q for this head: bit-trick reciprocal seed, three Newton steps.
inline __attribute__((noinline)) void finish_attention(const float *work,bfloat16 *q,int head) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const aie::vector<float,64> sv=aie::max(aie::load_v<64>(work+kSums),aie::broadcast<float,64>(1e-20f));
  aie::vector<float,64> y=aie::sub(aie::broadcast<int32,64>(0x7ef311c3),sv.cast_to<int32>()).cast_to<float>();
#pragma clang loop unroll(disable)
  for(int i=0;i<3;++i) y=fmulN<64>(y,fsubN<64>(aie::broadcast<float,64>(2.f),fmulN<64>(sv,y)));
  acc64f inv;
  inv.from_vector(y);
  const bf64 ih=inv.to_vector<bfloat16>(),il=aie::sub(inv,ih).to_vector<bfloat16>();
#pragma clang loop unroll(disable)
  for(int c=0;c<kHeadChunks;++c) {
    acc64f o;
    o.from_vector(aie::load_v<64>(work+c*64));
    const bf64 oh=o.to_vector<bfloat16>(),ol=aie::sub(o,oh).to_vector<bfloat16>();
    acc64f y2=aie::mul(oh,ih);
    y2=aie::mac(y2,oh,il);
    y2=aie::mac(y2,ol,ih);
    aie::store_v(q+(head*kHeadChunks+c)*64,y2.to_vector<bfloat16>());
  }
}

// Online softmax of one head over one element (16 keys of 2 cores) on bfp16 products (bert_fused, Wide).
inline __attribute__((noinline)) void attend(bfloat16 *q,const uint8 *e,float *work,
    float *ml,const bfloat16 *bb,int head,int el,int last) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  float *s=work+kScores;
  int8 *qm=(int8*)(work+kQm),*pm=(int8*)(work+kPm);   // 64-byte aligned mantissas
  uint32 *qe=(uint32*)(qm+kHeadChunks*64),*pe=(uint32*)(pm+128);
  if(el==0) {
    for(int i=0;i<kScores;i+=32) aie::store_v(work+i,aie::zeros<float,32>());
    const bfloat16 kh=(bfloat16)kScoreLog2,kl=(bfloat16)(kScoreLog2-(float)kh);
#pragma clang loop unroll(disable)
    for(int c=0;c<kHeadChunks;++c) {
      const bf64 qc=aie::load_v<64>(q+(head*kHeadChunks+c)*64);
      acc64f t=aie::mul(qc,aie::broadcast<bfloat16,64>(kh));
      store_bfp(qm+c*64,qe+c*2,bfp64(aie::mac(t,qc,aie::broadcast<bfloat16,64>(kl))));
    }
  }
  bf64 top;   // bf16: its maximum orders negative values; an fp32 vector maximum does not
  {
    // Two accumulator chains (the producers) over the head-dimension chunks.
    acc64f s0,s1;
    s0.from_vector(aie::load_v<64>(bb));s1.from_vector(aie::load_v<64>(bb+64));
#pragma clang loop unroll(disable)
    for(int c=0;c<kHeadChunks;++c) {
      const v64bfp16ebs8 qc=load_bfp(qm+c*64,qe+c*2);
      const int8 *km=(const int8*)e+c*64;
      const uint32 *ke=(const uint32*)(e+kKExp)+c*2;
      s0=acc64f(::mac_8x8_8x8T(qc,load_bfp(km,ke),(v64accfloat)s0));
      s1=acc64f(::mac_8x8_8x8T(qc,load_bfp(km+kPlace,ke+kPlace/4),(v64accfloat)s1));
    }
    aie::store_v(s,s0.to_vector<float>());aie::store_v(s+64,s1.to_vector<float>());
    top=aie::max(s0.to_vector<bfloat16>(),s1.to_vector<bfloat16>());
  }
  // A running maximum per row (bf16 maxima: fp32 vector maxima do not order negatives), rescaled exactly.
  const aie::vector<bfloat16,32> t4=aie::max(aie::filter_even(top,1),aie::filter_odd(top,1));
  const aie::vector<bfloat16,16> t2=aie::max(aie::filter_even(t4,1),aie::filter_odd(t4,1));
  const aie::vector<bfloat16,16> t1=aie::max(aie::concat(aie::filter_even(t2,1),aie::filter_even(t2,1)),
                                             aie::concat(aie::filter_odd(t2,1),aie::filter_odd(t2,1)));
  aie::vector<int32,16> next(::bfloat16_to_int((v16bfloat16)t1,0));
  int32 *rowmax=(int32*)ml;
  if(el) {
    const aie::vector<int32,16> prev=aie::load_v<16>(rowmax);
    next=aie::max(next,prev);
    if(aie::reduce_max(aie::sub(next,prev))>0) {
      alignas(64) int32 rf[16];
      aie::store_v(rf,aie::upshift(aie::max(aie::add(aie::sub(prev,next),(int32)127),(int32)1),23));
      acc64f fa;
      fa.from_vector(rows8((const float*)rf));
      const bf64 fb=fa.to_vector<bfloat16>();
#pragma clang loop unroll(disable)
      for(int i=0;i<kScores;i+=64) {
        // Three bf16 parts hold all 24 bits, so the scaling is exact (a row with factor 1 keeps its sums).
        acc64f w;
        w.from_vector(aie::load_v<64>(work+i));
        const bf64 wh=w.to_vector<bfloat16>();
        const acc64f rest=aie::sub(w,wh);
        const bf64 wm=rest.to_vector<bfloat16>(),wl=aie::sub(rest,wm).to_vector<bfloat16>();
        aie::store_v(work+i,aie::mac(aie::mac(aie::mul(wh,fb),wm,fb),wl,fb).to_vector<float>());
      }
    }
  }
  aie::store_v(rowmax,next);
  const aie::vector<int16,64> rowm=aie::concat(
      aie::concat(aie::broadcast<int16,8>((int16)rowmax[0]),aie::broadcast<int16,8>((int16)rowmax[1]),
                  aie::broadcast<int16,8>((int16)rowmax[2]),aie::broadcast<int16,8>((int16)rowmax[3])),
      aie::concat(aie::broadcast<int16,8>((int16)rowmax[4]),aie::broadcast<int16,8>((int16)rowmax[5]),
                  aie::broadcast<int16,8>((int16)rowmax[6]),aie::broadcast<int16,8>((int16)rowmax[7])));
#pragma clang loop unroll(disable)
  for(int kb=0;kb<2;++kb) {
    acc64f x;
    x.from_vector(aie::load_v<64>(s+kb*64));
    store_bfp(pm+kb*64,pe+kb*2,bfp64(exp2_64(x,rowm)));
  }
  const v64bfp16ebs8 p0=load_bfp(pm,pe),p1=load_bfp(pm+64,pe+2);
  {
    acc64f os;
    os.from_vector(aie::load_v<64>(work+kSums));
    const v64bfp16ebs8 one=bfp64(ups64(aie::broadcast<bfloat16,64>(1.f)));
    os=acc64f(::mac_8x8_8x8T(p0,one,(v64accfloat)os));
    os=acc64f(::mac_8x8_8x8T(p1,one,(v64accfloat)os));
    aie::store_v(work+kSums,os.to_vector<float>());
  }
#pragma clang loop unroll(disable)
  for(int c=0;c<kHeadChunks;++c) {
    // V^T: each producer's chunk c, [8 dims][8 tokens] (blocks along the keys).
    acc64f o;
    o.from_vector(aie::load_v<64>(work+c*64));
    o=acc64f(::mac_8x8_8x8T(p0,load_bfp((const int8*)e+kVOff+c*64,(const uint32*)(e+kVExp)+c*2),(v64accfloat)o));
    o=acc64f(::mac_8x8_8x8T(p1,load_bfp((const int8*)e+kPlace+kVOff+c*64,(const uint32*)(e+kPlace+kVExp)+c*2),(v64accfloat)o));
    aie::store_v(work+c*64,o.to_vector<float>());
  }
  if(last) finish_attention(work,q,head);
}
