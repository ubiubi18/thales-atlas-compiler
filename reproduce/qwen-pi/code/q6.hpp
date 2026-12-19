#pragma once
#include "neon.hpp"
// Q6_K stores four groups of 32 values in each half block. Reconstruct the
// signed value directly. Each lane holds only two products before widening.
template<int group> static inline int32x4_t six(const uint8_t* low,uint8x16_t high,const int8_t* input){
    auto nibble=vld1q_u8(low+32*(group%2));
    if constexpr(group>=2)nibble=vshrq_n_u8(nibble,4);
    if constexpr(group>0)high=vshrq_n_u8(high,2*group);
    auto packed=vsliq_n_u8(nibble,high,4);
    auto w=vreinterpretq_s8_u8(vsubq_u8(vandq_u8(packed,vdupq_n_u8(63)),vdupq_n_u8(32)));
    auto x=vld1q_s8(input+32*group);
    auto p=vmull_s8(vget_low_s8(w),vget_low_s8(x));
    return vpaddlq_s16(vmlal_high_s8(p,w,x));
}
template<int j> static inline void six_half(const uint8_t* w,const int8_t* x,int32x4_t& a,int32x4_t& b){
    auto hi=vld1q_u8(w+128+16*j);
    auto lo=w+64*(j/2)+16*(j%2);
    auto v=x+128*(j/2)+16*(j%2);
    auto sc=reinterpret_cast<const int8_t*>(w+192)+8*(j/2)+(j%2);
    a=vmlaq_n_s32(a,six<0>(lo,hi,v),sc[0]);
    b=vmlaq_n_s32(b,six<1>(lo,hi,v),sc[2]);
    a=vmlaq_n_s32(a,six<2>(lo,hi,v),sc[4]);
    b=vmlaq_n_s32(b,six<3>(lo,hi,v),sc[6]);
}
static void fast_six(int n,float* dst,size_t,const void* weights,size_t,const void* input,size_t,int rows){
    if(n%256||rows!=1)abort();
    auto w=static_cast<const uint8_t*>(weights);
    auto v=static_cast<const uint8_t*>(input);
    float total=0;
    for(int k=0;k<n;k+=256,w+=210,v+=292){
        float factor;memcpy(&factor,v,4);
        auto x=reinterpret_cast<const int8_t*>(v+4);
        auto a=vdupq_n_s32(0),b=a,c=a,d=a;
        six_half<0>(w,x,a,b);six_half<1>(w,x,c,d);
        six_half<2>(w,x,a,b);six_half<3>(w,x,c,d);
        auto sum=vaddq_s32(vaddq_s32(a,b),vaddq_s32(c,d));
        total+=fp16(w+208)*factor*float(vaddvq_s32(sum));
    }
    *dst=total;
}
