#pragma once
#include "neon.hpp"
// llama.cpp b13467 IQ4_XS signed codebook. See licenses/llama.cpp-MIT.txt.
alignas(16) static constexpr int8_t iq_values[]={
    -127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113
};
static inline int32x4_t iq_group(const uint8_t* w,const int8_t* x,int8x16_t table){
    auto q=vld1q_u8(w);
    auto a=vqtbl1q_s8(table,vandq_u8(q,vdupq_n_u8(15)));
    auto b=vqtbl1q_s8(table,vshrq_n_u8(q,4));
    auto u=vld1q_s8(x),v=vld1q_s8(x+16);
    // Two products per signed lane. Worst magnitude 2 * 127 * 128 = 32512.
    auto lo=vmull_s8(vget_low_s8(a),vget_low_s8(u));
    auto hi=vmull_high_s8(a,u);
    lo=vmlal_s8(lo,vget_low_s8(b),vget_low_s8(v));
    hi=vmlal_high_s8(hi,b,v);
    return vpadalq_s16(vpaddlq_s16(lo),hi);
}
static inline int16x8_t iq_scales(const uint8_t* w){
    uint16_t high;uint32_t low;
    memcpy(&high,w+2,2);memcpy(&low,w+4,4);
    auto v=vcreate_u8(low);
    auto nibbles=vzip1_u8(vand_u8(v,vdup_n_u8(15)),vshr_n_u8(v,4));
    const int16x8_t shifts={0,-2,-4,-6,-8,-10,-12,-14};
    auto h=vandq_u16(vshlq_u16(vdupq_n_u16(high),shifts),vdupq_n_u16(3));
    return vreinterpretq_s16_u16(vsubq_u16(vorrq_u16(vmovl_u8(nibbles),vshlq_n_u16(h,4)),vdupq_n_u16(32)));
}
static void iq_dot(int n,float* dst,size_t,const void* weights,size_t,const void* input,size_t,int rows){
    if(n%256||rows!=1)abort();
    auto w=static_cast<const uint8_t*>(weights);
    auto v=static_cast<const uint8_t*>(input);
    auto table=vld1q_s8(iq_values);
    float total=0;
    for(int k=0;k<n;k+=256,w+=136,v+=292){
        float factor;memcpy(&factor,v,4);
        auto x=reinterpret_cast<const int8_t*>(v+4);
        auto scales=iq_scales(w);
        auto s0=vmovl_s16(vget_low_s16(scales)),s1=vmovl_high_s16(scales);
        auto a=vmulq_laneq_s32(iq_group(w+8,x,table),s0,0);
        auto b=vmulq_laneq_s32(iq_group(w+24,x+32,table),s0,1);
        auto c=vmulq_laneq_s32(iq_group(w+40,x+64,table),s0,2);
        auto d=vmulq_laneq_s32(iq_group(w+56,x+96,table),s0,3);
        a=vmlaq_laneq_s32(a,iq_group(w+72,x+128,table),s1,0);
        b=vmlaq_laneq_s32(b,iq_group(w+88,x+160,table),s1,1);
        c=vmlaq_laneq_s32(c,iq_group(w+104,x+192,table),s1,2);
        d=vmlaq_laneq_s32(d,iq_group(w+120,x+224,table),s1,3);
        auto sum=vaddq_s32(vaddq_s32(a,b),vaddq_s32(c,d));
        total+=fp16(w)*factor*float(vaddvq_s32(sum));
    }
    *dst=total;
}
