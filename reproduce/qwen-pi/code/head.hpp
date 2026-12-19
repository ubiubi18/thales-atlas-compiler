#pragma once
#include "neon.hpp"
// The 0.6B output table has four Q4_K blocks per row. Keep the eight
// scales in one 16-bit vector. Each narrow sum is at most 8*15*128.
static inline int16x4_t little_sum(int8x16_t a,int8x16_t b,const int8_t* v){
    auto x=vld1q_s8(v),y=vld1q_s8(v+16);
    auto l=vmull_s8(vget_low_s8(a),vget_low_s8(x));
    auto h=vmull_high_s8(a,x);
    l=vmlal_s8(l,vget_low_s8(b),vget_low_s8(y));
    h=vmlal_high_s8(h,b,y);
    auto t=vaddq_s16(l,h);
    return vpadd_s16(vget_low_s16(t),vget_high_s16(t));
}
template<int j> static inline void column(const uint8_t* w,const int8_t* v,int16x8_t scales,
                                        int32x4_t& lo,int32x4_t& hi){
    auto a=vld1q_u8(w+32*j),b=vld1q_u8(w+32*j+16),mask=vdupq_n_u8(15);
    auto l=little_sum(vreinterpretq_s8_u8(vandq_u8(a,mask)),vreinterpretq_s8_u8(vandq_u8(b,mask)),v+64*j);
    auto h=little_sum(vreinterpretq_s8_u8(vshrq_n_u8(a,4)),vreinterpretq_s8_u8(vshrq_n_u8(b,4)),v+64*j+32);
    lo=vmlal_laneq_s16(lo,l,scales,2*j);
    hi=vmlal_laneq_s16(hi,h,scales,2*j+1);
}
static void head_dot(int n,float* dst,size_t,const void* weights,size_t,const void* input,size_t,int rows){
    if(n!=1024||rows!=1)abort();
    auto w=static_cast<const uint8_t*>(weights);
    auto v=static_cast<const uint8_t*>(input);
    float total=0;
    for(int k=0;k<4;k++,w+=144,v+=292){
        float factor;memcpy(&factor,v,4);
        auto x=reinterpret_cast<const int8_t*>(v+4);
        auto a=vld1_u8(w+4);
        uint32_t last;memcpy(&last,w+12,4);
        auto tail=vcreate_u8(uint64_t(last)|(uint64_t(last>>4)<<32));
        auto low=vand_u8(a,vdup_n_u8(63));
        auto high=vorr_u8(vand_u8(tail,vdup_n_u8(15)),vshl_n_u8(vshr_n_u8(a,6),4));
        auto pair=vzip_u32(vreinterpret_u32_u8(low),vreinterpret_u32_u8(high));
        auto scales=vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(pair.val[0])));
        auto offsets=vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(pair.val[1])));
        auto bs=reinterpret_cast<const int16_t*>(v+260);
        auto sums=vpaddq_s16(vld1q_s16(bs),vld1q_s16(bs+8));
        auto bias=vmull_s16(vget_low_s16(sums),vget_low_s16(offsets));
        bias=vmlal_high_s16(bias,sums,offsets);
        auto lo=vdupq_n_s32(0),hi=lo;
        column<0>(w+16,x,scales,lo,hi);column<1>(w+16,x,scales,lo,hi);
        column<2>(w+16,x,scales,lo,hi);column<3>(w+16,x,scales,lo,hi);
        total-=factor*fp16(w+2)*float(vaddvq_s32(bias));
        total+=factor*fp16(w)*float(vaddvq_s32(vaddq_s32(lo,hi)));
    }
    *dst=total;
}
