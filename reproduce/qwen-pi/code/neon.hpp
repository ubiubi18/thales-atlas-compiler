#pragma once
#include <arm_neon.h>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
// llama.cpp b13467 Q4_K / Q8_K, little-endian AArch64. No dotprod extension.
// A 32-value product fits in eight signed 16-bit lanes: 4 * 15 * 128 < 32768.
static inline int32x4_t partial(int8x16_t a,int8x16_t b,const int8_t* v){
    int8x16_t x=vld1q_s8(v),y=vld1q_s8(v+16);
    int16x8_t l=vmull_s8(vget_low_s8(a),vget_low_s8(x));
    int16x8_t h=vmull_high_s8(a,x);
    l=vmlal_s8(l,vget_low_s8(b),vget_low_s8(y));
    h=vmlal_high_s8(h,b,y);
    return vpaddlq_s16(vaddq_s16(l,h));
}
template<int j> static inline void accumulate(const uint8_t* w,const int8_t* input,int32x4_t loSc,int32x4_t hiSc,
                                            int32x4_t& lo,int32x4_t& hi){
    uint8x16_t a=vld1q_u8(w+32*j),b=vld1q_u8(w+32*j+16),mask=vdupq_n_u8(15);
    auto l=partial(vreinterpretq_s8_u8(vandq_u8(a,mask)),vreinterpretq_s8_u8(vandq_u8(b,mask)),input+64*j);
    auto h=partial(vreinterpretq_s8_u8(vshrq_n_u8(a,4)),vreinterpretq_s8_u8(vshrq_n_u8(b,4)),input+64*j+32);
    int32x4_t scale=j<2?loSc:hiSc;
    lo=vmlaq_laneq_s32(lo,l,scale,(2*j)%4);
    hi=vmlaq_laneq_s32(hi,h,scale,(2*j+1)%4);
}
static inline float fp16(const uint8_t* src){__fp16 d;memcpy(&d,src,2);return float(d);}
static inline float neon_row(int n,const uint8_t* w,const uint8_t* v){
    float total=0;
    for(int k=0;k<n;k+=256,w+=144,v+=292){
        float factor;memcpy(&factor,v,4);
        const auto *x=(const int8_t*)(v+4);
        // Unpack eight scales and offsets. The high two bits of the first
        // eight bytes belong to the second set of four scales and minima.
        uint8x8_t a=vld1_u8(w+4);
        uint32_t last;memcpy(&last,w+12,4);
        uint8x8_t tail=vcreate_u8(uint64_t(last)|(uint64_t(last>>4)<<32));
        uint8x8_t low=vand_u8(a,vdup_n_u8(63));
        uint8x8_t high=vorr_u8(vand_u8(tail,vdup_n_u8(15)),vshl_n_u8(vshr_n_u8(a,6),4));
        auto pair=vzip_u32(vreinterpret_u32_u8(low),vreinterpret_u32_u8(high));
        int16x8_t scales=vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(pair.val[0])));
        int16x8_t offsets=vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(pair.val[1])));
        const int16_t *bs=(const int16_t*)(v+260);
        int16x8_t sums=vpaddq_s16(vld1q_s16(bs),vld1q_s16(bs+8));
        int32x4_t bias=vmull_s16(vget_low_s16(sums),vget_low_s16(offsets));
        bias=vmlal_high_s16(bias,sums,offsets);
        auto s0=vmovl_s16(vget_low_s16(scales)),s1=vmovl_high_s16(scales);
        int32x4_t lo=vdupq_n_s32(0),hi=vdupq_n_s32(0);
        accumulate<0>(w+16,x,s0,s1,lo,hi);accumulate<1>(w+16,x,s0,s1,lo,hi);
        accumulate<2>(w+16,x,s0,s1,lo,hi);accumulate<3>(w+16,x,s0,s1,lo,hi);
        total-=factor*fp16(w+2)*float(vaddvq_s32(bias));
        total+=factor*fp16(w)*float(vaddvq_s32(vaddq_s32(lo,hi)));
    }
    return total;
}
static void fast_dot(int n,float* dst,size_t,const void* w,size_t,const void* v,size_t,int rows){
    if(n%256||rows!=1)abort();
    *dst=neon_row(n,(const uint8_t*)w,(const uint8_t*)v);
}
