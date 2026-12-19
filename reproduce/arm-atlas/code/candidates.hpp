#pragma once
#include "common.hpp"
namespace alternatives {
// Every integer block sum is bounded by 256 * 32 * 127 * 128 < 2^31.
// Preserve the original order of the final float contributions.
template<int kind> inline int32x4_t group(const uint8_t* w,const int8_t* x,int8x16_t table){
    if constexpr(kind==0)return iq_group(w,x,table);
    auto packed=vld1q_u8(w);
    auto a=vqtbl1q_s8(table,vandq_u8(packed,vdupq_n_u8(15)));
    auto b=vqtbl1q_s8(table,vshrq_n_u8(packed,4));
    auto u=vld1q_s8(x),v=vld1q_s8(x+16);
#ifdef __ARM_FEATURE_DOTPROD
    if constexpr(kind==2)return vdotq_s32(vdotq_s32(vdupq_n_s32(0),a,u),b,v);
#endif
    // Combine the upper and lower halves after widening, so -128 is safe.
    auto lo=vmull_s8(vget_low_s8(a),vget_low_s8(u));
    auto hi=vmull_high_s8(a,u);
    lo=vmlal_s8(lo,vget_low_s8(b),vget_low_s8(v));
    hi=vmlal_high_s8(hi,b,v);
    auto z=vaddl_s16(vget_low_s16(lo),vget_low_s16(hi));
    return vaddw_high_s16(vaddw_high_s16(z,lo),hi);
}
template<int kind,int distance,bool two> void dot(int n,float* dst,size_t,const void* weights,size_t,
                                                   const void* input,size_t,int rows){
    if(n%256||rows!=1)abort();
    auto w=static_cast<const uint8_t*>(weights);
    auto v=static_cast<const uint8_t*>(input);
    const auto table=vld1q_s8(iq_values);
    float total=0;
    for(int k=0;k<n;k+=256,w+=136,v+=292){
        if constexpr(distance>0){
            if(k+256*distance<n)__builtin_prefetch(w+136*distance,0,1);
        }
        float factor;memcpy(&factor,v,4);
        auto x=reinterpret_cast<const int8_t*>(v+4);
        auto scales=iq_scales(w);
        auto s0=vmovl_s16(vget_low_s16(scales)),s1=vmovl_high_s16(scales);
        auto p=[&](int i){return group<kind>(w+8+16*i,x+32*i,table);};
        auto a=vmulq_laneq_s32(p(0),s0,0);
        auto b=vmulq_laneq_s32(p(1),s0,1);
        if constexpr(two){
            a=vmlaq_laneq_s32(a,p(2),s0,2);b=vmlaq_laneq_s32(b,p(3),s0,3);
            a=vmlaq_laneq_s32(a,p(4),s1,0);b=vmlaq_laneq_s32(b,p(5),s1,1);
            a=vmlaq_laneq_s32(a,p(6),s1,2);b=vmlaq_laneq_s32(b,p(7),s1,3);
        }else{
            auto c=vmulq_laneq_s32(p(2),s0,2);auto d=vmulq_laneq_s32(p(3),s0,3);
            a=vmlaq_laneq_s32(a,p(4),s1,0);b=vmlaq_laneq_s32(b,p(5),s1,1);
            c=vmlaq_laneq_s32(c,p(6),s1,2);d=vmlaq_laneq_s32(d,p(7),s1,3);
            a=vaddq_s32(a,c);b=vaddq_s32(b,d);
        }
        total+=fp16(w)*factor*float(vaddvq_s32(vaddq_s32(a,b)));
    }
    *dst=total;
}
struct Choice{string tag;ggml_vec_dot_t fn;};
inline vector<Choice> options(){
    vector<Choice> c={{"stock",stock()},{"ag",iq_dot},
        {"ag_p1",dot<0,1,false>},{"ag_p2",dot<0,2,false>},{"ag_two",dot<0,0,true>},
        {"wide",dot<1,0,false>},{"wide_p1",dot<1,1,false>},{"wide_p2",dot<1,2,false>},{"wide_two",dot<1,0,true>}};
#ifdef __ARM_FEATURE_DOTPROD
    c.insert(c.end(),{{"sdot",dot<2,0,false>},{"sdot_p1",dot<2,1,false>},
                     {"sdot_p2",dot<2,2,false>},{"sdot_two",dot<2,0,true>}});
#endif
    return c;
}
}
