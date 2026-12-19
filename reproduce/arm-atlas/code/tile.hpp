#pragma once
#include "common.hpp"
static float factor(const uint8_t* v){float f;memcpy(&f,v,4);return f;}
static int multiplier(const uint8_t* w,int j){
    return ((w[4+j/2]>>((j&1)*4))&15)+16*((w[2+j/4]>>(2*(j%4)))&3)-32;
}
template<int N> inline void tile(int width,int rows,const uint8_t* weight,const uint8_t* x,float* y,
                                int begin,int end,int t){
    int stride=width/256*292;
    for(int i=begin;i<end;i++){
        float total[N]={};
        for(int q=0;q<width/256;q++){
            auto w=weight+i*(width/256*136)+q*136;
            auto v=x+t*stride+q*292;
            int32x4_t z[N]={};auto table=vld1q_s8(iq_values);
            for(int j=0;j<8;j++){
                auto bytes=vld1q_u8(w+8+16*j);
                auto a=vqtbl1q_s8(table,vandq_u8(bytes,vdupq_n_u8(15)));
                auto c=vqtbl1q_s8(table,vshrq_n_u8(bytes,4));
                int sc=multiplier(w,j);
                for(int b=0;b<N;b++){
                    auto u=(const int8_t*)(v+4+b*stride+32*j);
                    auto l=vld1q_s8(u),h=vld1q_s8(u+16);
#ifdef __ARM_FEATURE_DOTPROD
                    auto p=vdotq_s32(vdotq_s32(vdupq_n_s32(0),a,l),c,h);
#else
                    auto lo=vmull_s8(vget_low_s8(a),vget_low_s8(l));
                    auto hi=vmull_high_s8(a,l);
                    lo=vmlal_s8(lo,vget_low_s8(c),vget_low_s8(h));
                    hi=vmlal_high_s8(hi,c,h);
                    auto p=vpadalq_s16(vpaddlq_s16(lo),hi);
#endif
                    z[b]=vmlaq_n_s32(z[b],p,sc);
                }
            }
            for(int b=0;b<N;b++)total[b]+=fp16(w)*factor(v+b*stride)*float(vaddvq_s32(z[b]));
        }
        for(int b=0;b<N;b++)y[(t+b)*rows+i]=total[b];
    }
}
