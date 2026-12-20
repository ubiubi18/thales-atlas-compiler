// The same AS01 three-bit control is used by AS and AS2.
#pragma once
#include "as_kernels.hpp"

namespace as_cpu {
template<class Matrix> inline void rearrange(Matrix& q) {
    check(q.kind==2 && q.n%64==0,"Q3 row length");
    for(size_t group=0;group<q.codes.size();group+=24) {
        uint8_t tmp[24]={};
        for(int i=0;i<64;i++) {
            int offset=3*i/8, shift=3*i%8;
            unsigned bits=q.codes[group+offset];
            if(shift>5) bits|=unsigned(q.codes[group+offset+1])<<8;
            int id=(bits>>shift)&7;
            tmp[i%16]|=uint8_t((id&3)<<(2*(i/16)));
            tmp[16+i%8]|=uint8_t((id>>2)<<(i/8));
        }
        memcpy(q.codes.data()+group,tmp,sizeof(tmp));
    }
}

template<class Matrix> inline void planes(const Matrix& q,const float* x,float* y) {
    for(int row=0;row<q.m;++row) {
        float32x4_t acc[4]={};
        for(int base=0;base<q.n;base+=64) {
            auto bytes=q.codes.data()+(row*q.n+base)*3/8;
            auto low=vld1q_u8(bytes);
            auto upper=vld1_u8(bytes+16);
            auto high=vcombine_u8(upper,vshr_n_u8(upper,1));
            for(int j=0;j<4;++j) {
                Values values(vandq_u8(vsliq_n_u8(low,high,2),vdupq_n_u8(7)),7);
                for(int u=0;u<4;++u) {
                    auto input=vld1q_f32(x+base+16*j+4*u);
                    acc[u]=vfmaq_f32(acc[u],values.data[u],input);
                }
                high=vshrq_n_u8(high,2);
                low=vshrq_n_u8(low,2);
            }
        }
        auto sum=vaddq_f32(vaddq_f32(acc[0],acc[2]),vaddq_f32(acc[1],acc[3]));
        y[row]=vaddvq_f32(sum)*f16(q.scale[row]);
    }
}
} // namespace as_cpu
