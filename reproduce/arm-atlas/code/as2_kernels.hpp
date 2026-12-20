// AS2 AArch64 kernels. Reorder packed codes once. Neither path expands a weight matrix.
#pragma once
#include "as_q3.hpp"

namespace as2 {
using namespace tiny;
using as_cpu::f16;

struct Map {
    int m,n,kind;
    vector<uint16_t> scale;
    vector<uint8_t> codes;
    vector<float> c,s;

    size_t bytes() const {
        return 2*scale.size()+codes.size()+4*(c.size()+s.size());
    }

    // One centered Thales coordinate and its perpendicular per input pair.
    void angle(float t) {
        float a=t*t;
        c.push_back((1-a)/(1+a));
        s.push_back((2*t)/(1+a));
    }

    const float* project(const float* x,float* tmp) const {
        if(c.empty()) return x;
        for(int i=0;i<n/2;i+=4) {
            auto pair=vld2q_f32(x+2*i);
            auto u=vld1q_f32(c.data()+i),v=vld1q_f32(s.data()+i);
            float32x4x2_t z;
            z.val[0]=vfmaq_f32(vmulq_f32(pair.val[0],u),pair.val[1],v);
            z.val[1]=vfmsq_f32(vmulq_f32(pair.val[1],u),pair.val[0],v);
            vst2q_f32(tmp+2*i,z);
        }
        return tmp;
    }

    void reorder() {
        if(kind==2) {
            as_cpu::rearrange(*this);
        } else {
            for(size_t p=0;p<codes.size();p+=32) {
                uint8_t tmp[32]={};
                for(int j=0;j<64;j++)
                    tmp[j%32]|=((codes[p+j/2]>>(4*(j%2)))&15)<<(4*(j/32));
                memcpy(codes.data()+p,tmp,sizeof(tmp));
            }
        }
    }
};

// Four vectors of 16 indices from 24 (Q3) or 32 (Q4) bytes.
template<int bits> struct Codes {
    uint8x16_t id[4];
    explicit Codes(const uint8_t* src) {
        auto lo=vld1q_u8(src);
        if constexpr(bits==3) {
            auto top=vld1_u8(src+16);
            auto hi=vcombine_u8(top,vshr_n_u8(top,1));
            for(int j=0;j<4;j++) {
                id[j]=vandq_u8(vsliq_n_u8(lo,hi,2),vdupq_n_u8(7));
                lo=vshrq_n_u8(lo,2);
                hi=vshrq_n_u8(hi,2);
            }
        } else {
            auto hi=vld1q_u8(src+16);
            id[0]=vandq_u8(lo,vdupq_n_u8(15)); id[1]=vandq_u8(hi,vdupq_n_u8(15));
            id[2]=vshrq_n_u8(lo,4); id[3]=vshrq_n_u8(hi,4);
        }
    }
};

// These are the exact binary16 encodings of the signed odd integer levels.
// Q3 has an all-zero low byte. For Q4, magnitudes 9, 11, 13 and 15 need bit 7.
template<int bits> inline void accumulate(uint8x16_t ids,const float* x,float32x4_t* acc) {
    constexpr uint8x16_t high3={0xc7,0xc5,0xc2,0xbc,0x3c,0x42,0x45,0x47};
    constexpr uint8x16_t high4={0xcb,0xca,0xc9,0xc8,0xc7,0xc5,0xc2,0xbc,
                                0x3c,0x42,0x45,0x47,0x48,0x49,0x4a,0x4b};
    constexpr uint8x16_t low4={128,128,128,128,0,0,0,0,0,0,0,0,128,128,128,128};
    auto hi=vqtbl1q_u8(bits==3 ? high3 : high4,ids);
    auto lo=bits==3 ? vdupq_n_u8(0) : vqtbl1q_u8(low4,ids);
    auto p=vreinterpretq_f16_u8(vzip1q_u8(lo,hi));
    auto q=vreinterpretq_f16_u8(vzip2q_u8(lo,hi));
    acc[0]=vfmaq_f32(acc[0],vcvt_f32_f16(vget_low_f16(p)),vld1q_f32(x));
    acc[1]=vfmaq_f32(acc[1],vcvt_high_f32_f16(p),vld1q_f32(x+4));
    acc[2]=vfmaq_f32(acc[2],vcvt_f32_f16(vget_low_f16(q)),vld1q_f32(x+8));
    acc[3]=vfmaq_f32(acc[3],vcvt_high_f32_f16(q),vld1q_f32(x+12));
}

inline float reduce(const float32x4_t* a) {
    return vaddvq_f32(vaddq_f32(vaddq_f32(a[0],a[2]),vaddq_f32(a[1],a[3])));
}

template<int bits> void lookup(const Map& q,const float* input,float* y) {
    alignas(16) float tmp[128];
    const float* x=q.project(input,tmp);
    for(int row=0;row<q.m;++row) {
        float32x4_t acc[4]={};
        float total=0;
        for(int base=0;base<q.n;base+=64) {
            int k=row*q.n+base;
            Codes<bits> code(q.codes.data()+k*bits/8);
            for(int j=0;j<4;j++) accumulate<bits>(code.id[j],x+base+16*j,acc);
            if constexpr(bits==4) {
                total+=reduce(acc)*f16(q.scale[k/64]);
                for(auto& a:acc) a=vdupq_n_f32(0);
            }
        }
        if constexpr(bits==3) total=reduce(acc)*f16(q.scale[row]);
        y[row]=total;
    }
}

struct Input8 {
    int8x16_t v[4];
    float scale;
    explicit Input8(const float* x) {
        auto peak=vdupq_n_f32(0);
        for(int i=0;i<64;i+=4) peak=vmaxq_f32(peak,vabsq_f32(vld1q_f32(x+i)));
        float high=vmaxvq_f32(peak);
        scale=high/127;
        auto gain=vdupq_n_f32(high>0 ? 127/high : 0);
        auto quant=[&](int i) {return vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x+i),gain));};
        for(int j=0;j<4;++j) {
            int i=16*j;
            auto p=vmovn_high_s32(vmovn_s32(quant(i)),quant(i+4));
            auto t=vmovn_high_s32(vmovn_s32(quant(i+8)),quant(i+12));
            v[j]=vmovn_high_s16(vmovn_s16(p),t);
        }
    }
};

template<int bits> inline int32x4_t dot8(const uint8_t* p,const Input8& x) {
    constexpr int8x16_t q3={-7,-5,-3,-1,1,3,5,7};
    constexpr int8x16_t q4={-15,-13,-11,-9,-7,-5,-3,-1,1,3,5,7,9,11,13,15};
    Codes<bits> code(p);
    int8x16_t w[4];
    for(int j=0;j<4;j++) w[j]=vqtbl1q_s8(bits==3 ? q3 : q4,code.id[j]);
#ifdef __ARM_FEATURE_DOTPROD
    int32x4_t total={};
    for(int j=0;j<4;j++) total=vdotq_s32(total,w[j],x.v[j]);
    return total;
#else
    // At most eight 15 * 127 products per signed lane before widening.
    int16x8_t a={},b={};
    for(int j=0;j<4;j++) {
        a=vmlal_s8(a,vget_low_s8(w[j]),vget_low_s8(x.v[j]));
        b=vmlal_high_s8(b,w[j],x.v[j]);
    }
    return vpaddlq_s16(vaddq_s16(a,b));
#endif
}

// The same temporary activation precision and reduction order for every format.
template<int bits> void integer(const Map& q,const float* input,float* y) {
    alignas(16) float tmp[128];
    const float* x=q.project(input,tmp);
    for(int k=0;k<q.n/64;k++) {
        Input8 a(x+64*k);
        for(int i=0;i<q.m;i+=4) {
            int32x4_t d[4];
            for(int r=0;r<4;++r)
                d[r]=dot8<bits>(q.codes.data()+((i+r)*q.n/64+k)*8*bits,a);
            auto sum=vpaddq_s32(vpaddq_s32(d[0],d[1]),vpaddq_s32(d[2],d[3]));
            float32x4_t scales;
            if(bits==3 || q.n==64) scales=as_cpu::scales(q.scale.data()+i);
            else {
                auto p=vld2_u16(q.scale.data()+i*2);
                scales=vcvt_f32_f16(vreinterpret_f16_u16(p.val[k]));
            }
            auto factor=vmulq_n_f32(scales,a.scale);
            auto prev=k ? vld1q_f32(y+i) : vdupq_n_f32(0);
            vst1q_f32(y+i,vfmaq_f32(prev,vcvtq_f32_s32(sum),factor));
        }
    }
}
} // namespace as2
