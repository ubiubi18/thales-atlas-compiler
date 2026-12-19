// Stream the tied Q5_K vocabulary in short strips. Keep each unpacked set of
// 32 weights in registers while several independent Q8_K activations use it.
#pragma once
#include "batch_common.hpp"
extern "C" void atlas_set_head(Chunk fn);

namespace au {
constexpr int inputs=1024, vocab=151936, blocks=4, row_bytes=704, stride=1168;

struct Factors {
    int16x8_t scales, mins;
    explicit Factors(const uint8_t* bytes) {
        uint8x8_t first=vld1_u8(bytes);
        uint32_t last;
        memcpy(&last,bytes+8,4);
        auto tail=vcreate_u8(uint64_t(last) | (uint64_t(last>>4)<<32));
        auto lo=vand_u8(first,vdup_n_u8(63));
        auto hi=vorr_u8(vand_u8(tail,vdup_n_u8(15)),vshl_n_u8(vshr_n_u8(first,6),4));
        auto pair=vzip_u32(vreinterpret_u32_u8(lo),vreinterpret_u32_u8(hi));
        scales=vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(pair.val[0])));
        mins=vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(pair.val[1])));
    }
};

// The optional panel interleaves activations by 32 features. It exists for one
// worker chunk only. All variants hoist the Q8 factors and sums out of the row loop.
template<int B, bool panel> struct Inputs {
    const uint8_t *base;
    float d[blocks][B];
    int16x8_t sums[blocks][B];
    alignas(16) int8_t scratch[panel ? blocks*B*256 : 1];

    explicit Inputs(const uint8_t* p):base(p) {
        for (int k=0;k<blocks;k++) for (int b=0;b<B;b++) {
            auto v=base+stride*b+292*k;
            d[k][b]=factor(v);
            auto bs=reinterpret_cast<const int16_t*>(v+260);
            sums[k][b]=vpaddq_s16(vld1q_s16(bs),vld1q_s16(bs+8));
            if constexpr(panel) {
                for (int j=0;j<8;j++)
                    memcpy(scratch+((k*8+j)*B+b)*32, v+4+32*j,32);
            }
        }
    }
    inline const int8_t* get(int k,int j,int b) const {
        if constexpr(panel) return scratch+((k*8+j)*B+b)*32;
        return reinterpret_cast<const int8_t*>(base+stride*b+292*k+4+32*j);
    }
};

template<int j> inline int8x16_t unpack(const uint8_t* lo, uint8x16_t hi) {
    auto low=vld1q_u8(lo+32*(j/2));
    if constexpr(j%2) low=vshrq_n_u8(low,4);
    if constexpr(j>0) hi=vshrq_n_u8(hi,j);
    return vreinterpretq_s8_u8(vandq_u8(vsliq_n_u8(low,hi,4),vdupq_n_u8(31)));
}

template<int j, int B, bool panel>
inline void group(const uint8_t* w, const Inputs<B,panel>& x, int k, int16x8_t scales, int32x4_t* acc) {
    auto a=unpack<j>(w+48,vld1q_u8(w+16));
    auto c=unpack<j>(w+64,vld1q_u8(w+32));
    int sc=vgetq_lane_s16(scales,j);
    for (int b=0;b<B;b++) {
        const auto* v=x.get(k,j,b);
#ifdef __ARM_FEATURE_DOTPROD
        auto dot=vdotq_s32(vdotq_s32(vdupq_n_s32(0),a,vld1q_s8(v)),c,vld1q_s8(v+16));
#else
        // At most four 5-bit times signed 8-bit products per 16-bit lane.
        auto dot=partial(a,c,v);
#endif
        acc[b]=vmlaq_n_s32(acc[b],dot,sc);
    }
}

template<int B,bool panel>
void strip(const uint8_t* weight,const uint8_t* input,float* output,int rows,int first,int end) {
    Inputs<B,panel> x(input);
    for (int i=first;i<end;i++) {
        float total[B]={};
        for (int k=0;k<blocks;k++) {
            auto w=weight+size_t(i)*row_bytes+176*k;
            Factors factors(w+4);
            int32x4_t a[B]={}, c[B]={};
            group<0>(w,x,k,factors.scales,a); group<1>(w,x,k,factors.scales,c);
            group<2>(w,x,k,factors.scales,a); group<3>(w,x,k,factors.scales,c);
            group<4>(w,x,k,factors.scales,a); group<5>(w,x,k,factors.scales,c);
            group<6>(w,x,k,factors.scales,a); group<7>(w,x,k,factors.scales,c);
            for (int b=0;b<B;b++) {
                auto s=x.sums[k][b];
                auto m=vmull_s16(vget_low_s16(s),vget_low_s16(factors.mins));
                m=vmlal_high_s16(m,s,factors.mins);
                int products=vaddvq_s32(vaddq_s32(a[b],c[b]));
                float d=x.d[k][b]*fp16(w), dm=x.d[k][b]*fp16(w+2);
                total[b]+=d*products-dm*vaddvq_s32(m);
            }
        }
        for (int b=0;b<B;b++) output[i+b*rows]=total[b];
    }
}

struct Counts {
    atomic<uint64_t> chunks{0}, outputs{0}, decoded_rows{0};
    void clear() {chunks=0;outputs=0;decoded_rows=0;}
};
static Counts tally;

template<int width,bool panel=false>
void apply(const void* weights,const void* input,void* output,int n,int rows,
           int first,int end,int from,int until) {
    if (n!=inputs || rows>vocab || first<0 || first>=end || end>rows || from<0 || until<=from) abort();
    auto w=static_cast<const uint8_t*>(weights);
    auto x=static_cast<const uint8_t*>(input);
    auto y=static_cast<float*>(output);
    int groups=0;
    for (int t=from;t<until;groups++) {
        auto src=x+stride*t;
        auto dst=y+rows*t;
        if (width>=8 && until-t>=8) {
            strip<8,panel>(w,src,dst,rows,first,end); t+=8;
        } else if (width>=4 && until-t>=4) {
            strip<4,panel>(w,src,dst,rows,first,end); t+=4;
        } else if (width>=2 && until-t>=2) {
            strip<2,panel>(w,src,dst,rows,first,end); t+=2;
        } else {
            strip<1,panel>(w,src,dst,rows,first,end); ++t;
        }
    }
    if (verify) {
        tally.chunks.fetch_add(1,memory_order_relaxed);
        tally.outputs.fetch_add((until-from)*(end-first),memory_order_relaxed);
        tally.decoded_rows.fetch_add(groups*(end-first),memory_order_relaxed);
    }
}

struct Candidate { const char* name; Chunk fn; size_t scratch; };
static const Candidate choices[]={
    {"native",nullptr,0}, {"row",apply<1>,sizeof(Inputs<1,false>)},
    {"joint2",apply<2>,sizeof(Inputs<2,false>)}, {"joint4",apply<4>,sizeof(Inputs<4,false>)},
    {"joint8",apply<8>,sizeof(Inputs<8,false>)}, {"panel4",apply<4,true>,sizeof(Inputs<4,true>)}};
} // namespace au
