// Reuse a decoded weight group across four or eight Q8_K columns. Keep one
// scaled floating-point sum per request and preserve the original block order.
#pragma once
#include "au_head.hpp"

namespace au2 {
enum Layout { direct, panel, transposed };
constexpr int max_blocks=12;

// Each chunk is private to the calling ggml thread. Buffer size is bounded
// by the two supported input widths, 1024 and 3072.
template<int B,Layout layout, bool head> struct Activations {
    static constexpr int limit=head ? 4 : max_blocks;
    const uint8_t* src;
    int stride;
    float32x4_t gain[limit][B/4];
    int16x8_t sums[head ? 4 : 1][head ? B : 1];
    alignas(16) int8_t scratch[layout==direct ? 1 : B*limit*256];

    Activations(const uint8_t* x,int blocks):src(x),stride(blocks*292) {
        for(int k=0;k<blocks;++k) for(int b=0;b<B;b+=4) {
            float s[4];
            for(int i=0;i<4;i++) {
                auto p=x+(b+i)*stride+k*292;
                s[i]=factor(p);
                if constexpr(head) {
                    auto z=reinterpret_cast<const int16_t*>(p+260);
                    sums[k][b+i]=vpaddq_s16(vld1q_s16(z),vld1q_s16(z+8));
                }
                if constexpr(layout==panel) {
                    for(int j=0;j<8;j++)
                        memcpy(scratch+((k*8+j)*B+b+i)*32,p+4+j*32,32);
                }
            }
            gain[k][b/4]=vld1q_f32(s);
            if constexpr(layout==transposed) {
                for(int j=0;j<16;++j) {
                    const uint8_t* p=x+b*stride+292*k+4+j*16;
                    uint32x4x4_t a;
                    for(int i=0;i<4;i++) a.val[i]=vreinterpretq_u32_u8(vld1q_u8(p+i*stride));
                    auto dst=scratch+((k*8+j/2)*B+b)*32+(j%2)*64;
                    vst4q_u32(reinterpret_cast<uint32_t*>(dst),a);
                }
            }
        }
    }

    inline const int8_t* at(int k,int j,int b) const {
        if constexpr(layout==direct)
            return reinterpret_cast<const int8_t*>(src+b*stride+292*k+4+j*32);
        return scratch+((k*8+j)*B+b)*32;
    }
};

inline int32x4_t four_sums(int32x4_t a,int32x4_t b,int32x4_t c,int32x4_t d) {
    return vpaddq_s32(vpaddq_s32(a,b),vpaddq_s32(c,d));
}

template<bool head> inline int32x4_t dot(int8x16_t a,int8x16_t c,const int8_t* p) {
#ifdef __ARM_FEATURE_DOTPROD
    return vdotq_s32(vdotq_s32(vdupq_n_s32(0),a,vld1q_s8(p)),c,vld1q_s8(p+16));
#else
    if constexpr(head) return partial(a,c,p);
    // Two products per signed lane. Even with -128 inputs, 2*127*128 fits.
    auto l=vld1q_s8(p),h=vld1q_s8(p+16);
    auto lo=vmull_s8(vget_low_s8(a),vget_low_s8(l));
    auto hi=vmull_high_s8(a,l);
    lo=vmlal_s8(lo,vget_low_s8(c),vget_low_s8(h));
    hi=vmlal_high_s8(hi,c,h);
    return vpadalq_s16(vpaddlq_s16(lo),hi);
#endif
}

#ifdef __ARM_FEATURE_DOTPROD
// Each lane represents a request. Each indexed set of four weights is
// broadcast to all four requests without a per-request horizontal reduction.
inline int32x4_t across(int8x16_t a,int8x16_t b,const int8_t* p) {
    int32x4_t x={},y={};
    x=vdotq_laneq_s32(x,vld1q_s8(p),a,0);
    y=vdotq_laneq_s32(y,vld1q_s8(p+16),a,1);
    x=vdotq_laneq_s32(x,vld1q_s8(p+32),a,2);
    y=vdotq_laneq_s32(y,vld1q_s8(p+48),a,3);
    x=vdotq_laneq_s32(x,vld1q_s8(p+64),b,0);
    y=vdotq_laneq_s32(y,vld1q_s8(p+80),b,1);
    x=vdotq_laneq_s32(x,vld1q_s8(p+96),b,2);
    y=vdotq_laneq_s32(y,vld1q_s8(p+112),b,3);
    return vaddq_s32(x,y);
}
#endif

template<int j,int B,Layout layout,bool head>
inline void group(const uint8_t* w,const Activations<B,layout,head>& x,int k,
                  int16x8_t scales,int32x4_t* acc) {
    int8x16_t a,c;
    if constexpr(head) {
        a=au::unpack<j>(w+48,vld1q_u8(w+16));
        c=au::unpack<j>(w+64,vld1q_u8(w+32));
    } else {
        auto bytes=vld1q_u8(w+8+16*j);
        auto table=vld1q_s8(iq_values);
        a=vqtbl1q_s8(table,vandq_u8(bytes,vdupq_n_u8(15)));
        c=vqtbl1q_s8(table,vshrq_n_u8(bytes,4));
    }
    int sc=vgetq_lane_s16(scales,j);
    if constexpr(layout==transposed) {
#ifdef __ARM_FEATURE_DOTPROD
        for(int b=0;b<B;b+=4)
            acc[b/4]=vmlaq_n_s32(acc[b/4],across(a,c,x.at(k,j,b)),sc);
#else
        static_assert(layout!=transposed,"requires NEON dot product");
#endif
    } else {
        for(int b=0;b<B;b++) acc[b]=vmlaq_n_s32(acc[b],dot<head>(a,c,x.at(k,j,b)),sc);
    }
}

inline int32x4_t base_term(int16x8_t s,int16x8_t m) {
    return vmlal_high_s16(vmull_s16(vget_low_s16(s),vget_low_s16(m)),s,m);
}

template<int B,Layout layout,bool head>
void strip(int blocks,const uint8_t* weights,const uint8_t* input,float* output,
           int rows,int first,int end) {
    constexpr int bytes=head ? 176 : 136;
    constexpr int lanes=layout==transposed ? B/4 : B;
    Activations<B,layout,head> x(input,blocks);
    for(int row=first;row<end;row++) {
        float32x4_t total[B/4]={};
        for(int k=0;k<blocks;k++) {
            const uint8_t* w=weights+(row*blocks+k)*bytes;
            int16x8_t scales,mins{};
            if constexpr(head) {
                au::Factors f(w+4);
                scales=f.scales;
                mins=f.mins;
            } else scales=iq_scales(w);
            int32x4_t a[lanes]={},c[lanes]={};
            group<0>(w,x,k,scales,a); group<1>(w,x,k,scales,c);
            group<2>(w,x,k,scales,a); group<3>(w,x,k,scales,c);
            group<4>(w,x,k,scales,a); group<5>(w,x,k,scales,c);
            group<6>(w,x,k,scales,a); group<7>(w,x,k,scales,c);
            for(int i=0;i<lanes;i++) a[i]=vaddq_s32(a[i],c[i]);
            for(int t=0;t<B/4;t++) {
                int32x4_t p;
                if constexpr(layout==transposed) p=a[t];
                else p=four_sums(a[4*t],a[4*t+1],a[4*t+2],a[4*t+3]);
                auto d=vmulq_n_f32(x.gain[k][t],fp16(w));
                if constexpr(head) {
                    auto s=x.sums[k]+t*4;
                    auto bias=four_sums(base_term(s[0],mins),base_term(s[1],mins),
                                        base_term(s[2],mins),base_term(s[3],mins));
                    auto dm=vmulq_n_f32(x.gain[k][t],fp16(w+2));
                    auto correction=vmulq_f32(dm,vcvtq_f32_s32(bias));
                    auto value=vfmaq_f32(vnegq_f32(correction),d,vcvtq_f32_s32(p));
                    total[t]=vaddq_f32(total[t],value);
                } else total[t]=vfmaq_f32(total[t],d,vcvtq_f32_s32(p));
            }
        }
        for(int t=0;t<B/4;t++) {
            float tmp[4];
            vst1q_f32(tmp,total[t]);
            for(int i=0;i<4;i++) output[row+(4*t+i)*rows]=tmp[i];
        }
    }
}

template<int width,Layout layout,bool head>
void apply(const void* weights,const void* input,void* output,int n,int rows,
           int first,int end,int from,int until) {
    if((n!=1024 && (head || n!=3072)) || first<0 || first>=end || end>rows ||
       from<0 || from>=until) abort();
    auto w=static_cast<const uint8_t*>(weights);
    auto x=static_cast<const uint8_t*>(input);
    auto y=static_cast<float*>(output);
    int t=from;
    int stride=n/256*292;
    for(;t+4<=until;) {
        if(width==8 && t+8<=until) {
            strip<8,layout,head>(n/256,w,x+t*stride,y+t*rows,rows,first,end);
            t+=8;
        } else {
            strip<4,layout,head>(n/256,w,x+t*stride,y+t*rows,rows,first,end);
            t+=4;
        }
    }
    if(t<until) {
        if constexpr(head) au::apply<4>(weights,input,output,n,rows,first,end,t,until);
        else dispatch<3>(weights,input,output,n,rows,first,end,t,until);
    }
}

#ifndef __ARM_FEATURE_DOTPROD
// Cortex-A72 has no SDOT. Stream four already aligned columns from the
// panel and keep a single vector accumulator per request across the groups.
template<Layout layout,bool head>
void stream(const void* weights,const void* input,void* output,int n,int rows,
            int first,int end,int from,int until) {
    auto x=static_cast<const uint8_t*>(input);
    auto y=static_cast<float*>(output);
    int blocks=n/256;
    int t=from;
    for(;t+4<=until;t+=4) {
        Activations<4,layout,head> active(x+t*blocks*292,blocks);
        for(int i=first;i<end;++i) {
            float32x4_t sum={};
            for(int k=0;k<blocks;k++) {
                auto w=static_cast<const uint8_t*>(weights)+(i*blocks+k)*(head ? 176 : 136);
                int32x4_t z[4]={};
                int16x8_t mins{};
                if constexpr(head) {
                    au::Factors f(w+4);
                    mins=f.mins;
                    group<0>(w,active,k,f.scales,z); group<1>(w,active,k,f.scales,z);
                    group<2>(w,active,k,f.scales,z); group<3>(w,active,k,f.scales,z);
                    group<4>(w,active,k,f.scales,z); group<5>(w,active,k,f.scales,z);
                    group<6>(w,active,k,f.scales,z); group<7>(w,active,k,f.scales,z);
                } else {
                    for(int j=0;j<8;j++) {
                        auto v=vld1q_u8(w+8+16*j);
                        auto a=vqtbl1q_s8(vld1q_s8(iq_values),vandq_u8(v,vdupq_n_u8(15)));
                        auto c=vqtbl1q_s8(vld1q_s8(iq_values),vshrq_n_u8(v,4));
                        int sc=multiplier(w,j);
                        for(int b=0;b<4;b++)
                            z[b]=vmlaq_n_s32(z[b],dot<false>(a,c,active.at(k,j,b)),sc);
                    }
                }
                auto result=vcvtq_f32_s32(four_sums(z[0],z[1],z[2],z[3]));
                auto d=vmulq_n_f32(active.gain[k][0],fp16(w));
                if constexpr(head) {
                    auto s=active.sums[k];
                    auto bias=four_sums(base_term(s[0],mins),base_term(s[1],mins),
                                        base_term(s[2],mins),base_term(s[3],mins));
                    auto dm=vmulq_n_f32(active.gain[k][0],fp16(w+2));
                    auto correction=vmulq_f32(dm,vcvtq_f32_s32(bias));
                    sum=vaddq_f32(sum,vfmaq_f32(vnegq_f32(correction),d,result));
                } else sum=vfmaq_f32(sum,d,result);
            }
            float v[4];
            vst1q_f32(v,sum);
            for(int j=0;j<4;j++) y[(t+j)*rows+i]=v[j];
        }
    }
    if(t<until) {
        if constexpr(head) au::apply<4>(weights,input,output,n,rows,first,end,t,until);
        else dispatch<3>(weights,input,output,n,rows,first,end,t,until);
    }
}
#endif

template<bool head> vector<pair<string,Chunk>> candidates(int b) {
    Chunk baseline=dispatch<3>;
    if constexpr(head) baseline=b==8 ? au::apply<8> : au::apply<4,true>;
    vector<pair<string,Chunk>> options={{"cache",baseline},{"direct4",apply<4,direct,head>},
                                       {"panel4",apply<4,panel,head>}};
#ifdef __ARM_FEATURE_DOTPROD
    options.emplace_back("lane4",apply<4,transposed,head>);
#else
    options.emplace_back("stream4",stream<direct,head>);
    options.emplace_back("aligned4",stream<panel,head>);
#endif
    if(b==8) {
        if constexpr(!head) options.emplace_back("tile8",+[](const void* w,const void* x,void* y,
                int n,int rows,int first,int end,int start,int stop) {
            if(stop-start!=8) abort();
            tile<8>(n,rows,(const uint8_t*)w,(const uint8_t*)x,(float*)y,first,end,start);
        });
        options.emplace_back("direct8",apply<8,direct,head>);
        options.emplace_back("panel8",apply<8,panel,head>);
#ifdef __ARM_FEATURE_DOTPROD
        options.emplace_back("lane8",apply<8,transposed,head>);
#endif
    }
    return options;
}
} // namespace au2
