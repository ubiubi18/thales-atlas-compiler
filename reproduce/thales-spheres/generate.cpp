// Frozen 16-character next-character network. No batching across prompts.
#include <arm_neon.h>
#include <cstdint>
#include <cstring>

namespace {
constexpr int H=128, V=65, C=16;
using Byte=int8_t;
using I32=int32x4_t;
using I8=int8x16_t;
struct Model {
    const Byte *embedding;
    const Byte *weight;
    const int32_t *bias;
    const Byte *head;
    const int32_t *offset;
    const int16_t *contributions;
    const Byte *magnitudes;
    const Byte *corrections;
    const Byte *hot_index;
};

// Four features and four outputs per vector, interleaved by output group.
template<int K, int M, int Groups>
inline void dot(const Byte* w, const Byte* x, const int32_t* b, int32_t* y) {
    static_assert(K%16==0 && M%(Groups*4)==0);
    for (int i=0; i<M; i+=Groups*4) {
        I32 s[Groups];
        #pragma clang loop unroll(full)
        for (int g=0; g<Groups; ++g) s[g]=vld1q_s32(b+i+4*g);
        #pragma clang loop unroll(disable)
        for (int j=0; j<K; j+=16) {
            I8 u=vld1q_s8(x+j);
            #pragma clang loop unroll(full)
            for (int g=0; g<Groups; ++g) {
                s[g]=vdotq_laneq_s32(s[g],vld1q_s8(w+(0*Groups+g)*16),u,0);
                s[g]=vdotq_laneq_s32(s[g],vld1q_s8(w+(1*Groups+g)*16),u,1);
                s[g]=vdotq_laneq_s32(s[g],vld1q_s8(w+(2*Groups+g)*16),u,2);
                s[g]=vdotq_laneq_s32(s[g],vld1q_s8(w+(3*Groups+g)*16),u,3);
            }
            w+=64*Groups;
        }
        #pragma clang loop unroll(full)
        for (int g=0; g<Groups; ++g) vst1q_s32(y+i+g*4,s[g]);
    }
}

template<int K>
inline void rows(const Byte* w, const Byte* x, const int32_t* b, int32_t* y) {
    for (int i=0; i<H; i+=8) {
        I32 s[8]={};
        #pragma clang loop unroll(disable)
        for (int j=0; j<K; j+=16) {
            I8 u=vld1q_s8(x+j);
            #pragma clang loop unroll(full)
            for (int k=0; k<8; ++k)
                s[k]=vdotq_s32(s[k],vld1q_s8(w+(i+k)*K+j),u);
        }
        for (int k=0; k<8; k+=4) {
            I32 left=vpaddq_s32(s[k],s[k+1]), right=vpaddq_s32(s[k+2],s[k+3]);
            vst1q_s32(y+i+k,vaddq_s32(vpaddq_s32(left,right),vld1q_s32(b+i+k)));
        }
    }
}

template<int Width, int Groups, int Banks>
inline void layer(const Model& m, const uint8_t* history, int32_t* y) {
    alignas(16) Byte x[C*Width];
    for (int j=0; j<C; ++j) {
        int token=history[j]+V*(j%Banks);
        std::memcpy(x+Width*j,m.embedding+Width*token,Width);
    }
    if constexpr (Groups==0) rows<C*Width>(m.weight,x,m.bias,y);
    else dot<C*Width,H,Groups>(m.weight,x,m.bias,y);
}

inline void correct(const Model& m, const uint8_t* history, int32_t* y) {
    if (m.corrections) {
        const Byte* p=m.corrections;
        for (; p[3]!=0; p+=4) {
            if (history[p[0]]==p[1]) y[p[2]]+=int(p[3])*65536;
        }
    }
}

inline void lookup(const Model& m, const uint8_t* history, int32_t* y) {
    // Per-column centres have been folded into the bias. Accumulate in 32 bits.
    for (int j=0; j<H; j+=32) {
        I32 a[8];
        for (int k=0;k<8;++k) a[k]=vld1q_s32(m.bias+j+4*k);
        #pragma clang loop unroll(disable)
        for (int i=0; i<C; ++i) {
            const int16_t *p=m.contributions+(i*V+history[i])*H+j;
            #pragma clang loop unroll(full)
            for (int k=0;k<4;++k) {
                int16x8_t t=vld1q_s16(p+k*8);
                a[2*k]=vaddw_s16(a[2*k],vget_low_s16(t));
                a[2*k+1]=vaddw_high_s16(a[2*k+1],t);
            }
        }
        for (int k=0;k<8;++k) vst1q_s32(y+j+4*k,a[k]);
    }
    correct(m,history,y);
}

template<int Shift>
inline void output(const Model& m, const int32_t* y, int32_t* z) {
    alignas(16) Byte hidden[H];
    for (int i=0; i<H; i+=16) {
        auto a=vcombine_s16(vqrshrn_n_s32(vld1q_s32(y+i),Shift),vqrshrn_n_s32(vld1q_s32(y+i+4),Shift));
        auto b=vcombine_s16(vqrshrn_n_s32(vld1q_s32(y+i+8),Shift),vqrshrn_n_s32(vld1q_s32(y+i+12),Shift));
        I8 v=vcombine_s8(vqmovn_s16(a),vqmovn_s16(b));
        vst1q_s8(hidden+i,vminq_s8(vmaxq_s8(v,vdupq_n_s8(0)),vdupq_n_s8(96)));
    }
    dot<H,64,8>(m.head,hidden,m.offset,z);
    I32 last=vdupq_n_s32(0);
    for (int i=0; i<H; i+=16)
        last=vdotq_s32(last,vld1q_s8(m.head+64*H+i),vld1q_s8(hidden+i));
    z[64]=m.offset[64]+vaddvq_s32(last);
}

template<int Width, int Groups, int Shift=8, int Banks=1>
void step(const Model& m, const uint8_t* history, int32_t* z) {
    alignas(16) int32_t y[H];
    if constexpr (Width==0) lookup(m,history,y);
    else layer<Width,Groups,Banks>(m,history,y);
    output<Shift>(m,y,z);
}

template<int Bit>
inline I8 component(uint8x16_t code, int8x16x2_t table) {
    I8 mag=vqtbl2q_s8(table,vshrq_n_u8(code,3));
    auto negative=vtstq_u8(code,vdupq_n_u8(1u<<Bit));
    return vbslq_s8(negative,vnegq_s8(mag),mag);
}

// Keep the first layer coded during inference. Three 32-byte magnitude tables
// and the low sign bits reconstruct all 256 corners directly in registers.
template<bool sphere>
void triples(const Model& m, const uint8_t* history, int32_t* z) {
    int8x16x3_t x[C];
    for (int j=0;j<C;++j) x[j]=vld3q_s8(m.embedding+48*history[j]);
    int8x16x2_t t[3];
    if constexpr(sphere)
        for (int k=0;k<3;++k) t[k]=vld1q_s8_x2(m.magnitudes+32*k);
    alignas(16) int32_t y[H];
    for (int i=0;i<H;++i) {
        I32 s0={},s1={},s2={};
        for (int j=0;j<C;++j) {
            uint8x16_t q=vreinterpretq_u8_s8(vld1q_s8(m.weight+16*(i*C+j)));
            I8 a,b,c;
            if constexpr(sphere) {
                a=component<2>(q,t[0]);
                b=component<1>(q,t[1]);
                c=component<0>(q,t[2]);
            } else {
                auto mask=vdupq_n_u8(224);
                a=vreinterpretq_s8_u8(vsubq_u8(vandq_u8(q,mask),vdupq_n_u8(112)));
                b=vreinterpretq_s8_u8(vsubq_u8(vandq_u8(vshlq_n_u8(q,3),mask),vdupq_n_u8(112)));
                c=vreinterpretq_s8_u8(vsubq_u8(vshlq_n_u8(q,6),vdupq_n_u8(96)));
            }
            s0=vdotq_s32(s0,a,x[j].val[0]);
            s1=vdotq_s32(s1,b,x[j].val[1]);
            s2=vdotq_s32(s2,c,x[j].val[2]);
        }
        y[i]=m.bias[i]+vaddvq_s32(vaddq_s32(vaddq_s32(s0,s1),s2));
    }
    output<10>(m,y,z);
}

// Cache only frequent characters. The cold path reads one contiguous block
// of 128 packed rows for that context position, retaining every original code.
void partial(const Model& m, const uint8_t* history, int32_t* z) {
    alignas(16) int32_t y[H];
    std::memcpy(y,m.bias,sizeof(y));
    int8x16x2_t t[3];
    for (int k=0;k<3;++k) t[k]=vld1q_s8_x2(m.magnitudes+32*k);
    for (int i=0;i<C;++i) {
        int slot=m.hot_index[history[i]];
        if (slot>=0) {
            auto p=m.contributions+(slot*C+i)*H;
            for (int j=0;j<H;j+=8) {
                int16x8_t a=vld1q_s16(p+j);
                vst1q_s32(y+j,vaddw_s16(vld1q_s32(y+j),vget_low_s16(a)));
                vst1q_s32(y+j+4,vaddw_high_s16(vld1q_s32(y+j+4),a));
            }
        } else {
            int8x16x3_t x=vld3q_s8(m.embedding+48*history[i]);
            auto p=m.weight+i*H*16;
            for (int j=0;j<H;j+=4) {
                I32 dots[4];
                #pragma clang loop unroll(full)
                for (int k=0;k<4;++k) {
                    uint8x16_t q=vreinterpretq_u8_s8(vld1q_s8(p+(j+k)*16));
                    I32 d=vdotq_s32(vdupq_n_s32(0),component<2>(q,t[0]),x.val[0]);
                    d=vdotq_s32(d,component<1>(q,t[1]),x.val[1]);
                    dots[k]=vdotq_s32(d,component<0>(q,t[2]),x.val[2]);
                }
                I32 a=vpaddq_s32(dots[0],dots[1]),b=vpaddq_s32(dots[2],dots[3]);
                vst1q_s32(y+j,vaddq_s32(vpaddq_s32(a,b),vld1q_s32(y+j)));
            }
        }
    }
    correct(m,history,y);
    output<10>(m,y,z);
}

template<int Recent, int Groups, bool cache>
void mixed(const Model& m, const uint8_t* history, int32_t* z) {
    constexpr int old=C-Recent;
    constexpr int features=old*16 + (cache ? 0 : Recent*48);
    alignas(16) Byte x[features];
    for (int j=0;j<old;++j)
        std::memcpy(x+16*j,m.embedding+16*(history[j]+(j%3)*V),16);
    if constexpr(!cache) {
        for (int j=old;j<C;++j)
            std::memcpy(x+16*old+48*(j-old),m.embedding+48*(V+history[j]),48);
    }
    alignas(16) int32_t y[H];
    if constexpr(Groups==0) rows<features>(m.weight,x,m.bias,y);
    else dot<features,H,Groups>(m.weight,x,m.bias,y);
    if constexpr(cache) {
        for (int j=0;j<Recent;++j) {
            const int16_t* row=m.contributions+H*(V*j+history[old+j]);
            for (int k=0;k<H;k+=8) {
                int16x8_t a=vld1q_s16(row+k);
                vst1q_s32(y+k,vaddw_s16(vld1q_s32(y+k),vget_low_s16(a)));
                vst1q_s32(y+k+4,vaddw_high_s16(vld1q_s32(y+k+4),a));
            }
        }
        correct(m,history+old,y);
    }
    output<8>(m,y,z);
}

using Step=void (*)(const Model&,const uint8_t*,int32_t*);
template<int Recent, bool use_cache>
Step mixed_layout(int groups) {
    if (groups==0) return mixed<Recent,0,use_cache>;
    if (groups==4) return mixed<Recent,4,use_cache>;
    return mixed<Recent,8,use_cache>;
}
template<int W, int Shift, int Banks>
Step layout(int groups) {
    if (groups==0) return step<W,0,Shift,Banks>;
    if (groups==4) return step<W,4,Shift,Banks>;
    return step<W,8,Shift,Banks>;
}
Step pick(const char* variant, int groups) {
    if (!std::strcmp(variant,"partial")) return partial;
    if (!std::strcmp(variant,"sphere")) return triples<true>;
    if (!std::strcmp(variant,"grid")) return triples<false>;
    if (!std::strcmp(variant,"table10")) return step<0,0,10>;
    if (!std::strcmp(variant,"table8")) return step<0,0>;
    if (!std::strcmp(variant,"dense48_shift10")) return layout<48,10,1>(groups);
    if (!std::strcmp(variant,"dense48")) return layout<48,8,1>(groups);
    if (!std::strcmp(variant,"dense32")) return layout<32,8,1>(groups);
    if (!std::strcmp(variant,"paired48")) return layout<24,8,2>(groups);
    if (!std::strcmp(variant,"triples48")) return layout<16,8,3>(groups);
    if (!std::strcmp(variant,"paired32")) return layout<16,8,2>(groups);
    if (!std::strcmp(variant,"recent2")) return mixed_layout<2,false>(groups);
    if (!std::strcmp(variant,"recent4")) return mixed_layout<4,false>(groups);
    if (!std::strcmp(variant,"cache2")) return mixed_layout<2,true>(groups);
    if (!std::strcmp(variant,"cache4")) return mixed_layout<4,true>(groups);
    return nullptr;
}
} // namespace

extern "C" int scores(const Model* m,const char* variant,int groups,const uint8_t* tokens,int n,int32_t* out) {
    Step f=pick(variant,groups);
    if (!f) return -1;
    for (int i=0;i<n;++i) f(*m,tokens+i,out+i*V);
    return 0;
}

extern "C" int generate(const Model* m,const char* variant,int groups,const uint8_t* prompts,
                         int count,int steps,uint8_t* out) {
    Step f=pick(variant,groups);
    if (!f) return -1;
    for (int i=0;i<count;++i) {
        uint8_t history[C];
        std::memcpy(history,prompts+i*C,C);
        for (int j=0;j<steps;++j) {
            alignas(16) int32_t z[V];
            f(*m,history,z);
            int best=0;
            for (int k=1;k<V;++k) if (z[k]>z[best]) best=k;
            std::memmove(history,history+1,C-1);
            out[i*steps+j]=history[C-1]=static_cast<uint8_t>(best);
        }
    }
    return 0;
}
