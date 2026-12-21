// Isolated native experiment on the published M1 inference kernels.
// All production entry points are unchanged. Each test plan owns one flat allocation.
#define DEPLOY_LIBRARY
#include "deploy.cpp"
#include <cstddef>
#include <limits>

namespace lab {
enum Format { R16=0, Hot=1, PackedHot=2, Bits12=3, Bits10=4, Bits8=5, Ahead=6, Wide=7,
              WideAhead=8, Mix10=9, Hint10=10, Mix8=11, Hint8=12 };
struct Index { uint8_t primary, add; };
struct Metadata { int16_t origin; uint16_t begin; };
struct alignas(16) Plan {
    Model model;
    Step run;
    alignas(16) Byte old[H*Old*16], head[V*H];
    int32_t bias[H], offset[V];
    uint8_t alphabet[V];
    Index index[V];
    uint8_t nrows,hot,wide,slim;
    const Byte* data() const { return reinterpret_cast<const Byte*>(model.contributions); }
};
static_assert(offsetof(Plan,model)==0);
constexpr int scales[]={10,14,16,18};
inline const Plan& as_plan(const Model& m) { return *reinterpret_cast<const Plan*>(&m); }

inline void history_dot(const Model& m,const uint8_t* h,int32_t* y) {
    alignas(16) Byte x[Old*16];
    auto& a=as_plan(m);
    if(a.slim) {
        for(int j=0;j<Old;++j) {
            Index ix=a.index[h[j]];
            auto* start=m.embedding+(j%3)*16;
            auto v=vld1q_s8(start+ix.primary*D);
            if(ix.add) v=vaddq_s8(v,vld1q_s8(start+ix.add*D));
            vst1q_s8(x+16*j,v);
        }
    } else for(int j=0;j<Old;++j) std::memcpy(x+16*j,m.embedding+16*(h[j]+(j%3)*V),16);
    dot<Old*16,H,8>(m.weight,x,m.bias,y);
}

inline void add16(const int16_t* p,int32_t* y) {
    for(int i=0;i<H;i+=8) {
        auto a=vld1q_s16(p+i);
        vst1q_s32(y+i,vaddw_s16(vld1q_s32(y+i),vget_low_s16(a)));
        vst1q_s32(y+i+4,vaddw_high_s16(vld1q_s32(y+i+4),a));
    }
}

// Decode the original eight-bit triples only for an unseen character.
// The 3-bit X/Y magnitudes and 2-bit Z magnitudes include their own signs.
template<int Shift,int Mask,int Sign,int M>
inline I8 coord(uint8x16_t code) {
    auto u=vandq_u8(vshrq_n_u8(code,Shift),vdupq_n_u8(Mask));
    auto v=vreinterpretq_s8_u8(vaddq_u8(vaddq_u8(u,u),vdupq_n_u8(1)));
    if constexpr(M==2) v=vaddq_s8(v,v);
    return vbslq_s8(vtstq_u8(code,vdupq_n_u8(Sign)),vnegq_s8(v),v);
}
inline void packed_miss(const Byte* w,const Byte* e,int scale,int32_t* y) {
    auto x=vld3q_s8(e);
    for(int i=0;i<H;i+=4) {
        I32 d[4];
        #pragma clang loop unroll(full)
        for(int t=0;t<4;t++) {
            auto c=vreinterpretq_u8_s8(vld1q_s8(w+(i+t)*16));
            auto a=vdotq_s32(vdupq_n_s32(0),coord<6,3,4,1>(c),x.val[0]);
            a=vdotq_s32(a,coord<4,3,2,1>(c),x.val[1]);
            d[t]=vdotq_s32(a,coord<3,1,1,2>(c),x.val[2]);
        }
        auto s=vpaddq_s32(vpaddq_s32(d[0],d[1]),vpaddq_s32(d[2],d[3]));
        vst1q_s32(y+i,vmlaq_n_s32(vld1q_s32(y+i),s,scale));
    }
}

// A: retain only the most frequent full rows, recompute other contributions.
template<bool packed>
void hybrid(const Model& m,const uint8_t* h,int32_t* z) {
    const auto& a=as_plan(m);
    alignas(16) int32_t y[H];
    history_dot(m,h,y);
    const auto* w=a.data()+a.nrows*Recent*H*2;
    const auto* cold=w+(packed ? 16 : D)*Recent*H;
    for(int k=0;k<Recent;++k) {
        int n=a.index[h[Old+k]].primary;
        if(n<a.nrows) add16(m.contributions+(n*Recent+k)*H,y);
        else {
            auto e=cold+(n-a.nrows)*D;
            if constexpr(packed) packed_miss(w+k*H*16,e,scales[k],y);
            else dot<D,H,8>(w+k*H*D,e,y,y);
        }
    }
    output<8>(m,y,z);
}

// D: most characters use one row. Other characters add an exact shared difference.
template<bool hint, bool doubled>
void shared(const Model& m,const uint8_t* h,int32_t* z) {
    const auto& a=as_plan(m);
    Index r[4];
    const int16_t* p[4];
    int mask=0;
    for(int k=0;k<Recent;++k) {
        r[k]=a.index[h[Old+k]];
        p[k]=m.contributions+(r[k].primary*Recent+k)*H;
        mask|=r[k].add;
        if constexpr(hint) {
            __builtin_prefetch(p[k],0,3);
            __builtin_prefetch(p[k]+64,0,3);
        }
    }
    alignas(16) int32_t y[H];
    history_dot(m,h,y);
    for(int i=0;i<H;i+=8) {
        auto u=vld1q_s16(p[0]+i),v=vld1q_s16(p[1]+i);
        auto w=vld1q_s16(p[2]+i),x=vld1q_s16(p[3]+i);
        auto lo=vaddq_s32(vaddl_s16(vget_low_s16(u),vget_low_s16(v)),
                          vaddl_s16(vget_low_s16(w),vget_low_s16(x)));
        auto hi=vaddq_s32(vaddl_high_s16(u,v),vaddl_high_s16(w,x));
        if constexpr(doubled) {
            lo=vshlq_n_s32(lo,1);
            hi=vshlq_n_s32(hi,1);
        }
        vst1q_s32(y+i,vaddq_s32(vld1q_s32(y+i),lo));
        vst1q_s32(y+i+4,vaddq_s32(vld1q_s32(y+i+4),hi));
    }
    if(mask) for(int k=0;k<Recent;++k) if(r[k].add) {
        const auto* t=m.contributions+(r[k].add*Recent+k)*H;
        if constexpr(doubled) {
            for(int i=0;i<H;i+=8) {
                auto u=vld1q_s16(t+i);
                vst1q_s32(y+i,vaddq_s32(vld1q_s32(y+i),vshll_n_s16(vget_low_s16(u),1)));
                vst1q_s32(y+i+4,vaddq_s32(vld1q_s32(y+i+4),vshll_high_n_s16(u,1)));
            }
        } else add16(t,y);
    }
    output<8>(m,y,z);
}

// C: an exact origin and integer spacing per row, low-bit planes, sparse carries.
// Restoring to a wider type before summation also handles negative shifts.
template<int bits,int lane>
inline void accumulate(const Byte* src,uint8x16_t low,int factor,int32_t* y) {
    constexpr int n=bits-8;
    auto b=vld1q_s8(src);
    auto l=vmovl_s8(vget_low_s8(b)),h=vmovl_high_s8(b);
    if constexpr(n>0) {
        if constexpr(lane>0) low=vshrq_n_u8(low,lane*n);
        low=vandq_u8(low,vdupq_n_u8((1<<n)-1));
        l=vorrq_s16(vshlq_n_s16(l,n),vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(low))));
        h=vorrq_s16(vshlq_n_s16(h,n),vreinterpretq_s16_u16(vmovl_high_u8(low)));
    }
    vst1q_s32(y,vmlal_n_s16(vld1q_s32(y),vget_low_s16(l),factor));
    vst1q_s32(y+4,vmlal_high_n_s16(vld1q_s32(y+4),l,factor));
    vst1q_s32(y+8,vmlal_n_s16(vld1q_s32(y+8),vget_low_s16(h),factor));
    vst1q_s32(y+12,vmlal_high_n_s16(vld1q_s32(y+12),h,factor));
}

template<int bits>
inline int add_packed(const Plan& a,int row,int scale,int32_t* y) {
    constexpr int stride=bits==8 ? 8 : 2;
    constexpr int bytes=H*bits/8;
    auto* data=a.data()+a.hot*Recent*H*2;
    const Byte* src=data+row*bytes;
    int rows=(a.nrows-a.hot)*Recent;
    const auto* meta=reinterpret_cast<const Metadata*>(data+rows*bytes);
    const auto* carry=reinterpret_cast<const uint8_t*>(meta+rows+1);
    int factor=scale*stride;
    if constexpr(bits==8) {
        for(int i=0;i<H;i+=16) accumulate<8,0>(src+i,vdupq_n_u8(0),factor,y+i);
    } else {
        constexpr int per=8/(bits-8);
        for(int i=0;i<H;i+=16*per) {
            auto low=vreinterpretq_u8_s8(vld1q_s8(src+H+i/per));
            accumulate<bits,0>(src+i,low,factor,y+i);
            accumulate<bits,1>(src+i+16,low,factor,y+i+16);
            if constexpr(bits==10) {
                accumulate<bits,2>(src+i+32,low,factor,y+i+32);
                accumulate<bits,3>(src+i+48,low,factor,y+i+48);
            }
        }
    }
    for(int i=meta[row].begin;i<meta[row+1].begin;++i)
        y[carry[i]&127]+=((carry[i]&128) ? -factor : factor)*(1<<bits);
    return meta[row].origin*scale;
}

template<int bits>
void compressed(const Model& m,const uint8_t* h,int32_t* z) {
    const auto& a=as_plan(m);
    alignas(16) int32_t y[H];
    history_dot(m,h,y);
    int b=0;
    for(int k=0;k<Recent;++k) {
        auto r=a.index[h[Old+k]];
        b+=add_packed<bits>(a,r.primary*Recent+k,scales[k],y);
        if(r.add) b+=add_packed<bits>(a,r.add*Recent+k,scales[k],y);
    }
    for(int i=0;i<H;i+=4) vst1q_s32(y+i,vaddq_s32(vld1q_s32(y+i),vdupq_n_s32(b)));
    output<8>(m,y,z);
}

// A + C (+ D): frequent full rows, compressed cold rows and optional additive reuse.
template<int bits,bool hint>
void tiered(const Model& m,const uint8_t* h,int32_t* z) {
    const auto& a=as_plan(m);
    Index r[4];
    for(int k=0;k<Recent;++k) {
        r[k]=a.index[h[Old+k]];
        if constexpr(hint) {
            int row=r[k].primary;
            auto* p=a.data()+std::min<int>(row,a.hot)*Recent*H*2
                  +(row<a.hot ? k*H*2 : ((row-a.hot)*Recent+k)*H*bits/8);
            __builtin_prefetch(p,0,3);
            if constexpr(bits==10) __builtin_prefetch(p+128,0,3);
        }
    }
    alignas(16) int32_t y[H];
    history_dot(m,h,y);
    int origin=0;
    for(int k=0;k<Recent;++k) {
        int j=r[k].primary;
        if(j<a.hot) {
            const auto* p=m.contributions+(j*Recent+k)*H;
            if(!a.wide) add16(p,y);
            else for(int i=0;i<H;i+=8) {
                auto u=vld1q_s16(p+i);
                vst1q_s32(y+i,vaddq_s32(vld1q_s32(y+i),vshll_n_s16(vget_low_s16(u),1)));
                vst1q_s32(y+i+4,vaddq_s32(vld1q_s32(y+i+4),vshll_high_n_s16(u,1)));
            }
        } else origin+=add_packed<bits>(a,(j-a.hot)*Recent+k,scales[k],y);
        if(r[k].add) origin+=add_packed<bits>(a,(r[k].add-a.hot)*Recent+k,scales[k],y);
    }
    for(int i=0;i<H;i+=4) vst1q_s32(y+i,vaddq_s32(vld1q_s32(y+i),vdupq_n_s32(origin)));
    output<8>(m,y,z);
}

constexpr Step modes[]={shared<false,false>,hybrid<false>,hybrid<true>,
                        compressed<12>,compressed<10>,compressed<8>,shared<true,false>,shared<false,true>,
                        shared<true,true>,tiered<10,false>,tiered<10,true>,tiered<8,false>,tiered<8,true>};
} // namespace lab

extern "C" size_t core_bytes() { return sizeof(lab::Plan); }

// In-memory test builder, called only with the checked study inputs.
// The expanded fixture and staging buffers are absent from the returned plan.
extern "C" bool build_local(void* mem,size_t cap,int kind,const uint8_t* full,
                            const uint8_t* map,int nrows,const uint8_t* payload,size_t bytes,int hot,int wide,int slim) {
    using namespace lab;
    if(!mem || reinterpret_cast<uintptr_t>(mem)%16 || kind<0 || kind>Hint8 ||
       nrows<1 || nrows>V || hot<0 || hot>=nrows || cap<sizeof(Plan)+(slim ? nrows : V)*D+bytes ||
       std::memcmp(full,"TLM1",4)!=0) return false;
    auto& p=*new(mem) Plan;
    std::memcpy(p.alphabet,full+8,V);
    auto* e=reinterpret_cast<const Byte*>(full+8+V);
    auto* embedding=reinterpret_cast<Byte*>(&p+1);
    auto* dest=embedding+(slim ? nrows : V)*D;
    if(slim) {
        std::memcpy(embedding,payload,nrows*D);
        payload+=nrows*D;
    } else project(e,embedding,false);
    const auto* full_w=reinterpret_cast<const Byte*>(full+Prefix);
    alignas(16) Byte block[32*Old*16];
    for(int i=0;i<H;i+=32) {
        for(int j=0;j<32;++j)
            for(int k=0;k<Old;++k)
                for(int t=0;t<16;++t) {
                    const auto* tri=full_w+((i+j)*C+k)*D+t*3;
                    int g=-int(tri[k%3]);
                    for(int q=0;q<3;q++) if(tri[q]!=(q==k%3 ? -g : 2*g)) return false;
                    block[(j*Old+k)*16+t]=g;
                }
        tile32<32,Old*16>(block,p.old+i*Old*16);
    }
    auto* src=full+Prefix+H*C*D;
    for(int i=0;i<H;++i) p.bias[i]=read16(src+i*2);
    src+=H*2;
    tile32<64,H>(reinterpret_cast<const Byte*>(src),p.head);
    std::memcpy(p.head+H*64,src+H*64,H);
    src+=V*H;
    for(int t=0;t<V;++t) p.offset[t]=read16(src+t*2);
    std::memcpy(p.index,map,sizeof(p.index));
    p.nrows=nrows;
    p.hot=hot;
    p.wide=wide;
    p.slim=slim;
    p.run=modes[kind];
    std::memcpy(dest,payload,bytes);
    p.model={embedding,p.old,p.bias,p.head,p.offset,
             reinterpret_cast<const int16_t*>(dest),nullptr,nullptr,nullptr};
    return true;
}
extern "C" void scores_local(const lab::Plan* p,const uint8_t* tokens,int count,int32_t* out) {
    for(int i=0;i<count;++i) p->run(p->model,tokens+i,out+i*V);
}
