// AS01 native replay on little-endian AArch64. All integer codes stay packed.
#pragma once
#include "an.hpp"

namespace as_cpu {
using namespace tiny;

inline float f16(uint16_t word) {
    __fp16 v;
    memcpy(&v,&word,sizeof(v));
    return v;
}

template<int bits> struct Index {
    uint8_t lo[16]{},hi[16]{};
    int8_t left[16]{},right[16]{};
    constexpr Index() {
        for(int i=0;i<16;++i) {
            lo[i]=i*bits/8;
            hi[i]=lo[i]+1;
            right[i]=-(i*bits%8);
            left[i]=8+right[i];
        }
    }
};

template<int bits> inline uint8x16_t unpack(const uint8_t* src) {
    if constexpr(bits==4) {
        auto bytes=vld1_u8(src);
        auto pair=vzip_u8(vand_u8(bytes,vdup_n_u8(15)),vshr_n_u8(bytes,4));
        return vcombine_u8(pair.val[0],pair.val[1]);
    }
    static constexpr Index<bits> index;
    uint8x16_t data{};
    memcpy(&data,src,2*bits);
    auto a=vshlq_u8(vqtbl1q_u8(data,vld1q_u8(index.lo)),vld1q_s8(index.right));
    auto b=vshlq_u8(vqtbl1q_u8(data,vld1q_u8(index.hi)),vld1q_s8(index.left));
    return vandq_u8(vorrq_u8(a,b),vdupq_n_u8((1<<bits)-1));
}

struct Values {
    float32x4_t data[4];
    // Map 16 unsigned codes to the signed levels -limit, -limit+2, ..., limit.
    explicit Values(uint8x16_t codes, int limit) {
        int8x16_t s=vreinterpretq_s8_u8(vsubq_u8(vshlq_n_u8(codes,1),vdupq_n_u8(limit)));
        auto lo=vmovl_s8(vget_low_s8(s)),hi=vmovl_high_s8(s);
        data[0]=vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)));
        data[1]=vcvtq_f32_s32(vmovl_high_s16(lo));
        data[2]=vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)));
        data[3]=vcvtq_f32_s32(vmovl_high_s16(hi));
    }
};

inline float32x4_t scales(const uint16_t* p) {
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)));
}

struct Map {
    int m,n,kind;
    vector<uint16_t> scale,mask;
    vector<uint8_t> codes,frame,table;
    vector<float> axes;

    Map(istream& f, int tag, int out, int in):m(out),n(in),kind(tag) {
        int k=m*n/2;
        if(kind==1 || kind==2) {
            scale=read<uint16_t>(f,kind==1 ? m*n/16 : m);
            codes=read<uint8_t>(f,m*n*(kind==1 ? 4 : 3)/8);
        } else if(kind==3) {
            auto pairs=read<uint8_t>(f,128);
            table.resize(128);
            for(int i=0;i<32;++i) for(int j=0;j<4;++j) table[j*32+i]=pairs[i*4+j];
            scale=read<uint16_t>(f,k/16);
            codes=read<uint8_t>(f,k*5/8);
        } else {
            for(auto value:read<uint16_t>(f,16)) axes.push_back(f16(value));
            frame=read<uint8_t>(f,6*k/128);
            mask=read<uint16_t>(f,k/16);
            scale=read<uint16_t>(f,k/16);
            codes=read<uint8_t>(f,k/2);
        }
    }
    size_t bytes() const {
        return 2*(scale.size()+mask.size())+codes.size()+frame.size()+table.size()+4*axes.size();
    }

    // One dense row at a time. Q3 scales apply to a whole row and Q4 to 16 weights.
    template<int bits> void scalar(const float* x,float* y) const {
        for(int row=0;row<m;++row) {
            float32x4_t acc[4]={};
            for(int i=0;i<n;i+=16) {
                int pos=row*n+i;
                Values v(unpack<bits>(codes.data()+pos*bits/8),(1<<bits)-1);
                for(int u=0;u<4;++u) {
                    auto w=v.data[u];
                    if constexpr(bits==4) w=vmulq_n_f32(w,f16(scale[pos/16]));
                    acc[u]=vfmaq_f32(acc[u],w,vld1q_f32(x+i+4*u));
                }
            }
            float z=vaddvq_f32(vaddq_f32(vaddq_f32(acc[0],acc[2]),vaddq_f32(acc[1],acc[3])));
            if constexpr(bits==3) z*=f16(scale[row]);
            y[row]=z;
        }
    }

    void dictionary(const float* x,float* y) const {
        uint8x16x2_t t[4];
        for(int j=0;j<4;++j) t[j]=vld1q_u8_x2(table.data()+32*j);
        for(int row=0;row<m;++row) {
            float32x4_t acc[4]={};
            for(int i=0;i<n;i+=32) {
                int group=(row*n+i)/32;
                auto ids=unpack<5>(codes.data()+10*group);
                auto x0=vqtbl2q_u8(t[0],ids),x1=vqtbl2q_u8(t[1],ids);
                auto y0=vqtbl2q_u8(t[2],ids),y1=vqtbl2q_u8(t[3],ids);
                const uint8x16_t a[]={vzip1q_u8(x0,x1),vzip2q_u8(x0,x1)};
                const uint8x16_t b[]={vzip1q_u8(y0,y1),vzip2q_u8(y0,y1)};
                float s=f16(scale[group]);
                for(int j=0;j<2;++j) {
                    auto u=vreinterpretq_f16_u8(a[j]),v=vreinterpretq_f16_u8(b[j]);
                    auto lo=vld2q_f32(x+i+16*j), hi=vld2q_f32(x+i+16*j+8);
                    auto p=vmulq_f32(lo.val[0],vcvt_f32_f16(vget_low_f16(u)));
                    auto q=vmulq_f32(hi.val[0],vcvt_f32_f16(vget_high_f16(u)));
                    p=vfmaq_f32(p,lo.val[1],vcvt_f32_f16(vget_low_f16(v)));
                    q=vfmaq_f32(q,hi.val[1],vcvt_f32_f16(vget_high_f16(v)));
                    acc[2*j]=vfmaq_n_f32(acc[2*j],p,s);
                    acc[2*j+1]=vfmaq_n_f32(acc[2*j+1],q,s);
                }
            }
            y[row]=vaddvq_f32(vaddq_f32(vaddq_f32(acc[0],acc[2]),vaddq_f32(acc[1],acc[3])));
        }
    }

    inline int axis_pair(int tile) const {
        int byte=6*tile/8,shift=6*tile%8;
        unsigned v=frame[byte];
        if(shift>2) v|=unsigned(frame[byte+1])<<8;
        return (v>>shift)&63;
    }

    // Path 0 selects axis coordinates before the multiply. Path 1 computes two
    // projections per tile. Paths 2 and 3 reuse all eight across every output
    // tile. Path 3 applies a common scale once for each 16-pair sum.
    template<int path> void projection(const float* x,float* y) const {
        const uint32x4_t lane={1,2,4,8};
        float cache[64][8];
        if constexpr(path>=2) {
            auto lo=vld2q_f32(axes.data()),hi=vld2q_f32(axes.data()+8);
            for(int i=0;i<n/2;++i) {
                vst1q_f32(cache[i],vfmaq_n_f32(vmulq_n_f32(lo.val[0],x[2*i]),lo.val[1],x[2*i+1]));
                vst1q_f32(cache[i]+4,vfmaq_n_f32(vmulq_n_f32(hi.val[0],x[2*i]),hi.val[1],x[2*i+1]));
            }
        }
        for(int row=0;row<m;row+=16) {
            float32x4_t sums[4]={};
            for(int base=0;base<n/2;base+=16) {
                float32x4_t s[4],unscaled[4]={};
                for(int u=0;u<4;u++) s[u]=scales(scale.data()+base/16*m+row+4*u);
                for(int i=base;i<base+16;++i) {
                    int pos=i*m+row,tile=pos/16,pair=axis_pair(tile);
                    int a=pair&7,b=pair>>3;
                    auto p=axes.data()+2*a,q=axes.data()+2*b;
                    float left=0,right=0;
                    if constexpr(path==1) {
                        left=p[0]*x[2*i]+p[1]*x[2*i+1];
                        right=q[0]*x[2*i]+q[1]*x[2*i+1];
                    }
                    if constexpr(path>=2) {
                        left=cache[i][a]; right=cache[i][b];
                    }
                    Values coeff(unpack<4>(codes.data()+pos/2),15);
                    for(int u=0;u<4;u++) {
                        auto selected=vtstq_u32(vdupq_n_u32(mask[tile]>>(4*u)),lane);
                        float32x4_t value;
                        if constexpr(path==0) {
                            auto dx=vbslq_f32(selected,vdupq_n_f32(q[0]),vdupq_n_f32(p[0]));
                            auto dy=vbslq_f32(selected,vdupq_n_f32(q[1]),vdupq_n_f32(p[1]));
                            value=vfmaq_n_f32(vmulq_n_f32(dx,x[2*i]),dy,x[2*i+1]);
                        } else {
                            value=vbslq_f32(selected,vdupq_n_f32(right),vdupq_n_f32(left));
                        }
                        if constexpr(path==3) {
                            unscaled[u]=vfmaq_f32(unscaled[u],coeff.data[u],value);
                        } else {
                            auto strength=vmulq_f32(coeff.data[u],s[u]);
                            sums[u]=vfmaq_f32(sums[u],strength,value);
                        }
                    }
                }
                if constexpr(path==3) {
                    for(int u=0;u<4;++u) sums[u]=vfmaq_f32(sums[u],unscaled[u],s[u]);
                }
            }
            for(int u=0;u<4;++u) vst1q_f32(y+row+4*u,sums[u]);
        }
    }

    void apply(int path,const float* x,float* y) const {
        if(kind==1) scalar<4>(x,y);
        else if(kind==2) scalar<3>(x,y);
        else if(kind==3) dictionary(x,y);
        else if(path==0) projection<0>(x,y);
        else if(path==1) projection<1>(x,y);
        else projection<2>(x,y);
    }
};
} // namespace as_cpu
