// SPDX-License-Identifier: MIT
// Direct, sequential stories15M inference from an AW file. See ../../stories15m/NOTICE.md.
// The legacy model structure and attention follow the Thales stories15m reference.
#pragma once
#include <arm_neon.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace tiny {
constexpr int D=288,F=768,L=6,H=48,T=64,V=32000;
using Row=std::array<float,D>;
using Pair=std::array<float,2>;
using Table=std::array<Pair,256>;

inline void require(bool ok,const char* msg) {
    if(!ok) throw std::runtime_error(msg);
}
template<typename T> T get(const uint8_t* src) {
    T value;
    std::memcpy(&value,src,sizeof(value));
    return value;
}
inline float dot(const float* a,const float* b,int n) {
    float32x4_t sum=vdupq_n_f32(0);
    for(int i=0;i<n;i+=4)sum=vfmaq_f32(sum,vld1q_f32(a+i),vld1q_f32(b+i));
    return vaddvq_f32(sum);
}
inline float32x4_t pairs(const Table& t,const uint8_t* b) {
    return vcombine_f32(vld1_f32(t[b[0]].data()),vld1_f32(t[b[1]].data()));
}

// All widths are multiples of 32. Header groups of 256 can cross row boundaries.
struct Matrix {
    int width,rows;
    const uint8_t *header,*code;
    const Table *table;

    template<bool multiply>
    float row(int i,const float* x,float* dst) const {
        auto total=vdupq_n_f32(0.f);
        int start=i*width, pos=0;
        while(pos<width) {
            int flat=start+pos, len=std::min(width-pos,256-(flat%256));
            auto h=header+4*(flat/256);
            float mu=get<__fp16>(h), scale=get<__fp16>(h+2);
            auto center=vdupq_n_f32(mu);
            auto a=vdupq_n_f32(0.f), b=a, c=a, d=a;
            for(int j=pos;j<pos+len;j+=16) {
                auto p=code+(start+j)/2;
                auto u=pairs(*table,p),v=pairs(*table,p+2),w=pairs(*table,p+4),z=pairs(*table,p+6);
                if constexpr(multiply) {
                    a=vfmaq_f32(a,vld1q_f32(x+j),vaddq_f32(center,vmulq_n_f32(u,scale)));
                    b=vfmaq_f32(b,vld1q_f32(x+j+4),vaddq_f32(center,vmulq_n_f32(v,scale)));
                    c=vfmaq_f32(c,vld1q_f32(x+j+8),vaddq_f32(center,vmulq_n_f32(w,scale)));
                    d=vfmaq_f32(d,vld1q_f32(x+j+12),vaddq_f32(center,vmulq_n_f32(z,scale)));
                } else {
                    vst1q_f32(dst+j,vaddq_f32(center,vmulq_n_f32(u,scale)));
                    vst1q_f32(dst+j+4,vaddq_f32(center,vmulq_n_f32(v,scale)));
                    vst1q_f32(dst+j+8,vaddq_f32(center,vmulq_n_f32(w,scale)));
                    vst1q_f32(dst+j+12,vaddq_f32(center,vmulq_n_f32(z,scale)));
                }
            }
            if constexpr(multiply) total=vaddq_f32(total,vaddq_f32(vaddq_f32(a,b),vaddq_f32(c,d)));
            pos+=len;
        }
        return vaddvq_f32(total);
    }
    void mv(const float* x,float* y) const {
        for(int i=0;i<rows;i++)y[i]=row<true>(i,x,nullptr);
    }
    void read(int i,float* dst) const {
        require(i>=0 && i<rows,"row");
        row<false>(i,nullptr,dst);
    }
};

struct Network {
    std::vector<uint8_t> file;
    Table lookup[3];
    Matrix vocab,q[L],k[L],v[L],o[L],gate[L],down[L],up[L];
    Row att[L],ff[L],last;
    std::array<Row,L*T> keys{},values{};
    float cs[T][H/2],sn[T][H/2];
    Network(const Network&)=delete;
    Network& operator=(const Network&)=delete;
    explicit Network(const std::string& path):file(7895567) {
        std::ifstream in(path,std::ios::binary);
        in.read(reinterpret_cast<char*>(file.data()),file.size());
        require(in && in.peek()==EOF,"bad file size");
        size_t pos=0;
        auto take=[&](size_t n) {
            require(n<=file.size()-pos,"short input");
            auto p=file.data()+pos;
            pos+=n;
            return p;
        };
        require(!std::memcmp(take(8),"AW15V001",8),"AW magic");
        int header[7]={D,F,L,6,6,V,256};
        require(!std::memcmp(take(28),header,28),"AW configuration");
        float levels[2][8];
        std::memcpy(levels,take(sizeof levels),sizeof levels);
        for(int idx=0;idx<256;idx++) {
            double theta=((idx&31)+.5)*std::acos(-1.)/16;
            for(int j=0;j<2;j++) {
                int quant=(idx>>(4*j))&15;
                lookup[0][idx][j]=((quant&8)?-1:1)*levels[0][quant&7];
                lookup[1][idx][j]=float(j?std::sin(theta):std::cos(theta))*levels[1][idx>>5];
                lookup[2][idx][j]=float(quant);
            }
        }
        auto matrix=[&](int w,int r) {
            auto kind=*take(1);
            require(kind<=2,"bad table");
            return Matrix{w,r,take(w*r/64),take(w*r/2),&lookup[kind]};
        };
        vocab=matrix(D,V);
        std::memcpy(att,take(sizeof att),sizeof att);
        for(auto part:{q,k,v,o})for(int i=0;i<L;i++)part[i]=matrix(D,D);
        std::memcpy(ff,take(sizeof ff),sizeof ff);
        for(int i=0;i<L;i++)gate[i]=matrix(D,F);
        for(int i=0;i<L;i++)down[i]=matrix(F,D);
        for(int i=0;i<L;i++)up[i]=matrix(D,F);
        std::memcpy(last.data(),take(sizeof last),sizeof last);
        take(256*H*sizeof(float));
        require(pos==file.size(),"unexpected trailing data");
        for(int t=0;t<T;t++)for(int j=0;j<H/2;j++) {
            float angle=t/std::pow(10000.f,2.f*j/H);
            cs[t][j]=std::cos(angle);
            sn[t][j]=std::sin(angle);
        }
    }
    static Row norm(Row x,const Row& weights) {
        float inv=1.f/std::sqrt(dot(x.data(),x.data(),D)/D+1e-5f);
        for(int j=0;j<D;j++)x[j]*=inv*weights[j];
        return x;
    }
    void rotate(Row& x,int t) const {
        for(int i=0;i<D;i+=2) {
            int j=i%H/2;
            float a=x[i], b=x[i+1];
            x[i]=cs[t][j]*a-sn[t][j]*b;
            x[i+1]=sn[t][j]*a+cs[t][j]*b;
        }
    }
    Row body(int id,int t) {
        require(t>=0 && t<T,"context exceeded");
        Row x,y,query;
        vocab.read(id,x.data());
        for(int layer=0;layer<L;layer++) {
            Row z=norm(x,att[layer]);
            int off=layer*T;
            q[layer].mv(z.data(),query.data());
            k[layer].mv(z.data(),keys[off+t].data());
            v[layer].mv(z.data(),values[off+t].data());
            rotate(query,t);
            rotate(keys[off+t],t);
            Row sums{};
            for(int j=0;j<D;j+=H) {
                float a[T],high=-INFINITY,total=0;
                for(int s=0;s<=t;s++) {
                    a[s]=dot(&query[j],&keys[off+s][j],H)/std::sqrt(float(H));
                    high=std::max(high,a[s]);
                }
                for(int s=0;s<=t;s++) { a[s]=std::exp(a[s]-high); total+=a[s]; }
                for(int s=0;s<=t;s++) {
                    float coeff=a[s]/total;
                    for(int i=j;i<j+H;i++)sums[i]+=coeff*values[off+s][i];
                }
            }
            o[layer].mv(sums.data(),y.data());
            for(int j=0;j<D;j++)x[j]+=y[j];
            z=norm(x,ff[layer]);
            std::array<float,F> g,u;
            gate[layer].mv(z.data(),g.data());
            up[layer].mv(z.data(),u.data());
            for(int j=0;j<F;j++)g[j]=u[j]*g[j]/(1+std::exp(-g[j]));
            down[layer].mv(g.data(),y.data());
            for(int j=0;j<D;j++)x[j]+=y[j];
        }
        return norm(x,last);
    }
};
} // namespace tiny
