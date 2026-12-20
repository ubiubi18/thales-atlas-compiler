// SPDX-License-Identifier: MIT
// Portable greedy heads for the fixed AW draft. Based on ../../stories15m.
#pragma once
#include "../aw/packed.hpp"
#include <limits>
#include <memory>

namespace draft {
using tiny::require;
using tiny::D;
using tiny::V;
constexpr int K=4096,M=D/2,R=15063;
using Word=std::array<uint8_t,6>;
using Query=std::array<int8_t,D>;
constexpr const char* names[]={"target","full","shared","short4096","anchor","six","short512","gated"};
inline int32x4_t add(int32x4_t sum,int8x16_t a,int8x16_t b) {
#ifdef __ARM_FEATURE_DOTPROD
    return vdotq_s32(sum,a,b);
#else
    auto lo=vmull_s8(vget_low_s8(a),vget_low_s8(b));
    auto hi=vmull_s8(vget_high_s8(a),vget_high_s8(b));
    return vpadalq_s16(sum,vaddq_s16(lo,hi));
#endif
}

struct Head {
    uint32_t type,n;
    std::vector<float> scales,middle,tail;
    std::vector<uint16_t> map;
    std::vector<int8_t> weights;
    std::vector<uint8_t> protect;
    std::vector<Word> words;
    std::vector<float> mean;
    std::vector<float> core;
    size_t bytes;

    explicit Head(std::string name) {
        std::ifstream f(name+".head",std::ios::binary);
        char magic[8]; uint32_t dims[4];
        f.read(magic,8);
        f.read(reinterpret_cast<char*>(dims),sizeof(dims));
        require(f && !std::memcmp(magic,"AYHEAD01",8) && dims[2]==D,"bad head header");
        type=dims[0]; n=dims[1]; auto count=dims[3];
        require((type==0 && n==V && count==0) ||
                ((type==1 || type==5) && n==R && count==V) ||
                (type==2 && (n==512 || n==K) && count==n) ||
                (type==3 && n==K && count==V) || (type==4 && n==K && count==0),
                "bad head dimensions");
        auto read=[&](auto& v,size_t m) {
            v.resize(m);
            if(m)f.read(reinterpret_cast<char*>(v.data()),sizeof(v[0])*m);
            require(bool(f),"truncated head");
        };
        read(weights,n*D);read(scales,n);read(map,count);
        if(type==4) {
            read(words,V);read(middle,256*M);read(tail,16*M);
            for(auto& a:words)require(a[0]==a[3] && (a[1]>>4)==(a[4]>>4),"anchor mismatch");
        }
        if(type==5) {read(protect,n);read(mean,80);}
        for(auto i:map)require(i<(type==2?V:n),"bad mapping");
        bytes=size_t(f.tellg());
        require(f.peek()==EOF,"trailing data");
        core.resize(n);
    }
    static float encode(const tiny::Row& x,Query& dst) {
        float peak=0;
        for(float a:x)peak=std::max(peak,std::abs(a));
        float scale=std::max(1.e-12f,peak/127.f);
        for(int i=0;i<D;i++)dst[i]=int8_t(std::round(x[i]/scale));
        return scale;
    }
    float score(unsigned i,const Query& x,float scale) const {
        auto w=weights.data()+D*i;
        auto a=vdupq_n_s32(0),b=a,c=a;
        for(int k=0;k<D;k+=48) {
            a=add(a,vld1q_s8(x.data()+k),vld1q_s8(w+k));
            b=add(b,vld1q_s8(x.data()+k+16),vld1q_s8(w+k+16));
            c=add(c,vld1q_s8(x.data()+k+32),vld1q_s8(w+k+32));
        }
        return float(vaddvq_s32(vaddq_s32(a,vaddq_s32(b,c))))*(scale*scales[i]);
    }
    std::array<float,5> thresholds(const Query& x) const {
        std::array<float,5> cut{};
        for(int j=0;j<80;j++)cut[j/16]+=x[j]*mean[j];
        return cut;
    }
    int passes(unsigned i,const Query& x,const std::array<float,5>& cut) const {
        for(int j=0;j<5;j++) {
            auto a=vld1q_s8(x.data()+16*j),b=vld1q_s8(weights.data()+D*i+16*j);
            int raw=vaddvq_s32(add(vdupq_n_s32(0),a,b));
            if(float(raw)*scales[i]<cut[j])return j;
        }
        return 5;
    }
    int top(const tiny::Row& x) {
        Query a;
        float scale=encode(x,a);
        if(type==5) {
            auto cut=thresholds(a);
            for(unsigned i=0;i<n;i++)
                core[i]=(protect[i] || passes(i,a,cut)==5)?score(i,a,scale):-INFINITY;
        } else {
            for(unsigned i=0;i<n;i++)core[i]=score(i,a,scale);
        }
        if(type==0 || type==2) {
            int best=int(std::max_element(core.begin(),core.end())-core.begin());
            return type==2?map[best]:best;
        }
        int best=0;
        float high=-INFINITY;
        if(type==4) {
            float mid[2][256],end[2][16];
            for(int j=0;j<2;j++) {
                for(int i=0;i<256;i++)mid[j][i]=tiny::dot(&middle[i*M],&x[j*M],M);
                for(int i=0;i<16;i++)end[j][i]=tiny::dot(&tail[i*M],&x[j*M],M);
            }
            for(int i=0;i<V;i++) {
                const auto& b=words[i];
                float z=core[b[0]*16+(b[1]>>4)]
                    +mid[0][(b[1]&15)*16+(b[2]>>4)]+end[0][b[2]&15]
                    +mid[1][(b[4]&15)*16+(b[5]>>4)]+end[1][b[5]&15];
                if(z>high){high=z;best=i;}
            }
        } else {
            for(int i=0;i<V;i++) {
                float z=core[map[i]];
                if(z>high){high=z;best=i;}
            }
        }
        require(std::isfinite(high),"no candidate");
        return best;
    }
};
}
