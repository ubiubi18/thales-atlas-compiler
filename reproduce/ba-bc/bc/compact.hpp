// SPDX-License-Identifier: MIT
// A second, 256-wide predictor on the fixed BB-style affine Q4 grids.
#pragma once
#include "draft.hpp"

namespace bc {
// Keep only the serialized gaps in RAM and decode each ID during scoring.
struct PackedIndex {
    std::array<uint16_t,Rows> gaps;
    explicit PackedIndex(const std::string& path) {
        read(path,gaps);
        int row=0;
        for(int i=0;i<Rows;i++) {
            row+=gaps[i];
            require((i==0 || gaps[i]) && row<V,"packed index order or range");
        }
    }
};
static_assert(sizeof(PackedIndex)==8192);
inline Guess choose(const Linear& vocab,const Vec& y,const PackedIndex* view,Scores& work) {
    if(!view)return choose(vocab,y,static_cast<const Index*>(nullptr),work);
    Group g[N/G];
    prepare(vocab,y.data(),g);
    Guess result;
    int row=0;
    for(uint16_t gap:view->gaps) {
        row+=gap;
        result.visit(row,single(vocab,row,g));
    }
    require(result.id>=0 && std::isfinite(result.margin()),"packed score");
    return result;
}

constexpr int Narrow=256;
template<int M,int K> struct Packed {
    static_assert(K%G==0);
    uint8_t bytes[M*K/2];
    Half scales[M*K/G],biases[M*K/G];
    void load(std::ifstream& f) {
        f.read(reinterpret_cast<char*>(bytes),sizeof(bytes));
        f.read(reinterpret_cast<char*>(scales),sizeof(scales));
        f.read(reinterpret_cast<char*>(biases),sizeof(biases));
    }
    void apply(const float* x,float* y) const {
        Linear w;
        w.m=M;w.ng=K/G;
        w.q=bytes;w.scales=scales;w.biases=biases;
        Group g[K/G];
        prepare(w,x,g);
        for(int i=0;i<M;i++)y[i]=single(w,i,g);
    }
};

struct Small {
    static constexpr int In=Sources*N;
    float mean[In],inv[In],origin[N],scale[N],b1[Narrow],b2[N];
    Packed<Narrow,In> first;
    Packed<N,Narrow> last;
    explicit Small(const std::string& path) {
        std::ifstream f(path,std::ios::binary);
        auto take=[&](auto& a){f.read(reinterpret_cast<char*>(&a),sizeof(a));};
        char magic[8];
        uint32_t dimensions[3];
        take(magic);take(dimensions);
        require(f && std::string(magic,8)=="BCDRAQ41" && dimensions[0]==Sources &&
                dimensions[1]==N && dimensions[2]==Narrow,"wrong compact signature");
        take(mean);take(inv);take(origin);take(scale);
        take(b1);take(b2);
        first.load(f);last.load(f);
        require(f && f.peek()==EOF,"compact predictor length");
    }
    void query(const Linear& vocab,const State& prev,int token,Vec& y) const {
        float x[In],h[Narrow];
        for(int k=0;k<Sources-1;k++)std::copy_n(prev.part[k].data(),N,x+k*N);
        vocab.embed(token,x+(Sources-1)*N);
        for(int i=0;i<In;i++)x[i]=std::clamp((x[i]-mean[i])*inv[i],-6.f,6.f);
        first.apply(x,h);
        float sum=0;
        for(int i=0;i<Narrow;i++) {
            h[i]+=b1[i];
            sum+=h[i]*h[i];
        }
        float r=1.f/std::sqrt(sum/Narrow+1.e-5f);
        for(float& a:h) {
            a*=r;
            a=a/(1.f+std::exp(-a));
        }
        last.apply(h,y.data());
        for(int i=0;i<N;i++)y[i]=origin[i]+scale[i]*(y[i]+b2[i]);
    }
};

struct CompactView {
    const Draft* wide;
    const Small* small;
    void query(const Linear& vocab,const State& prev,int token,Vec& y) const {
        if(small)small->query(vocab,prev,token,y);
        else wide->query(vocab,prev,token,y);
    }
};
}
