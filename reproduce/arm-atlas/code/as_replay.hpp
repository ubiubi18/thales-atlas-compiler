#pragma once
#include "as_kernels.hpp"
namespace as_cpu {
struct Packed {
    vector<Map> weights;
    size_t bytes=0;
    explicit Packed(const string& base,int tag,const Net& ref) {
        ifstream f(base+".as01",ios::binary);
        auto h=read<uint32_t>(f,7);
        check(h==vector<uint32_t>({0x31305341,64,128,4,64,uint32_t(tag),2}),"AS01 header");
        auto common=[&](const vector<float>& x) {
            auto values=read<uint16_t>(f,x.size());
            for(size_t i=0;i<x.size();++i) check(x[i]==f16(values[i]),"common parameter");
            bytes+=4*values.size();
        };
        common(ref.embed); common(ref.pos); common(ref.gain);
        for(auto& block:ref.blocks) { common(block.g1); common(block.g2); }
        for(auto& block:ref.blocks) for(auto& w:block.w) {
            if(tag==0) {
                check(read<float>(f,w.m*w.n)==w.dense,"dense parameters");
                bytes+=w.dense.size()*4;
            } else {
                weights.emplace_back(f,tag,w.m,w.n);
                bytes+=weights.back().bytes();
            }
        }
        check(f.peek()==EOF,"trailing AS01 data");
    }

    // A unit input on each channel exposes every scalar weight used by the kernel.
    void check_columns(const Net& q,int path) const {
        for(size_t i=0;i<weights.size();++i) {
            const auto& w=weights[i];
            const auto& ref=q.blocks[i/4].w[i%4].dense;
            vector<float> x(w.n,0.f),y(w.m);
            for(int j=0;j<w.n;++j) {
                x[j]=1.f;
                w.apply(path,x.data(),y.data());
                for(int r=0;r<w.m;++r) check(y[r]==ref[r*w.n+j],"packed column mismatch");
                x[j]=0.f;
            }
        }
    }
};
} // namespace as_cpu
