// Test packed maps independently of the timed execution and the held-out corpus.
#pragma once
#include "as2_io.hpp"
#include <random>

namespace as2 {
// Retrieve one code without SIMD, using the reordered byte layout.
inline int coefficient(const Map& q,int row,int col) {
    int b=row*q.n+col;
    int j=b%64;
    if(q.kind==2) {
        const auto* p=q.codes.data()+b/64*24;
        int a=(p[j%16]>>(2*(j/16)))&3;
        int h=(p[16+j%8]>>(j/8))&1;
        return 2*(a+4*h)-7;
    }
    const auto* p=q.codes.data()+b/64*32;
    return 2*((p[j%32]>>(4*(j/32)))&15)-15;
}

inline void reference8(const Map& q,const float* input,float* y) {
    float tmp[128];
    auto x=q.project(input,tmp);
    fill_n(y,q.m,0.f);
    for(int k=0;k<q.n/64;k++) {
        float peak=0;
        for(int j=0;j<64;j++) peak=max(peak,abs(x[k*64+j]));
        float scale=peak/127,ratio=peak>0 ? 127/peak : 0;
        int a[64];
        for(int j=0;j<64;j++) a[j]=int(nearbyintf(x[k*64+j]*ratio));
        for(int row=0;row<q.m;row++) {
            int dot=0;
            for(int j=0;j<64;j++) dot+=a[j]*coefficient(q,row,k*64+j);
            float gain=f16(q.scale[q.kind==2 ? row : row*(q.n/64)+k])*scale;
            y[row]=fmaf(dot,gain,y[row]);
        }
    }
}

inline double verify(Model& model,const string& base,int tag) {
    Net ref(base+".atn");
    check(ref.embed==model.net.embed && ref.pos==model.net.pos && ref.gain==model.net.gain,"common fields");
    for(int i=0;i<2;i++)
        check(ref.blocks[i].g1==model.net.blocks[i].g1 && ref.blocks[i].g2==model.net.blocks[i].g2,
              "normalization fields");
    double maximum=0;
    mt19937 gen(349);
    for(int i=0;i<8;i++) {
        const auto& q=model.maps[i];
        const auto& w=ref.blocks[i/4].w[i%4].dense;
        vector<float> x(q.n),y(q.m),z(q.m);
        for(int col=0;col<q.n;col++) {
            x[col]=1;
            model.linear(i,x.data(),y.data(),lookup32);
            if(!tag) {
                model.linear(i,x.data(),z.data(),planes);
                check(y==z,"Q3 column changed");
            }
            for(int j=0;j<q.m;j++) {
                check(isfinite(y[j]),"nonfinite weight");
                maximum=max(maximum,abs(double(y[j])-w[j*q.n+col]));
            }
            x[col]=0;
        }
        // Zero, all endpoints, alternating signs and random activations.
        for(int test=0;test<12;test++) {
            for(int col=0;col<q.n;col++)
                x[col]=test==0 ? 0 : test==1 ? 1 : test==2 ? (col%2 ? 1 : -1) :
                       float(int(gen()%8193)-4096)/256;
            model.linear(i,x.data(),y.data(),dynamic8);
            reference8(q,x.data(),z.data());
            check(y==z,"integer dot mismatch");
        }
    }
    check(maximum<1e-6,"reconstructed weight mismatch");
    return maximum;
}
} // namespace as2
