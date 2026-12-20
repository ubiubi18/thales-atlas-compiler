// SPDX-License-Identifier: MIT
// Batch independent projections across consecutive causal positions.
// The reductions for each position follow AX's one-token order.
#pragma once
#include "../../av-az/ax/cpu.hpp"
#include <memory>
#include <cstring>

namespace bc {
using namespace ax;
constexpr int Layers[3]={4,16,26};
constexpr int Sources=5,Width=640,Rows=4096;
using Vec=std::array<float,N>;
using Wide=std::array<float,F>;

struct State {
    Vec part[Sources-1];
    const Vec& last() const { return part[Sources-2]; }
};

inline void prepare(const Linear& w,const float* x,Group* g) {
    for(int i=0;i<w.ng;i++) {
        float c=w.gain?w.rotation[i][0]:1.f,s=w.gain?w.rotation[i][1]:0.f;
        float sum=0;
        for(int j=0;j<32;j++) {
            int k=i*G+2*j;
            float a=x[k],b=x[k+1];
            if(w.gain){a*=float(w.gain[k]);b*=float(w.gain[k+1]);}
            float u=c*a+s*b, v=c*b-s*a;
            g[i].even[j]=u;
            g[i].odd[j]=v;
            sum+=u+v;
        }
        g[i].sum=sum;
    }
}

template<int C>
inline void dot_batch(const uint8_t* q,const Group (&x)[C][F/G],int g,float* values) {
    float32x4_t even[C]={},odd[C]={};
    for(int j=0;j<32;j+=8) {
        auto z=vld1_u8(q+j);
        auto a=vmovl_u8(vand_u8(z,vdup_n_u8(15)));
        auto b=vmovl_u8(vshr_n_u8(z,4));
        auto a0=vcvtq_f32_u32(vmovl_u16(vget_low_u16(a)));
        auto a1=vcvtq_f32_u32(vmovl_high_u16(a));
        auto b0=vcvtq_f32_u32(vmovl_u16(vget_low_u16(b)));
        auto b1=vcvtq_f32_u32(vmovl_high_u16(b));
        for(int p=0;p<C;p++) {
            const Group& u=x[p][g];
            even[p]=vfmaq_f32(even[p],a0,vld1q_f32(u.even+j));
            even[p]=vfmaq_f32(even[p],a1,vld1q_f32(u.even+j+4));
            odd[p]=vfmaq_f32(odd[p],b0,vld1q_f32(u.odd+j));
            odd[p]=vfmaq_f32(odd[p],b1,vld1q_f32(u.odd+j+4));
        }
    }
    for(int p=0;p<C;p++)values[p]=vaddvq_f32(vaddq_f32(even[p],odd[p]));
}

template<int C,class In,class Out>
void linear(const Linear& w,const In* x,Out* y) {
    if constexpr(C==1) {
        w.apply(x[0].data(),y[0].data());
    } else {
        Group g[C][F/G];
        for(int p=0;p<C;p++)prepare(w,x[p].data(),g[p]);
        for(int r=0;r<w.m;r++) {
            float acc[C]={};
            for(int i=0;i<w.ng;i++) {
                int k=r*w.ng+i;
                float z[C];
                dot_batch<C>(w.q+32*k,g,i,z);
                float scale=float(w.scales[k]),bias=float(w.biases[k]);
                for(int p=0;p<C;p++)acc[p]+=scale*z[p]+bias*g[p][i].sum;
            }
            for(int p=0;p<C;p++)y[p][r]=acc[p];
        }
    }
}

inline float single(const Linear& w,int r,const Group* g) {
    float acc=0;
    for(int i=0;i<w.ng;i++) {
        int k=r*w.ng+i;
        acc+=float(w.scales[k])*dot64(w.q+32*k,g[i])+float(w.biases[k])*g[i].sum;
    }
    return acc;
}

using Scores=std::array<float,V>;
struct Target {
    Network net;
    Scores logits[2];
    explicit Target(const std::string& path):net(path){}

    void attend(Layer& b,int t,float* query,float* y) {
        for(int h=0;h<8;h++)net.rotate(b.keys[t]+h*H,t,b.kn);
        for(int h=0;h<16;h++) {
            float* z=query+h*H;
            net.rotate(z,t,b.qn);
            int start=(h/2)*H;
            float score[T];
            for(int p=0;p<=t;p++) {
                const float* k=b.keys[p]+start;
                float dot=0;
                for(int i=0;i<H;i++)dot+=z[i]*k[i];
                score[p]=dot/std::sqrt(float(H));
            }
            float high=*std::max_element(score,score+t+1);
            float sum=0;
            for(int p=0;p<=t;p++)sum+=(score[p]=std::exp(score[p]-high));
            auto* out=y+h*H;
            std::fill_n(out,H,0.f);
            for(int p=0;p<=t;p++) {
                float weight=score[p]/sum;
                auto* value=b.values[p]+start;
                for(int i=0;i<H;i++)out[i]+=weight*value[i];
            }
        }
    }

    template<int C>
    void forward(const int* tokens,int t,State* result,int* predictions) {
        static_assert(C==1 || C==2 || C==4);
        require(t>=0 && t+C<=T && (C<=2 || !predictions),"bad target span");
        Vec x[C],a[C],k[C],v[C];
        std::array<float,2*N> q[C],y[C];
        Wide g[C],u[C];
        for(int p=0;p<C;p++)net.vocab.embed(tokens[p],x[p].data());
        int checkpoint=0;
        for(int i=0;i<L;i++) {
            Layer& b=net.blocks[i];
            for(int p=0;p<C;p++)rms(x[p].data(),a[p].data(),b.norm,N);
            linear<C>(b.q,a,q);
            linear<C>(b.k,a,k);
            linear<C>(b.v,a,v);
            for(int p=0;p<C;p++) {
                std::copy_n(k[p].data(),N,b.keys[t+p]);
                std::copy_n(v[p].data(),N,b.values[t+p]);
                attend(b,t+p,q[p].data(),y[p].data());
            }
            linear<C>(b.o,y,a);
            for(int p=0;p<C;p++) {
                for(int j=0;j<N;j++)x[p][j]+=a[p][j];
                rms(x[p].data(),a[p].data(),b.ff,N);
            }
            linear<C>(b.gate,a,g);
            linear<C>(b.up,a,u);
            for(int p=0;p<C;p++)for(int j=0;j<F;j++)
                g[p][j]=u[p][j]*g[p][j]/(1.f+std::exp(-g[p][j]));
            linear<C>(b.down,g,a);
            for(int p=0;p<C;p++)for(int j=0;j<N;j++)x[p][j]+=a[p][j];
            if(checkpoint<3 && i+1==Layers[checkpoint]) {
                for(int p=0;p<C;p++)result[p].part[checkpoint]=x[p];
                ++checkpoint;
            }
        }
        Vec last[C];
        for(int p=0;p<C;p++) {
            rms(x[p].data(),last[p].data(),net.norm,N);
            result[p].part[3]=last[p];
        }
        if constexpr(C<=2) {
            if(predictions) {
                linear<C>(net.vocab,last,logits);
                for(int p=0;p<C;p++)
                    predictions[p]=int(std::max_element(logits[p].begin(),logits[p].end())-logits[p].begin());
            }
        }
    }
};
}
