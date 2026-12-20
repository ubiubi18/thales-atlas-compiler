// SPDX-License-Identifier: MIT
// FP32 stories110M verifier. Cache positions after the accepted prefix under
// speculative decoding are always overwritten before becoming visible again.
#pragma once
#include "../aw/packed.hpp"
#include <memory>

namespace verify {
using tiny::require;
constexpr int D=768,F=2048,L=12,H=64,V=32000,T=64,B=4;
using Vec=std::array<float,D>;
using Wide=std::array<float,F>;
using Scores=std::array<float,V>;

template<class A> void read(const std::string& path,A& value) {
    std::ifstream in(path,std::ios::binary);
    in.read(reinterpret_cast<char*>(&value),sizeof(value));
    require(in && in.peek()==EOF,"unexpected file length");
}

// Exactly the same four accumulation chains for one row or a causal block.
// Load each weight once and apply it to all the proposals in the current block.
template<int C,class In,class Out>
void linear(const float* w,const In* x,Out* y) {
    constexpr int n=std::tuple_size<In>::value,m=std::tuple_size<Out>::value;
    static_assert(n%16==0);
    for(int r=0;r<m;r++,w+=n) {
        float32x4_t acc[C][4]={};
        for(int j=0;j<n;j+=16) {
            for(int z=0;z<4;z++) {
                auto a=vld1q_f32(w+j+4*z);
                for(int p=0;p<C;p++)
                    acc[p][z]=vfmaq_f32(acc[p][z],a,vld1q_f32(x[p].data()+j+4*z));
            }
        }
        for(int p=0;p<C;p++)
            y[p][r]=vaddvq_f32(vaddq_f32(vaddq_f32(acc[p][0],acc[p][1]),
                                          vaddq_f32(acc[p][2],acc[p][3])));
    }
}

struct Target {
    std::vector<float> weights;
    const float *embed,*att,*q,*k,*v,*o,*ff,*gate,*down,*up,*last;
    float cs[T][H/2],sn[T][H/2];
    Vec keys[L][T],values[L][T];
    Scores logits[B];
    explicit Target(const std::string& filename):weights((438381596-28)/4) {
        std::ifstream f(filename,std::ios::binary);
        int shape[7];
        int expect[7]={D,F,L,12,12,V,1024};
        f.read(reinterpret_cast<char*>(shape),28);
        require(f && !std::memcmp(shape,expect,28),"target dimensions");
        f.read(reinterpret_cast<char*>(weights.data()),4*weights.size());
        require(f && f.peek()==EOF,"wrong target length");
        const float* p=weights.data();
        auto take=[&](int n){auto result=p;p+=n;return result;};
        embed=take(V*D);att=take(L*D);
        q=take(L*D*D);k=take(L*D*D);v=take(L*D*D);o=take(L*D*D);
        ff=take(L*D);gate=take(L*D*F);down=take(L*D*F);up=take(L*D*F);
        last=take(D);take(1024*H);
        require(p==weights.data()+weights.size(),"wrong target layout");
        for(int t=0;t<T;t++)for(int j=0;j<H/2;j++) {
            double angle=t/std::pow(10000.,2.*j/H);
            cs[t][j]=float(std::cos(angle));sn[t][j]=float(std::sin(angle));
        }
    }
    void rotate(Vec& x,int t) const {
        for(int i=0;i<D;i+=2) {
            int j=i%H/2;
            float a=x[i],b=x[i+1];
            x[i]=cs[t][j]*a-sn[t][j]*b;
            x[i+1]=sn[t][j]*a+cs[t][j]*b;
        }
    }
    static void norm(Vec& z,const Vec& x,const float* w) {
        float a=1.f/std::sqrt(tiny::dot(x.data(),x.data(),D)/D+1.e-5f);
        for(int j=0;j<D;j++)z[j]=x[j]*(a*w[j]);
    }
    template<int C> void run(const int* tokens,int t,int* answers) {
        Vec x[C],y[C],h[C],query[C];
        Wide g[C],u[C];
        require(t>=0 && t+C<=T,"context");
        for(int p=0;p<C;p++) {
            require(tokens[p]>=0 && tokens[p]<V,"target input id");
            std::copy_n(embed+D*tokens[p],D,x[p].data());
        }
        for(int i=0;i<L;i++) {
            int w=i*D*D;
            for(int p=0;p<C;p++)norm(h[p],x[p],att+i*D);
            linear<C>(q+w,h,query);
            linear<C>(k+w,h,&keys[i][t]);
            linear<C>(v+w,h,&values[i][t]);
            for(int p=0;p<C;p++) {
                int pos=t+p;
                rotate(query[p],pos);
                rotate(keys[i][pos],pos);
                y[p].fill(0.f);
                for(int j=0;j<D;j+=H) {
                    float score[T],high=-INFINITY,total=0;
                    for(int s=0;s<=pos;s++) {
                        score[s]=tiny::dot(&query[p][j],&keys[i][s][j],H)*.125f;
                        high=std::max(score[s],high);
                    }
                    for(int s=0;s<=pos;s++)total+=(score[s]=std::exp(score[s]-high));
                    for(int s=0;s<=pos;s++) {
                        float a=score[s]/total;
                        for(int z=j;z<j+H;z++)y[p][z]+=a*values[i][s][z];
                    }
                }
            }
            linear<C>(o+w,y,h);
            for(int p=0;p<C;p++) {
                for(int j=0;j<D;j++)x[p][j]+=h[p][j];
                norm(h[p],x[p],ff+i*D);
            }
            w=i*D*F;
            linear<C>(gate+w,h,g);
            linear<C>(up+w,h,u);
            for(int p=0;p<C;p++)for(int j=0;j<F;j++)
                g[p][j]*=u[p][j]/(1.f+std::exp(-g[p][j]));
            linear<C>(down+w,g,y);
            for(int p=0;p<C;p++)for(int j=0;j<D;j++)x[p][j]+=y[p][j];
        }
        if(!answers)return;
        for(int p=0;p<C;p++)norm(h[p],x[p],last);
        linear<C>(embed,h,logits);
        for(int p=0;p<C;p++)
            answers[p]=int(std::max_element(logits[p].begin(),logits[p].end())-logits[p].begin());
    }
    void step(const int* inputs,int t,int n,int* best) {
        switch(n) {
            case 1:return run<1>(inputs,t,best);
            case 2:return run<2>(inputs,t,best);
            case 3:return run<3>(inputs,t,best);
            case 4:return run<4>(inputs,t,best);
            default:throw std::runtime_error("batch");
        }
    }
};
}
