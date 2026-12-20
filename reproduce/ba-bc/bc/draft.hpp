// SPDX-License-Identifier: MIT
// Predict the next hidden vector given verified features and the current input token.
#pragma once
#include "target.hpp"
#include <chrono>
#include <limits>

namespace bc {
using Clock=std::chrono::steady_clock;
inline double ms(Clock::time_point a,Clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}
template<class T> void read(const std::string& path,T& obj) {
    std::ifstream input(path,std::ios::binary);
    input.read(reinterpret_cast<char*>(&obj),sizeof(obj));
    require(input && input.peek()==EOF,"bad file length");
}

struct Index {
    std::array<int,Rows> ids;
    explicit Index(const std::string& path) {
        uint16_t gaps[Rows];
        read(path,gaps);
        int value=0;
        for(int i=0;i<Rows;i++) {
            require(i==0 || gaps[i]>0,"index order");
            value+=gaps[i];
            require(value<V,"index overflow");
            ids[i]=value;
        }
    }
};

struct Guess {
    float first=-INFINITY,second=-INFINITY;
    int id=-1;
    void visit(int row,float score) {
        // IDs are visited in increasing order for both views.
        if(score>first) {
            second=first;
            first=score;
            id=row;
        } else if(score>second)second=score;
    }
    float margin() const { return first-second; }
};

inline float half_dot(const Half* w,const float* x,int n) {
    float32x4_t a={},b={},c={},d={};
    for(int i=0;i<n;i+=16) {
        a=vfmaq_f32(a,vcvt_f32_f16(vld1_f16(w+i)),vld1q_f32(x+i));
        b=vfmaq_f32(b,vcvt_f32_f16(vld1_f16(w+i+4)),vld1q_f32(x+i+4));
        c=vfmaq_f32(c,vcvt_f32_f16(vld1_f16(w+i+8)),vld1q_f32(x+i+8));
        d=vfmaq_f32(d,vcvt_f32_f16(vld1_f16(w+i+12)),vld1q_f32(x+i+12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(a,b),vaddq_f32(c,d)));
}

struct Draft {
    static constexpr int In=Sources*N;
    float mean[In],inv[In],origin[N],scale[N];
    Half w1[Width][In];
    float b1[Width];
    Half w2[N][Width];
    float b2[N];
    explicit Draft(const std::string& path) {
        std::ifstream f(path,std::ios::binary);
        auto take=[&](auto& a){f.read(reinterpret_cast<char*>(&a),sizeof(a));};
        char magic[8];
        uint32_t dimensions[3];
        take(magic); take(dimensions);
        require(f && std::string(magic,8)=="BCDRAFT1" && dimensions[0]==Sources &&
                dimensions[1]==N && dimensions[2]==Width,"wrong draft signature");
        take(mean);take(inv);take(origin);take(scale);
        take(w1);take(b1);take(w2);take(b2);
        require(f && f.peek()==EOF,"draft length");
    }
    void query(const Linear& vocab,const State& prev,int token,Vec& y) const {
        float x[In],h[Width];
        for(int k=0;k<Sources-1;k++)std::copy_n(prev.part[k].data(),N,x+k*N);
        vocab.embed(token,x+(Sources-1)*N);
        for(int i=0;i<In;i++)x[i]=std::clamp((x[i]-mean[i])*inv[i],-6.f,6.f);
        float sum=0;
        for(int i=0;i<Width;i++) {
            h[i]=half_dot(w1[i],x,In)+b1[i];
            sum+=h[i]*h[i];
        }
        float r=1.f/std::sqrt(sum/Width+1.e-5f);
        for(float& a:h) {
            a*=r;
            a=a/(1.f+std::exp(-a));
        }
        for(int i=0;i<N;i++)y[i]=origin[i]+scale[i]*(half_dot(w2[i],h,Width)+b2[i]);
    }
};

inline Guess choose(const Linear& vocab,const Vec& y,const Index* shortlist,Scores& work) {
    Guess g;
    if(shortlist) {
        Group groups[N/G];
        prepare(vocab,y.data(),groups);
        for(int i:shortlist->ids)g.visit(i,single(vocab,i,groups));
    } else {
        vocab.apply(y.data(),work.data());
        for(int i=0;i<V;i++)g.visit(i,work[i]);
    }
    require(g.id>=0 && std::isfinite(g.margin()),"invalid draft score");
    return g;
}

// Longest exact matching suffix. Prefer the latest earlier match on ties.
struct Copy { int id=-1,length=0; };
inline Copy lookup(const int* tokens,int position) {
    Copy best;
    for(int i=position-1;i>=0;i--) {
        int n=0;
        while(i-n>=0 && tokens[position-n]==tokens[i-n])n++;
        if(n>best.length)best={tokens[i+1],n};
    }
    return best;
}
}
