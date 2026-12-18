#pragma once
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>
using namespace std;
using Byte=uint8_t;
using Word=array<Byte,6>;
using Fields=array<unsigned,6>;
constexpr Fields Width{12,8,4,12,8,4};
using Clock=chrono::steady_clock;

inline Fields split(const Word& a) {
    return {unsigned(a[0])*16+(a[1]>>4),unsigned(a[1]&15)*16+(a[2]>>4),unsigned(a[2]&15),
            unsigned(a[3])*16+(a[4]>>4),unsigned(a[4]&15)*16+(a[5]>>4),unsigned(a[5]&15)};
}
inline Word join(const Fields& f) {
    return {Byte(f[0]>>4),Byte((f[0]<<4)|(f[1]>>4)),Byte((f[1]<<4)|f[2]),
            Byte(f[3]>>4),Byte((f[3]<<4)|(f[4]>>4)),Byte((f[4]<<4)|f[5])};
}
// The top bit selects the side, the other bits rank the height.
inline unsigned fold(unsigned x,unsigned w) {
    unsigned half=1u<<(w-1);
    return x^((0u-(x>>(w-1)))&(half-1));
}
double median(vector<double> samples) {
    sort(samples.begin(),samples.end());
    return (samples[(samples.size()-1)/2]+samples[samples.size()/2])/2;
}
#include <memory>
#include <stdexcept>
using Floats=vector<float>;
constexpr int V=32000,D=288,M=D/2;
using Row=array<float,D>;
using Scores=array<float,V>;
inline void mv(const float* weights,const float* x,float* y,int m,int n) {
    cblas_sgemv(CblasRowMajor,CblasNoTrans,m,n,1,weights,n,x,1,0,y,1);
}
struct Matrix {
    virtual void input(int token,Row& x)const=0;
    virtual void output(const Row& x,Scores& z)const=0;
    virtual size_t bytes()const=0;
    virtual ~Matrix()=default;
};

// Optional many-to-one vocabulary map. Keep row zero as the representative.
struct Direct : Matrix {
    vector<uint16_t> lookup;
    Floats fp,scale;
    vector<int8_t> q;
    static float quantize(const float* src,int8_t* dst) {
        float peak=0;
        for(int j=0;j<D;j++) peak=max(peak,abs(src[j]));
        float s=max(peak/127,1e-12f);
        for(int j=0;j<D;j++)dst[j]=int8_t(roundf(src[j]/s));
        return s;
    }
    void append(const float* src,bool int8) {
        if(!int8) {fp.insert(fp.end(),src,src+D);return;}
        q.resize(q.size()+D);scale.push_back(quantize(src,q.data()+q.size()-D));
    }
    Direct()=default;
    Direct(const float* table,bool int8,bool merge) {
        int count=0;
        for(int i=0;i<V;i++) {
            const float* x=table+i*D;
            if(merge) {
                double d=0;
                for(int j=0;j<D;j++){double a=x[j]-table[j];d+=a*a;}
                if(i && d<1.e-8){lookup.push_back(0);continue;}
                lookup.push_back(count);
            }
            append(x,int8);count++;
        }
    }
    void input(int token,Row& x) const override {
        int i=lookup.empty()?token:lookup[token];
        if(q.empty())copy_n(fp.data()+i*D,D,x.data());
        else for(int j=0;j<D;j++)x[j]=scale[i]*q[i*D+j];
    }
    void multiply(const Row& x,float* dest)const {
        if(q.empty()){mv(fp.data(),x.data(),dest,int(fp.size()/D),D);return;}
        array<int8_t,D> a;
        float s=quantize(x.data(),a.data());
        for(size_t i=0;i<scale.size();i++) {
            int32x4_t sum=vdupq_n_s32(0);
            #pragma clang loop unroll(full)
            for(int j=0;j<D;j+=16) sum=vdotq_s32(sum,vld1q_s8(a.data()+j),vld1q_s8(q.data()+i*D+j));
            dest[i]=vaddvq_s32(sum)*(scale[i]*s);
        }
    }
    void output(const Row& x,Scores& z)const override {
        if(lookup.empty()){multiply(x,z.data());return;}
        Scores temp;multiply(x,temp.data());
        for(int i=0;i<V;i++)z[i]=temp[lookup[i]];
    }
    size_t bytes()const override{return lookup.size()*2+fp.size()*4+q.size()+scale.size()*4;}
};

// Lloyd steps on weight rows only. Each book then encodes the previous residual.
struct BookStage {
    int k;
    Floats centers;
    BookStage(Floats& x,int count,vector<unsigned>& ids,mt19937& rng):k(count),centers(k*M) {
        int n=x.size()/M;
        vector<unsigned> order(n);iota(order.begin(),order.end(),0);
        shuffle(order.begin(),order.end(),rng);
        for(int i=0;i<k;i++)copy_n(x.data()+M*order[i],M,centers.data()+i*M);
        constexpr int B=512;
        Floats loss(B*k),offset(k);
        for(int it=0;it<=4;it++) {
            for(int i=0;i<k;i++) offset[i]=cblas_sdot(M,&centers[i*M],1,&centers[i*M],1);
            for(int first=0;first<n;first+=B) {
                int m=min(B,n-first);
                cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,m,k,M,-2,&x[first*M],M,centers.data(),M,0,loss.data(),k);
                for(int i=0;i<m;i++) {
                    float* p=&loss[i*k];
                    for(int j=0;j<k;j++)p[j]+=offset[j];
                    ids[first+i]=min_element(p,p+k)-p;
                }
            }
            if(it==4)break;
            Floats sums(k*M);vector<int> sizes(k);
            for(int i=0;i<n;i++) {
                int id=ids[i];sizes[id]++;
                for(int j=0;j<M;j++)sums[id*M+j]+=x[i*M+j];
            }
            for(int i=0;i<k;i++)if(sizes[i])for(int j=0;j<M;j++)centers[i*M+j]=sums[i*M+j]/sizes[i];
        }
        for(int i=0;i<n;i++)for(int j=0;j<M;j++)x[i*M+j]-=centers[ids[i]*M+j];
    }
};
