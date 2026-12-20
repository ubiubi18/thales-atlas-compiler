#pragma once
#include <arm_neon.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
namespace tiny {
using namespace std;
using Clock=chrono::steady_clock;
inline void check(bool ok,const char* why){if(!ok)throw runtime_error(why);}
template<typename T> vector<T> read(istream& f,size_t n){
    vector<T> a(n);
    check(bool(f.read(reinterpret_cast<char*>(a.data()),n*sizeof(T))),"truncated data");return a;
}
inline float dot(const float* a,const float* b,int n){
    float32x4_t p=vdupq_n_f32(0),r=p;
    int i=0;
    for(;i+8<=n;i+=8){
        p=vfmaq_f32(p,vld1q_f32(a+i),vld1q_f32(b+i));
        r=vfmaq_f32(r,vld1q_f32(a+i+4),vld1q_f32(b+i+4));
    }
    if(i<n)p=vfmaq_f32(p,vld1q_f32(a+i),vld1q_f32(b+i));
    return vaddvq_f32(vaddq_f32(p,r));
}
struct Matrix {
    int m,n,kind;
    vector<float> dense,coeff;
    vector<uint8_t> ix,frames;
    int code(int i)const{
        if(kind==2){
            int frame=i/16;
            return ((frames[frame/4]>>(2*(frame%4)))&3)+4*((ix[i/8]>>(i%8))&1);
        }
        int j=i*3/8,offset=i*3%8;
        int word=ix[j];
        if(offset>5)word|=ix[j+1]<<8;
        return (word>>offset)&7;
    }
    Matrix(istream& f,int m_,int n_,int kind_,const float* axes):m(m_),n(n_),kind(kind_){
        check(n%4==0&&m%4==0,"SIMD alignment");
        if(!kind){dense=read<float>(f,m*n);return;}
        check(m%16==0,"frame groups");
        int size=m*n/2;
        if(kind==2)frames=read<uint8_t>(f,size/64);
        ix=read<uint8_t>(f,size*(kind==2?1:3)/8);
        coeff=read<float>(f,size);dense.resize(m*n);
        for(int p=0;p<n/2;p++)for(int j=0;j<m;j++){
            int i=p*m+j,c=code(i);
            dense[j*n+2*p]=axes[2*c]*coeff[i];
            dense[j*n+2*p+1]=axes[2*c+1]*coeff[i];
        }
    }
    // Keep an entire group of 16 outputs in registers. Two projections per pair
    // are evaluated locally, even if another output group needs the same frame.
    void local_two(const float* x,float* y,const float* axes)const{
        const uint32x4_t selectors={1,2,4,8};
        for(int j=0;j<m;j+=16){
            float32x4_t accum[4]={};
            for(int p=0;p<n/2;p++){
                int i=p*m+j,g=i/16,k=(frames[g/4]>>(2*(g%4)))&3;
                auto a=axes+2*k;
                auto lo=vdupq_n_f32(a[0]*x[2*p]+a[1]*x[2*p+1]);
                auto hi=vdupq_n_f32(a[8]*x[2*p]+a[9]*x[2*p+1]);
                unsigned bits=ix[i/8]|(unsigned(ix[i/8+1])<<8);
                for(int u=0;u<4;u++){
                    auto mask=vtstq_u32(vdupq_n_u32(bits>>(4*u)),selectors);
                    accum[u]=vfmaq_f32(accum[u],vbslq_f32(mask,hi,lo),vld1q_f32(coeff.data()+i+4*u));
                }
            }
            for(int u=0;u<4;u++)vst1q_f32(y+j+4*u,accum[u]);
        }
    }
    void linear(const float* x,float* y,int packed,const float* axes)const{
        if(packed==2){local_two(x,y,axes);return;}
        if(!packed){
            for(int j=0;j<m;j++)y[j]=dot(x,dense.data()+n*j,n);
            return;
        }
        fill(y,y+m,0.0f);
        for(int p=0;p<n/2;p++){
            float z[8];
            for(int i=0;i<8;i++)z[i]=axes[2*i]*x[2*p]+axes[2*i+1]*x[2*p+1];
            if(kind==1){
                for(int j=0;j<m;j+=4){
                    int i=p*m+j,off=i*3/8;
                    uint32_t bits=(ix[off]|(unsigned(ix[off+1])<<8))>>(i*3%8);
                    float32x4_t v={z[bits&7],z[(bits>>3)&7],z[(bits>>6)&7],z[(bits>>9)&7]};
                    vst1q_f32(y+j,vfmaq_f32(vld1q_f32(y+j),v,vld1q_f32(coeff.data()+i)));
                }
            }else{
                const uint32x4_t selectors={1,2,4,8};
                for(int j=0;j<m;j+=16){
                    int i=p*m+j,g=i/16,k=(frames[g/4]>>(2*(g%4)))&3;
                    auto lo=vdupq_n_f32(z[k]),hi=vdupq_n_f32(z[k+4]);
                    unsigned bits=ix[i/8]|(unsigned(ix[i/8+1])<<8);
                    for(int t=0;t<16;t+=4){
                        auto mask=vtstq_u32(vdupq_n_u32(bits>>t),selectors);
                        auto v=vbslq_f32(mask,hi,lo);
                        vst1q_f32(y+j+t,vfmaq_f32(vld1q_f32(y+j+t),v,vld1q_f32(coeff.data()+i+t)));
                    }
                }
            }
        }
    }
};
struct Block {
    vector<float> g1,g2,keys,values;
    vector<Matrix> w;
    Block(vector<float> a,vector<float> b):g1(std::move(a)),g2(std::move(b)),keys(64*64),values(64*64){}
    Block(istream& f,int d,int h,int kind,const float* axes){
        g1=read<float>(f,d);g2=read<float>(f,d);keys.resize(64*d);values.resize(64*d);
        for(auto pair:array<pair<int,int>,4>{{{3*d,d},{d,d},{h,d},{d,h}}})
            w.emplace_back(f,pair.first,pair.second,kind,axes);
    }
};
struct Net {
    int d,h,kind;
    vector<float> axes,embed,pos,gain;
    vector<Block> blocks;
    // AS02 supplies packed maps to forward_with. No dense copies are needed.
    Net(vector<float> token,vector<float> position,array<vector<float>,5> gains)
        :d(64),h(128),kind(-1),embed(std::move(token)),pos(std::move(position)),gain(std::move(gains[0])){
        check(embed.size()==256*64 && pos.size()==64*64 && gain.size()==64,"common shape");
        for(int i:{1,3}){
            check(gains[i].size()==64 && gains[i+1].size()==64,"normalization shape");
            blocks.emplace_back(std::move(gains[i]),std::move(gains[i+1]));
        }
    }
    explicit Net(string path){
        ifstream f(path,ios::binary);
        auto head=read<uint32_t>(f,7);
        check(head[0]==0x31304e41&&head[3]==4&&head[4]==64&&head[6]==2,"AN01 header");
        d=head[1];h=head[2];kind=head[5];
        check((d==64&&h==128&&kind>=0&&kind<=2)||(d==48&&h==116&&kind==0),"shape");
        if(kind)axes=read<float>(f,16);
        embed=read<float>(f,256*d);pos=read<float>(f,64*d);gain=read<float>(f,d);
        blocks.reserve(2);
        for(int i=0;i<2;i++)blocks.emplace_back(f,d,h,kind,axes.data());
        check(f.peek()==EOF,"trailing bytes");
    }
    void norm(const float* x,float* y,const vector<float>& g){
        float s=1.0f/sqrtf(dot(x,x,d)/d+1e-5f);
        for(int i=0;i<d;i++)y[i]=x[i]*s*g[i];
    }
    void forward(int token,int t,float* logits,int packed){
        check(kind>=0,"packed maps require forward_with");
        forward_with(token,t,logits,[&](int i,const float* x,float* y){
            blocks[i/4].w[i%4].linear(x,y,packed,axes.data());
        });
    }
    // AS reuses the same attention, cache and vocabulary with packed linear maps.
    template<class Linear> void forward_with(int token,int t,float* logits,Linear linear){
        float x[64],z[64];
        for(int i=0;i<d;i++)x[i]=embed[token*d+i]+pos[t*d+i];
        hidden_with(x,z,t,linear);
        for(int i=0;i<256;i++)logits[i]=dot(z,embed.data()+d*i,d);
    }
    template<class Linear> void hidden_with(float* x,float* z,int t,Linear linear){
        int slot=0;
        float qkv[192],mixed[64],hidden[128],y[64],a[64];
        for(auto& l:blocks){
            norm(x,z,l.g1);linear(slot++,z,qkv);
            copy_n(qkv+d,d,l.keys.data()+t*d);
            copy_n(qkv+2*d,d,l.values.data()+t*d);
            int dk=d/4;float scale=1.f/sqrtf(float(dk));
            for(int off=0;off<d;off+=dk){
                for(int j=0;j<=t;j++)a[j]=scale*dot(qkv+off,l.keys.data()+d*j+off,dk);
                float mx=*max_element(a,a+t+1),sum=0;
                for(int j=0;j<=t;j++){a[j]=expf(a[j]-mx);sum+=a[j];}
                fill(mixed+off,mixed+off+dk,0);
                for(int j=0;j<=t;j++){
                    float weight=a[j]/sum;auto v=l.values.data()+d*j+off;
                    for(int k=0;k<dk;k++)mixed[off+k]+=weight*v[k];
                }
            }
            linear(slot++,mixed,y);
            for(int i=0;i<d;i++)x[i]+=y[i];
            norm(x,z,l.g2);linear(slot++,z,hidden);
            for(int j=0;j<h;j++)hidden[j]=max(hidden[j],0.f);
            linear(slot++,hidden,y);
            for(int i=0;i<d;i++)x[i]+=y[i];
        }
        norm(x,z,gain);
    }
};
}
