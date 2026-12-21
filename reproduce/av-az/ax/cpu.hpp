// SPDX-License-Identifier: MIT
// Qwen3-0.6B-Base, short contexts, little-endian ARM64. See layout.py.
#pragma once
#include <arm_neon.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ax {
constexpr int N=1024, F=3072, H=128, L=28, V=151936, T=64, G=64;
#ifdef THALES_MLX_BF16
// MLX community Q4 stores scales, offsets and norms as BF16. Read the
// original bytes directly. Extending BF16 to float32 is exact on ARM64.
struct Half {
    uint16_t bits;
    operator float() const {
        uint32_t word = uint32_t(bits) << 16;
        float value;
        __builtin_memcpy(&value, &word, sizeof(value));
        return value;
    }
};
static_assert(sizeof(Half) == 2);
#else
using Half=__fp16;
#endif
inline void require(bool ok,const char* why) { if(!ok) throw std::runtime_error(why); }
struct File {
    std::ifstream index;
    uint64_t size=0,rotated=0,count=0;
    const uint8_t* data=nullptr;
    explicit File(const std::string& base):index(base+".idx",std::ios::binary) {
        char magic[8];
        index.read(magic,8);
        index.read(reinterpret_cast<char*>(&size),8);
        index.read(reinterpret_cast<char*>(&rotated),8);
        index.read(reinterpret_cast<char*>(&count),8);
        require(index && std::string(magic,8)=="AXINDEX1" && rotated<=1 &&
                count==(rotated?1292:704) && size>300000000 && size<350000000,"bad index");
        int fd=open((base+".safetensors").c_str(),O_RDONLY);
        require(fd>=0,"missing weights");
        struct stat st{};
        if(fstat(fd,&st)==0 && uint64_t(st.st_size)==size)
            data=static_cast<const uint8_t*>(mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0));
        close(fd);
        require(data && data!=MAP_FAILED,"could not map weights");
    }
    File(const File&)=delete;
    ~File(){munmap(const_cast<uint8_t*>(data),size);}
    template<typename S> const S* read(size_t n) {
        uint64_t offset=0;
        index.read(reinterpret_cast<char*>(&offset),8);
        require(index && count && offset%alignof(S)==0 && offset<size &&
                n<=(size-offset)/sizeof(S),"bad index offset");
        --count;
        return reinterpret_cast<const S*>(data+offset);
    }
};

// One 64-channel group. Interleave inputs once, then reuse them for every output.
struct Group { float even[32],odd[32],sum; };

inline float32x4_t add8(float32x4_t acc,uint8x8_t nibble,const float* x) {
    auto u=vmovl_u8(nibble);
    auto lo=vcvtq_f32_u32(vmovl_u16(vget_low_u16(u)));
    auto hi=vcvtq_f32_u32(vmovl_u16(vget_high_u16(u)));
    acc=vfmaq_f32(acc,lo,vld1q_f32(x));
    return vfmaq_f32(acc,hi,vld1q_f32(x+4));
}
inline float dot64(const uint8_t* q,const Group& x) {
    float32x4_t even=vdupq_n_f32(0),odd=even;
    for(int j=0;j<32;j+=8) {
        auto z=vld1_u8(q+j);
        even=add8(even,vand_u8(z,vdup_n_u8(15)),x.even+j);
        odd=add8(odd,vshr_n_u8(z,4),x.odd+j);
    }
    return vaddvq_f32(vaddq_f32(even,odd));
}

struct Linear {
    int m=0,ng=0;
    const uint8_t* q=nullptr;
    const Half *scales=nullptr,*biases=nullptr,*gain=nullptr;
    std::vector<std::array<float,2>> rotation;

    void init(File& f,int rows,int cols,bool rotate=true) {
        m=rows;
        ng=cols/G;
        q=f.read<uint8_t>(size_t(m)*cols/2);
        scales=f.read<Half>(m*ng);
        biases=f.read<Half>(m*ng);
        if(!rotate || !f.rotated)return;
        auto theta=f.read<float>(cols/2);
        auto pairs=f.read<int16_t>(cols);
        gain=f.read<Half>(cols);
        for(int i=0;i<cols;i++) {
            require(pairs[i]==i%G && theta[i/2]==theta[i/G*(G/2)],"unsupported pair layout");
            if(i%G==0)rotation.push_back({std::cos(theta[i/2]),std::sin(theta[i/2])});
        }
    }

    void apply(const float* x,float* y) const {
        Group g[F/G];
        for(int i=0;i<ng;i++) {
            float c=gain?rotation[i][0]:1.f,s=gain?rotation[i][1]:0.f;
            float total=0;
            for(int j=0;j<32;j++) {
                int k=i*G+2*j;
                float a=x[k],b=x[k+1];
                if(gain){a*=float(gain[k]);b*=float(gain[k+1]);}
                float u=c*a+s*b, v=c*b-s*a;
                g[i].even[j]=u;
                g[i].odd[j]=v;
                total+=u+v;
            }
            g[i].sum=total;
        }
        for(int row=0;row<m;row++) {
            float v=0;
            for(int i=0;i<ng;i++) {
                int k=row*ng+i;
                v+=float(scales[k])*dot64(q+32*k,g[i])+float(biases[k])*g[i].sum;
            }
            y[row]=v;
        }
    }

    void embed(int token,float* out) const {
        require(token>=0 && token<V,"bad input");
        for(int i=0;i<N;i++) {
            int k=token*ng+i/G;
            int value=(q[token*N/2+i/2]>>((i&1)*4))&15;
            out[i]=value*float(scales[k])+float(biases[k]);
        }
    }
};

inline void rms(const float* x,float* y,const Half* w,int n) {
    float sum=0;
    for(int i=0;i<n;i++)sum+=x[i]*x[i];
    float scale=1.f/std::sqrt(sum/n+1.e-6f);
    for(int i=0;i<n;i++)y[i]=x[i]*scale*float(w[i]);
}
struct Layer {
    const Half *norm,*ff,*qn,*kn;
    Linear q,k,v,o,gate,up,down;
    float keys[T][N],values[T][N];
    void init(File& f) {
        norm=f.read<Half>(N);ff=f.read<Half>(N);
        qn=f.read<Half>(H);kn=f.read<Half>(H);
        q.init(f,2*N,N);k.init(f,N,N);v.init(f,N,N);o.init(f,N,2*N);
        gate.init(f,F,N);up.init(f,F,N);down.init(f,N,F);
    }
};

struct Network {
    File file;
    Layer blocks[L];
    Linear vocab;
    const Half* norm;
    float co[T][H/2],si[T][H/2],logits[V];
    explicit Network(const std::string& base):file(base) {
        vocab.init(file,V,N,false);
        for(auto& layer:blocks)layer.init(file);
        norm=file.read<Half>(N);
        require(!file.count && file.index.peek()==EOF,"trailing index data");
        for(int t=0;t<T;t++)for(int j=0;j<H/2;j++) {
            double phase=t*std::pow(1.e6,-2.*j/H);
            co[t][j]=std::cos(phase);si[t][j]=std::sin(phase);
        }
    }
    void rotate(float* a,int t,const Half* g) const {
        rms(a,a,g,H);
        for(int j=0;j<H/2;j++) {
            float u=a[j],v=a[j+H/2];
            a[j]=u*co[t][j]-v*si[t][j];
            a[j+H/2]=u*si[t][j]+v*co[t][j];
        }
    }
    // Position zero starts a fresh prompt. Call subsequent positions in order.
    int step(int id,int t,bool readout=true) {
        require(t>=0 && t<T,"context length");
        float x[N],a[N],q[2*N],y[2*N],g[F],u[F];
        vocab.embed(id,x);
        for(auto& b:blocks) {
            rms(x,a,b.norm,N);
            b.q.apply(a,q); b.k.apply(a,b.keys[t]); b.v.apply(a,b.values[t]);
            for(int h=0;h<8;h++)rotate(b.keys[t]+h*H,t,b.kn);
            for(int h=0;h<16;h++) {
                float* z=q+h*H;
                rotate(z,t,b.qn);
                int start=(h/2)*H;
                float score[T];
                for(int p=0;p<=t;p++) {
                    const float* k=b.keys[p]+start;
                    float dot=0;
                    for(int i=0;i<H;i++)dot+=z[i]*k[i];
                    score[p]=dot/std::sqrt(float(H));
                }
                float best=*std::max_element(score,score+t+1);
                float sum=0;
                for(int p=0;p<=t;p++)sum+=(score[p]=std::exp(score[p]-best));
                auto* out=y+h*H;
                std::fill_n(out,H,0.f);
                for(int p=0;p<=t;p++) {
                    float weight=score[p]/sum;
                    auto* value=b.values[p]+start;
                    for(int i=0;i<H;i++)out[i]+=weight*value[i];
                }
            }
            b.o.apply(y,a);
            for(int i=0;i<N;i++)x[i]+=a[i];
            rms(x,a,b.ff,N);
            b.gate.apply(a,g); b.up.apply(a,u);
            for(int i=0;i<F;i++)g[i]=u[i]*g[i]/(1.f+std::exp(-g[i]));
            b.down.apply(g,a);
            for(int i=0;i<N;i++)x[i]+=a[i];
        }
        if(!readout)return -1;
        rms(x,a,norm,N);
        vocab.apply(a,logits);
        return int(std::max_element(logits,logits+V)-logits);
    }
};
}
