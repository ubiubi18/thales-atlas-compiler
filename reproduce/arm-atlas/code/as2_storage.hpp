#pragma once
// Separate the complete file size from the storage for decoded parameters.
// Keep the original accumulation order even for directly packed embeddings.
#include "as2_io.hpp"
#include <memory>

namespace as2 {
constexpr const char* storage[]={"warm","positions","packed"};

// Decode one signed 12-bit row fragment from 16 low bytes and eight nibble pairs.
inline void token12(const uint8_t* src,float gain,float32x4_t* v) {
    auto lo=vld1q_u8(src);
    auto top=vmovl_u8(vld1_u8(src+16));
    auto p=vorrq_u16(vmovl_u8(vget_low_u8(lo)),vshlq_n_u16(vandq_u16(top,vdupq_n_u16(15)),8));
    auto q=vorrq_u16(vmovl_high_u8(lo),vshlq_n_u16(vshrq_n_u16(top,4),8));
    auto a=vreinterpretq_s16_u16(vsubq_u16(p,vdupq_n_u16(2047)));
    auto b=vreinterpretq_s16_u16(vsubq_u16(q,vdupq_n_u16(2047)));
    v[0]=vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a))),gain);
    v[1]=vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(a)),gain);
    v[2]=vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(b))),gain);
    v[3]=vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(b)),gain);
}

// Use FP16 slopes directly. Reconstruct the same FP32 pair immediately before use.
inline void project(const uint16_t* slopes,const float* x,float* tmp,int n) {
    for(int j=0;j<n/2;j+=4) {
        auto z=vld2q_f32(x+2*j);
        auto t=as_cpu::scales(slopes+j);
        auto one=vdupq_n_f32(1);
        auto a=vmulq_f32(t,t);
        auto c=vdivq_f32(vsubq_f32(one,a),vaddq_f32(one,a));
        auto s=vdivq_f32(vaddq_f32(t,t),vaddq_f32(one,a));
        float32x4x2_t y;
        y.val[0]=vfmaq_f32(vmulq_f32(z.val[0],c),z.val[1],s);
        y.val[1]=vfmsq_f32(vmulq_f32(z.val[1],c),z.val[0],s);
        vst2q_f32(tmp+2*j,y);
    }
}

struct Compact {
    Model model;
    int tag,level;
    vector<uint16_t> tok16,pos16,gain12,gain13;
    vector<uint8_t> tok12,pos13;
    array<vector<uint16_t>,8> slopes;
    size_t bytes;

    Compact(const string& base,int mode,int tier):model(base,mode),tag(mode),level(tier),bytes(model.bytes) {
        if(!level) return;
        auto& net=model.net;
        ifstream f(base+(tag ? ".as02" : ".as01"),ios::binary);
        f.seekg(28);
        if(!tag) {
            if(level==2) tok16=read<uint16_t>(f,256*64);
            else f.seekg(256*64*2,ios::cur);
            pos16=read<uint16_t>(f,64*64);
        } else {
            check(tag==3 || (tag==2 && level==2),"unexpected storage policy");
            if(level==2) {
                gain12=read<uint16_t>(f,256);
                auto raw=read<uint8_t>(f,256*96);
                tok12.resize(raw.size());
                for(int p=0;p<256*96;p+=24) for(int j=0;j<16;j++) {
                    int off=p+12*j/8;
                    int id=((raw[off]+256*raw[off+1])>>(4*(j%2)))&4095;
                    tok12[p+j]=id&255;
                    tok12[p+16+j%8]|=(id>>8)<<(4*(j/8));
                }
            } else f.seekg(256*(96+2),ios::cur);
            gain13=read<uint16_t>(f,64);
            pos13=read<uint8_t>(f,64*104);
            if(tag==3) {
                f.seekg(320*2,ios::cur);
                for(int i=0;i<8;i++) {
                    auto& q=model.maps[i];
                    slopes[i]=read<uint16_t>(f,q.n/2);
                    vector<float>().swap(q.c);
                    vector<float>().swap(q.s);
                    if(i%4==3) f.seekg(512*2+32768/2,ios::cur);
                }
                check(f.tellg()==streampos(file_size),"bad Atlas4 slopes");
            }
        }
        vector<float>().swap(net.pos);
        if(level==2) vector<float>().swap(net.embed);
        bytes=4*(net.embed.size()+320)+2*(tok16.size()+pos16.size()+gain12.size()+gain13.size())
              +tok12.size()+pos13.size();
        for(int i=0;i<8;i++) bytes+=model.maps[i].bytes()+2*slopes[i].size();
        if(level==2) check(bytes==(tag==2 ? 67968u : 68608u),"packed byte accounting");
        if(level==1) check(bytes==(tag ? 109056u : 101376u),"position byte accounting");
        // Test the tied vocabulary and position rows against a separate warm
        // model in the benchmark. The packed model owns no dense embeddings.
    }

    void position(int t,float* x) const {
        if(!tag) {
            for(int j=0;j<64;j+=4) vst1q_f32(x+j,as_cpu::scales(pos16.data()+64*t+j));
            return;
        }
        uint32_t buf=0;
        auto row=pos13.data()+104*t;
        float gain=f16(gain13[t]);
        int left=0;
        for(int i=0;i<64;i++) {
            while(left<13) {
                buf|=uint32_t(*row++)<<left;
                left+=8;
            }
            x[i]=(int(buf&8191)-4095)*gain;
            buf>>=13;
            left-=13;
        }
    }

    template<bool four> void fragment(int id,int k,float32x4_t* v) const {
        if constexpr(four) token12(tok12.data()+id*96+k*24,f16(gain12[id]),v);
        else for(int j=0;j<4;j++) v[j]=as_cpu::scales(tok16.data()+id*64+k*16+4*j);
    }

    template<bool four> void token(int id,float* x) const {
        for(int k=0;k<4;k++) {
            float32x4_t v[4];
            fragment<four>(id,k,v);
            for(int j=0;j<4;j++) vst1q_f32(x+k*16+j*4,v[j]);
        }
    }

    template<bool four> void head(const float* z,float* logits) const {
        for(int id=0;id<256;id++) {
            float32x4_t a={},b={};
            for(int k=0;k<4;k++) {
                float32x4_t v[4];
                fragment<four>(id,k,v);
                for(int j=0;j<4;j+=2) {
                    int off=k*16+j*4;
                    a=vfmaq_f32(a,vld1q_f32(z+off),v[j]);
                    b=vfmaq_f32(b,vld1q_f32(z+off+4),v[j+1]);
                }
            }
            logits[id]=vaddvq_f32(vaddq_f32(a,b));
        }
    }

    void hidden(int t,float* x,float* z,Path path) {
        alignas(16) float tmp[128],pos[64];
        position(t,pos);
        for(int i=0;i<64;i++) x[i]+=pos[i];
        model.net.hidden_with(x,z,t,[&](int i,const float* src,float* dst) {
            if(tag==3) {
                project(slopes[i].data(),src,tmp,model.maps[i].n);
                src=tmp;
            }
            model.linear(i,src,dst,path);
        });
    }

    void forward(int id,int t,float* logits,Path path) {
        if(!level) return model.forward(id,t,logits,path);
        auto& net=model.net;
        alignas(16) float x[64],z[64];
        if(level==2) {
            if(tag) token<true>(id,x);
            else token<false>(id,x);
        } else copy_n(net.embed.data()+64*id,64,x);
        hidden(t,x,z,path);
        if(level==1) {
            for(int i=0;i<256;i++) logits[i]=dot(z,net.embed.data()+64*i,64);
        } else if(tag) head<true>(z,logits);
        else head<false>(z,logits);
    }
};

inline void check_rows(const Compact& q,const Net& ref) {
    float x[64];
    for(int i=0;i<64;i++) {
        q.position(i,x);
        check(equal(x,x+64,ref.pos.data()+i*64),"position mismatch");
    }
    for(int i=0;i<256;i++) {
        if(q.tag) q.token<true>(i,x);
        else q.token<false>(i,x);
        check(equal(x,x+64,ref.embed.data()+i*64),"token mismatch");
    }
}


} // namespace as2
