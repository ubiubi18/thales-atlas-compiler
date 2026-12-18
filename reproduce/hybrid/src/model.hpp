// CPU inference on 288-wide stories15M. All serialized weights are little endian.
#pragma once
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#include <stdexcept>
using namespace std;
using Bytes=vector<uint8_t>;
using Clock=chrono::steady_clock;
constexpr int V=32000,D=288,L=6,F=768,HD=48,T=64;
#ifdef TAC_EXACT
constexpr int R=15951;
#else
constexpr int R=15063;
#endif
// Align all floating-point vectors passed to Accelerate, including temporaries.
struct alignas(64) Row:array<float,D>{};
static_assert(sizeof(Row)==D*sizeof(float));
using Scores=array<float,V>;
using Header=array<uint32_t,16>;
constexpr int VocabSize=R*(D+4)+2*V,TokenizerSize=433869;
enum Format {Raw=0,Q8=1,Q4=2,Thales=3,Uniform=4,Grid=5,Learned=6};
inline void require(bool ok,const string& msg){if(!ok)throw runtime_error(msg);}
template<class A> void read_exact(istream& f,A* p,size_t n){
    if(!f.read((char*)p,n*sizeof(A)))throw runtime_error("truncated input");
}
template<typename A> void dump(ostream& f,const A* p,size_t n) {
    if(!f.write((const char*)p,n*sizeof(A)))throw runtime_error("write error");
}
inline float halfvalue(const uint8_t* src){__fp16 d;memcpy(&d,src,2);return float(d);}
inline void sethalf(uint8_t* dest,float a){__fp16 d=a;memcpy(dest,&d,2);}
constexpr int step(Format mode){return mode==Q8?34:18;}
constexpr size_t bodybytes(Format mode){return mode==Raw?23902848:(mode==Q8?6360192:3374208);}
constexpr bool polar(Format mode){return mode==Thales||mode==Uniform;}
struct Atlas {
    array<float,16> x{},y{};
};
struct Vocab {
    vector<float> scales;
    vector<int8_t> codes;
    vector<uint16_t> ids;
    void read(istream& file,const Header& h){
        require(h[5]==0,"packed vocabulary requires the compact runner");
        scales.resize(R);codes.resize(R*D);ids.resize(V);
        read_exact(file,scales.data(),R);read_exact(file,codes.data(),R*D);read_exact(file,ids.data(),V);
        require(*max_element(ids.begin(),ids.end())<R,"bad row index");
    }
    void input(int token,Row& x)const{
        int i=ids[token];
        for(int j=0;j<D;j++)x[j]=scales[i]*codes[i*D+j];
    }
    void output(const Row& x,Scores& z)const{
        array<int8_t,D> a;
        float peak=0;
        for(float v:x)peak=max(peak,abs(v));
        float s=max(peak/127,1e-12f);
        for(int j=0;j<D;j++)a[j]=int8_t(roundf(x[j]/s));
        array<float,R> temp;
        for(int i=0;i<R;i++){
            int32x4_t sum=vdupq_n_s32(0);
            #pragma clang loop unroll(full)
            for(int j=0;j<D;j+=16)sum=vdotq_s32(sum,vld1q_s8(a.data()+j),vld1q_s8(codes.data()+i*D+j));
            temp[i]=vaddvq_s32(sum)*(scales[i]*s);
        }
        for(int i=0;i<V;i++)z[i]=temp[ids[i]];
    }
};
// Each tile holds 16 outputs and 32 inputs. Codes in Q4/Q8 are striped
// across four rows so a single ARM dot instruction processes four results.
struct Activation {float scale;int8x16_t a,b;};
inline Activation prepare(const float* x){
    float32x4_t v[8];float32x4_t peak=vdupq_n_f32(0);
    for(int i=0;i<8;i++){v[i]=vld1q_f32(x+i*4);peak=vmaxq_f32(peak,vabsq_f32(v[i]));}
    float s=max(vmaxvq_f32(peak)/127,1e-12f);
    auto part=[&](int i){
        int16x4_t q[4];float inv=1/s;
        for(int j=0;j<4;j++) q[j]=vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v[i+j],inv)));
        return vcombine_s8(vmovn_s16(vcombine_s16(q[0],q[1])),vmovn_s16(vcombine_s16(q[2],q[3])));
    };
    return {s,part(0),part(4)};
}
struct Plane {float scale;int8x16_t p[16];};
inline Plane project_angles(const float* x,const Atlas& d) {
    Plane v;
    float peak=0;
    for(int i=0;i<32;i+=2)peak=max(peak,x[i]*x[i]+x[i+1]*x[i+1]);
    v.scale=max(sqrtf(peak)/127,1e-12f);float inv=1/v.scale;
    for(int j=0;j<16;j++){
        int16x4_t q[4];
        for(int k=0;k<4;k++){
            auto a=vmulq_n_f32(vld1q_f32(&d.x[4*k]),x[j*2]);
            auto dot=vfmaq_n_f32(a,vld1q_f32(&d.y[4*k]),x[j*2+1]);
            q[k]=vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(dot,inv)));
        }
        v.p[j]=vcombine_s8(vmovn_s16(vcombine_s16(q[0],q[1])),vmovn_s16(vcombine_s16(q[2],q[3])));
    }
    return v;
}
template<bool eight>
inline int32x4_t dot4(const uint8_t* codes,const Activation& x) {
    auto acc=vdupq_n_s32(0);
    auto lane=[&](auto index){
        constexpr int i=decltype(index)::value;
        auto lo=vld1q_u8(codes+16*i);
        if constexpr(eight) {
            acc=vdotq_laneq_s32(acc,vreinterpretq_s8_u8(lo),x.a,i);
            acc=vdotq_laneq_s32(acc,vld1q_s8((const int8_t*)codes+64+16*i),x.b,i);
        } else {
            auto a=vsubq_u8(vandq_u8(lo,vdupq_n_u8(15)),vdupq_n_u8(8));
            auto b=vsubq_u8(vshrq_n_u8(lo,4),vdupq_n_u8(8));
            acc=vdotq_laneq_s32(acc,vreinterpretq_s8_u8(a),x.a,i);
            acc=vdotq_laneq_s32(acc,vreinterpretq_s8_u8(b),x.b,i);
        }
    };
    lane(integral_constant<int,0>{});lane(integral_constant<int,1>{});
    lane(integral_constant<int,2>{});lane(integral_constant<int,3>{});
    return acc;
}
struct Projection {
    int m=0,n=0;
    Format kind{};
    Bytes data;
    Atlas fitted;
    float cx=0,cy=0;
    void read(istream& s,int out,int in,Format f) {
        m=out;n=in;kind=f;
        if(f==Learned){
            read_exact(s,&fitted,1);
            read_exact(s,&cx,1);read_exact(s,&cy,1);
        }
        data.resize(f==Raw?size_t(m*n*4):size_t(m*n/32*step(f)));
        read_exact(s,data.data(),data.size());
    }
    template<Format mode> void execute(const float* x,float* y,const Atlas& directions) const {
        constexpr bool use_polar=polar(mode);
        constexpr int blocksize=16*step(mode);
        Activation v[F/32];Plane planes[F/32];
        for(int i=0;i<n/32;i++){
            if constexpr(use_polar)planes[i]=project_angles(x+i*32,directions);
            else v[i]=prepare(x+i*32);
        }
        const uint8_t* p=data.data();
        for(int r=0;r<m;r+=16){
            float32x4_t acc[4]={};
            for(int g=0;g<n/32;g++,p+=blocksize){
                int32x4_t z[4];float scale;
                if constexpr(use_polar){
                    scale=planes[g].scale;
                    int16x8_t a={},b={};
                    #pragma clang loop unroll(full)
                    for(int i=0;i<16;i++){
                        auto keys=vld1q_u8(p+32+16*i);
                        auto dir=vandq_u8(keys,vdupq_n_u8(15));
                        auto q=vqtbl1q_s8(planes[g].p[i],dir);
                        auto amp=vreinterpretq_s8_u8(vshrq_n_u8(keys,4));
                        a=vmlal_s8(a,vget_low_s8(q),vget_low_s8(amp));
                        b=vmlal_high_s8(b,q,amp);
                    }
                    z[0]=vmovl_s16(vget_low_s16(a));z[1]=vmovl_high_s16(a);
                    z[2]=vmovl_s16(vget_low_s16(b));z[3]=vmovl_high_s16(b);
                } else {
                    scale=v[g].scale;
                    for(int j=0;j<4;j++)z[j]=dot4<mode==Q8>(p+32+j*(mode==Q8?128:64),v[g]);
                }
                for(int j=0;j<4;j++) {
                    auto s=vcvt_f32_f16(vld1_f16((const __fp16*)(p+8*j)));
                    acc[j]=vfmaq_f32(acc[j],vcvtq_f32_s32(z[j]),vmulq_n_f32(s,scale));
                }
            }
            for(int j=0;j<4;j++)vst1q_f32(y+r+4*j,acc[j]);
        }
    }
    void apply(const float* x,float* y,const Atlas& d)const {
        if(kind==Raw)cblas_sgemv(CblasRowMajor,CblasNoTrans,m,n,1,(const float*)data.data(),n,x,1,0,y,1);
        else if(kind==Q8)execute<Q8>(x,y,d);
        else if(kind==Learned){
            execute<Thales>(x,y,fitted);
            float offset=0;
            for(int i=0;i<n;i+=2)offset+=cx*x[i]+cy*x[i+1];
            for(int i=0;i<m;i++)y[i]+=offset;
        }
        else if(polar(kind))execute<Thales>(x,y,d);
        else execute<Q4>(x,y,d);
    }
};
struct Layer {
    Row att,ff;
    Projection q,k,v,o,gate,up,down;
    void read(istream& file,Format mode){
        read_exact(file,att.data(),D);
        for(auto* a:{&q,&k,&v,&o})a->read(file,D,D,mode);
        read_exact(file,ff.data(),D);
        gate.read(file,F,D,mode);up.read(file,F,D,mode);down.read(file,D,F,mode);
    }
};
inline void normalize(Row& x,const Row& w) {
    float a=1.f/sqrtf(cblas_sdot(D,x.data(),1,x.data(),1)/D+1e-5f);
    for(int j=0;j<D;j++)x[j]*=a*w[j];
}
constexpr uint32_t MAGIC=0x31424154;
// Vectorized max followed by the first matching index preserves token order.
template<size_t N> int first_max(const array<float,N>& a){
    auto v=vdupq_n_f32(-INFINITY);
    size_t i=0;
    for(;i+4<=N;i+=4)v=vmaxq_f32(v,vld1q_f32(a.data()+i));
    float peak=vmaxvq_f32(v);
    for(;i<N;i++)peak=max(peak,a[i]);
    for(i=0;i<N;i++)if(a[i]==peak)return int(i);
    throw runtime_error("invalid scores");
}
// Use a single compiled transformer body for both vocabulary layouts.
// Keep floating-point operations independent of the inlining of the caller.
struct Transformer {
    array<Layer,L> layers;
    Row last;
    Atlas directions;
    Format mode;
    vector<Row> keys,values;
    float cs[T][HD/2],sn[T][HD/2];
    Transformer():keys(L*T),values(L*T){}
    void rotate(Row& x,int pos)const {
        for(int i=0;i<D;i+=2){
            int j=i%HD/2;float u=x[i],v=x[i+1];
            x[i]=cs[pos][j]*u-sn[pos][j]*v;x[i+1]=sn[pos][j]*u+cs[pos][j]*v;
        }
    }
    __attribute__((noinline)) void transform(Row& x,int t){
        Row q,y,r;array<float,F> g,u;
        for(int l=0;l<L;l++){
            auto& w=layers[l];y=x;normalize(y,w.att);
            Row* k=keys.data()+l*T;Row* v=values.data()+l*T;
            w.q.apply(y.data(),q.data(),directions);
            w.k.apply(y.data(),k[t].data(),directions);
            w.v.apply(y.data(),v[t].data(),directions);
            rotate(q,t);rotate(k[t],t);r.fill(0);
            for(int j=0;j<D;j+=HD){
                float att[T];float peak=-INFINITY,total=0;
                for(int s=0;s<=t;s++){
                    att[s]=cblas_sdot(HD,&q[j],1,&k[s][j],1)/sqrtf(HD);peak=max(peak,att[s]);
                }
                for(int s=0;s<=t;s++){att[s]=expf(att[s]-peak);total+=att[s];}
                for(int s=0;s<=t;s++){
                    float coeff=att[s]/total;
                    for(int i=j;i<j+HD;i++)r[i]+=coeff*v[s][i];
                }
            }
            w.o.apply(r.data(),y.data(),directions);
            for(int i=0;i<D;i++)x[i]+=y[i];
            y=x;normalize(y,w.ff);
            w.gate.apply(y.data(),g.data(),directions);
            w.up.apply(y.data(),u.data(),directions);
            for(int i=0;i<F;i++)g[i]=u[i]*g[i]/(1+expf(-g[i]));
            w.down.apply(g.data(),y.data(),directions);
            for(int i=0;i<D;i++)x[i]+=y[i];
        }
        normalize(x,last);
    }
};
template<class Vocabulary> struct Network:Transformer {
    Vocabulary vocab;
    explicit Network(const string& path){
        ifstream file(path,ios::binary);
        Header h;read_exact(file,h.data(),h.size());
        require(h[0]==MAGIC && h[1]<=Learned && h[2]==D && h[3]==R && h[4]==TokenizerSize,"invalid model");
        mode=Format(h[1]);vocab.read(file,h);
        if(polar(mode))read_exact(file,&directions,1);
        for(auto& l:layers)l.read(file,mode);
        read_exact(file,last.data(),D);
        file.ignore(TokenizerSize);
        require(file.gcount()==TokenizerSize && file.peek()==EOF,"bad model size");
        for(int t=0;t<T;t++)for(int j=0;j<HD/2;j++){
            float a=t/powf(10000.f,2.f*j/HD);cs[t][j]=cosf(a);sn[t][j]=sinf(a);
        }
    }
    template<class Source> Row hidden(const Source& table,int id,int t){
        Row x;table.input(id,x);
        transform(x,t);
        return x;
    }
    template<class Source> void forward(const Source& table,int id,int t,Scores& z){
        table.output(hidden(table,id,t),z);
    }
    void forward(int id,int t,Scores& z){
        forward(vocab,id,t,z);
    }
};
using Model=Network<Vocab>;
