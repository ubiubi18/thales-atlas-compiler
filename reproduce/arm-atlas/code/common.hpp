#pragma once
#include "tensor.hpp"
#include "iq.hpp"
#include <numeric>
#include <random>
#include <atomic>
#include <thread>
#include <functional>
#include <map>
#include <set>

struct Sample {vector<float> gate,down;};
inline bool collect(ggml_tensor* t,bool ask,void* arg){
    bool gate=!strcmp(t->name,"ffn_norm-24"),down=!strcmp(t->name,"ffn_swiglu-24");
    if(ask)return gate||down;
    if(gate||down){
        auto& sample=*static_cast<Sample*>(arg);
        auto& v=gate?sample.gate:sample.down;
        check(t->type==GGML_TYPE_F32&&ggml_is_contiguous(t)&&t->ne[0]==(gate?1024:3072),"capture");
        v.resize(t->ne[0]);
        ggml_backend_tensor_get(t,v.data(),ggml_nbytes(t)-4*v.size(),4*v.size());
    }
    return true;
}
inline Sample get_sample(Model& q, Sample& s, const string& prompt){
    s={};q.prompt(prompt);check(s.gate.size()==1024&&s.down.size()==3072,"missing layer input");return s;
}
inline vector<uint8_t> quant(const vector<float>& x){
    check(x.size()%256==0,"shape");
    vector<uint8_t> v(x.size()/256*292);
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(),v.data(),x.size());
    return v;
}
inline ggml_vec_dot_t stock(){
    auto t=ggml_get_type_traits_cpu(GGML_TYPE_IQ4_XS);
    check(t->nrows==1&&t->vec_dot_type==GGML_TYPE_Q8_K,"unsupported backend");
    return t->vec_dot;
}
struct Matrix {
    int width,rows;
    size_t stride;
    const uint8_t* w;
    Matrix(Model& q,const string& part,int layer=24){
        auto t=tensor(q,"blk."+to_string(layer)+".ffn_"+part+".weight");
        width=t->ne[0];rows=t->ne[1];stride=t->nb[1];w=(const uint8_t*)t->data;
        check(t->type==GGML_TYPE_IQ4_XS&&width%256==0&&stride==size_t(width/256*136),"expected IQ4_XS");
    }
    void apply(ggml_vec_dot_t fn,const uint8_t* input,float* output,int first=0,int count=-1)const{
        for(int i=first;i<first+(count<0?rows:count);++i)
            fn(width,output+i,0,w+i*stride,0,input,0,1);
    }
};
inline void identical(const vector<float>& a,const vector<float>& b){
    check(a.size()==b.size()&&!memcmp(a.data(),b.data(),a.size()*4)&&
        all_of(a.begin(),a.end(),[](float f){return isfinite(f);}),"nonidentical or nonfinite output");
}
inline void barrier_memory(){asm volatile("":::"memory");}
