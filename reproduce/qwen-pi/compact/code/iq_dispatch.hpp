#pragma once
#include "model.hpp"
#include "iq.hpp"
#include <atomic>
static std::atomic<int> iq_active{0};
extern "C" void ggml_vec_dot_iq4_xs_q8_K(int n,float* d,size_t s,const void* w,size_t a,
                                         const void* x,size_t b,int r){
    static thread_local bool seen=false;
    if(!seen){iq_active.fetch_add(1,std::memory_order_relaxed);seen=true;}
    iq_dot(n,d,s,w,a,x,b,r);
}
