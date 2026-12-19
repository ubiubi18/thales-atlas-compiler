#pragma once
#include "candidates.hpp"
static atomic<int> selected_active{0};
#ifdef __APPLE__
extern "C" void atlas_set_iq(ggml_vec_dot_t);
static void selected_iq(int n,float* dst,size_t s,const void* w,size_t a,const void* x,size_t b,int r){
#else
extern "C" void ggml_vec_dot_iq4_xs_q8_K(int n,float* dst,size_t s,const void* w,size_t a,const void* x,size_t b,int r){
#endif
    static thread_local bool seen=false;
    if(!seen){seen=true;selected_active.fetch_add(1,memory_order_relaxed);}
#ifdef PREVIOUS
    iq_dot(n,dst,s,w,a,x,b,r);
#else
    alternatives::dot<ATLAS_KIND,ATLAS_DISTANCE,ATLAS_TWO>(n,dst,s,w,a,x,b,r);
#endif
}
