#pragma once
#include "neon.hpp"
#include <atomic>
#ifdef WITH_HEAD
#include "head.hpp"
#include "tensor.hpp"
static uintptr_t head_start,head_end;
static atomic<int> active_head{0};
static void init_head(Model& q){
    auto g=tensor(q,"token_embd.weight");
    check(g->type==GGML_TYPE_Q4_K&&g->ne[0]==1024&&g->ne[1]==151936&&
          ggml_is_contiguous(g),"unsupported head");
    head_start=reinterpret_cast<uintptr_t>(g->data);
    head_end=head_start+ggml_nbytes(g);
}
#endif
// Export only inside this benchmark executable. Leave the distributed CPU
// library and other llama.cpp applications untouched.
static atomic<int> active{0};
extern "C" void ggml_vec_dot_q4_K_q8_K(int n,float* dst,size_t bs,const void* w,size_t bx,
                                     const void* input,size_t by,int nr){
    static thread_local bool seen=false;
    if(!seen){seen=true;active.fetch_add(1,memory_order_relaxed);}
#ifdef WITH_HEAD
    auto address=reinterpret_cast<uintptr_t>(w);
    if(address>=head_start&&address<head_end){
        static thread_local bool seen_head=false;
        if(!seen_head){seen_head=true;active_head.fetch_add(1,memory_order_relaxed);}
        head_dot(n,dst,bs,w,bx,input,by,nr);
        return;
    }
#endif
    fast_dot(n,dst,bs,w,bx,input,by,nr);
}
#ifdef WITH_Q6
#include "q6.hpp"
static atomic<int> active6{0};
extern "C" void ggml_vec_dot_q6_K_q8_K(int n,float* dst,size_t bs,const void* w,size_t bx,
                                     const void* input,size_t by,int nr){
    static thread_local bool seen=false;
    if(!seen){seen=true;active6.fetch_add(1,memory_order_relaxed);}
    fast_six(n,dst,bs,w,bx,input,by,nr);
}
#endif
