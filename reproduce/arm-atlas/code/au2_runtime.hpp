// Select one inner-product layout per CPU and keep the original file and cache.
#pragma once
#include "local.hpp"
#include "au2_quant.hpp"
#if defined(ATLAS_AU2_A72)
#include "au2_a72.hpp"
#endif

namespace au2 {
// The maximum is reduced independently from its index. Search the first
// matching vector from the start to preserve std::max_element tie handling.
inline int first_max(const float* p,int n) {
    auto fallback=[&](){return int(max_element(p,p+n)-p);};
    if(n<16 || n%16) return fallback();
    auto a=vld1q_f32(p), b=vld1q_f32(p+4), c=vld1q_f32(p+8), d=vld1q_f32(p+12);
    for(int i=16;i<n;i+=16) {
        a=vmaxq_f32(a,vld1q_f32(p+i));
        b=vmaxq_f32(b,vld1q_f32(p+i+4));
        c=vmaxq_f32(c,vld1q_f32(p+i+8));
        d=vmaxq_f32(d,vld1q_f32(p+i+12));
    }
    float high=vmaxvq_f32(vmaxq_f32(vmaxq_f32(a,b),vmaxq_f32(c,d)));
    if(!isfinite(high)) return fallback();
    auto ref=vdupq_n_f32(high);
    for(int i=0;i<n;i+=16) {
        auto lo=vorrq_u32(vceqq_f32(ref,vld1q_f32(p+i)),vceqq_f32(ref,vld1q_f32(p+i+4)));
        auto hi=vorrq_u32(vceqq_f32(ref,vld1q_f32(p+i+8)),vceqq_f32(ref,vld1q_f32(p+i+12)));
        if(vmaxvq_u32(vorrq_u32(lo,hi))) {
            for(int j=0;j<16;j++) if(p[i+j]==high) return i+j;
        }
    }
    return fallback();
}

#ifdef __ARM_FEATURE_DOTPROD
constexpr int extra_threads=4;
constexpr const char* kernel="lane8";
#else
constexpr int extra_threads=3;
constexpr const char* kernel="stream4";
#endif

#ifdef ATLAS_AU2_A72
constexpr bool a72_build=true;
#else
constexpr bool a72_build=false;
#endif

template<bool head,bool tuned=a72_build> void run(const void* weights,const void* input,void* output,int n,int rows,
                             int first,int end,int from,int until) {
    if(verify) {
        if constexpr(head) {
            au::tally.chunks.fetch_add(1,memory_order_relaxed);
            au::tally.outputs.fetch_add((until-from)*(end-first),memory_order_relaxed);
        } else chunks.fetch_add(1,memory_order_relaxed);
    }
    int full=until-(until-from)%4;
    if(full>from) {
#ifdef __ARM_FEATURE_DOTPROD
        apply<8,transposed,head>(weights,input,output,n,rows,first,end,from,full);
#else
#ifdef ATLAS_AU2_A72
        if constexpr(tuned) {
            if constexpr(head) a72::block<true,5,4>(weights,input,output,n,rows,first,end,from,full);
            else a72::block<false,1,8>(weights,input,output,n,rows,first,end,from,full);
        } else
#endif
        {
            stream<direct,head>(weights,input,output,n,rows,first,end,from,full);
        }
#endif
    }
    if(full==until) return;
    auto w=static_cast<const uint8_t*>(weights);
    auto x=static_cast<const uint8_t*>(input);
    auto y=static_cast<float*>(output);
    // A shrinking group of three fits in one strip, avoiding a 2+1 reread.
    if constexpr(head) {
        auto src=x+full*au::stride;
        auto dst=y+rows*full;
        if(until-full==3) au::strip<3,false>(w,src,dst,rows,first,end);
        if(until-full==2) au::strip<2,false>(w,src,dst,rows,first,end);
        if(until-full==1) au::strip<1,false>(w,src,dst,rows,first,end);
    } else {
        if(until-full==3) tile<3>(n,rows,w,x,y,first,end,full);
        if(until-full==2) tile<2>(n,rows,w,x,y,first,end,full);
        if(until-full==1) tile<1>(n,rows,w,x,y,first,end,full);
    }
}

inline bool use_original(int count) {
#ifdef __ARM_FEATURE_DOTPROD
    (void)count;
    return false;
#else
    return count<=4;
#endif
}

// The pilot forces the candidate for every batch. The worker keeps AU for
// small Pi groups and enables the streaming path on larger ones.
template<bool tuned=a72_build>
inline void configure(local::Engine& engine,int threads,int count,bool pilot=false) {
    if(!pilot && use_original(count)) {
        engine.configure(threads);
        atlas_set_head(count==1 ? au::apply<1> : au::apply<4,true>);
    } else {
        engine.configure(threads,run<false,tuned>,first_max);
        atlas_set_head(run<true,tuned>);
    }
}
} // namespace au2
