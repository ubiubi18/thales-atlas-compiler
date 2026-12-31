#include <metal_stdlib>
using namespace metal;
inline long rshift(long v,uint k){
    if(k==0)return v;
    long q=(abs(v)+(1L<<(k-1)))>>k;
    return v<0 ? -q:q;
}
// A rounded signed division whose result fits a signed 32-bit field.
inline int div32(long a,uint d,device atomic_uint *stat,uint which){
    ulong v=ulong(abs(a))+(d>>1);
    uint q=0;
    for(int i=30;i>=0;i--){
        ulong t=ulong(d)<<i;
        if(v>=t){v-=t;q|=1u<<i;}
    }
    if(v>=d)atomic_fetch_add_explicit(stat+which,1u,memory_order_relaxed);
    return a<0 ? -int(q):int(q);
}

// Use only the logical token index to select a common or private address.
inline uint g_index(uint position, uint stream, uint layout) {
    uint prefix = layout >> 16;
    uint stride = layout & 65535u;
    return position + (position < prefix ? 0u : stream * stride);
}

// The prompt ends inside the common prefix. Materialize all requested
// logit rows and the first token. Later generated slots stay private.
kernel void g_repeat(device int *logits [[buffer(0)]],device uint *ids [[buffer(1)]],
                     uint2 tid [[thread_position_in_grid]]) {
    logits[(tid.y+1)*151936+tid.x]=logits[tid.x];
    if(!tid.x) ids[tid.y+1]=ids[0];
}

kernel void g_scores(device const int4 *q [[buffer(0)]],device const int4 *k [[buffer(1)]],
    device int *z [[buffer(2)]],constant uint4 &s [[buffer(3)]],uint3 tid [[thread_position_in_grid]]){
    uint h=tid.y&31, row=tid.y>>5, key=tid.x>>5, lane=tid.x&31;
    if(key>row+s.z)return;
    uint qh=(tid.z*s.x+row)*32+h;
    int4 a=q[qh*32+lane],b=k[((g_index(key,tid.z,s.y))*8+(h>>2))*32+lane];
    long sum=long(a.x)*b.x+long(a.y)*b.y+long(a.z)*b.z+long(a.w)*b.w;
    int dotval=simd_sum(int(rshift(sum,13)));
    if(!lane)z[qh*s.w+key]=int(rshift(long(dotval)*11585,20));
}
// Split a long value reduction across SIMD groups. Each partial is 64-bit.
// All 128 channels are restored only after adding every contribution.
template<uint Groups>
kernel void g_context(device const int *z [[buffer(0)]],device const int4 *v [[buffer(1)]],
    device const int2 *table [[buffer(2)]],device int *y [[buffer(3)]],device atomic_uint *stat [[buffer(4)]],
    constant uint4 &s [[buffer(5)]],uint3 grp [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]){
    constexpr uint threads=Groups*32;
    threadgroup uint mass[1152];
    threadgroup int partial[Groups];
    threadgroup long4 sums[threads];
    uint n=grp.y+s.z+1, qh=(grp.z*s.x+grp.y)*32+grp.x;
    device const int *p=z+qh*s.w;
    int m=-2147483647;
    for(uint i=t;i<n;i+=threads)m=max(m,p[i]);
    m=simd_max(m);
    if(!(t&31))partial[t>>5]=m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m=simd_max(partial[t&(Groups-1)]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int d=0;
    for(uint i=t;i<n;i+=threads){
        uint gap=uint(m)-uint(p[i]);
        int u=table[min(18432u,(gap+2)>>2)].x;
        mass[i]=uint(u);
        d+=u;
    }
    d=simd_sum(d);
    if(!(t&31))partial[t>>5]=d;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long4 acc=0;
    uint first=(grp.x>>2)*32+(t&31);
    for(uint i=t>>5;i<n;i+=Groups)acc+=long4(v[first+g_index(i,grp.z,s.y)*256])*long(mass[i]);
    sums[t]=acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t<128){
        uint den=0;
        long total=0;
        threadgroup const long *z64=(threadgroup const long *)sums;
        #pragma clang loop unroll(full)
        for(uint g=0;g<Groups;g++){
            den+=uint(partial[g]);
            total+=z64[g*128+t];
        }
        y[qh*128+t]=div32(total,den,stat,7);
    }
}
#define CONTEXT(NAME,G) template [[host_name(NAME)]] kernel void g_context<G>(device const int *,device const int4 *,device const int2 *,device int *,device atomic_uint *,constant uint4 &,uint3,uint)
CONTEXT("g_attend4",4);
CONTEXT("g_attend8",8);
#undef CONTEXT
