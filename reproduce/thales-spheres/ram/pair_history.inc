// The same gain vector multiplies the two distinct character projections.
// Keep an exact second int8 term only if their sum crosses the int8 limit.
inline void history_dot(const Model& m,const uint8_t* h,int32_t* y) {
    constexpr int cols=(Old-Pairs)*16;
    alignas(16) Byte x[cols],remainder[cols];
    const auto& a=as_plan(m);
    auto feature=[&](int j) {
        if(!a.slim) return vld1q_s8(m.embedding+(h[j]+(j%3)*V)*16);
        auto ix=a.index[h[j]];
        auto* start=m.embedding+(j%3)*16;
        auto v=vld1q_s8(start+ix.primary*D);
        return ix.add ? vaddq_s8(v,vld1q_s8(start+ix.add*D)) : v;
    };
    auto any=vdupq_n_u8(0);
    for(int k=0;k<Pairs;++k) {
        auto u=feature(k*2),v=feature(k*2+1);
        auto sum=vqaddq_s8(u,v);
        auto extra=vsubq_s8(vaddq_s8(u,v),sum);
        any=vorrq_u8(any,vreinterpretq_u8_s8(extra));
        vst1q_s8(x+k*16,sum);
        vst1q_s8(remainder+k*16,extra);
    }
    for(int j=Pairs*2;j<Old;++j) vst1q_s8(x+(j-Pairs)*16,feature(j));
    dot<cols,H,8>(m.weight,x,m.bias,y);
    if(vmaxvq_u8(any)) {
        if constexpr(Old>Pairs*2) std::memset(remainder+Pairs*16,0,cols-Pairs*16);
        dot<cols,H,8>(m.weight,remainder,y,y);
    }
}
