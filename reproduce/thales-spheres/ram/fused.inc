// The four coordinate steps have a common factor of 2. In normalized
// units their sum is 29, so four signed 10-bit values need at most
// 29 * 512 = 14,848 units. Widen before restoring the final scale.
template<int bits,int lane>
inline void four_lanes(const Byte* const* p,int i,int32_t* y,I32 offset,const uint8x16_t* low) {
    auto a=vld1q_s8(p[0]+i), b=vld1q_s8(p[1]+i);
    auto c=vld1q_s8(p[2]+i), d=vld1q_s8(p[3]+i);
    auto wa=vdupq_n_s8(5),wb=vdupq_n_s8(7),wc=vdupq_n_s8(8),wd=vdupq_n_s8(9);
    auto left=vmull_s8(vget_low_s8(a),vget_low_s8(wa));
    auto right=vmull_high_s8(a,wa);
    left=vmlal_s8(left,vget_low_s8(b),vget_low_s8(wb));
    right=vmlal_high_s8(right,b,wb);
    left=vmlal_s8(left,vget_low_s8(c),vget_low_s8(wc));
    right=vmlal_high_s8(right,c,wc);
    left=vmlal_s8(left,vget_low_s8(d),vget_low_s8(wd));
    right=vmlal_high_s8(right,d,wd);
    if constexpr(bits==10) {
        auto extract=[](uint8x16_t v) {
            if constexpr(lane!=0) v=vshrq_n_u8(v,2*lane);
            return vreinterpretq_s8_u8(vandq_u8(v,vdupq_n_u8(3)));
        };
        // At most 3 * 29 = 87, including all four low-bit fields.
        I8 residue=vmulq_s8(extract(low[0]),wa);
        residue=vmlaq_s8(residue,extract(low[1]),wb);
        residue=vmlaq_s8(residue,extract(low[2]),wc);
        residue=vmlaq_s8(residue,extract(low[3]),wd);
        left=vaddw_s8(vshlq_n_s16(left,2),vget_low_s8(residue));
        right=vaddw_high_s8(vshlq_n_s16(right,2),residue);
    }
    constexpr int shift=bits==10 ? 2 : 4;
    auto sum=[&](int j,I32 v) {
        vst1q_s32(y+i+j,vaddq_s32(vld1q_s32(y+i+j),vaddq_s32(v,offset)));
    };
    sum(0,vshll_n_s16(vget_low_s16(left),shift));
    sum(4,vshll_high_n_s16(left,shift));
    sum(8,vshll_n_s16(vget_low_s16(right),shift));
    sum(12,vshll_high_n_s16(right,shift));
}

template<int bits>
void fused(const Model& m,const uint8_t* h,int32_t* z) {
    auto& a=as_plan(m);
    constexpr int row_bytes=bits*H/8;
    constexpr int spacing=bits==8 ? 8 : 2;
    const auto* meta=reinterpret_cast<const Metadata*>(a.data()+a.nrows*Recent*row_bytes);
    const auto* carry=reinterpret_cast<const uint8_t*>(meta+a.nrows*Recent+1);
    const Byte* p[Recent];
    int row[Recent],origin=0;
    Index lookup[Recent];
    for(int k=0;k<Recent;++k) {
        lookup[k]=a.index[h[Old+k]];
        row[k]=lookup[k].primary*Recent+k;
        p[k]=a.data()+row[k]*row_bytes;
        origin+=meta[row[k]].origin*scales[k];
    }
    alignas(16) int32_t y[H];
    history_dot(m,h,y);
    for(int k=0;k<Recent;++k) {
        for(int i=meta[row[k]].begin;i<meta[row[k]+1].begin;++i) {
            int amount=spacing*scales[k]*(1<<bits);
            y[carry[i]&127]+=carry[i]&128 ? -amount : amount;
        }
        if(lookup[k].add)
            origin+=add_packed<bits>(a,lookup[k].add*Recent+k,scales[k],y);
    }
    auto off=vdupq_n_s32(origin);
    if constexpr(bits==10) {
        for(int i=0;i<H;i+=64) {
            uint8x16_t low[4];
            for(int k=0;k<Recent;++k)
                low[k]=vreinterpretq_u8_s8(vld1q_s8(p[k]+H+i/4));
            four_lanes<10,0>(p,i,y,off,low);
            four_lanes<10,1>(p,i+16,y,off,low);
            four_lanes<10,2>(p,i+32,y,off,low);
            four_lanes<10,3>(p,i+48,y,off,low);
        }
    } else for(int i=0;i<H;i+=16) four_lanes<8,0>(p,i,y,off,nullptr);
    output<8>(m,y,z);
}
