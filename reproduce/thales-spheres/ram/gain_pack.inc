// Preserve the trained 4/5-bit gains in the resident plan. Each 32-output
// tile has eight vectors of 16 gains per group of four inputs. Two vectors
// share one byte array. A fifth plane exists only where the scale is four.
constexpr int Inputs=(Old-Pairs)*16;
constexpr int First=(Pairs ? 2 : 4)*16;
constexpr int Tile=Inputs*16+(Inputs-First)*4;
constexpr int GainBytes=Tile*(H/32);
inline void store_gains(const Byte* src,Byte* dest) {
    for(int col=0;col<Inputs;col+=4) {
        for(int j=0;j<16;++j) {
            uint8_t extra=0;
            for(int g=0;g<8;g+=2) {
                uint8_t left=static_cast<uint8_t>(2*src[g*16+j]);
                uint8_t right=static_cast<uint8_t>(2*src[g*16+16+j]);
                dest[g*8+j]=static_cast<Byte>((left&240)|(right>>4));
                extra|=uint8_t(((left>>3)&1)<<g);
                extra|=uint8_t(((right>>3)&1)<<(g+1));
            }
            if(col>=First) dest[64+j]=static_cast<Byte>(extra);
        }
        src+=128;
        dest+=col<First ? 64 : 80;
    }
}

template<bool fifth,int lane>
inline void consume(const Byte* p,I8 input,I32* sums) {
    uint8x16_t extra=vdupq_n_u8(0);
    if constexpr(fifth) extra=vreinterpretq_u8_s8(vld1q_s8(p+64));
    #pragma clang loop unroll(full)
    for(int g=0;g<8;g+=2) {
        auto z=vreinterpretq_u8_s8(vld1q_s8(p+g*8));
        auto left=vandq_u8(z,vdupq_n_u8(240)), right=vshlq_n_u8(z,4);
        if constexpr(fifth) {
            auto a=vtstq_u8(extra,vdupq_n_u8(1<<g));
            auto b=vtstq_u8(extra,vdupq_n_u8(1<<(g+1)));
            left=vorrq_u8(left,vandq_u8(a,vdupq_n_u8(8)));
            right=vorrq_u8(right,vandq_u8(b,vdupq_n_u8(8)));
        }
        sums[g]=vdotq_laneq_s32(sums[g],vreinterpretq_s8_u8(left),input,lane);
        sums[g+1]=vdotq_laneq_s32(sums[g+1],vreinterpretq_s8_u8(right),input,lane);
    }
}
template<bool fifth>
inline void four_blocks(const Byte* p,const Byte* in,I32* sums) {
    constexpr int skip=fifth ? 80 : 64;
    auto input=vld1q_s8(in);
    consume<fifth,0>(p,input,sums);
    consume<fifth,1>(p+skip,input,sums);
    consume<fifth,2>(p+2*skip,input,sums);
    consume<fifth,3>(p+3*skip,input,sums);
}
inline void gain_dot(const Byte* w,const Byte* x,const int32_t* b,int32_t* y) {
    for(int row=0;row<H;row+=32) {
        I32 s[8]={};
        for(int k=0;k<First;k+=16) four_blocks<false>(w+k*16,x+k,s);
        for(int k=First;k<Inputs;k+=16) four_blocks<true>(w+First*16+(k-First)*20,x+k,s);
        for(int g=0;g<8;++g) {
            int idx=row+4*g;
            // Each gain was doubled and every product is even.
            vst1q_s32(y+idx,vaddq_s32(vld1q_s32(b+idx),vshrq_n_s32(s[g],1)));
        }
        w+=Tile;
    }
}
