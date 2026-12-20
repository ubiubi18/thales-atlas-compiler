// Cortex-A72 schedule screen and selected kernels. IQ4_XS pair8 combines
// pairs of requests in 32-bit lanes. Q5_K chain4 widens after eight products.
// For 4-7 remaining requests the IQ4_XS body falls back to stream4.
#pragma once
#include "au2_quant.hpp"
namespace a72 {
using namespace au2;

// A 32-value Q5_K dot starts with four products per 16-bit lane. After
// combining adjacent lanes the bound is 8 * 31 * 128 = 31,744.
template<bool chain> inline int16x8_t short_dot(int8x16_t a,int8x16_t c,const int8_t* src) {
    auto lo=vld1q_s8(src), hi=vld1q_s8(src+16);
    auto p=vmull_s8(vget_low_s8(a),vget_low_s8(lo));
    if constexpr(chain) {
        p=vmlal_high_s8(p,a,lo);
        p=vmlal_s8(p,vget_low_s8(c),vget_low_s8(hi));
        return vmlal_high_s8(p,c,hi);
    }
    auto q=vmull_high_s8(a,lo);
    p=vmlal_s8(p,vget_low_s8(c),vget_low_s8(hi));
    q=vmlal_high_s8(q,c,hi);
    return vaddq_s16(p,q);
}

// Folds 0-2 retain four, two or one accumulator lanes per request.
// Folds 3-5 are Q5_K variants that delay widening to 32 bits.
template<bool head,int fold,int B> inline void pack(int8x16_t a,int8x16_t c,const int8_t* p,
                                                     int stride,int sc,int32x4_t* z) {
    for(int i=0;i<B;i+=4) {
        if constexpr(head && fold>=3) {
            auto t0=short_dot<fold!=3>(a,c,p+i*stride),t1=short_dot<fold!=3>(a,c,p+(i+1)*stride);
            auto t2=short_dot<fold!=3>(a,c,p+(i+2)*stride),t3=short_dot<fold!=3>(a,c,p+(i+3)*stride);
            auto x=vpaddq_s16(t0,t1),y=vpaddq_s16(t2,t3);
            if constexpr(fold==5) {
                z[i/4]=vmlaq_n_s32(z[i/4],vpaddq_s32(vpaddlq_s16(x),vpaddlq_s16(y)),sc);
            } else {
                z[i/2]=vmlaq_n_s32(z[i/2],vpaddlq_s16(x),sc);
                z[i/2+1]=vmlaq_n_s32(z[i/2+1],vpaddlq_s16(y),sc);
            }
        } else {
            auto v0=dot<head>(a,c,p+i*stride),v1=dot<head>(a,c,p+(i+1)*stride);
            auto v2=dot<head>(a,c,p+(i+2)*stride),v3=dot<head>(a,c,p+(i+3)*stride);
            if constexpr(fold==2) {
                z[i/4]=vmlaq_n_s32(z[i/4],four_sums(v0,v1,v2,v3),sc);
            } else if constexpr(fold==1) {
                z[i/2]=vmlaq_n_s32(z[i/2],vpaddq_s32(v0,v1),sc);
                z[i/2+1]=vmlaq_n_s32(z[i/2+1],vpaddq_s32(v2,v3),sc);
            } else {
                z[i]=vmlaq_n_s32(z[i],v0,sc); z[i+1]=vmlaq_n_s32(z[i+1],v1,sc);
                z[i+2]=vmlaq_n_s32(z[i+2],v2,sc); z[i+3]=vmlaq_n_s32(z[i+3],v3,sc);
            }
        }
    }
}

template<bool head,int fold,int B,int J> inline void add(const uint8_t* w,const int8_t* x,int stride,
                                                          int16x8_t scales,int32x4_t* z) {
    auto a=au::unpack<J>(w+48,vld1q_u8(w+16));
    auto c=au::unpack<J>(w+64,vld1q_u8(w+32));
    pack<head,fold,B>(a,c,x+J*32,stride,vgetq_lane_s16(scales,J),z);
}

template<bool head,int fold,int B,int Nr=1>
void block(const void* weights,const void* input,void* output,int n,int rows,
           int first,int end,int from,int until) {
    static_assert(B==4 || B==8);
    constexpr int lanes=(fold==2 || fold==5) ? 1 : fold==0 ? 4 : 2;
    constexpr int size=head ? 176 : 136;
    int blocks=n/256, stride=blocks*292;
    auto x=static_cast<const uint8_t*>(input);
    auto y=static_cast<float*>(output);
    auto w0=static_cast<const uint8_t*>(weights);
    int t=from;
    for(;t+B<=until;t+=B) {
        Activations<B,direct,head> active(x+t*stride,blocks);
        int row=first;
        for(;row+Nr<=end;row+=Nr) {
            float32x4_t total[Nr][B/4]={};
            for(int k=0;k<blocks;k++) {
                auto src=(const int8_t*)x+t*stride+292*k+4;
                auto base=w0+(row*blocks+k)*size;
                int32x4_t z[Nr][lanes*B/4]={};
                int16x8_t mins{};
                if constexpr(head) {
                    static_assert(Nr==1);
                    au::Factors f(base+4);
                    mins=f.mins;
                    add<head,fold,B,0>(base,src,stride,f.scales,z[0]);
                    add<head,fold,B,1>(base,src,stride,f.scales,z[0]);
                    add<head,fold,B,2>(base,src,stride,f.scales,z[0]);
                    add<head,fold,B,3>(base,src,stride,f.scales,z[0]);
                    add<head,fold,B,4>(base,src,stride,f.scales,z[0]);
                    add<head,fold,B,5>(base,src,stride,f.scales,z[0]);
                    add<head,fold,B,6>(base,src,stride,f.scales,z[0]);
                    add<head,fold,B,7>(base,src,stride,f.scales,z[0]);
                } else {
                    for(int j=0;j<8;j++) {
                        for(int r=0;r<Nr;r++) {
                            auto w=base+r*blocks*size;
                            auto v=vld1q_u8(w+8+16*j);
                            auto table=vld1q_s8(iq_values);
                            auto a=vqtbl1q_s8(table,vandq_u8(v,vdupq_n_u8(15)));
                            auto c=vqtbl1q_s8(table,vshrq_n_u8(v,4));
                            pack<false,fold,B>(a,c,src+j*32,stride,multiplier(w,j),z[r]);
                        }
                    }
                }
                for(int r=0;r<Nr;r++) {
                    auto w=base+r*blocks*size;
                    for(int i=0;i<B/4;i++) {
                        int32x4_t p;
                        if constexpr(lanes==1) p=z[r][i];
                        if constexpr(lanes==2) p=vpaddq_s32(z[r][2*i],z[r][2*i+1]);
                        if constexpr(lanes==4) p=four_sums(z[r][i*4],z[r][i*4+1],z[r][i*4+2],z[r][i*4+3]);
                        auto result=vcvtq_f32_s32(p);
                        auto d=vmulq_n_f32(active.gain[k][i],fp16(w));
                        auto& sum=total[r][i];
                        if constexpr(head) {
                            auto s=active.sums[k]+i*4;
                            auto bias=four_sums(base_term(s[0],mins),base_term(s[1],mins),
                                                base_term(s[2],mins),base_term(s[3],mins));
                            auto dm=vmulq_n_f32(active.gain[k][i],fp16(w+2));
                            auto correction=vmulq_f32(dm,vcvtq_f32_s32(bias));
                            sum=vaddq_f32(sum,vfmaq_f32(vnegq_f32(correction),d,result));
                        } else sum=vfmaq_f32(sum,d,result);
                    }
                }
            }
            for(int r=0;r<Nr;r++) for(int b=0;b<B;b++)
                y[(t+b)*rows+row+r]=total[r][b/4][b%4];
        }
        if(row<end) stream<direct,head>(weights,input,output,n,rows,row,end,t,t+B);
    }
    if(t<until) stream<direct,head>(weights,input,output,n,rows,first,end,t,until);
}

template<bool head> vector<pair<string,Chunk>> candidates2(int b) {
    vector<pair<string,Chunk>> methods={{"stream4",stream<direct,head>},
             {"pair",block<head,1,4>},{"four",block<head,2,4>}};
    if constexpr(head) {
        methods.emplace_back("fold",block<true,3,4>);
        methods.emplace_back("chain",block<true,4,4>);
        methods.emplace_back("chain4",block<true,5,4>);
        if(b==8) methods.emplace_back("chain8",block<true,4,8>);
    } else {
        methods.emplace_back("twoRows",block<false,0,4,2>);
        methods.emplace_back("twoPairs",block<false,1,4,2>);
        if(b==8) methods.emplace_back("eight",block<false,0,8>);
    }
    if(b==8) methods.emplace_back("pair8",block<head,1,8>);
    return methods;
}
} // namespace a72
