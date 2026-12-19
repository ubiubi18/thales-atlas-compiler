#include "common.hpp"
// Isolate signed-code decoding in an IQ4_XS group, holding the same dot arithmetic.
// The expanded layout costs twice the code bytes. Scale handling is excluded.
template<bool packed> __attribute__((noinline)) int64_t dot(const uint8_t* src,const int8_t* input,int groups){
    int32x4_t sum=vdupq_n_s32(0);auto table=vld1q_s8(iq_values);
    int64_t result=0;
    for(int k=0;k<groups;k++){
        auto v=input+32*(k%32);
        if constexpr(packed)sum=vaddq_s32(sum,iq_group(src+k*16,v,table));
        else{
            auto p=(const int8_t*)src+k*32;
            auto a=vld1q_s8(p),b=vld1q_s8(p+16),u=vld1q_s8(v),w=vld1q_s8(v+16);
            auto lo=vmull_s8(vget_low_s8(a),vget_low_s8(u));
            auto hi=vmull_high_s8(a,u);
            lo=vmlal_s8(lo,vget_low_s8(b),vget_low_s8(w));hi=vmlal_high_s8(hi,b,w);
            sum=vaddq_s32(sum,vpadalq_s16(vpaddlq_s16(lo),hi));
        }
        if((k&1023)==1023){result+=vaddlvq_s32(sum);sum=vdupq_n_s32(0);}
    }
    return result+vaddlvq_s32(sum);
}
int main()try{
    Sample s;Model q("compact.gguf",collect,&s);
    auto v=quant(get_sample(q,s,"We watched the moon rise above the lake.").gate);
    vector<int8_t> in;
    for(int i=0;i<4;i++)in.insert(in.end(),v.begin()+i*292+4,v.begin()+i*292+260);
    Matrix m(q,"gate");vector<uint8_t> codes,bigger;
    for(int r=0;r<m.rows;r++)for(int k=0;k<m.width/256;k++){
        auto p=m.w+r*m.stride+136*k+8;codes.insert(codes.end(),p,p+128);
        for(int j=0;j<128;j+=16)for(int shift:{0,4})for(int a=0;a<16;a++)
            bigger.push_back(uint8_t(iq_values[(p[j+a]>>shift)&15]));
    }
    cout<<"groups,round,packed,ms_per_million_groups,checksum\n"<<setprecision(10);
    for(int groups:{256,98304}){
        auto expected=dot<false>(bigger.data(),in.data(),groups);
        int n=(1<<20)/groups;
        for(int r=-1;r<9;r++)for(int i=0;i<2;i++){
            bool packed=(i+r+1)%2;auto fn=packed?dot<true>:dot<false>;
            auto src=packed?codes.data():bigger.data();
            auto begin=Clock::now();int64_t acc=0;
            for(int j=0;j<n;j++){barrier_memory();acc+=fn(src,in.data(),groups);}
            auto dt=ms(begin);
            check(acc==n*expected,"decoded dot mismatch");
            if(r>=0)cout<<groups<<','<<r<<','<<packed<<','<<dt*1e6/(n*groups)<<','<<expected<<endl;
        }
    }
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
