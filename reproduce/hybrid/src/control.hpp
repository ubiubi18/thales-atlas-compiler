#include "model.hpp"
struct FullVocab {
    vector<float> scales;
    vector<int8_t> codes;
    explicit FullVocab(const char* path):scales(V),codes(V*D) {
        ifstream file(path,ios::binary);
        file.seekg(28);
        for(int i=0;i<V;i++){
            Row row;read_exact(file,row.data(),D);
            float peak=0;for(float x:row)peak=max(peak,abs(x));
            scales[i]=max(peak/127,1e-12f);
            for(int j=0;j<D;j++)codes[i*D+j]=int8_t(roundf(row[j]/scales[i]));
        }
    }
    void input(int token,Row& x)const{
        int i=token;
        for(int j=0;j<D;j++)x[j]=scales[i]*codes[i*D+j];
    }
    void output(const Row& x,Scores& z)const{
        array<int8_t,D> a;
        float peak=0;
        for(float v:x)peak=max(peak,abs(v));
        float s=max(peak/127,1e-12f);
        for(int j=0;j<D;j++)a[j]=int8_t(roundf(x[j]/s));

        for(int i=0;i<V;i++){
            int32x4_t sum=vdupq_n_s32(0);
            #pragma clang loop unroll(full)
            for(int j=0;j<D;j+=16)sum=vdotq_s32(sum,vld1q_s8(a.data()+j),vld1q_s8(codes.data()+i*D+j));
            z[i]=vaddvq_s32(sum)*(scales[i]*s);
        }
    }
};
