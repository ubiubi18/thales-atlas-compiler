#pragma once
#include "model.hpp"
#include "refine.hpp"

// Factor the tied vocabulary into token -> scaled row -> integer code.
// Keep the original token order for exact greedy tie breaking.
struct PackedVocab {
    vector<float> scales;
    vector<int8_t> codes;
    vector<uint16_t> ids,codeId,first;
    void read(istream& file,const Header& h){
        require(h[5]>0 && h[5]<VocabSize && h[6]==0x32444854u,"missing packed vocabulary");
        Buf packed(h[5]);
        read_exact(file,packed.data(),packed.size());
        auto table=read_packed(packed,V,D);
        require(table.scales.size()==R && table.rowId.size()==V,"wrong row count");
        scales=std::move(table.scales);
        ids.assign(table.rowId.begin(),table.rowId.end());
        codes.assign(table.codes.begin(),table.codes.end());
        for(int i=0;i<R;i++)codeId.push_back(table.code(i));
        for(int i=0;i<V;i++){
            require(ids[i]<=first.size(),"unordered dictionary");
            if(ids[i]==first.size())first.push_back(i);
        }
        require(first.size()==R,"unreachable entry");
    }
    void input(int token,Row& x)const{
        int i=ids[token],k=codeId[i]*D;
        for(int j=0;j<D;j++)x[j]=scales[i]*codes[k+j];
    }
    void score(const Row& x,array<float,R>& temp)const{
        array<int8_t,D> a;
        float peak=0;
        for(float v:x)peak=max(peak,abs(v));
        float s=max(peak/127,1e-12f);
        for(int j=0;j<D;j++)a[j]=int8_t(roundf(x[j]/s));
        array<int32_t,R> dots;
        const int n=codes.size()/D;
        for(int i=0;i<n;i++){
            int32x4_t sum=vdupq_n_s32(0);
            #pragma clang loop unroll(full)
            for(int j=0;j<D;j+=16)sum=vdotq_s32(sum,vld1q_s8(a.data()+j),vld1q_s8(codes.data()+i*D+j));
            dots[i]=vaddvq_s32(sum);
        }
        for(int i=0;i<R;i++)temp[i]=dots[codeId[i]]*(scales[i]*s);
    }
    void output(const Row& x,Scores& z)const{
        array<float,R> temp;
        score(x,temp);
        for(int i=0;i<V;i++)z[i]=temp[ids[i]];
    }
    int greedy(const Row& x)const{
        array<float,R> temp;
        score(x,temp);
        return first[first_max(temp)];
    }
};
using Compact=Network<PackedVocab>;
