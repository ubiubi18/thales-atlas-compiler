// Standalone loaders for the original AS01 Q3 model and three AS02 encodings.
#pragma once
#include "as2_kernels.hpp"

namespace as2 {
constexpr size_t file_size=67996,common_bytes=20800*sizeof(float);
constexpr const char* names[]={"q3","atlas3","plain4","atlas4"};
enum Path { planes, lookup32, dynamic8 };
constexpr const char* paths[]={"planes","lookup","a8"};

inline vector<float> halves(istream& f,int n) {
    auto raw=read<uint16_t>(f,n);
    vector<float> out;
    out.reserve(n);
    for(auto h:raw) out.push_back(f16(h));
    return out;
}

inline vector<float> rows(istream& f,int count,int bits) {
    auto gains=halves(f,count);
    auto packed=read<uint8_t>(f,count*64*bits/8);
    vector<float> out(count*64);
    uint32_t buffer=0;
    int left=0,j=0;
    for(int i=0;i<count*64;i++) {
        while(left<bits) {
            buffer|=uint32_t(packed[j++])<<left;
            left+=8;
        }
        int id=buffer&((1u<<bits)-1);
        check(id<(1<<bits)-1 && gains[i/64]>0 && isfinite(gains[i/64]),"invalid row");
        out[i]=(id-((1<<(bits-1))-1))*gains[i/64];
        buffer>>=bits;
        left-=bits;
    }
    return out;
}

struct Model {
    vector<Map> maps;
    size_t bytes=common_bytes;
    double repack=0;
    Net net;

    explicit Model(const string& base,int tag):net(load(base,tag)){}

    Net load(const string& base,int tag) {
        check(tag>=0 && tag<=3,"unknown model");
        ifstream f(base+(tag ? ".as02" : ".as01"),ios::binary);
        auto h=read<uint32_t>(f,7);
        uint32_t magic=tag ? 0x32305341u : 0x31305341u;
        check(h==vector<uint32_t>({magic,64,128,4,64,uint32_t(tag ? tag-1 : 2),2}),"unexpected header");
        int bits=tag<2 ? 3 : 4;
        auto tok=bits==3 ? halves(f,256*64) : rows(f,256,12);
        auto pos=bits==3 ? halves(f,64*64) : rows(f,64,13);
        array<vector<float>,5> g;
        for(auto& gain:g) gain=tag==2 ? read<float>(f,64) : halves(f,64);
        maps.reserve(8);
        for(int layer=0;layer<2;layer++) {
            vector<float> t;
            vector<uint16_t> scales;
            if(tag==3) t=halves(f,160);
            if(tag) scales=read<uint16_t>(f,bits==3 ? 448 : 512);
            if(tag==1) {
                uint8_t aux[56]={};
                for(int i=0;i<448;i++) {
                    aux[i/8]|=(scales[i]>>15)<<(i%8);
                    scales[i]&=0x7fff;
                }
                for(int j=0;j<160;j++) {
                    int id=((aux[j/4]>>(2*(j%4)))&3)+4*(j>=64);
                    t.push_back(f16(uint16_t(aux[40+2*id]) | uint16_t(aux[41+2*id]<<8)));
                }
            }
            int pos_id=0,offset=0;
            for(auto shape:array<pair<int,int>,4>{{{192,64},{64,64},{128,64},{64,128}}}) {
                int m=shape.first,n=shape.second;
                int count=bits==3 ? m : m*n/64;
                Map q{m,n,bits==3 ? 2 : 1,{},{},{},{}};
                if(!t.empty()) {
                    q.c.reserve(n/2);
                    q.s.reserve(n/2);
                    for(int i=0;i<n/2;i++) {
                        check(isfinite(t[pos_id]),"invalid slope");
                        q.angle(t[pos_id++]);
                    }
                }
                if(tag) q.scale.assign(scales.begin()+offset,scales.begin()+offset+count);
                else q.scale=read<uint16_t>(f,m);
                for(auto v:q.scale) check(f16(v)>0 && isfinite(f16(v)),"invalid scale");
                offset+=count;
                q.codes=read<uint8_t>(f,m*n*bits/8);
                bytes+=q.bytes();
                maps.push_back(std::move(q));
            }
            check((!tag || offset==int(scales.size())) && pos_id==int(t.size()),"incomplete maps");
        }
        check(f.tellg()==streampos(file_size) && f.peek()==EOF,"model byte count");
        auto begin=Clock::now();
        for(auto& q:maps) q.reorder();
        repack=chrono::duration<double,milli>(Clock::now()-begin).count();
        return Net(std::move(tok),std::move(pos),std::move(g));
    }

    void linear(int index,const float* x,float* y,Path path) const {
        const auto& q=maps[index];
        if(path==planes) as_cpu::planes(q,x,y);
        else if(q.kind==2) {
            if(path==lookup32) lookup<3>(q,x,y);
            else integer<3>(q,x,y);
        } else {
            if(path==lookup32) lookup<4>(q,x,y);
            else integer<4>(q,x,y);
        }
    }

    void forward(int token,int t,float* logits,Path path) {
        net.forward_with(token,t,logits,[&](int i,const float* x,float* y){linear(i,x,y,path);});
    }
};
} // namespace as2
