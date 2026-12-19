#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <zlib.h>

namespace pte {
using namespace std;
using Bytes=vector<uint8_t>;
using Pair=pair<unsigned,unsigned>;
using Swaps=vector<Pair>;
using Clock=chrono::steady_clock;
constexpr unsigned Rows=12288, Pages=16*Rows, Stride=Rows/16, Groups=16*Stride;
constexpr unsigned PageSize=4096, Backing=Pages*PageSize, Empty=120;
inline void check(bool valid,const string& msg){if(!valid)throw runtime_error(msg);}
inline Bytes readfile(const string& path) {
    ifstream f(path,ios::binary|ios::ate);
    auto n=f.tellg();
    check(n>0 && n<=4*1024*1024,"bad input "+path);
    Bytes b(static_cast<size_t>(n));
    f.seekg(0);
    check(bool(f.read((char*)b.data(),n)),"short read");
    return b;
}
inline void save(const string& path,const Bytes& b){
    ofstream f(path,ios::binary);
    f.write((const char*)b.data(),b.size());f.close();
    check(bool(f),"write failure");
}
inline uint32_t get(const Bytes& b,size_t p){
    check(p+4<=b.size(),"truncated word");
    uint32_t a;memcpy(&a,b.data()+p,4);return a;
}
inline void put(Bytes& b,uint32_t value){
    auto p=b.size();b.resize(p+4);memcpy(b.data()+p,&value,4);
}
inline uint32_t crc(const Bytes& b,unsigned from=0){return crc32(0,b.data()+from,b.size()-from);}
inline void validate(const Swaps& swaps) {
    vector<bool> seen(Pages);
    for(auto [a,b]:swaps){
        check(a<Pages && b<Pages && a!=b && a/(2*Rows)==b/(2*Rows) && a%2==b%2,"bad endpoints");
        check(!seen[a] && !seen[b],"overlap");
        seen[a]=seen[b]=true;
    }
}
inline Swaps load_pte(const string& path){
    auto b=readfile(path);
    check(b.size()>=32 && !memcmp(b.data(),"PTEADPT1",8) && get(b,8)==1 && get(b,12)==1
          && get(b,16)==PageSize && get(b,24)==4096 && get(b,28)==Rows && get(b,20)>0
          && b.size()==32+8ull*get(b,20),"unsupported PTE profile");
    Swaps pairs;
    for(size_t p=32;p<b.size();p+=8)pairs.push_back({get(b,p),get(b,p+4)});
    validate(pairs);return pairs;
}
inline Bytes canonical(Swaps pairs){
    for(auto& p:pairs)if(p.first>p.second)swap(p.first,p.second);
    sort(pairs.begin(),pairs.end());
    Bytes b{'P','T','E','A','D','P','T','1'};
    for(unsigned x:{1u,1u,PageSize,unsigned(pairs.size()),4096u,Rows})put(b,x);
    for(auto [a,c]:pairs){put(b,a);put(b,c);}
    return b;
}
struct Ranks {
    vector<uint16_t> rows;
    uint32_t digest;
    explicit Ranks(const string& path):rows(Pages) {
        Bytes b=readfile(path);check(b.size()==2*Pages,"wrong ranks");
        memcpy(rows.data(),b.data(),b.size());digest=crc(b);
        for(unsigned c=0;c<16;c++){
            vector<bool> seen(Rows);
            for(unsigned r=0;r<Rows;r++){
                auto v=rows[c*Rows+r];check(v<Rows && !seen[v],"invalid ranks");seen[v]=true;
            }
        }
    }
};
// Binary arithmetic coding. A uniform symbol uses the same range update
// as an adaptive binary decision. The model resets for every file.
struct Range {
    static constexpr uint32_t half=1u<<31, quarter=half>>1;
    uint32_t low=0,high=~0u,code=0;
    bool decoding;
    Bytes data;
    unsigned pos=0,pending=0;
    Range():decoding(false){}
    explicit Range(Bytes in):decoding(true),data(std::move(in)){
        for(int i=0;i<32;i++)code=(code<<1)|bit();
    }
    unsigned bit(){
        if(pos>=data.size()*8)return 0;
        unsigned p=pos++;return (data[p/8]>>(p%8))&1;
    }
    void emit(unsigned b){
        if(pos%8==0)data.push_back(0);
        data[pos/8]|=b<<(pos%8);pos++;
    }
    void flush(unsigned b){
        emit(b);while(pending){emit(!b);pending--;}
    }
    unsigned symbol(unsigned value,unsigned total,unsigned split=0){
        uint64_t width=uint64_t(high)-low+1;
        if(decoding){
            unsigned v=((uint64_t(code)-low+1)*total-1)/width;
            value=split?unsigned(v>=split):v;
        }
        unsigned a=split?(value?split:0):value;
        unsigned b=split?(value?total:split):value+1;
        check(a<b && b<=total,"bad range symbol");
        high=low+width*b/total-1;
        low+=width*a/total;
        for(;;){
            if(high<half || low>=half){
                if(!decoding)flush(low>=half);
            }else if(low>=quarter && high<3*quarter){
                if(!decoding)pending++;
                low-=quarter;high-=quarter;code-=quarter;
            }else break;
            low<<=1;high=(high<<1)|1;
            if(decoding)code=(code<<1)|bit();
        }
        return value;
    }
    void finish(){pending++;flush(low>=quarter);}
};
struct Binary {
    unsigned count[2]={1,1};
    bool take(Range& stream,bool v){
        auto x=stream.symbol(v,count[0]+count[1],count[0]);count[x]+=2;return x;
    }
};
inline Pair unpack_index(unsigned x){
    unsigned q=1;while(q*(q+1)/2<=x)q++;
    return {x-q*(q-1)/2,q};
}
inline unsigned index_of(unsigned a,unsigned b){
    if(a>b)swap(a,b);
    return b*(b-1)/2+a;
}
inline unsigned channel(unsigned a){return a/(2*Rows)*2+a%2;}
inline Pair endpoints(unsigned c,unsigned u,unsigned v){
    unsigned base=c/2*2*Rows+c%2;
    return {base+2*u,base+2*v};
}
struct Grouped {
    vector<unsigned char> cell=vector<unsigned char>(Groups,Empty);
    Swaps extra;
};
inline Grouped group(const Swaps& swaps,const Ranks& r) {
    vector<uint16_t> rank(Pages);
    for(unsigned i=0;i<Pages;i++)rank[i/Rows*Rows+r.rows[i]]=i%Rows;
    Grouped g;
    for(auto [a,b]:swaps){
        unsigned c=channel(a);
        unsigned x=rank[c*Rows+(a/2)%Rows],y=rank[c*Rows+(b/2)%Rows];
        unsigned id=c*Stride+x%Stride;
        if(x%Stride!=y%Stride || g.cell[id]!=Empty)g.extra.emplace_back(a,b);
        else g.cell[id]=index_of(x/Stride,y/Stride);
    }
    return g;
}
inline Swaps expand(const Grouped& g,const Ranks& r){
    Swaps out=g.extra;
    for(unsigned k=0;k<Groups;k++)if(g.cell[k]!=Empty){
        auto [p,q]=unpack_index(g.cell[k]);
        unsigned c=k/Stride,base=c*Rows+k%Stride;
        out.push_back(endpoints(c,r.rows[base+p*Stride],r.rows[base+q*Stride]));
    }
    validate(out);return out;
}
// Modes 0 and 1 are independent controls, one file or two streams in one file.
// Mode 2 predicts occupancy and swap equality. Mode 3 also codes shared endpoints.
inline void process(Range& stream,unsigned mode,Grouped& a,Grouped& b){
    Binary same,one;
    for(unsigned c=0;c<16;c++){
        Binary first,second[2];
        for(unsigned i=c*Stride;i<(c+1)*Stride;i++){
            auto& x=a.cell[i];auto& y=b.cell[i];
            bool ax=first.take(stream,x!=Empty);
            if(ax)x=stream.symbol(x,120);
            if(!mode || !second[ax && mode>=2].take(stream,y!=Empty))continue;
            if(!ax || mode<2){y=stream.symbol(y,120);continue;}
            if(same.take(stream,x==y)){y=x;continue;}
            if(mode==2){
                unsigned t=stream.symbol(y-(y>x),119);
                y=t+(t>=x);continue;
            }
            auto [p,q]=unpack_index(x);
            auto [u,v]=unpack_index(stream.decoding?0:y);
            auto other=[&](unsigned z){return z!=p && z!=q;};
            auto shrink=[&](unsigned z){return z-(z>p)-(z>q);};
            auto grow=[&](unsigned z){z+=z>=p;return z+(z>=q);};
            if(one.take(stream,!other(u)||!other(v))){
                unsigned kept=other(u)?v:u,change=other(u)?u:v;
                unsigned n=stream.symbol(kept==q,2);
                unsigned z=stream.symbol(stream.decoding?0:shrink(change),14);
                y=index_of(n?q:p,grow(z));
            }else{
                unsigned rank=stream.symbol(stream.decoding?0:index_of(shrink(u),shrink(v)),91);
                auto [j,k]=unpack_index(rank);
                y=index_of(grow(j),grow(k));
            }
        }
    }
}
inline Bytes encode(unsigned mode,const Swaps& a,const Swaps& b,const Ranks& r){
    check(mode<=3 && a.size()<=65535 && b.size()<=65535 && bool(mode)==!b.empty(),"bad mode");
    auto x=group(a,r),y=group(b,r);
    Range s;process(s,mode,x,y);s.finish();
    Bytes payload;
    for(auto z:{&x,&y})for(auto [i,j]:z->extra)
        put(payload,(channel(i)<<28)|((i/2%Rows)<<14)|(j/2%Rows));
    payload.insert(payload.end(),s.data.begin(),s.data.end());
    Bytes out{'I','J','1',uint8_t(mode)};
    put(out,a.size()+(b.size()<<16));put(out,x.extra.size()+(y.extra.size()<<16));
    put(out,r.digest);put(out,crc(canonical(a)));put(out,crc(canonical(b)));
    put(out,payload.size());put(out,crc(payload));
    out.insert(out.end(),payload.begin(),payload.end());return out;
}
inline pair<Swaps,Swaps> decode(const Bytes& file,const Ranks& r){
    check(file.size()>32 && !memcmp(file.data(),"IJ1",3) && file[3]<=3 && get(file,12)==r.digest,
          "invalid joint file or wrong ranks");
    check(file.size()==32+get(file,24) && get(file,28)==crc(file,32),"payload error");
    Grouped x,y;size_t p=32;
    auto extras=[&](Grouped& g,unsigned n){
        for(unsigned i=0;i<n;i++,p+=4){
            uint32_t word=get(file,p),a=(word>>14)&16383,b=word&16383;
            check(a<Rows && b<Rows,"invalid escape");
            g.extra.push_back(endpoints(word>>28,a,b));
        }
    };
    extras(x,get(file,8)&65535);extras(y,get(file,8)>>16);
    Range s{Bytes(file.begin()+p,file.end())};process(s,file[3],x,y);
    Swaps a=expand(x,r),b=expand(y,r);
    check(a.size()==(get(file,4)&65535) && b.size()==(get(file,4)>>16) &&
          crc(canonical(a))==get(file,16) && crc(canonical(b))==get(file,20),"reconstruction error");
    return {std::move(a),std::move(b)};
}
}
