#pragma once
#include "table.hpp"
using Buf=vector<uint8_t>;
inline void ensure(bool ok,const char* msg){if(!ok)throw runtime_error(msg);}
template<class T> void add(Buf& dst,const T& a){
    auto p=(const uint8_t*)&a;dst.insert(dst.end(),p,p+sizeof(T));
}
struct Reader {
    const uint8_t* p;
    size_t left;
    template<class T> T get(){
        ensure(left>=sizeof(T),"truncated codebook");
        T v;memcpy(&v,p,sizeof(T));p+=sizeof(T);left-=sizeof(T);return v;
    }
};
// A byte-rANS stream with a 12-bit cumulative frequency table.
// Mode 1 indexes two high nibbles. Mode 2 is a direct byte entropy control.
struct Frequency {
    array<uint16_t,256> count{},base{};
    static constexpr unsigned L=1u<<23;
    void finish(){
        unsigned total=0;
        for(int i=0;i<256;i++){base[i]=total;total+=count[i];}
        ensure(total==4096,"invalid frequency sum");
    }
    void fit(const Buf& x){
        array<uint64_t,256> histogram{};
        for(auto c:x)++histogram[c];
        uint64_t sum=0;
        for(int i=0;i<256;i++){
            uint64_t prev=sum;sum+=histogram[i];
            count[i]=1+sum*3840/x.size()-prev*3840/x.size();
        }
        finish();
    }
    Buf encode(const Buf& x)const{
        Buf b;b.reserve(x.size()+520);
        uint32_t v=L;
        for(auto it=x.rbegin();it!=x.rend();++it){
            unsigned sym=*it,f=count[sym];
            while(v>=((L>>12)<<8)*f){b.push_back(v&255);v>>=8;}
            v=((v/f)<<12)+(v%f)+base[sym];
        }
        reverse(b.begin(),b.end());
        add(b,v);add(b,count);
        return b;
    }
    static Buf decode(Reader& s,size_t size){
        ensure(s.left>=516,"missing entropy table");
        Reader tail{s.p+s.left-516,516};s.left-=516;
        uint32_t v=tail.get<uint32_t>();Frequency f;
        f.count=tail.get<array<uint16_t,256>>();f.finish();
        array<uint8_t,4096> symbol;
        for(unsigned j=0;j<256;j++)fill_n(symbol.data()+f.base[j],f.count[j],j);
        Buf dst(size);
        for(auto& c:dst){
            unsigned rest=v&4095;c=symbol[rest];
            v=f.count[c]*(v>>12)+rest-f.base[c];
            while(v<L)v=(v<<8)|s.get<uint8_t>();
        }
        ensure(v==L && s.left==0,"invalid final state");return dst;
    }
};
inline Buf join_planes(const Buf& low,const Buf& high){
    ensure(low.size()==high.size(),"plane length mismatch");
    Buf out(low.size()*2);
    for(size_t i=0;i<high.size();i++){
        out[i*2]=(low[i]&15)|(high[i]<<4);
        out[i*2+1]=(low[i]>>4)|(high[i]&240);
    }
    return out;
}
inline pair<Buf,Buf> split_planes(const Buf& data){
    ensure(data.size()%32==0,"unaligned vocabulary");
    Buf lo(data.size()/2),hi(lo.size());
    for(size_t i=0;i<lo.size();i++){
        uint8_t a=data[2*i],b=data[2*i+1];
        lo[i]=(a&15)|(b<<4);hi[i]=(a>>4)|(b&240);
    }
    return {std::move(lo),std::move(hi)};
}
// First pass. One presence bit per four-weight block, one-byte rank or two raw bytes.
inline Buf hot_pack(const Buf& lo,const Buf& hi){
    vector<uint32_t> freq(65536);
    auto key=[&](size_t i){return unsigned(hi[2*i])+(hi[2*i+1]<<8);};
    for(size_t i=0;i<hi.size()/2;i++)freq[key(i)]++;
    vector<uint16_t> keys(65536);iota(keys.begin(),keys.end(),0);
    partial_sort(keys.begin(),keys.begin()+256,keys.end(),[&](int a,int b){
        return freq[a]!=freq[b]?freq[a]>freq[b]:a<b;
    });
    vector<int> index(65536,-1);Buf dst;
    for(int i=0;i<256;i++){index[keys[i]]=i;add(dst,keys[i]);}
    dst.insert(dst.end(),lo.begin(),lo.end());
    for(size_t i=0;i<hi.size()/2;i+=8){
        size_t pos=dst.size();dst.push_back(0);
        for(int j=0;j<8;j++){
            unsigned k=key(i+j);int ix=index[k];
            if(ix>=0){dst[pos]|=1<<j;dst.push_back(ix);}
            else add(dst,uint16_t(k));
        }
    }
    return dst;
}
inline Buf unpack_codes(Reader& s,size_t size,unsigned codec){
    if(codec==0){ensure(s.left==size,"bad raw size");return Buf(s.p,s.p+size);}
    if(codec==2)return Frequency::decode(s,size);
    array<uint16_t,256> table{};
    if(codec==3)table=s.get<array<uint16_t,256>>();
    ensure(s.left>=size/2 && size%32==0,"bad low plane");
    Buf lo(s.p,s.p+size/2);s.left-=lo.size();s.p+=lo.size();
    if(codec==1)return join_planes(lo,Frequency::decode(s,size/2));
    ensure(codec==3,"unknown codec");
    Buf hi(size/2);
    for(size_t i=0;i<size/4;i+=8){
        auto mask=s.get<uint8_t>();
        for(int j=0;j<8;j++){
            uint16_t k=(mask>>j)&1?table[s.get<uint8_t>()]:s.get<uint16_t>();
            hi[2*(i+j)]=k&255;hi[2*(i+j)+1]=k>>8;
        }
    }
    ensure(s.left==0,"trailing hot patterns");return join_planes(lo,hi);
}
struct Dictionary {
    int rows,width;
    vector<float> scales;
    vector<unsigned> rowId,codeId;
    Buf codes;
    unsigned row(unsigned i)const{return rowId.empty()?i:rowId[i];}
    unsigned code(unsigned i)const{return codeId.empty()?i:codeId[i];}
    size_t index_bytes()const{
        return rowId.size()*(scales.size()<=65536?2:4)+codeId.size()*(codes.size()/width<=65536?2:4);
    }
    size_t header_size()const{return 32+index_bytes()+4*scales.size();}
    size_t bytes()const{return header_size()+codes.size();}
    void verify(const Table& a)const{
        for(int i=0;i<a.rows;i++){
            unsigned j=row(i);
            ensure(!memcmp(&a.scale[i],&scales[j],4),"scale mismatch");
            ensure(!memcmp(a.row(i),codes.data()+size_t(code(j))*width,width),"code mismatch");
        }
    }
    Buf header(unsigned codec)const{
        array<uint32_t,8> h={0x31444854u,unsigned(rows),unsigned(width),unsigned(scales.size()),unsigned(codes.size()/width),codec,0,0};
        Buf out;out.reserve(header_size());add(out,h);
        for(float s:scales)add(out,s);
        auto put=[&](const vector<unsigned>& ids,size_t n){for(auto x:ids)if(n<=65536)add(out,uint16_t(x));else add(out,x);};
        put(rowId,scales.size());put(codeId,codes.size()/width);
        ensure(out.size()==header_size(),"bad dictionary header");return out;
    }
    void read(const Buf& data,int expectedRows,int expectedWidth){
        Reader s{data.data(),data.size()};auto h=s.get<array<uint32_t,8>>();
        ensure(h[0]==0x31444854u && h[1]==unsigned(expectedRows) && h[2]==unsigned(expectedWidth),"wrong shape");
        rows=expectedRows;width=expectedWidth;
        ensure(h[4]>0 && h[4]<=h[3] && h[3]<=h[1],"bad cardinality");
        scales.resize(h[3]);for(float& v:scales)v=s.get<float>();
        auto get=[&](vector<unsigned>& ids,unsigned count,unsigned limit){
            ids.resize(count==limit?0:count);
            for(auto& x:ids){x=limit<=65536?s.get<uint16_t>():s.get<uint32_t>();ensure(x<limit,"bad index");}
        };
        get(rowId,h[1],h[3]);get(codeId,h[3],h[4]);
        codes=unpack_codes(s,size_t(h[4])*width,h[5]);
    }
};
