#pragma once
#include "codec.hpp"
#include <zlib.h>
inline Buf deflate6(const Buf& x){
    uLongf n=compressBound(x.size());
    Buf z(n);ensure(compress2(z.data(),&n,x.data(),x.size(),6)==Z_OK,"zlib failure");
    z.resize(n);return z;
}
inline Buf inflate6(const uint8_t* src,size_t size,size_t expected){
    Buf raw(expected);uLongf n=expected;
    ensure(uncompress(raw.data(),&n,src,size)==Z_OK&&n==expected,"bad deflate stream");
    return raw;
}
// Byte 0 of each row chooses either a literal or a modular difference
// from the first stored row, and one of 11 amplitude histograms.
inline Buf adaptive_pack(const Buf& codes,int width,bool allowBase){
    vector<Buf> buckets(11);
    Buf tags;
    for(size_t p=0;p<codes.size();p+=width){
        int direct=0,delta=0;
        for(int i=0;i<width;i++){
            direct+=abs(int8_t(codes[p+i]));
            delta+=abs(int8_t(codes[p+i]-codes[i]));
        }
        bool use=p && allowBase && delta<direct;
        int sum=use?delta:direct;
        int bucket=0;
        for(int cut:{1,2,4,8,12,16,20,24,28,36})bucket+=sum>=cut*width;
        tags.push_back(bucket+(use?128:0));
        auto& dst=buckets[bucket];
        for(int i=0;i<width;i++)dst.push_back(codes[p+i]-(use?codes[i]:0));
    }
    for(auto& values:buckets){
        if(values.empty()){add(tags,uint32_t(0));continue;}
        Frequency f;f.fit(values);
        Buf z=f.encode(values);add(tags,uint32_t(z.size()));tags.insert(tags.end(),z.begin(),z.end());
    }
    return tags;
}
inline Buf adaptive_read(Reader& s,int width,unsigned n){
    vector<Buf> buckets(11);vector<unsigned> offsets(11);
    Buf tags(n);for(auto& t:tags){t=s.get<uint8_t>();ensure((t&127)<11,"bad bucket");offsets[t&127]+=width;}
    ensure(!(tags.front()&128),"invalid anchor");
    for(int k=0;k<11;k++){
        unsigned len=s.get<uint32_t>();ensure(len<=s.left&&bool(len)==bool(offsets[k]),"invalid entropy block");
        if(len){Reader r{s.p,len};buckets[k]=Frequency::decode(r,offsets[k]);s.p+=len;s.left-=len;}
        offsets[k]=0;
    }
    ensure(!s.left,"trailing data");
    Buf out(size_t(width)*n);size_t pos=0;
    for(uint8_t tag:tags){
        auto k=tag&127;auto* p=buckets[k].data()+offsets[k];
        if(tag&128)for(int j=0;j<width;j++)out[pos+j]=p[j]+out[j];
        else memcpy(out.data()+pos,p,width);
        offsets[k]+=width;pos+=width;
    }
    return out;
}
inline Dictionary read_packed(const Buf& data,int rows,int width) {
    Reader reader{data.data(),data.size()};
    auto h=reader.get<array<uint32_t,8>>();
    ensure(h[0]==0x32444854u && h[1]==unsigned(rows) && h[2]==unsigned(width),"bad codebook");
    ensure(h[3]==4||h[3]==5,"unsupported type");
    ensure(h[4]<=reader.left&&h[5]<=32u+12u*rows,"invalid table");
    Buf decoded=inflate6(reader.p,h[4],h[5]);
    reader.p+=h[4];reader.left-=h[4];
    ensure(h[6]&&h[6]<=h[1],"bad row count");
    auto codes=h[3]==4?adaptive_read(reader,width,h[6]):inflate6(reader.p,reader.left,size_t(h[6])*width);
    decoded.insert(decoded.end(),codes.begin(),codes.end());
    Dictionary d;d.read(decoded,rows,width);
    return d;
}
