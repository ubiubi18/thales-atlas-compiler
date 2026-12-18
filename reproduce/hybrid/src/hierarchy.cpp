#include "codec.hpp"
#include <zlib.h>
#include "dedup.hpp"
int main(int argc,char** argv)try{
    if(argc!=7)return 1;
    Table a(argv[2],stol(argv[3]),stoi(argv[4]),stoi(argv[5]),argv[6]);
    string name=argv[1];
    auto d=deduplicate(a);
    const auto dense=a.q.size()+a.rows*4;
    const auto exact=d.scales.size()*(a.width+4)+(d.scales.size()<=65536?2:4)*a.rows;
    const auto n=d.scales.size(),u=d.codes.size()/a.width;
    auto factored=d.bytes();
    if(dense+32<d.bytes()){
        d.scales=a.scale;d.codes.assign(a.q.begin(),a.q.end());d.rowId.clear();d.codeId.clear();
    }
    auto [lo,hi]=split_planes(d.codes);
    Buf first=hot_pack(lo,hi);auto size1=d.header_size()+first.size();
    {
        Reader r{first.data(),first.size()};
        ensure(unpack_codes(r,d.codes.size(),3)==d.codes,"first pass roundtrip failed");
    }
    ofstream evidence("results/codec_"+name+".csv");
    evidence<<"mode,table_bytes\nraw,"<<d.bytes()<<"\nhot,"<<size1<<"\n";
    Buf best;int mode=0;
    for(int k:{1,2}){
        auto& payload=k==1?hi:d.codes;Frequency f;f.fit(payload);
        Buf z=f.encode(payload);
        if(k==1)z.insert(z.begin(),lo.begin(),lo.end());
        Reader s{z.data(),z.size()};
        ensure(unpack_codes(s,d.codes.size(),k)==d.codes,"entropy roundtrip failed");
        evidence<<(k==1?"planes":"byte")<<','<<d.header_size()+z.size()<<'\n';
        if(z.size()<(best.empty()?d.codes.size():best.size())){mode=k;best=std::move(z);}
    }
    if(first.size()<(best.empty()?d.codes.size():best.size())){mode=3;best=std::move(first);}
    if(!mode)best=d.codes;
    if(name=="stories15M"){
        auto write=[&](string file,const Buf& bytes){ofstream f(file,ios::binary);f.write((const char*)bytes.data(),bytes.size());ensure(f.good(),"save failed");};
        auto head=d.header(mode);write("cache/head.bin",head);write("cache/body.bin",best);
    }
    first.clear();first.shrink_to_fit();
    auto encoded=d.header(mode);
    encoded.insert(encoded.end(),best.begin(),best.end());
    best.clear();best.shrink_to_fit();
    auto t=chrono::steady_clock::now();
    Dictionary loaded;loaded.read(encoded,a.rows,a.width);
    double ms=chrono::duration<double,milli>(chrono::steady_clock::now()-t).count();
    loaded.verify(a);
    auto maxsize=compressBound(d.codes.size());
    Buf z(maxsize);
    ensure(compress2(z.data(),&maxsize,d.codes.data(),d.codes.size(),6)==Z_OK,"zlib failure");
    evidence<<"zlib6,"<<d.header_size()+maxsize<<'\n';
    cout<<setprecision(9)<<name<<','<<a.rows<<','<<a.width<<','<<dense<<','<<n<<','<<u<<','<<exact<<','<<factored<<','<<size1<<','<<encoded.size()<<','<<100*(1.-double(encoded.size())/dense)<<','<<ms<<','<<array<const char*,4>{"raw","planes","byte","hot"}[mode]<<endl;
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
