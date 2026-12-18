#include "refine.hpp"
#include "dedup.hpp"
int main(int argc,char** argv)try{
    if(argc!=7)return 1;
    Table a(argv[2],stol(argv[3]),stoi(argv[4]),stoi(argv[5]),argv[6]);
    auto d=deduplicate(a);
    size_t dense=a.q.size()+a.rows*4;
    if(dense+32<d.bytes()){d.scales=a.scale;d.codes.assign(a.q.begin(),a.q.end());d.rowId.clear();d.codeId.clear();}
    auto rawHead=d.header(0),head=deflate6(rawHead);
    size_t controls[3]={};Buf best;unsigned mode=0;
    for(unsigned k=0;k<3;k++){
        Buf z=k==0?deflate6(d.codes):adaptive_pack(d.codes,a.width,k==2);
        array<uint32_t,8> h={0x32444854u,unsigned(a.rows),unsigned(a.width),k==0?5u:4u,unsigned(head.size()),unsigned(rawHead.size()),unsigned(d.codes.size()/a.width),0};
        Buf out;out.reserve(32+head.size()+z.size());add(out,h);out.insert(out.end(),head.begin(),head.end());out.insert(out.end(),z.begin(),z.end());
        controls[k]=out.size();read_packed(out,a.rows,a.width).verify(a);
        if(!k||out.size()<best.size()){best=std::move(out);mode=k;}
    }
    double ms[3];
    for(double& elapsed:ms){
        auto t=chrono::steady_clock::now();auto decoded=read_packed(best,a.rows,a.width);
        elapsed=chrono::duration<double,milli>(chrono::steady_clock::now()-t).count();
        decoded.verify(a);
    }
    sort(ms,ms+3);
    if(string(argv[1])=="stories15M"){
        ofstream f("cache/packed.bin",ios::binary);
        f.write((const char*)best.data(),best.size());ensure(f.good(),"save failed");
    }
    cout<<setprecision(10)<<argv[1]<<','<<dense<<','<<controls[0]<<','<<controls[1]<<','<<controls[2]<<','<<best.size()<<','<<100*(1.-double(best.size())/dense)<<','<<ms[1]<<','<<array<const char*,3>{"zlib","amplitude","residual"}[mode]<<endl;
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
