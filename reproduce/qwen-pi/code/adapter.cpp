#include "swap.hpp"
#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
struct Layer{
    Gate gate;
    char *view[4]={};
    Pair moves[4];
#ifdef __linux__
    int fd=-1;
#else
    vector<char> copies;
#endif
    Layer(Model& q,int l,const Pack& pack):gate(q,l){
        check(pack.gate_crc[l]==gate.checksum,"gate mismatch");
        copy_n(pack.pairs[l],4,moves);
        if(all_of(moves,moves+4,[](Pair p){return p.a==255;}))return;
#ifdef __linux__
        check(sysconf(_SC_PAGESIZE)==4096&&chunk%4096==0,"page alignment");
        fd=memfd_create("opsqr-gate",MFD_CLOEXEC|MFD_ALLOW_SEALING);
        check(fd>=0&&write(fd,gate.original,bytes)==ssize_t(bytes),"backing");
        check(fcntl(fd,F_ADD_SEALS,F_SEAL_SHRINK|F_SEAL_GROW|F_SEAL_WRITE|F_SEAL_SEAL)==0,"seal");
#else
        copies.resize(4*bytes);
#endif
        for(int k=0;k<4;k++){
            Pair p=moves[k];if(p.a==255)continue;
#ifdef __linux__
            view[k]=(char*)mmap(nullptr,bytes,PROT_READ,MAP_SHARED,fd,0);
            check(view[k]!=MAP_FAILED,"map");
            for(int i=0;i<2;++i){
                char *to=view[k]+(i?p.a:p.b)*chunk;
                check(mmap(to,chunk,PROT_READ,MAP_FIXED|MAP_SHARED,fd,(i?p.b:p.a)*chunk)==to,"swap");
            }
#else
            view[k]=copies.data()+k*bytes;gate.copy(view[k],p);
#endif
        }
        cout<<"layer\t"<<layers[l]<<'\t'<<bytes<<'\t'<<chunk<<'\t'<<uintptr_t(gate.original)%4096<<endl;
    }
    void select(int k){gate.g->data=view[k]?view[k]:gate.original;}
    ~Layer(){
        gate.reset();
#ifdef __linux__
        for(auto p:view)if(p)munmap(p,bytes);
        if(fd>=0)close(fd);
#endif
    }
};
int main(int argc,char** argv)try{
    check(argc==3||argc==4,"adapter MODEL MANIFEST [generate]");
    auto data=examples("test.tsv",32);
    Model q(argv[1]);q.prompt("1+1=");cout<<setprecision(10);
    auto t=Clock::now();Pack pack;pack.load(argv[2]);
    vector<unique_ptr<Layer>> v;
    for(int l=0;l<3;l++)v.emplace_back(make_unique<Layer>(q,l,pack));
    auto select=[&](int k){for(auto& x:v)x->select(k);};
    cout<<"setup\t"<<ms(t)<<'\t'<<mem("VmPTE")<<endl;
    if(argc==4){select(0);for(int i=0;i<3;i++)q.generate(i);}
    q.score(data,select);
    cout<<"timed\t"<<mem("VmHWM")<<'\t'<<mem("VmPTE")<<endl;
#ifdef __linux__
    vector<char> buf(3*bytes);
    for(int k=0;k<4;k++){
        select(k);
        auto z=q.prompt(data[k].text);vector<float> ref(z,z+q.nv);
        for(int l=0;l<3;l++){
            auto& g=v[l]->gate;auto dest=buf.data()+l*bytes;g.copy(dest,pack.pairs[l][k]);
            check(memcmp(dest,g.g->data,bytes)==0,"mapped bytes");g.g->data=dest;
        }
        check(!memcmp(q.prompt(data[k].text),ref.data(),q.nv*sizeof(float)),"mapped output");
        cout<<"checked\t"<<k<<'\t'<<q.nv<<endl;
    }
#endif
    cout<<"end\t"<<mem("VmHWM")<<endl;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
