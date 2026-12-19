#include "paired.hpp"
using namespace pte;
int main(int argc,char** argv)try{
    if(argc==6 && string(argv[1])=="unpack"){
        Ranks r(argv[2]);
        auto [a,b]=decode(readfile(argv[3]),r);
        check(!a.empty()&&!b.empty(),"joint input required");
        save(argv[4],canonical(a));save(argv[5],canonical(b));return 0;
    }
    check(argc==5,"pack ranks.bin A.pte B.pte outdir | pack unpack ranks.bin joint.ij A.pte B.pte");
    Ranks r(argv[1]);
    auto a=load_pte(argv[2]),b=load_pte(argv[3]);
    string dest=argv[4];auto x=group(a,r),y=group(b,r);
    unsigned shared=0,equal=0,one=0;
    for(unsigned i=0;i<Groups;i++)if(x.cell[i]!=Empty && y.cell[i]!=Empty){
        auto [p,q]=unpack_index(x.cell[i]);auto [u,v]=unpack_index(y.cell[i]);
        shared++;
        if(x.cell[i]==y.cell[i])equal++;
        else if(p==u||p==v||q==u||q==v)one++;
    }
    cerr<<"groups_active_in_both="<<shared<<" equal="<<equal<<" one_endpoint="<<one
        <<" exceptions="<<x.extra.size()<<","<<y.extra.size()<<'\n';
    cout<<"method,bytes,shared_header,dependent_streams\n";
    auto verify=[&](unsigned mode,const Swaps& left,const Swaps& right) {
        auto file=encode(mode,left,right,r);
        auto result=decode(file,r);
        check(canonical(result.first)==canonical(left)&&canonical(result.second)==canonical(right),"pair mismatch");
        auto damaged=file;damaged.back()^=1;
        bool rejected=false;
        try{decode(damaged,r);}catch(const runtime_error&){rejected=true;}
        check(rejected,"damaged payload accepted");
        return file;
    };
    auto f=verify(0,a,{}),g=verify(0,b,{});
    cout<<"independent,"<<f.size()+g.size()<<",0,0\n";
    const string names[]={"","pooled","conditional","endpoints"};
    for(unsigned mode=1;mode<=3;mode++){
        auto file=verify(mode,a,b);
        cout<<names[mode]<<','<<file.size()<<",1,"<<(mode>=2)<<'\n';
        if(mode==3)save(dest+"/joint.ij",file);
    }
    return 0;
}catch(const exception& e){cerr<<e.what()<<'\n';return 1;}
