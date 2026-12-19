#include "iq_dispatch.hpp"
#ifdef OPSQR_NEON
#include "dispatch.hpp"
#endif
int main(int argc,char** argv)try{
    check(argc==2||argc==3,"runner MODEL [LOGITS]");
    Model q(argv[1]);
#ifdef WITH_HEAD
    init_head(q);
#endif
    q.prompt("1+1=");q.prompt("1");
#ifdef OPSQR_NEON
#ifdef WITH_HEAD
    check(active_head.load()>0,"head kernel inactive");
#endif
    check(iq_active.load()>0,"IQ4_XS kernel inactive");
    check(active.load()>0,"custom dot inactive");cerr<<"NEON dispatch, threads "<<active.load()<<endl;
#endif
#ifdef WITH_Q6
    check(active6.load()>0,"Q6 inactive");cerr<<"Q6 threads "<<active6.load()<<endl;
#endif
    if(argc==3){
        auto data=examples("test.tsv",32);
        ofstream file(argv[2],ios::binary);
        for(auto& e:data){
            auto z=q.prompt(e.text);file.write((const char*)z,q.nv*sizeof(float));
        }
        file.close();check(bool(file),"failed to store logits");
        cout<<"checked\t"<<data.size()<<'\t'<<q.nv<<endl;return 0;
    }
    cout<<setprecision(10)<<"ready"<<endl;
    int r;string prompt;
    while(cin>>r&&getline(cin,prompt)){
        if(prompt.empty())q.generate(r);
        else q.generate(r,prompt.substr(1));
    }
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
