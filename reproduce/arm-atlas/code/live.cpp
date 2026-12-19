#include "common.hpp"
#include <sys/resource.h>
#ifdef CUSTOM_DOT
#ifndef __APPLE__
#include "dispatch.hpp"
#endif
#include "selected.hpp"
#endif
// The entire logit vectors are retained only locally for byte comparisons.
int main(int argc,char** argv)try{
    check(argc==2,"live runner requires a private logits filename");
#if defined(__APPLE__) && defined(CUSTOM_DOT)
    atlas_set_iq(selected_iq);
#endif
    Model q("compact.gguf");
    q.prompt("1+1=");q.prompt("1");
    ofstream f(argv[1],ios::binary);
    for(int i=0;i<32;i++){
        string text=to_string(i+1)+(i%2?" + ":" - ")+to_string((i*3)%17)+" =";
        auto p=q.prompt(text);
        check(all_of(p,p+q.nv,[](float a){return isfinite(a);}),"nonfinite output");
        f.write((char*)p,4*q.nv);
    }
    f.close();check(bool(f)&&q.nv==151936,"logits");
#ifdef CUSTOM_DOT
    check(selected_active.load(),"IQ4_XS dispatch inactive");
#ifndef __APPLE__
    check(active.load()&&active6.load(),"Q4/Q6 dispatch inactive");
#endif
#endif
    cout<<setprecision(10)<<"ready"<<endl;
    int id;
    const string prompts[]={"Once upon a time, in a small village near the sea,","A solar eclipse occurs when the Moon moves between the Earth and"};
    while(cin>>id){
        llama_memory_clear(llama_get_memory(q.ctx),false);
        auto tok=q.tokens(prompts[id%2]);auto begin=Clock::now();
        int cur=q.top(q.forward(tok.data(),tok.size()));
        double first=ms(begin);
        auto start=Clock::now();array<int,24> generated{};
        generated[0]=cur;
        for(int i=1;i<24;i++){cur=q.top(q.forward(&cur,1));generated[i]=cur;}
        double decode=ms(start),total=ms(begin);
        struct rusage usage{};getrusage(RUSAGE_SELF,&usage);
        long peak_kib=usage.ru_maxrss;
#ifdef __APPLE__
        peak_kib/=1024;
#endif
        cout<<id<<' '<<tok.size()<<' '<<first<<' '<<decode<<' '<<total<<' '<<peak_kib;
        for(int i:generated)cout<<' '<<i;
        cout<<endl;
    }
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
