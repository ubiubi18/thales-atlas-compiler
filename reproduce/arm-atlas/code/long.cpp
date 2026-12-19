#include "common.hpp"
#ifdef CUSTOM_DOT
#ifndef __APPLE__
#include "dispatch.hpp"
#endif
#include "selected.hpp"
#endif
int main(int argc,char** argv)try{
    check(argc==2,"long runner requires a private logits filename");
#if defined(__APPLE__) && defined(CUSTOM_DOT)
    atlas_set_iq(selected_iq);
#endif
    Model q("compact.gguf");
    const string input="On the first day of winter, a small research team started a weather station near the forest. "
        "Two students carried the instruments up the hill, one by one. The team wanted to compare the temperature "
        "at the very top with the temperature near the lake. They read the thermometers every hour for a week. "
        "When they returned home, they wrote a report about what they learned. Their first observation was that";
    auto tokens=q.tokens(input);check(tokens.size()+96<256,"length");
    auto run=[&](bool save){
        ofstream f;if(save)f.open(argv[1],ios::binary);
        auto pick=[&](float* z){
            if(save){check(all_of(z,z+q.nv,[](float a){return isfinite(a);}),"nonfinite output");f.write((char*)z,4*q.nv);}
            return q.top(z);
        };
        llama_memory_clear(llama_get_memory(q.ctx),false);
        auto start=Clock::now();
        array<int,96> ids{};
        ids[0]=pick(q.forward(tokens.data(),tokens.size()));
        double first=ms(start);auto d=Clock::now();
        for(size_t i=1;i<ids.size();i++)ids[i]=pick(q.forward(&ids[i-1],1));
        double dec=ms(d),whole=ms(start);
        if(save){f.close();check(bool(f),"logit output");}
        else {
            cout<<tokens.size()<<' '<<first<<' '<<dec<<' '<<whole;
            for(int i:ids)cout<<' '<<i;
            cout<<endl;
        }
    };
    run(true);
#ifdef CUSTOM_DOT
    check(selected_active.load(),"no candidate dispatch");
#ifndef __APPLE__
    check(active.load()&&active6.load(),"no Q4/Q6 dispatch");
#endif
#endif
    cout<<setprecision(10)<<"ready"<<endl;int r;
    while(cin>>r)run(false);
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
