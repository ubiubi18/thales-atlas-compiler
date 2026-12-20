// SPDX-License-Identifier: MIT
// Tune only on held-out development prompts. All predictions stay in local binary files.
#include "draft.hpp"
#include <iostream>
#include <iomanip>

using namespace bc;
constexpr int P=12,Steps=32;

int main() try {
    uint32_t prompts[24][48];
    read("develop.u32",prompts);
    auto model=std::make_unique<Target>("cache/tied");
    auto draft=std::make_unique<Draft>("draft.bin");
    Index short0("index.u16"),short1("learned.u16");
    Scores scratch;
    std::ofstream examples("examples.bin",std::ios::binary);
    auto store=[&](const auto& a){examples.write(reinterpret_cast<const char*>(&a),sizeof(a));};
    std::cout<<std::setprecision(10)
             <<"window,position,base_hit,trained_hit,full_hit,trained_margin,full_margin,copy_len,copy_hit,"
             <<"draft_ms,base_ms,trained_ms,full_ms,target_ms\n";
    for(int w=0;w<24;w++) {
        int hist[T]={};
        for(int p=0;p<P;p++)hist[p]=int(prompts[w][p]);
        State prev,steps[4];
        for(int p=0;p<8;p+=4)model->forward<4>(hist+p,p,steps,nullptr);
        model->forward<2>(hist+8,8,steps,nullptr);
        model->forward<1>(hist+10,10,&prev,nullptr);
        for(int p=P-1;p<P-1+Steps;p++) {
            Vec y;
            auto cp=lookup(hist,p);
            auto before=Clock::now();
            draft->query(model->net.vocab,prev,hist[p],y);
            auto a=Clock::now();
            Guess initial=choose(model->net.vocab,y,&short0,scratch);
            auto b=Clock::now();
            Guess trained=choose(model->net.vocab,y,&short1,scratch);
            auto c=Clock::now();
            Guess full=choose(model->net.vocab,y,nullptr,scratch);
            auto d=Clock::now();
            int answer;
            model->forward<1>(hist+p,p,steps,&answer);
            auto e=Clock::now();
            hist[p+1]=answer;
            // Small independent check of the feature order, MLP and scores.
            if(w<4 && p<P+3) {
                store(prev);store(hist[p]);store(y);
                for(auto g:{initial,trained,full}){store(g.id);store(g.first);store(g.second);}
            }
            prev=steps[0];
            std::cout<<w<<','<<p-P+1<<','<<(initial.id==answer)<<','<<(trained.id==answer)
                     <<','<<(full.id==answer)<<','<<trained.margin()<<','<<full.margin()<<','
                     <<cp.length<<','<<(cp.id==answer)<<','<<ms(before,a)<<','<<ms(a,b)
                     <<','<<ms(b,c)<<','<<ms(c,d)<<','<<ms(d,e)<<'\n';
        }
        std::cout.flush();
    }
    require(bool(examples),"examples write");
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
