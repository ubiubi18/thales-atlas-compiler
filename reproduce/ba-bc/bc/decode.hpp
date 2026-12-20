// SPDX-License-Identifier: MIT
// One-token predictor, one or two consecutive target positions, fixed-length responses.
#pragma once
#include "draft.hpp"
#include <iostream>
#include <iomanip>

namespace bc {
constexpr int Prompt=12,Steps=32;
using PromptRow=std::array<uint32_t,48>;
using Reply=std::array<uint32_t,Steps>;
struct Policy {
    float margin,mix_margin;
    int suffix,mix_suffix;
    Policy() {
        std::ifstream in("policy.txt");
        std::string extra;
        require(bool(in>>margin>>suffix>>mix_margin>>mix_suffix) && !(in>>extra) &&
                margin>=0 && margin<=4 && mix_margin>=0 && mix_margin<=4 &&
                suffix>0 && suffix<=5 && mix_suffix>0 && mix_suffix<=5,"invalid policy");
    }
};
enum Mode {Exact,Full,Short,FullGate,Gate,Lookup,FullMix,Mix,Count};
constexpr const char* labels[Count]={"exact","full","index","full_gate","gate","copy","full_mix","mix"};

struct Run {
    int calls=0,pairs=0,accepted=0,copies=0,copy_hits=0,drafts=0,skips=0;
    double prefill=0,first=0,total=0,draft=0,head=0,target=0;
    Reply output{};
};

inline State prefill(Target& net,const int* hist) {
    State states[4];
    net.forward<4>(hist,0,states,nullptr);
    net.forward<4>(hist+4,4,states,nullptr);
    net.forward<2>(hist+8,8,states,nullptr);
    net.forward<1>(hist+10,10,states,nullptr);
    return states[0];
}

#ifdef BC_COMPACT
using Predictor=CompactView;
using View=PackedIndex;
#else
using Predictor=Draft;
using View=Index;
#endif
inline Run generate(Target& net,const Predictor& predictor,const View& index,const Policy& settings,
                    Mode mode,const PromptRow& prompt,Scores& work) {
    Run run;
    int hist[T]={};
    static_assert(Prompt==12 && Prompt+Steps<=T);
    for(int p=0;p<Prompt;p++)hist[p]=int(prompt[p]);
    const bool hybrid=mode==FullMix || mode==Mix;
    const bool copying=mode==Lookup || hybrid;
    const int min_length=hybrid?settings.mix_suffix:settings.suffix;
    const float cutoff=hybrid?settings.mix_margin:((mode==FullGate || mode==Gate)?settings.margin:0.f);
    const View* view=(mode==Short || mode==Gate || mode==Mix)?&index:nullptr;
    auto start=Clock::now();
    State prev=prefill(net,hist);
    run.prefill=ms(start,Clock::now());
    for(int done=0;done<Steps;) {
        const int t=Prompt-1+done;
        int proposal=-1;
        bool copied=false;
        if(mode!=Exact && done+1<Steps) {
            if(copying) {
                auto cp=lookup(hist,t);
                if(cp.length>=min_length) {
                    copied=true;
                    proposal=cp.id;
                    run.copies++;
                }
            }
            if(!copied && mode!=Lookup) {
                auto before=Clock::now();
                Vec y;
                predictor.query(net.net.vocab,prev,hist[t],y);
                auto head=Clock::now();
                auto g=choose(net.net.vocab,y,view,work);
                auto finish=Clock::now();
                run.drafts++;
                run.draft+=ms(before,head);
                run.head+=ms(head,finish);
                if(g.margin()>=cutoff)proposal=g.id;
                else run.skips++;
            }
        }
        State next[2];
        int out[2],in[2]={hist[t],proposal};
        auto before=Clock::now();
        if(proposal>=0) {
            net.forward<2>(in,t,next,out);
            run.pairs++;
        } else net.forward<1>(in,t,next,out);
        run.target+=ms(before,Clock::now());
        run.calls++;
        bool accepted=proposal>=0 && proposal==out[0];
        run.accepted+=accepted;
        run.copy_hits+=copied && accepted;
        // Only the verified prefix enters history. If rejected, the next call
        // overwrites every stale position t+1 before any attention reads it.
        for(int p=0;p<=int(accepted);p++) {
            run.output[done++]=uint32_t(out[p]);
            hist[t+1+p]=out[p];
        }
        prev=next[int(accepted)];
        if(run.calls==1)run.first=ms(start,Clock::now());
    }
    run.total=ms(start,Clock::now());
    require(run.calls+run.accepted==Steps && run.pairs==run.drafts-run.skips+run.copies &&
            run.accepted<=run.pairs,"incorrect work accounting");
    return run;
}

inline void header() {
    std::cout<<std::setprecision(11)
       <<"window,order,method,prompt,generated,calls,pairs,accepted,copies,copy_hits,drafts,skips,"
       <<"prefill_ms,first_ms,total_ms,draft_ms,head_ms,target_ms\n";
}
inline void report(int w,int j,const char* label,const Run& r) {
    std::cout<<w<<','<<j<<','<<label<<','<<Prompt<<','<<Steps<<','<<r.calls<<','<<r.pairs<<','
             <<r.accepted<<','<<r.copies<<','<<r.copy_hits<<','<<r.drafts<<','<<r.skips<<','
             <<r.prefill<<','<<r.first<<','<<r.total<<','<<r.draft<<','<<r.head<<','<<r.target<<std::endl;
}
}
