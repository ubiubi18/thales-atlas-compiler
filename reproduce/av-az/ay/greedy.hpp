// SPDX-License-Identifier: MIT
#pragma once
#include "target.hpp"
#include "heads.hpp"
#include <iostream>
#include <iomanip>
#include <chrono>

using Clock=std::chrono::steady_clock;
constexpr int P=12,G=32,N=8;
using Prompt=std::array<uint16_t,P>;
using Answer=std::array<uint16_t,G>;
double elapsed(Clock::time_point a,Clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}

struct Run {
    int proposed=0,accepted=0,calls=0,rejections=0,rows=0,draft_steps=0;
    int histogram[4]{};
    double prefill=0,first=0,total=0,draft=0,head=0,target=0;
    Answer output{};
};

// t indexes the current input. KV entries strictly below t are valid on entry.
// A mismatching target token replaces the first rejected proposal. On complete
// acceptance we emit the target's bonus token and catch the draft up by one.
template<class Output>
Run generate(verify::Target& verifier,tiny::Network& net,Output* head,const Prompt& prompt) {
    Run run;
    auto start=Clock::now();
    int tokens[P];
    std::copy(prompt.begin(),prompt.end(),tokens);
    for(int p=0;p<P-1;p+=verify::B)
        verifier.step(tokens+p,p,std::min(verify::B,P-1-p),nullptr);
    if(head)for(int p=0;p<P-1;p++)net.body(tokens[p],p);
    auto ready=Clock::now();
    run.prefill=elapsed(start,ready);
    int position=P-1,current=tokens[position],done=0;
    while(done<G) {
        const int k=head?std::min(verify::B-1,G-done-1):0;
        int in[verify::B]={current},out[verify::B]{};
        auto begin=Clock::now();
        for(int p=0;p<k;p++) {
            auto h=net.body(in[p],position+p);
            auto last=Clock::now();
            in[p+1]=head->top(h);
            run.head+=elapsed(last,Clock::now());
        }
        run.draft_steps+=k;
        auto check=Clock::now();
        run.draft+=elapsed(begin,check);
        verifier.step(in,position,k+1,out);
        run.target+=elapsed(check,Clock::now());
        ++run.calls;
        run.rows+=k+1;
        run.proposed+=k;
        int match=0;
        while(match<k && in[match+1]==out[match])match++;
        run.accepted+=match;
        ++run.histogram[match];
        if(match<k)run.rejections++;
        for(int j=0;j<=match;j++)run.output[done++]=uint16_t(out[j]);
        if(run.calls==1)run.first=elapsed(start,Clock::now());
        if(k && match==k && done<G) {
            auto extra=Clock::now();
            net.body(in[k],position+k);
            run.draft+=elapsed(extra,Clock::now());
            ++run.draft_steps;
        }
        current=out[match];
        position+=match+1;
    }
    run.total=elapsed(start,Clock::now());
    tiny::require(run.calls+run.accepted==G && run.rows==run.calls+run.proposed &&
                  run.rows-G==run.proposed-run.accepted,"work accounting");
    return run;
}
