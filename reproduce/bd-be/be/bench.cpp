// SPDX-License-Identifier: MIT
// Same target, verified decoding loop, and list of 4,096 gaps in every run.
#include "compact.hpp"
#define BC_COMPACT
#include "decode.hpp"
#include "metrics.hpp"
using namespace bc;

int main(int argc,char** argv) try {
    require(argc==3,"expected first and last window (inclusive)");
    const int first=std::stoi(argv[1]),last=std::stoi(argv[2]);
    require(0<=first && first<=last && last<=24,"window range");
    std::array<PromptRow,48> prompts;
    read("speed.u32",prompts);
    auto net=std::make_unique<Target>("cache/tied");
    auto wide=std::make_unique<Draft>("draft.bin");
    auto small=std::make_unique<Small>("compact/corrected.q4");
    auto tiny=std::make_unique<Tiny>("tiny/corrected.q4");
    PackedIndex index("learned.u16");
    Policy policy;
    Scores work;
    constexpr int M=6;
    constexpr const char* names[M]={"exact","copy","wide","small_full","small","tiny"};
    const Mode modes[M]={Exact,Lookup,Mix,FullMix,Mix,Mix};
    std::ofstream out("reply.u32",std::ios::binary);
    std::ofstream usage("usage.csv");
    usage<<"window,order,method"<<usage_fields<<'\n';
    constexpr int order[M]={0,1,5,2,4,3};
    header();
    for(int w=first;w<=last;w++) {
        Run results[M];
        for(int j=0;j<M;j++) {
            int id=(order[w<=12?j:M-1-j]+std::max(0,w-1))%M;
            CompactView v{wide.get(),id==3 || id==4?small.get():nullptr,id==5?tiny.get():nullptr};
            Usage a;
            results[id]=generate(*net,v,index,policy,modes[id],prompts[22+w],work);
            Usage b;
            usage<<w<<','<<j<<','<<names[id];
            b.report(usage,a);
            usage<<std::endl;
            report(w,j,names[id],results[id]);
        }
        for(const auto& r:results)
            require(r.output==results[0].output,"greedy mismatch");
        out.write(reinterpret_cast<const char*>(results[0].output.data()),sizeof(Reply));
        out.flush();
        require(out && usage,"write failure");
    }
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
