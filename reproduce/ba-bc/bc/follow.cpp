// SPDX-License-Identifier: MIT
#include "compact.hpp"
#define BC_COMPACT
#include "decode.hpp"
using namespace bc;

int main() try {
    std::array<PromptRow,48> prompts;
    read("speed.u32",prompts);
    auto net=std::make_unique<Target>("cache/tied");
    auto wide=std::make_unique<Draft>("draft.bin");
    auto plain=std::make_unique<Small>("compact/plain.q4");
    auto corrected=std::make_unique<Small>("compact/corrected.q4");
    PackedIndex index("learned.u16");
    Policy policy;
    Scores work;
    constexpr int M=5;
    constexpr const char* names[M]={"exact","copy","wide","small_plain","small"};
    const Mode modes[M]={Exact,Lookup,Mix,Mix,Mix};
    std::ofstream out("follow.u32",std::ios::binary);
    constexpr int order[M]={0,1,4,2,3};
    header();
    for(int w=0;w<=20;w++) {
        Run results[M];
        for(int j=0;j<M;j++) {
            int id=(order[w<=10?j:M-1-j]+std::max(0,w-1))%M;
            CompactView v{wide.get(),id==3?plain.get():(id==4?corrected.get():nullptr)};
            results[id]=generate(*net,v,index,policy,modes[id],prompts[22+w],work);
            report(w,j,names[id],results[id]);
        }
        for(const auto& r:results)
            require(r.output==results[0].output,"greedy mismatch");
        out.write(reinterpret_cast<const char*>(results[0].output.data()),sizeof(Reply));
        require(bool(out),"write failure");
    }
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
