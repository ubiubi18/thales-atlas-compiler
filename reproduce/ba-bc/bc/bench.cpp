// SPDX-License-Identifier: MIT
#include "decode.hpp"
using namespace bc;

int main() try {
    std::array<PromptRow,48> prompts;
    read("speed.u32",prompts);
    auto net=std::make_unique<Target>("cache/tied");
    auto draft=std::make_unique<Draft>("draft.bin");
    Index index("learned.u16");
    Policy policy;
    Scores work;
    std::ofstream out("primary.u32",std::ios::binary);
    constexpr int order[Count]={0,1,7,2,6,3,5,4};
    header();
    for(int w=0;w<=16;w++) {
        Run results[Count];
        for(int j=0;j<Count;j++) {
            int id=(order[w<=8?j:Count-1-j]+std::max(0,w-1))%Count;
            results[id]=generate(*net,*draft,index,policy,Mode(id),prompts[w],work);
            report(w,j,labels[id],results[id]);
        }
        for(const auto& r:results)
            require(r.output==results[Exact].output,"greedy mismatch");
        out.write(reinterpret_cast<const char*>(results[Exact].output.data()),sizeof(Reply));
        require(bool(out),"write failure");
    }
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
