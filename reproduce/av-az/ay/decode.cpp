// SPDX-License-Identifier: MIT
#include "greedy.hpp"

int main() try {
    auto target=std::make_unique<verify::Target>("target.bin");
    auto model=std::make_unique<tiny::Network>("draft.aw");
    std::unique_ptr<draft::Head> heads[N];
    for(int i=1;i<N;i++)heads[i]=std::make_unique<draft::Head>(draft::names[i]);
    std::array<Prompt,17> prompts;
    verify::read("prompts.u16",prompts);
    std::ofstream private_ids("verified.u16",std::ios::binary);
    std::cout<<std::setprecision(11)
        <<"window,stratum,order,method,head_bytes,head_buffer,targets,generated,proposed,accepted,"
        <<"rejection_events,discarded,verifier_rows,draft_steps,match0,match1,match2,match3,"
        <<"prefill_ms,first_ms,draft_ms,head_ms,verify_ms,total_ms,top1_differences\n";
    int order[N]={0,1,7,2,6,3,5,4};
    for(int i=0;i<17;i++) {
        Run results[N];
        int sequence[N];
        for(int j=0;j<N;j++) {
            int method=i?(order[i%2?j:N-1-j]+(i-1)/2)%N:j;
            sequence[j]=method;
            results[method]=generate(*target,*model,heads[method].get(),prompts[i]);
        }
        for(int j=0;j<N;j++) {
            int id=sequence[j];
            auto& r=results[id];
            int mismatch=0;
            for(int p=0;p<G;p++)mismatch+=r.output[p]!=results[0].output[p];
            std::cout<<i<<','<<(i?(i%2?"rare":"common"):"warm")<<','<<j<<','
                     <<draft::names[id]<<','<<(id?heads[id]->bytes:0)<<','
                     <<(id?4*heads[id]->core.size():0)<<','<<r.calls<<','<<G<<','
                     <<r.proposed<<','<<r.accepted<<','<<r.rejections<<','
                     <<r.proposed-r.accepted<<','<<r.rows<<','<<r.draft_steps;
            for(int n:r.histogram)std::cout<<','<<n;
            std::cout<<','<<r.prefill<<','<<r.first<<','<<r.draft<<','<<r.head<<','
                     <<r.target<<','<<r.total<<','<<mismatch<<std::endl;
            tiny::require(!mismatch,"greedy verifier mismatch");
        }
        private_ids.write(reinterpret_cast<const char*>(results[0].output.data()),sizeof(Answer));
        tiny::require(bool(private_ids),"private comparison file");
    }
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
