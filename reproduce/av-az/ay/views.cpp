// SPDX-License-Identifier: MIT
#include "greedy.hpp"

struct View {
    const tiny::Matrix& input;
    const uint16_t* ids;
    int top(const tiny::Row& h) const {
        int best=0;
        float high=-INFINITY;
        int n=ids?4096:tiny::V;
        for(int i=0;i<n;i++) {
            int id=ids?ids[i]:i;
            float value=input.row<true>(id,h.data(),nullptr);
            if(value>high){high=value;best=id;}
        }
        tiny::require(std::isfinite(high),"no candidate");
        return best;
    }
};

int main() try {
    auto target=std::make_unique<verify::Target>("target.bin");
    auto model=std::make_unique<tiny::Network>("draft.aw");
    draft::Head extra("short4096");
    std::array<Prompt,17> prompts;
    verify::read("views.u16",prompts);
    std::array<uint16_t,4096> ids;
    verify::read("tied.ids",ids);
    tiny::require(std::equal(ids.begin(),ids.end(),extra.map.begin()),"view differs");
    View full{model->vocab,nullptr},compact{model->vocab,ids.data()};
    const char* names[]={"target","short4096","tied","tied4096"};
    const size_t bytes[]={0,extra.bytes,0,sizeof(ids)};
    int order[]={0,1,3,2};
    std::ofstream private_ids("views-private.u16",std::ios::binary);
    std::cout<<std::setprecision(11)
        <<"window,stratum,order,method,head_bytes,targets,generated,proposed,accepted,"
        <<"rejection_events,discarded,verifier_rows,draft_steps,prefill_ms,first_ms,"
        <<"draft_ms,head_ms,verify_ms,total_ms,top1_differences\n";
    for(int i=0;i<17;i++) {
        Run results[4];
        int sequence[4];
        for(int j=0;j<4;j++) {
            int id=i?(order[i%2?j:3-j]+(i-1)/2)%4:j;
            sequence[j]=id;
            if(id<2)results[id]=generate(*target,*model,id?&extra:nullptr,prompts[i]);
            else results[id]=generate(*target,*model,id==2?&full:&compact,prompts[i]);
        }
        for(int j=0;j<4;j++) {
            int id=sequence[j];
            auto& r=results[id];
            int mismatch=0;
            for(int p=0;p<G;p++)mismatch+=r.output[p]!=results[0].output[p];
            std::cout<<i<<','<<(i?(i%2?"rare":"common"):"warm")<<','<<j<<','
                     <<names[id]<<','<<bytes[id]<<','<<r.calls<<','<<G<<','
                     <<r.proposed<<','<<r.accepted<<','<<r.rejections<<','
                     <<r.proposed-r.accepted<<','<<r.rows<<','<<r.draft_steps<<','
                     <<r.prefill<<','<<r.first<<','<<r.draft<<','<<r.head<<','
                     <<r.target<<','<<r.total<<','<<mismatch<<std::endl;
            tiny::require(!mismatch,"greedy verifier mismatch");
        }
        private_ids.write(reinterpret_cast<const char*>(results[0].output.data()),sizeof(Answer));
        tiny::require(bool(private_ids),"private comparison file");
    }
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
