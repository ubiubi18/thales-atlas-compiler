// SPDX-License-Identifier: MIT
// One frozen file at a time on both ARM64 machines. Each prediction uses all rows.
#include "draft.hpp"
#include "metrics.hpp"
#include <iostream>
#include <iomanip>

using namespace bc;

int main(int argc,char** argv) try {
    require(argc==2 || argc==3,"expected method and optional probe");
    const std::string name=argv[1];
    require(name=="atlas_guided" || name=="tied","check method");
    bool probe=argc==3;
    if(probe)require(std::string(argv[2])=="probe","expected probe");
    constexpr int W=8,K=32;
    struct Ref {uint32_t token[W][K]; float loss[W][K];} ref;
    uint32_t ids[W][K+1];
    static_assert(sizeof(ref)==8*W*K);
    read(name+".ref",ref);
    read("verify.u32",ids);
    auto model=std::make_unique<Network>("cache/"+name);
    std::ofstream out(name+(probe?"-probe.u32":"-choices.u32"),std::ios::binary);
    std::cout<<std::setprecision(12)
             <<"method,window,targets,correct,top1_differences,max_nll_error,mean_nll,total_ms"
             <<usage_fields<<'\n';
    for(int w=0;w<W;w++) {
        int correct=0,different=0;
        double maxerr=0,nll=0;
        int n=probe?1:K;
        uint32_t best[K];
        Usage before;
        auto start=Clock::now();
        for(int p=0;p<n;p++) {
            int target=int(ids[w][p+1]);
            require(target>=0 && target<V,"target out of range");
            int top=model->step(int(ids[w][p]),p);
            best[p]=uint32_t(top);
            const float* z=model->logits;
            double sum=0;
            for(int j=0;j<V;j++)sum+=std::exp(double(z[j])-z[top]);
            double loss=std::log(sum)+double(z[top])-z[target];
            require(std::isfinite(loss),"nonfinite loss");
            nll+=loss;
            maxerr=std::max(maxerr,std::abs(loss-ref.loss[w][p]));
            correct+=top==target;
            different+=best[p]!=ref.token[w][p];
        }
        double elapsed=ms(start,Clock::now());
        Usage after;
        std::cout<<name<<','<<w<<','<<n<<','<<correct<<','<<different<<','<<maxerr<<','
                 <<nll/n<<','<<elapsed;
        after.report(std::cout,before);
        std::cout<<std::endl;
        require(maxerr<.005 && different<=1,"inspect MLX disagreement");
        out.write(reinterpret_cast<const char*>(best),n*sizeof(uint32_t));
    }
    out.flush();
    require(bool(out),"write failure");
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
