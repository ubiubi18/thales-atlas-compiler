// SPDX-License-Identifier: MIT
// Same portable CPU decoder as AX. Verify the fresh panel before timing.
#include "../../av-az/ax/cpu.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>

using namespace ax;
using Clock = std::chrono::steady_clock;

template<class T> void load(const std::string& path,T& obj) {
    std::ifstream input(path,std::ios::binary);
    input.read(reinterpret_cast<char*>(&obj),sizeof(obj));
    require(input && input.peek()==EOF,"bad data file");
}

void verify(Network& model,const std::string& name,std::ofstream& out) {
    constexpr int W=8,K=32;
    struct Ref {uint32_t token[W][K]; float loss[W][K];} ref;
    uint32_t ids[W][K+1];
    static_assert(sizeof(ref)==8*W*K);
    load(name+".ref",ref);
    load("verify.u32",ids);
    for(int w=0;w<W;w++) {
        int correct=0,different=0;
        double maxerr=0,nll=0;
        for(int p=0;p<K;p++) {
            int target=int(ids[w][p+1]);
            require(target>=0 && target<V,"target range");
            int best=model.step(int(ids[w][p]),p);
            const float* z=model.logits;
            double sum=0;
            for(int j=0;j<V;j++)sum+=std::exp(double(z[j])-z[best]);
            double loss=std::log(sum)+double(z[best])-z[target];
            require(std::isfinite(loss),"nonfinite loss");
            nll+=loss;
            maxerr=std::max(maxerr,std::abs(loss-ref.loss[w][p]));
            correct+=best==target;
            different+=uint32_t(best)!=ref.token[w][p];
        }
        out<<name<<','<<w<<','<<K<<','<<correct<<','<<different<<','<<maxerr<<','<<nll/K<<std::endl;
        require(maxerr<.005 && different<=1,"unexpected difference vs reference");
    }
}

int main(int argc,char** argv) try {
    if(argc==2 && std::string(argv[1])=="tied") {
        std::ofstream out("tied-verify.csv");
        out<<std::setprecision(11)<<"method,window,targets,correct,top1_differences,max_nll_error,mean_nll\n";
        auto model=std::make_unique<Network>("cache/tied");
        verify(*model,"tied",out);
        require(bool(out),"tied output");
        return 0;
    }
    require(argc==1,"unexpected arguments");
    std::ifstream methods("methods.txt");
    std::string name[3],rest;
    std::array<std::unique_ptr<Network>,3> m;
    std::ofstream check("verify.csv");
    check<<std::setprecision(11)<<"method,window,targets,correct,top1_differences,max_nll_error,mean_nll\n";
    for(int i=0;i<3;i++) {
        require(bool(methods>>name[i]) && name[i].find_first_not_of("abcdefghijklmnopqrstuvwxyz_13")==std::string::npos,"method");
        m[i]=std::make_unique<Network>("cache/"+name[i]);
        verify(*m[i],name[i],check);
    }
    require(check && !(methods>>rest),"bad method count or output");
    uint32_t ids[25][24];
    load("bench.u32",ids);
    constexpr int perm[6][3]={{0,1,2},{1,2,0},{2,0,1},{2,1,0},{1,0,2},{0,2,1}};
    constexpr int prompt=8,generated=16;
    std::ofstream answers("answers.u32",std::ios::binary);
    std::cout<<std::setprecision(11)<<"window,order,method,prompt,generated,first_ms,decode_ms,total_ms,network_bytes\n";
    for(int w=0;w<=6;w++)for(int j=0;j<3;j++) {
        int idx=perm[w?w-1:0][j];
        auto& net=*m[idx];
        uint32_t reply[generated];
        auto begin=Clock::now();
        for(int i=0;i<prompt;i++)reply[0]=net.step(int(ids[w][i]),i,i+1==prompt);
        auto first=Clock::now();
        for(int i=1;i<generated;i++)reply[i]=net.step(int(reply[i-1]),prompt+i-1);
        auto end=Clock::now();
        answers.write(reinterpret_cast<char*>(reply),sizeof(reply));
        require(bool(answers),"output");
        double pref=std::chrono::duration<double,std::milli>(first-begin).count();
        double dec=std::chrono::duration<double,std::milli>(end-first).count();
        std::cout<<w<<','<<j<<','<<name[idx]<<','<<prompt<<','<<generated<<','
                 <<pref<<','<<dec<<','<<pref+dec<<','<<sizeof(net)<<std::endl;
    }
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
