// SPDX-License-Identifier: MIT
#include "cpu.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>

using namespace ax;
using Clock=std::chrono::steady_clock;
constexpr int count=3,windows=8,length=32;
const std::string methods[count]={"plain","scaled","atlas_guided"};

template<class T> void read(const std::string& path,T& obj) {
    std::ifstream in(path,std::ios::binary);
    in.read(reinterpret_cast<char*>(&obj),sizeof(obj));
    require(in && in.peek()==EOF,"wrong input size");
}

void validate(Network& network,std::string name) {
    struct Oracle {uint32_t tokens[windows][length]; float losses[windows][length];} oracle;
    static_assert(sizeof(oracle)==8*windows*length);
    read(name+".ref",oracle);
    uint32_t panel[windows][length+1];
    read("verify.u32",panel);
    for(int i=0;i<windows;i++) {
        int correct=0,different=0;
        double maxerr=0,nll=0;
        for(int p=0;p<length;p++) {
            int target=panel[i][p+1];
            require(target>=0 && target<V,"target range");
            int best=network.step(int(panel[i][p]),p);
            const float* z=network.logits;
            double sum=0;
            for(int j=0;j<V;j++)sum+=std::exp(double(z[j])-z[best]);
            double loss=std::log(sum)+double(z[best])-z[target];
            require(std::isfinite(loss),"nonfinite loss");
            nll+=loss;
            maxerr=std::max(maxerr,std::abs(loss-oracle.losses[i][p]));
            correct+=best==target;
            different+=uint32_t(best)!=oracle.tokens[i][p];
        }
        std::cout<<name<<','<<i<<','<<length<<','<<correct<<','<<different<<','
                 <<maxerr<<','<<nll/length<<std::endl;
        require(maxerr<.05 && different<=1,"verify CPU outputs against the FP32 oracle");
    }
}
int main(int argc,char** argv) try {
    require(argc==2,"pass verify or generate");
    std::cout<<std::setprecision(11);
    std::string mode(argv[1]);
    if(mode=="verify") {
        std::cout<<"method,window,targets,correct,top1_differences,max_nll_error,mean_nll\n";
        for(auto& k:methods) {
            auto m=std::make_unique<Network>("cache/"+k);
            validate(*m,k);
        }
        return 0;
    }
    require(mode=="generate","unknown mode");
    std::array<std::unique_ptr<Network>,count> models;
    for(int i=0;i<count;i++)models[i]=std::make_unique<Network>("cache/"+methods[i]);
    uint32_t inputs[25][24];
    read("bench.u32",inputs);
    constexpr int perm[6][3]={{0,1,2},{1,2,0},{2,0,1},{2,1,0},{1,0,2},{0,2,1}};
    constexpr int prompt=8,generated=16;
    std::ofstream out("cpu-private.u32",std::ios::binary);
    std::cout<<"window,order,method,prompt,generated,first_ms,decode_ms,total_ms,network_bytes\n";
    for(int i=0;i<=6;i++)for(int order=0;order<count;order++) {
        int idx=perm[i?i-1:0][order];
        auto& m=*models[idx];
        uint32_t answers[generated];
        auto begin=Clock::now();
        for(int p=0;p<prompt;p++)
            answers[0]=m.step(int(inputs[i][p]),p,p+1==prompt);
        auto first=Clock::now();
        for(int p=1;p<generated;p++)
            answers[p]=m.step(int(answers[p-1]),prompt+p-1);
        auto end=Clock::now();
        out.write(reinterpret_cast<char*>(answers),sizeof(answers));
        require(bool(out),"write failure");
        double pref=std::chrono::duration<double,std::milli>(first-begin).count();
        double dec=std::chrono::duration<double,std::milli>(end-first).count();
        std::cout<<i<<','<<order<<','<<methods[idx]<<','<<prompt<<','<<generated<<','
                 <<pref<<','<<dec<<','<<pref+dec<<','<<sizeof(m)<<std::endl;
    }
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
