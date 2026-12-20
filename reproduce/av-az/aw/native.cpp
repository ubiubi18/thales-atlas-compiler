// SPDX-License-Identifier: MIT
#include "packed.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>

using namespace tiny;
using Clock=std::chrono::steady_clock;
constexpr int count=30;
struct Expected { uint16_t ids[count+1][T]; float losses[count+1][T]; };
static_assert(sizeof(Expected)==(count+1)*T*6);

int main() try {
    const char* names[]={"cd_scalar","cd_mixed","cd_guided"};
    std::array<std::unique_ptr<Network>,3> networks;
    Expected reference[3];
    for(int i=0;i<3;i++) {
        std::string name(names[i]);
        networks[i]=std::make_unique<Network>(name+".aw");
        std::ifstream input(name+".ref",std::ios::binary);
        input.read(reinterpret_cast<char*>(&reference[i]),sizeof(Expected));
        require(input && input.peek()==EOF,"bad private reference");
    }
    uint16_t panel[count+1][T];
    std::ifstream file("confirm.u16",std::ios::binary);
    file.read(reinterpret_cast<char*>(panel),sizeof(panel));
    require(bool(file),"short confirmation split");
    for(auto& row:panel) for(auto x:row) require(x<V,"token range");
    constexpr int perm[6][3]={{0,1,2},{1,2,0},{2,0,1},{2,1,0},{1,0,2},{0,2,1}};
    std::array<float,V> logits;
    std::cout<<std::setprecision(10)
             <<"story,order,method,decisions,compute_ms,correct,different,max_nll_error,mean_nll,"
               "file_bytes,network_object_bytes,logit_bytes\n";
    for(int sample=0;sample<=count;sample++)for(int order=0;order<3;order++) {
        int which=perm[sample==0?0:(sample-1)%6][order];
        auto& net=*networks[which];
        auto& ref=reference[which];
        int correct=0,different=0;
        double maxerr=0,nll=0,ms=0;
        for(int t=0;t<T;t++) {
            int target=panel[sample][t];
            int x=t==0 ? 1 : panel[sample][t-1];
            auto start=Clock::now();
            auto a=net.body(x,t);
            net.vocab.mv(a.data(),logits.data());
            auto best=std::max_element(logits.begin(),logits.end());
            auto id=int(best-logits.begin());
            ms+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            double z=0;
            for(float f:logits)z+=std::exp(f-*best);
            double loss=std::log(z)+double(*best)-logits[target];
            require(std::isfinite(loss),"nonfinite loss");
            nll+=loss;
            maxerr=std::max(maxerr,std::abs(loss-ref.losses[sample][t]));
            correct+=id==target;
            different+=id!=ref.ids[sample][t];
        }
        std::cout<<sample<<','<<order<<','<<names[which]<<','<<T<<','<<ms<<','<<correct<<','
                 <<different<<','<<maxerr<<','<<nll/T<<','<<net.file.size()<<','<<sizeof(net)
                 <<','<<sizeof(logits)<<std::endl;
        require(maxerr<.005,"outside NLL tolerance");
    }
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
