// SPDX-License-Identifier: MIT
#include "target.hpp"
#include <iostream>
#include <iomanip>

int main() try {
    using namespace verify;
    struct Ref {uint16_t top[8][16];float nll[8][16];} ref;
    uint16_t ids[8][16];
    read("oracle.ref",ref);
    read("oracle.u16",ids);
    auto m=std::make_unique<Target>("target.bin");
    std::cout<<std::setprecision(11)<<"window,targets,correct,top1_differences,max_nll_error,"
                  "checked_logits,different_logits,mean_nll\n";
    for(int i=0;i<8;i++) {
        int input[16]={1},guess[16];
        for(int p=0;p<15;p++)input[p+1]=ids[i][p];
        std::vector<Scores> one(16);
        int correct=0,different=0,logit_diff=0;
        double maxerr=0,nll=0;
        for(int p=0;p<16;p++) {
            m->step(&input[p],p,1,&guess[p]);
            auto& a=one[p];
            a=m->logits[0];
            float peak=a[guess[p]];
            double total=0;
            for(float z:a)total+=std::exp(double(z)-peak);
            require(ids[i][p]<V,"target out of range");
            double loss=std::log(total)+peak-a[ids[i][p]];
            require(std::isfinite(loss),"nonfinite");
            maxerr=std::max(maxerr,std::abs(loss-ref.nll[i][p]));
            different+=guess[p]!=ref.top[i][p];
            correct+=guess[p]==ids[i][p];
            nll+=loss;
        }
        // Overwrite the same KV memory from zero. Vary all nontrivial batch widths.
        int pos=0;
        for(int width:{4,3,2,3,4}) {
            int answers[B]{};
            m->step(&input[pos],pos,width,answers);
            for(int j=0;j<width;j++)for(int k=0;k<V;k++)
                logit_diff+=m->logits[j][k]!=one[pos+j][k];
            pos+=width;
        }
        std::cout<<i<<",16,"<<correct<<','<<different<<','<<maxerr<<','<<16*V<<','
                 <<logit_diff<<','<<nll/16<<std::endl;
        require(maxerr<.005 && !different && !logit_diff,"verifier comparison failed");
    }
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
