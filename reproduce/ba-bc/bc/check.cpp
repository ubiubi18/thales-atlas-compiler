// SPDX-License-Identifier: MIT
// Compare all logits with the existing AX one-token reader at fixed inputs.
#include "target.hpp"
#include <iostream>
#include <chrono>
#include <iomanip>

using namespace bc;
using Clock=std::chrono::steady_clock;
constexpr int Trials=8;
int main() try {
    uint32_t prompts[24][48];
    std::ifstream input("develop.u32",std::ios::binary);
    input.read(reinterpret_cast<char*>(prompts),sizeof(prompts));
    require(input && input.peek()==EOF,"bad development file");
    auto ref=std::make_unique<Network>("cache/tied");
    auto model=std::make_unique<Target>("cache/tied");
    auto expected=std::make_unique<Scores[]>(2);
    std::cout<<"trial,method,positions,compared,unequal,changed,milliseconds\n"<<std::setprecision(11);
    for(int trial=0;trial<Trials;trial++) {
        int ids[6];
        for(int p=0;p<6;p++)ids[p]=int(prompts[trial][p]);
        State states[4];
        int top[2];
        for(int p=0;p<6;p++) {
            int id=ref->step(ids[p],p,p>=4);
            if(p>=4) {
                top[p-4]=id;
                std::copy_n(ref->logits,V,expected[p-4].data());
            }
        }
        model->forward<4>(ids,0,states,nullptr);
        for(int j=0;j<2;j++) {
            int b=(trial+j)%2+1;
            int y[2];
            auto start=Clock::now();
            if(b==2)model->forward<2>(ids+4,4,states,y);
            else for(int i=0;i<2;i++)model->forward<1>(ids+4+i,4+i,states+i,y+i);
            auto end=Clock::now();
            // The one-row run keeps only its last logits, so check that row and both IDs.
            int different=0,changed=0;
            for(int i=2-b;i<2;i++)for(int k=0;k<V;k++)
                different+=model->logits[i+b-2][k]!=expected[i][k];
            for(int i=0;i<2;i++)changed+=y[i]!=top[i];
            auto ms=std::chrono::duration<double,std::milli>(end-start).count();
            std::cout<<trial<<','<<(b==1?"two_single":"pair")<<",2,"<<b*V<<','
                     <<different<<','<<changed<<','<<ms<<std::endl;
            require(!different && !changed,"AX disagreement");
        }
    }
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
