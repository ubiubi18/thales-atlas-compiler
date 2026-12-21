// clang++ -O3 -std=c++17 -mcpu=apple-m1 timing.cpp -o timing
// Run from the poem folder after "python3 model.py". Uses only the supplied weights.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
using Pair=std::array<int,2>;
using Row=std::array<int,4>;
using Raw=std::array<Row,6>;
using Scores=std::array<int,6>;
struct Cue {Row x;int bonus;};
struct Packed{Pair p[2];int mul[6];};
Packed compile(const Raw& w){
    Packed p{};
    for(int k=0;k<6;k++){
        int id=k/3,j=2*id;
        int a=w[k][j],b=w[k][j+1],m=std::gcd(a,b);
        if(m==0||w[k][2-j]||w[k][3-j])throw std::runtime_error("invalid arrow");
        Pair u={a/m,b/m};
        if(k%3==0)p.p[id]=u;
        if(p.p[id]!=u)throw std::runtime_error("direction differs");
        p.mul[k]=m;
    }
    return p;
}
inline Scores direct(const Raw& w,const Cue& c){
    Scores out;
    for(int i=0;i<6;i++) {
        int j=(i/3)*2;
        out[i]=c.x[j]*w[i][j]+c.x[j+1]*w[i][j+1];
    }
    return out;
}
inline Scores shared(const Packed& p,const Cue& c){
    Scores out;
    for(int g=0;g<2;g++){
        int z=c.x[2*g]*p.p[g][0]+c.x[2*g+1]*p.p[g][1];
        for(int i=g*3;i<g*3+3;++i)out[i]=p.mul[i]*z;
    }
    return out;
}
inline int pick(Scores& out,int bonus){
    if(bonus<6)out[bonus]+=25;
    return int(std::max_element(out.begin(),out.end())-out.begin());
}
volatile uint64_t proof;
template<bool reuse> __attribute__((noinline))
double run(const Raw& w,const Packed& p,const std::vector<Cue>& cues){
    auto start=std::chrono::steady_clock::now();
    uint64_t hash=0;
    for(const auto& c:cues){
        Scores s=reuse?shared(p,c):direct(w,c);
        int k=pick(s,c.bonus);
        hash+=uint64_t(k)*512+s[k];
    }
    proof=hash;
    return std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-start).count()/cues.size();
}
int main(){
    Raw w;
    std::ifstream f("weights.i32",std::ios::binary);
    if(!f.read(reinterpret_cast<char*>(&w),sizeof(w))||f.peek()!=EOF)throw std::runtime_error("weight size");
    Packed p=compile(w);
    std::vector<Cue> tests;
    for(int x=0;x<=8;x++)for(int y=0;y<=1;y++)for(int z=0;z<=8;z++)for(int a=0;a<=1-y;a++)for(int bonus=0;bonus<7;bonus++){
        Cue c={{x,y,z,a},bonus};
        Scores one=direct(w,c),two=shared(p,c);
        if(one!=two||pick(one,bonus)!=pick(two,bonus)||one!=two)throw std::runtime_error("different result");
        tests.push_back(c);
    }
    std::mt19937 gen(277);
    std::vector<Cue> regular={{{2,1,0,0},1},{{2,1,0,0},2},{{2,1,0,0},0},{{0,0,2,1},5}};
    std::cout<<"panel,pair,first,direct_ns,reuse_ns,verified_prompts,scored_per_run\n";
    for(bool varied:{false,true}){
        auto& src=varied?tests:regular;
        std::vector<Cue> inputs(524288);
        for(auto& c:inputs)c=src[gen()%src.size()];
        for(int i=-2;i<32;i++){
            double v[2];uint64_t h[2];
            for(int j=0;j<2;j++){
                int k=(i+j+2)%2;
                v[k]=k?run<true>(w,p,inputs):run<false>(w,p,inputs);
                h[k]=proof;
            }
            if(h[0]!=h[1])throw std::runtime_error("checksum");
            if(i>=0)std::cout<<(varied?"varied":"poem")<<","<<i<<","<<(i%2?"reuse":"direct")<<","<<v[0]<<","<<v[1]<<","<<tests.size()<<","<<inputs.size()<<"\n";
        }
    }
}
