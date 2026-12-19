#pragma once
#include "neighbors.hpp"
#include <random>
vector<Pair> candidates(Gate& gate,int l,string method){
    vector<float> w(3072*1024);
    ggml_get_type_traits(gate.g->type)->to_float(gate.original,w.data(),w.size());
    array<double,48> left{},right{};
    for(int i=0;i<48;i++)for(int j=0;j<64*1024;j++){
        double x=w[64*1024*i+j];(j%1024<512?left:right)[i]+=x*x;
    }
    if(method=="norm"){
        vector<int> order(48);iota(order.begin(),order.end(),0);
        stable_sort(order.begin(),order.end(),[&](int i,int j){return left[i]+right[i]<left[j]+right[j];});
        vector<Pair> all;
        for(int i=0;i<48;i++)for(int j=i+3;j<48;j+=3)
            all.push_back({uint8_t(min(order[i],order[j])),uint8_t(max(order[i],order[j]))});
        mt19937 rng(801+l);shuffle(all.begin(),all.end(),rng);all.resize(24);return all;
    }
    return neighbors(left,right,method);
}
