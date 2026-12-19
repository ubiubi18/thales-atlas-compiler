#pragma once
#include "model.hpp"
// Internal test interface from src/llama-model.h at llama.cpp b13467. CPU only.
const vector<pair<string, ggml_tensor *>>& llama_internal_get_tensor_map(const llama_model *);
ggml_tensor *tensor(Model& q,string name){
    for(auto& p:llama_internal_get_tensor_map(q.m))if(p.first==name)return p.second;
    throw runtime_error("missing tensor: "+name);
}
