#pragma once
#include "tensor.hpp"
#include <zlib.h>
#include <numeric>
#include <memory>
constexpr int layers[]={27,26,24};
constexpr size_t chunk=64*576, bytes=48*chunk;
struct Pair{uint8_t a=255,b=255;};
struct Pack{
    char magic[4]={'O','P','Q','1'};
    uint32_t gate_crc[3]={};
    Pair pairs[3][4];
    uint32_t crc=0;
    void save(string path){
        crc=crc32(0,(Bytef*)this,sizeof(*this)-4);
        ofstream out(path,ios::binary);out.write((char*)this,sizeof(*this));out.close();check(bool(out),"write adapter");
    }
    void load(string path){
        ifstream f(path,ios::binary);
        check(bool(f.read((char*)this,sizeof(*this)))&&f.peek()==EOF&&!memcmp(magic,"OPQ1",4)&&
              crc==crc32(0,(Bytef*)this,sizeof(*this)-4),"invalid manifest");
        for(auto& row:pairs)for(auto p:row)check((p.a==255&&p.b==255)||(p.a<p.b&&p.b<48),"invalid pair");
    }
};
static_assert(sizeof(Pack)==44);
struct Gate{
    ggml_tensor *g;
    char *original;
    uint32_t checksum;
    explicit Gate(Model& m,int l):g(tensor(m,"blk."+to_string(layers[l])+".ffn_gate.weight")),original((char*)g->data){
        check(g->type==GGML_TYPE_Q4_K&&g->ne[0]==1024&&g->ne[1]==3072&&g->nb[1]==576&&
              ggml_is_contiguous(g)&&ggml_nbytes(g)==bytes,"layout");
        checksum=crc32(0,(Bytef*)original,bytes);
    }
    void copy(char* out,Pair p){
        memcpy(out,original,bytes);
        if(p.a<48)swap_ranges(out+p.a*chunk,out+(p.a+1)*chunk,out+p.b*chunk);
    }
    void reset(){g->data=original;}
    ~Gate(){reset();}
};
