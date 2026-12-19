#pragma once
#include "candidates.hpp"
#include "tile.hpp"
using Chunk=void(*)(const void*,const void*,void*,int,int,int,int,int,int);
extern "C" void atlas_set_chunk(Chunk fn);
static atomic<long> chunks{0},shared{0};
static bool verify=false;
template<int mode>
void dispatch(const void* weights,const void* input,void* output,int width,int rows,
              int first,int end,int from,int until){
    const auto* w=(const uint8_t*)weights;
    const auto* x=(const uint8_t*)input;
    auto* y=(float*)output;
    if(verify)chunks.fetch_add(1,memory_order_relaxed);
    for(int t=from;t<until;){
        if constexpr(mode==1){
#ifdef __ARM_FEATURE_DOTPROD
            auto fn=alternatives::dot<2,0,false>;
#else
            auto fn=iq_dot;
#endif
            for(int i=first;i<end;i++)
                fn(width,y+t*rows+i,0,w+i*(width/256*136),0,x+t*(width/256*292),0,1);
            ++t;
        }else if(mode==3&&until-t>=4){
            tile<4>(width,rows,w,x,y,first,end,t);t+=4;
            if(verify)shared.fetch_add(1,memory_order_relaxed);
        }else if(mode==3&&until-t>=2){
            tile<2>(width,rows,w,x,y,first,end,t);t+=2;
            if(verify)shared.fetch_add(1,memory_order_relaxed);
        }else{
            tile<1>(width,rows,w,x,y,first,end,t);++t;
        }
    }
}
struct Batch{
    llama_batch batch;
    explicit Batch(int ids=1):batch(llama_batch_init(256,0,ids)){}
    void clear(){batch.n_tokens=0;}
    void add(int seq,int pos,int tok,bool last){
        int i=batch.n_tokens++;check(i<256,"batch overflow");
        batch.token[i]=tok;batch.pos[i]=pos;batch.n_seq_id[i]=1;batch.seq_id[i][0]=seq;batch.logits[i]=last;
    }
    ~Batch(){llama_batch_free(batch);}
};
