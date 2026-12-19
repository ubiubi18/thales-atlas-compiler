// Capture the inputs to two full last-layer projections on the reference host.
// This local interchange file includes model weights. Do not publish it.
#include "tensor.hpp"
struct Samples {
    string norm,swiglu;
    vector<float> gate,down;
    int seen=0;
};
bool collect_final(ggml_tensor* t,bool ask,void* arg){
    auto& a=*static_cast<Samples*>(arg);
    bool gate=a.norm==t->name,down=a.swiglu==t->name;
    if(ask)return gate||down;
    if(gate||down){
        auto& dst=gate?a.gate:a.down;
        check(t->type==GGML_TYPE_F32&&ggml_nelements(t)==t->ne[0],"last token capture");
        size_t pos=dst.size();dst.resize(pos+t->ne[0]);
        ggml_backend_tensor_get(t,dst.data()+pos,0,t->ne[0]*sizeof(float));
        a.seen|=gate?1:2;
    }
    return true;
}
int main(int argc,char** argv)try{
    check(argc==3,"extract MODEL OUTPUT");
    Samples a;Model q(argv[1],collect_final,&a,1,true);
    auto layer=to_string(llama_model_n_layer(q.m)-1);
    a.norm="ffn_norm-"+layer;a.swiglu="ffn_swiglu-"+layer;
    for(auto prompt:{"Once upon a time","7+2=","The capital of","max(1,7)="}){
        a.seen=0;q.prompt(prompt);check(a.seen==3,"capture missing");
    }
    ofstream dest(argv[2],ios::binary);
    for(bool gate:{true,false}){
        auto g=tensor(q,"blk."+layer+(gate?".ffn_gate.weight":".ffn_down.weight"));
        auto& data=gate?a.gate:a.down;
        check(ggml_is_contiguous(g)&&g->type==(gate?GGML_TYPE_Q4_K:GGML_TYPE_Q6_K)
              &&int64_t(data.size())==4*g->ne[0],"unexpected layout");
        int32_t shape[]={int32_t(g->ne[0]),int32_t(g->ne[1]),gate?144:210};
        dest.write((char*)shape,sizeof(shape));
        dest.write((char*)data.data(),data.size()*sizeof(float));
        dest.write((char*)g->data,ggml_nbytes(g));
    }
    dest.close();check(bool(dest),"write failed");
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
