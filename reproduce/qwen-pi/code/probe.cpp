#include "tensor.hpp"
#include "q6.hpp"
#include "head.hpp"
// Final feed-forward input and final normalized output.
struct Samples{array<float,1024> gate,head;int seen=0;};
bool collect(ggml_tensor* t,bool ask,void* arg){
    bool gate=!strcmp(t->name,"ffn_norm-27"),head=!strcmp(t->name,"result_norm");
    if(ask)return gate||head;
    if(gate||head){
        auto& a=*static_cast<Samples*>(arg);
        check(t->type==GGML_TYPE_F32&&ggml_nelements(t)==1024,"capture");
        ggml_backend_tensor_get(t,gate?a.gate.data():a.head.data(),0,4096);
        a.seen|=gate?1:2;
    }
    return true;
}
void compare(ggml_tensor* g,const float* input,int sample,const string& name){
    check((g->type==GGML_TYPE_Q4_K||g->type==GGML_TYPE_Q6_K)&&g->ne[0]==1024,"matrix");
    auto traits=ggml_get_type_traits_cpu(g->type);
    auto proposed=g->type==GGML_TYPE_Q6_K?fast_six:fast_dot;
    check(traits->vec_dot_type==GGML_TYPE_Q8_K&&traits->nrows==1,"backend layout");
    auto stock=traits->vec_dot;
    if(name=="special"){stock=fast_dot;proposed=head_dot;}
    alignas(64) uint8_t x[4*292];
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(input,x,1024);
    int rows=g->ne[1];vector<float> ref(rows),out(rows);
    auto run=[&](ggml_vec_dot_t fn,vector<float>& values,int count){
        auto t=Clock::now();
        for(int iter=0;iter<count;iter++)for(int i=0;i<rows;i++){
            fn(1024,&values[i],0,(char*)g->data+g->nb[1]*i,0,x,0,1);
        }
        return ms(t)/count;
    };
    run(stock,ref,1);run(proposed,out,1);
    int mismatch=0;float err=0;
    for(int i=0;i<rows;i++){
        check(isfinite(ref[i])&&isfinite(out[i]),"nonfinite output");
        if(memcmp(&ref[i],&out[i],4))mismatch++;
        err=max(err,abs(ref[i]-out[i]));
    }
    cout<<"verify\t"<<name<<'\t'<<sample<<'\t'<<rows<<'\t'<<mismatch<<'\t'<<err<<endl;
    check(!mismatch,"kernel mismatch");
    for(int r=0;r<4;r++){
        for(int j=0;j<2;j++){
            bool use_fast=(sample+r+j)%2;
            double timing=run(use_fast?proposed:stock,out,rows>10000?1:12);
            check(!memcmp(out.data(),ref.data(),4*rows),"timing drift");
            cout<<"time\t"<<name<<'\t'<<sample<<'\t'<<r<<'\t'<<use_fast<<'\t'<<timing<<endl;
        }
    }
}
int main(int argc,char** argv)try{
    check(argc==2||(argc==3&&string(argv[2])=="head"),"probe MODEL [head]");
    Samples a;Model q(argv[1],collect,&a);
    const char* inputs[]={"Once upon a time","7+2=","The capital of","max(1,7)="};
    for(int i=0;i<4;i++){
        a.seen=0;q.prompt(inputs[i]);check(a.seen==3,"capture missing");
        if(argc==3){
            compare(tensor(q,"token_embd.weight"),a.head.data(),i,"special");
            continue;
        }
        auto up=tensor(q,"blk.27.ffn_up.weight");
        check(up->type==GGML_TYPE_Q6_K,"need Q6_K up projection");
        compare(up,a.gate.data(),i,"up");
        compare(tensor(q,"token_embd.weight"),a.head.data(),i,"head");
    }
    cout<<"end"<<endl;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
