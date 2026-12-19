#include "tensor.hpp"
#include "iq.hpp"
struct Sample {vector<float> gate,down;};
bool collect(ggml_tensor* t,bool ask,void* arg){
    bool gate=!strcmp(t->name,"ffn_norm-24"),down=!strcmp(t->name,"ffn_swiglu-24");
    if(ask)return gate||down;
    if(gate||down){
        auto& sample=*static_cast<Sample*>(arg);
        auto& v=gate?sample.gate:sample.down;
        check(t->type==GGML_TYPE_F32&&ggml_is_contiguous(t)&&t->ne[0]==(gate?1024:3072),"capture");
        v.resize(t->ne[0]);
        ggml_backend_tensor_get(t,v.data(),ggml_nbytes(t)-4*v.size(),4*v.size());
    }
    return true;
}
void probe(ggml_tensor* g,const vector<float>& x,int sample,string name){
    int n=g->ne[0],rows=g->ne[1];
    check(int(x.size())==n&&g->type==GGML_TYPE_IQ4_XS&&g->nb[1]==size_t(n/256*136),"layout");
    auto tr=ggml_get_type_traits_cpu(g->type);
    check(tr->nrows==1&&tr->vec_dot_type==GGML_TYPE_Q8_K,"backend");
    vector<uint8_t> v(n/256*292);
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(),v.data(),n);
    vector<float> ref(rows),out(rows);
    auto run=[&](ggml_vec_dot_t fn,vector<float>& values,int reps){
        auto start=Clock::now();
        for(int r=0;r<reps;r++)for(int i=0;i<rows;i++)
            fn(n,&values[i],0,(char*)g->data+i*g->nb[1],0,v.data(),0,1);
        return ms(start)/reps;
    };
    run(tr->vec_dot,ref,1);run(iq_dot,out,1);
    check(!memcmp(ref.data(),out.data(),4*rows)&&all_of(ref.begin(),ref.end(),[](float f){return isfinite(f);}),"nonidentical output");
    for(int r=0;r<6;r++)for(int j=0;j<2;j++){
        bool local=(sample+r+j)%2;
        double elapsed=run(local?iq_dot:tr->vec_dot,out,10);
        check(!memcmp(ref.data(),out.data(),4*rows),"timing drift");
        cout<<name<<'\t'<<n<<'\t'<<rows<<'\t'<<sample<<'\t'<<r<<'\t'<<local<<'\t'<<elapsed<<endl;
    }
}
int main()try{
    Sample s;Model q("compact.gguf",collect,&s);
    int i=0;
    for(auto prompt:{"Once upon a time","7+2=","The capital of","max(1,7)="}){
        s={};q.prompt(prompt);
        probe(tensor(q,"blk.24.ffn_gate.weight"),s.gate,i,"gate");
        probe(tensor(q,"blk.24.ffn_down.weight"),s.down,i,"down");
        i++;
    }
    cout<<"end"<<endl;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
