#pragma once
#include "llama.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>
using namespace std;
using Clock=chrono::steady_clock;
double ms(Clock::time_point t){return chrono::duration<double,milli>(Clock::now()-t).count();}
void check(bool ok,string s){if(!ok)throw runtime_error(s);}
long mem(string key){
    ifstream f("/proc/self/status");
    for(string line;getline(f,line);) if(line.find(key+":")==0)return stol(line.substr(key.size()+1));
    return -1;
}
struct Example{int task;string text;int y;};
vector<Example> examples(string path,int n){
    ifstream f(path);vector<Example> v;
    for(Example e;f>>e.task>>e.text>>e.y;){
        check(e.task==int(v.size()%4)&&e.y>=0&&e.y<10,"invalid task");v.push_back(e);
    }
    check((int)v.size()==n,"incomplete tasks");return v;
}
struct Model {
    llama_model *m;
    llama_context *ctx;
    const llama_vocab *v;
    int nv;
    array<int,10> digits;
    static llama_context_params cpu_params(int sequences){
        auto cp=llama_context_default_params();
        cp.n_ctx=sequences>1?4096:256;cp.n_batch=cp.n_ubatch=sequences>1?256:128;
        cp.n_threads=2;cp.n_threads_batch=sequences>1?6:2;
        cp.n_seq_max=sequences;
        if(sequences>1)cp.kv_unified=true;
        cp.offload_kqv=false;cp.op_offload=false;cp.no_perf=true;
        return cp;
    }
    Model(const char *path,ggml_backend_sched_eval_callback cb=nullptr,void *ud=nullptr,int sequences=1,bool transfer=false,uint32_t initial_ctx=0){
        llama_log_set([](enum ggml_log_level level,const char* msg,void*){
            if(level>=GGML_LOG_LEVEL_ERROR)cerr<<msg;
        },nullptr);
#ifdef __linux__
        check(ggml_backend_load("./lib/libggml-cpu-armv8.0_1.so"),"CPU backend");
#endif
        llama_backend_init();
        auto mp=llama_model_default_params();
        ggml_backend_dev_t devs[]={nullptr};
        mp.devices=devs;mp.n_gpu_layers=0;mp.use_extra_bufts=false;
        m=llama_model_load_from_file(path,mp);check(m,"model load");
        v=llama_model_get_vocab(m);nv=llama_vocab_n_tokens(v);
        int layers=llama_model_n_layer(m),width=llama_model_n_embd(m);
        check((layers==28&&width==1024)||(transfer&&((layers==28&&width==2048)||
              (layers==36&&width==2560))),"wrong architecture");
        for(int i=0;i<10;i++){
            auto a=tokens(to_string(i));check(a.size()==1,"digit split");digits[i]=a[0];
        }
        auto cp=cpu_params(sequences);
        if(initial_ctx)cp.n_ctx=initial_ctx;
        cp.cb_eval=cb;cp.cb_eval_user_data=ud;
        ctx=llama_init_from_model(m,cp);
        check(ctx&&llama_n_threads(ctx)==2,"context init");
    }
    ~Model(){llama_free(ctx);llama_model_free(m);llama_backend_free();}
    vector<int> tokens(string s){
        vector<int> a(128);int n=llama_tokenize(v,s.data(),s.size(),a.data(),a.size(),false,false);
        check(n>0&&n<=128,"token count");a.resize(n);return a;
    }
    float* forward(int* a,int n){
        check(llama_decode(ctx,llama_batch_get_one(a,n))==0,"decode failed");
        auto z=llama_get_logits_ith(ctx,-1);check(z,"missing logits");return z;
    }
    float* prompt(string s){
        llama_memory_clear(llama_get_memory(ctx),false);auto a=tokens(s);return forward(a.data(),a.size());
    }
    int top(float* z){return int(max_element(z,z+nv)-z);}
    void generate(int rep,string s="Once upon a time, in a small village near the sea,"){
        auto t=Clock::now();
        llama_memory_clear(llama_get_memory(ctx),false);auto a=tokens(s);
        int next=top(forward(a.data(),a.size()));
        double first=ms(t);auto d=Clock::now();
        string result;int n=0;
        while(n<24&&!llama_vocab_is_eog(v,next)){
            char buf[1024];int k=llama_token_to_piece(v,next,buf,sizeof(buf),0,false);
            check(k>=0,"piece size");result.append(buf,k);n++;
            if(n<24) next=top(forward(&next,1));
        }
        double dec=ms(d),total=ms(t);check(n>1,"early end");
        for(auto& c:result)if(c=='\t'||c=='\n'||c=='\r')c=' ';
        cout<<"gen\t"<<rep<<'\t'<<a.size()<<'\t'<<n<<'\t'<<first<<'\t'<<dec<<'\t'<<total<<'\t'
            <<1000*(n-1)/dec<<'\t'<<1000*n/total<<'\t'<<mem("VmHWM")<<'\t'<<result<<endl;
    }
    template<typename Select>
    void score(const vector<Example>& data,Select select){
        int i=0;
        for(auto e:data){
            auto t=Clock::now();select(e.task);double sw=ms(t);
            float* z=prompt(e.text);int p=top(z);double latency=ms(t);
            int k=int(max_element(digits.begin(),digits.end(),[&](int a,int b){return z[a]<z[b];})-digits.begin());
            double sum=0;for(int j=0;j<nv;j++)sum+=exp(double(z[j]-z[p]));
            double loss=log(sum)+z[p]-z[digits[e.y]];check(isfinite(loss),"nonfinite loss");
            cout<<"test\t"<<i++<<'\t'<<e.task<<'\t'<<e.text<<'\t'<<e.y<<'\t'<<p<<'\t'<<k<<'\t'
                <<(p==digits[e.y])<<'\t'<<loss<<'\t'<<sw<<'\t'<<latency<<'\t'<<mem("VmHWM")<<endl;
        }
    }
};
