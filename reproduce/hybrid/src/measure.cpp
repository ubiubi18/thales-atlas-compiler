#include "model.hpp"
#include "llama.h"
#include <filesystem>
using Prompts=vector<array<int,T>>;
struct Stats{
    int correct=0,same=0;
    double loss=0;
};
struct Live {
    string name;
    size_t bytes;
    llama_model* model=nullptr;
    llama_context* ctx=nullptr;
    unique_ptr<Model> tac;
    vector<int> saved;
    vector<double> samples;
    Stats score;
    ~Live(){if(ctx)llama_free(ctx);if(model)llama_model_free(model);}
    void load(const char* path) {
        if(filesystem::path(path).extension()==".tac") {
            name=filesystem::path(path).stem().string();
            bytes=filesystem::file_size(path);
            tac=make_unique<Model>(path);
            return;
        }
        name=filesystem::path(path).stem().extension().string().substr(1);
        bytes=filesystem::file_size(path);
        auto mp=llama_model_default_params();
        ggml_backend_dev_t devices[]={nullptr};
        mp.devices=devices;mp.n_gpu_layers=0;
        model=llama_model_load_from_file(path,mp);
        if(!model)throw runtime_error("cannot load "+name);
        auto vocab=llama_model_get_vocab(model);
        if(llama_vocab_n_tokens(vocab)!=V || llama_vocab_bos(vocab)!=1)throw runtime_error("incompatible vocab");
        auto cp=llama_context_default_params();
        cp.n_ctx=T;cp.n_batch=1;cp.n_ubatch=1;cp.n_threads=1;cp.n_threads_batch=1;
        cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;
        cp.offload_kqv=false;cp.op_offload=false;cp.no_perf=true;
        cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
        ctx=llama_init_from_model(model,cp);
        if(!ctx||llama_n_threads(ctx)!=1)throw runtime_error("cannot initialize context");
    }
    double pass(const Prompts& prompts,const vector<int>* ref,bool accuracy,ostream* stories=nullptr){
        vector<int> ids(prompts.size()*T);
        Scores tmp;
        auto start=Clock::now();
        for(size_t i=0;i<prompts.size();i++){
            Stats part;
            if(ctx)llama_memory_clear(llama_get_memory(ctx),false);
            for(int t=0;t<T;t++){
                int token=t?prompts[i][t-1]:1;
                const float* z;
                if(tac){tac->forward(token,t,tmp);z=tmp.data();}
                else{
                    auto b=llama_batch_get_one(&token,1);
                    require(llama_decode(ctx,b)==0,"decode failed");
                    z=llama_get_logits_ith(ctx,-1);
                }
                size_t k=i*T+t;
                int top=int(max_element(z,z+V)-z);
                ids[k]=top;
                if(accuracy){
                    double total=0;
                    for(int j=0;j<V;j++)total+=expf(z[j]-z[top]);
                    part.loss+=log(total)+z[top]-z[prompts[i][t]];
                    part.correct+=top==prompts[i][t];
                    part.same+=!ref || top==(*ref)[k];
                }
            }
            if(accuracy){
                *stories<<name<<','<<i<<','<<part.correct<<','<<part.same<<','<<setprecision(12)<<part.loss<<'\n';
                score.correct+=part.correct;score.loss+=part.loss;score.same+=part.same;
            }
        }
        double elapsed=chrono::duration<double>(Clock::now()-start).count();
        if(accuracy)saved=std::move(ids);
        else require(saved==ids,"prediction drift");
        return elapsed;
    }
};
int main(int argc,char** argv)try{
    require(argc>=6,"measure inputs.txt count rounds output_prefix F32.gguf other_models...");
    int n=stoi(argv[2]),rounds=stoi(argv[3]);
    string prefix=argv[4];Prompts prompts(n);ifstream s(argv[1]);
    for(auto& row:prompts)for(int& x:row)require((s>>x)&&x>=0&&x<V,"invalid token");
    int extra;require(!(s>>extra),"extra inputs");
    llama_log_set([](enum ggml_log_level level,const char* msg,void*){if(level==GGML_LOG_LEVEL_ERROR)cerr<<msg;},nullptr);
    llama_backend_init();
    vector<unique_ptr<Live>> all;
    for(int i=5;i<argc;i++){auto a=make_unique<Live>();a->load(argv[i]);all.push_back(std::move(a));}
    require(all[0]->name=="F32","reference must be GGUF F32");
    ofstream traces(prefix+"_per_story.csv"),raw(prefix+"_timing.csv");
    traces<<"method,story,correct,agreement,total_loss\n";
    raw<<"round,method,seconds\n";
    for(auto& a:all){
        double t=a->pass(prompts,&all.front()->saved!=&a->saved?&all.front()->saved:nullptr,true,&traces);
        cerr<<a->name<<" "<<a->score.correct<<"/"<<n*T<<" ppl "<<exp(a->score.loss/(n*T))<<" quality pass "<<t<<"s\n";
        traces.flush();
    }
    mt19937 gen(408);vector<int> order(all.size());iota(order.begin(),order.end(),0);
    for(int r=1;r<=rounds;r++){
        shuffle(order.begin(),order.end(),gen);
        for(int i:order){
            auto& a=all[i];double t=a->pass(prompts,nullptr,false);a->samples.push_back(t);
            raw<<r<<','<<a->name<<','<<setprecision(12)<<t<<endl;
        }
        cerr<<"round "<<r<<" complete\n";
    }
    ofstream out(prefix+".csv");
    out<<"method,bytes,tokens,correct,accuracy_pct,same_as_fp32,perplexity,median_tokens_sec,min_tokens_sec,max_tokens_sec\n"<<setprecision(10);
    for(auto& a:all){
        double count=n*T;auto& sc=a->score;
        out<<a->name<<','<<a->bytes<<','<<n*T<<','<<sc.correct<<','<<100*sc.correct/count<<','<<sc.same<<','<<exp(sc.loss/count);
        auto& times=a->samples;
        if(rounds){sort(times.begin(),times.end());out<<','<<count/times[rounds/2]<<','<<count/times.back()<<','<<count/times[0];}
        else out<<",,,";
        out<<'\n';
    }
    all.clear();llama_backend_free();
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
