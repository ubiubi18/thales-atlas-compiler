#include "model.hpp"
uint32_t integer(istream& f){
    uint32_t n;check(bool(f.read((char*)&n,4)),"record");return n;
}
string text(istream& f){
    auto n=integer(f);check(n>0&&n<1000000,"text length");string s(n,' ');
    check(bool(f.read(s.data(),n)),"input");return s;
}
int main(int argc,char** argv)try{
    check(argc==2,"mmlu MODEL");
    llama_log_set([](enum ggml_log_level level,const char* msg,void*){
        if(level>=GGML_LOG_LEVEL_ERROR)cerr<<msg;
    },nullptr);
    llama_backend_init();
    auto mp=llama_model_default_params();mp.n_gpu_layers=99;
    auto model=llama_model_load_from_file(argv[1],mp);check(model,"load");
    auto cp=llama_context_default_params();
    cp.n_ctx=8192;cp.n_batch=cp.n_ubatch=512;cp.n_threads=cp.n_threads_batch=4;
    auto ctx=llama_init_from_model(model,cp);check(ctx,"context");
    auto v=llama_model_get_vocab(model);auto memory=llama_get_memory(ctx);
    auto encode=[&](string s){
        vector<int> tok(s.size()+8);
        int n=llama_tokenize(v,s.data(),s.size(),tok.data(),tok.size(),false,false);
        check(n>0,"encoding");tok.resize(n);return tok;
    };
    auto decode=[&](vector<int>& tok){
        for(int i=0;i<int(tok.size());i+=512){
            check(!llama_decode(ctx,llama_batch_get_one(tok.data()+i,min(512,int(tok.size())-i))),"decode");
        }
        auto z=llama_get_logits_ith(ctx,-1);check(z,"no logits");return z;
    };
    array<int,4> answers{};
    for(int j=0;j<4;j++){
        auto tok=encode(string(" ")+char('A'+j));check(tok.size()==1,"choice token");answers[j]=tok[0];
    }
    ifstream f("mmlu.bin",ios::binary);
    cout<<"subject,index,correct,nll,prefix_tokens,query_tokens\n"<<setprecision(9);
    auto start=Clock::now();
    for(int g=0;g<57;g++){
        string subject=text(f);auto prefix=encode(text(f));
        llama_memory_clear(memory,false);decode(prefix);
        for(int i=0;i<20;i++){
            int index=integer(f),y=integer(f);check(y>=0&&y<4,"label");auto q=encode(text(f));
            check(q.size()+prefix.size()<=8192,"context overflow");
            if(i)check(llama_memory_seq_rm(memory,0,prefix.size(),-1),"clear suffix");
            check(llama_memory_seq_pos_max(memory,0)==int(prefix.size())-1,"prefix position");
            auto z=decode(q);int k=0;
            for(int j=1;j<4;j++)if(z[answers[j]]>z[answers[k]])k=j;
            double sum=0;for(int a:answers)sum+=exp(double(z[a]-z[answers[k]]));
            double nll=log(sum)+z[answers[k]]-z[answers[y]];check(isfinite(nll),"choice loss");
            cout<<subject<<','<<index<<','<<(k==y)<<','<<nll<<','<<prefix.size()<<','<<q.size()<<'\n';
        }
        cout.flush();
        if(g==0||g%10==9||g==56)cerr<<"subjects "<<g+1<<" elapsed s "<<ms(start)/1000<<endl;
    }
    check(f.peek()==EOF,"trailing input");
    llama_free(ctx);llama_model_free(model);llama_backend_free();
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
