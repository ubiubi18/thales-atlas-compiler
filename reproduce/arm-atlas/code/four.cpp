// Offline demonstration after the AL build. Accept four prompts, at most 64 tokens each.
#include "batch_common.hpp"
int main(int argc,char** argv)try{
    check(argc==5,"pass four prompts");
    Model q("compact.gguf",nullptr,nullptr,4);
    llama_set_n_threads(q.ctx,2,2);
    Batch b;b.clear();
    int idx[4],pos[4];bool done[4]={};
    array<string,4> answers;
    for(int s=0;s<4;s++){
        auto input=q.tokens(argv[s+1]);
        check(input.size()<=64,"prompt exceeds 64 tokens");
        pos[s]=int(input.size());
        for(int p=0;p<pos[s];p++)b.add(s,p,input[p],p+1==pos[s]);
        idx[s]=b.batch.n_tokens-1;
    }
    for(int step=0;step<32&&b.batch.n_tokens;step++){
        atlas_set_chunk(step&&b.batch.n_tokens>=2?dispatch<3>:nullptr);
        check(!llama_decode(q.ctx,b.batch),"forward");
        b.clear();
        for(int s=0;s<4;s++)if(!done[s]){
            auto* p=llama_get_logits_ith(q.ctx,idx[s]);check(p,"missing logits");
            int id=q.top(p);
            if(llama_vocab_is_eog(q.v,id)){done[s]=true;continue;}
            char buf[1024];int n=llama_token_to_piece(q.v,id,buf,sizeof(buf),0,false);
            check(n>=0,"token piece");answers[s].append(buf,n);
            idx[s]=b.batch.n_tokens;b.add(s,pos[s]++,id,true);
        }
    }
    atlas_set_chunk(nullptr);
    for(int s=0;s<4;s++){
        // Keep control characters out of terminal output.
        for(char& c:answers[s])if((unsigned char)c<32||c==127)c=' ';
        cout<<"["<<s+1<<"] "<<answers[s]<<"\n";
    }
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
