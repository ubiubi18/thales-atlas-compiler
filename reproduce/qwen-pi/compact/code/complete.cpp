// A bounded, offline completion with the same CPU backend as the benchmark.
#include "iq_dispatch.hpp"
#include "dispatch.hpp"
int main(int argc,char** argv)try{
    check(argc==3,"usage: complete MODEL.gguf 'prompt' (1 to 128 tokens)");
    Model q(argv[1]);
#ifdef WITH_HEAD
    init_head(q);
#endif
    auto z=q.prompt(argv[2]);
#ifdef WITH_HEAD
    check(active_head.load()>0,"head kernel inactive");
#endif
    check(iq_active.load()>0,"IQ4_XS kernel inactive");
    check(active.load()>0,"NEON kernel inactive");
    int id=q.top(z);
    for(int k=0;k<64&&!llama_vocab_is_eog(q.v,id);k++){
        char piece[1024];int n=llama_token_to_piece(q.v,id,piece,sizeof(piece),0,false);
        check(n>=0,"token piece");cout.write(piece,n);cout.flush();
        if(k<63)id=q.top(q.forward(&id,1));
    }
    cout<<endl;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
