#include "packed.hpp"
int main(int argc,char** argv)try{
    require(argc==2,"usage: compact model.tac < prompt_ids");
    Compact m(argv[1]);
    vector<int> prompt;int token;
    while(cin>>token){require(token>=0&&token<V,"unknown token");prompt.push_back(token);}
    require(cin.eof()&&prompt.size()<T,"invalid prompt");
    int id=1;
    for(int t=0;t<T;t++){
        Row x=m.hidden(m.vocab,id,t);
        if(t<int(prompt.size())){id=prompt[t];continue;}
        id=m.vocab.greedy(x);
        if(id==1||id==2)break;
        cout<<id<<'\n';
    }
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
