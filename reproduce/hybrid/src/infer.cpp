#include "model.hpp"
int main(int argc,char** argv)try {
    require(argc==2,"usage: infer model.tac < prompt_ids");
    Model m(argv[1]);
    vector<int> prompt;int token;
    while(cin>>token){require(token>=0&&token<V,"unknown token");prompt.push_back(token);}
    require(cin.eof()&&prompt.size()<T,"invalid prompt");
    int id=1;Scores scores;
    for(int t=0;t<T;t++){
        m.forward(id,t,scores);
        if(t<int(prompt.size())){id=prompt[t];continue;}
        id=max_element(scores.begin(),scores.end())-scores.begin();
        if(id==1||id==2)break;
        cout<<id<<'\n';
    }
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
