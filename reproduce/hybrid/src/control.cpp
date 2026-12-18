#include "control.hpp"
constexpr int N=2048;
using Data=array<int,N>;
template<class Table>
double run(Model& m,const Table& tab,const Data& tokens,Data& out){
    Scores z;
    auto start=Clock::now();
    for(int i=0;i<N;i++){
        m.forward(tab,i%T?tokens[i-1]:1,i%T,z);
        out[i]=max_element(z.begin(),z.end())-z.begin();
    }
    return chrono::duration<double>(Clock::now()-start).count();
}
int main(int argc,char** argv)try{
    require(argc==3,"control model.bin tokens");
    FullVocab full(argv[1]);
    ifstream f(argv[2]);Data tokens;
    for(auto& id:tokens)require((f>>id) && id>=0 && id<V,"invalid token");
    array<Model,2> net{Model("models/A-Q8.tac"),Model("models/B-Q4.tac")};
    mt19937 gen(832);
    array<Data,4> refs;array<int,4> order{0,1,2,3};
    cout<<"method,shared,round,seconds,tokens_sec,correct,changed_vs_shared,layout_bytes\n"<<setprecision(10);
    for(int round=0;round<=5;round++){
        shuffle(order.begin(),order.end(),gen);
        for(auto index:order){
            Model& m=net[index/2];Data out;
            double seconds=index%2?run(m,m.vocab,tokens,out):run(m,full,tokens,out);
            if(!round){refs[index]=out;continue;}
            require(refs[index]==out,"timing results diverged");
            int hit=0,delta=0;
            for(int j=0;j<N;j++){hit+=out[j]==tokens[j];delta+=out[j]!=refs[index|1][j];}
            size_t bytes=bodybytes(m.mode)+sizeof(Header)+TokenizerSize+(index%2?VocabSize:V*(D+4));
            cout<<(index<2?"A-Q8":"B-Q4")<<','<<index%2<<','<<round<<','<<seconds<<','<<N/seconds<<','<<hit<<','<<delta<<','<<bytes<<endl;
        }
    }
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
