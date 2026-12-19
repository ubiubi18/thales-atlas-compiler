#include "an.hpp"
using namespace tiny;
int main(int argc,char** argv)try{
    if(argc!=2)throw runtime_error("an_eval MODEL_DIRECTORY");
    string dir=string(argv[1])+"/";
    ifstream input(dir+"inputs.bin",ios::binary);
    auto ids=read<uint8_t>(input,256);
    check(input.peek()==EOF,"wrong input length");
    cout<<"seed,mode,execution,round,elapsed_ms,positions,checked_logits,max_abs_error,rmse,matching_top1\n"<<setprecision(10);
    for(int seed:{101,211,307,419,523}){
        for(string mode:{"dense","small","thales8","even8","thales2","even2"}){
            string base=dir+to_string(seed)+"-"+mode;
            Net q(base+".atn");
            ifstream f(base+".logits",ios::binary);
            auto ref=read<float>(f,256*256);
            check(f.peek()==EOF,"reference length");
            vector<float> got(ref.size());
            const int paths=q.kind+1;
            const char* labels[]={"expanded","packed","local_two"};
            int perms[6][3]={{0,1,2},{2,0,1},{1,2,0},{2,1,0},{0,2,1},{1,0,2}};
            for(int r=-1;r<6;r++)for(int k=0;k<paths;k++){
                int packed=paths==3?perms[max(0,r)][k]:(r+1+k)%paths;
                auto begin=Clock::now();
                for(int i=0;i<256;i++)q.forward(ids[i],i%64,got.data()+256*i,packed);
                auto elapsed=chrono::duration<double,milli>(Clock::now()-begin).count();
                double mx=0,err=0;int hits=0;
                for(size_t i=0;i<got.size();i++){
                    check(isfinite(got[i])&&isfinite(ref[i]),"nonfinite output");
                    double delta=double(got[i])-ref[i];mx=max(mx,abs(delta));err+=delta*delta;
                }
                check(mx<0.001,"logit tolerance");
                for(int i=0;i<256;i++){
                    auto a=got.data()+256*i,b=ref.data()+256*i;
                    hits+=max_element(a,a+256)-a==max_element(b,b+256)-b;
                }
                if(r>=0)cout<<seed<<','<<mode<<','<<labels[packed]<<','<<r<<','<<elapsed
                           <<",256,65536,"<<mx<<','<<sqrt(err/got.size())<<','<<hits<<endl;
            }
        }
        cout.flush();
    }
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
