#include "packed.hpp"
#include <filesystem>
namespace fs=std::filesystem;
using Tokens=vector<int>;
Tokens load(const char* path,int count){
    ifstream f(path);Tokens x(count);
    for(auto& id:x)require((f>>id) && id>=0 && id<V,"invalid token");
    int extra;require(!(f>>extra),"too many tokens");return x;
}
struct Pair {
    string tag;
    string basePath,packedPath;
    Model base;
    Compact packed;
    Tokens answers;
    Pair(const string& name,const string& prefix):
        tag(name),basePath(prefix+"/"+tag+"-Exact.tac"),packedPath("models/"+tag+"-Packed.tac"),
        base(basePath),packed(packedPath){}
    void verify(const Tokens& holdout,const Tokens& fresh){
        auto& a=base.vocab;auto& b=packed.vocab;
        for(int i=0;i<V;i++){
            int u=a.ids[i],v=b.ids[i];
            require(!memcmp(&a.scales[u],&b.scales[v],4),"scale mismatch");
            require(!memcmp(&a.codes[u*D],&b.codes[b.codeId[v]*D],D),"code mismatch");
            Row x,y;a.input(i,x);b.input(i,y);
            require(!memcmp(x.data(),y.data(),sizeof(Row)),"input mismatch");
        }
        Row zero{};
        require(b.greedy(zero)==0,"greedy tie failure");
        int count=0;
        for(auto* seq:{&holdout,&fresh}){
            Scores x,y,full;
            int correct=0;double loss=0;
            for(int i=0;i<int(seq->size());i++){
                int t=i%T,id=t?(*seq)[i-1]:1;
                base.forward(id,t,x);
                auto state=packed.hidden(b,id,t);
                b.output(state,y);
                packed.forward(id,t,full);
                require(!memcmp(full.data(),y.data(),sizeof(Scores)),"full path mismatch");
                for(int j=0;j<V;j++)if(memcmp(&x[j],&y[j],4)){
                    cerr<<"step "<<i<<" token "<<j<<" rows "<<a.ids[j]<<" "<<b.ids[j]<<" code "<<b.codeId[b.ids[j]]<<" old "<<hexfloat<<x[j]<<" new "<<y[j]<<endl;
                    throw runtime_error("logit mismatch");
                }
                int top=max_element(x.begin(),x.end())-x.begin();
                require(first_max(y)==top && b.greedy(state)==top,"argmax mismatch");
                correct+=top==(*seq)[i];
                double total=0;for(float v:y)total+=expf(v-y[top]);
                loss+=log(total)+y[top]-y[(*seq)[i]];
                if(seq==&holdout)answers.push_back(top);
                ++count;
            }
            cout<<tag<<','<<seq->size()<<','<<correct<<','<<setprecision(10)<<exp(loss/seq->size())<<','<<seq->size()*V<<','<<0<<','<<0<<endl;
        }
        cerr<<tag<<" verified "<<V<<" rows, "<<count<<" score vectors and greedy choices\n";
    }
    double pass(int path,const Tokens& seq){
        Tokens pred(seq.size());Scores z;
        auto start=Clock::now();
        for(int i=0;i<int(seq.size());i++){
            int t=i%T,id=t?seq[i-1]:1;
            if(path==3)pred[i]=packed.vocab.greedy(packed.hidden(packed.vocab,id,t));
            else{
                if(path==2)packed.forward(id,t,z);
                else base.forward(id,t,z);
                pred[i]=path==0?int(max_element(z.begin(),z.end())-z.begin()):first_max(z);
            }
        }
        double elapsed=chrono::duration<double>(Clock::now()-start).count();
        require(pred==answers,"timing drift");return elapsed;
    }
};
int main(int argc,char** argv)try{
    require(argc==4,"live original_models holdout.txt fresh.txt");
    auto holdout=load(argv[2],2048),fresh=load(argv[3],4096);
    vector<unique_ptr<Pair>> pairs;
    cout<<"model,positions,correct,perplexity,compared_logits,bit_differences,changed_top1\n";
    for(string tag:{"A","B"}){
        pairs.emplace_back(make_unique<Pair>(tag,argv[1]));
        pairs.back()->verify(holdout,fresh);
    }
    mt19937 gen(810);
    array<int,8> order{0,1,2,3,4,5,6,7};
    array<const char*,4> method{"exact_std","exact_simd","packed_simd","packed_greedy"};
    ofstream samples("results/live_timing.csv"),summary("results/live.csv");
    samples<<"round,model,path,seconds\n"<<setprecision(12);
    summary<<"model,path,bytes,median_tokens_sec,min_tokens_sec,max_tokens_sec\n"<<setprecision(10);
    vector<double> speeds[8];
    for(int r=0;r<=5;r++){
        shuffle(order.begin(),order.end(),gen);
        for(auto k:order){
            auto& m=*pairs[k/4];
            double t=m.pass(k%4,holdout);
            if(!r)continue;
            samples<<r<<','<<m.tag<<','<<method[k%4]<<','<<t<<endl;
            speeds[k].push_back(holdout.size()/t);
        }
    }
    for(int k=0;k<8;k++){
        auto& m=*pairs[k/4];auto& v=speeds[k];sort(v.begin(),v.end());
        auto bytes=fs::file_size(k%4<2?m.basePath:m.packedPath);
        summary<<m.tag<<','<<method[k%4]<<','<<bytes<<','<<v[2]<<','<<v.front()<<','<<v.back()<<endl;
    }
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
