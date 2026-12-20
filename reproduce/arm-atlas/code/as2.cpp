// Single-thread causal replay and held-out scoring. The test run needs only
// the compact files and byte stream. Expanded weights are for verification only.
#include "as2_checks.hpp"
#include <memory>

namespace as2 {
constexpr int inputs=2048, test_size=1291968;
constexpr int seeds[]={101,211,307,419,523};
struct Method { int tag; Path path; };
constexpr Method methods[]={{0,planes},{0,lookup32},{0,dynamic8},{1,lookup32},{1,dynamic8},
                            {2,lookup32},{2,dynamic8},{3,lookup32},{3,dynamic8}};

template<typename T> vector<T> file(const string& path,int n) {
    ifstream f(path,ios::binary);
    auto a=read<T>(f,n);
    check(f.peek()==EOF,"unexpected fixture length");
    return a;
}

struct Runner {
    array<unique_ptr<Model>,4> models;
    array<double,4> load_ms{};
    array<string,4> bases;
    vector<float> out=vector<float>(inputs*256);
    int seed;
    Runner(const string& dir,int s):seed(s) {
        for(int i=0;i<4;i++) {
            bases[i]=dir+"/"+to_string(seed)+"-"+names[i];
            auto begin=Clock::now();
            models[i]=make_unique<Model>(bases[i],i);
            load_ms[i]=chrono::duration<double,milli>(Clock::now()-begin).count();
        }
    }

    double run(Method m,const uint8_t* src,int n) {
        auto& model=*models[m.tag];
        auto begin=Clock::now();
        for(int i=0;i<n;i++) model.forward(src[i],i%64,out.data()+256*i,m.path);
        return chrono::duration<double,milli>(Clock::now()-begin).count();
    }

    void benchmark(const vector<uint8_t>& input) {
        array<vector<float>,4> ref;
        array<vector<float>,9> warm;
        array<double,4> weights;
        for(int i=0;i<4;i++) {
            weights[i]=verify(*models[i],bases[i],i);
            ref[i]=file<float>(bases[i]+".logits",256*256);
        }
        // Nine rotated orders followed by all nine reversals.
        constexpr int sequence[]={0,1,8,2,7,3,6,4,5};
        for(int r=-1;r<18;r++) for(int j=0;j<9;j++) {
            int k=r<0 ? j : (sequence[r>=9 ? 8-j : j]+r)%9;
            Method m=methods[k];
            int tag=m.tag;
            double elapsed=run(m,input.data(),inputs);
            if(r<0) warm[k]=out;
            check(!memcmp(out.data(),warm[k].data(),out.size()*sizeof(float)),"nonrepeatable logits");
            if(k==1) check(!memcmp(out.data(),warm[0].data(),out.size()*sizeof(float)),"Q3 arithmetic drift");
            double error=0;
            int matches=0;
            for(size_t i=0;i<ref[tag].size();i++) {
                check(isfinite(ref[tag][i]) && isfinite(out[i]),"nonfinite output");
                error=max(error,abs(double(out[i])-ref[tag][i]));
            }
            if(m.path!=dynamic8) check(error<.001,"FP32 reference mismatch");
            for(int i=0;i<256;i++) {
                auto p=out.data()+256*i,q=ref[tag].data()+256*i;
                matches+=max_element(p,p+256)-p==max_element(q,q+256)-q;
            }
            cout<<seed<<','<<r<<','<<j<<','<<names[tag]<<','<<paths[m.path]<<','<<file_size<<','
                <<models[tag]->bytes<<','<<load_ms[tag]<<','<<models[tag]->repack<<','
                <<elapsed<<','<<inputs<<','<<weights[tag]<<','<<error<<','<<matches<<'\n';
        }
        cout.flush();
    }

    void score(const vector<uint8_t>& input) {
        // The two FP32 Q3 implementations have identical arithmetic. Score lookup once.
        struct Result { double loss=0,ms=0; int hits=0; };
        array<Result,8> results;
        int block=0;
        for(int offset=0;offset<test_size;offset+=inputs,block++) {
            int n=min(inputs,test_size-offset);
            check(n%64==0,"partial test window");
            for(int j=0;j<8;j++) {
                int k=(block+j)%8;
                auto& row=results[k];
                row.ms+=run(methods[k+1],input.data()+offset,n);
                for(int i=0;i<n;i++) {
                    const float* p=out.data()+i*256;
                    auto top=max_element(p,p+256);
                    int target=input[offset+i+1];
                    row.hits+=top-p==target;
                    double z=0;
                    for(int t=0;t<256;t++) z+=exp(double(p[t])-*top);
                    row.loss+=log(z)+double(*top)-p[target];
                }
            }
        }
        for(int k=0;k<8;k++) {
            const auto& m=methods[k+1];
            auto& row=results[k];
            check(isfinite(row.loss) && row.loss>0 && row.ms>0,"invalid score");
            cout<<seed<<','<<names[m.tag]<<','<<paths[m.path]<<','<<file_size<<','<<test_size<<','
                <<row.hits<<','<<row.loss/(test_size*log(2.))<<','<<row.ms<<','<<block<<'\n';
        }
        cout.flush();
    }
};
} // namespace as2

int main(int argc,char** argv) try {
    using namespace as2;
    check(argc==3,"as2 bench|score PRIVATE_FOLDER");
    string action=argv[1],dir=argv[2];
    check(action=="bench" || action=="score","invalid action");
    bool bench=action=="bench";
    auto data=file<uint8_t>(dir+(bench ? "/validation.bin" : "/test.bin"),bench ? inputs : test_size+1);
    cout<<setprecision(12);
    if(bench) cout<<"seed,round,order,mode,path,file_bytes,parameter_bytes,load_ms,repack_ms,"
                    "elapsed_ms,positions,max_weight_error,max_logit_error,matching_top1\n";
    else cout<<"seed,mode,path,file_bytes,positions,hits,bpb,elapsed_ms,blocks\n";
    for(int seed:seeds) {
        Runner runner(dir,seed);
        if(bench) runner.benchmark(data);
        else runner.score(data);
    }
} catch(const std::exception& e) {std::cerr<<e.what()<<std::endl;return 1;}
