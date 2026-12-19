// Time the same causal decoder with independently expanded and directly packed maps.
#include "as_replay.hpp"
using namespace as_cpu;

static const string modes[]={"dense","q4","q3","vq","even","thales","pairs","learned"};

static void trial(const string& directory,int seed,int tag,const vector<uint8_t>& input) {
    string base=directory+"/"+to_string(seed)+"-"+modes[tag];
    Net q(base+".atn");
    check(q.kind==0 && q.d==64 && q.h==128,"expanded model required");
    Packed candidate(base,tag,q);
    ifstream f(base+".logits",ios::binary);
    auto ref=read<float>(f,256*256);
    check(f.peek()==EOF,"incorrect reference size");
    vector<float> out(ref.size());
    const int count=tag==0 ? 1 : tag<4 ? 2 : 4;
    for(int k=1;k<count;k++) candidate.check_columns(q,k-1);
    const int order[]={0,1,3,2};
    const char* phases[]={"expanded","select","tile","all"};
    for(int r=-1;r<8;++r) for(int j=0;j<count;++j) {
        int id=(order[j]+max(0,r))%count;
        string phase=(tag<4 && id==1) ? "packed" : phases[id];
        auto linear=[&](int i,const float* x,float* y) {candidate.weights[i].apply(id-1,x,y);};
        auto start=Clock::now();
        if(id==0) {
            for(int i=0;i<256;++i) q.forward(input[i],i%64,out.data()+256*i,0);
        } else {
            for(int i=0;i<256;++i) q.forward_with(input[i],i%64,out.data()+256*i,linear);
        }
        double elapsed=chrono::duration<double,milli>(Clock::now()-start).count();
        double maximum=0,error=0;
        for(size_t i=0;i<out.size();++i) {
            check(isfinite(ref[i]) && isfinite(out[i]),"nonfinite output");
            double delta=double(out[i])-ref[i];
            maximum=max(maximum,abs(delta));error+=delta*delta;
        }
        check(maximum<0.001,"logit tolerance");
        int matched=0;
        for(int i=0;i<256;++i) {
            auto a=ref.data()+256*i,b=out.data()+256*i;
            matched+=max_element(a,a+256)-a==max_element(b,b+256)-b;
        }
        cout<<seed<<','<<modes[tag]<<','<<r<<','<<j<<','<<phase<<','<<(id ? candidate.bytes : 345344)
            <<','<<elapsed<<",256,65536,"<<maximum<<','<<sqrt(error/out.size())<<','<<matched<<'\n';
    }
    cout.flush();
}

int main(int argc,char** argv) try {
    check(argc==2,"as_eval MODEL_DIRECTORY");
    string directory=argv[1];
    ifstream f(directory+"/inputs.bin",ios::binary);
    auto bytes=read<uint8_t>(f,256);
    check(f.peek()==EOF,"input size");
    cout<<setprecision(10)<<"seed,mode,round,order,path,parameter_bytes,elapsed_ms,positions,"
        "checked_logits,max_abs_error,rmse,matching_top1\n";
    int offset=0;
    for(int seed:{101,211,307,419,523}) {
        for(int i=0;i<8;i++) trial(directory,seed,(i+offset)%8,bytes);
        ++offset;
    }
} catch(const exception& e) { cerr<<e.what()<<endl;return 1; }
