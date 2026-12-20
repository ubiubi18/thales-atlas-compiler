// Interleaved same-size replay. Give Q3 a layout rearrangement and the atlas
// a second implementation that moves scale multiplication out of the inner loop.
#include "as_replay.hpp"
#include "as_q3.hpp"
using namespace as_cpu;

static vector<float> reference(const string& base) {
    ifstream f(base+".logits",ios::binary);
    auto output=read<float>(f,256*256);
    check(f.peek()==EOF,"logit reference size");
    return output;
}

static void study(const string& dir,int seed,const vector<uint8_t>& input) {
    string q3=dir+"/"+to_string(seed)+"-q3", atlas=dir+"/"+to_string(seed)+"-learned";
    Net a(q3+".atn"),b(atlas+".atn");
    Packed scalar(q3,2,a),shared(atlas,7,b);
    auto begin=Clock::now();
    auto reordered=scalar;
    for(auto& q:reordered.weights) rearrange(q);
    double prepare=chrono::duration<double,milli>(Clock::now()-begin).count();
    auto ref0=reference(q3),ref1=reference(atlas);
    vector<float> out(ref0.size()),direct;
    for(int path=0;path<4;path++) {
        auto& net=path<2 ? a : b;
        auto& packed=path<2 ? (path==0 ? scalar : reordered) : shared;
        for(int i=0;i<8;i++) {
            auto& w=packed.weights[i];
            auto& dense=net.blocks[i/4].w[i%4].dense;
            vector<float> x(w.n),y(w.m);
            for(int j=0;j<w.n;j++) {
                x[j]=1;
                if(path==0) w.scalar<3>(x.data(),y.data());
                if(path==1) planes(w,x.data(),y.data());
                if(path==2) w.projection<2>(x.data(),y.data());
                if(path==3) w.projection<3>(x.data(),y.data());
                for(int r=0;r<w.m;++r) check(y[r]==dense[r*w.n+j],"weight changed");
                x[j]=0;
            }
        }
    }
    const char* labels[]={"q3","planes","all","scale"};
    constexpr int order[]={0,1,3,2};
    for(int r=-1;r<8;++r) for(int j=0;j<4;++j) {
        int path=r<0 ? j : (order[j]+r)%4;
        auto& q=path<2 ? a : b;
        auto& data=path<2 ? (path==0 ? scalar : reordered) : shared;
        auto& ref=path<2 ? ref0 : ref1;
        auto linear=[&](int i,const float* x,float* y) {
            auto& w=data.weights[i];
            switch(path) {
            case 0: w.scalar<3>(x,y); break;
            case 1: planes(w,x,y); break;
            case 2: w.projection<2>(x,y); break;
            default: w.projection<3>(x,y); break;
            }
        };
        begin=Clock::now();
        for(int t=0;t<256;++t) q.forward_with(input[t],t%64,out.data()+256*t,linear);
        double elapsed=chrono::duration<double,milli>(Clock::now()-begin).count();
        if(r<0 && path==0) direct=out;
        if(path<2) check(!memcmp(direct.data(),out.data(),out.size()*sizeof(float)),"Q3 changed");
        double maximum=0;
        int matches=0;
        for(size_t i=0;i<out.size();++i) {
            check(isfinite(ref[i]) && isfinite(out[i]),"nonfinite output");
            maximum=max(maximum,abs(double(out[i])-ref[i]));
        }
        check(maximum<0.001,"logit tolerance");
        for(int i=0;i<256;++i) {
            auto p=out.data()+256*i,z=ref.data()+256*i;
            matches+=max_element(p,p+256)-p==max_element(z,z+256)-z;
        }
        cout<<seed<<','<<r<<','<<j<<','<<labels[path]<<','<<data.bytes<<','
            <<(path==1 ? prepare : 0)<<','<<elapsed<<",256,65536,"<<maximum<<','<<matches<<'\n';
    }
    cout.flush();
}

int main(int argc,char** argv) try {
    check(argc==2,"as_match MODEL_DIRECTORY");
    string dir=argv[1];
    ifstream f(dir+"/inputs.bin",ios::binary);
    auto bytes=read<uint8_t>(f,256);
    check(f.peek()==EOF,"input size");
    cout<<setprecision(10)<<"seed,round,order,path,parameter_bytes,copy_repack_ms,elapsed_ms,"
        "positions,checked_logits,max_abs_error,matching_top1\n";
    for(int seed:{101,211,307,419,523}) study(dir,seed,bytes);
} catch(const exception& e) { cerr<<e.what()<<endl;return 1; }
