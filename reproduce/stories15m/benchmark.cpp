// CPU evaluation for the specific legacy stories15M.bin data layout.
#include "matrix.hpp"
constexpr int L=6,F=768,HD=48,T=64;
#include "reserved.hpp"
constexpr int N=32;
constexpr size_t FILE_BYTES=60816028;
using Prompts=array<array<int,T>,N>;
using Predictions=array<int,N*T>;
void normalize(Row& x,const float* w) {
    float a=1.f/sqrtf(cblas_sdot(D,x.data(),1,x.data(),1)/D+1e-5f);
    for(int j=0;j<D;j++)x[j]*=a*w[j];
}
struct Transformer {
    Floats weights;
    const float *emb,*an,*wq,*wk,*wv,*wo,*fn,*gate,*down,*up,*last;
    vector<Row> keys,values;
    float cs[T][HD/2],sn[T][HD/2];
    explicit Transformer(const char* path):weights((FILE_BYTES-28)/4),keys(L*T),values(L*T) {
        ifstream file(path,ios::binary);
        int h[7];int required[7]={D,F,L,6,6,V,256};
        file.read((char*)h,28);file.read((char*)weights.data(),FILE_BYTES-28);
        if(!file || file.peek()!=EOF || !equal(h,h+7,required))throw runtime_error("invalid stories15M.bin");
        auto p=weights.data();
        auto take=[&](int size){auto start=p;p+=size;return start;};
        emb=take(V*D);an=take(L*D);wq=take(L*D*D);wk=take(L*D*D);wv=take(L*D*D);wo=take(L*D*D);
        fn=take(L*D);gate=take(L*D*F);down=take(L*D*F);up=take(L*D*F);last=take(D);
        assert(p+256*HD==weights.data()+weights.size());
        for(int t=0;t<T;t++)for(int j=0;j<HD/2;j++){
            float a=t/powf(10000.f,2.f*j/HD);cs[t][j]=cosf(a);sn[t][j]=sinf(a);
        }
    }
    void rotate(Row& x,int pos)const {
        for(int i=0;i<D;i+=2){
            int j=i%HD/2;float u=x[i],v=x[i+1];
            x[i]=cs[pos][j]*u-sn[pos][j]*v;x[i+1]=sn[pos][j]*u+cs[pos][j]*v;
        }
    }
    void forward(const Matrix& table,int id,int t,Scores& z) {
        Row x,q,y,r;array<float,F> g,u;
        table.input(id,x);
        for(int l=0;l<L;l++) {
            y=x;normalize(y,an+l*D);
            Row* k=keys.data()+l*T;Row* v=values.data()+l*T;
            mv(wq+l*D*D,y.data(),q.data(),D,D);
            mv(wk+l*D*D,y.data(),k[t].data(),D,D);
            mv(wv+l*D*D,y.data(),v[t].data(),D,D);
            rotate(q,t);rotate(k[t],t);
            r.fill(0);
            for(int j=0;j<D;j+=HD) {
                float att[T];float peak=-INFINITY,total=0;
                for(int s=0;s<=t;s++){
                    att[s]=cblas_sdot(HD,&q[j],1,&k[s][j],1)/sqrtf(HD);peak=max(peak,att[s]);
                }
                for(int s=0;s<=t;s++){att[s]=expf(att[s]-peak);total+=att[s];}
                for(int s=0;s<=t;s++) {
                    float coeff=att[s]/total;
                    for(int i=j;i<j+HD;i++)r[i]+=coeff*v[s][i];
                }
            }
            mv(wo+l*D*D,r.data(),y.data(),D,D);
            for(int i=0;i<D;i++)x[i]+=y[i];
            y=x;normalize(y,fn+l*D);
            mv(gate+l*D*F,y.data(),g.data(),F,D);
            mv(up+l*D*F,y.data(),u.data(),F,D);
            for(int i=0;i<F;i++)g[i]=u[i]*g[i]/(1+expf(-g[i]));
            mv(down+l*D*F,g.data(),y.data(),D,F);
            for(int i=0;i<D;i++)x[i]+=y[i];
        }
        normalize(x,last);table.output(x,z);
    }
};
struct Result {
    string name;
    unique_ptr<Matrix> tab;
    double setup=0,error=0,loss=0;
    int hits=0,agree=0;
    vector<double> samples;
};
double test(Transformer& net,const Matrix& tab,const Prompts& prompts,Predictions& pred,Result* metrics=nullptr,const Predictions* reference=nullptr) {
    auto start=Clock::now();
    Scores z;
    for(int i=0;i<N;i++)for(int t=0;t<T;t++){
        int id=t?prompts[i][t-1]:1;
        net.forward(tab,id,t,z);
        int k=i*T+t;
        pred[k]=int(max_element(z.begin(),z.end())-z.begin());
        if(metrics) {
            double total=0;float best=z[pred[k]];
            for(float v:z) total+=expf(v-best);
            metrics->loss+=log(total)+best-z[prompts[i][t]];
            metrics->hits+=pred[k]==prompts[i][t];
            metrics->agree+=!reference||pred[k]==(*reference)[k];
        }
    }
    return chrono::duration<double>(Clock::now()-start).count();
}
int main(int argc,char** argv)try {
    if(argc!=4)throw runtime_error("usage: benchmark stories15M.bin holdout.txt counts.txt");
    Transformer net(argv[1]);Prompts inputs;ifstream source(argv[2]);
    for(auto& row:inputs)for(auto& x:row)if(!(source>>x)||x<0||x>=V)throw runtime_error("invalid tokens");
    vector<Result> results;
    auto add=[&](string name,auto construct){
        auto start=Clock::now();auto tab=construct();
        double setup=chrono::duration<double>(Clock::now()-start).count();
        double e=0,norm=0;
        for(int i=0;i<V;i++) {
            Row x;tab->input(i,x);
            for(int j=0;j<D;j++){
                double v=net.emb[i*D+j];norm+=v*v;e+=(x[j]-v)*(x[j]-v);
            }
        }
        cerr<<name<<" "<<tab->bytes()<<" bytes setup "<<setup<<" s relative error "<<sqrt(e/norm)<<"\n";
        Result r;r.name=name;r.tab=std::move(tab);r.setup=setup;r.error=sqrt(e/norm);
        results.push_back(std::move(r));
    };
    add("FP32",[&]{return make_unique<Direct>(net.emb,false,false);});
    add("Q8",[&]{return make_unique<Direct>(net.emb,true,false);});
    add("SharedQ8",[&]{return make_unique<Direct>(net.emb,true,true);});
    for(bool full:{false,true}) {
        ifstream counts(argv[3]);
        add(full?"Reserved48Q8":"Reserved12Q8",[&]{return make_unique<Priority>(net.emb,counts,full);});
    }
    Predictions reference{},actual{},q8{};
    bool q8_identical=false;
    ofstream out("predictions.csv");out<<"method,story,position,target,predicted,reference\n";
    for(auto& r:results) {
        test(net,*r.tab,inputs,actual,&r,&r==&results.front()?nullptr:&reference);
        if(&r==&results.front())reference=actual;
        if(r.name=="Q8") q8=actual;
        if(r.name=="SharedQ8") q8_identical=(actual==q8);
        for(int k=0;k<N*T;k++)out<<r.name<<','<<k/T<<','<<k%T<<','<<inputs[k/T][k%T]<<','<<actual[k]<<','<<reference[k]<<'\n';
        cerr<<r.name<<" correct "<<r.hits<<" agree "<<r.agree<<" perplexity "<<exp(r.loss/(N*T))<<"\n";
    }
    cerr<<"SharedQ8 predictions identical to Q8: "<<boolalpha<<q8_identical<<"\n";
    // Probe the vocabulary scoring path against direct products of decoded rows.
    Row probe;for(int j=0;j<D;j++)probe[j]=float(j%23-11)/11;
    for(auto& r:results){
        Scores z;r.tab->output(probe,z);
        double maxerr=0;
        for(int i=0;i<V;i++){
            Row row;r.tab->input(i,row);
            double dot=inner_product(row.begin(),row.end(),probe.begin(),0.);
            maxerr=max(maxerr,abs(dot-z[i]));
        }
        cerr<<r.name<<" max score delta "<<maxerr<<"\n";
        assert(maxerr<(r.name.find("Q8")!=string::npos?.03:1.e-4));
    }
    ofstream raw("story_times.csv");raw<<"round,method,seconds\n";
    vector<int> order(results.size());iota(order.begin(),order.end(),0);mt19937 rng(217);
    for(int it=1;it<=5;it++) {
        shuffle(order.begin(),order.end(),rng);
        for(int i:order){
            auto& r=results[i];
            double t=test(net,*r.tab,inputs,actual);
            int agree=0;for(int j=0;j<N*T;j++)agree+=reference[j]==actual[j];
            assert(agree==r.agree);
            raw<<it<<','<<r.name<<','<<setprecision(9)<<t<<'\n';r.samples.push_back(t);
        }
        raw.flush();cerr<<"Timed round "<<it<<" complete\n";
    }
    cout<<"method,table_bytes,model_bytes,relative_frobenius_error,tokens,correct,accuracy_pct,unchanged,agreement_pct,perplexity,median_tokens_sec,min_tokens_sec,max_tokens_sec,conversion_sec\n"<<setprecision(10);
    for(auto& r:results) {
        double n=N*T;
        size_t bytes=r.tab->bytes();
        auto [lo,hi]=minmax_element(r.samples.begin(),r.samples.end());
        cout<<r.name<<','<<bytes<<','<<FILE_BYTES-V*D*4+bytes<<','<<r.error<<','<<int(n)<<','<<r.hits<<','<<100*r.hits/n<<','<<r.agree<<','<<100*r.agree/n<<','<<exp(r.loss/n)<<','<<n/median(r.samples)<<','<<n/(*hi)<<','<<n/(*lo)<<','<<r.setup<<'\n';
    }
    return 0;
} catch(const exception& e){cerr<<e.what()<<'\n';return 1;}
