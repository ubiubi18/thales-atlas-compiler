// Confirm the CPU path boundaries with a standalone stock probe and verify
// the guarded worker against complete prefills. No vocabulary scores are saved.
#include "au2_runtime.hpp"

static string prompt(int n,bool prior,int seed) {
    const char* words[]={" west"," near"," work"," also"," used"," high",
                         " river"," time"," on"," garden"," the"," once"};
    string s;
    for(int j=0;j<n-1;j++) s+=words[(j*19+3*seed)%12];
    return s+(prior ? " east":" north");
}

struct Difference {
    uint64_t checked=0,different=0;
    int changed=0;
    double peak=0;
    void add(const float* x,const float* y) {
        for(int i=0;i<au::vocab;i++) {
            check(isfinite(x[i]) && isfinite(y[i]),"nonfinite output");
            different+=bool(memcmp(x+i,y+i,sizeof(float)));
            peak=max(peak,abs(double(x[i])-y[i]));
        }
        changed+=max_element(x,x+au::vocab)-x!=max_element(y,y+au::vocab)-y;
        checked+=au::vocab;
    }
    void report(const string& mode,int before,int n,int kept) const {
        cout<<mode<<','<<before<<','<<n<<','<<kept<<','<<n-kept<<','<<checked<<','
            <<different<<','<<peak<<','<<changed<<endl;
    }
};

static void probe() {
    // Diagnostic only. Force the stock backend to recompute the same suffix
    // on either side of a threshold. The worker has no such override.
    Model q("compact.gguf",nullptr,nullptr,local::max_requests,false,256);
    llama_set_n_threads(q.ctx,2,2);
    Batch b(local::max_requests);
    auto mem=llama_get_memory(q.ctx);
    for(int n:{45,77}) {
        auto ids=q.tokens(prompt(n,false,2));
        check(int(ids.size())==n,"unexpected prompt length");
        auto eval=[&](int p) {
            b.clear();
            for(int j=p;j<n;j++) b.add(0,j,ids[j],j+1==n);
            check(!llama_decode(q.ctx,b.batch),"diagnostic decode failed");
            auto logits=llama_get_logits_ith(q.ctx,b.batch.n_tokens-1);
            check(logits,"diagnostic logits");
            return vector<float>(logits,logits+au::vocab);
        };
        for(int p:{13,14}) {
            llama_memory_clear(mem,false);
            auto ref=eval(0);
            check(llama_memory_seq_rm(mem,0,p,-1),"partial removal unavailable");
            auto y=eval(p);
            Difference d;
            d.add(ref.data(),y.data());
            d.report("probe",n,n,p);
        }
    }
}

static void guarded() {
    local::Engine engine(true);
    int index=0;
    for(auto shape:array<pair<int,int>,16>{{{2,3},{9,8},{30,31},{31,32},{32,31},{32,33},{45,47},
            {62,63},{63,64},{64,63},{64,65},{75,77},{96,105},{128,129},{172,174},{240,249}}}) {
        vector<local::Request> a={{prompt(shape.first,true,index),2}};
        vector<local::Request> b={{prompt(shape.second,false,index),2}};
        vector<vector<float>> scores;
        auto ref=engine.run(b,false,false,[&](int,int,const float* p){
            scores.emplace_back(p,p+au::vocab);
        });
        au2::configure(engine,2,1);
        auto before=engine.run(a,true,false,{},false,true);
        Difference d;
        int j=0;
        auto out=engine.run(b,true,false,[&](int,int,const float* p){
            d.add(scores.at(j++).data(),p);
        },false,true);
        atlas_set_head(nullptr);
        d.report("worker",before.input,out.input,out.prefix);
        check(out.input==shape.second && before.input==shape.first && j==ref.decisions &&
              !d.different && !d.changed && out.results[0].ids==ref.results[0].ids,
              "guarded reuse differed from stock");
        ++index;
    }
}

int main() try {
    cout<<setprecision(10)<<"mode,previous_ids,input_ids,retained,evaluated,checked_logits,"
        "different_logits,max_abs_error,changed_top1\n";
    probe();
    guarded();
} catch(const exception& e) { cerr<<e.what()<<endl;return 1; }
