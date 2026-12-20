// Interleaved warm completions. Each thread budget has its own stock reference.
#include "au2_runtime.hpp"
using local::Run;
using local::Request;

static vector<Request> requests(int batch,int set,bool mixed) {
    static const char* text[2][8]={
        {"At the edge of the forest we found a",
         "A mountain climber should always remember to",
         "In the orchestra the sound of the flute",
         "Two hours before sunrise the fishing boat",
         "For a drop of water to evaporate it",
         "There was a green door beside the",
         "The first sentence of her new novel was",
         "Once the bread had cooled the baker"},
        {"By noon the village square was filled with",
         "To make a paper airplane you first need",
         "Beyond the northern boundary of the city",
         "A clear sign that winter is approaching is",
         "In the middle of the ocean the waves",
         "After the game the captain thanked the",
         "The bicycle needed a new chain because",
         "The children visiting the museum wanted to"}};
    vector<Request> req;
    for(int i=0;i<batch;i++) req.push_back({text[set][i],mixed ? 3+(i+3*set)%8 : batch==1 ? 20 : 10});
    return req;
}

static int match(const Run& a,const Run& b) {
    check(a.results.size()==b.results.size() && a.decisions==b.decisions &&
          a.steps==b.steps && a.input==b.input && a.evaluated==a.input,"request shape changed");
    int n=0;
    for(size_t j=0;j<a.results.size();++j) {
        check(a.results[j].ids==b.results[j].ids && a.results[j].stopped==b.results[j].stopped,
              "greedy output changed");
        n+=int(a.results[j].ids.size());
    }
    return n;
}

static void check_top() {
    mt19937 gen(37);
    for(int n:{1,15,16,32,63,128,au::vocab}) {
        vector<float> p(n,0);
        auto test=[&](){check(au2::first_max(p.data(),n)==max_element(p.begin(),p.end())-p.begin(),
                              "argmax mismatch");};
        test();
        p[0]=-0.f;
        test();
        for(auto& q:p) q=float(int(gen()%8192)-4096);
        test();
        p.back()=8192;
        test();
        p[n/2]=p.back();
        test();
        p.back()=INFINITY;
        test();
        p[n/2]=NAN;
        test();
        p[0]=NAN;
        test();
    }
}

static void trial(local::Engine& engine,int batch,bool mixed,bool pilot) {
    constexpr int variants=au2::a72_build ? 3 : 2;
    auto group=mixed ? "mixed" : "uniform";
    Run reference[2][2];
    auto run=[&](int set,int round,int method,int budget,int order,vector<vector<float>>& trace) {
        auto req=requests(batch,set,mixed);
        int threads=budget ? au2::extra_threads : 2;
        verify=round<0;
        chunks=0;
        au::tally.clear();
        if(method==3) au2::configure(engine,threads,batch);
        else if(method==2) au2::configure<false>(engine,threads,batch,pilot);
        else {
            engine.configure(threads);
            Chunk head=batch==1 ? au::apply<1> : batch==8 ? au::apply<8> : au::apply<4,true>;
            atlas_set_head(method ? head : nullptr);
        }
        local::Observer inspect;
        size_t seen=0;
        if(verify) inspect=[&](int,int,const float* p) {
            if(!method) {
                check(all_of(p,p+au::vocab,[](float a){return isfinite(a);}),"nonfinite logit");
                trace.emplace_back(p,p+au::vocab);
            } else {
                check(seen<trace.size() && !memcmp(trace[seen].data(),p,au::vocab*sizeof(float)),
                      "logit mismatch against same-thread stock");
            }
            seen++;
        };
        auto result=engine.run(req,method!=0,false,inspect);
        atlas_set_head(nullptr);
        auto& ref=reference[set][budget];
        if(verify) {
            check(int(seen)==result.decisions && seen==trace.size(),"incomplete reference");
            if(!method) ref=result;
            else check(chunks>0 && au::tally.outputs==au::vocab*seen,"missing callbacks");
        }
        int generated=match(result,ref);
        // Verify greedy outputs also match the two-thread reference.
        match(result,reference[set][0]);
        double dec=result.total_ms-result.first_ms;
        check(generated>batch && dec>0 && engine.capacity()==256,"invalid timing or context");
        cout<<group<<','<<batch<<','<<set<<','<<round<<','<<order<<','<<threads<<','
            <<(method==3 ? "a72" : method==2 ? "cache2" : method ? "cache" : "stock")<<','
            <<(method==3 ? "pair8-chain4" : method==2 && (pilot || !au2::use_original(batch)) ? au2::kernel : "original")<<','<<result.input<<','<<result.decisions
            <<','<<generated<<','<<result.steps<<','<<result.first_ms<<','<<dec<<','<<result.total_ms
            <<','<<1000*(generated-batch)/dec<<','<<seen*au::vocab<<','<<chunks.load()
            <<','<<au::tally.outputs.load()<<endl;
    };
    for(int s=0;s<2;s++) for(int b=0;b<2;b++) {
        vector<vector<float>> trace;
        for(int k=0;k<=variants;k++) run(s,-1,k,b,k,trace);
    }
    // Williams design. Each configuration occurs once in each position per set.
    constexpr int n=2*variants;
    vector<vector<float>> unused;
    for(int r=0;r<n;r++) for(int i=0;i<2;i++) for(int j=0;j<n;j++) {
        int set=(i+r)%2;
        int position=j%2 ? (j+1)/2 : (n-j/2)%n;
        int choice=(position+r+variants*set)%n;
        run(set,r,1+choice%variants,choice/variants,j,unused);
    }
}

int main(int argc,char** argv) try {
    bool pilot=argc==2 && string(argv[1])=="--pilot";
    check(argc==1 || (pilot && !au2::a72_build),"optional --pilot for standard live only");
    check_top();
    local::Engine engine(true);
    cout<<setprecision(10)<<"group,batch,set,round,order,threads,method,kernel,input_ids,decisions,"
        "generated_ids,steps,first_ms,decode_ms,total_ms,tokens_per_s,checked_logits,body_chunks,head_outputs\n";
    if constexpr(au2::a72_build) trial(engine,8,false,false);
    else for(int b:{1,4,8}) trial(engine,b,false,pilot);
    trial(engine,8,true,pilot);
} catch(const exception& e) { cerr<<e.what()<<endl;return 1; }
