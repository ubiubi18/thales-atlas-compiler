// Real greedy requests on the AL CPU build. No dataset, text or logits in the CSV.
#include "local.hpp"
#include <sys/resource.h>
using local::Request;
using local::Run;
static bool split_control=false;

static int equal_ids(const Run& a,const Run& b) {
    check(a.results.size()==b.results.size(),"request order");
    int count=0;
    for (size_t s=0; s<a.results.size(); ++s) {
        const auto& x=a.results[s];
        const auto& y=b.results[s];
        for (size_t j=0; j<min(x.ids.size(),y.ids.size()); ++j) count+=x.ids[j]==y.ids[j];
        count+=x.stopped && y.stopped && x.ids.size()==y.ids.size();
    }
    return count;
}

struct Trace {
    vector<vector<vector<float>>> values;
    explicit Trace(size_t count) : values(count) {}
};
struct Stats {
    long checked=0, identical=0, shared_calls=0;
    double max_error=0;
};

static Run check_run(local::Engine& engine, const vector<Request>& req, bool optimized, bool prefix,
                     Trace& ref, Stats& stats) {
    verify=true;
    shared=0;
    chunks=0;
    auto run=engine.run(req,optimized,prefix,[&](int seq,int step,const float* logits) {
        auto& expected=ref.values[seq];
        int n=engine.vocab();
        if (!optimized) {
            check(int(expected.size())==step,"decision order");
            check(all_of(logits,logits+n,[](float x){ return isfinite(x); }),"nonfinite output");
            expected.emplace_back(logits,logits+n);
        } else {
            check(step<int(expected.size()),"extra decision");
            check(memcmp(expected[step].data(),logits,n*sizeof(float))==0,"kernel changed logits");
            stats.checked+=n;
        }
    },split_control);
    if (optimized) {
        stats.shared_calls=shared.load();
        if (run.steps>0) check(chunks>0,"inactive kernel");
        check(stats.checked==long(run.decisions)*engine.vocab(),"trace length");
    }
    verify=false;
    return run;
}

// Prefix reuse can change dispatch and summation order. Compare only rows with matched history.
static void compare_traces(const Run& a,const Run& b,const Trace& x,const Trace& y,Stats& stats) {
    for (size_t i=0; i<x.values.size(); ++i) {
        for (size_t j=0; j<min(x.values[i].size(),y.values[i].size()); ++j) {
            const auto& s=x.values[i][j];
            const auto& t=y.values[i][j];
            stats.checked+=long(s.size());
            for (size_t k=0; k<s.size(); ++k) {
                stats.identical+=memcmp(&s[k],&t[k],sizeof(float))==0;
                stats.max_error=max(stats.max_error,abs(double(s[k])-t[k]));
            }
            if (j>=a.results[i].ids.size() || j>=b.results[i].ids.size() ||
                a.results[i].ids[j]!=b.results[i].ids[j]) break;
        }
    }
}

static void trial(local::Engine& engine,string label,const vector<Request>& req,bool timed) {
    const char* names[]={"stock","shared","prefix"};
    array<Run,3> ref;
    Stats plain,split,control;
    {
        Trace normal(req.size()),copied(req.size());
        ref[0]=check_run(engine,req,false,false,normal,plain);
        ref[1]=check_run(engine,req,true,false,normal,plain);
        check(equal_ids(ref[0],ref[1])==ref[0].decisions && ref[0].decisions==ref[1].decisions,"stock mismatch");
        if (timed) check(plain.shared_calls>0,"no shared calls");
        if (req.size()>1) {
            auto separate=check_run(engine,req,false,true,copied,split);
            ref[2]=check_run(engine,req,true,true,copied,split);
            check(equal_ids(separate,ref[2])==separate.decisions && separate.decisions==ref[2].decisions,"split mismatch");
            compare_traces(ref[0],ref[2],normal,copied,control);
        }
    }
    if (label=="passage") check(ref[2].prefix>=16,"missing prefix");
    if (label=="long") check(ref[1].evaluated>256,"prefill did not cross a batch");
    if (label=="independent") check(ref[2].prefix==0,"unexpected common prefix");
    array<int,3> order={0,1,2};
    for (int round=-1; round<(timed?6:0); ++round) {
        for (int pos=0; pos<(req.size()==1?2:3); ++pos) {
            int m=order[pos];
            Run r=round<0 ? ref[m] : engine.run(req,m>0,m==2,{},split_control);
            check(equal_ids(r,ref[m])==r.decisions && r.decisions==ref[m].decisions,"nondeterministic output");
            struct rusage usage{};
            getrusage(RUSAGE_SELF,&usage);
            long peak=usage.ru_maxrss;
#ifdef __APPLE__
            peak/=1024;
#endif
            const Stats& detail=m==2?split:plain;
            cout<<label<<','<<round<<','<<pos<<','<<names[m]<<','<<req.size()<<','
                <<r.input<<','<<r.evaluated<<','<<r.prefix<<','<<r.decisions<<','<<r.steps<<','
                <<equal_ids(r,ref[0])<<','<<ref[0].decisions<<','
                <<(round<0 && m>0 ? detail.checked : 0)<<','
                <<(round<0 && m>0 ? detail.shared_calls : 0)<<','
                <<(round<0 && m==2 ? control.checked : 0)<<','
                <<(round<0 && m==2 ? control.identical : 0)<<','
                <<(round<0 && m==2 ? control.max_error : 0)<<','
                <<r.first_ms<<','<<r.total_ms<<','<<peak<<endl;
        }
        if (round>=0) next_permutation(order.begin(),order.end());
    }
}

int main(int argc,char** argv) try {
    split_control=argc==2 && string(argv[1])=="--split";
    check(argc==1 || split_control, "unknown benchmark option");
    local::Engine engine;
    cout<<setprecision(10)
        <<"case,round,position,mode,requests,prompt_tokens,evaluated,prefix_tokens,decisions,"
          "steps,same_ids,stock_decisions,kernel_exact_logits,shared_tiles,prefix_compared,"
          "prefix_identical,prefix_max_abs_error,prefill_ms,total_ms,process_peak_kib\n";
    trial(engine,"single",{{"A quiet street at night",3}},false);
    trial(engine,"independent",{
        {"When the boat arrived at the island, the captain",12},
        {"A recipe for a warm winter soup begins with",6},
        {"Five days after the storm, the roads",4},
        {"In the early morning light, a pair of swallows",9},
        {"The main difference between copper and silver is",8}},true);
    string text="The research station recorded temperatures every hour. At sunrise, the river was frozen. "
                "By noon the ice had melted. In the evening the temperature fell below freezing again. ";
    trial(engine,"passage",{{text+"The morning observation was",12},
        {text+"At noon, the researchers saw",8},
        {text+"In the evening the river",6},
        {text+"The reason for the change was",10}},true);
    vector<Request> longer;
    for(int i=0; i<8; ++i) longer.push_back({text+"Note "+to_string(i+1),1});
    trial(engine,"long",longer,false);
    trial(engine,"duplicates",{{"The red fox",3},{"The red fox",1},{"The red fox ran",2}},false);
} catch (const exception& e) {
    cerr<<e.what()<<endl;
    return 1;
}
