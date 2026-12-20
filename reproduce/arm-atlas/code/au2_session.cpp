// Time a whole three-prompt session, including the first cold prefill.
// No reply or output token is supplied to a subsequent prompt.
#include "au2_runtime.hpp"
using local::Run;
using local::Request;

static vector<Request> series(const string& scenario) {
    if(scenario=="unrelated") return {{"A short note about growing tomatoes",8},
                        {"On the other side of the bridge",8},{"When a star runs out of fuel it",8}};
    if(scenario=="short") {
        const string pre="The town library opens at nine. It has a reading room upstairs and a cafe beside the entrance. ";
        return {{pre+"The library opens",8},{pre+"To find a drink",8},{pre+"The reading room",8}};
    }
    const string passage=
        "The community garden is open from sunrise to sunset. A small shed near the entrance "
        "holds the tools. Members bring seeds and take turns watering the beds. The footpath "
        "leads east to an orchard and west to a pond. Volunteers record visits on a sheet "
        "beside the notice board. A wooden bench at the pond is a good place to watch birds. "
        "Visitors who would like to help can sign up for a morning or evening shift at the shed. "
        "Every Saturday, local families gather to share recipes and exchange the vegetables "
        "they have grown. In winter the group meets in the public library to plan the next season.\n";
    return {{passage+"The tools are stored",8},{passage+"To reach the orchard, walk",8},
            {passage+"The best place to watch birds is",8}};
}

static void trial(local::Engine& engine,const string& scenario) {
    const auto requests=series(scenario);
    bool eligible=scenario!="unrelated";
    const char* names[]={"stock","cache","cache2","reuse"};
    vector<Run> refs;
    vector<vector<float>> trace;
    auto run=[&](int round,int order,int method) {
        // Reconfiguration discards the previous method's prefix eligibility.
        if(method>=2) au2::configure(engine,2,1);
        else {
            engine.configure(2);
            atlas_set_head(method ? au::apply<1> : nullptr);
        }
        local::Observer inspect;
        size_t seen=0;
        if(round<0) inspect=[&](int,int,const float* f) {
            if(!method) {
                check(all_of(f,f+au::vocab,[](float x){return isfinite(x);}),"nonfinite output");
                trace.emplace_back(f,f+au::vocab);
            } else {
                if(seen>=trace.size() || memcmp(f,trace[seen].data(),au::vocab*sizeof(float))) {
                    cerr<<"session="<<scenario<<" method="<<names[method]<<" decision="<<seen<<endl;
                    throw runtime_error("different vocabulary scores");
                }
            }
            ++seen;
        };
        for(int i=0;i<3;i++) {
            auto out=engine.run({requests[i]},method!=0,false,inspect,false,method==3);
            if(!method) refs.push_back(out);
            auto& ref=refs[i];
            check(out.results[0].ids==ref.results[0].ids && out.results[0].stopped==ref.results[0].stopped &&
                  out.input==ref.input && out.decisions==ref.decisions,"different completion");
            check((out.prefix>0)==(eligible && i>0 && method==3) && out.input==out.evaluated+out.prefix,
                  "unexpected retention");
            check(engine.capacity()==256,"expected short prompts");
            cout<<scenario<<','<<round<<','<<order<<','<<names[method]
                <<','<<i<<','<<out.input<<','<<out.prefix<<','<<out.evaluated<<','
                <<out.results[0].ids.size()<<','<<out.first_ms<<','<<out.total_ms<<','
                <<(round<0 ? out.decisions*au::vocab : 0)<<endl;
        }
        if(round<0) check(seen==trace.size(),"incomplete verification");
        atlas_set_head(nullptr);
    };
    for(int k=0;k<4;k++) run(-1,k,k);
    trace.clear();
    int r=0;
    array<int,3> order={1,2,3};
    do {
        for(int j=0;j<3;j++) run(r,j,order[j]);
        r++;
    } while(next_permutation(order.begin(),order.end()));
}

int main() try {
    local::Engine engine(true);
    cout<<setprecision(10)<<"scenario,round,order,method,request,input_ids,retained,evaluated,"
        "generated,first_ms,total_ms,checked_logits\n";
    for(string name:{"short","passage","unrelated"}) trial(engine,name);
} catch(const exception& e) { cerr<<e.what()<<endl;return 1; }
