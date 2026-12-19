// End-to-end CPU generation on the existing local runner. One process owns the hooks.
#include "local.hpp"
#include "au_head.hpp"
using namespace au;
using local::Run;
using local::Request;

static vector<Request> requests(int batch,int set) {
    static const char* text[2][8]={
        {"At the beginning of spring the river begins to",
         "The first step in building a wooden boat is to",
         "A small robot rolled into the kitchen and found",
         "On a cold night in the mountains we saw",
         "In the town library there was a book about",
         "A tree can survive the winter because its",
         "When the train reached the coast the passengers",
         "A gardener planting tomatoes in early summer should"},
        {"An orchestra usually starts a rehearsal by",
         "The scientist placed a glass of water next to",
         "In the morning the sky above the city was",
         "At the bakery a young apprentice learned how to",
         "A useful way to remember a new word is",
         "The map of the island showed three small",
         "To measure the distance between two points we",
         "The children opened a box and discovered a"}};
    vector<Request> inputs;
    for (int i=0;i<batch;i++) inputs.push_back({text[set][i],batch==1 ? 24 : 12});
    return inputs;
}

static int match(const Run& result,const Run& ref) {
    check(result.results.size()==ref.results.size() && result.decisions==ref.decisions &&
          result.steps==ref.steps && result.input==ref.input,"request shape changed");
    int n=0;
    for (size_t j=0;j<ref.results.size();j++) {
        const auto& a=result.results[j];const auto& b=ref.results[j];
        check(a.ids==b.ids && a.stopped==b.stopped,"greedy output changed");
        n+=int(a.ids.size());
    }
    return n;
}

static const Candidate& find_path(const string& name) {
    for (const auto& c:choices) if (name==c.name) return c;
    throw runtime_error("unknown head path");
}

struct Counters { uint64_t chunks=0,outputs=0,rows=0; };
struct ClearHead { ~ClearHead(){atlas_set_head(nullptr);} };

static void study(local::Engine& model,int batch,const string& pick,bool resident) {
    check((batch==1 && (pick=="row" || pick=="panel4")) ||
          (batch>1 && (pick=="joint2" || pick=="joint4" || pick=="panel4" ||
                       (batch==8 && pick=="joint8"))),"invalid choice for batch");
    string names[]={"stock","prior","row",batch==1 ? "panel4" : pick};
    Run reference[2];
    Counters counters[2][4];
    auto run=[&](int set,int round,int index,int order,vector<vector<float>>& trace) {
        const string& name=names[index];
        auto req=requests(batch,set);
        verify=round<0;
        tally.clear(); chunks=0; shared=0;
        atlas_set_head(index<2 ? nullptr : find_path(name).fn);
        ClearHead clear;
        size_t count=0;
        local::Observer inspect;
        if (verify) inspect=[&](int,int,const float* a) {
            if (index==0) {
                check(all_of(a,a+vocab,[](float x){return isfinite(x);}),"nonfinite output");
                trace.emplace_back(a,a+vocab);
            } else {
                check(count<trace.size() && !memcmp(trace[count].data(),a,vocab*sizeof(float)),
                      "logit difference against stock");
            }
            count++;
        };
        auto result=model.run(req,index!=0,false,inspect);
        auto& stats=counters[set][index];
        if (verify) {
            check(int(count)==result.decisions && result.steps>0 && result.evaluated==result.input,
                  "incomplete replay");
            if (!index) reference[set]=result;
            check(!index || chunks.load()>0,"inactive IQ4_XS path");
            stats={tally.chunks.load(),tally.outputs.load(),tally.decoded_rows.load()};
            if (index>=2) {
                check(stats.chunks && stats.outputs==count*vocab && stats.rows>0,"head coverage");
                if (batch>1 && index==3) check(stats.rows<stats.outputs,"no weight reuse");
            } else check(stats.chunks==0,"unexpected callback");
        }
        int ids=match(result,reference[set]);
        double dec=result.total_ms-result.first_ms;
        check(dec>0 && ids>batch,"empty decode");
        cout<<batch<<','<<set<<','<<round<<','<<order<<','<<name<<','<<pick<<','<<result.input<<','
            <<result.decisions<<','<<ids<<','<<result.steps<<','<<result.first_ms<<','<<dec<<','
            <<result.total_ms<<','<<1000*(ids-batch)/dec<<','<<count*vocab<<','<<stats.chunks<<','
            <<stats.outputs<<','<<stats.rows<<','<<stats.rows*row_bytes<<endl;
    };
    for (int set=0;set<2;set++) {
        vector<vector<float>> trace;
        for (int k=0;k<4;k++) run(set,-1,k,k,trace);
    }
    if (resident) {
        // Confirmation after sizing the cache for the actual group. Keep the
        // earlier optimized IQ4_XS path on both sides, alternating AB and BA.
        const int chosen=names[2]==pick ? 2 : 3;
        vector<vector<float>> unused;
        for (int r=0;r<2;r++) for (int s=0;s<2;s++) for (int i=0;i<2;i++)
            run((r+s)%2,r,(r+i)%2 ? chosen : 1,i,unused);
        check(model.capacity()==256,"expected short prompts to fit in the initial allocation");
        return;
    }
    // Same four balanced orders for each prompt set. Reverse set order on alternate rounds.
    const int sequence[4]={0,1,3,2};
    vector<vector<float>> unused;
    for (int r=0;r<4;r++) for (int s=0;s<2;s++) for (int i=0;i<4;i++)
        run((r+s)%2,r,(sequence[i]+r)%4,i,unused);
}

int main(int argc,char** argv) try {
    bool resident=argc==5 && string(argv[4])=="--resident";
    check(argc==4 || resident,"supply the three choices from au_choose.py and optional --resident");
    local::Engine engine(resident);
    check(engine.vocab()==vocab,"wrong vocabulary");
    cout<<setprecision(10)<<"batch,set,round,order,method,pick,input_ids,decisions,generated_ids,steps,first_ms,"
        "decode_ms,total_ms,tokens_per_s,checked_logits,verified_chunks,verified_outputs,verified_rows,"
        "logical_head_bytes\n";
    study(engine,1,argv[1],resident);
    study(engine,4,argv[2],resident);
    study(engine,8,argv[3],resident);
} catch(const exception& e) { cerr<<e.what()<<endl;return 1; }
