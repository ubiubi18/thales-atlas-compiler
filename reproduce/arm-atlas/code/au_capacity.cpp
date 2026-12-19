// Verify adaptive and fixed contexts at the 256-position boundary. Use one model at a time.
#include "local.hpp"
#include "au_head.hpp"

static vector<local::Request> boundary(bool extra) {
    vector<local::Request> req;
    for (int i=0;i<8;i++) {
        string prompt;
        for (int j=0;j<31+(extra && i==0);j++) prompt += " tea";
        req.push_back({prompt,2});
    }
    return req;
}

int main() try {
    const vector<vector<local::Request>> cases={
        {{"At dawn the sky was",6}}, boundary(false), boundary(true),
        {{"A bird",3},{"At sunset",2},{"The river",1},{"A small dog",2}}
    };
    vector<vector<float>> scores;
    vector<vector<int>> tokens;
    cout<<"method,case,capacity_before,capacity_after,prompt_ids,requested_slots,decisions,"
          "checked_logits,total_ms\n"<<setprecision(10);
    for (bool cache:{false,true}) {
        local::Engine engine(cache);
        size_t row=0, seq=0;
        for (size_t i=0;i<cases.size();i++) {
            const auto& group=cases[i];
            uint32_t before=engine.capacity();
            atlas_set_head(!cache ? nullptr : group.size()==1 ? au::apply<1> :
                           group.size()==8 ? au::apply<8> : au::apply<4,true>);
            auto run=engine.run(group,cache,false,[&](int,int,const float* logits) {
                if (!cache) {
                    check(all_of(logits,logits+au::vocab,[](float x){ return isfinite(x); }),"nonfinite output");
                    scores.emplace_back(logits,logits+au::vocab);
                } else {
                    check(row<scores.size() && !memcmp(scores[row].data(),logits,au::vocab*sizeof(float)),
                          "context changed logits");
                }
                row++;
            });
            atlas_set_head(nullptr);
            int slots=run.input;
            for (const auto& item:group) slots+=item.limit-1;
            for (const auto& answer:run.results) {
                if (!cache) tokens.push_back(answer.ids);
                else check(seq<tokens.size() && answer.ids==tokens[seq],"context changed IDs");
                seq++;
            }
            if (i==1 || i==2) check(slots==255+int(i),"unexpected tokenization at boundary");
            check(engine.capacity()==(cache ? (i>=2 ? 512u : 256u) : 4096u),"unexpected capacity");
            cout<<(cache?"cache":"stock")<<','<<i<<','<<before<<','<<engine.capacity()<<','<<run.input
                <<','<<slots<<','<<run.decisions<<','<<run.decisions*au::vocab<<','<<run.total_ms<<endl;
        }
        check(row==scores.size() && seq==tokens.size(),"trace length");
    }
} catch(const exception& e) { cerr<<e.what()<<endl;return 1; }
