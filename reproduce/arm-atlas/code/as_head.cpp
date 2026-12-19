// Compare direct Q5_K reuse with on-demand, lossless frame decoding in Qwen3.
#include "local.hpp"
#include "as_head.hpp"
using namespace words;

static Packed<1> single_book;
static Packed<2> pair_book;
static atomic<int> groups_read{0};

template<int count> void measure(ofstream& out,Packed<count>& archive,const uint8_t* src) {
    auto begin=Clock::now();
    archive.fit(src);
    double packing=ms(begin);
    begin=Clock::now();
    archive.prepare();
    double setup=ms(begin);
    begin=Clock::now();
    archive.check_all(src);
    double verify_ms=ms(begin);
    out<<count<<','<<vocab*row_bytes<<','<<archive.body.size()<<','<<archive.depths.size()<<','
       <<archive.offsets.size()*4<<','<<archive.bytes()<<','<<archive.lookup.size()*sizeof(Symbol)
       <<','<<rows_per_group*row_bytes<<','<<packing<<','<<setup<<','<<verify_ms<<','<<vocab*row_bytes<<endl;
}

template<const auto& book>
static void restore(const void*,const void* input,void* output,int n,int rows,
                    int first,int end,int from,int until) {
    if(rows!=vocab || first<0 || end>vocab || first>=end) abort();
    alignas(64) uint8_t scratch[rows_per_group*row_bytes];
    for(int i=first;i<end;) {
        int group=i/rows_per_group;
        int offset=i%rows_per_group;
        int span=min(rows_per_group-offset,end-i);
        book.decode(group,scratch);
        if(verify) groups_read.fetch_add(1,memory_order_relaxed);
        apply<8>(scratch+offset*row_bytes,input,static_cast<float*>(output)+i,n,rows,0,span,from,until);
        i+=span;
    }
}

int main() try {
    {
        Model model("compact.gguf",nullptr,nullptr,8,false,256);
        auto t=tensor(model,"token_embd.weight");
        check(t && t->type==GGML_TYPE_Q5_K && ggml_is_contiguous(t) && t->ne[0]==inputs &&
              t->ne[1]==vocab && t->nb[1]==row_bytes && ggml_nbytes(t)==size_t(vocab)*row_bytes,
              "expected pinned Q5_K vocabulary");
        auto src=static_cast<const uint8_t*>(t->data);
        ofstream setup(setup_path);
        check(bool(setup),"setup output");
        setup<<setprecision(10)<<"symbols,unpacked_bytes,body_bytes,length_bytes,offset_bytes,packed_bytes,"
            "lookup_bytes,chunk_bytes,fit_pack_ms,build_table_ms,check_ms,matching_bytes\n";
        measure(setup,single_book,src);
        measure(setup,pair_book,src);
        check(bool(setup),"setup write");
    }
    local::Engine engine(true);
    vector<local::Request> prompts;
    for(string text:{"A bright lamp","When the birds","Deep under the sea","An early frost",
                     "Before the storm","In the garden","During the winter","The young explorer"})
        prompts.push_back({text,4});
    Chunk choices[]={apply<8>,restore<single_book>,restore<pair_book>};
    vector<vector<float>> scores;
    vector<vector<int>> reference;
    int groups_checked[3]={};
    cout<<setprecision(10)<<"round,order,symbols,inputs,generated,checked_logits,verified_groups,"
        "first_ms,decode_ms,total_ms,tokens_per_s\n";
    for(int r=-1;r<6;++r) for(int j=0;j<3;++j) {
        int id=r<0 ? j : (r+(r>=3 ? 2-j : j))%3;
        verify=r<0;
        groups_read=0; tally.clear();
        atlas_set_head(choices[id]);
        size_t pos=0;
        local::Observer inspect;
        if(verify) inspect=[&](int,int,const float* logits) {
            if(id==0) {
                check(all_of(logits,logits+vocab,[](float x){return isfinite(x);}),"nonfinite output");
                scores.emplace_back(logits,logits+vocab);
            } else {
                check(pos<scores.size() && !memcmp(scores[pos].data(),logits,vocab*sizeof(float)),
                      "logit difference");
            }
            ++pos;
        };
        auto run=engine.run(prompts,true,false,inspect);
        atlas_set_head(nullptr);
        check(run.decisions==32 && run.steps==3 && run.results.size()==8,"incomplete workload");
        for(size_t i=0;i<run.results.size();++i) {
            auto& x=run.results[i];
            check(!x.stopped && x.ids.size()==4,"early stop");
            if(verify && id==0) reference.push_back(x.ids);
            check(x.ids==reference[i],"token difference");
        }
        if(verify) {
            check(pos==32 && tally.outputs==32*vocab,"inactive vocabulary hook");
            groups_checked[id]=groups_read.load();
            check(id==0 || groups_checked[id]>=4*groups,"missing groups");
        }
        double decode=run.total_ms-run.first_ms;
        cout<<r<<','<<j<<','<<id<<','<<run.input<<','<<run.decisions<<','<<pos*vocab<<','
            <<groups_checked[id]<<','<<run.first_ms<<','<<decode<<','<<run.total_ms<<','
            <<24000/decode<<endl;
    }
} catch(const exception& e) { cerr<<e.what()<<endl;return 1; }
