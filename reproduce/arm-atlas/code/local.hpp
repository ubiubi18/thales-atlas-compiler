// One owner per process. By default no KV state survives a group reset.
// AU2 can retain one previous single prompt for an explicitly trusted session.
#pragma once
#include "batch_common.hpp"

namespace local {
constexpr int max_requests = 8;
constexpr int max_prompt = 256;
constexpr int max_generated = 128;

struct Request {
    string text;
    int limit;
};

struct Result {
    vector<int> ids;
    bool stopped = false;
};

struct Run {
    vector<Result> results;
    int input = 0, prefix = 0, evaluated = 0, decisions = 0, steps = 0;
    double first_ms = 0, total_ms = 0;
};
using Observer = function<void(int,int,const float*)>;

class Engine {
    Model q;
    vector<int> previous;
    int threads=2;
    Chunk multi=dispatch<3>;
    int (*select_id)(const float*,int)=nullptr;
    Batch batch{max_requests};
    struct Reset {
        ~Reset() { atlas_set_chunk(nullptr); }
    };

    static int common(const vector<vector<int>>& input) {
        if (input.size()<2) return 0;
        // Leave the last token of each request for its independent logits.
        int n = int(input[0].size())-1;
        for (size_t s=1; s<input.size() && n>0; ++s) {
            n = min(n, int(input[s].size())-1);
            int i=0;
            while (i<n && input[0][i]==input[s][i]) ++i;
            n=i;
        }
        return n;
    }

    // A group starts with an empty KV cache. Grow only here, after validation
    // and before prefill. Free the old context first to bound peak memory.
    void reserve_context(uint32_t required) {
        if (required<=llama_n_ctx(q.ctx)) return;
        auto params=Model::cpu_params(max_requests);
        params.n_ctx=(required+255u)&~255u;
        params.n_threads=params.n_threads_batch=threads;
        previous.clear();
        llama_free(q.ctx);
        q.ctx=llama_init_from_model(q.m,params);
        check(q.ctx && llama_n_ctx(q.ctx)>=required,"context allocation failed");
        check(llama_n_threads(q.ctx)==threads && llama_n_threads_batch(q.ctx)==threads,"thread count");
    }

    // Keep the previous prefill, a complete new prefill and its shortened
    // suffix on the same numerical path in the pinned b13467 CPU backend.
    static int prefill_floor(size_t n) {
        if (n>=64) return 64;  // GGML_FA_TILE_Q for tiled attention
#ifdef __APPLE__
        if (n>=32) return 32;  // Accelerate BLAS
#endif
        return 1;              // always recompute the final prompt token
    }

    int resume(const vector<int>& ids,llama_memory_t memory) const {
        int floor=prefill_floor(ids.size());
        if (previous.empty() || prefill_floor(previous.size())!=floor) return 0;
        int n=min(int(previous.size()),int(ids.size())-floor);
        int p=0;
        while (p<n && previous[p]==ids[p]) ++p;
        if (p && llama_memory_seq_rm(memory,0,p,-1) &&
            llama_memory_seq_pos_min(memory,0)==0 && llama_memory_seq_pos_max(memory,0)==p-1) return p;
        return 0;
    }

    void evaluate(bool optimized) {
        check(batch.batch.n_tokens>0, "empty batch");
        atlas_set_chunk(optimized ? (batch.batch.n_tokens==1 ? dispatch<1> : multi) : nullptr);
        check(llama_decode(q.ctx,batch.batch)==0,"decode failed");
    }

public:
    explicit Engine(bool grow=false)
        : q("compact.gguf",nullptr,nullptr,max_requests,false,grow ? 256u : 0u) {
        llama_set_n_threads(q.ctx,2,2);
        check(llama_n_threads(q.ctx)==2 && llama_n_threads_batch(q.ctx)==2,"thread count");
        check(llama_n_ctx(q.ctx)>=(grow ? 256u : max_requests*(max_prompt+max_generated)),
              "insufficient context");
        check(q.nv==151936, "unexpected vocabulary");
    }
    // Only configure between complete groups. Context growth retains this budget.
    void configure(int n,Chunk body=dispatch<3>,int (*choose)(const float*,int)=nullptr) {
        check(n>=1 && n<=4 && body,"invalid CPU configuration");
        if (n!=threads) {
            llama_set_n_threads(q.ctx,n,n);
            check(llama_n_threads(q.ctx)==n && llama_n_threads_batch(q.ctx)==n,"thread count");
            threads=n;
        }
        previous.clear();
        multi=body;
        select_id=choose;
    }
    int vocab() const { return q.nv; }
    uint32_t capacity() const { return llama_n_ctx(q.ctx); }

    string text(const Result& r) {
        string result;
        for (int id:r.ids) {
            array<char,1024> buf;
            int n=llama_token_to_piece(q.v,id,buf.data(),int(buf.size()),0,false);
            check(n>=0 && n<=int(buf.size()),"invalid token piece");
            result.append(buf.data(),size_t(n));
        }
        return result;
    }

    Run run(const vector<Request>& req, bool optimized, bool reuse, const Observer& observe={},
            bool split_control=false, bool remember=false) {
        int count=int(req.size());
        check(count>0 && count<=max_requests,"expected one to eight prompts");
        vector<vector<int>> inputs(count);
        vector<int> next_pos(count);
        Run out;
        out.results.resize(count);
        for (int s=0; s<count; ++s) {
            check(req[s].limit>=1 && req[s].limit<=max_generated,"output limit must be 1..128");
            check(!req[s].text.empty() && req[s].text.size()<=16384,"invalid prompt length");
            auto& ids=inputs[s];
            ids.resize(max_prompt);
            int n=llama_tokenize(q.v,req[s].text.data(),int(req[s].text.size()),ids.data(),max_prompt,false,false);
            if (n<=0 || n>max_prompt) throw invalid_argument("each prompt must contain 1..256 tokens");
            ids.resize(n);
            out.input+=n;
            next_pos[s]=n;
            out.results[s].ids.reserve(req[s].limit);
        }
        Reset reset;
        auto t=Clock::now();
        // The last predicted token in each request is never fed back.
        uint32_t required=out.input;
        for (const auto& item:req) required+=item.limit-1;
        reserve_context(required);
        auto memory=llama_get_memory(q.ctx);
        bool session=remember && !reuse && !split_control && count==1;
        int retained=session ? resume(inputs[0],memory) : 0;
        previous.clear();
        if (!retained) llama_memory_clear(memory,false);
        out.prefix=reuse ? common(inputs) : retained;
#ifdef __APPLE__
        // For a single prefill, keep the same side of b13467's BLAS threshold.
        // Leave extra tokens unshared if collapsing them would change the backend.
        if (reuse && out.prefix && !split_control && out.input>=32)
            out.prefix=min(out.prefix,(out.input-32)/(count-1));
#endif
        if (out.prefix && split_control) {
            batch.clear();
            for (int p=0; p<out.prefix; ++p) batch.add(0,p,inputs[0][p],false);
            evaluate(optimized);
            llama_synchronize(q.ctx);
            for (int s=1; s<count; ++s) llama_memory_seq_cp(memory,0,s,0,out.prefix);
            out.evaluated+=out.prefix;
        }
        auto decision=[&](int s,int index) {
            auto* p=llama_get_logits_ith(q.ctx,index);
            check(p,"missing logits");
            auto& r=out.results[s];
            if (observe) observe(s,int(r.ids.size()),p);
            int id=select_id ? select_id(p,q.nv) : q.top(p);
            ++out.decisions;
            if (llama_vocab_is_eog(q.v,id)) r.stopped=true;
            else r.ids.push_back(id);
        };
        // A prefill may span calls. Consume every requested row before reusing its batch.
        int s=0;
        while (s<count) {
            batch.clear();
            if (reuse && s==0 && !split_control) {
                for (int p=0; p<out.prefix; ++p) {
                    batch.add(0,p,inputs[0][p],false);
                    batch.batch.n_seq_id[p]=count;
                    for (int i=0; i<count; ++i) batch.batch.seq_id[p][i]=i;
                }
                // A shared prefix plus the first suffix always fits within max_prompt.
            }
            vector<pair<int,int>> ends;
            while (s<count) {
                int n=int(inputs[s].size());
                if (batch.batch.n_tokens+n-out.prefix>256) break;
                for (int p=out.prefix; p<n; ++p) batch.add(s,p,inputs[s][p],p+1==n);
                ends.emplace_back(s,batch.batch.n_tokens-1);
                ++s;
            }
            evaluate(optimized);
            out.evaluated+=batch.batch.n_tokens;
            for (auto item:ends) decision(item.first,item.second);
        }
        check(out.evaluated==out.input-(count-1)*out.prefix-retained,"incorrect prefill count");
        out.first_ms=ms(t);
        for (;;) {
            batch.clear();
            array<int,max_requests> active{};
            for (int i=0; i<count; ++i) {
                const auto& r=out.results[i];
                if (r.stopped || int(r.ids.size())>=req[i].limit) continue;
                active[batch.batch.n_tokens]=i;
                batch.add(i,next_pos[i]++,r.ids.back(),true);
            }
            if (!batch.batch.n_tokens) break;
            evaluate(optimized);
            ++out.steps;
            for (int j=0; j<batch.batch.n_tokens; ++j) decision(active[j],j);
        }
        if (session) previous=std::move(inputs[0]);
        out.total_ms=ms(t);
        return out;
    }
};
} // namespace local
