// Validate tails and extremes against b13467, then replay all rows of the actual vocabulary.
#include "au_head.hpp"
using namespace au;
static ggml_vec_dot_t reference;
static array<uint8_t,stride*8> captured_inputs;
static atomic<int> captured{0};

static void native(const void* weights,const void* input,void* output,int n,int rows,
                   int first,int end,int from,int until) {
    auto w=static_cast<const uint8_t*>(weights);
    auto x=static_cast<const uint8_t*>(input);
    auto y=static_cast<float*>(output);
    // Match ggml's row and column blocking.
    for (int j=first;j<end;j+=16) for (int b=from;b<until;b++)
        for (int i=j;i<min(j+16,end);i++)
            reference(n,y+b*rows+i,0,w+i*row_bytes,0,x+b*stride,0,1);
}

static void capture(const void* w,const void* x,void* dst,int n,int rows,int first,int end,int from,int until) {
    if (first==0) {
        if (from<0 || until>8 || n!=inputs || rows!=vocab) abort();
        memcpy(captured_inputs.data()+from*stride,static_cast<const uint8_t*>(x)+from*stride,(until-from)*stride);
        captured.fetch_add(until-from,memory_order_relaxed);
    }
    native(w,x,dst,n,rows,first,end,from,until);
}

static void edge_cases() {
    constexpr int size=67, batch=13;
    mt19937 rng(17011);
    vector<uint8_t> weights(row_bytes*size), vectors(stride*batch);
    for (auto& b:weights) b=uint8_t(rng());
    for (int i=0;i<size*blocks;i++) {
        auto w=weights.data()+i*176;
        if (i<8) fill(w+4,w+176,i%2 ? 255 : 0);
        __fp16 d=float((rng()%127)+1)/3072.0f;
        __fp16 dm=float((rng()%127)+1)/1536.0f;
        memcpy(w,&d,2); memcpy(w+2,&dm,2);
    }
    for (int i=0;i<batch*blocks;i++) {
        auto v=vectors.data()+292*i;
        float gain=((int(rng()%169)-84)/231.0f);
        memcpy(v,&gain,4);
        for (int j=0;j<16;j++) {
            int16_t sum=0;
            for (int h=0;h<16;h++) {
                int8_t a=i<12 ? int8_t(i%3==0 ? -128 : i%3==1 ? 127 : 0) : int8_t(rng());
                v[4+j*16+h]=uint8_t(a); sum+=a;
            }
            memcpy(v+260+2*j,&sum,2);
        }
    }
    for (int count=1;count<batch;count++) {
        vector<float> base(size*batch,-999.f),test=base;
        native(weights.data(),vectors.data(),base.data(),inputs,size,1,size-1,1,count+1);
        for (auto& c:choices) if (c.fn) {
            fill(test.begin(),test.end(),-999.f);
            c.fn(weights.data(),vectors.data(),test.data(),inputs,size,1,size-1,1,count+1);
            identical(base,test);
        }
    }
}

int main() try {
    Model q("compact.gguf",nullptr,nullptr,8);
    llama_set_n_threads(q.ctx,2,2);
    auto t=tensor(q,"token_embd.weight");
    check(t->ne[0]==inputs && t->ne[1]==vocab && t->nb[1]==row_bytes &&
          ggml_is_contiguous(t) && t->type==GGML_TYPE_Q5_K,"Q5_K head required");
    auto tr=ggml_get_type_traits_cpu(t->type);
    check(tr->nrows==1 && tr->vec_dot_type==GGML_TYPE_Q8_K,"backend type");
    reference=tr->vec_dot;
    edge_cases();
    Batch z;
    z.clear();
    for (int i=0;i<8;i++) {
        auto p=q.tokens("Notebook "+to_string(10+i)+" opens with a description of");
        for (int j=0;j<int(p.size());j++) z.add(i,j,p[j],j+1==int(p.size()));
    }
    atlas_set_head(capture);
    check(!llama_decode(q.ctx,z.batch),"activation capture");
    llama_synchronize(q.ctx);
    atlas_set_head(nullptr);
    check(captured==8,"inactive output hook");
    for (int i=1;i<8;i++) check(memcmp(captured_inputs.data(),captured_inputs.data()+stride*i,stride),"repeated input");
    cout<<"batch,round,order,method,rows,seconds,checked_outputs,weight_bytes,chunk_scratch_bytes\n"<<setprecision(10);
    for (int b:{1,4,8}) {
        vector<float> base(vocab*b),values(vocab*b);
        native(t->data,captured_inputs.data(),base.data(),inputs,vocab,0,vocab,0,b);
        vector<int> methods=b==1 ? vector<int>{0,1,5} : vector<int>{0,1,2,3,4,5};
        int m=int(methods.size());
        for (int r=-1;r<6;r++) for (int i=0;i<m;i++) {
            int p=i%2 ? (i+1)/2 : (m-i/2)%m;
            if (m==3 && r>=3) p=m-1-p;
            auto& c=choices[methods[(p+r+m)%m]];
            auto fn=c.fn ? c.fn : native;
            fill(values.begin(),values.end(),NAN);
            auto start=Clock::now();
            for (int j=0;j<vocab;j+=64)
                fn(t->data,captured_inputs.data(),values.data(),inputs,vocab,j,min(j+64,vocab),0,b);
            double sec=ms(start)/1000;
            identical(base,values);
            cout<<b<<','<<r<<','<<i<<','<<c.name<<','<<vocab<<','<<sec<<','<<base.size()
                <<','<<ggml_nbytes(t)<<','<<c.scratch<<endl;
        }
    }
} catch(const exception& e) { cerr<<e.what()<<endl;return 1; }
