// Compare the actual 16-row chunk layout on real Qwen3 activations.
#ifdef ATLAS_AU2_A72
#include "au2_a72.hpp"
#else
#include "au2_quant.hpp"
#endif
using namespace au2;
static array<uint8_t,au::stride> captured;
static atomic<int> calls{0};

static void observe(const void* w,const void* x,void* y,int n,int rows,
                    int start,int end,int from,int until) {
    if(!start) {
        if(from!=0 || until!=1) abort();
        memcpy(captured.data(),x,captured.size());
        calls.fetch_add(1,memory_order_relaxed);
    }
    au::apply<1>(w,x,y,n,rows,start,end,from,until);
}

template<bool head> void bench(string name,const ggml_tensor* tensor,const vector<uint8_t>& x,int b) {
    const int n=tensor->ne[0],rows=tensor->ne[1],stride=n/256*292;
    const auto* w=static_cast<const uint8_t*>(tensor->data);
    check(tensor->type==(head ? GGML_TYPE_Q5_K : GGML_TYPE_IQ4_XS) &&
          x.size()==size_t(8*stride) && ggml_is_contiguous(tensor),"invalid replay");
    auto ref=ggml_get_type_traits_cpu(tensor->type)->vec_dot;
    vector<float> expected(rows*b), actual(rows*b);
    for(int col=0;col<b;col++) for(int row=0;row<rows;row++)
        ref(n,&expected[col*rows+row],0,w+tensor->nb[1]*row,0,x.data()+stride*col,0,1);
#ifdef ATLAS_AU2_A72
    auto options=a72::candidates2<head>(b);
#else
    auto options=candidates<head>(b);
#endif
    int m=int(options.size());
    const int reps=head ? 1 : 3;
    for(int r=-1;r<m;++r) for(int j=0;j<m;j++) {
        int p=j%2 ? (j+1)/2 : (m-j/2)%m;
        auto& tag=options[(p+max(0,r))%m];
        fill(actual.begin(),actual.end(),NAN);
        auto start=Clock::now();
        for(int iter=0;iter<reps;++iter) for(int i=0;i<rows;i+=16)
            tag.second(w,x.data(),actual.data(),n,rows,i,min(i+16,rows),0,b);
        double elapsed=ms(start)/reps;
        if(memcmp(expected.data(),actual.data(),expected.size()*sizeof(float))) {
            for(size_t i=0;i<expected.size();++i) if(expected[i]!=actual[i]) {
                cerr<<name<<" "<<b<<" "<<tag.first<<" "<<i<<" "<<hexfloat<<expected[i]<<" "<<actual[i]<<endl;
                throw runtime_error("different result");
            }
        }
        identical(actual,expected);
        cout<<name<<','<<b<<','<<r<<','<<j<<','<<tag.first<<','<<n<<','<<rows<<','<<reps<<','
            <<elapsed<<','<<expected.size()<<endl;
    }
}

int main() try {
    Sample sample;
    Model q("compact.gguf",collect,&sample);
    vector<uint8_t> x[3];
    atlas_set_head(observe);
    for(string prompt:{"The valley at sunrise","In the corner of the hall","A book about history",
                       "With a compass","A cup of tea","The new laboratory","One thousand years ago",
                       "Early in the afternoon"}) {
        calls=0;
        auto s=get_sample(q,sample,prompt);
        check(calls==1,"missing vocabulary activation");
        auto a=quant(s.gate), c=quant(s.down);
        x[0].insert(x[0].end(),a.begin(),a.end());
        x[1].insert(x[1].end(),c.begin(),c.end());
        x[2].insert(x[2].end(),captured.begin(),captured.end());
    }
    atlas_set_head(nullptr);
    cout<<setprecision(10)<<"matrix,batch,round,order,method,width,rows,repeats,ms,checked_outputs\n";
    for(int b:{4,8}) {
        bench<false>("gate",tensor(q,"blk.24.ffn_gate.weight"),x[0],b);
        bench<false>("down",tensor(q,"blk.24.ffn_down.weight"),x[1],b);
        bench<true>("head",tensor(q,"token_embd.weight"),x[2],b);
    }
} catch(const exception& e) { cerr<<e.what()<<endl;return 1; }
