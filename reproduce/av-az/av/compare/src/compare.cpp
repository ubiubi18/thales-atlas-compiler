// Only select the matching proposal for this target. See the accompanying notices.
#include "au2_runtime.hpp"
#include <cassert>
#include <iomanip>
#include <array>
#if !defined(__aarch64__) || defined(__ARM_FEATURE_MATMUL_INT8)
#error "Use ARM64 NEON or SDOT without I8MM"
#endif

#ifdef __ARM_FEATURE_DOTPROD
namespace fp {
constexpr int QK_K=256;
using ggml_half=ggml_fp16_t;
const auto& kvalues_iq4nl=iq_values;
struct block_iq4_xs { ggml_half d; uint16_t scales_h; uint8_t scales_l[4], qs[128]; };
struct block_q8_K { float d; int8_t qs[256]; int16_t bsums[16]; };
struct block_q8_Kx4 { float d[4]; int8_t qs[1024]; int16_t bsums[64]; };
static_assert(sizeof(block_iq4_xs)==136 && sizeof(block_q8_K)==292 && sizeof(block_q8_Kx4)==1168);
#define UNUSED(x) ((void)(x))
// Unreachable scalar fallbacks, only the SDOT path is enabled for this build.
void ggml_gemv_iq4_xs_8x8_q8_K_generic(...) { abort(); }
void ggml_gemm_iq4_xs_8x8_q8_K_generic(...) { abort(); }
#include "fastpath.inc"
static_assert(sizeof(block_iq4_xsx8)==8*136);
#undef UNUSED

void repack(const uint8_t* w, int blocks, int rows, block_iq4_xsx8* packed) {
    for(int col=0;col<rows;col+=8) for(int k=0;k<blocks;k++) {
        block_iq4_xs a[8];
        for(int j=0;j<8;j++) memcpy(&a[j],w+((col+j)*blocks+k)*136,136);
        packed[col/8*blocks+k]=make_block_iq4_xsx8(a,8);
    }
}
void panel(const block_q8_K* x,int blocks,int batch,block_q8_Kx4* packed) {
    // The dot-product implementation reads only d and qs. Sum fields are unused.
    for(int t=0;t+4<=batch;t+=4) for(int k=0;k<blocks;k++) {
        auto& dst=packed[t/4*blocks+k];
        for(int r=0;r<4;r++) {
            const auto& src=x[(t+r)*blocks+k];
            dst.d[r]=src.d;
            for(int j=0;j<256;j+=8) memcpy(dst.qs+q8_Kx4_offset(j,r),src.qs+j,8);
        }
    }
}
}
using InputBlock=fp::block_q8_K;
#else
namespace proposed {
constexpr int QK_K=256;
using ggml_half=ggml_fp16_t;
struct block_q5_K {
    struct { struct { ggml_half d,dmin; } GGML_COMMON_AGGR_S; } GGML_COMMON_AGGR_U;
    uint8_t scales[12], qh[32], qs[128];
};
struct block_q8_K { float d; int8_t qs[256]; int16_t bsums[16]; };
struct block_q8_Kx4 { float d[4]; int8_t qs[1024]; int16_t bsums[64]; };
#define UNUSED(x) ((void)(x))
#include "q5.inc"
#undef UNUSED
static_assert(sizeof(block_q5_K)==176 && sizeof(block_q5_Kx8)==1408);
static_assert(sizeof(block_q8_K)==292 && sizeof(block_q8_Kx4)==1168);

void repack(const uint8_t* w, block_q5_Kx8* packed) {
    for(int col=0;col<au::vocab;col+=8) for(int k=0;k<au::blocks;k++) {
        block_q5_K a[8];
        for(int j=0;j<8;j++) memcpy(&a[j],w+((col+j)*au::blocks+k)*176,176);
        packed[col/8*au::blocks+k]=make_block_q5_Kx8(a,8);
    }
}
void panel(const block_q8_K* x,int batch,block_q8_Kx4* packed) {
    for(int t=0;t+4<=batch;t+=4) for(int k=0;k<au::blocks;k++) {
        auto& dst=packed[t/4*au::blocks+k];
        for(int r=0;r<4;r++) {
            const auto& src=x[(t+r)*au::blocks+k];
            dst.d[r]=src.d;
            for(int j=0;j<32;j++) memcpy(dst.qs+j*32+r*8,src.qs+j*8,8);
            for(int j=0;j<4;j++) memcpy(dst.bsums+j*16+r*4,src.bsums+j*4,4*sizeof(int16_t));
        }
    }
}
}
using InputBlock=proposed::block_q8_K;
#endif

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

template<bool head>
static void measure(const ggml_tensor* tensor,const string& name,const vector<uint8_t>& inputs) {
    const int n=tensor->ne[0], rows=tensor->ne[1], blocks=n/256;
    const auto w=static_cast<const uint8_t*>(tensor->data);
    check(tensor->type==(head ? GGML_TYPE_Q5_K : GGML_TYPE_IQ4_XS) &&
          ggml_is_contiguous(tensor) && rows%16==0 && n%256==0 &&
          inputs.size()==size_t(blocks*8*292),"invalid dimensions");
    check(head ? n==1024 && rows==au::vocab :
          (n==1024 && rows==3072) || (n==3072 && rows==1024),"unexpected projection");
    vector<InputBlock> x(8*blocks);
    memcpy(x.data(),inputs.data(),inputs.size());
    const auto dot=ggml_get_type_traits_cpu(tensor->type)->vec_dot;
    // The per-row b13467 CPU dot is both the reference and a timed control.
    auto baseline=[&](float* y,int b) {
        for(int i=0;i<rows;i++) for(int j=0;j<b;j++)
            dot(n,y+j*rows+i,0,w+tensor->nb[1]*i,0,x.data()+j*blocks,0,1);
    };
    vector<float> all(rows*8);
    baseline(all.data(),8);

#ifdef __ARM_FEATURE_DOTPROD
    constexpr bool has_peer=!head;
    constexpr const char* peer="fastpath64";
    vector<fp::block_iq4_xsx8> packed(has_peer ? rows/8*blocks : 0);
    vector<fp::block_q8_Kx4> panel(has_peer ? 2*blocks : 0);
    auto repack=[&]{ fp::repack(w,blocks,rows,packed.data()); };
    auto other=[&](float* out,int batch){
        fp::panel(x.data(),blocks,batch,panel.data());
        int bulk=batch/4*4;
        if(bulk) fp::ggml_gemm_iq4_xs_8x8_q8_K(n,out,rows,packed.data(),panel.data(),bulk,rows);
        for(int b=bulk;b<batch;b++)
            fp::ggml_gemv_iq4_xs_8x8_q8_K(n,out+b*rows,rows,packed.data(),x.data()+b*blocks,1,rows);
    };
#else
    constexpr bool has_peer=head;
    constexpr const char* peer="pr33374";
    vector<proposed::block_q5_Kx8> packed(has_peer ? rows/8*blocks : 0);
    vector<proposed::block_q8_Kx4> panel(has_peer ? 2*blocks : 0);
    auto repack=[&]{ proposed::repack(w,packed.data()); };
    auto other=[&](float* out,int batch){
        proposed::panel(x.data(),batch,panel.data());
        int bulk=batch/4*4;
        if(bulk) proposed::ggml_gemm_q5_K_8x8_q8_K(n,out,rows,packed.data(),panel.data(),bulk,rows);
        for(int b=bulk;b<batch;b++)
            proposed::ggml_gemv_q5_K_8x8_q8_K(n,out+b*rows,rows,packed.data(),x.data()+b*blocks,1,rows);
    };
#endif
    const int permutations[6][3]={{0,1,2},{1,2,0},{2,0,1},{2,1,0},{1,0,2},{0,2,1}};
    const int reps=head ? 1 : 6;
    for(int batch=1;batch<=8;batch++) {
        vector<float> out(rows*batch);
        auto atlas=[&](){
            for(int i=0;i<rows;i+=16)
                au2::run<head>(w,x.data(),out.data(),n,rows,i,i+16,0,batch);
        };
        // One discarded pass before six measured rounds, with all method orders.
        for(int trial=-1;trial<6;trial++) {
            double setup=0;
            if constexpr(has_peer) {
                auto start=Clock::now();
                repack();
                setup=ms(start);
            }
            for(int order=0;order<(has_peer?3:2);order++) {
                int id=has_peer ? permutations[trial<0?0:trial][order] : (order+trial+2)%2;
                fill(out.begin(),out.end(),NAN);
                auto start=Clock::now();
                for(int r=0;r<reps;r++) {
                    if(id==0) baseline(out.data(),batch);
                    if(id==1) atlas();
                    if(id==2) other(out.data(),batch);
                    barrier_memory();
                }
                double elapsed=ms(start)/reps;
                size_t different=0;
                double worst=0, ss=0;
                int changed=0;
                for(size_t i=0;i<out.size();++i) {
                    check(isfinite(all[i]) && isfinite(out[i]),"non-finite output");
                    different+=memcmp(&out[i],&all[i],4)!=0;
                    double error=abs(double(out[i])-all[i]);
                    worst=max(worst,error);
                    ss+=error*error;
                }
                for(int b=0;b<batch;b++) {
                    auto y=out.begin()+b*rows, z=all.begin()+b*rows;
                    changed+=(max_element(y,y+rows)-y)!=(max_element(z,z+rows)-z);
                }
                check(id==2 ? worst<1e-3 : different==0,"numerical mismatch");
                cout<<name<<','<<n<<','<<rows<<','<<batch<<','<<trial<<','<<order<<','
                    <<(id==0?"dot":id==1?"thales":peer)<<','<<reps<<','<<elapsed<<','
                    <<(id==2?setup:0.)<<','<<(id==2?packed.size()*sizeof(packed[0]):0)<<','
                    <<(id==2?panel.size()*sizeof(panel[0]):0)<<','<<out.size()<<','<<different
                    <<','<<worst<<','<<sqrt(ss/out.size())<<','<<changed<<endl;
            }
        }
    }
}

int main() try {
    Sample sample;
    Model q("compact.gguf",collect,&sample);
    vector<uint8_t> gate,down,head;
    atlas_set_head(observe);
    for(string prompt:{"The valley at sunrise","In the corner of the hall","A book about history",
                       "With a compass","A cup of tea","The new laboratory","One thousand years ago",
                       "Early in the afternoon"}) {
        calls=0;
        auto pair=get_sample(q,sample,prompt);
        check(calls==1,"missing vocabulary activation");
        auto a=quant(pair.gate), c=quant(pair.down);
        gate.insert(gate.end(),a.begin(),a.end());
        down.insert(down.end(),c.begin(),c.end());
        head.insert(head.end(),captured.begin(),captured.end());
    }
    atlas_set_head(nullptr);
    cout<<setprecision(10)<<"matrix,width,rows,batch,trial,order,method,repeats,ms,repack_ms,"
          "repack_bytes,panel_bytes,outputs,bit_diff,max_abs,rmse,top_row_changes\n";
    measure<false>(tensor(q,"blk.24.ffn_gate.weight"),"gate",gate);
    measure<false>(tensor(q,"blk.24.ffn_down.weight"),"down",down);
    measure<true>(tensor(q,"token_embd.weight"),"head",head);
} catch(const exception& e) { cerr<<e.what()<<endl;return 1; }
