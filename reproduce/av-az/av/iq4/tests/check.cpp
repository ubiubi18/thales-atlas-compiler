// Standalone functional check of two arithmetic functions from llama.cpp PR 30165.
// Original test code under MIT. Upstream excerpts are covered by LICENSE.ggml.
#include <arm_neon.h>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#if !defined(__aarch64__) || !defined(__ARM_NEON)
#error "This check needs AArch64 NEON"
#endif

constexpr int QK8_0 = 32;
#define GGML_RESTRICT __restrict
#define GGML_CPU_FP16_TO_FP32(x) static_cast<float>(x)
#define UNUSED(x) ((void)(x))
static int ggml_cpu_has_neon() { return 1; }
struct block_q8_0 { float16_t d; int8_t qs[32]; };
struct block_q8_0x4 { float16_t d[4]; int8_t qs[128]; };
struct block_iq4_nlx4 { float16_t d[4]; uint8_t qs[64]; };
static_assert(sizeof(block_q8_0)==34 && sizeof(block_q8_0x4)==136 && sizeof(block_iq4_nlx4)==72);
// ggml/src/ggml-common.h at the revision in README.md
static constexpr int8_t kvalues_iq4nl[] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

#include "../src/reference.inc"
namespace proposed {
#include "../src/arm.inc"
}
namespace corrected {
#include "corrected.inc"
}

#ifdef __ARM_FEATURE_DOTPROD
constexpr bool dotprod=true;
#else
constexpr bool dotprod=false;
#endif

struct Results {
    size_t total=0, before=0, after=0;
    void compare(float expected,float actual,float fix) {
        ++total;
        before+=expected!=actual;
        after+=expected!=fix;
    }
    void report(const char* test) const {
        std::printf("%s,%s,%zu,%zu,%zu\n",dotprod ? "dotprod":"neon",test,total,before,after);
    }
};

int main() {
    std::mt19937 rng(30165);
    Results basis,gemv,gemm;
    // Unit scales and small integer magnitudes isolate the reductions from
    // rounding differences. Each exact dot fits within 24 significant bits.
    for(int trial=0;trial<32+4096;trial++) {
        const bool one=trial<32;
        int blocks=one ? 1 : 1+int(rng()%8);
        int cols=one ? 4 : 4*(1+int(rng()%4));
        int rows=one ? 4 : 4*(1+int(rng()%2));
        int stride=cols+4;
        std::vector<block_iq4_nlx4> weights(blocks*cols/4);
        std::vector<block_q8_0x4> inputs(blocks*rows/4);
        std::vector<block_q8_0> single(blocks);
        for(auto& w:weights) {
            for(auto& v:w.d) v=1;
            for(auto& v:w.qs) v=one ? 0x88 : uint8_t(rng()%256);
        }
        for(int i=0;i<rows;i++) for(int b=0;b<blocks;b++) {
            auto& in=inputs[i/4*blocks+b];
            in.d[i%4]=1;
            single[b].d=1;
            for(int j=0;j<32;j++) {
                int8_t value=one ? int8_t(j==trial) : int8_t(int(rng()%256)-128);
                in.qs[16*(j/4)+(i%4)*4+j%4]=value;
                if(i==0) single[b].qs[j]=value;
            }
        }
        std::vector<float> e(stride*rows),a(stride*rows),c(stride*rows);
        const int n=32*blocks;
        auto w=weights.data();
        auto x=single.data();
        ggml_gemv_iq4_nl_4x4_q8_0_generic(n,e.data(),stride,w,x,1,cols);
        proposed::ggml_gemv_iq4_nl_4x4_q8_0(n,a.data(),stride,w,x,1,cols);
        corrected::ggml_gemv_iq4_nl_4x4_q8_0(n,c.data(),stride,w,x,1,cols);
        for(int j=0;j<cols;j++) {
            if(one) assert(e[j]==1);
            (one?basis:gemv).compare(e[j],a[j],c[j]);
        }
        if(trial==4) {
            for(const auto list:{&e,&a,&c}) {
                for(int j=0;j<4;++j) std::fprintf(stderr,"%g%c",(*list)[j],j==3?'\n':' ');
            }
        }
        auto y=inputs.data();
        auto previous=e;
        ggml_gemm_iq4_nl_4x4_q8_0_generic(n,e.data(),stride,w,y,rows,cols);
        proposed::ggml_gemm_iq4_nl_4x4_q8_0(n,a.data(),stride,w,y,rows,cols);
        corrected::ggml_gemm_iq4_nl_4x4_q8_0(n,c.data(),stride,w,y,rows,cols);
        for(int j=0;j<cols;j++) assert(previous[j]==e[j]);
        for(int i=0;i<rows;i++) for(int j=0;j<cols;j++) {
            int idx=i*stride+j;
            gemm.compare(e[idx],a[idx],c[idx]);
        }
    }
    std::puts("path,test,outputs,pr_mismatches,corrected_mismatches");
    basis.report("gemv_basis");
    gemv.report("gemv_random");
    gemm.report("gemm_all");
    if(basis.after || gemv.after || gemm.after || gemm.before) return 1;
    if(dotprod) return (basis.before || gemv.before) ? 1 : 0;
    return (basis.before && gemv.before) ? 0 : 1;
}
