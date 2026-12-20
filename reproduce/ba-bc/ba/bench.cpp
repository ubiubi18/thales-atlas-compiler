// SPDX-License-Identifier: MIT
#include "selector.hpp"
#include <chrono>
#include <iostream>

using tiny::require;
using Clock=std::chrono::steady_clock;

int main(int argc, char** argv) try {
    constexpr int M=15;
    require(argc==M-2, "expected twelve model names in the order of models.csv");
    std::array<std::string,M> names={"full","prior512","prior4096"};
    draft::Head full("shared"), short1("short512"), short2("short4096");
    std::vector<route::Selector> heads;
    for (int i=3; i<M; ++i) {
        names[i]=argv[i-2];
        heads.emplace_back(names[i]+".ba");
        const auto& a=heads.back();
        for (unsigned j=0; j<a.n; ++j) {
            unsigned r=full.map[a.ids[j]];
            require(a.scales[j]==full.scales[r] &&
                    !std::memcmp(&a.weights[j*tiny::D],&full.weights[r*tiny::D],tiny::D),
                    "row mismatch");
        }
    }
    std::ifstream input("test.f32",std::ios::binary);
    std::ofstream out("chosen.u16",std::ios::binary);
    std::cout << "window,method,positions,matched,gain_vs_prior4096,loss_vs_prior4096,head_ns\n";
    for (int w=0; w<256; ++w) {
        uint64_t ns[M]{};
        int hits[M]{}, gained[M]{}, lost[M]{};
        for (int p=0; p<64; ++p) {
            tiny::Row h;
            require(bool(input.read(reinterpret_cast<char*>(h.data()),sizeof(h))),"missing state");
            for (float v:h) require(std::isfinite(v),"nonfinite input");
            uint16_t y[M];
            for (int k=0; k<M; ++k) {
                // In the 255 measured windows every method visits every position equally.
                int m=(w+p+((p&1)?M-k:k))%M;
                auto start=Clock::now();
                int a=(m==0?full.top(h):m==1?short1.top(h):m==2?short2.top(h):heads[m-3].top(h));
                auto end=Clock::now();
                ns[m]+=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
                require(a>=0 && a<tiny::V,"answer");
                y[m]=uint16_t(a);
            }
            out.write(reinterpret_cast<char*>(y),sizeof(y));
            for (int m=0;m<M;++m) {
                hits[m]+=y[m]==y[0];
                gained[m]+=y[m]==y[0] && y[2]!=y[0];
                lost[m]+=y[m]!=y[0] && y[2]==y[0];
            }
        }
        for (int m=0;m<M;++m)
            std::cout<<w<<','<<names[m]<<",64,"<<hits[m]<<','<<gained[m]<<','<<lost[m]
                     <<','<<(w?ns[m]:0)<<'\n';
        if (w%16==15) std::cout.flush();
    }
    require(input.peek()==EOF && bool(out.flush()),"panel length or output");
} catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
