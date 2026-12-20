// SPDX-License-Identifier: MIT
// Score all 64-coordinate projections and rescore only rows above the learned
// number of standard deviations from the current query's mean.
#include "selector.hpp"
#include <chrono>
#include <iostream>

namespace {
using tiny::require;
using tiny::D;
using route::Selector;
#ifdef BA_PACK
// Enumerate active lanes in ascending order for each eight-row mask.
struct LaneTable {
    uint16_t index[256][8]{};
    uint8_t count[256]{};
    constexpr LaneTable() {
        for (int mask=0;mask<256;++mask)
            for (int j=0;j<8;++j)
                if (mask & (1<<j)) index[mask][count[mask]++]=uint16_t(j);
    }
};
constexpr LaneTable lanes;
#endif

struct Cut {
    int n;
    double tau;
    std::vector<uint16_t> ids;
    std::vector<int8_t> weights, axes, keys;
    std::vector<float> scales;
    std::vector<int32_t> scores;
    explicit Cut(std::string file, const draft::Head& full) {
        std::ifstream in(file+".ba",std::ios::binary);
        auto read=[&](void* p, size_t count) {
            require(bool(in.read(static_cast<char*>(p),count)),"cut input");
        };
        char tag[8]; int32_t h[4];
        read(tag,8); read(h,sizeof h);
        n=h[0]; tau=h[2]/10000.;
        require(!std::memcmp(tag,"BACUT001",8) && n>=4096 && n<=8192 &&
                n%16==0 && h[1]==D && h[3]==64 && tau>=0 && tau<=4,"cut header");
        auto load=[&](auto& a, size_t size) {
            a.resize(size); read(a.data(),size*sizeof(a[0]));
        };
        load(ids,n); load(weights,n*D); load(scales,n); load(axes,64*D); load(keys,64*n);
        require(in.peek()==EOF,"cut trailer");
        std::array<bool,tiny::V> seen{};
        for (int i=0; i<n; ++i) {
            auto id=ids[i];
            require(id<tiny::V && !seen[id],"cut id");
            seen[id]=true;
            auto r=full.map[id];
            require(scales[i]==full.scales[r] && !std::memcmp(&weights[i*D],&full.weights[r*D],D),
                    "cut row mismatch");
        }
        for (auto* a : {&weights, &axes, &keys})
            require(std::find(a->begin(),a->end(),-128)==a->end(),"byte range");
        scores.resize(n);
    }
    int top(const tiny::Row& h,int& visits) {
        draft::Query q;
        float scale=draft::Head::encode(h,q);
        int raw[64],peak=1;
        int8_t v[64];
        for (int i=0; i<64; ++i) {
            raw[i]=Selector::dot(q.data(),&axes[i*D]);
            peak=std::max(peak,std::abs(raw[i]));
        }
        for (int i=0; i<64; ++i) {
            int m=(127*std::abs(raw[i])+peak/2)/peak;
            v[i]=int8_t(raw[i]<0 ? -m : m);
        }
        auto total=vdupq_n_s64(0), square=total;
        for (int i=0; i<n; i+=4) {
            auto a=vdupq_n_s32(0), b=a,c=a,d=a;
            for (int j=0; j<64; j+=16) {
                auto p=vld1q_s8(v+j);
                const auto* key=keys.data()+64*i+j;
                a=draft::add(a,p,vld1q_s8(key));
                b=draft::add(b,p,vld1q_s8(key+64));
                c=draft::add(c,p,vld1q_s8(key+128));
                d=draft::add(d,p,vld1q_s8(key+192));
            }
            auto z=vpaddq_s32(vpaddq_s32(a,b),vpaddq_s32(c,d));
            vst1q_s32(scores.data()+i,z);
            total=vpadalq_s32(total,z);
            square=vmlal_s32(square,vget_low_s32(z),vget_low_s32(z));
            square=vmlal_high_s32(square,z,z);
        }
        double mean=double(vaddvq_s64(total))/n;
        double var=double(vaddvq_s64(square))/n-mean*mean;
        int cutoff=int(std::ceil(mean+tau*std::sqrt(std::max(0.,var))));
        float high=-INFINITY;
        int best=tiny::V;
        visits=0;
        auto visit=[&](int i) {
            ++visits;
            float score=float(Selector::dot(q.data(),&weights[i*D]))*(scale*scales[i]);
            if (score>high || (score==high && ids[i]<best)) {
                high=score; best=ids[i];
            }
        };
#ifdef BA_PACK
        uint16_t active[8192];
        int used=0;
        const uint16x8_t bits={1,2,4,8,16,32,64,128};
        const auto limit=vdupq_n_s32(cutoff);
        for (int i=0;i<n;i+=8) {
            auto a=vcgeq_s32(vld1q_s32(&scores[i]),limit);
            auto b=vcgeq_s32(vld1q_s32(&scores[i+4]),limit);
            auto valid=vcombine_u16(vmovn_u32(a),vmovn_u32(b));
            const unsigned mask=vaddvq_u16(vandq_u16(valid,bits));
            auto offset=vld1q_u16(lanes.index[mask]);
            // used <= i, so all eight stores fit even for the final block.
            vst1q_u16(active+used,vaddq_u16(vdupq_n_u16(uint16_t(i)),offset));
            used+=lanes.count[mask];
        }
        for (int i=0;i<used;++i) {
            if (i+8<used) __builtin_prefetch(weights.data()+active[i+8]*D,0,1);
            visit(active[i]);
        }
#else
        const uint32x4_t bits={1,2,4,8};
        auto limit=vdupq_n_s32(cutoff);
        for (int i=0;i<n;i+=4) {
            auto mask=vcgeq_s32(vld1q_s32(&scores[i]),limit);
            unsigned matches=vaddvq_u32(vandq_u32(mask,bits));
            while (matches) {
                visit(i+__builtin_ctz(matches));
                matches&=matches-1;
            }
        }
#endif
        if (!visits)
            visit(int(std::max_element(scores.begin(),scores.end())-scores.begin()));
        return best;
    }
};
} // namespace

int main() try {
    using Clock=std::chrono::steady_clock;
    const char* names[]={"full","prior4096","static4096","wide","cut4096","cut5120","cut6144","cut8192"};
    draft::Head full("shared"), prior("short4096");
    Selector fixed("static4096.ba"), wide("wide.ba");
    std::vector<Cut> adaptive;
    for (int j=4;j<8;++j) adaptive.emplace_back(names[j],full);
    std::ifstream input("follow.f32",std::ios::binary);
    std::ofstream out("follow-chosen.u16",std::ios::binary);
    std::cout<<"window,method,positions,matched,gain_vs_static4096,loss_vs_static4096,exact,max_exact,head_ns\n";
    for (int w=0; w<192; ++w) {
        uint64_t ns[8]{};
        int hits[8]{},gain[8]{},loss[8]{},visits[8]{},peak[8]{};
        for (int p=0; p<64; ++p) {
            tiny::Row h;
            require(bool(input.read(reinterpret_cast<char*>(h.data()),sizeof(h))),"missing state");
            for (auto v:h) require(std::isfinite(v),"invalid input");
            uint16_t y[8];
            for (int k : {0,1,7,2,6,3,5,4}) {
                int m=(k+w+p)%8;
                int count=m==0?draft::R:m==3?512:4096;
                auto start=Clock::now();
                int prediction=(m==0?full.top(h):m==1?prior.top(h):m==2?fixed.top(h):
                                m==3?wide.top(h):adaptive[m-4].top(h,count));
                auto end=Clock::now();
                ns[m]+=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
                visits[m]+=count; peak[m]=std::max(peak[m],count);
                require(prediction>=0 && prediction<tiny::V,"answer");
                y[m]=uint16_t(prediction);
            }
            out.write(reinterpret_cast<char*>(y),sizeof(y));
            for (int m=0;m<8;++m) {
                hits[m]+=y[m]==y[0];
                gain[m]+=y[m]==y[0] && y[2]!=y[0];
                loss[m]+=y[m]!=y[0] && y[2]==y[0];
            }
        }
        for (int m=0;m<8;++m)
            std::cout<<w<<','<<names[m]<<",64,"<<hits[m]<<','<<gain[m]<<','<<loss[m]
                     <<','<<visits[m]<<','<<peak[m]<<','<<(w?ns[m]:0)<<'\n';
        if (w%16==15) std::cout.flush();
    }
    require(input.peek()==EOF && bool(out.flush()),"panel or output");
} catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
