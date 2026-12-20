// SPDX-License-Identifier: MIT
// Frozen complementary projections for the original AY Q8 rows.
#pragma once
#include "../../av-az/ay/heads.hpp"

namespace route {
using tiny::require;
using tiny::D;
constexpr int K = 512;

struct Selector {
    uint32_t keep, rank, n, pool, take;
    std::vector<uint16_t> ids;
    std::vector<int8_t> weights, directions, keys;
    std::vector<float> scales;

    explicit Selector(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        auto read = [&](void* dst, size_t bytes) {
            if (bytes) require(bool(f.read(static_cast<char*>(dst), bytes)), "short model");
        };
        char tag[8];
        uint32_t hdr[6];
        read(tag,8);
        read(hdr,sizeof(hdr));
        keep=hdr[0]; rank=hdr[1]; n=hdr[2]; pool=hdr[4]; take=hdr[5];
        require(!std::memcmp(tag,"BAPROJ02",8) && hdr[3]==D, "format");
        if (rank) {
            require((keep==0 || keep==256 || keep==384 || keep==448) &&
                    (rank==16 || rank==32 || rank==64) && (pool==4096 || pool==8192) &&
                    (take==1 || take==2 || take==4 || take==8), "projector shape");
            require((K-keep)%take==0 && pool*take/(K-keep)<=1024, "group shape");
        } else {
            require(!take && !pool && (keep==K || keep==4096), "fixed shape");
        }
        require(n==keep+pool, "row count");
        auto load = [&](auto& a, size_t count) {
            a.resize(count);
            read(a.data(), count*sizeof(a[0]));
        };
        load(ids,n); load(weights,n*D); load(scales,n);
        load(directions,rank*D); load(keys,rank*pool);
        require(f.peek()==EOF, "unexpected model trailer");
        std::array<bool,tiny::V> seen{};
        for (auto id: ids) {
            require(id<tiny::V && !seen[id], "duplicate or invalid token");
            seen[id]=true;
        }
        for (float scale: scales) require(std::isfinite(scale) && scale>=0, "weight scale");
        for (auto* a : {&weights, &directions, &keys})
            require(std::find(a->begin(),a->end(),-128)==a->end(), "byte range");
    }

    static int dot(const int8_t* a, const int8_t* b) {
        auto x=vdupq_n_s32(0), y=x, z=x;
        for (int j=0; j<D; j+=48) {
            x=draft::add(x,vld1q_s8(a+j),vld1q_s8(b+j));
            y=draft::add(y,vld1q_s8(a+j+16),vld1q_s8(b+j+16));
            z=draft::add(z,vld1q_s8(a+j+32),vld1q_s8(b+j+32));
        }
        return vaddvq_s32(vaddq_s32(vaddq_s32(x,y),z));
    }

    template<int M>
    void screen(const draft::Query& q, int* selected) const {
        int32_t raw[M];
        int peak=1;
        for (int i=0; i<M; ++i) {
            raw[i]=dot(q.data(), directions.data()+i*D);
            peak=std::max(peak,std::abs(raw[i]));
        }
        int8_t projected[M];
        for (int i=0; i<M; ++i) {
            const int a=(127*std::abs(raw[i])+peak/2)/peak;
            projected[i]=int8_t(raw[i]<0 ? -a : a);
        }

        const int width=int(pool*take/(K-keep));
        for (int start=0; start<int(pool); start+=width) {
            int32_t scores[1024];
            for (int offset=0; offset<width; offset+=4) {
                const auto* key=keys.data()+(start+offset)*M;
                auto a=vdupq_n_s32(0), b=a, c=a, d=a;
                for (int j=0; j<M; j+=16) {
                    auto x=vld1q_s8(projected+j);
                    a=draft::add(a,x,vld1q_s8(key+j));
                    b=draft::add(b,x,vld1q_s8(key+j+M));
                    c=draft::add(c,x,vld1q_s8(key+j+2*M));
                    d=draft::add(d,x,vld1q_s8(key+j+3*M));
                }
                // Encode the tie break in the low bits. Width is a power of
                // two and the maximum score magnitude is 64*127*127.
                auto sums=vpaddq_s32(vpaddq_s32(a,b),vpaddq_s32(c,d));
                const int32x4_t desc={-1,-2,-3,-4};
                auto order=vaddq_s32(desc,vdupq_n_s32(width-offset));
                vst1q_s32(scores+offset,vmlaq_n_s32(order,sums,width));
            }
            for (unsigned r=0; r<take; ++r) {
                auto high=vld1q_s32(scores);
                for (int j=4; j<width; j+=4)
                    high=vmaxq_s32(high,vld1q_s32(scores+j));
                int pos=~vmaxvq_s32(high)&(width-1);
                scores[pos]=INT32_MIN;
                *selected++=int(keep)+start+pos;
            }
        }
    }

    int top(const tiny::Row& h) const {
        draft::Query q;
        float scale=draft::Head::encode(h,q);
        int selected[K];
        if (rank==16) screen<16>(q,selected);
        if (rank==32) screen<32>(q,selected);
        if (rank==64) screen<64>(q,selected);
        float high=-INFINITY;
        int best=tiny::V;
        auto visit=[&](int i) {
            const float s=float(dot(q.data(), weights.data()+i*D))*(scale*scales[i]);
            if (s>high || (s==high && ids[i]<best)) {
                high=s;
                best=ids[i];
            }
        };
        for (unsigned i=0; i<keep; ++i) visit(int(i));
        if (rank)
            for (int i=0; i<K-int(keep); ++i) visit(selected[i]);
        return best;
    }
};
} // namespace route
