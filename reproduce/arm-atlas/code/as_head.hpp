// Lossless coding of the Qwen3 Q5_K vocabulary. The histogram and encoder are
// discarded after packing. The decoder uses only the stored lengths and byte streams.
#pragma once
#include "au_head.hpp"
#include <queue>

namespace words {
using namespace au;
#ifdef AS_HEAD_PILOT
constexpr int rows_per_group=64;
constexpr auto setup_path="../raw/as-head64-setup.csv";
#else
constexpr int rows_per_group=16;
constexpr auto setup_path="../raw/as-head-setup.csv";
#endif
constexpr int groups=vocab/rows_per_group;
static_assert(vocab%rows_per_group==0);

struct Symbol {
    uint16_t code=0, width=0;
};

// Derive the canonical prefix code, storing the first prefix bit in the low bit.
inline vector<Symbol> canonical(const vector<uint8_t>& depths) {
    vector<Symbol> code(depths.size());
    uint32_t next=0;
    for(int width=1;width<=16;++width) {
        next*=2;
        for(size_t i=0;i<depths.size();++i) if(depths[i]==width) {
            uint16_t bits=0;
            for(int j=0;j<width;++j) bits=uint16_t(2*bits+((next>>j)&1));
            code[i]={bits,uint16_t(width)};
            ++next;
        }
    }
    check(next==65536,"incomplete Huffman tree");
    return code;
}

inline vector<uint8_t> lengths(const vector<int>& histogram) {
    using Node=pair<int,int>;
    priority_queue<Node,vector<Node>,greater<Node>> heap;
    const int size=int(histogram.size());
    for(int i=0;i<size;++i) {
        check(histogram[i]>0,"expected all Q5_K codes");
        heap.emplace(histogram[i],i);
    }
    vector<int> parent(2*size-1);
    for(int next=size;next<2*size-1;++next) {
        Node a=heap.top(); heap.pop();
        Node b=heap.top(); heap.pop();
        parent[a.second]=parent[b.second]=next;
        heap.emplace(a.first+b.first,next);
    }
    vector<uint8_t> depth(size);
    for(int i=0;i<size;++i) {
        for(int p=i;parent[p];p=parent[p]) ++depth[i];
        check(depth[i]<=16,"unsupported Huffman depth");
    }
    return depth;
}

template<int count> struct Packed {
    vector<uint8_t> depths,body;
    vector<uint32_t> offsets;
    vector<Symbol> lookup;
    uint32_t mask=0;

    template<class Emit> static void scan(const uint8_t* w,Emit emit) {
        for(int g=0;g<8;++g) {
            const uint8_t* low=w+48+32*(g/2);
            for(int i=0;i<32;i+=count) {
                unsigned symbol=0;
                for(int k=0;k<count;++k) {
                    unsigned q=((low[i+k]>>(4*(g%2)))&15u) | (((w[16+i+k]>>g)&1u)<<4);
                    symbol|=q<<(5*k);
                }
                emit(symbol);
            }
        }
    }

    void fit(const uint8_t* input) {
        vector<int> histogram(1<<(5*count));
        for(int i=0;i<vocab*blocks;++i) scan(input+i*176,[&](unsigned v){++histogram[v];});
        depths=lengths(histogram);
        auto book=canonical(depths);
        body.reserve(size_t(vocab)*row_bytes);
        for(int g=0;g<groups;++g) {
            offsets.push_back(uint32_t(body.size()));
            auto src=input+g*rows_per_group*row_bytes;
            for(int j=0;j<rows_per_group*blocks;++j) {
                auto p=src+176*j;
                body.insert(body.end(),p,p+16);
            }
            uint32_t buffer=0;
            int bits=0;
            for(int j=0;j<rows_per_group*blocks;++j) {
                scan(src+176*j,[&](unsigned v) {
                    auto s=book[v];
                    buffer|=uint32_t(s.code)<<bits;
                    bits+=s.width;
                    while(bits>=8) {
                        body.push_back(uint8_t(buffer));
                        buffer>>=8;
                        bits-=8;
                    }
                });
            }
            if(bits) body.push_back(uint8_t(buffer));
        }
        offsets.push_back(uint32_t(body.size()));
        // Safe final unaligned 32-bit lookup. Count padding in storage.
        body.insert(body.end(),3,0);
    }

    void prepare() {
        auto book=canonical(depths);
        lookup.resize(1u<<*max_element(depths.begin(),depths.end()));
        mask=uint32_t(lookup.size()-1);
        for(size_t i=0;i<book.size();++i) {
            auto s=book[i];
            for(size_t j=s.code;j<lookup.size();j+=1u<<s.width) lookup[j]={uint16_t(i),s.width};
        }
    }

    size_t bytes() const {
        return depths.size()+body.size()+4*offsets.size();
    }

    void decode(int group,uint8_t* dst) const {
        const auto* meta=body.data()+offsets[group];
        const auto* stream=meta+rows_per_group*blocks*16;
        uint32_t pos=0;
        for(int j=0;j<rows_per_group*blocks;++j) {
            uint8_t* w=dst+j*176;
            memcpy(w,meta+16*j,16);
            memset(w+16,0,160);
            for(int g=0;g<8;++g) {
                uint8_t* low=w+48+32*(g/2);
                for(int i=0;i<32;i+=count) {
                    uint32_t word;
                    memcpy(&word,stream+(pos>>3),4);
                    auto s=lookup[(word>>(pos&7))&mask];
                    pos+=s.width;
                    for(int k=0;k<count;++k) {
                        auto v=s.code>>(5*k);
                        low[i+k]|=uint8_t((v&15)<<(4*(g%2)));
                        w[16+i+k]|=uint8_t(((v>>4)&1)<<g);
                    }
                }
            }
        }
        if(stream+((pos+7)/8)!=body.data()+offsets[group+1]) abort();
    }

    void check_all(const uint8_t* src) const {
        array<uint8_t,rows_per_group*row_bytes> buf;
        for(int g=0;g<groups;++g) {
            decode(g,buf.data());
            check(!memcmp(buf.data(),src+g*buf.size(),buf.size()),"Q5_K byte difference");
        }
    }
};
} // namespace words
