// Inverse of compact.py on little-endian Apple Silicon.
#pragma once
#include <arm_acle.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace packet {
constexpr uint32_t L=1u<<23, M=4096;
constexpr size_t Max=44667, Header=9;

inline uint32_t checksum(const uint8_t* src,size_t n) {
    uint32_t value=~0u;
    while (n>=8) {
        uint64_t word;
        std::memcpy(&word,src,8);
        value=__crc32d(value,word);
        src+=8;
        n-=8;
    }
    while (n--) value=__crc32b(value,*src++);
    return ~value;
}

struct Source {
    const uint8_t* p;
    const uint8_t* end;
    bool take(void* dst,size_t n) {
        if (static_cast<size_t>(end-p)<n) return false;
        std::memcpy(dst,p,n);
        p+=n;
        return true;
    }

    bool table(uint32_t* entries,unsigned symbols) {
        unsigned start=0;
        for (unsigned s=0;s<symbols;++s) {
            if (p==end) return false;
            unsigned f=*p++;
            if (f>=128) {
                if (p==end) return false;
                f=(f&127)+128*(*p++);
            }
            if (start+f>M) return false;
            // Each slot stores the symbol, its frequency minus one and its local rank.
            for (unsigned k=0;k<f;++k) entries[start++]=s|((f-1)<<8)|(k<<20);
        }
        return start==M;
    }

    template<unsigned Bits,int Bias=0>
    bool block(uint8_t* dst,size_t n,unsigned symbols,bool compressed) {
        if (!compressed) return take(dst,n);
        uint32_t entries[M],state[4];
        if (!table(entries,symbols) || !take(state,sizeof(state))) return false;
        for (auto v:state) if (v<L || v>=L*256u) return false;
        for (size_t i=0;i<n;i+=Bits) {
            uint64_t packed=0;
            #pragma clang loop unroll(full)
            for (int k=0;k<8;++k) {
                auto& v=state[k%4];
                auto hit=entries[v&(M-1)];
                packed|=uint64_t(uint8_t(hit-Bias))<<(k*Bits);
                v=(v>>12)*(1+((hit>>8)&4095))+(hit>>20);
                while (v<L) {
                    if (p==end) return false;
                    v=256*v+*p++;
                }
            }
            std::memcpy(dst+i,&packed,Bits);
        }
        for (auto v:state) if (v!=L) return false;
        return true;
    }
};

// The caller supplies Max bytes. The arithmetic tables and packet live only during setup.
inline size_t decode(const uint8_t* blob,size_t n,uint8_t* out) {
    if (n<Header || n>Max+Header || std::memcmp(blob,"TZ01",4) || blob[4]>31) return 0;
    uint32_t expected;
    std::memcpy(&expected,blob+5,4);
    unsigned mask=blob[4];
    Source src{blob+Header,blob+n};
    if (!src.take(out,73)) return 0;
    const bool mixed=!std::memcmp(out,"TMX1",4);
    const bool books=!std::memcmp(out,"TCB1",4);
    if (!mixed && !books && std::memcmp(out,"TLY1",4)) return 0;
    if (!src.block<8,16>(out+73,3120,33,mask&1) ||
        !src.block<4>(out+3193,4096,16,mask&2) ||
        !src.block<5>(out+7289,10240,32,mask&4)) return 0;
    size_t at=17529;
    if (books) {
        if (!src.take(out+at,384)) return 0;
        at+=384;
    }
    if (mixed) {
        if (!src.block<6>(out+at,18432,64,mask&8)) return 0;
        at+=18432;
    } else {
        if (!src.block<8>(out+at,8192,256,mask&8)) return 0;
        at+=8192;
    }
    if (!src.take(out+at,256) || !src.block<8>(out+at+256,8320,256,mask&16) ||
        !src.take(out+at+8576,130) || src.p!=src.end) return 0;
    return checksum(out,at+8706)==expected ? at+8706 : 0;
}
} // namespace packet
