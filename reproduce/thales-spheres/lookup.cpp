// Restore the 8192 six-bit triples from a precomputed, page-indexed cell table.
#include <cstdint>
#include <cstring>
#include <unistd.h>
#include <sys/mman.h>

namespace {
constexpr int Amount=8192, Entries=262144, Bytes=16384;
constexpr uint64_t Total=1ull<<30, L=1ull<<40;
struct Entry { uint32_t start; uint32_t triple; };
constexpr int Count=Bytes/sizeof(Entry), Pages=Entries/Count;
static_assert(sizeof(Entry)==8 && Pages==128);
}

extern "C" int resident(void* addr) {
    char v[Pages]={};
    if (getpagesize()!=Bytes || mincore(addr,Pages*Bytes,v)) return -1;
    int count=0;
    for (auto mask:v) count+=mask&1;
    return count;
}

// Passing a nonnegative descriptor requests one 16 KiB block at a time.
// The other two cases share the same loop over RAM or a mapped file.
extern "C" int decode_cells(const uint8_t* src,size_t length,const uint32_t* starts,
                            const Entry* array,int fd,uint8_t* out,uint32_t* hits) {
    if (length<8 || starts[0] || starts[Pages]!=Total) return -1;
    alignas(Bytes) Entry scratch[Count];
    uint64_t state;
    std::memcpy(&state,src,8);
    if (state<L || state>=L*256) return -1;
    size_t cursor=8;
    int reads=0,last=-1,nbits=0;
    uint64_t buffer=0;
    for (int j=0;j<Amount;++j) {
        uint32_t r=state&(Total-1);
        int page=0;
        for (int step=Pages/2;step>0;step/=2)
            if (starts[page+step]<=r) page+=step;
        ++hits[page];
        const Entry* data;
        if (fd>=0) {
            if (last!=page) {
                if (pread(fd,scratch,Bytes,off_t(page)*Bytes)!=Bytes) return -2;
                ++reads;
                last=page;
            }
            data=scratch;
        } else {
            data=array+page*Count;
        }
        int i=0;
        for (int step=Count/2;step>0;step/=2)
            if (data[i+step].start<=r) i+=step;
        auto a=data[i];
        uint32_t stop=i+1<Count ? data[i+1].start : starts[page+1];
        if (a.start>r || stop<=r || a.triple>=Entries) return -3;
        state=(state>>30)*(stop-a.start)+r-a.start;
        while (state<L) {
            if (cursor>=length) return -4;
            state=state*256+src[cursor++];
        }
        // The model stores x then y then z, low bits first.
        uint32_t bits=(a.triple>>12)|(a.triple&4032)|((a.triple&63)<<12);
        buffer|=uint64_t(bits)<<nbits;
        nbits+=18;
        while (nbits>=8) {
            *out++=uint8_t(buffer);
            buffer>>=8;
            nbits-=8;
        }
    }
    return state==L && cursor==length ? reads : -5;
}
