// A lookup for the same cell packet. Store only x ranges and unsigned rows.
// A null group list means ordinary xyz order with identical symbol frequencies.
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {
constexpr uint64_t Total=1ull<<30, L=1ull<<40;
struct Group { uint32_t start; uint16_t offset; uint8_t count, flags; };
struct Row { uint8_t y, first, last; };
static_assert(sizeof(Group)==8 && sizeof(Row)==3);
struct Interval { uint32_t start, size, triple; };

struct Table {
    const Group* groups;
    size_t n;
    const Row* rows;
    const uint16_t* f; // Cumulative marginal distribution, 65 entries.

    uint32_t width(int i) const { return f[i+1]-f[i]; }
    int find(uint32_t r) const {
        int i=0;
        for (int step=32;step;step/=2)
            if (f[i+step]<=r) i+=step;
        return i;
    }
    Interval symbol(uint32_t r) const {
        if (!n) {
            // In ordinary order the three conditional ranges are separable.
            int x=find(r>>20);
            uint32_t a=uint32_t(f[x])<<20;
            int y=find((r-a)/(width(x)*1024));
            a+=width(x)*1024*f[y];
            uint32_t xy=width(x)*width(y);
            int z=find((r-a)/xy);
            return {a+xy*f[z],xy*width(z),uint32_t((x<<12)|(y<<6)|z)};
        }
        size_t i=0,end=n;
        while (i+1<end) {
            size_t mid=(i+end)/2;
            if (groups[mid].start<=r) i=mid;
            else end=mid;
        }
        const auto g=groups[i];
        int x=g.flags&63;
        bool neg_y=g.flags&64, neg_z=g.flags&128;
        uint32_t a=g.start;
        for (int k=0;k<g.count;++k) {
            const auto v=rows[g.offset+(neg_y ? g.count-1-k : k)];
            int y=32+(neg_y ? -v.y : v.y);
            // Positive coordinates cover 0..31, negative ones cover -32..-1.
            if (y>=64 || (neg_y && !v.y)) continue;
            int first=neg_z ? 32-v.last : 32+v.first;
            int stop=neg_z ? (v.first ? 33-v.first : 32) : (v.last==32 ? 64 : 33+v.last);
            if (first>=stop) continue;
            uint32_t xy=width(x)*width(y);
            uint32_t next=a+xy*(f[stop]-f[first]);
            if (r<next) {
                int z=find((r-a)/xy+f[first]);
                return {a+xy*(f[z]-f[first]),xy*width(z),uint32_t((x<<12)|(y<<6)|z)};
            }
            a=next;
        }
        return {0,0,0};
    }
};
}

// Check BOTH boundaries for every one of the 64^3 original triples.
extern "C" int audit_rows(const Group* groups,size_t n,const Row* rows,const uint16_t* f,
                          const uint32_t* cdf,const uint32_t* order) {
    Table table{groups,n,rows,f};
    for (int i=0;i<262144;++i) {
        for (int side=0;side<2;++side) {
            auto a=table.symbol(cdf[i+side]-side);
            if (a.triple!=order[i] || a.start!=cdf[i] || a.start+a.size!=cdf[i+1]) return i;
        }
    }
    return -1;
}

// The lookup arrays are generated locally and checked before calling this kernel.
extern "C" bool restore_rows(const Group* groups,size_t n,const Row* rows,const uint16_t* f,
                             const uint8_t* src,size_t length,uint8_t* out) {
    if (length<8 || f[0]!=0 || f[64]!=1024) return false;
    Table table{groups,n,rows,f};
    uint64_t state=0,buffer=0;
    std::memcpy(&state,src,8);
    if (state<L || state>=L*256) return false;
    size_t cursor=8;
    int bits=0;
    for (int i=0;i<8192;++i) {
        uint32_t r=state&(Total-1);
        auto a=table.symbol(r);
        if (!a.size || r<a.start || r>=a.start+a.size) return false;
        state=(state>>30)*a.size+r-a.start;
        while (state<L) {
            if (cursor==length) return false;
            state=state*256+src[cursor++];
        }
        uint32_t t=a.triple;
        buffer|=uint64_t((t>>12)|(t&4032)|((t&63)<<12))<<bits;
        bits+=18;
        while (bits>=8) {
            *out++=uint8_t(buffer);
            buffer>>=8;
            bits-=8;
        }
    }
    return state==L && cursor==length;
}
