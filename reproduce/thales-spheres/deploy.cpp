// Standalone Apple Silicon runner for the 4/5/6-bit and cuboid checkpoints and their expansions.
// Reuse the measured 32-output SDOT tiles and output head without changing that benchmark.
#include "generate.cpp"
#include "compact.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <new>
#include <random>
#include <string>
#include <vector>

namespace {
constexpr int D=48, E=V*D, Old=12, Recent=C-Old, Groups=8;
constexpr int Packed=44667, Boxes=34811, Layered=34427, Expanded=110203, Prefix=8+V+E;
enum Path { Dense, Shared, Cached, DenseCached };

template<int P> struct alignas(16) Ready {
    static constexpr int K=P==Dense ? C*D : P==Shared ? Old*16+Recent*D :
                           P==Cached ? Old*16 : Old*D;
    static constexpr bool cache=P>=Cached;
    static constexpr bool tied=P==Shared || P==Cached;
    Model m;
    bool raw_table;
    alignas(16) Byte embedding[P==Shared ? E*2 : E];
    Byte weight[H*K], head[V*H];
    int32_t bias[H], offset[V];
    int16_t table[cache ? Recent*V*H : 1];
    uint8_t alphabet[V];
};

// Transpose each 32-row block in groups of four adjacent input coefficients.
template<int Rows,int Cols,int Stride=Cols>
void tile32(const Byte* src,Byte* dest) {
    for (int r=0;r<Rows;r+=32)
        for (int j=0;j<Cols;j+=4)
            for (int k=0;k<32;++k) {
                std::memcpy(dest,src+(r+k)*Stride+j,4);
                dest+=4;
            }
}

// Read 16 adjacent signed codes, little-endian bit order. Each block is followed
// by at least 16 valid bytes in the file, including the final bias section.
template<int Bits,int Scale>
void unpack(const uint8_t* src,Byte* dst,int count) {
    constexpr auto pos=[] {
        std::array<uint8_t,16> t{};
        for (int i=0;i<16;++i) t[i]=i*Bits/8;
        return t;
    }();
    constexpr auto shift=[] {
        std::array<int8_t,16> t{};
        for (int i=0;i<16;++i) t[i]=-((i*Bits)%8);
        return t;
    }();
    auto index=vld1q_u8(pos.data());
    auto right=vld1q_s8(shift.data());
    for (int i=0;i<count;i+=16,src+=2*Bits) {
        auto b=vld1q_u8(src);
        auto lo=vshlq_u8(vqtbl1q_u8(b,index),right);
        auto hi=vshlq_u8(vqtbl1q_u8(b,vaddq_u8(index,vdupq_n_u8(1))),vaddq_s8(right,vdupq_n_s8(8)));
        auto code=vandq_u8(vorrq_u8(lo,hi),vdupq_n_u8((1<<Bits)-1));
        auto centered=vsubq_u8(code,vdupq_n_u8(1<<(Bits-1)));
        vst1q_s8(dst+i,vmulq_s8(vreinterpretq_s8_u8(centered),vdupq_n_s8(Scale)));
    }
}

void project(const Byte* e,Byte* bank,bool axes) {
    for (int t=0;t<V;++t) {
        auto triple=vld3q_s8(e+D*t);
        auto sum=vaddq_s8(vaddq_s8(triple.val[0],triple.val[1]),triple.val[2]);
        for (int k=0;k<3;++k) {
            auto x=triple.val[k];
            auto z=axes ? vaddq_s8(x,x) : vsubq_s8(vaddq_s8(sum,sum),vmulq_s8(x,vdupq_n_s8(3)));
            vst1q_s8(bank+16*(k*V+t),z);
        }
    }
}

// A token-independent offset can move a whole column into int16. The bias
// restores it after lookup. Recompute only overflowing columns at full width.
bool center_column(const Byte* e,const Byte* weights,int16_t* column,int32_t& bias) {
    int32_t values[V]={};
    for (int t=0;t<V;++t)
        for (int k=0;k<D;++k) values[t]+=e[t*D+k]*weights[k];
    const auto bounds=std::minmax_element(values,values+V);
    const int span=*bounds.second-*bounds.first;
    if (span>65535) return false;
    const int offset=*bounds.first+(span+1)/2;
    for (int t=0;t<V;++t) column[t*H]=static_cast<int16_t>(values[t]-offset);
    bias+=offset;
    return true;
}

// In units of four 48 * 16 * 32 = 24576 always fits. Check raw sums individually.
template<int Stride>
bool build_table(const Byte* e,const Byte* recent,int16_t* table,bool raw,int32_t* bias) {
    alignas(16) Byte tile[H*D];
    alignas(16) int32_t zero[H]={},y[H];
    std::fill_n(bias,H,0);
    for (int i=0;i<Recent;++i) {
        I32 largest[H/4]={};
        auto start=table;
        tile32<H,D,Stride>(recent+i*D,tile);
        for (int t=0;t<V;++t) {
            dot<D,H,Groups>(tile,e+t*D,zero,y);
            for (int j=0;j<H;j+=8) {
                auto lo=vld1q_s32(y+j),hi=vld1q_s32(y+j+4);
                if (raw) {
                    // For a negative value, check the width of its complement.
                    largest[j/4]=vmaxq_s32(largest[j/4],veorq_s32(lo,vshrq_n_s32(lo,31)));
                    largest[j/4+1]=vmaxq_s32(largest[j/4+1],veorq_s32(hi,vshrq_n_s32(hi,31)));
                }
                vst1q_s16(table+j,vcombine_s16(vmovn_s32(lo),vmovn_s32(hi)));
            }
            table+=H;
        }
        if (raw) {
            for (int j=0;j<H;++j) {
                if (largest[j/4][j%4]>32767 &&
                    !center_column(e,recent+i*D+j*Stride,start+j,bias[j])) return false;
            }
        }
    }
    return true;
}

int16_t read16(const uint8_t* p) {
    int16_t v;
    std::memcpy(&v,p,2);
    return v;
}

// A row contains mode, position (4 means shared), then 32 unsigned triples.
static const uint8_t* grid_book(int mode, int position) {
    constexpr static uint8_t rows[] = {
#include "grid_tables.inc"
    };
    constexpr size_t width=2+32*3;
    static_assert(sizeof(rows)%width==0);
    for (size_t i=0;i<sizeof(rows);i+=width)
        if (rows[i]==mode && (rows[i+1]==4 || rows[i+1]==position)) return rows+i+2;
    return nullptr;
}

// Expand only once on load. The three vector tables for a position stay in registers.
template<int Stride,int Scale>
bool unpack_boxes(const uint8_t* books,int mode,Byte* near,bool layered) {
    auto codes=books+(layered ? 0 : Recent*96);
    uint8_t repeat[96]={};
    if (layered && mode>=9 && mode<=13) {
        constexpr uint8_t axes[3][36]={
            {1,4,8,4,8,1,8,1,4,3,6,6,4,7,4,6,3,6,1,8,4,4,1,8,8,4,1,4,4,7,6,6,3,7,4,4},
            {2,3,6,2,6,3,3,2,6,3,6,2,6,2,3,6,3,2},
            {1,2,3,1,3,2,2,1,3,2,3,1,3,1,2,3,2,1}
        };
        constexpr uint8_t levels[4][6]={{2,4,6,8,10,12},{1,2,3,6,12,18},
                                        {2,8,14,20,26,32},{1,2,4,8,16,32}};
        constexpr int per_shell[]={1,2,3,6,8,12};
        const int scheme=mode==13 ? 0 : mode-9;
        int pos=0;
        for (int i=0;i<6;++i)
            for (int j=0;j<3*(mode==13 ? per_shell[i] : (i<4 ? 5 : 6));++j)
                repeat[pos++]=levels[scheme][i]*axes[std::min(scheme,2)][j];
    } else if (layered && mode==7) {
        for (int i=0;i<32;++i) {
            repeat[3*i]=4+8*(i/8);
            repeat[3*i+1]=4+8*((i/2)%4);
            repeat[3*i+2]=8+16*(i%2);
        }
    } else if (layered && mode==6) {
        for (int i=0;i<27;++i)
            for (int k=0,divisor=9;k<3;++k,divisor/=3)
                repeat[3*i+k]=9*(1+(i/divisor)%3);
    } else if (layered && (mode==4 || mode==5 || mode==8)) {
        // Same immutable shape order as layers.py. The independent score test
        // exercises every entry even when a model uses only part of this table.
        constexpr uint8_t base[]={1,4,8,1,8,4,4,1,8,4,8,1,8,1,4,8,4,1,
                                  3,6,6,6,3,6,4,4,7,4,7,4,6,6,3,7,4,4};
        constexpr uint8_t extra[]={2,7,26,2,26,7,7,2,26,7,26,2,26,2,7,26,7,2,10,23,10,10,10,23};
        if (mode==4) {
            std::memcpy(repeat,base,36);
            std::memcpy(repeat+72,extra,24);
        } else {
            std::memcpy(repeat,base,30);
            for (int i=0;i<30;++i) repeat[30+i]=2*base[i];
        }
        for (int i=0;i<36;++i) repeat[(mode==4 ? 36 : 60)+i]=3*base[i];
    } else if (layered && mode<=3) {
        int lo=mode==3 ? 2 : 1, hi=mode==1 ? 2 : 3, outer=mode==1 ? 3 : 2;
        for (int i=0;i<32;++i) {
            int scale=(i&16 ? 5 : 3)*(i&8 ? outer : 1);
            for (int j=0;j<3;++j) repeat[3*i+j]=scale*(i&(4>>j) ? hi : lo);
        }
    }
    for (int j=0;j<Recent;++j) {
        auto b=layered ? (mode>=14 ? grid_book(mode,j) : repeat) : books+j*96;
        if (!b) return false;
        for (int i=0;!layered && i<32;++i) {
            int r2=0;
            for (int k=0;k<3;++k) {
                int x=b[3*i+k];
                if (x==0 || x>31) return false;
                r2+=x*x;
            }
            int r=static_cast<int>(std::sqrt(r2));
            if ((mode==1 && r2!=729) || (mode==2 && r*r!=r2)) return false;
            for (int l=0;l<i;++l)
                if (!std::memcmp(b+3*l,b+3*i,3)) return false;
        }
        auto low=vld3q_s8(reinterpret_cast<const Byte*>(b));
        auto high=vld3q_s8(reinterpret_cast<const Byte*>(b+48));
        int factor=mode>=9 ? 1 : mode==8 ? (j<2 ? 4 : 5) : Scale;
        int8x16x2_t t[3];
        for (int k=0;k<3;++k) {
            t[k].val[0]=vmulq_s8(low.val[k],vdupq_n_s8(factor));
            t[k].val[1]=vmulq_s8(high.val[k],vdupq_n_s8(factor));
        }
        for (int i=0;i<H;++i) {
            auto q=vld1q_u8(codes+(i*Recent+j)*16);
            if (layered && mode==6 && vmaxvq_u8(q)>=216) return false;
            int8x16x3_t xyz;
            xyz.val[0]=component<2>(q,t[0]);
            xyz.val[1]=component<1>(q,t[1]);
            xyz.val[2]=component<0>(q,t[2]);
            vst3q_s8(near+i*Stride+j*D,xyz);
        }
    }
    return true;
}

template<int P>
bool prepare(void* memory,const uint8_t* blob,size_t n) {
    using R=Ready<P>;
    const bool layered=R::tied && n==Layered;
    const bool boxes=R::tied && (n==Boxes || layered);
    if (boxes) {
        if (std::memcmp(blob,layered ? "TLY1" : "TCB1",4) || blob[4]<1 || blob[4]>(layered ? 25 : 3))
            return false;
    } else if (n!=(R::tied ? Packed : Expanded) || std::memcmp(blob,R::tied ? "TMX1" : "TLM1",4) ||
               (R::tied ? (blob[4]!=2 && blob[4]!=3) : blob[4]!=0)) return false;
    if (blob[5]!=V || blob[6]!=C || blob[7]!=D) return false;
    auto& a=*new(memory) R;
    a.raw_table=layered && blob[4]>=8;
    const Byte* e=reinterpret_cast<const Byte*>(blob+8+V);
    if (!std::is_sorted(blob+8,blob+8+V) ||
        std::adjacent_find(blob+8,blob+8+V)!=blob+8+V) return false;
    for (int i=0;i<E;++i) if (e[i]<-16 || e[i]>16) return false;
    std::memcpy(a.alphabet,blob+8,V);
    auto src=blob+Prefix;
    if constexpr (R::tied) {
        project(e,a.embedding,!boxes && blob[4]==3);
        if constexpr (P==Shared) std::memcpy(a.embedding+E,e,E);
        alignas(16) Byte w[32*R::K],near[H*Recent*D];
        constexpr int divisor=R::cache ? 4 : 1;
        if (boxes && !unpack_boxes<Recent*D,4/divisor>(src+H*112,blob[4],near,layered)) return false;
        if (!boxes) unpack<6,4/divisor>(src+H*112,near,H*Recent*D);
        for (int start=0;start<H;start+=32) {
            for (int k=0;k<32;++k) {
                int i=start+k;
                if (a.raw_table) {
                    unpack<4,8>(src+i*32,w+k*R::K,64);
                    unpack<5,4>(src+H*32+i*80,w+k*R::K+64,128);
                } else {
                    unpack<4,8/divisor>(src+i*32,w+k*R::K,64);
                    unpack<5,4/divisor>(src+H*32+i*80,w+k*R::K+64,128);
                }
                if constexpr (!R::cache)
                    std::memcpy(w+k*R::K+Old*16,near+i*Recent*D,Recent*D);
            }
            tile32<32,R::K>(w,a.weight+start*R::K);
        }
        if constexpr (R::cache)
            if (!build_table<Recent*D>(e,near,a.table,a.raw_table,a.bias)) return false;
        src+=boxes ? H*112+(layered ? 0 : 384)+8192 : 32768;
    } else {
        std::memcpy(a.embedding,e,E);
        auto w=reinterpret_cast<const Byte*>(src);
        tile32<H,R::K,C*D>(w,a.weight);
        if constexpr (R::cache) {
            alignas(16) Byte near[H*Recent*D];
            int lowbits=0;
            for (int i=0;i<H;++i) {
                std::memcpy(near+i*Recent*D,w+i*C*D+Old*D,Recent*D);
                for (int j=0;j<Recent*D;++j) lowbits|=near[i*Recent*D+j];
            }
            a.raw_table=lowbits&3;
            if (!a.raw_table) for (auto& x:near) x/=4;
            if (!build_table<Recent*D>(e,near,a.table,a.raw_table,a.bias)) return false;
        }
        src+=H*C*D;
    }
    for (int i=0;i<H;++i) {
        int b=read16(src+i*2);
        if constexpr (R::cache) b+=a.bias[i];
        // floor((4*s+b+128)/256) == floor((s+floor(b/4)+32)/64).
        a.bias[i]=P==Cached && !a.raw_table ? (b-(b<0 ? 3 : 0))/4 : b;
    }
    src+=H*2;
    tile32<64,H>(reinterpret_cast<const Byte*>(src),a.head);
    std::memcpy(a.head+64*H,src+64*H,H);
    src+=V*H;
    for (int i=0;i<V;++i) a.offset[i]=read16(src+2*i);
    a.m={a.embedding,a.weight,a.bias,a.head,a.offset,R::cache ? a.table : nullptr,
         nullptr,nullptr,nullptr};
    return true;
}

template<bool tied,bool raw=false>
void cached(const Model& m,const uint8_t* history,int32_t* z) {
    constexpr int width=tied ? 16 : D;
    alignas(16) Byte x[Old*width];
    alignas(16) int32_t y[H];
    for (int j=0;j<Old;++j) {
        int t=history[j]+(tied ? j%3*V : 0);
        std::memcpy(x+width*j,m.embedding+width*t,width);
    }
    dot<Old*width,H,Groups>(m.weight,x,m.bias,y);
    const int16_t* p[Recent];
    for (int k=0;k<Recent;++k) p[k]=m.contributions+H*(V*k+history[Old+k]);
    for (int i=0;i<H;i+=8) {
        auto a=vld1q_s16(p[0]+i), b=vld1q_s16(p[1]+i);
        auto c=vld1q_s16(p[2]+i), d=vld1q_s16(p[3]+i);
        auto lo=vaddq_s32(vaddl_s16(vget_low_s16(a),vget_low_s16(b)),
                          vaddl_s16(vget_low_s16(c),vget_low_s16(d)));
        auto hi=vaddq_s32(vaddl_high_s16(a,b),vaddl_high_s16(c,d));
        if constexpr(!tied && !raw) {
            lo=vshlq_n_s32(lo,2);
            hi=vshlq_n_s32(hi,2);
        }
        vst1q_s32(y+i,vaddq_s32(vld1q_s32(y+i),lo));
        vst1q_s32(y+i+4,vaddq_s32(vld1q_s32(y+i+4),hi));
    }
    output<tied && !raw ? 6 : 8>(m,y,z);
}

constexpr Step steps[]={step<48,8>,mixed<4,8,false>,cached<true>,cached<false>};
Step select_step(const Model* m,int path) {
    if (path==Cached && reinterpret_cast<const Ready<Cached>*>(m)->raw_table) return cached<true,true>;
    if (path==DenseCached && reinterpret_cast<const Ready<DenseCached>*>(m)->raw_table) return cached<false,true>;
    return steps[path];
}
} // namespace

extern "C" size_t plan_size(int path) {
    constexpr size_t sizes[]={sizeof(Ready<Dense>),sizeof(Ready<Shared>),
                              sizeof(Ready<Cached>),sizeof(Ready<DenseCached>)};
    return path>=0 && path<4 ? sizes[path] : 0;
}

static bool install_packet(void* mem,const uint8_t* blob,size_t n,int path) {
    switch (path) {
    case Dense: return prepare<Dense>(mem,blob,n);
    case Shared: return prepare<Shared>(mem,blob,n);
    case Cached: return prepare<Cached>(mem,blob,n);
    case DenseCached: return prepare<DenseCached>(mem,blob,n);
    default: return false;
    }
}

// Only the archive path needs this temporary buffer. Never recursively load an archive.
[[gnu::noinline]] static bool install_archive(void* mem,const uint8_t* blob,size_t n,int path) {
    uint8_t packet_data[packet::Max];
    size_t length=packet::decode(blob,n,packet_data);
    return length && install_packet(mem,packet_data,length,path);
}

extern "C" bool install(void* mem,size_t cap,const uint8_t* blob,size_t n,int path) {
    if (!mem || !blob || reinterpret_cast<uintptr_t>(mem)%16 || cap<plan_size(path)) return false;
    if (n>=4 && !std::memcmp(blob,"TZ01",4)) return install_archive(mem,blob,n,path);
    return install_packet(mem,blob,n,path);
}

// Input token IDs come from the validated alphabet. The plan stays at its original address.
extern "C" void evaluate_plan(const Model* m,int path,const uint8_t* tokens,int count,int32_t* out) {
    Step f=select_step(m,path);
    for (int i=0;i<count;++i) f(*m,tokens+i,out+i*V);
}

extern "C" void continue_text(const Model* m,int path,const uint8_t* inputs,int count,int length,
                              uint8_t* out,uint32_t seed) {
    Step f=select_step(m,path);
    std::minstd_rand rng(seed);
    for (int i=0;i<count;++i) {
        uint8_t history[C];
        std::memcpy(history,inputs+i*C,C);
        for (int j=0;j<length;++j) {
            alignas(16) int32_t z[V];
            f(*m,history,z);
            int k=std::max_element(z,z+V)-z;
            if (seed) {
                double cdf[V],total=0;
                for (int t=0;t<V;++t) cdf[t]=total+=std::exp((z[t]-z[k])/2048.0);
                double draw=total*((rng()-0.5)/(rng.max()-rng.min()+1.0));
                k=std::upper_bound(cdf,cdf+V,draw)-cdf;
            }
            std::memmove(history,history+1,C-1);
            *out++=history[C-1]=static_cast<uint8_t>(k);
        }
    }
}

#ifndef DEPLOY_LIBRARY
int main(int argc,char** argv) {
    if (argc<2 || argc>6) {
        std::fprintf(stderr,"Usage: %s model.bin [prompt] [characters] [fast|small|dense|dense-cache] [seed, 0=greedy]\n",argv[0]);
        return 2;
    }
    std::string prompt=argc>2 ? argv[2] : "To be, or not to be";
    std::string engine=argc>4 ? argv[4] : "fast";
    int path=engine=="fast" ? Cached : engine=="small" ? Shared :
             engine=="dense" ? Dense : engine=="dense-cache" ? DenseCached : -1;
    char* end=nullptr;
    long len=argc>3 ? std::strtol(argv[3],&end,10) : 96;
    char* tail=nullptr;
    long seed=argc>5 ? std::strtol(argv[5],&tail,10) : 75;
    if (path<0 || prompt.size()<C || len<1 || len>1000000 || (end && *end) ||
        seed<0 || seed>2147483646 || (tail && (tail==argv[5] || *tail))) {
        std::fprintf(stderr,"Use a 16+ character prompt, valid engine, 1 to 1000000 new characters and a seed in 0..2147483646.\n");
        return 2;
    }
    std::ifstream in(argv[1],std::ios::binary|std::ios::ate);
    auto n=in.tellg();
    if (n<73 || (n>static_cast<std::streamoff>(packet::Max+packet::Header) && n!=Expanded)) {
        std::fprintf(stderr,"Cannot open a compatible model.\n");
        return 1;
    }
    std::vector<uint8_t> file(static_cast<size_t>(n));
    std::vector<std::max_align_t> memory((plan_size(path)+sizeof(std::max_align_t)-1)/sizeof(std::max_align_t));
    if (!in.seekg(0).read(reinterpret_cast<char*>(file.data()),n)) {
        std::fprintf(stderr,"Could not read the entire checkpoint.\n");
        return 1;
    }
    bool loaded=install(memory.data(),plan_size(path),file.data(),file.size(),path);
    if (!loaded && (path==Cached || path==DenseCached)) {
        // A valid model can exceed the exact signed 16-bit lookup range.
        path=path==Cached ? Shared : Dense;
        loaded=install(memory.data(),plan_size(path),file.data(),file.size(),path);
        if (loaded) std::fprintf(stderr,"Using the exact uncached path for this model.\n");
    }
    if (!loaded) {
        std::fprintf(stderr,"Model and engine are incompatible or the file is invalid.\n");
        return 1;
    }
    const size_t header=std::memcmp(file.data(),"TZ01",4) ? 8 : 8+packet::Header;
    std::string alphabet(reinterpret_cast<const char*>(file.data()+header),V);
    std::vector<uint8_t>().swap(file);
    uint8_t context[C];
    for (int i=0;i<C;++i) {
        size_t token=alphabet.find(prompt[prompt.size()-C+i]);
        if (token==std::string::npos) {
            std::fprintf(stderr,"Prompt ends in a character outside this model's alphabet.\n");
            return 2;
        }
        context[i]=static_cast<uint8_t>(token);
    }
    std::vector<uint8_t> result(len);
    continue_text(reinterpret_cast<Model*>(memory.data()),path,context,1,static_cast<int>(len),
                  result.data(),static_cast<uint32_t>(seed));
    std::fputs(prompt.c_str(),stdout);
    for (uint8_t token:result) std::putchar(alphabet[token]);
    std::putchar('\n');
}
#endif
