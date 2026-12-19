// Measure unpacking a captured stream of signed results and optional integer gain restoration.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "The captured bitstream uses little-endian lanes."
#endif

namespace {
constexpr int frames=64, rows=896, elements=frames*rows, repeats=32;
using Bytes=std::vector<uint8_t>;
using Values=std::vector<int64_t>;
using Gains=std::array<uint16_t,rows>;

void read_exact(void* dst,size_t n) {
    if (!std::cin.read(static_cast<char*>(dst),n)) throw std::runtime_error("short input");
}

template<int width,bool restore>
void unpack(const Bytes& data, const Gains& gains, Values& result) {
    static_assert(width+7<=64);
    constexpr uint64_t sign=uint64_t(1)<<(width-1), mask=2*sign-1;
    for (int frame=0; frame<frames; ++frame) {
        const auto* base=data.data()+frame*(rows*width/8);
        for (int row=0; row<rows; ++row) {
            uint64_t word;
            const int pos=row*width;
            // Each frame has a whole number of bytes. The buffer has 7 guard bytes at its end.
            std::memcpy(&word,base+pos/8,sizeof(word));
            uint64_t code=(word>>(pos%8))&mask;
            int64_t value=int64_t(code^sign)-int64_t(sign);
            if constexpr(restore) value*=gains[row];
            result[frame*rows+row]=value;
        }
    }
}

template<int width,bool restore>
void trial(const std::string& mode,int round,int position,const Bytes& data,const Gains& gains,
           const Values& expected,Values& result) {
    using Clock=std::chrono::steady_clock;
    const auto start=Clock::now();
    for (int i=0; i<(round<0 ? 1 : repeats); ++i) {
        unpack<width,restore>(data,gains,result);
        // Keep every completed pass observable without timing a separate reduction.
        asm volatile("" : : "r"(result.data()) : "memory");
    }
    const auto duration=std::chrono::duration<double,std::nano>(Clock::now()-start).count();
    if (expected!=result) throw std::runtime_error("incorrect gain or output");
    if (round>=0)
        std::cout<<mode<<','<<round<<','<<position<<','<<(restore ? "receiver":"scaled")<<','
                 <<width<<','<<(restore ? sizeof(gains):0)<<','<<elements<<','
                 <<frames*repeats<<','<<duration/(frames*repeats)<<'\n';
}

template<int width>
void bench(const std::string& mode) {
    Gains gains;
    Values expected(elements),result(elements);
    Bytes scaled(elements*(width+16)/8+7), raw(elements*width/8+7);
    read_exact(gains.data(),sizeof(gains));
    read_exact(expected.data(),sizeof(int64_t)*elements);
    read_exact(scaled.data(),scaled.size()-7);
    read_exact(raw.data(),raw.size()-7);
    if (std::cin.peek()!=EOF) throw std::runtime_error("trailing data");
    for (int round=-1; round<8; ++round) {
        for (int pos=0; pos<2; ++pos) {
            if ((round+2+pos)%2)
                trial<width,true>(mode,round,pos,raw,gains,expected,result);
            else
                trial<width+16,false>(mode,round,pos,scaled,gains,expected,result);
        }
    }
}
} // namespace

int main(int argc,char** argv) try {
    if (argc!=2) throw std::runtime_error("use receiver.py");
    std::cout<<std::setprecision(12);
    std::string name=argv[1];
    if (name=="dense8") bench<23>(name);
    else if (name=="thales17" || name=="even17") bench<30>(name);
    else throw std::runtime_error("unknown receiver mode");
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
