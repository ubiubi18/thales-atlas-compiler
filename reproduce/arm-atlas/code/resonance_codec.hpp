// Lossless coding of a matrix result in groups of 16 adjacent signed lanes.
// A short payload begins with a bit-packed descriptor stream. A full-size
// payload uses the original fixed-width representation and has no descriptors.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace returns {
constexpr int frame = 896;
constexpr int steps = 64;
constexpr int matrices[] = {192,64,128,64,192,64,128,64};
constexpr int segment = frame*steps;
using Value = int32_t;
using Bytes = std::array<uint8_t, 192*4>;
using Counts = std::array<int64_t,8>;
enum Method {fixed, pack, previous, linear, echo, thales, even, low};
constexpr const char* names[] = {"fixed","pack","previous","linear","echo","thales","even","low"};

// The previous two outputs drive each damped oscillator. Coefficients use
// signed Q8. The decoder only needs shifts, products, additions and history.
struct Policy {
    Method method;
    int bits, damping, choices, descriptor;
    int a[8] = {}, b[8] = {};
    Policy(Method which, int width, int rho=0) :
        method(which), bits(width), damping(rho),
        choices(which<=pack ? 1 : which==previous ? 2 : 8),
        descriptor(choices==1 ? 5 : choices==2 ? 6 : 8) {
        a[1] = 256;
        if (which == linear) {
            b[2]=256;                    // two positions back
            a[3]=128; a[4]=192;          // damped previous value
            a[5]=128; b[5]=128;          // two-point average
            a[6]=384; b[6]=-128;         // half slope
            a[7]=512; b[7]=-256;         // full slope
        } else if (which >= thales) {
            if (rho!=128 && rho!=192 && rho!=256) throw std::invalid_argument("damping");
            const double cosines[] = {12./13., std::sqrt(.5), 5./13.};
            for (int k=0;k<6;k++) {
                double c;
                if (which==low) c=std::cos((k+1)*std::acos(-1.)/32);
                else {
                    c = which==thales ? cosines[k%3] : std::cos((k%3+1)*std::acos(-1.)/8);
                    if (k>=3) c=-c;
                }
                a[2+k] = int(std::lround(2*rho*c));
                b[2+k] = -rho*rho/256;
            }
        }
    }
};

inline void predict(const Policy& p, int id, const Value* lane, int t, Value* prediction) {
    if (!id) {
        std::fill_n(prediction,16,0);
    } else if (p.method==echo || id==1) {
        constexpr int lags[] = {0,1,2,3,4,8,16,32};
        int lag=lags[id];
        if (t>=lag) std::copy_n(lane-lag*frame,16,prediction);
        else std::fill_n(prediction,16,0);
    } else {
        static_assert((-1 >> 1)==-1, "arithmetic right shift required");
        for (int j=0;j<16;++j) {
            int64_t x=t>=1 ? lane[j-frame] : 0;
            int64_t y=t>=2 ? lane[j-2*frame] : 0;
            prediction[j]=Value((p.a[id]*x + p.b[id]*y + 128) >> 8);
        }
    }
}

// Minimum signed width of all 16 residuals, including one sign bit.
inline int needed(const Value* x, const Value* prediction) {
    uint32_t mask=0;
    for (int j=0;j<16;j++) {
        int32_t r=x[j]-prediction[j];
        mask |= uint32_t(r<0 ? ~r : r);
    }
    return mask ? 33-__builtin_clz(mask) : 1;
}

inline void write_group(uint8_t* dst, const Value* x, const Value* prediction, int width) {
    uint64_t word=0;
    const unsigned mask=(1u<<width)-1;
    int n=0;
    for (int i=0;i<16;++i) {
        word |= uint64_t(uint32_t(x[i]-prediction[i]) & mask) << n;
        n+=width;
        while (n>=8) {
            *dst++=uint8_t(word);
            word >>= 8;
            n-=8;
        }
    }
}

struct Plan {
    int width[12], mode[12];
};

inline int encode(const Policy& p, const Value* input, int t, int rows, Bytes& out, Counts& counts) {
    const int groups=rows/16, raw=groups*2*p.bits;
    const int header=(p.descriptor*groups+7)/8;
    Plan plan{};
    int size=header;
    Value pred[16];
    if (p.method!=fixed) {
        for (int g=0;g<groups;++g) {
            const Value* x=input+16*g;
            int best=p.bits+1;
            for (int id=0;id<p.choices;++id) {
                predict(p,id,x,t,pred);
                const int width=needed(x,pred);
                if (width<best) {
                    best=width;
                    plan.mode[g]=id;
                }
            }
            plan.width[g]=best;
            size+=2*best;
        }
    }
    if (p.method==fixed || size>=raw) {
        counts[0]+=groups;
        std::fill_n(pred,16,0);
        for (int g=0;g<groups;g++)
            write_group(out.data()+g*2*p.bits,input+16*g,pred,p.bits);
        return raw;
    }
    std::fill_n(out.data(),header,0);
    int pos=header;
    for (int g=0;g<groups;++g) {
        const int id=plan.mode[g], width=plan.width[g];
        const int bit=p.descriptor*g, shift=bit%8, byte=bit/8;
        const unsigned tag=unsigned(width | (id<<5))<<shift;
        out[byte]|=uint8_t(tag);
        if (shift+p.descriptor>8) out[byte+1]|=uint8_t(tag>>8);
        counts[id]++;
        const Value* x=input+16*g;
        predict(p,id,x,t,pred);
        write_group(out.data()+pos,x,pred,width);
        pos+=2*width;
    }
    return pos;
}

inline void decode(const Policy& p, const uint8_t* payload, int size, int t, int rows, Value* result) {
    const int groups=rows/16, raw=groups*2*p.bits;
    const bool packed=size<raw;
    int pos=packed ? (p.descriptor*groups+7)/8 : 0;
    if (size>raw || pos>size || (packed && p.method==fixed))
        throw std::runtime_error("invalid packet size");
    for (int g=0;g<groups;++g) {
        int tag=p.bits;
        if (packed) {
            int offset=p.descriptor*g, byte=offset/8, shift=offset%8;
            tag=payload[byte];
            if (shift+p.descriptor>8) tag|=int(payload[byte+1])<<8;
            tag=(tag>>shift)&((1<<p.descriptor)-1);
        }
        const int id=tag>>5, w=tag&31;
        if (!w || w>p.bits || pos+2*w>size || id>=p.choices)
            throw std::runtime_error("invalid group");
        Value* y=result+16*g;
        Value pred[16];
        predict(p,id,y,t,pred);
        const uint32_t sign=1u<<(w-1), mask=(sign<<1)-1;
        uint64_t word=0;
        int bits=0;
        for (int k=0;k<16;++k) {
            while (bits<w) {
                word|=uint64_t(payload[pos++])<<bits;
                bits+=8;
            }
            const int64_t value=int64_t((uint32_t(word)&mask)^sign)-sign+pred[k];
            const int limit=1<<(p.bits-1);
            if (value < -limit || value >= limit) throw std::runtime_error("decoded lane exceeds range");
            y[k]=Value(value);
            word>>=w;
            bits-=w;
        }
    }
    if (pos!=size) throw std::runtime_error("unconsumed bytes");
}
}  // namespace returns
