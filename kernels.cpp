// Trusted in-process test fixtures only. bench.py verifies each packet before use.
// The classifier uses 64x64 and 64x10. The optional streaming test uses one large layer.
#include <cstdint>
#include <cstring>
#if defined(__AVX512F__) && !defined(ATLAS_PORTABLE)
#define USE_AVX512 1
#include <immintrin.h>
#else
#define USE_AVX512 0
#endif
extern "C" int vector_lookup() { return USE_AVX512; }

using byte = uint8_t;
template<typename T> inline T read_le(const byte *p) {
    T v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

template<int Width, int K, int Total> struct Reader {
    const byte *base;
    const byte *dictionary = nullptr, *tags = nullptr, *literals = nullptr, *rest = nullptr;
    unsigned bit = 0;
    static constexpr int count = 1024 / Width;

    void start(int block) {
        const byte *index = base + 13;
        const int blocks = (Total + count - 1) / count;
        const byte *payload = index + 8 * (blocks + 1);
        const byte *begin = payload + read_le<uint64_t>(index + 8 * block);
        const byte *end = payload + read_le<uint64_t>(index + 8 * (block + 1));
        const int n = block == blocks - 1 ? Total - block * count : count;
        dictionary = begin + 1;
        tags = dictionary + K;
        if constexpr (K == 7) literals = tags + (3 * n + 7) / 8;
        rest = end - n * (Width - 1);
        bit = 0;
    }

    inline float get(int i) {
        uint32_t w;
        if constexpr (K == 0) {
            if constexpr (Width == 2) w = read_le<uint16_t>(base + i * 2);
            else w = read_le<uint32_t>(base + i * 4);
        } else {
            if (i % count == 0) start(i / count);
            // The final tag can look ahead three bytes into the sign/fraction stream.
            unsigned tag = read_le<uint32_t>(tags + bit / 8) >> (bit % 8);
            unsigned exponent;
            if constexpr (K == 7) {
                unsigned r = tag & 7;
                exponent = r == 7 ? *literals++ : dictionary[r];
                bit += 3;
            } else {
                unsigned level = ((tag & 3) == 3) + ((tag & 15) == 15);
                unsigned r = 3 * level + ((tag >> (2 * level)) & 3);
                exponent = r == 9 ? ((tag >> 6) & 255) : dictionary[r];
                bit += (level + 1) * 2 + 8 * (r == 9);
            }
            unsigned sf = *rest++;
            if constexpr (Width == 4) {
                sf |= unsigned(read_le<uint16_t>(rest)) << 8;
                rest += 2;
            }
            constexpr int shift = 8 * Width - 9;
            constexpr unsigned s = 1u << shift;
            w = ((sf & s) << 8) | (exponent << shift) | (sf & (s - 1));
        }
        if constexpr (Width == 2) w <<= 16;
        float value;
        std::memcpy(&value, &w, 4);
        return value;
    }
};

template<int N, int Width, int K, int Rows = 64>
inline void dense(const float *x, float *y, const byte *data, const float *dirs) {
    constexpr int offset = N == 10 ? 4096 : 0;
    if constexpr (Width > 1) {
        Reader<Width,K, Rows == 64 ? 4736 : N*Rows> reader{data};
        for (int i = 0; i < Rows; ++i)
            for (int j = 0; j < N; ++j)
                y[j] += x[i] * reader.get(offset + i * N + j);
    } else {
        const float scale = read_le<float>(data + (N == 10 ? 4 : 0));
        const byte *codes = data + (Rows == 64 ? 8 : 4) + offset / 2;
        for (int i = 0; i < Rows; i += 2) {
            float a = x[i] * scale, b = x[i+1] * scale;
#if USE_AVX512
            // Both formats use 16-entry tables that fit in vector registers.
            if constexpr (N % 16 == 0) {
                __m512 va = _mm512_set1_ps(a), vb = _mm512_set1_ps(b);
                __m512 proj = _mm512_setzero_ps();
                if constexpr (K == 16) {
                    proj = _mm512_add_ps(_mm512_mul_ps(va, _mm512_loadu_ps(dirs)),
                                         _mm512_mul_ps(vb, _mm512_loadu_ps(dirs+16)));
                } else {
                    // INT4 stores q + 7. Precompute both products once per input pair.
                    const __m512 levels = _mm512_setr_ps(-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7,8);
                    va = _mm512_mul_ps(va, levels);
                    vb = _mm512_mul_ps(vb, levels);
                }
                for (int j = 0; j < N; j += 16) {
                    __m512i code = _mm512_cvtepu8_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes+j)));
                    __m512i hi = _mm512_srli_epi32(code, 4);
                    __m512 dots;
                    if constexpr (K == 16) {
                        // permutexvar uses only the low four bits of each index.
                        dots = _mm512_mul_ps(_mm512_permutexvar_ps(code, proj),
                                            _mm512_cvtepi32_ps(hi));
                    } else {
                        dots = _mm512_add_ps(_mm512_permutexvar_ps(code, va),
                                             _mm512_permutexvar_ps(hi, vb));
                    }
                    _mm512_storeu_ps(y+j, _mm512_add_ps(_mm512_loadu_ps(y+j), dots));
                }
                codes += N;
                continue;
            }
#endif
            if constexpr (K == 16) {
                // All outputs reuse these projections for the same two activations.
                float projection[16];
                for (int k = 0; k < 16; ++k)
                    projection[k] = a * dirs[k] + b * dirs[k+16];
                for (int j = 0; j < N; ++j) {
                    unsigned c = codes[j];
                    y[j] += projection[c & 15] * float(c >> 4);
                }
            } else {
                for (int j = 0; j < N; ++j) {
                    int c = codes[j];
                    y[j] += a * ((c & 15) - 7) + b * ((c >> 4) - 7);
                }
            }
            codes += N;
        }
    }
}

extern "C" void stream_layer(int mode, const byte *w, const float *dirs,
                             const float *x, float *out) {
    std::memset(out, 0, 4096 * sizeof(float));
    switch (mode) {
        case 20: return dense<4096,2,0,16384>(x,out,w,dirs);
        case 27: return dense<4096,2,7,16384>(x,out,w,dirs);
        case 29: return dense<4096,2,9,16384>(x,out,w,dirs);
        case 40: return dense<4096,4,0,16384>(x,out,w,dirs);
        case 1: return dense<4096,1,0,16384>(x,out,w,dirs);
        case 2: return dense<4096,1,16,16384>(x,out,w,dirs);
    }
}

template<int Width, int K>
void run(const byte *weights, const float *bias, const float *dirs,
         const float *input, float *scores, int n) {
    for (int ex = 0; ex < n; ++ex) {
        float h[64];
        std::memcpy(h, bias, 64 * 4);
        std::memcpy(scores, bias + 64, 10 * 4);
        dense<64,Width,K>(input, h, weights, dirs);
        for (float &v : h) if (v < 0) v = 0;
        dense<10,Width,K>(h, scores, weights, dirs);
        scores += 10;
        input += 64;
    }
}

extern "C" void infer(int mode, const byte *w, const float *b, const float *dirs,
                      const float *x, float *out, int n) {
    switch (mode) {
        case 20: return run<2,0>(w,b,dirs,x,out,n);
        case 27: return run<2,7>(w,b,dirs,x,out,n);
        case 29: return run<2,9>(w,b,dirs,x,out,n);
        case 40: return run<4,0>(w,b,dirs,x,out,n);
        case 47: return run<4,7>(w,b,dirs,x,out,n);
        case 49: return run<4,9>(w,b,dirs,x,out,n);
        case 1: return run<1,0>(w,b,dirs,x,out,n);
        case 2: return run<1,16>(w,b,dirs,x,out,n);
    }
}
