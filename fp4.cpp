// MXFP4 GEMV for a trusted [out, in] E2M1 projection, 32 inputs per E8M0 scale.
// Logical dimensions are divisible by 64 outputs and 32 inputs.
#include <cstdint>
#include <cstring>
#include <cmath>
#if defined(__AVX512F__) && !defined(FP4_PORTABLE)
#include <immintrin.h>
#include <vector>
#define USE_FP4_AVX512 1
#else
#define USE_FP4_AVX512 0
#endif

using byte = uint8_t;
static constexpr float value[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, 0, -.5f, -1, -1.5f, -2, -3, -4, -6};

#if USE_FP4_AVX512
inline __m512i load16(const byte *p) {
    return _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p)));
}

// Direct row-major SIMD control. Each lane accumulates a different input pair.
// Its horizontal reduction order differs from both output-parallel implementations.
static void direct(const byte *codes, const byte *scales, const float *x, float *out, int rows,
                   int groups) {
    const __m512 lut = _mm512_loadu_ps(value);
    float powers[255];
    for (int i = 0; i < 255; ++i)
        powers[i] = std::ldexp(1.f, i - 127);
    // Deinterleave once, avoiding a repeated shuffle in every output row.
    std::vector<float> act(groups * 32);
    for (int g = 0; g < groups; ++g)
        for (int k = 0; k < 16; ++k) {
            act[32 * g + k] = x[32 * g + 2 * k];
            act[32 * g + 16 + k] = x[32 * g + 2 * k + 1];
        }
    for (int j = 0; j < rows; ++j) {
        __m512 sum = _mm512_setzero_ps();
        for (int g = 0; g < groups; ++g) {
            __m512i q = load16(codes);
            __m512 a =
                _mm512_mul_ps(_mm512_permutexvar_ps(q, lut), _mm512_loadu_ps(act.data() + 32 * g));
            __m512 b = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(q, 4), lut),
                                     _mm512_loadu_ps(act.data() + 32 * g + 16));
            sum = _mm512_add_ps(sum,
                                _mm512_mul_ps(_mm512_add_ps(a, b), _mm512_set1_ps(powers[*scales++])));
            codes += 16;
        }
        out[j] = _mm512_reduce_add_ps(sum);
    }
}
#endif

// Both methods use a lossless byte permutation [group, row_tile, pair, row_in_tile].
// Activation lookup substitutes two register lookups for two decodes and multiplies.
template <bool Lookup>
static void tiled(const byte *codes, const byte *scales, const float *x, float *out, int rows,
                  int groups) {
    std::memset(out, 0, rows * sizeof(float));
    for (int g = 0; g < groups; ++g, x += 32) {
#if USE_FP4_AVX512
        const __m512 lut = _mm512_loadu_ps(value);
        __m512 activation[32];
        if constexpr (Lookup)
            for (int k = 0; k < 32; ++k)
                activation[k] = _mm512_mul_ps(_mm512_set1_ps(x[k]), lut);
        for (int j = 0; j < rows; j += 64) {
            __m512 sum[4] = {};
            for (int k = 0; k < 32; k += 2, codes += 64) {
                __m512 a = Lookup ? activation[k] : _mm512_set1_ps(x[k]);
                __m512 b = Lookup ? activation[k + 1] : _mm512_set1_ps(x[k + 1]);
                for (int t = 0; t < 4; ++t) {
                    const __m512i lo = load16(codes + 16 * t);
                    const __m512i hi = _mm512_srli_epi32(lo, 4);
                    __m512 u = _mm512_permutexvar_ps(lo, Lookup ? a : lut);
                    __m512 v = _mm512_permutexvar_ps(hi, Lookup ? b : lut);
                    if constexpr (!Lookup) {
                        u = _mm512_mul_ps(u, a);
                        v = _mm512_mul_ps(v, b);
                    }
                    sum[t] = _mm512_add_ps(sum[t], _mm512_add_ps(u, v));
                }
            }
            for (int t = 0; t < 4; ++t, scales += 16) {
                // E8M0 byte 0 is 2^-127, a subnormal FP32 value. 255 was rejected.
                __m512i bits = _mm512_slli_epi32(load16(scales), 23);
                __m512 scale = _mm512_castsi512_ps(_mm512_max_epi32(bits, _mm512_set1_epi32(1 << 22)));
                float *y = out + j + 16 * t;
                _mm512_storeu_ps(y, _mm512_add_ps(_mm512_loadu_ps(y), _mm512_mul_ps(sum[t], scale)));
            }
        }
#else
        float activation[32][16];
        if constexpr (Lookup)
            for (int k = 0; k < 32; ++k)
                for (int q = 0; q < 16; ++q)
                    activation[k][q] = x[k] * value[q];
        for (int j = 0; j < rows; j += 64) {
            float sum[64] = {};
            for (int k = 0; k < 32; k += 2, codes += 64) {
                for (int t = 0; t < 64; ++t) {
                    byte lo = codes[t] & 15, hi = codes[t] >> 4;
                    float a = Lookup ? activation[k][lo] : value[lo] * x[k];
                    float b = Lookup ? activation[k + 1][hi] : value[hi] * x[k + 1];
                    sum[t] += a + b;
                }
            }
            for (int t = 0; t < 64; ++t)
                out[j + t] += sum[t] * std::ldexp(1.f, int(*scales++) - 127);
        }
#endif
    }
}

extern "C" int has_direct() {
#if USE_FP4_AVX512
    return 1;
#else
    return 0;
#endif
}

extern "C" void project(int mode, const byte *w, const byte *s, const float *x, float *out, int rows,
                        int groups) {
    if (mode == 0) return tiled<false>(w, s, x, out, rows, groups);
    if (mode == 1) return tiled<true>(w, s, x, out, rows, groups);
#if USE_FP4_AVX512
    if (mode == 2) return direct(w, s, x, out, rows, groups);
#endif
}
