// MXFP4 GEMV for a trusted [out, in] E2M1 projection, 32 inputs per E8M0 scale.
// Logical dimensions are divisible by 64 outputs and 32 inputs.
#include <algorithm>
#include <limits>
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

#if USE_FP4_AVX512 && defined(__AVX512BW__) && defined(__AVX512VNNI__)
#define USE_FP4_VNNI 1
// Both VNNI paths use doubled E2M1 values and one E8M0 scale per 32 weights.
static inline void add_group(float *out, const byte *scales, __m512i sum, __m512 factor) {
    // E8M0 exponent zero represents 2^-127.
    __m512i bits = _mm512_max_epi32(_mm512_slli_epi32(load16(scales), 23),
                                    _mm512_set1_epi32(1 << 22));
    __m512 dot = _mm512_mul_ps(_mm512_cvtepi32_ps(sum), factor);
    __m512 y = _mm512_mul_ps(dot, _mm512_castsi512_ps(bits));
    _mm512_storeu_ps(out, _mm512_add_ps(_mm512_loadu_ps(out), y));
}

// Layout [group, 16-row tile, subblock, row, four packed pairs].
// Each output gets one lane. Quantize the 32 inputs once for all output rows.
static void vnni(const byte *codes, const byte *scales, const float *x, float *out, int rows,
                 int groups) {
    // Shuffle unsigned bytes into 12 + 2 * E2M1 for VPDPBUSD.
    const __m512i table = _mm512_broadcast_i32x4(
        _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
    const __m512i mask = _mm512_set1_epi8(15);
    std::memset(out, 0, rows * sizeof(float));
    for (int g = 0; g < groups; ++g, x += 32) {
        float peak = 0;
        for (int i = 0; i < 32; ++i)
            peak = std::max(peak, std::fabs(x[i]));
        const float step = std::max(peak / 127.f, std::numeric_limits<float>::min());
        __m512i even[4], odd[4];
        int sum = 0;
        for (int k = 0; k < 4; ++k) {
            int8_t a[4], b[4];
            for (int i = 0; i < 4; ++i) {
                a[i] = static_cast<int8_t>(std::nearbyintf(x[8 * k + 2 * i] / step));
                b[i] = static_cast<int8_t>(std::nearbyintf(x[8 * k + 2 * i + 1] / step));
                sum += a[i] + b[i];
            }
            int32_t qa, qb;
            std::memcpy(&qa, a, 4);
            std::memcpy(&qb, b, 4);
            even[k] = _mm512_set1_epi32(qa);
            odd[k] = _mm512_set1_epi32(qb);
        }
        // Remove the offset of 12 added to each weight for unsigned × signed dot products.
        const __m512i correction = _mm512_set1_epi32(-12 * sum);
        const __m512 factor = _mm512_set1_ps(step * 0.5f);
        for (int j = 0; j < rows; j += 16, codes += 256, scales += 16) {
            __m512i lo = correction, hi = _mm512_setzero_si512();
            for (int k = 0; k < 4; ++k) {
                __m512i w = _mm512_loadu_si512(codes + 64 * k);
                __m512i u = _mm512_shuffle_epi8(table, _mm512_and_si512(w, mask));
                __m512i v =
                    _mm512_shuffle_epi8(table, _mm512_and_si512(_mm512_srli_epi16(w, 4), mask));
                lo = _mm512_dpbusd_epi32(lo, u, even[k]);
                hi = _mm512_dpbusd_epi32(hi, v, odd[k]);
            }
            add_group(out + j, scales, _mm512_add_epi32(lo, hi), factor);
        }
    }
}

// Two inputs to the same matrix can share the weight loads and permutations.
// Keep independent activation scales and accumulators for each input.
template <int Batch>
static void vnni16(const byte *codes, const byte *scales, const float *x, float *out, int rows,
                   int groups) {
    // Duplicate the table so the fifth VPERMW index bit has no effect.
    const __m512i table = _mm512_broadcast_i64x4(
        _mm256_setr_epi16(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    std::memset(out, 0, Batch * rows * sizeof(float));
    for (int g = 0; g < groups; ++g, x += 32) {
        __m512 factor[Batch];
        int32_t inputs[Batch][4][4];
        for (int t = 0; t < Batch; ++t) {
            const float *in = x + t * groups * 32;
            float peak = 0;
            for (int i = 0; i < 32; ++i)
                peak = std::max(peak, std::fabs(in[i]));
            const float step = std::max(peak / 32767.f, std::numeric_limits<float>::min());
            factor[t] = _mm512_set1_ps(step * 0.5f);
            for (int k = 0; k < 4; ++k) {
                // A 32-bit lane contains eight weights. Pair nibble i with nibble i+4.
                for (int i = 0; i < 4; ++i) {
                    int16_t pair[2] = {static_cast<int16_t>(std::nearbyintf(in[8 * k + i] / step)),
                                       static_cast<int16_t>(std::nearbyintf(in[8 * k + i + 4] / step))};
                    std::memcpy(&inputs[t][k][i], pair, sizeof(pair));
                }
            }
        }
        for (int j = 0; j < rows; j += 16, codes += 256, scales += 16) {
            __m512i sums[Batch][4] = {};
            for (int k = 0; k < 4; ++k) {
                const __m512i w = _mm512_loadu_si512(codes + 64 * k);
                const __m512i weights[4] = {
                    _mm512_permutexvar_epi16(w, table),
                    _mm512_permutexvar_epi16(_mm512_srli_epi16(w, 4), table),
                    _mm512_permutexvar_epi16(_mm512_srli_epi16(w, 8), table),
                    _mm512_permutexvar_epi16(_mm512_srli_epi16(w, 12), table)};
                for (int i = 0; i < 4; ++i)
                    for (int t = 0; t < Batch; ++t)
                        sums[t][i] = _mm512_dpwssd_epi32(sums[t][i], weights[i],
                                                         _mm512_set1_epi32(inputs[t][k][i]));
            }
            // 32 * 12 * 32767 < 2^24, so conversion of the group sum to FP32 is exact.
            for (int t = 0; t < Batch; ++t) {
                const __m512i *s = sums[t];
                __m512i sum = _mm512_add_epi32(_mm512_add_epi32(s[0], s[1]),
                                               _mm512_add_epi32(s[2], s[3]));
                add_group(out + t * rows + j, scales, sum, factor[t]);
            }
        }
    }
}

// Both paths cross the Python/C++ boundary once. x and out each hold two contiguous vectors.
extern "C" void project_pair16(int shared, const byte *w, const byte *s, const float *x, float *out,
                               int rows, int groups) {
    if (shared) return vnni16<2>(w, s, x, out, rows, groups);
    vnni16<1>(w, s, x, out, rows, groups);
    vnni16<1>(w, s, x + 32 * groups, out + rows, rows, groups);
}
#else
#define USE_FP4_VNNI 0
#endif

extern "C" int has_vnni() { return USE_FP4_VNNI; }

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
#if USE_FP4_VNNI
    if (mode == 3) return vnni(w, s, x, out, rows, groups);
    if (mode == 4) return vnni16<1>(w, s, x, out, rows, groups);
#endif
}
