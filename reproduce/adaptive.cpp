// Trusted, prepacked matrices from adaptive.py. Use the same AVX-512 controls as bench.py.
#include "../kernels.cpp"
#include <cassert>

#if !defined(__AVX512VBMI__) || !defined(__AVX512BW__)
#error "The adaptive lookup benchmark requires AVX-512 VBMI and BW"
#endif

// Split 64 binary32 projections into four 64-byte register tables.
// Only 128 pairs are stored. Bit 7 negates the projection.
struct Four {
    __m512i p[4];
};
inline Four transpose_bytes(__m512i a, __m512i b, __m512i c, __m512i d) {
    alignas(64) static constexpr byte evens[64] = {
        0,  2,  4,   6,   8,   10,  12,  14,  16,  18,  20,  22,  24,  26,  28,  30,
        32, 34, 36,  38,  40,  42,  44,  46,  48,  50,  52,  54,  56,  58,  60,  62,
        64, 66, 68,  70,  72,  74,  76,  78,  80,  82,  84,  86,  88,  90,  92,  94,
        96, 98, 100, 102, 104, 106, 108, 110, 112, 114, 116, 118, 120, 122, 124, 126};
    const __m512i e = _mm512_load_si512(evens);
    const __m512i o = _mm512_add_epi8(e, _mm512_set1_epi8(1));
    __m512i ae = _mm512_permutex2var_epi8(a, e, b);
    __m512i ao = _mm512_permutex2var_epi8(a, o, b);
    __m512i ce = _mm512_permutex2var_epi8(c, e, d);
    __m512i co = _mm512_permutex2var_epi8(c, o, d);
    return {{_mm512_permutex2var_epi8(ae, e, ce), _mm512_permutex2var_epi8(ao, e, co),
             _mm512_permutex2var_epi8(ae, o, ce), _mm512_permutex2var_epi8(ao, o, co)}};
}

template <int Rows>
static void vbmi(const byte *codes, const float *table, float scale, const float *x, float *out,
                 int in) {
    alignas(64) float first[128], second[128], work[Rows] = {};
    for (int k = 0; k < 128; ++k) {
        first[k] = table[2 * k];
        second[k] = table[2 * k + 1];
    }
    for (int i = 0; i < in; i += 2, codes += Rows) {
        __m512 a = _mm512_set1_ps(x[i] * scale), b = _mm512_set1_ps(x[i + 1] * scale);
        auto dot = [&](int k) {
            __m512 d = _mm512_add_ps(_mm512_mul_ps(a, _mm512_load_ps(first + k)),
                                     _mm512_mul_ps(b, _mm512_load_ps(second + k)));
            return _mm512_castps_si512(d);
        };
        auto chunk = [&](int k) {
            return transpose_bytes(dot(k), dot(k + 16), dot(k + 32), dot(k + 48));
        };
        const Four p = chunk(0), q = chunk(64);
        for (int j = 0; j < Rows; j += 64) {
            __m512i idx = _mm512_loadu_si512(codes + j);
            // z and z+128 are antipodal. VPERMI2B ignores bit 7.
            __m512i w0 = _mm512_permutex2var_epi8(p.p[0], idx, q.p[0]);
            __m512i w1 = _mm512_permutex2var_epi8(p.p[1], idx, q.p[1]);
            __m512i w2 = _mm512_permutex2var_epi8(p.p[2], idx, q.p[2]);
            __m512i w3 = _mm512_permutex2var_epi8(p.p[3], idx, q.p[3]);
            // Copy the code's high bit into the sign operation on the high byte.
            w3 = _mm512_xor_si512(w3, _mm512_and_si512(idx, _mm512_set1_epi8(-128)));
            __m512i lo0 = _mm512_unpacklo_epi8(w0, w1), hi0 = _mm512_unpackhi_epi8(w0, w1);
            __m512i lo1 = _mm512_unpacklo_epi8(w2, w3), hi1 = _mm512_unpackhi_epi8(w2, w3);
            auto add = [&](int k, __m512i bytes) {
                _mm512_store_ps(work + j + k, _mm512_add_ps(_mm512_load_ps(work + j + k),
                                                            _mm512_castsi512_ps(bytes)));
            };
            add(0, _mm512_unpacklo_epi16(lo0, lo1));
            add(16, _mm512_unpackhi_epi16(lo0, lo1));
            add(32, _mm512_unpacklo_epi16(hi0, hi1));
            add(48, _mm512_unpackhi_epi16(hi0, hi1));
        }
    }
    for (int j = 0; j < Rows; j += 64)
        for (int i = 0; i < 4; i++)
            for (int k = 0; k < 4; k++)
                std::memcpy(out + j + i * 16 + k * 4, work + j + k * 16 + i * 4, 4 * sizeof(float));
}

// Same two nibbles as the INT4 control, with learned FP32 levels.
template <int Rows, int Inputs>
static void scalar_lut(const byte *codes, const float *levels, float scale, const float *x,
                       float *out) {
    const __m512 lut = _mm512_loadu_ps(levels);
    for (int i = 0; i < Inputs; i += 2, codes += Rows) {
        const __m512 u = _mm512_mul_ps(_mm512_set1_ps(x[i] * scale), lut);
        const __m512 v = _mm512_mul_ps(_mm512_set1_ps(x[i + 1] * scale), lut);
        for (int j = 0; j < Rows; j += 16) {
            __m512i idx =
                _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(codes + j)));
            __m512 dot = _mm512_add_ps(_mm512_permutexvar_ps(idx, u),
                                       _mm512_permutexvar_ps(_mm512_srli_epi32(idx, 4), v));
            _mm512_storeu_ps(out + j, _mm512_add_ps(_mm512_loadu_ps(out + j), dot));
        }
    }
}

template <int Rows, int Inputs>
static void run(int mode, const byte *packet, const float *table, const float *x, float *out) {
    const float scale = read_le<float>(packet);
    if (mode == 0)
        return vbmi<Rows>(packet + 4, table, scale, x, out, Inputs);
    std::memset(out, 0, Rows * sizeof(float));
    if (mode == 1)
        return dense<Rows, 1, 0, Inputs>(x, out, packet, table);
    if (mode == 2)
        return dense<Rows, 1, 16, Inputs>(x, out, packet, table);
    if (mode == 3)
        return scalar_lut<Rows, Inputs>(packet + 4, table, scale, x, out);
    assert(false);
}

extern "C" void project_adaptive(int mode, const byte *packet, const float *table, const float *x,
                                 float *out, int rows) {
    if (rows == 2304)
        return run<2304, 5120>(mode, packet, table, x, out);
    if (rows == 5120)
        return run<5120, 2304>(mode, packet, table, x, out);
    assert(false);
}
