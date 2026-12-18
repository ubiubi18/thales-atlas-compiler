// Optional kernels for the fused.cpp benchmark.
#pragma once
#include "difference.h"

struct Difference22 {
    // Each live projection table is padded to two vector registers.
    __m512 lo, hi;
    struct alignas(64) Coordinates {
        float a[32]{}, b[32]{};
        constexpr Coordinates() {
            for (int i = 0; i < difference::length; ++i) {
                a[i] = difference::marks[i].x * .5f;
                b[i] = difference::marks[i].y * .5f;
            }
        }
    };
    static inline const Coordinates map;
    void build(float x, float y) {
        auto projection = [&](int offset) {
            return _mm512_add_ps(_mm512_mul_ps(_mm512_set1_ps(x), _mm512_load_ps(map.a + offset)),
                                 _mm512_mul_ps(_mm512_set1_ps(y), _mm512_load_ps(map.b + offset)));
        };
        lo = projection(0);
        hi = projection(16);
    }
    void add(const B *packed, __m512 *sum) const {
        const auto c = _mm512_loadu_si512(packed);
        auto select = [&](const B *p) {
            // Each VBMI permutation takes seven bits. The eighth selects the half.
            const auto a = _mm512_permutex2var_epi8(_mm512_load_si512(p), c, _mm512_load_si512(p + 64));
            const auto b = _mm512_permutex2var_epi8(_mm512_load_si512(p + 128), c, _mm512_load_si512(p + 192));
            return _mm512_mask_blend_epi8(_mm512_movepi8_mask(c), a, b);
        };
        auto first = select(difference::indices.first);
        auto second = select(difference::indices.second);
        #pragma GCC unroll 4
        for (int t = 0; t < 4; t++) {
            auto i = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(first, t));
            auto j = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(second, t));
            auto p = _mm512_permutex2var_ps(lo, i, hi);
            auto q = _mm512_permutex2var_ps(lo, j, hi);
            sum[t] = _mm512_add_ps(sum[t], _mm512_sub_ps(p, q));
        }
    }
};

struct Signed16 {
    // Entries 0..7 are x times a magnitude. Entries 8..15 use y instead.
    __m512 table;
    void build(float x, float y) {
        auto v = _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(x), _mm512_set1_ps(y));
        table = _mm512_mul_ps(v, _mm512_broadcast_f32x8(_mm256_loadu_ps(value)));
    }
    void add(const B *packed, __m512 *sum) const {
        auto lookup = [&](const __m512i index, const __m512i sign) {
            auto v = _mm512_castps_si512(_mm512_permutexvar_ps(index, table));
            // XOR v with only the sign bit of sign.
            return _mm512_castsi512_ps(_mm512_ternarylogic_epi32(v, sign, _mm512_set1_epi32(INT32_MIN), 0x78));
        };
        for (int t = 0; t < 4; t++) {
            auto c = load16(packed + 16*t);
            auto p = lookup(_mm512_and_si512(c, _mm512_set1_epi32(7)), _mm512_slli_epi32(c, 28));
            auto q = lookup(_mm512_or_si512(_mm512_srli_epi32(c, 4), _mm512_set1_epi32(8)), _mm512_slli_epi32(c, 24));
            sum[t] = _mm512_add_ps(sum[t], _mm512_add_ps(p, q));
        }
    }
};

// Same output order, 64-row tile geometry, and scale handling as full<S>.
template <class Table, int S> __attribute__((noinline)) void atlas(Data &d) {
    const B *w = d.out64.data(), *sc = side<S>(d), *rare = d.extra.data();
    const float *x = d.x.data();
    float *y = d.y.data();
    std::fill_n(y, d.rows, 0.f);
    for (U g = 0; g < d.g; g++, x += 32) {
        Table tables[16];
        for (U i = 0; i < 16; i++)
            tables[i].build(x[2*i], x[2*i+1]);
        for (U j = 0; j < d.rows; j += 64) {
            __m512 sum[4] = {};
            for (U i = 0; i < 16; i++, w += 64)
                tables[i].add(w, sum);
            for (U a = 0; a < 4; a++) {
                auto k = power<S>(sc, g * d.rows + j + 16 * a, rare);
                auto dst = y + j + 16 * a;
                _mm512_storeu_ps(dst, _mm512_fmadd_ps(k, sum[a], _mm512_loadu_ps(dst)));
            }
        }
    }
}

template <class Table> void check_grid(const char *label) {
    F grid;
    for (int i = 0; i < 256; i++) {
        if ((i & 127) == 127) continue;
        int e = (i >> 3) & 15, f = i & 7;
        float z = e ? std::ldexp(float(8 + f), e - 10) : std::ldexp(float(f), -9);
        grid.push_back((i & 128) ? -z : z);
    }
    alignas(64) B codes[256];
    std::iota(codes, codes + 256, 0);
    size_t checks = 0;
    for (float x : grid) for (float y : grid) {
        Table table;
        table.build(x, y);
        for (U start = 0; start < 256; start += 64) {
            __m512 sum[4] = {};
            table.add(codes + start, sum);
            alignas(64) float out[64];
            for (U t = 0; t < 4; t++)
                _mm512_store_ps(out + 16*t, sum[t]);
            for (U j = 0; j < 64; j++) {
                U c = start + j;
                check(out[j] == x*value[c & 15] + y*value[c >> 4]);
                checks++;
            }
        }
    }
    fprintf(stderr, "%s SIMD numeric checks passed: %zu\n", label, checks);
}

void difference_suite(Set &matrices, std::mt19937 &rng, int reps) {
    check_grid<Difference22>("difference22");
    check_grid<Signed16>("signed16");
    // Compare each atlas byte-for-byte with lookup_raw on every sweep, including gate and up.
    // BF16 uses another accumulation order. Check raw vs mask exactly and report any deviations.
    const Methods methods = {
        {"lookup_raw", 0, full<0>}, {"lookup_mask", 0, full<2>},
        {"mirror_raw", 0, full<0, true>}, {"mirror_mask", 0, full<2, true>},
        {"diff22_raw", 0, atlas<Difference22, 0>}, {"diff22_mask", 0, atlas<Difference22, 2>},
        {"signed16_raw", 0, atlas<Signed16, 0>}, {"signed16_mask", 0, atlas<Signed16, 2>},
        {"bf4_inline", 8, bf<3, 4>}, {"bf4_mask", 8, bf<2, 4>}
    };
    suite(matrices, rng, "fp8", methods, reps, false, true);
    suite(matrices, rng, "experts", methods, reps, true, true);
}
