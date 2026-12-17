// Trusted, prepacked matrices from refine.py. Both stages use the same FP32 inputs.
#include "adaptive.cpp"

#if !defined(__AVX512VL__)
#error "The short row tails also require AVX-512 VL"
#endif

// Control: the second atlas code is a full plane with the scale halved.
extern "C" void add_dense(const byte *packet, const float *table, const float *x, float *out,
                          int rows) {
    alignas(64) float delta[5120];
    project_adaptive(0, packet, table, x, delta, rows);
    for (int r = 0; r < rows; ++r)
        out[r] += delta[r];
}

// Each common correction packs a 13-bit input index and a 3-bit coefficient index.
// Fold the half scale into the coefficients when preparing the sparse rows.
extern "C" void add_sparse(const uint32_t *offset, const uint16_t *codes, const float *levels,
                           const uint16_t *position, const float *rare, int count, const float *x,
                           float *out, int rows) {
    const auto lut = _mm512_loadu_ps(levels);
    auto term = [&](const __m256i packed) {
        const auto index = _mm512_cvtepu16_epi32(packed);
        auto weight = _mm512_permutexvar_ps(_mm512_srli_epi32(index, 13), lut);
        auto column = _mm512_and_si512(index, _mm512_set1_epi32(8191));
        return _mm512_mul_ps(weight, _mm512_i32gather_ps(column, x, 4));
    };
    for (int r = 0; r < rows; ++r) {
        uint32_t i = offset[r], end = offset[r + 1];
        __m512 sum = _mm512_setzero_ps();
        for (; i + 16 <= end; i += 16) {
            auto packed = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(codes + i));
            sum = _mm512_add_ps(sum, term(packed));
        }
        if (i < end) {
            __mmask16 mask = (1u << (end - i)) - 1;
            auto tail = _mm256_maskz_loadu_epi16(mask, codes + i);
            sum = _mm512_mask_add_ps(sum, mask, sum, term(tail));
        }
        out[r] += _mm512_reduce_add_ps(sum);
    }
    for (int i = 0; i < count; ++i)
        out[position[2 * i]] += x[position[2 * i + 1]] * rare[i];
}
