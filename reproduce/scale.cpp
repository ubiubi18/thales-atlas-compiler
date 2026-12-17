// rANS for verified MXFP4 samples on little-endian x86. Decode only our own packets.
// Symbols 0..3 stand for scale bytes 120, 121, 119, 122. Symbol 4 is a literal.
#include <cstdint>
#include <cstring>
#include <immintrin.h>

using Byte = uint8_t;
constexpr uint32_t lower = 1u << 23, precision = 14, scale = 1u << precision;

// The 16 code bytes hold 32 signed E2M1 weights. Squaring removes the sign.
// Twice each magnitude is an integer. The largest possible sum of squares is 4608.
static inline int context(const Byte *w) {
    const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w));
    const auto mask = _mm_set1_epi8(7);
    const auto lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12);
    auto a = _mm_shuffle_epi8(lut, _mm_and_si128(x, mask));
    auto b = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(x, 4), mask));
    auto z = _mm_add_epi16(_mm_maddubs_epi16(a, a), _mm_maddubs_epi16(b, b));
    z = _mm_hadd_epi16(z, z);
    z = _mm_hadd_epi16(z, z);
    z = _mm_hadd_epi16(z, z);
    const int bin = _mm_extract_epi16(z, 0) >> 5;
    return bin > 63 ? 63 : bin;
}

extern "C" int encode(const Byte *w, const Byte *s, int n, const uint16_t *freq, Byte *stream) {
    uint32_t state = lower;
    int pos = 0;
    for (int i = n - 1; i >= 0; --i) {
        const auto *f = freq + 5 * context(w + 16 * i);
        const int k = s[i] == 120 ? 0 : s[i] == 121 ? 1 : s[i] == 119 ? 2 : s[i] == 122 ? 3 : 4;
        int base = 0;
        for (int j = 0; j < k; ++j) base += f[j];
        const uint32_t width = f[k];
        while (state >= ((lower >> precision) << 8) * width) {
            stream[pos++] = state;
            state >>= 8;
        }
        state = (state / width) * scale + (state % width) + base;
    }
    std::memcpy(stream + pos, &state, 4);
    return pos + 4;
}

extern "C" int decode(const Byte *w, Byte *s, int n, const uint16_t *freq, const Byte *stream,
                      int size, const Byte *esc, int literals) {
    uint32_t state = 0;
    int pos = size - 4, idx = 0;
    if (pos < 0) return -1;
    std::memcpy(&state, stream + pos, 4);
    for (int i = 0; i < n; ++i) {
        const auto *f = freq + 5 * context(w + 16 * i);
        uint32_t v = state & (scale - 1);
        int k = 0;
        while (k < 4 && v >= f[k]) {
            v -= f[k];
            ++k;
        }
        if (k == 4 && idx >= literals) return -2;
        s[i] = k == 0 ? 120 : k == 1 ? 121 : k == 2 ? 119 : k == 3 ? 122 : esc[idx++];
        state = (state >> precision) * f[k] + v;
        while (state < lower) {
            if (!pos) return -3;
            state = (state << 8) | stream[--pos];
        }
    }
    return (pos == 0 && idx == literals && state == lower) ? 0 : -4;
}
