// Row-major baselines, the preceding tiled scale decoder and the mirrored lookup helper.
#pragma once
#include <zlib.h>

using Bytes = std::vector<B>;
inline void require(bool ok) {
    if (!ok)
        throw std::runtime_error("row benchmark validation failed");
}
inline U word(const Bytes &p, U i) {
    require(i <= p.size() && p.size() - i >= 4);
    U value;
    __builtin_memcpy(&value, p.data() + i, 4);
    return value;
}


extern "C" uint32_t libdeflate_crc32(uint32_t, const void *, size_t);
// For the A/B benchmark only. Both implementations compute IEEE CRC-32.
inline bool legacy_crc = false;
inline U update_crc(U previous, const B *p, size_t n) {
    return legacy_crc ? ::crc32_z(previous, p, n) : libdeflate_crc32(previous, p, n);
}
inline U quick_crc(const B *p, size_t n) { return update_crc(0, p, n); }
inline U raw_crc(const B *packed, const B *scales, U blocks) {
    return update_crc(quick_crc(packed, blocks * 16), scales, blocks);
}

namespace tab2 {
U load16(const B *p) { return p[0] | (U(p[1]) << 8); }
void append(Bytes &dst, U x, int length = 4) {
    for (int j = 0; j < length; ++j)
        dst.push_back(B(x >> (8 * j)));
}
void patch(Bytes &dst, size_t pos, U x) {
    for (int j = 0; j < 4; ++j)
        dst[pos + j] = B(x >> (8 * j));
}
} // namespace tab2

// One matrix of 368640 groups. Keep FP4 packed, compress only E8M0.
namespace scale_tile {
using tab2::append;
using tab2::patch;
constexpr U width = 2880, count = 128, n = width * count;
constexpr U sig = 0x31534154, head = 12 + 4 * (count + 2);

inline Bytes encode(const Bytes &raw) {
    require(raw.size() == 17 * n);
    Bytes p(head, 0);
    patch(p, 0, sig);
    patch(p, 4, n);
    patch(p, 8, width);
    p.reserve(raw.size() + head + 8 * count);
    for (U i = 0; i < count; ++i) {
        const B *w = raw.data() + i * width * 16;
        const B *s = raw.data() + n * 16 + i * width;
        U start = p.size(), bits = start + 16 * width;
        patch(p, 12 + 4 * i, start);
        p.insert(p.end(), w, w + width * 16);
        p.resize(bits + width / 8);
        for (U j = 0; j < width; ++j) {
            if (s[j] == 121)
                p[bits + j / 8] |= 1u << (j & 7);
            else if (s[j] != 120) {
                append(p, j, 2);
                p.push_back(s[j]);
                if (p.size() >= bits + width) {
                    p.resize(bits);
                    p.insert(p.end(), s, s + width);
                    break;
                }
            }
        }
        append(p, raw_crc(w, s, width));
        append(p, quick_crc(p.data() + start, p.size() - start));
    }
    patch(p, head - 8, p.size());
    patch(p, head - 4, quick_crc(p.data(), head - 4));
    return p;
}

inline void check_header(const Bytes &p) {
    require(p.size() >= head && word(p, 0) == sig && word(p, 4) == n && word(p, 8) == width);
    require(word(p, 12) == head && word(p, head - 8) == p.size());
    require(word(p, head - 4) == quick_crc(p.data(), head - 4));
}

// Skip CRCs only on a view already validated in full and kept immutable.
template <bool Verify = true> inline const B *tile(const Bytes &p, U i, B *w, B *s) {
    require(i < count);
    U a = word(p, 12 + 4 * i), b = word(p, 16 + 4 * i);
    require(a >= head && a < b && b <= p.size());
    require(b - a >= 16 * width + width / 8 + 8 && b - a <= 17 * width + 8);
    if constexpr (Verify)
        require(quick_crc(p.data() + a, b - a - 4) == word(p, b - 4));
    if (w)
        memcpy(w, p.data() + a, width * 16);
    U bits = a + 16 * width;
    if (b - bits == width + 8) {
        memcpy(s, p.data() + bits, width);
    } else {
        const auto base = _mm512_set1_epi8(120), high = _mm512_set1_epi8(121);
        for (U j = 0; j < width; j += 64) {
            uint64_t mask;
            memcpy(&mask, p.data() + bits + j / 8, 8);
            _mm512_storeu_si512(s + j, _mm512_mask_blend_epi8(mask, base, high));
        }
        U ex = bits + width / 8;
        require((b - 8 - ex) % 3 == 0);
        for (; ex < b - 8; ex += 3) {
            U j = tab2::load16(p.data() + ex);
            require(j < width);
            s[j] = p[ex + 2];
        }
    }
    if constexpr (Verify)
        require(raw_crc(w ? w : p.data() + a, s, width) == word(p, b - 8));
    return p.data() + a;
}

inline Bytes decode(const Bytes &p) {
    check_header(p);
    Bytes raw(n * 17);
    for (U i = 0; i < count; ++i)
        tile(p, i, raw.data() + i * width * 16, raw.data() + n * 16 + i * width);
    return raw;
}
} // namespace scale_tile

struct Kernel {
    struct Inputs {
        __m512 even, odd;
    };
    std::vector<Inputs> act;
    float powers[256];
    Kernel(const float *x, U stride) : act(stride) {
        const auto even =
            _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const auto odd = _mm512_add_epi32(even, _mm512_set1_epi32(1));
        for (auto &a : act) {
            auto lo = _mm512_loadu_ps(x), hi = _mm512_loadu_ps(x + 16);
            a.even = _mm512_permutex2var_ps(lo, even, hi);
            a.odd = _mm512_permutex2var_ps(lo, odd, hi);
            x += 32;
        }
        // Exponent 255 is reserved. All study tensors have finite scales.
        for (U i = 0; i < 256; ++i) {
            U bits = i ? (i << 23) : (1u << 22);
            memcpy(&powers[i], &bits, 4);
        }
    }
    void apply(const B *w, const B *s, U rows, float *out) const {
        const auto lut =
            _mm512_setr_ps(0, .5f, 1, 1.5f, 2, 3, 4, 6, 0, -.5f, -1, -1.5f, -2, -3, -4, -6);
        for (U j = 0; j < rows; ++j) {
            auto sum = _mm512_setzero_ps();
            for (auto &a : act) {
                auto q = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)w));
                auto low = _mm512_mul_ps(_mm512_permutexvar_ps(q, lut), a.even);
                auto high =
                    _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(q, 4), lut), a.odd);
                sum = _mm512_add_ps(
                    sum, _mm512_mul_ps(_mm512_add_ps(low, high), _mm512_set1_ps(powers[*s++])));
                w += 16;
            }
            out[j] = _mm512_reduce_add_ps(sum);
        }
    }
};

// Sample matrix strides are multiples of 8.
// The last FMA preserves the reference order whenever scaling by the
// power of two is exact (no underflow or overflow before accumulation).
struct Native8 : Kernel {
    using Kernel::Kernel;
    void apply(const unsigned char *w, const unsigned char *s, unsigned rows, float *out) const {
        const auto lut =
            _mm512_setr_ps(0, .5f, 1, 1.5f, 2, 3, 4, 6, 0, -.5f, -1, -1.5f, -2, -3, -4, -6);
        unsigned g = act.size();
        if (g % 8) {
            Kernel::apply(w, s, rows, out);
            return;
        }
        for (unsigned j = 0; j < rows; ++j) {
            auto sum = _mm512_setzero_ps();
            for (unsigned k = 0; k < g; k += 8) {
#pragma GCC unroll 8
                for (unsigned r = 0; r < 8; ++r) {
                    unsigned i = k + r;
                    auto q = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(w + 16 * i)));
                    auto lo = _mm512_permutexvar_ps(q, lut);
                    auto hi = _mm512_permutexvar_ps(_mm512_srli_epi32(q, 4), lut);
                    auto v = _mm512_add_ps(_mm512_mul_ps(lo, act[i].even),
                                           _mm512_mul_ps(hi, act[i].odd));
                    sum = _mm512_fmadd_ps(v, _mm512_set1_ps(powers[s[i]]), sum);
                }
            }
            out[j] = _mm512_reduce_add_ps(sum);
            s += g;
            w += 16 * g;
        }
    }
};

// Same byte-plane transpose as the adaptive table benchmark.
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
