// Single-thread MXFP4 screening and independent paired confirmation on the 18 pinned matrices.
#include "../fp4.cpp"
#include <chrono>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <stdexcept>
using B = byte;
using U = unsigned;
#include "fused_controls.h"
static constexpr U N = 368640;
using Clock = std::chrono::steady_clock;
inline double ms(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

void check(bool v) {
    if (!v)
        throw std::runtime_error("Invalid sample, layout or arithmetic");
}
// Use the same alignment for every matrix and scale stream.
template <class T> struct Aligned {
    using value_type = T;
    T *allocate(size_t n) {
        void *p = nullptr;
        if (posix_memalign(&p, 64, n * sizeof(T)))
            throw std::bad_alloc();
        return static_cast<T *>(p);
    }
    void deallocate(T *p, size_t) { free(p); }
    bool operator==(const Aligned &) const { return true; }
    bool operator!=(const Aligned &) const { return false; }
};
using Buffer = std::vector<B, Aligned<B>>;
using F = std::vector<float>;
template <int Width> inline void packScales(const Buffer &s, Buffer &bits, Buffer &ex) {
    // Reserve all ones as an escape. The all-121 case also uses literals.
    for (U i = 0; i < N; i += Width) {
        U a = 0;
        for (U t = 0; t < Width; t++) {
            if (s[i + t] == 121)
                a |= 1U << t;
            else if (s[i + t] != 120) {
                a = (1U << Width) - 1;
                break;
            }
        }
        if (a == (1U << Width) - 1)
            ex.insert(ex.end(), s.data() + i, s.data() + i + Width);
        for (U j = 0; j < Width / 8; j++)
            bits.push_back(a >> (j * 8));
    }
}
struct Data {
    U rows, g;
    Buffer w, scale, ts, mask, extra, out64, mirror, dot, linear;
    F x, y;
    Bytes legacy;
    Data()
        : w(16 * N), scale(N), ts(N), out64(16 * N), mirror(16 * N), dot(16 * N), linear(17 * N) {}
    void pack() {
        g = N / rows;
        x.resize(g * 32);
        y.resize(rows);
        for (U j = 0; j < rows; j++)
            for (U i = 0; i < g; i++) {
                U s = scale[j * g + i];
                check(s >= 117 && s <= 124);
                ts[i * rows + j] = s;

                for (U t = 0; t < 16; t++) {
                    B c = w[(j * g + i) * 16 + t];
                    out64[((i * rows + j / 64 * 64) * 16 + t * 64 + j % 64)] = c;
                    U perm = (j % 4) + (j / 16 % 4) * 4 + (j / 4 % 4) * 16;
                    U code = (c & 7) | ((c >> 4 ^ (c & 8)) << 3) | ((c & 8) << 4);
                    mirror[(i * rows + j / 64 * 64) * 16 + t * 64 + perm] = code;
                    dot[(i * rows + j / 16 * 16) * 16 + (t / 4) * 64 + (j % 16) * 4 + t % 4] = c;
                }
            }
        packScales<16>(ts, mask, extra);
        Bytes raw(w.begin(), w.end());
        raw.insert(raw.end(), scale.begin(), scale.end());
        legacy = scale_tile::encode(raw);
        check(scale_tile::decode(legacy) == raw);

        // Verify the packed exception stream and inverse code permutations once at load.
        U pos = 0, m = 0;
        for (U i = 0; i < g; i++)
            for (U j = 0; j < rows; j++) {
                if (j % 16 == 0)
                    memcpy(&m, mask.data() + (i * rows + j) / 8, 2);
                U e = (m == 65535) ? extra.at(pos++) : 120 + ((m >> (j % 16)) & 1);
                check(e == scale[j * g + i] && e == ts[i * rows + j]);
                for (U t = 0; t < 16; t++) {
                    B c = w[(j * g + i) * 16 + t];
                    U perm = (j % 4) + (j / 16 % 4) * 4 + (j / 4 % 4) * 16;
                    U h = mirror[(i * rows + j / 64 * 64) * 16 + t * 64 + perm];
                    U a = (h & 7) | ((h >> 4) & 8), b = ((h >> 3) & 15) ^ (a & 8);
                    check((a | (b << 4)) == c);
                    check(
                        dot[(i * rows + j / 16 * 16) * 16 + (t / 4) * 64 + (j % 16) * 4 + t % 4] ==
                        c);
                    check(out64[((i * rows + j / 64 * 64) * 16 + t * 64 + j % 64)] == c);
                }
            }
        check(pos == extra.size());
        check(mask.size() == N / 8);
        for (U q = 0; q < N; q += 64) {
            // Stronger native control. Pack 64 raw scales after each KiB of codes.
            auto p = linear.data() + 17 * q;
            memcpy(p, dot.data() + 16 * q, 1024);
            memcpy(p + 1024, ts.data() + q, 64);
        }
    }
};

inline __m512i loadScale(const B *p) {
    return _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)p));
}
// 16 scale bytes or a 16-bit SIMD mask. All ones escapes to the next 16 literals.
// S=0 is a raw scale array, S=2 a mask stream, S=3 interleaved raw.
template <int S> inline __m512 power(const B *sc, U k, const B *&rare) {
    if constexpr (S == 0)
        return _mm512_castsi512_ps(_mm512_slli_epi32(loadScale(sc + k), 23));

    if constexpr (S == 2) {
        uint16_t a;
        memcpy(&a, sc + k / 8, 2);
        if (__builtin_expect(a == 65535, 0)) {
            auto p = rare;
            rare += 16;
            return _mm512_castsi512_ps(_mm512_slli_epi32(loadScale(p), 23));
        }
        return _mm512_mask_blend_ps(a, _mm512_set1_ps(0x1p-7f), _mm512_set1_ps(0x1p-6f));
    }
}
template <int S> inline const B *side(const Data &t) { return (S == 2 ? t.mask : t.ts).data(); }
// Mirror each pair into the same half-plane. Sign bit 7 negates the dot.
template <int S, bool pair = false> __attribute__((noinline)) void full(Data &d) {
    constexpr int T = 64;
    const B *w = pair ? d.mirror.data() : d.out64.data();
    const B *sc = side<S>(d), *rare = d.extra.data();
    const float *x = d.x.data();
    float *y = d.y.data();
    memset(y, 0, d.rows * 4);
    __m512 lut = _mm512_loadu_ps(value);
    for (U g = 0; g < d.g; g++, x += 32) {
        __m512 act[32];
        for (U t = 0; t < 32; t++)
            act[t] = _mm512_mul_ps(_mm512_set1_ps(x[t]), lut);
        Four p[16], q[16];
        if constexpr (pair) {
            for (U t = 0; t < 16; t++) {

                // indices use three low bits for magnitude, four upper bits for signed second
                auto flip = [&](U i) {
                    auto idx = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7);
                    return _mm512_castps_si512(_mm512_add_ps(
                        _mm512_permutexvar_ps(idx, act[t * 2]),
                        _mm512_mul_ps(_mm512_set1_ps(x[2 * t + 1]),
                                      _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(value[i * 2]),
                                                           _mm512_set1_ps(value[i * 2 + 1])))));
                };

                p[t] = transpose_bytes(flip(0), flip(1), flip(2), flip(3));
                q[t] = transpose_bytes(flip(4), flip(5), flip(6), flip(7));
            }
        }
        for (U j = 0; j < d.rows; j += T) {
            __m512 sum[T / 16] = {};
            for (U i = 0; i < 16; i++) {
                for (U z = 0; z < T; z += 64) {
                    const B *b = w + z * 16 + i * 64;
                    if constexpr (!pair) {
                        for (U a = 0; a < 4; a++) {
                            auto idx = load16(b + a * 16);
                            auto even = _mm512_permutexvar_ps(idx, act[2 * i]);
                            auto odd =
                                _mm512_permutexvar_ps(_mm512_srli_epi32(idx, 4), act[2 * i + 1]);
                            sum[z / 16 + a] =
                                _mm512_add_ps(sum[z / 16 + a], _mm512_add_ps(even, odd));
                        }
                    } else {
                        auto idx = _mm512_loadu_si512(b);
                        auto col = [&](U k) {
                            return _mm512_permutex2var_epi8(p[i].p[k], idx, q[i].p[k]);
                        };
                        auto a = col(0), b1 = col(1), c = col(2),
                             e = _mm512_xor_si512(col(3),
                                                  _mm512_and_si512(idx, _mm512_set1_epi8(-128)));
                        auto l = _mm512_unpacklo_epi8(a, b1), h = _mm512_unpackhi_epi8(a, b1),
                             u = _mm512_unpacklo_epi8(c, e), v = _mm512_unpackhi_epi8(c, e);
                        auto add = [&](U r, __m512i f) {
                            sum[z / 16 + r] =
                                _mm512_add_ps(sum[z / 16 + r], _mm512_castsi512_ps(f));
                        };
                        add(0, _mm512_unpacklo_epi16(l, u));
                        add(1, _mm512_unpackhi_epi16(l, u));
                        add(2, _mm512_unpacklo_epi16(h, v));
                        add(3, _mm512_unpackhi_epi16(h, v));
                    }
                }
            }
            w += T * 16;
            for (U a = 0; a < T / 16; a++) {
                auto k = power<S>(sc, g * d.rows + j + 16 * a, rare);
                auto dst = y + j + 16 * a;
                _mm512_storeu_ps(dst, _mm512_fmadd_ps(k, sum[a], _mm512_loadu_ps(dst)));
            }
        }
    }
}
// VNNI controls retain the original INT8 / INT16 activation quantization.
template <int S, int W> __attribute__((noinline)) void dot_path(Data &d) {
    const B *w = d.dot.data();
    const B *sc = side<S>(d), *rare = d.extra.data();
    const float *x = d.x.data();
    float *y = d.y.data();
    memset(y, 0, d.rows * 4);
    const __m512i table8 = _mm512_broadcast_i32x4(
        _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
    const __m512i table16 = _mm512_broadcast_i64x4(
        _mm256_setr_epi16(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    const __m512i mask = _mm512_set1_epi8(15);
    for (U g = 0; g < d.g; g++, x += 32) {
        float peak = 0;
        for (U q = 0; q < 32; q++)
            peak = std::max(peak, std::abs(x[q]));
        float step = std::max(peak / (W == 8 ? 127.f : 32767.f), std::numeric_limits<float>::min());
        __m512 factor = _mm512_set1_ps(step * .5f);
        __m512i v[4][4];
        int correct = 0;
        for (U q = 0; q < 4; q++) {
            if constexpr (W == 8) {
                for (U b = 0; b < 2; b++) {
                    int8_t a[4];
                    for (U l = 0; l < 4; l++) {
                        a[l] = (int8_t)std::nearbyintf(x[q * 8 + l * 2 + b] / step);
                        correct -= 12 * a[l];
                    }
                    int32_t word;
                    memcpy(&word, a, 4);
                    v[q][b] = _mm512_set1_epi32(word);
                }
            } else {
                for (U l = 0; l < 4; l++) {
                    int16_t p[2] = {(int16_t)std::nearbyintf(x[q * 8 + l] / step),
                                    (int16_t)std::nearbyintf(x[q * 8 + l + 4] / step)};
                    int32_t word;
                    memcpy(&word, p, 4);
                    v[q][l] = _mm512_set1_epi32(word);
                }
            }
        }
        constexpr U Wide = S == 3 ? 64 : 16;
        for (U tile = 0; tile < d.rows; tile += Wide) {
            if constexpr (S == 3)
                w = d.linear.data() + 17 * (g * d.rows + tile);
            for (U j = tile; j < tile + Wide; j += 16, w += 256) {
                __m512i sums[4] = {_mm512_set1_epi32(correct)};
                for (U q = 0; q < 4; q++) {
                    auto b = _mm512_loadu_si512(w + 64 * q);
                    if constexpr (W == 8) {
                        auto a = _mm512_shuffle_epi8(table8, _mm512_and_si512(b, mask));
                        auto c = _mm512_shuffle_epi8(
                            table8, _mm512_and_si512(_mm512_srli_epi16(b, 4), mask));
                        sums[0] = _mm512_dpbusd_epi32(sums[0], a, v[q][0]);
                        sums[1] = _mm512_dpbusd_epi32(sums[1], c, v[q][1]);
                    } else {
                        for (U l = 0; l < 4; l++)
                            sums[l] = _mm512_dpwssd_epi32(
                                sums[l],
                                _mm512_permutexvar_epi16(_mm512_srli_epi16(b, l * 4), table16),
                                v[q][l]);
                    }
                }
                auto sum = _mm512_add_epi32(_mm512_add_epi32(sums[0], sums[1]),
                                            _mm512_add_epi32(sums[2], sums[3]));
                auto a = _mm512_mul_ps(_mm512_cvtepi32_ps(sum), factor);
                __m512 k;
                if constexpr (S == 3)
                    k = power<0>(d.linear.data() + 17 * (g * d.rows + tile) + 1024, j - tile, rare);
                else
                    k = power<S>(sc, g * d.rows + j, rare);
                auto yy = _mm512_fmadd_ps(k, a, _mm512_loadu_ps(y + j));
                _mm512_storeu_ps(y + j, yy);
            }
        }
    }
}
inline __m512i bf_lut() {
    auto v = _mm512_loadu_ps(value);
    auto h = _mm512_srli_epi32(_mm512_castps_si512(v), 16);
    return _mm512_broadcast_i64x4(_mm512_cvtepi32_epi16(h));
}
template <int S, int W> __attribute__((noinline)) void bf(Data &d) {
    const B *w = d.dot.data();
    const B *sc = side<S>(d), *rare = d.extra.data();
    const float *x = d.x.data();
    float *y = d.y.data();
    memset(y, 0, d.rows * 4);
    const __m512i lut = bf_lut();
    for (U g = 0; g < d.g; g++, x += 32) {
        // Accumulate BF16 dot products in FP32.
        // The test input is already on an E4M3 grid with power-of-two scale.
        // All values are representable as BF16, so read their high halves.
        __m512bh v[4][4];
        for (U q = 0; q < 4; q++) {
            for (U l = 0; l < 4; l++) {
                int16_t p[2];
                memcpy(p, (const B *)(x + 8 * q + l) + 2, 2);
                memcpy(p + 1, (const B *)(x + 8 * q + l + 4) + 2, 2);
                int32_t word;
                memcpy(&word, p, 4);
                v[q][l] = (__m512bh)_mm512_set1_epi32(word);
            }
        }
        constexpr U Wide = S == 3 ? 64 : 16;
        for (U tile = 0; tile < d.rows; tile += Wide) {
            if constexpr (S == 3)
                w = d.linear.data() + 17 * (g * d.rows + tile);
            for (U j = tile; j < tile + Wide; j += 16, w += 256) {
                __m512 sums[W] = {};
                for (U q = 0; q < 4; q++) {
                    auto b = _mm512_loadu_si512(w + 64 * q);
                    for (U l = 0; l < 4; l++)
                        sums[l % W] = _mm512_dpbf16_ps(
                            sums[l % W],
                            (__m512bh)_mm512_permutexvar_epi16(_mm512_srli_epi16(b, l * 4), lut),
                            v[q][l]);
                }
                auto sum = _mm512_add_ps(sums[0], sums[1]);
                if constexpr (W == 4)
                    sum = _mm512_add_ps(sum, _mm512_add_ps(sums[2], sums[3]));
                __m512 k;
                if constexpr (S == 3)
                    k = power<0>(d.linear.data() + 17 * (g * d.rows + tile) + 1024, j - tile, rare);
                else
                    k = power<S>(sc, g * d.rows + j, rare);
                auto yy = _mm512_fmadd_ps(k, sum, _mm512_loadu_ps(y + j));
                _mm512_storeu_ps(y + j, yy);
            }
        }
    }
}
float bf16_round(float f) {
    U u;
    memcpy(&u, &f, 4);
    u = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000U;
    memcpy(&f, &u, 4);
    return f;
}
// Simulate per-128 E4M3 round-to-nearest-even, maximum 448.
// Outputs are stored widened. This is separate from the weight benchmark.
void quantize(F &x) {
    for (U i = 0; i < x.size(); i += 128) {
        float peak = 1e-4f;
        for (U t = 0; t < 128; t++) {
            x[i + t] = bf16_round(x[i + t]);
            peak = std::max(peak, std::abs(x[i + t]));
        }
        float scale = std::exp2f(std::ceil(std::log2f(peak / 448.0f)));
        for (U t = 0; t < 128; t++) {
            float value = std::clamp(x[i + t] / scale, -448.f, 448.f);
            float unit =
                std::ldexp(1.0f, std::max(-9, std::ilogb(std::max(std::abs(value), 0x1p-9f)) - 3));
            x[i + t] = scale * std::nearbyintf(value / unit) * unit;
        }
    }
}
void repository(Data &d, int mode) {
    project(mode, mode == 1 ? d.out64.data() : d.dot.data(), d.ts.data(), d.x.data(), d.y.data(),
            d.rows, d.g);
}
using Fn = void (*)(Data &);
struct Method {
    const char *name;
    int ref;
    Fn fn;
};
using Methods = std::vector<Method>;
void previous(Data &d) {
    Kernel k(d.x.data(), d.g);
    alignas(64) B tmp[2880];
    for (U i = 0; i < 128; i++) {
        auto w = scale_tile::tile<false>(d.legacy, i, nullptr, tmp);
        k.apply(w, tmp, 2880 / d.g, d.y.data() + i * (2880 / d.g));
    }
}
const Methods single = {
    {"row", 0,
     [](Data &d) {
         Kernel(d.x.data(), d.g).apply(d.w.data(), d.scale.data(), d.rows, d.y.data());
     }},
    {"row8", 0,
     [](Data &d) {
         Native8(d.x.data(), d.g).apply(d.w.data(), d.scale.data(), d.rows, d.y.data());
     }},
    {"lookup", 2, [](Data &d) { repository(d, 1); }},
    {"lookup_raw", 2, full<0>},
    {"lookup_mask", 2, full<2>},
    {"mirror_raw", 2, full<0, true>},
    {"mirror_mask", 2, full<2, true>},
    {"repo_vnni8", 7, [](Data &d) { repository(d, 3); }},
    {"repo_vnni16", 8, [](Data &d) { repository(d, 4); }},
    {"vnni8_raw", 7, dot_path<0, 8>},
    {"vnni8_mask", 7, dot_path<2, 8>},
    {"vnni16_raw", 8, dot_path<0, 16>},
    {"vnni16_mask", 8, dot_path<2, 16>},
    {"vnni8_inline", 7, dot_path<3, 8>},
    {"vnni16_inline", 8, dot_path<3, 16>},
    {"previous", 0, previous}};
const Methods mixed = {{"lookup", 0, [](Data &d) { repository(d, 1); }},
                       {"bf_raw", 1, bf<0, 2>},
                       {"bf_mask", 1, bf<2, 2>},
                       {"bf4_raw", 3, bf<0, 4>},
                       {"bf4_mask", 3, bf<2, 4>},
                       {"bf_inline", 1, bf<3, 2>},
                       {"bf4_inline", 3, bf<3, 4>}};
using Set = std::vector<Data>;
void six(Set &a, const std::vector<U> &order, Fn fn) {
    // Each expert uses one simulated input, a shared gate/up activation and unit route weight.
    for (U e : order) {
        auto &gate = a[e * 3], &down = a[e * 3 + 1], &up = a[e * 3 + 2];
        quantize(gate.x);
        up.x = gate.x;
        fn(gate);
        fn(up);
        for (U j = 0; j < gate.rows; j++) {
            float r = std::min(bf16_round(gate.y[j]), 10.f);
            float u = std::clamp(bf16_round(up.y[j]), -10.f, 10.f);
            down.x[j] = r / (1 + std::exp(-r)) * u;
        }
        quantize(down.x);
        fn(down);
    }
}
using Answers = std::vector<F>;
void suite(Set &a, std::mt19937 &rng, const char *tag, const Methods &methods, int reps, bool chain,
           bool fp8) {
    std::normal_distribution<float> gaussian;
    std::vector<U> idx(methods.size()), order(chain ? 6 : 18);
    std::iota(idx.begin(), idx.end(), 0);
    std::iota(order.begin(), order.end(), 0);
    std::vector<Answers> results(methods.size(), Answers(a.size()));
    std::vector<F> start(6, F(5120));
    std::vector<double> time(methods.size());
    for (int it = -2; it < reps; it++) {
        std::shuffle(order.begin(), order.end(), rng);
        // Reverse the method order on the next sweep.
        if ((it & 1) == 0)
            std::shuffle(idx.begin(), idx.end(), rng);
        else
            std::reverse(idx.begin(), idx.end());
        bool outlier = ((it + 2) % 4) == 1 || ((it + 2) % 4) == 2;
        for (U j = 0; j < a.size(); j++) {
            Data &d = a[j];
            for (auto &v : d.x)
                v = gaussian(rng);
            if (outlier)
                for (U i = 0; i < d.x.size(); i += 251)
                    d.x[i] *= 32;
            if (fp8 && !chain)
                quantize(d.x);
            if (chain && j % 3 == 0)
                start[j / 3] = d.x;
        }
        for (U m : idx) {
            auto &k = methods[m];
            if (chain)
                for (U t = 0; t < 6; t++)
                    a[3 * t].x = start[t];
            auto t = Clock::now();
            if (chain)
                six(a, order, k.fn);
            else
                for (U j : order)
                    k.fn(a[j]);
            time[m] = ms(t);
            for (U j = 0; j < a.size(); j++)
                results[m][j] = a[j].y;
        }
        for (U m = 0; m < methods.size(); m++) {
            auto &k = methods[m];
            double err = 0, norm = 0;
            U diff = 0, n = 0;
            for (U j = 0; j < a.size(); j++) {
                auto &v = results[m][j];
                if (memcmp(v.data(), results[k.ref][j].data(), v.size() * 4)) {
                    fprintf(stderr, "mismatch %s %d reference %s\n", k.name, j,
                            methods[k.ref].name);
                    std::abort();
                }
                if (chain && j % 3 != 1)
                    continue;
                auto &base = results[fp8 ? 0 : 2][j];
                for (U t = 0; t < v.size(); t++) {
                    check(std::isfinite(v[t]));
                    n++;
                    diff += int(memcmp(&v[t], &base[t], 4) != 0);
                    double e = double(v[t]) - base[t];
                    err += e * e;
                    norm += double(base[t]) * base[t];
                }
            }
            if (it >= 0)
                printf("%s,%d,%s,%s,%.8f,%d,%d,%.15g,%.15g\n", tag, it,
                       outlier ? "outliers" : "normal", k.name, time[m], n, diff, err, norm);
        }
        fflush(stdout);
    }
}
#ifdef FUSED_DIFFERENCE
#include "difference_simd.h"
#endif

int main(int argc, char **argv) {
    if (argc != 4)
        return 1;
    Set a(18);
    auto file = fopen(argv[1], "rb");
    check(file);
    std::mt19937 rng(std::stoul(argv[3]));
    size_t raw = 0, packed = 0, old = 0;
    for (U i = 0; i < a.size(); i++) {
        auto &d = a[i];
        check(fread(&d.rows, 4, 1, file) == 1 && d.rows == ((i % 3) == 1 ? 5120u : 2304u));
        check(fread(d.w.data(), 1, 16 * N, file) == 16 * N);
        check(fread(d.scale.data(), 1, N, file) == N);
        d.pack();
        old += d.legacy.size();
        raw += 17 * N;
        packed += 16 * N + d.mask.size() + d.extra.size();
    }
    check(fgetc(file) == EOF);
    fclose(file);
    fprintf(stderr, "Previous scale-only %zu bytes\n", old);
    fprintf(stderr, "Validated 18 matrices, %zu native bytes, %zu packed bytes\n", raw, packed);
#ifdef FUSED_CONFIRM
    puts("job,sweep,input,method,ms,outputs,differing_vs_inline,squared_error,energy");
#else
    puts("job,sweep,input,method,ms,outputs,differing_vs_lookup,squared_error,energy");
#endif
    int reps = std::stoi(argv[2]);
    check(reps > 0);
#ifdef FUSED_DIFFERENCE
    difference_suite(a, rng, reps);
#elif defined(FUSED_CONFIRM)
    // Fresh seeds. Compare only the two preselected layouts, with no intervening kernels.
    const Methods selected = {{"bf4_inline", 0, bf<3, 4>}, {"bf4_mask", 0, bf<2, 4>}};
    suite(a, rng, "confirm", selected, reps, true, true);
#else
    suite(a, rng, "projection", single, reps, false, false);
    suite(a, rng, "fp8", mixed, reps, false, true);
    suite(a, rng, "experts", mixed, reps, true, true);
#endif
}
