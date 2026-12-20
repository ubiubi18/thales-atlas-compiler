// Standalone AArch64 experiment. Include the repository's unmodified TAB1 codec
// up to its CLI so the writer, scalar reference and table parser stay identical.
#include "tab1.hpp"
#include <arm_acle.h>
#include <arm_neon.h>
#include <array>
#include <cstring>
#include <exception>
#include <thread>

#if !defined(__ARM_FEATURE_CRC32) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "This benchmark requires little-endian ARM64 with CRC32."
#endif

namespace {
U checksum(const B *src, size_t n) {
    U c = ~0u;
    while (n >= 8) {
        uint64_t word64;
        std::memcpy(&word64, src, 8);
        c = __crc32d(c, word64);
        src += 8;
        n -= 8;
    }
    while (n--)
        c = __crc32b(c, *src++);
    return ~c;
}

void check_header(const Bytes &src, U n) {
    const size_t size = src.size();
    require(n && n <= max_blocks && size >= overhead && size <= 17 * n + overhead);
    require(word(src, 0) == magic && src[4] <= 3 && word(src, 5) == n);
    require(src[4] == 3 ? size == 17 * n + overhead : size >= overhead + 4);
    require(checksum(src.data(), size - 4) == word(src, size - 4));
}

void check_result(const Bytes &src, const B *out, U n) {
    require(checksum(out, 17 * n) == word(src, src.size() - 8));
}

// For the checksum-only control retain restore(), its temporary symbols,
// the allocation of the result, the scalar packing loop and both checks.
Bytes scalar_crc(const Bytes &src, U n) {
    check_header(src, n);
    Bytes raw(n * 17);
    if (src[4] == 3) {
        std::copy(src.begin() + 9, src.end() - 8, raw.begin());
    } else {
        Bytes codes(32 * n);
        restore(src, codes.data(), raw.data() + 16 * n, n);
        for (U i = 0; i < 16 * n; ++i)
            raw[i] = codes[2 * i] | (codes[2 * i + 1] << 4);
    }
    check_result(src, raw.data(), n);
    return raw;
}

// One lookup for symbol, cumulative frequency and frequency. The disjoint
// fields occupy 3, 14 and 15 bits. Only magnitude tables use this layout.
#ifdef AZ_SMALL_LOOKUP
constexpr U drop = 5;
constexpr U stride = 8 + (Q >> drop);
#else
constexpr U stride = Q;
#endif

struct Lookup {
    Model model;
    std::vector<U> entry;
    U limit[33][33];

    explicit Lookup(Reader &r, U n) : model(r.number(1)), entry(stride * model.labels.n) {
        require(r.number(4) == n);
        model.tables([&](Table &t) { t.read(r); });
        for (U i = 0; i < model.labels.n; ++i) {
            const Table &t = model.mags[i];
#ifdef AZ_SMALL_LOOKUP
            // Eight exact entries followed by one candidate per coarse slot.
            U *table = entry.data() + stride * i;
            for (U m = 0; m < t.n; ++m)
                table[m] = (t.freq[m] << 17) | (t.base[m] << 3) | m;
            U m = 0;
            for (U slot = 0; slot < Q; slot += (1u << drop)) {
                while (slot >= t.base[m] + t.freq[m])
                    ++m;
                table[8 + (slot >> drop)] = table[m];
            }
#else
            for (U m = 0; m < t.n; ++m)
                std::fill_n(entry.data() + stride * i + t.base[m], t.freq[m],
                            (t.freq[m] << 17) | (t.base[m] << 3) | m);
#endif
        }
        for (U rem = 1; rem <= 32; ++rem)
            for (U k = 0; k <= rem; ++k)
                limit[rem][k] = threshold(k, rem);
    }
};

struct State {
    U pos, x;
    bool operator==(State other) const { return pos == other.pos && x == other.x; }
};

// Each segment must arrive at the exact cursor AND state of its successor.
struct Stream {
    const B *data;
    U pos, x, floor;
    Stream(const Bytes &src, State start, State end)
        : data(src.data()), pos(start.pos), x(start.x), floor(end.pos) {}

    U slot() const { return x & (Q - 1); }
    inline __attribute__((always_inline)) void advance(U base, U f) {
        x = f * (x >> SHIFT) + slot() - base;
#ifdef AZ_REFILL_LOOP
        while (x < L) {
            require(pos > floor);
            x = (x << 8) | data[--pos];
        }
#else
        // A 14-bit frequency needs at most two refill bytes. Even when
        // no bytes remain, the speculative reads stay inside the packet.
        const U count = U(x < L) + U(x < (L >> 8));
        uint16_t pair;
        std::memcpy(&pair, data + pos - 2, 2);
        require(pos >= floor + count);
        pos -= count;
        x = (x << (count * 8)) | (U(pair) >> (16 - count * 8));
#endif
    }
    U symbol(const Table &t) {
        U v = 0;
        while (v + 1 < t.n && slot() >= t.base[v + 1])
            ++v;
        advance(t.base[v], t.freq[v]);
        return v;
    }
    inline __attribute__((always_inline)) U mag(const U *table) {
#ifdef AZ_SMALL_LOOKUP
        U e = table[8 + (slot() >> drop)];
        // Advance only for bins that straddle a symbol boundary.
        while (slot() >= ((e >> 3) & (Q - 1)) + (e >> 17))
            e = table[(e & 7) + 1];
#else
        const U e = table[slot()];
#endif
        advance((e >> 3) & (Q - 1), e >> 17);
        return e & 7;
    }
    template <bool interleave>
    inline __attribute__((always_inline)) U sign() {
        const U bit = (x >> 13) & 1;
        x = ((x >> 14) << 13) | (x & 8191);
        // A conditional refill works well in the serial path. In the
        // four-stream loop keep the other streams running on either outcome.
        if constexpr (interleave) {
            const U refill = x < L;
            const U b = data[pos - 1];
            require(pos >= floor + refill);
            pos -= refill;
            x = (x << (refill * 8)) | (b >> (8 - refill * 8));
        } else if (x < L) {
            require(pos > floor);
            x = (x << 8) | data[--pos];
        }
        return bit << 3;
    }
};

void pack_block(const B *codes, B *out, U mode, U t, B scale) {
    const uint8x16x2_t c = vld2q_u8(codes);
    const U a = scale >= 119 && scale <= 122 ? scale - 119 : 4;
    if (mode) {
        // Magnitudes 1 and 3, either sign, have exactly these two bits.
        auto special = [](uint8x16_t v) {
            return vceqq_u8(vandq_u8(v, vdupq_n_u8(5)), vdupq_n_u8(1));
        };
        const U reduced = vmaxvq_u8(vorrq_u8(special(c.val[0]), special(c.val[1]))) == 0;
        require(t == 2 * a + reduced);
    } else {
        require(t == a);
    }
    vst1q_u8(out, vorrq_u8(c.val[0], vshlq_n_u8(c.val[1], 4)));
}

// Interleave independent streams on the same core to hide lookup latency.
// Their class, magnitude histogram and count can differ in every lane.
struct Block {
    const U *table;
    U t, cut, k;
    B codes[32], scale;

    void start(Stream &s, const Lookup &lookup) {
        const auto &m = lookup.model;
        t = s.symbol(m.labels);
        const U a = m.mode ? t / 2 : t;
        if (a == 4) {
            scale = B(s.slot() >> 6);
            s.advance(U(scale) << 6, 64);
        } else {
            scale = B(119 + a);
        }
        cut = m.split(t);
        table = lookup.entry.data() + t * stride;
        k = cut == 8 ? 0 : s.symbol(m.counts[t - 3]);
    }

    template <bool interleave = true>
    inline __attribute__((always_inline)) void step(Stream &s, const Lookup &lookup, U j) {
        // k <= 32 - j. At equality the high branch is certain.
        bool high = false;
        if (k) {
            const U f = lookup.limit[32 - j][k];
            high = s.slot() < f;
            if (high) {
                s.advance(0, f);
                --k;
            } else {
                s.advance(f, Q - f);
            }
        }
        const U m = high ? (cut == 6 ? 6 + s.symbol(lookup.model.high) : 7) : s.mag(table);
        codes[j] = B(m | s.sign<interleave>());
    }

    void finish(B *out, B *dst, U mode) const {
        require(k == 0);
        pack_block(codes, out, mode, t, scale);
        *dst = scale;
    }
};

__attribute__((noinline)) void block(Stream &s, const Lookup &lookup, B *out, B *scale) {
    Block b;
    b.start(s, lookup);
    for (U j = 0; j < 32; ++j)
        b.step<false>(s, lookup, j);
    b.finish(out, scale, lookup.model.mode);
}

// AZI2 stores seven block-boundary checkpoints, each (cursor, state),
// between a magic/packet CRC pair and the checksum of the index itself.
constexpr U segments = 8;
constexpr U index_magic = 0x32495a41; // AZI2
constexpr U index_size = 12 + 8 * (segments - 1);
enum Method { Reference, HardwareCRC, Single, Indexed, BuildIndex, Interleaved, FourByTwo };
using States = std::array<State, segments + 1>;

void fast(const Bytes &src, B *out, U n, int method, B *index) {
    check_header(src, n);
    if (method >= Indexed)
        require(n >= segments && src[4] != 3);
    if (src[4] == 3) {
        std::memcpy(out, src.data() + 9, n * 17);
        check_result(src, out, n);
        return;
    }
    Reader r(src);
    const Lookup lookup(r, n);
    States states;
    states[0] = {U(r.pos), r.x};
    states[segments] = {U(r.head), L};
    auto at = [n](U part) { return n * part / segments; };

    if (method == Single || method == BuildIndex) {
        Stream s(src, states[0], states[segments]);
        U next = 1;
        for (U i = 0; i < n; ++i) {
            block(s, lookup, out + 16 * i, out + 16 * n + i);
            if (method == BuildIndex && next < segments && i + 1 == at(next))
                states[next++] = {s.pos, s.x};
        }
        require(State{s.pos, s.x} == states[segments]);
        if (method == BuildIndex) {
            Writer w;
            w.number(index_magic, 4);
            w.number(word(src, src.size() - 4), 4);
            for (U i = 1; i < segments; ++i) {
                w.number(states[i].pos, 4);
                w.number(states[i].x, 4);
            }
            w.number(checksum(w.buf.data(), w.buf.size()), 4);
            std::memcpy(index, w.buf.data(), index_size);
        }
    } else {
        const Bytes idx(index, index + index_size);
        require(word(idx, 0) == index_magic && word(idx, 4) == word(src, src.size() - 4));
        require(checksum(index, index_size - 4) == word(idx, index_size - 4));
        for (U i = 1; i < segments; ++i) {
            const State p{word(idx, i * 8), word(idx, i * 8 + 4)};
            require(p.pos >= states[segments].pos && p.pos <= states[i - 1].pos);
            require(p.x >= L && p.x < (L << 8));
            states[i] = p;
        }
        auto run = [&](U first) {
            auto lane = [&](U a) { return Stream(src, states[a], states[a + 1]); };
            if (method == Indexed) {
                for (U a = first; a < first + 4; ++a) {
                    auto s = lane(a);
                    for (U i = at(a); i < at(a + 1); ++i)
                        block(s, lookup, out + 16 * i, out + 16 * n + i);
                    require(State{s.pos, s.x} == states[a + 1]);
                }
                return;
            }
            Stream s[4] = {lane(first), lane(first + 1), lane(first + 2), lane(first + 3)};
            Block b[4];
            const U len = n / segments;
            for (U i = 0; i < len; ++i) {
                for (U l = 0; l < 4; ++l)
                    b[l].start(s[l], lookup);
                for (U j = 0; j < 32; ++j) {
                    b[0].step(s[0], lookup, j);
                    b[1].step(s[1], lookup, j);
                    b[2].step(s[2], lookup, j);
                    b[3].step(s[3], lookup, j);
                }
                for (U l = 0; l < 4; ++l) {
                    const U a = at(first + l) + i;
                    b[l].finish(out + 16 * a, out + 16 * n + a, lookup.model.mode);
                }
            }
            for (U l = 0; l < 4; ++l) {
                const U a = first + l, i = at(a) + len;
                if (i < at(a + 1))
                    block(s[l], lookup, out + 16 * i, out + 16 * n + i);
                require(State{s[l].pos, s[l].x} == states[a + 1]);
            }
        };
        if (method == Interleaved) {
            run(0);
            run(4);
        } else {
            std::exception_ptr error;
            std::thread second([&] {
                try { run(4); }
                catch (...) { error = std::current_exception(); }
            });
            try { run(0); }
            catch (...) { second.join(); throw; }
            second.join();
            if (error)
                std::rethrow_exception(error);
        }
    }
    check_result(src, out, n);
}
} // namespace

// Called with trusted in-process buffers only. Discard both outputs on error.
extern "C" int load_tab1(const B *src, size_t size, B *out, size_t bytes,
                         int method, B *index, size_t len) noexcept {
    try {
        require(src && out && size >= overhead && size <= max_raw + overhead);
        require(bytes && bytes <= max_raw && bytes % 17 == 0);
        require(method >= Reference && method <= FourByTwo);
        require(method >= Indexed ? index && len == index_size : !index && !len);
        const Bytes packet(src, src + size);
        const U n = bytes / 17;
        if (method == Reference || method == HardwareCRC) {
            auto result = method == Reference ? unpack(packet) : scalar_crc(packet, n);
            require(result.size() == bytes);
            std::memcpy(out, result.data(), bytes);
        } else {
            fast(packet, out, n, method, index);
        }
        return 0;
    } catch (...) {
        return 1;
    }
}
