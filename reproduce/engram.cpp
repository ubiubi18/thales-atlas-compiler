// Independent byte-rANS rows. Input pages come only from the benchmark encoder.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>

namespace {
using byte = uint8_t;
constexpr unsigned bits = 14, slots = 1 << bits, lower = 1 << 23;
constexpr unsigned width = 264, per_page = 19, page_size = 4096, spill = 0x8000;

struct Model {
    uint16_t begin[256], freq[256];
    byte symbol[slots];
};

Model tables[6];  // Scale bytes, then five FP8 distributions indexed by scale.

const Model &weights(int scale) {
    return tables[1 + std::clamp(scale - 118, 0, 4)];
}

struct Decoder {
    const byte *p, *end;
    uint32_t state;

    void start(const byte *pages, uint32_t id) {
        const byte *page = pages + uint64_t(id / per_page) * page_size;
        unsigned slot = id % per_page;
        uint16_t from = 2 * per_page, to;
        if (slot) std::memcpy(&from, page + 2 * (slot - 1), 2);
        std::memcpy(&to, page + 2 * slot, 2);
        if (to & spill) {
            uint64_t offset;
            std::memcpy(&offset, page + page_size - 8, 8);
            page = pages + offset;
            from = (from & spill) ? from - spill : 0;
            to -= spill;
        }
        assert(from + 4 <= to);
        std::memcpy(&state, page + from, 4);
        p = page + from + 4;
        end = page + to;
    }

    byte get(const Model &m) {
        unsigned slot = state & (slots - 1);
        byte value = m.symbol[slot];
        state = m.freq[value] * (state >> bits) + slot - m.begin[value];
        while (state < lower) {
            assert(p < end);
            state = (state << 8) | *p++;
        }
        return value;
    }
};

// Interleave independent states while keeping the on-disk representation identical.
template<unsigned N>
void decode(const byte *pages, const uint32_t *ids, byte *out) {
    Decoder rows[N];
    for (unsigned i = 0; i < N; ++i) rows[i].start(pages, ids[i]);
    for (unsigned block = 0; block < 8; ++block) {
        const Model *model[N];
        for (unsigned i = 0; i < N; ++i) {
            byte scale = rows[i].get(tables[0]);
            out[i * width + block] = scale;
            model[i] = &weights(scale);
        }
        for (unsigned j = 0; j < 32; ++j)
            for (unsigned i = 0; i < N; ++i)
                out[i * width + 8 + 32 * block + j] = rows[i].get(*model[i]);
    }
    for (auto &row : rows) assert(row.state == lower && row.p == row.end);
}
}  // namespace

extern "C" void init(const uint16_t *f) {
    for (auto &m : tables) {
        unsigned start = 0;
        for (int i = 0; i < 256; ++i) {
            assert(*f && start + *f <= slots);
            m.begin[i] = start;
            m.freq[i] = *f;
            std::fill_n(m.symbol + start, *f, i);
            start += *f++;
        }
        assert(start == slots);
    }
}

extern "C" void encode(const byte *raw, uint32_t n, byte *buffer, uint32_t *offsets) {
    byte *ptr = buffer;
    *offsets++ = 0;
    for (uint32_t r = 0; r < n; ++r, raw += width) {
        uint32_t state = lower;
        byte temp[2 * width], *end = temp + sizeof(temp), *pos = end;
        auto put = [&](byte value, const Model &m) {
            uint32_t f = m.freq[value];
            while (state >= ((lower >> bits) << 8) * f) {
                assert(pos != temp);
                *--pos = byte(state);
                state >>= 8;
            }
            state = ((state / f) << bits) + state % f + m.begin[value];
        };
        // rANS reverses symbol order. Each scale is read before its 32 weights.
        for (int block = 7; block >= 0; --block) {
            const auto &m = weights(raw[block]);
            for (int j = 31; j >= 0; --j) put(raw[8 + 32 * block + j], m);
            put(raw[block], tables[0]);
        }
        std::memcpy(ptr, &state, 4);
        ptr += 4;
        std::memcpy(ptr, pos, end - pos);
        ptr += end - pos;
        *offsets++ = ptr - buffer;
    }
}

extern "C" void gather(unsigned lanes, const byte *data, const uint32_t *ids, uint32_t n, byte *out) {
    if (lanes == 0) {
        for (uint32_t i = 0; i < n; ++i, out += width)
            std::memcpy(out, data + uint64_t(ids[i]) * width, width);
        return;
    }
    if (lanes == 4) {
        for (; n >= 4; n -= 4, ids += 4, out += 4 * width) decode<4>(data, ids, out);
    }
    for (; n; --n, ++ids, out += width) decode<1>(data, ids, out);
}
