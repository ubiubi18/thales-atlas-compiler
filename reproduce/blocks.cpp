// Lossless MXFP4 packets for one expert matrix or a contiguous slice.
// Raw layout: 16 packed bytes per block (low nibble first), then one scale per block.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using B = uint8_t;
using U = uint32_t;
using Bytes = std::vector<B>;
constexpr U SHIFT = 14, Q = 1u << SHIFT, L = 1u << 23;

constexpr U max_blocks = 368640, max_raw = 17 * max_blocks, overhead = 17;
constexpr U magic = 0x31424154; // TAB1, little endian

void require(bool ok) {
    if (!ok)
        throw std::runtime_error("invalid FP4 packet or input");
}

struct Writer {
    Bytes buf;
    U x = L;
    void put(U base, U f) {
        require(f && base + f <= Q);
        while (x >= ((L >> SHIFT) << 8) * f) {
            buf.push_back(B(x));
            x >>= 8;
        }
        x = ((x / f) << SHIFT) + x % f + base;
    }
    void literal(U v, U bits) {
        U f = Q >> bits;
        put(v * f, f);
    }
    void number(U a, int n) {
        while (n--) {
            buf.push_back(B(a));
            a >>= 8;
        }
    }
};
struct Reader {
    const Bytes &buf;
    size_t pos, head = 0;
    U x;
    U number(int n) {
        U v = 0;
        for (int i = 0; i < n; ++i) {
            require(head < pos);
            v |= U(buf[head++]) << (8 * i);
        }
        return v;
    }
    explicit Reader(const Bytes &src) : buf(src), pos(src.size() - 12), head(4), x(0) {
        for (int i = 3; i >= 0; --i)
            x = (x << 8) | buf[pos + i];
        require(x >= L && x < (L << 8));
    }
    U slot() const { return x & (Q - 1); }
    void get(U base, U f) {
        require(base <= slot() && slot() < base + f);
        x = f * (x >> SHIFT) + slot() - base;
        while (x < L) {
            require(pos > head);
            x = (x << 8) | buf[--pos];
        }
    }
    U literal(U bits) {
        U f = Q >> bits, v = slot() / f;
        get(v * f, f);
        return v;
    }
};
struct Table {
    U n;
    U hist[33] = {}, freq[33] = {}, base[33] = {};
    explicit Table(U size = 8) : n(size) {}
    void fit(Writer &w) {
        U sum = 0, best = 0, used = 0;
        for (U i = 0; i < n; ++i) {
            sum += hist[i];
            if (hist[i] > hist[best])
                best = i;
        }
        for (U i = 0; i < n; ++i) {
            freq[i] = 1 + U(uint64_t(Q - n) * hist[i] / std::max(1u, sum));
            used += freq[i];
        }
        if (!sum) {
            for (U i = 0; i < n; ++i)
                freq[i] = Q / n;
            used = (Q / n) * n;
        }
        freq[best] += Q - used;
        for (U i = 0; i < n; ++i) {
            if (i)
                base[i] = base[i - 1] + freq[i - 1];
            if (i + 1 < n)
                w.number(freq[i], 2);
        }
    }
    void read(Reader &r) {
        for (U i = 0; i < n; ++i) {
            if (i)
                base[i] = base[i - 1] + freq[i - 1];
            freq[i] = (i + 1 == n) ? Q - base[i] : r.number(2);
            require(freq[i] && base[i] + freq[i] <= Q);
        }
    }
    void put(Writer &w, U v) const { w.put(base[v], freq[v]); }
    U get(Reader &r) const {
        U v = 0;
        while (v + 1 < n && r.slot() >= base[v + 1])
            ++v;
        r.get(base[v], freq[v]);
        return v;
    }
};
// Each label combines one of four common scales (or a literal) and a palette flag.
// Mode 0 is the scale-only control. Mode 1 splits palettes. Mode 2 adds counts.
U label(const B *b, B s, U mode) {
    U a = (s >= 119 && s <= 122) ? s - 119 : 4;
    if (!mode)
        return a;
    U reduced = 1;
    for (int j = 0; j < 32; ++j)
        if ((b[j] & 7) == 1 || (b[j] & 7) == 3)
            reduced = 0;
    return a * 2 + reduced;
}
struct Model {
    U mode;
    Table labels, mags[10], counts[2], high{2};
    explicit Model(U k) : mode(k), labels(k ? 10 : 5) {
        if (k == 2) {
            mags[3].n = 7;
            mags[4].n = 6;
            for (auto &c : counts)
                c.n = 33;
        }
    }
    // Label 3: scale 120 with no 0.5 or 1.5 magnitudes. Count magnitude index 7.
    // Label 4: scale 121 with the full alphabet. Count indices 6 and 7 together.
    U split(U t) const { return mode == 2 ? (t == 3 ? 7 : t == 4 ? 6 : 8) : 8; }
    template <class F> void tables(F f) {
        f(labels);
        for (U i = 0; i < labels.n; ++i)
            f(mags[i]);
        if (mode == 2) {
            for (auto &c : counts)
                f(c);
            f(high);
        }
    }
    void train(const B *codes, const B *scales, U n) {
        for (U i = 0; i < n; i++) {
            const B *b = codes + 32 * i;
            U t = label(b, scales[i], mode), cut = split(t), k = 0;
            ++labels.hist[t];
            for (int j = 0; j < 32; ++j) {
                U m = b[j] & 7;
                if (m < cut)
                    ++mags[t].hist[m];
                else {
                    ++k;
                    if (cut == 6)
                        ++high.hist[m - 6];
                }
            }
            if (cut < 8)
                ++counts[t - 3].hist[k];
        }
    }
};
// Conditional on the count, assign nearly equal probability to each subset of positions.
U threshold(U left, U remaining) { return (left * Q + remaining / 2) / remaining; }
Bytes encode(const B *codes, const B *scales, U n, const Model &m) {
    Writer w;
    w.number(magic, 4);
    w.number(m.mode, 1);
    w.number(n, 4);
    Model fitted = m;
    fitted.tables([&](Table &t) { t.fit(w); });
    for (U i = n; i-- > 0;) {
        const B *b = codes + 32 * i;
        U t = label(b, scales[i], m.mode), cut = m.split(t), k = 0;
        for (int j = 31; j >= 0; --j) {
            w.literal(b[j] >> 3, 1); // Preserve both signed zeros.
            U v = b[j] & 7;
            bool high = v >= cut;
            if (!high)
                fitted.mags[t].put(w, v);
            else {
                ++k;
                if (cut == 6)
                    fitted.high.put(w, v - 6);
            }
            if (cut < 8) {
                U f = threshold(k, 32 - j);
                if (high)
                    w.put(0, f);
                else
                    w.put(f, Q - f);
            }
        }
        if (cut < 8)
            fitted.counts[t - 3].put(w, k);
        if ((m.mode ? t / 2 : t) == 4)
            w.literal(scales[i], 8);
        fitted.labels.put(w, t);
    }
    w.number(w.x, 4);
    return std::move(w.buf);
}
void restore(const Bytes &packet, B *codes, B *scales, U n) {
    Reader r(packet);
    U mode = r.number(1), len = r.number(4);
    require(len == n && mode <= 2);
    Model m(mode);
    m.tables([&](Table &t) { t.read(r); });
    for (U i = 0; i < n; ++i) {
        U t = m.labels.get(r), a = mode ? t / 2 : t, cut = m.split(t);
        scales[i] = B(a == 4 ? r.literal(8) : a + 119);
        U k = cut == 8 ? 0 : m.counts[t - 3].get(r);
        for (int j = 0; j < 32; ++j) {
            bool h = false;
            if (cut < 8) {
                require(k <= U(32 - j));
                U f = threshold(k, 32 - j);
                h = r.slot() < f;
                if (h) {
                    r.get(0, f);
                    --k;
                } else
                    r.get(f, Q - f);
            }
            U v = h ? (cut == 6 ? 6 + m.high.get(r) : 7) : m.mags[t].get(r);
            codes[32 * i + j] = B(v + (r.literal(1) << 3));
        }
        require(k == 0 && label(codes + 32 * i, scales[i], mode) == t);
    }
    require(r.pos == r.head && r.x == L);
}
U crc32(const Bytes &data, size_t length) {
    U crc = ~0u;
    for (size_t i = 0; i < length; ++i) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320u : 0);
    }
    return ~crc;
}

U word(const Bytes &data, size_t pos) {
    U a = 0;
    for (int i = 0; i < 4; i++)
        a |= U(data[pos + i]) << (8 * i);
    return a;
}

Bytes read_input(std::istream &in, size_t limit) {
    Bytes bytes;
    char chunk[65536];
    do {
        in.read(chunk, sizeof(chunk));
        require(bytes.size() + in.gcount() <= limit);
        bytes.insert(bytes.end(), chunk, chunk + in.gcount());
    } while (in);
    require(!in.bad() && in.eof() && !bytes.empty());
    return bytes;
}

Bytes symbols(const Bytes &raw) {
    require(!raw.empty() && raw.size() % 17 == 0 && raw.size() <= max_raw);
    Bytes v(32 * (raw.size() / 17));
    for (size_t i = 0; i < v.size() / 2; ++i) {
        v[2 * i] = raw[i] & 15;
        v[2 * i + 1] = raw[i] >> 4;
    }
    return v;
}

Bytes pack(const Bytes &raw, U mode, const char *calibration) {
    U n = raw.size() / 17;
    auto codes = symbols(raw);
    Model m(mode);
    if (calibration) {
        std::ifstream input(calibration, std::ios::binary);
        auto train = read_input(input, max_raw);
        U blocks = train.size() / 17;
        auto values = symbols(train);
        m.train(values.data(), train.data() + 16 * blocks, blocks);
    } else {
        m.train(codes.data(), raw.data() + 16 * n, n);
    }
    Writer w;
    w.buf = encode(codes.data(), raw.data() + 16 * n, n, m);
    if (w.buf.size() >= raw.size() + 9) {
        w.buf.clear();
        w.number(magic, 4);
        w.number(3, 1);
        w.number(n, 4);
        w.buf.insert(w.buf.end(), raw.begin(), raw.end());
    }
    w.number(crc32(raw, raw.size()), 4);
    w.number(crc32(w.buf, w.buf.size()), 4);
    return std::move(w.buf);
}

Bytes unpack(const Bytes &packet) {
    const size_t size = packet.size();
    require(size >= overhead && word(packet, 0) == magic && packet[4] <= 3);
    require(crc32(packet, size - 4) == word(packet, size - 4));
    U n = word(packet, 5);
    require(n && n <= max_blocks && size <= 17 * n + overhead);
    Bytes raw(n * 17);
    if (packet[4] == 3) {
        require(size == 17 * n + overhead);
        std::copy(packet.begin() + 9, packet.end() - 8, raw.begin());
    } else {
        require(size >= overhead + 4);
        Bytes codes(32 * n);
        restore(packet, codes.data(), raw.data() + 16 * n, n);
        for (U i = 0; i < 16 * n; ++i)
            raw[i] = codes[2 * i] | (codes[2 * i + 1] << 4);
    }
    require(crc32(raw, raw.size()) == word(packet, size - 8));
    return raw;
}
} // namespace

int main(int argc, char **argv) {
    try {
        std::ios::sync_with_stdio(false);
        Bytes output;
        if (argc == 2 && std::string(argv[1]) == "unpack") {
            output = unpack(read_input(std::cin, max_raw + overhead));
        } else if (argc >= 2 && argc <= 4 && std::string(argv[1]) == "pack") {
            std::string mode = argc > 2 ? argv[2] : "2";
            require(mode.size() == 1 && mode[0] >= '0' && mode[0] <= '2');
            output =
                pack(read_input(std::cin, max_raw), mode[0] - '0', argc == 4 ? argv[3] : nullptr);
        } else {
            throw std::runtime_error(
                "usage: blocks pack [0|1|2 [calibration.raw]] | blocks unpack");
        }
        std::cout.write(reinterpret_cast<const char *>(output.data()), output.size()).flush();
        if (!std::cout)
            throw std::runtime_error("output write failed");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
