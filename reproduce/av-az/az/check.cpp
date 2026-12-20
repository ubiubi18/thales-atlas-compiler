// Compare every path with the original writer, including signed zeros,
// full/empty count classes, uncommon scales and uneven segment boundaries.
#include "decode.cpp"
#include <random>

namespace {
int ok = 0, rejected = 0;

void reseal(Bytes &v) {
    U c = crc32(v, v.size() - 4);
    for (U j = 0; j < 4; ++j)
        v[v.size() - 4 + j] = B(c >> (8 * j));
}

void sample(const Bytes &raw, U mode, bool negative = false) {
    auto packet = pack(raw, mode, nullptr);
    require(checksum(packet.data(), packet.size()) == crc32(packet, packet.size()));
    Bytes out(raw.size()), index(index_size);
    auto call = [&](const Bytes &p, int method, Bytes &idx) {
        const bool indexed = method >= Indexed;
        std::fill(out.begin(), out.end(), 0x55);
        return load_tab1(p.data(), p.size(), out.data(), out.size(), method,
                         indexed ? idx.data() : nullptr, indexed ? idx.size() : 0);
    };
    auto match = [&](int method) {
        require(!call(packet, method, index) && out == raw);
        ++ok;
    };
    auto reject = [&](const Bytes &p, int method, Bytes &idx) {
        require(call(p, method, idx) != 0);
        ++rejected;
    };
    for (auto method : {Reference, HardwareCRC, Single})
        match(method);
    if (packet[4] == 3 || raw.size() < 17 * segments) {
        require(!negative);
        reject(packet, BuildIndex, index);
        return;
    }
    require(packet[4] == mode);
    match(BuildIndex);
    for (auto method : {Indexed, Interleaved, FourByTwo})
        match(method);
    if (!negative)
        return;

    for (auto m : {HardwareCRC, Single, FourByTwo}) {
        for (size_t len : {size_t(0), size_t(16), size_t(19), packet.size() - 1})
            reject(Bytes(packet.begin(), packet.begin() + len), m, index);
        auto p = packet;
        p.back() ^= 1;
        reject(p, m, index);
        for (size_t pos : {size_t(0), size_t(5), packet.size() - 8}) {
            p = packet;
            p[pos] ^= 1;
            reseal(p);
            reject(p, m, index);
        }
        p = packet;
        p[4] = 4;
        reseal(p);
        reject(p, m, index);
        // Bad frequencies and invalid initial state with a valid packet CRC.
        for (auto range : {std::pair<size_t,size_t>{9, 2}, {packet.size() - 12, 4}}) {
            p = packet;
            std::fill_n(p.begin() + range.first, range.second, 0);
            reseal(p);
            reject(p, m, index);
        }
        p = packet;
        p.insert(p.end() - 12, B(0));
        reseal(p);
        reject(p, m, index);
    }

    auto idx = index;
    idx.pop_back();
    reject(packet, FourByTwo, idx);
    idx = index;
    idx.back() ^= 1;
    reject(packet, FourByTwo, idx);
    for (size_t pos = 0; pos < index.size() - 4; pos += 4) {
        idx = index;
        idx[pos] ^= 1;
        reseal(idx);
        for (auto m : {Indexed, Interleaved, FourByTwo})
            reject(packet, m, idx);
    }
    for (size_t pos : {size_t(8), size_t(12)}) {
        idx = index;
        std::fill_n(idx.begin() + pos, 4, 0xff);
        reseal(idx);
        reject(packet, FourByTwo, idx);
    }
}
} // namespace

int main() {
    std::mt19937 rng(4812);
    for (U mode : {0, 1, 2}) {
        for (U n : {1, 7, 16, 63, 128, 257, 1024, 4099}) {
            Bytes raw(17 * n);
            for (U i = 0; i < n; ++i) {
                raw[16 * n + i] = B(i % 9 == 0 ? rng() : 119 + i % 4);
                for (U j = 0; j < 16; ++j) {
                    const B signs = B(rng() & 0x88);
                    B mags = (rng() & 7) == 0 ? B(rng() & 0x77) : 0;
                    if (i % 5 == 0) mags = 0x77;
                    if (i % 7 == 0) mags = 0x66;
                    if (i % 11 == 0) mags = 0x13;
                    raw[16 * i + j] = signs | mags;
                }
            }
            sample(raw, mode, n == 257);
        }
    }
    // Count 32 and 0, repeated scales and signed zeros in the same record.
    Bytes edge(17 * 512, 120);
    for (U i = 0; i < 512; ++i)
        std::fill_n(edge.data() + 16 * i, 16, (i & 1) ? 0x7f : 0x08);
    sample(edge, 2);
    std::cout << ok << " exact reconstructions, " << rejected << " rejected cases\n";
}
