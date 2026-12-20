// SPDX-License-Identifier: MIT
// Compare five multiplicative factors, the same partial dot products and
// a fixed shortlist. The references and all selections share exact Q8 rows.
#include "target.hpp"
#include "heads.hpp"
#include <chrono>
#include <iostream>

namespace {
using namespace draft;
using Timer = std::chrono::steady_clock;
constexpr int methods = 6;
const char *name[] = {"shared", "fixed4096", "half", "half512", "sum", "sum512"};

// In the product rule an above-average group contributes 1, any other 1/2.
// Ranking by the product is exactly ranking by fewest failures. On ties favor
// membership of the static list, then smaller row number.
struct Selector {
    Head shared{"shared"}, fixed{"short4096"}, gate{"gated"};
    std::array<uint16_t, R> representative;
    std::array<uint8_t, R> prior{};
    std::array<uint16_t, R> rows;
    std::array<uint8_t, R> category;
    std::array<float, R> partial;
    std::array<uint16_t, K> chosen;

    Selector() {
        require(shared.map == gate.map && shared.weights == gate.weights &&
                shared.scales == gate.scales, "inconsistent shared head");
        for (int i = V; i-- > 0;)
            representative[shared.map[i]] = uint16_t(i);
        for (int i = 0; i < K; ++i) {
            unsigned token = fixed.map[i], r = shared.map[token];
            require(!prior[r] && representative[r] == token, "duplicate priority");
            require(fixed.scales[i] == shared.scales[r] &&
                    !std::memcmp(&fixed.weights[i * D], &shared.weights[r * D], D),
                    "shortlist row mismatch");
            prior[r] = 1;
        }
        int count = 0;
        for (int r = 0; r < R; ++r) {
            require(!gate.protect[r] || prior[r], "protection outside fixed list");
            count += gate.protect[r];
        }
        require(count == 512, "protected count");
    }

    template<bool Half>
    int select(const tiny::Row &x, bool protect) {
        Query q;
        float scale = Head::encode(x, q);
        std::array<float, 5> cut{};
        if constexpr (Half)
            cut = gate.thresholds(q);
        int n = 0, used = 0;
        std::array<int, 12> counts{};
        for (int r = 0; r < R; ++r) {
            if (protect && gate.protect[r]) {
                chosen[used++] = uint16_t(r);
                continue;
            }
            int value = 0;
            for (int j = 0; j < 5; ++j) {
                auto a = vld1q_s8(q.data() + j * 16);
                auto b = vld1q_s8(&gate.weights[r * D + j * 16]);
                const int raw = vaddvq_s32(add(vdupq_n_s32(0), a, b));
                if constexpr (Half)
                    value += float(raw) * gate.scales[r] < cut[j];
                else
                    value += raw;
            }
            rows[n++] = uint16_t(r);
            if constexpr (Half) {
                category[r] = uint8_t(2 * value + 1 - prior[r]);
                ++counts[category[r]];
            } else {
                partial[r] = float(value) * gate.scales[r];
            }
        }
        if constexpr (Half) {
            int offset = used;
            for (int &c : counts) {
                const int next = offset + c;
                c = offset;
                offset = next;
            }
            for (int i = 0; i < n; ++i) {
                const auto r = rows[i];
                const int index = counts[category[r]]++;
                if (index < K)
                    chosen[index] = r;
            }
        } else {
            auto better = [this](int a, int b) {
                if (partial[a] != partial[b])
                    return partial[a] > partial[b];
                return prior[a] == prior[b] ? a < b : prior[a] > prior[b];
            };
            std::nth_element(rows.begin(), rows.begin() + K - used, rows.begin() + n, better);
            std::copy_n(rows.begin(), K - used, chosen.begin() + used);
        }
        // Exactly K complete dot products with the original scale and tie rule.
        float high = -INFINITY;
        int best = V;
        for (auto r : chosen) {
            const float score = gate.score(r, q, scale);
            if (score > high || (score == high && representative[r] < best)) {
                high = score;
                best = representative[r];
            }
        }
        return best;
    }

    int top(int method, const tiny::Row &x) {
        if (method == 0) return shared.top(x);
        if (method == 1) return fixed.top(x);
        if (method < 4) return select<true>(x, method == 3);
        return select<false>(x, method == 5);
    }
};
} // namespace

int main() try {
    uint16_t panel[36][32];
    verify::read("weighting.u16", panel);
    auto net = std::make_unique<tiny::Network>("draft.aw");
    auto reader = std::make_unique<Selector>();
    const int order[methods] = {0, 1, 5, 2, 4, 3};
    auto warm = net->body(1, 0);
    for (int m = 0; m < methods; ++m)
        require(reader->top(m, warm) < V, "warm-up");
    std::cout << "window,stratum,method,positions,matched_shared,vs_fixed_gained,vs_fixed_lost,head_ns\n";
    for (int w = 0; w < 36; ++w) {
        uint64_t ns[methods]{};
        int hits[methods]{}, gained[methods]{}, lost[methods]{};
        for (int p = 0; p < 32; ++p) {
            require(panel[w][p] < V, "bad input");
            const auto h = net->body(p ? panel[w][p - 1] : 1, p);
            int answer[methods];
            for (int k : order) {
                const int m = (k + p + w) % methods;
                auto start = Timer::now();
                answer[m] = reader->top(m, h);
                auto end = Timer::now();
                ns[m] += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
                require(answer[m] >= 0 && answer[m] < V, "selector");
            }
            for (int m = 0; m < methods; ++m) {
                const bool match = answer[m] == answer[0], fixed = answer[1] == answer[0];
                hits[m] += match;
                gained[m] += match && !fixed;
                lost[m] += !match && fixed;
            }
        }
        for (int m = 0; m < methods; ++m)
            std::cout << w << ',' << (w % 2 ? "rare" : "common") << ',' << name[m]
                      << ",32," << hits[m] << ',' << gained[m] << ',' << lost[m]
                      << ',' << ns[m] << '\n';
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
