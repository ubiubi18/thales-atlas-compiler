// Two-dimensional E2M1 difference table and finite minimality check.
// g++ -std=c++17 -O3 -march=native -ffp-contract=off difference_check.cpp -o difference_check
// ./difference_check           checks the table and finite FP8 products
// ./difference_check --search  also excludes 21 points in a square of side 12
#include "difference.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
using std::array;
using std::vector;
using namespace difference;
void verify_table() {
    bool covered[25][25]{};
    int covered_count = 0;
    for (int c = 0; c < 256; ++c) {
        const int a = value(c & 15), b = value(c >> 4);
        const auto p = marks[indices.first[c]], q = marks[indices.second[c]];
        if (p.x-q.x != a || p.y-q.y != b) throw std::runtime_error("Selector mismatch");
        if (!covered[a+12][b+12]) ++covered_count;
        covered[a+12][b+12] = true;
    }
    if (covered_count != 225) throw std::runtime_error("Wrong target cardinality");
    // All finite E4M3FN bit patterns, including the two zeros. Unit block scale.
    vector<float> input;
    for (int i = 0; i < 256; ++i) {
        if ((i & 127) == 127) continue;
        int e = (i >> 3) & 15, f = i & 7;
        float z = e ? std::ldexp(float(8 + f), e - 10) : std::ldexp(float(f), -9);
        input.push_back((i & 128) ? -z : z);
    }
    long long total = 0;
    for (float x : input) for (float y : input) {
        float t[length];
        for (int i = 0; i < length; ++i)
            t[i] = (marks[i].x*x + marks[i].y*y) * 0.5f;
        for (int c = 0; c < 256; ++c) {
            float actual = t[indices.first[c]] - t[indices.second[c]];
            float direct = (value(c & 15)*x + value(c >> 4)*y) * 0.5f;
            if (actual != direct) throw std::runtime_error("Numeric mismatch");
            ++total;
        }
    }
    std::printf("22 marks, %d distinct pairs, 256 bytes covered, %lld numeric checks passed.\n",
                covered_count, total);
}

// All nonzero target vectors up to simultaneous sign reversal.
// Seven vertical classes, then seven positive x-gaps times fifteen y-gaps.
constexpr int N = 21;
int idx[13], kind[169][169];
struct Mask {
    uint64_t lo = 0, hi = 0;
    void put(int k) {
        if (k < 64) lo |= 1ULL << k;
        else hi |= 1ULL << (k - 64);
    }
    bool has(int k) const { return k < 64 ? (lo>>k)&1 : (hi>>(k-64))&1; }
    int size() const { return __builtin_popcountll(lo) + __builtin_popcountll(hi); }
};

struct Edge { int a, b; };
vector<Edge> edges[14][14];
int pop(int i) { return __builtin_popcount(unsigned(i)); }

void init() {
    std::fill(idx, idx + 13, -1);
    for (int i = 0; i < 8; ++i) idx[gaps[i]] = i;
    for (int u = 0; u < 169; ++u) for (int v = 0; v < 169; ++v) {
        int x = u/13 - v/13, y = u%13 - v%13;
        if (x < 0 || (!x && y < 0)) { x = -x; y = -y; }
        int i = idx[x], j = idx[std::abs(y)];
        if (i < 0 || j < 0 || u == v) kind[u][v] = -1;
        else kind[u][v] = i == 0 ? j-1 : 7 + (i-1)*15 + 7 + (y < 0 ? -j : j);
    }
    Mask test;
    for (auto u : marks) for (auto v : marks) {
        int k = kind[13*u.x+u.y][13*v.x+v.y];
        if (k >= 0) test.put(k);
    }
    if (test.size() != 112) throw std::runtime_error("Bad class index");
    // Bits 0 and 12 are mandatory corners. Opposite edges must realize
    // all required transverse gaps in both directions.
    for (int a = 4097; a < 8192; a += 2) for (int b = 4097; b < 8192; b += 2) {
        if (pop(a) > pop(b)) continue;
        bool ok = true;
        for (int d : gaps)
            if (!((a >> d) & b) || !((b >> d) & a)) { ok = false; break; }
        if (ok) edges[pop(a)][pop(b)].push_back({a,b});
    }
}

using Counts = array<int,8>;
struct Profile { Counts slack; array<int,8> inside; };
struct Side { Edge edge; vector<Profile> options; };
long long frames, choices, nodes;
int m; // number of strictly interior points

struct Builder {
    int freq[13]{};
    Profile p{};
    Counts duplicates{};

    // Enumerate a multiset of interior coordinates in one dimension.
    void list(Side& side, int q, int start) {
        if (q < m) {
            for (int x = start; x < 12; ++x) {
                p.inside[q] = x;
                ++freq[x];
                list(side, q+1, x);
                --freq[x];
            }
            return;
        }
        for (int i : {6,5,4,3,2,1,0,7}) {
            int d = gaps[i], pairs = 0;
            for (int x = 0; x <= 12-d; ++x) pairs += freq[x] * freq[x+d];
            // Gap zero needs seven unordered pairs. Positive gaps need fifteen.
            p.slack[i] = i ? pairs-15 : (pairs-N)/2-7;
            if (p.slack[i] < duplicates[i]) return;
        }
        side.options.push_back(p);
    }

    vector<Side> build(int a, int b, int c, int d) {
        vector<Side> result;
        freq[0] = a;
        freq[12] = b;
        for (auto e : edges[c][d]) {
            for (int i = 1; i < 12; ++i)
                freq[i] = ((e.a>>i)&1) + ((e.b>>i)&1);
            // The two known edges can already repeat gaps (r,0) and (r,±12).
            for (int i = 1; i < 8; ++i) {
                int r = gaps[i];
                int same = pop(e.a & (e.a>>r)) + pop(e.b & (e.b>>r));
                int up = pop(e.a & (e.b>>r)), down = pop(e.b & (e.a>>r));
                duplicates[i] = std::max(0,same-1) + std::max(0,up-1) + std::max(0,down-1);
            }
            Side side{e,{}};
            list(side, 0, 1);
            if (!side.options.empty()) result.push_back(std::move(side));
        }
        return result;
    }
};

int points[32];
struct Budget {
    Mask seen;
    Counts x{}, y{};
    // sign +1 tallies boundary waste. Later -1 spends projected slack.
    bool add(int p, int n, int sign) {
        for (int i = 0; i < n; ++i) {
            int u = points[i], k = kind[p][u];
            if (k >= 0 && !seen.has(k)) { seen.put(k); continue; }
            int dx = idx[std::abs(p/13-u/13)], dy = idx[std::abs(p%13-u%13)];
            if (dx >= 0 && (x[dx] += sign) < 0) return false;
            if (dy >= 0 && (y[dy] += sign) < 0) return false;
        }
        return true;
    }
};

void complete(int i, Budget b, const Counts& xs, const Counts& ys, int used) {
    ++nodes;
    if (i == m) {
        if (b.seen.size() == 112) {
            for (int q = 0; q < N; ++q) std::printf("(%d,%d) ", points[q]/13, points[q]%13);
            std::puts("Counterexample found");
            std::exit(2);
        }
        return;
    }
    int pos = N-m+i, prev = 0;
    for (int j = 0; j < m; ++j) {
        if ((used>>j & 1) || ys[j] == prev) continue;
        int y = prev = ys[j];
        if (i && xs[i] == xs[i-1] && y <= points[pos-1]%13) continue;
        int p = 13*xs[i] + y;
        Budget next = b;
        if (!next.add(p, pos, -1)) continue;
        points[pos] = p;
        complete(i+1, next, xs, ys, used | (1<<j));
    }
}

void solve(const Side& horizontal, const Side& vertical) {
    ++frames;
    int n = 0;
    for (int i = 0; i <= 12; ++i) {
        if (horizontal.edge.a>>i & 1) points[n++] = i*13;
        if (horizontal.edge.b>>i & 1) points[n++] = i*13+12;
        if (i == 0 || i == 12) continue;
        if (vertical.edge.a>>i & 1) points[n++] = i;
        if (vertical.edge.b>>i & 1) points[n++] = 156+i;
    }
    if (n != N-m) throw std::runtime_error("Bad boundary");
    Budget spent;
    for (int i = 0; i < n; ++i) spent.add(points[i], i, 1);
    vector<const Profile*> x, y;
    auto select = [](auto& out, const auto& options, Counts need) {
        for (const Profile& p : options) {
            bool ok = true;
            for (int j = 0; j < 8; ++j) if (p.slack[j] < need[j]) { ok = false; break; }
            if (ok) out.push_back(&p);
        }
    };
    select(x, horizontal.options, spent.x);
    if (x.empty()) return;
    select(y, vertical.options, spent.y);
    for (auto a : x) for (auto b : y) {
        ++choices;
        Budget rem = spent;
        for (int j = 0; j < 8; ++j) {
            rem.x[j] = a->slack[j] - spent.x[j];
            rem.y[j] = b->slack[j] - spent.y[j];
        }
        complete(0, rem, a->inside, b->inside, 0);
    }
}

void search() {
    init();
    int smallest = 26;
    for (int a = 1; a <= 13; ++a) for (int b = a; b <= 13; ++b)
        if (!edges[a][b].empty()) smallest = std::min(smallest, a+b);
    if (smallest != 9) throw std::runtime_error("Unexpected edge minimum");
    // Reflect each axis and exchange axes to canonicalize edge counts.
    for (int w = smallest; 2*w <= N+4; ++w) for (int h = w; w+h <= N+4; ++h) {
        m = N+4-w-h;
        for (int a = 1; 2*a <= w; ++a) for (int c = 1; 2*c <= h; ++c) {
            int b = w-a, d = h-c;
            if (b > 13 || d > 13 || edges[a][b].empty() || edges[c][d].empty()) continue;
            auto x = Builder().build(a,b,c,d);
            if (x.empty()) continue;
            auto y = Builder().build(c,d,a,b);
            for (auto& u : x) for (auto& v : y) solve(u,v);
        }
        std::printf("Edges %d %d cumulative boundaries %lld profile pairs %lld nodes %lld\n",
                    w, h, frames, choices, nodes);
        std::fflush(stdout);
    }
    if (frames != 1749652 || choices != 153902899 || nodes != 425385581)
        throw std::runtime_error("Traversal counts changed");
    std::puts("No 21-point table in [0,12]^2.");
}
} // namespace

int main(int argc, char** argv) {
    verify_table();
    if (argc == 2 && !std::strcmp(argv[1], "--search")) search();
    else if (argc != 1) return 1;
}
