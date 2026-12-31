// Standalone validation of the four KV kernels. No checkpoint is opened.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "kv.hpp"
#include <array>
#include <charconv>
#include <ctime>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using kv::U;
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Params = std::array<U, 4>;
constexpr U width = 128, heads = 32, kvWidth = 1024;
constexpr U vocab = 151936, tableSize = 18433, one = 1u << 20;

static void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message ? message : "Metal operation failed");
        std::exit(1);
    }
}

// Quotient and remainder implement ties away from zero independently of Metal.
static int64_t nearest(__int128 v, uint64_t d) {
    require(d != 0, "zero divisor");
    const auto mag = v < 0 ? -v : v;
    const auto q = mag / d + (2 * (mag % d) >= d);
    require(q <= INT64_MAX, "wide reference overflow");
    return v < 0 ? -int64_t(q) : int64_t(q);
}

struct GPU {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    Pipeline score, attend4, attend8, repeat;
    Buffer table, flags;

    explicit GPU(const char* path) {
        device = MTLCreateSystemDefaultDevice();
        require(device && device.hasUnifiedMemory, "requires a unified-memory Metal device");
        queue = [device newCommandQueue];
        require(queue != nil, "command queue unavailable");
        NSError* error = nil;
        auto url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        auto lib = [device newLibraryWithURL:url error:&error];
        require(lib != nil, error.localizedDescription.UTF8String);
        auto load = [&](NSString* name) {
            NSError* e = nil;
            auto fn = [lib newFunctionWithName:name];
            require(fn != nil, name.UTF8String);
            auto op = [device newComputePipelineStateWithFunction:fn error:&e];
            require(op != nil, e.localizedDescription.UTF8String);
            require(op.threadExecutionWidth == 32, "requires 32 lanes per SIMD group");
            return op;
        };
        score = load(@"g_scores");
        attend4 = load(@"g_attend4");
        attend8 = load(@"g_attend8");
        repeat = load(@"g_repeat");
        table = allocate(2 * tableSize);
        flags = allocate(8);
        std::memset(flags.contents, 0, flags.length);
        // Q61 recurrence. Only the first field of each int2 stores attention mass.
        int64_t m = 1LL << 61;
        for (U i = 0; i < tableSize; ++i) {
            data(table)[2*i] = int(nearest(m, 1ULL << 41));
            data(table)[2*i+1] = 0;
            m = nearest(__int128(m) * 2303592308553809902LL, 1ULL << 61);
        }
        require(data(table)[0] == one, "unit mass");
        std::fprintf(stderr, "Device %s\n", device.name.UTF8String);
    }

    static int* data(Buffer v) { return static_cast<int*>(v.contents); }

    Buffer allocate(U words) const {
        auto buf = [device newBufferWithLength:size_t(words)*sizeof(int)
                                      options:MTLResourceStorageModeShared];
        require(buf != nil, "buffer allocation failed");
        return buf;
    }

    void dispatch(Pipeline op, NSArray<id<MTLBuffer>>* buffers, Params shape,
                  U x, U y, U z, U threads) const {
        auto cmd = [queue commandBuffer];
        auto encoder = [cmd computeCommandEncoder];
        require(encoder != nil, "encoder unavailable");
        [encoder setComputePipelineState:op];
        NSUInteger i = 0;
        for (Buffer buffer in buffers) [encoder setBuffer:buffer offset:0 atIndex:i++];
        if (op != repeat) [encoder setBytes:shape.data() length:sizeof(shape) atIndex:i];
        [encoder dispatchThreadgroups:MTLSizeMake(x, y, z)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [encoder endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        require(cmd.status == MTLCommandBufferStatusCompleted, cmd.error.localizedDescription.UTF8String);
        for (U j = 0; j < 8; ++j) require(!data(flags)[j], "fixed-point overflow");
    }
};

struct Generator {
    U seed = 117637;
    U next() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    }
};

struct Checks {
    U scores = 0, attention = 0, rounds = 0, ties = 0;
    U prefixTop = 0, tailTop = 0, maxTies = 0;
    Generator random;
};

// A separate CPU calculation uses logical stream coordinates and 128-bit sums.
// Check causal masking as well as common and private addresses.
static void probe(const GPU& gpu, const kv::Plan& plan, U start, U count, Checks& stats) {
    const U b = plan.streams, n = start + count, p = plan.prefix;
    const U rows = b * count * heads;
    require(n <= plan.capacity && p <= start, "invalid query tile");
    auto q = gpu.allocate(rows * width);
    auto keys = gpu.allocate(plan.slots() * kvWidth);
    auto values = gpu.allocate(plan.slots() * kvWidth);
    auto scores = gpu.allocate(rows * n);
    auto output = gpu.allocate(rows * width);
    int* Q = GPU::data(q);
    int* K = GPU::data(keys);
    int* V = GPU::data(values);
    int* Z = GPU::data(scores);
    for (U i = 0; i < rows * width; ++i) Q[i] = int(stats.random.next() % 131071) - 65535;
    for (U i = 0; i < plan.slots() * kvWidth; ++i) {
        K[i] = int(stats.random.next() % 262143) - 131071;
        V[i] = int(int64_t(stats.random.next() % 4294967295u) - INT_MAX);
        if (n == 2) V[i] = i < kvWidth ? 0 : (i & 1 ? -1 : 1);
    }
    const Params shape{count, plan.packed(), start, n};
    std::fill_n(Z, rows*n, INT_MIN);
    gpu.dispatch(gpu.score, @[q, keys, scores], shape, (n+3)/4, heads*count, b, 128);
    auto end = [&](U row) { return start + (row / heads) % count + 1; };
    auto offset = [&](U row, U pos) {
        U stream = row / (heads * count);
        U slot = pos < p ? pos : p + stream * (plan.capacity - p) + (pos - p);
        return slot * kvWidth + ((row % heads) / 4) * width;
    };
    for (U row = 0; row < rows; ++row) {
        for (U pos = 0; pos < end(row); ++pos) {
            __int128 aggregate = 0;
            const U key = offset(row, pos);
            for (U j = 0; j < width; j += 4) {
                __int128 part = 0;
                for (U t = 0; t < 4; ++t)
                    part += __int128(Q[width*row+j+t]) * K[key+j+t];
                aggregate += nearest(part, 8192);
            }
            require(Z[row*n+pos] == nearest(aggregate*11585, one), "score mismatch");
            ++stats.scores;
        }
        for (U pos = end(row); pos < n; ++pos)
            require(Z[row*n+pos] == INT_MIN, "causal mask violation");
    }
    for (U variant = 0; variant < 2; ++variant) {
        std::vector<int> expected(rows * width);
        for (U row = 0; row < rows; ++row) {
            int* s = Z + row*n;
            const U length = end(row);
            if (variant) {
                for (U i = 0; i < length; ++i) {
                    bool high = i == 0 ? row % 3 != 1 : i + 1 == length && row % 3 != 0;
                    s[i] = n == 2 || high ? 0 : -int((i * 1237 + row * 991) % 80001);
                }
            }
            int maximum = *std::max_element(s, s + length);
            if (p) {
                int a = *std::max_element(s, s+p), d = *std::max_element(s+p, s+length);
                if (a > d) ++stats.prefixTop;
                else if (a < d) ++stats.tailTop;
                else ++stats.maxTies;
            }
            uint64_t denominator = 0;
            __int128 sums[width] = {};
            for (U pos = 0; pos < length; ++pos) {
                U idx = U(std::min<int64_t>(tableSize-1, nearest(int64_t(maximum)-s[pos], 4)));
                U mass = U(GPU::data(gpu.table)[2*idx]);
                denominator += mass;
                const U off = offset(row, pos);
                for (U j = 0; j < width; ++j) sums[j] += __int128(V[off+j]) * mass;
            }
            require(denominator >= one && denominator <= length*one, "mass out of range");
            for (U j = 0; j < width; ++j) {
                int64_t x = nearest(sums[j], denominator);
                require(x >= -INT_MAX && x <= INT_MAX, "reference out of range");
                expected[row*width+j] = int(x);
                if (n == 2 && variant) {
                    require(x == (j & 1 ? -1 : 1), "signed midpoint");
                    ++stats.ties;
                }
            }
        }
        for (U groups : {4, 8}) {
            std::fill_n(GPU::data(output), rows * width, INT_MIN);
            gpu.dispatch(groups == 4 ? gpu.attend4 : gpu.attend8,
                         @[scores, values, gpu.table, output, gpu.flags], shape,
                         heads, count, b, 32 * groups);
            require(!std::memcmp(expected.data(), output.contents, output.length), "attention mismatch");
            stats.attention += U(expected.size());
            ++stats.rounds;
        }
    }
}

static void copy_first(const GPU& gpu) {
    constexpr U b = 16;
    auto logits = gpu.allocate(vocab * b);
    auto ids = gpu.allocate(b);
    std::fill_n(GPU::data(logits), vocab*b, INT_MIN);
    std::fill_n(GPU::data(ids), b, -1);
    for (U i = 0; i < vocab; ++i) GPU::data(logits)[i] = int(i);
    GPU::data(ids)[0] = vocab - 1;
    gpu.dispatch(gpu.repeat, @[logits, ids], {}, vocab / 128, b - 1, 1, 128);
    for (U j = 0; j < b; ++j) {
        require(GPU::data(ids)[j] == int(vocab - 1), "ID replication mismatch");
        for (U i = 0; i < vocab; ++i)
            require(GPU::data(logits)[j*vocab+i] == int(i), "logit replication mismatch");
    }
}

// A separate, model-free benchmark. Prepare projected Q, K and V outside
// the timer and keep every output so even intermediate positions can be checked.
struct Prefill {
    struct Tile {
        U active, start, count;
        Buffer q, y;
    };

    kv::Plan plan;
    Buffer k, v, scratch;
    std::vector<Tile> tiles;
    std::vector<const int*> outputs;

    Prefill(const GPU& gpu, kv::Plan layout, const std::vector<U>& ids) : plan(layout) {
        k = gpu.allocate(plan.slots()*kvWidth);
        v = gpu.allocate(plan.slots()*kvWidth);
        scratch = gpu.allocate(128*heads*plan.inputs);
        outputs.resize(plan.slots());
        plan.prefill([&](U active, U start, U count, bool) {
            U words = active * count * heads * width;
            Tile tile{active, start, count, gpu.allocate(words), gpu.allocate(words)};
            for (U j = 0; j < active; ++j) {
                for (U t = 0; t < count; ++t) {
                    const U pos = start + t;
                    const U slot = plan.slot(j, pos);
                    const U offset = (j * count + t) * heads * width;
                    Generator random;
                    random.seed = ids[j*plan.inputs+pos] + 1;
                    for (U i = 0; i < kvWidth; ++i) {
                        GPU::data(k)[slot*kvWidth+i] = int(random.next() & 65535) - 32768;
                        GPU::data(v)[slot*kvWidth+i] = int(random.next() & 65535) - 32768;
                    }
                    for (U i = 0; i < heads*width; ++i)
                        GPU::data(tile.q)[offset+i] = int(random.next() & 65535) - 32768;
                    outputs[slot] = GPU::data(tile.y) + offset;
                }
            }
            tiles.push_back(tile);
        });
    }

    uint64_t run(const GPU& gpu) const {
        const auto start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        for (const auto& t : tiles) {
            const U end = t.start + t.count;
            const Params shape{t.count, plan.packed(), t.start, end};
            gpu.dispatch(gpu.score, @[t.q, k, scratch], shape,
                         (end+3)/4, heads*t.count, t.active, 128);
            const bool wide = t.active*t.count == 1 && end >= 128 && end <= 512;
            gpu.dispatch(wide ? gpu.attend8 : gpu.attend4, @[scratch, v, gpu.table, t.y, gpu.flags],
                         shape, heads, t.count, t.active, wide ? 256 : 128);
        }
        return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start;
    }
};

static U number(const char* arg) {
    U n = 0;
    const char* end = arg + std::strlen(arg);
    auto result = std::from_chars(arg, end, n);
    require(result.ec == std::errc{} && result.ptr == end, "expected an unsigned integer");
    return n;
}

static void benchmark(const GPU& gpu, U b, U n, U p) {
    require(b >= 2 && b <= 16 && n >= 1 && n <= 768 && p <= n,
            "use 2..16 streams, 1..768 prompt tokens and 0..N shared tokens");
    std::vector<U> ids(b*n);
    for (U j = 0; j < b; ++j)
        for (U i = 0; i < n; ++i)
            ids[j*n+i] = i < p ? i : (j + 1)*n+i;
    std::vector<kv::State> states(b, {&gpu, 0, 0});
    Prefill base(gpu, kv::plan(ids, states, n, 1, false), ids);
    Prefill shared(gpu, kv::plan(ids, states, n, 1), ids);
    require(shared.plan.prefix == p, "prefix mismatch");
    Generator order;
    std::puts("streams,tokens,prefix,round,shared_first,private_slots,shared_slots,private_ns,shared_ns");
    for (int rep = -1; rep < 5; ++rep) {
        @autoreleasepool {
            const bool first = (order.next() & 1) != 0;
            uint64_t a = (first ? shared : base).run(gpu);
            uint64_t d = (first ? base : shared).run(gpu);
            for (U j = 0; j < b; ++j)
                for (U i = 0; i < n; ++i)
                    require(!std::memcmp(base.outputs[base.plan.slot(j, i)],
                                         shared.outputs[shared.plan.slot(j, i)],
                                         heads*width*sizeof(int)), "prefill mismatch");
            if (rep >= 0)
                std::printf("%u,%u,%u,%d,%d,%u,%u,%llu,%llu\n", b, n, p, rep, int(first),
                            base.plan.slots(), shared.plan.slots(), first ? d : a, first ? a : d);
        }
    }
}

int main(int argc, char** argv) {
    if (argc != 2 && !(argc == 6 && !std::strcmp(argv[2], "--bench"))) {
        std::fputs("usage: kv FILE.metallib [--bench STREAMS INPUTS PREFIX]\n", stderr);
        return 2;
    }
    @autoreleasepool {
        GPU gpu(argv[1]);
        if (argc == 6) {
            benchmark(gpu, number(argv[3]), number(argv[4]), number(argv[5]));
            return 0;
        }
        Checks stats;
        for (U n : {1, 2, 3, 7, 8, 12, 31, 32, 63, 64, 127, 128, 129,
                    255, 256, 257, 511, 512, 513, 768, 1024, 1151, 1152}) {
            @autoreleasepool {
                probe(gpu, {4, n, n, n/2}, n-1, 1, stats);
            }
        }
        require(stats.scores == 896768 && stats.attention == 1507328 && stats.ties == 16384 &&
                stats.rounds == 92 && stats.prefixTop == 2313 && stats.tailTop == 2309 &&
                stats.maxTies == 1010, "oracle coverage changed");
        std::printf("%u scores, %u attention values, %u signed ties passed\n",
                    stats.scores, stats.attention, stats.ties);
        Checks extra;
        probe(gpu, {4, 129, 132, 127}, 127, 2, extra);
        probe(gpu, {4, 129, 132, 129}, 129, 1, extra);
        probe(gpu, {4, 129, 132, 0}, 127, 2, extra);
        copy_first(gpu);
        std::puts("Causal tiles, first private decode and full-prefix replication passed");
    }
}
