// Exercise the request scheduler without a model, driver or GPU.
#include "kv.hpp"
#include <iostream>

using kv::U;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("KV schedule mismatch");
}

static void test(U b, U n, U k, U common) {
    // All tokens after the first mismatch match again. They must stay private.
    std::vector<U> ids(b * n, 7);
    if (common < n) ids[(b - 1) * n + common] = 9;
    const std::vector<kv::State> states(b, {&ids, 0, 1});
    const auto p = kv::plan(ids, states, n, k);
    const auto base = kv::plan(ids, states, n, k, false);
    check(p.prefix == (b == 1 ? 0u : common) && p.capacity == n + k - 1);
    check(base.prefix == 0 && base.slots() == b * (n + k - 1));
    check(base.slots() - p.slots() == (b - 1) * p.prefix);
    check((p.packed() >> 16) == p.prefix && (p.packed() & 65535) == p.capacity - p.prefix);

    std::vector<U> store(p.slots(), 0);
    U repeats = 0, evaluated = 0;
    auto write = [&](U active, U start, U count, bool repeat) {
        check(active * count <= 128 && count > 0);
        if (repeat) {
            check(start + count == n && active == 1);
            ++repeats;
        }
        for (U j = 0; j < active; ++j)
            for (U i = start; i < start + count; ++i) {
                U& value = store.at(p.slot(j, i));
                check(value == 0);
                value = 1 + base.slot(j, i);
                ++evaluated;
            }
    };
    p.prefill(write);
    check(evaluated == p.prefix + b * (n - p.prefix));
    check(repeats == U(p.prefix == n));
    for (U i = n; i < p.capacity; ++i) write(b, i, 1, false);
    check(evaluated == p.slots());
    for (U j = 0; j < b; ++j)
        for (U i = 0; i < p.capacity; ++i)
            check(store.at(p.slot(j, i)) == 1 + base.slot(i < p.prefix ? 0 : j, i));
}

int main() {
    U cases = 0;
    for (U b : {1, 4, 8, 16})
        for (U n : {1, 2, 12, 17, 127, 128, 129, 256, 511, 512, 513, 768, 1152})
            for (U k : {1, 4})
                if (n + k <= 1153)
                    for (U cut : {0u, n / 2, n - 1, n}) {
                        test(b, n, k, cut);
                        ++cases;
                    }

    std::vector<U> ids{1, 2, 1, 2};
    kv::State a{&ids, 0, 1};
    for (kv::State other : {kv::State{&a, 0, 1}, kv::State{&ids, 1, 1}, kv::State{&ids, 0, 2}})
        check(kv::plan(ids, {a, other}, 2, 1).prefix == 0);
    for (U k : {0u, 1152u, UINT32_MAX}) {
        try {
            kv::plan(ids, {a, a}, 2, k);
            check(false);
        } catch (const std::invalid_argument&) {}
    }
    std::cout << cases << " schedules passed, including private generated slots and empty tails\n";
}
