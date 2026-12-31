#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace kv {
using U = std::uint32_t;

// The owner identifies an immutable reader (including adapters and KV format).
// Change generation on any state change. Each call starts with empty storage.
struct State {
    const void* owner;
    U origin;
    U generation;
};

struct Plan {
    U streams;
    U inputs;
    U capacity;
    U prefix;

    U slots() const { return prefix + streams * (capacity - prefix); }
    U packed() const { return (prefix << 16) | (capacity - prefix); }

    U slot(U stream, U pos) const {
        if (stream >= streams || pos >= capacity)
            throw std::out_of_range("KV coordinate");
        return pos < prefix ? pos : pos + stream * (capacity - prefix);
    }

    // Callback arguments are active streams, position, tile length and
    // whether to replicate the final logit row and first ID after this tile.
    template<class Emit>
    void prefill(Emit emit) const {
        for (U i = 0; i < prefix; i += 128) {
            U count = std::min(128u, prefix - i);
            emit(1u, i, count, i + count == inputs);
        }
        const U tile = 128 / streams;
        for (U i = prefix; i < inputs; i += tile)
            emit(streams, i, std::min(tile, inputs - i), false);
    }
};

// IDs are stream-major, with no padding. A mismatch ends sharing for the batch.
inline Plan plan(const std::vector<U>& ids, const std::vector<State>& state,
                 U inputs, U outputs, bool share = true) {
    if (state.empty() || state.size() > 16 || !inputs || inputs > 1152 ||
        !outputs || outputs > 1153 - inputs || ids.size() != state.size() * inputs)
        throw std::invalid_argument("unsupported KV shape");
    const auto streams = U(state.size());
    Plan p{streams, inputs, inputs + outputs - 1, 0};
    if (!share || streams == 1 || !state[0].owner) return p;
    for (const State& s : state)
        if (s.origin != 0 || s.owner != state[0].owner || s.generation != state[0].generation)
            return p;
    for (; p.prefix < inputs; ++p.prefix)
        for (U j = 1; j < streams; ++j)
            if (ids[p.prefix] != ids[j * inputs + p.prefix]) return p;
    return p;
}
} // namespace kv
