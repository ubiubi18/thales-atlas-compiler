// E2M1 coordinates in half units, before applying the common block scale.
#pragma once
#include <cstdint>

namespace difference {
constexpr int gaps[] = {0, 1, 2, 3, 4, 6, 8, 12};
struct Point { int x, y; };
constexpr Point marks[] = {
    {0,0}, {0,1}, {0,3}, {0,6}, {0,12}, {1,0}, {3,0}, {3,4},
    {4,3}, {4,4}, {4,5}, {4,6}, {4,12}, {5,4}, {6,0}, {6,4},
    {6,6}, {8,12}, {12,0}, {12,4}, {12,8}, {12,12}
};
constexpr int length = sizeof(marks) / sizeof(marks[0]);
static_assert(length == 22);
constexpr int value(int code) { return (code & 8 ? -1 : 1) * gaps[code & 7]; }

// Two selectors per packed byte, shared by every input pair.
struct alignas(64) Selectors {
    uint8_t first[256]{}, second[256]{};
    constexpr Selectors() {
        for (int c = 0; c < 256; ++c) {
            bool found = false;
            for (int i = 0; i < length && !found; ++i)
                for (int j = 0; j < length; ++j)
                    if (marks[i].x - marks[j].x == value(c & 15) &&
                        marks[i].y - marks[j].y == value(c >> 4)) {
                        first[c] = i;
                        second[c] = j;
                        found = true;
                        break;
                    }
            if (!found) throw "Uncovered FP4 pair";
        }
    }
};
static_assert(sizeof(Selectors) == 512);
inline constexpr Selectors indices{};
} // namespace difference
