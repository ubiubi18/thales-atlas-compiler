// A device owns 16 or 32 query heads and one KV head per four query heads.
// Buffers are [physical slot][local head][128]. Scores use tile-local rows.
using U = unsigned;
using I64 = long long;
using U64 = unsigned long long;
static_assert(sizeof(int) == 4 && sizeof(I64) == 8, "integer widths");

#if defined(__clang__) && defined(__CUDA__) && defined(KV_NVPTX)
#define ENTRY extern "C" __attribute__((global))
#define DEVICE __attribute__((device,always_inline)) inline
#define SHARED __attribute__((shared))
#define TX __nvvm_read_ptx_sreg_tid_x()
#define BX __nvvm_read_ptx_sreg_ctaid_x()
#define BY __nvvm_read_ptx_sreg_ctaid_y()
#define BZ __nvvm_read_ptx_sreg_ctaid_z()
#define XOR_LANE(v, m) __nvvm_shfl_sync_bfly_i32(0xffffffffu, v, m, 31)
#define FLAG(p, x) __nvvm_atom_or_gen_i((int*)(p), x)
#else
#define ENTRY extern "C" __global__
#define DEVICE __device__ __forceinline__
#define SHARED __shared__
#define TX threadIdx.x
#define BX blockIdx.x
#define BY blockIdx.y
#define BZ blockIdx.z
#define XOR_LANE(v, m) __shfl_xor_sync(0xffffffffu, v, m)
#define FLAG(p, x) atomicOr(p, U(x))
#endif

DEVICE U slot(U pos, U stream, U layout) {
    return pos < (layout >> 16) ? pos : pos + stream * (layout & 65535u);
}

DEVICE int shift_nearest(I64 x, U bits) {
    U64 magnitude = x < 0 ? 0ull - U64(x) : U64(x);
    int q = int((magnitude + (1ull << (bits - 1))) >> bits);
    return x < 0 ? -q : q;
}

// Restoring division avoids reciprocal instructions. Never return an unchecked
// result on denominator zero or overflow. INT_MIN is outside the value domain.
DEVICE int quotient(I64 x, U d, U* error) {
    U64 v = (x < 0 ? 0ull - U64(x) : U64(x)) + (d >> 1);
    U q = 0;
    #pragma unroll 1
    for (int bit = 30; bit >= 0; --bit) {
        U64 step = U64(d) << bit;
        if (v >= step) {
            v -= step;
            q |= 1u << bit;
        }
    }
    if (v >= d) {
        FLAG(error, 1);
        return 0;
    }
    return x < 0 ? -int(q) : int(q);
}

DEVICE int warp_sum(int x) {
    #pragma unroll
    for (int mask = 16; mask; mask >>= 1) x += XOR_LANE(x, mask);
    return x;
}

DEVICE int warp_max(int x) {
    #pragma unroll
    for (int mask = 16; mask; mask >>= 1) {
        int y = XOR_LANE(x, mask);
        x = x > y ? x : y;
    }
    return x;
}

// Four warps per block. Every participating lane rounds its four products
// together before the warp reduction, just as in the integer Metal reader.
ENTRY void kv_scores(const int* q, const int* k, int* z, U* error,
                     U layout, U log_heads, U start, U count) {
    const U lane = TX & 31, key = BX * 4 + (TX >> 5);
    const U row = BY >> log_heads, h = BY & ((1u << log_heads) - 1);
    const U pos = start + row;
    if (key > pos) return;
    U qa = ((slot(pos, BZ, layout) << log_heads) + h) * 128 + lane * 4;
    U ka = ((slot(key, BZ, layout) << (log_heads-2)) + (h >> 2)) * 128 + lane * 4;
    I64 dot = 0;
    #pragma unroll
    for (U j = 0; j < 4; ++j) {
        int a = q[qa+j], b = k[ka+j];
        if (a < -65535 || a > 65535 || b < -131071 || b > 131071) {
            FLAG(error, 2);
            a = b = 0;
        }
        dot += I64(a) * b;
    }
    int sum = warp_sum(shift_nearest(dot, 13));
    U idx = ((BZ * count) << log_heads) + BY;
    if (lane == 0) z[idx * (start + count) + key] = shift_nearest(I64(sum) * 11585, 20);
}

template<U Warps>
DEVICE void attend(const int* z, const int* values, const int* table, int* out,
                   U* error, U layout, U log_heads, U start, U count) {
    SHARED U mass[1152];
    SHARED int partial[Warps];
    SHARED I64 sums[Warps][128];
    const U t = TX, lane = t & 31, warp = t >> 5;
    const U length = start + BY + 1;
    const U idx = (((BZ * count) + BY) << log_heads) + BX;
    const int* row = z + idx * (start + count);
    int m = -2147483647;
    for (U i = t; i < length; i += 32*Warps)
        m = m > row[i] ? m : row[i];
    m = warp_max(m);
    if (!lane) partial[warp] = m;
    __syncthreads();
    m = warp_max(partial[lane & (Warps-1)]);
    __syncthreads();

    int d = 0;
    for (U i = t; i < length; i += 32*Warps) {
        U index = (U(m) - U(row[i]) + 2u) >> 2;
        int w = table[index < 18432u ? index : 18432u];
        mass[i] = U(w);
        d += w;
    }
    d = warp_sum(d);
    if (!lane) partial[warp] = d;
    __syncthreads();

    I64 acc[4] = {};
    for (U i = warp; i < length; i += Warps) {
        U base = ((slot(i, BZ, layout) << (log_heads-2)) + (BX >> 2)) * 128 + lane * 4;
        #pragma unroll
        for (U j = 0; j < 4; ++j) {
            int v = values[base+j];
            if (v < -2147483647) FLAG(error, 4);
            acc[j] += I64(v) * mass[i];
        }
    }
    #pragma unroll
    for (U j = 0; j < 4; ++j) sums[warp][lane*4+j] = acc[j];
    __syncthreads();
    if (t < 128) {
        U total_mass = 0;
        I64 total = 0;
        #pragma unroll
        for (U g = 0; g < Warps; ++g) {
            total_mass += U(partial[g]);
            total += sums[g][t];
        }
        U dest = ((slot(length-1, BZ, layout) << log_heads) + BX) * 128 + t;
        out[dest] = quotient(total, total_mass, error);
    }
}

#define ATTEND(NAME,N) ENTRY void NAME(const int* z, const int* v, const int* table, \
    int* y, U* error, U layout, U log_heads, U start, U count) { \
    attend<N>(z, v, table, y, error, layout, log_heads, start, count); }
ATTEND(kv_attend4,4)
ATTEND(kv_attend8,8)

// Only for an entirely common input, after a vocabulary row has been selected.
ENTRY void kv_repeat(int* logits, U* ids) {
    const U i = BX * 128 + TX;
    logits[(BY+1)*151936+i] = logits[i];
    if (!i) ids[BY+1] = ids[0];
}
