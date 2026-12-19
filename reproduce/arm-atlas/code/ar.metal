// AN byte transformer, FP32. Inputs are time-major. Each SIMD group has 32 lanes.
#include <metal_stdlib>
using namespace metal;

// p holds the batch, first position, whether this is the embedding step and a spare.
kernel void norm64(constant uint4 &p [[buffer(0)]], device const uchar *ids [[buffer(1)]], device const float2 *tok [[buffer(2)]],
                   device const float2 *pos [[buffer(3)]], device const float2 *gain [[buffer(4)]], device float2 *h [[buffer(5)]],
                   device const float2 *residual [[buffer(6)]], device float2 *out [[buffer(7)]],
                   uint2 tid [[thread_position_in_grid]]) {
    uint i = tid.y * 32 + tid.x;
    uint t = p.y + tid.y / p.x;
    float2 v;
    if (p.z) v = tok[uint(ids[p.y * p.x + tid.y]) * 32 + tid.x] + pos[t * 32 + tid.x];
    else v = h[i] + residual[i];
    h[i] = v;
    float scale = rsqrt(simd_sum(dot(v, v)) / 64.0f + 1e-5f);
    out[i] = v * scale * gain[tid.x];
}

// p holds input width, output width. Each SIMD group computes four dense outputs.
kernel void dense4(constant uint4 &p [[buffer(0)]], device const float2 *x [[buffer(1)]], device const float2 *w [[buffer(2)]],
                   device float4 *y [[buffer(3)]], uint2 tid [[thread_position_in_grid]]) {
    uint row = tid.y % (p.y / 4) * 4;
    uint token = tid.y / (p.y / 4);
    uint n = p.x / 2;
    float4 a = 0;
    for (uint j = tid.x; j < n; j += 32) {
        float2 v = x[token * n + j];
        uint i = row * n + j;
        a += float4(dot(v, w[i]), dot(v, w[i+n]), dot(v, w[i+2*n]), dot(v, w[i+3*n]));
    }
    a = simd_sum(a);
    if (!tid.x) y[tid.y] = a;
}

// The same tile order and coefficients are used in both packed kernels. In
// select_first each output selects an axis before taking its dot product.
// In project_first two scalar projections feed all 16 output accumulators.
template<bool share>
inline void tile(uint4 p, device const float2 *x, device const float4 *coef,
                 device const uint *tags, constant float2 *axes, device float4 *y, uint2 tid) {
    uint n = p.x / 2;
    uint groups = p.y / 16;
    uint token = tid.y / groups;
    uint group = tid.y % groups;
    float4 acc[4] = {0, 0, 0, 0};
    for (uint j = tid.x; j < n; j += 32) {
        float2 v = x[token * n + j];
        uint i = group * n + j;
        uint tag = tags[i];
        float2 a = axes[tag >> 16], b = axes[(tag >> 16) + 4];
        float u = dot(a,v), z = dot(b,v);
        #pragma unroll
        for (uint k = 0; k < 4; k++) {
            bool4 mask = ((tag >> (4*k)) & uint4(1,2,4,8)) != 0;
            float4 value;
            if (share) value = select(float4(u), float4(z), mask);
            else value = select(float4(a.x), float4(b.x), mask) * v.x
                       + select(float4(a.y), float4(b.y), mask) * v.y;
            acc[k] += value * coef[4*i+k];
        }
    }
    #pragma unroll
    for (uint k = 0; k < 4; k++) {
        float4 result = simd_sum(acc[k]);
        if (!tid.x) y[4*tid.y+k] = result;
    }
}

kernel void select_first(constant uint4 &p [[buffer(0)]], device const float2 *x [[buffer(1)]], device const float4 *coef [[buffer(2)]],
                         device const uint *tags [[buffer(3)]], constant float2 *axes [[buffer(4)]], device float4 *y [[buffer(5)]],
                         uint2 tid [[thread_position_in_grid]]) {
    tile<false>(p,x,coef,tags,axes,y,tid);
}

kernel void project_first(constant uint4 &p [[buffer(0)]], device const float2 *x [[buffer(1)]], device const float4 *coef [[buffer(2)]],
                          device const uint *tags [[buffer(3)]], constant float2 *axes [[buffer(4)]], device float4 *y [[buffer(5)]],
                          uint2 tid [[thread_position_in_grid]]) {
    tile<true>(p,x,coef,tags,axes,y,tid);
}

kernel void relu4(constant uint4 &p [[buffer(0)]], device float4 *x [[buffer(1)]], uint2 tid [[thread_position_in_grid]]) {
    uint i = tid.y * 32 + tid.x;
    x[i] = max(x[i], 0.0f);
}

// One SIMD group per head. The four head vectors each have 16 features.
// p holds batch size and the time offset into the persistent key/value buffer.
kernel void attend(constant uint4 &p [[buffer(0)]], device const float4 *qkv [[buffer(1)]], device float4 *mixed [[buffer(2)]],
                   uint2 tid [[thread_position_in_grid]]) {
    uint row = tid.y / 4, head = tid.y % 4;
    uint t = p.y + row / p.x;
    uint lane = tid.x;
    uint qi = (row + p.y * p.x) * 48 + 4*head;
    float score[2];
    float peak = -INFINITY;
    for (uint part = 0; part < 2; part++) {
        uint j = part * 32 + lane;
        float s = -INFINITY;
        if (j <= t) {
            uint ki = (j * p.x + row % p.x) * 48 + 16 + 4*head;
            s = 0;
            for (uint k = 0; k < 4; k++) s += dot(qkv[qi+k], qkv[ki+k]);
            s *= 0.25f;
        }
        score[part] = s;
        peak = max(peak, s);
    }
    peak = simd_max(peak);
    float4 values[4] = {0,0,0,0};
    float total = 0;
    for (uint part = 0; part < 2; part++) {
        uint j = part*32 + lane;
        if (j <= t) {
            float weight = exp(score[part] - peak);
            total += weight;
            uint vi = (j * p.x + row % p.x)*48 + 32 + 4*head;
            for (uint k = 0; k < 4; k++) values[k] += weight*qkv[vi+k];
        }
    }
    total = simd_sum(total);
    for (uint k = 0; k < 4; k++) {
        float4 z = simd_sum(values[k]);
        if (!lane) mixed[4*tid.y+k] = z / total;
    }
}

// One SIMD group per sequence. Resolve ties with the smallest byte ID.
kernel void advance(constant uint4 &p [[buffer(0)]], device const float *logits [[buffer(1)]], device uchar *ids [[buffer(2)]],
                    uint2 tid [[thread_position_in_grid]]) {
    uint offset = p.x * p.y + tid.y;
    float best = -INFINITY;
    uint id = 0;
    for (uint i = tid.x; i < 256; i += 32) {
        float v = logits[256*offset+i];
        if (v > best) { best = v; id = i; }
    }
    float high = simd_max(best);
    uint next = simd_min(best == high ? id : 256u);
    if (!tid.x) ids[offset+p.x] = uchar(next);
}

// Narrower output tiles expose more parallel work during autoregressive decoding.
kernel void dense1(constant uint4 &p [[buffer(0)]], device const float2 *x [[buffer(1)]],
                   device const float2 *w [[buffer(2)]], device float *y [[buffer(3)]],
                   uint2 tid [[thread_position_in_grid]]) {
    uint n = p.x/2, token = tid.y / p.y, row = tid.y % p.y;
    float a = 0;
    for (uint j=tid.x; j<n; j+=32) a += dot(x[token*n+j], w[row*n+j]);
    a = simd_sum(a);
    if (!tid.x) y[tid.y] = a;
}

kernel void project4(constant uint4 &p [[buffer(0)]], device const float2 *x [[buffer(1)]],
                     device const float4 *coef [[buffer(2)]], device const uint *tags [[buffer(3)]],
                     constant float2 *axes [[buffer(4)]], device float4 *y [[buffer(5)]],
                     uint2 tid [[thread_position_in_grid]]) {
    uint n = p.x/2, token = tid.y/(p.y/4), group = tid.y%(p.y/4);
    float4 a = 0;
    for (uint j=tid.x; j<n; j+=32) {
        float2 v = x[token*n+j];
        uint tag = tags[(group/4)*n+j];
        uint frame = tag >> 16;
        float u = dot(axes[frame], v), z = dot(axes[frame+4], v);
        bool4 mask = ((tag >> (4*(group%4))) & uint4(1,2,4,8)) != 0;
        a += select(float4(u), float4(z), mask) * coef[group*n+j];
    }
    a = simd_sum(a);
    if (!tid.x) y[tid.y] = a;
}
