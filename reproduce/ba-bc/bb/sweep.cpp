// SPDX-License-Identifier: MIT
// One exact coordinate update per input channel, parallel across output rows.
// q, error and gradient have shape (channels, rows). Scales may be negative.
#include <arm_neon.h>
#include <cmath>

extern "C" int update(int n, int rows, int stride, const float* gram, const float* scale,
                      float* q, float* error, float* gradient) {
    if (n <= 0 || n > 64 || rows % 4 || stride < n) return 1;
    const auto zero = vdupq_n_f32(0.f), top = vdupq_n_f32(15.f);
    alignas(16) float delta[3072];
    if (rows <= 0 || rows > 3072) return 1;
    for (int i = 0; i < n; ++i) {
        const float h = gram[i * stride + i];
        if (!std::isfinite(h) || h < 0.f) return 2;
        if (h == 0.f) continue;
        for (int r = 0; r < rows; r += 4) {
            const int pos = i * rows + r;
            const auto s = vld1q_f32(scale + r);
            const auto old = vld1q_f32(q + pos);
            const auto step = vdivq_f32(vld1q_f32(gradient + pos), vmulq_n_f32(s,h));
            auto next = vrndnq_f32(vsubq_f32(old,step));
            next = vbslq_f32(vceqq_f32(s,zero),old,vmaxq_f32(zero,vminq_f32(top,next)));
            auto d = vmulq_f32(vsubq_f32(next,old),s);
            vst1q_f32(delta + r,d);
            vst1q_f32(error + pos,vaddq_f32(vld1q_f32(error + pos),d));
            vst1q_f32(q + pos,next);
        }
        for (int j = i + 1; j < n; ++j) {
            const float a = gram[i * stride + j];
            if (a == 0.f) continue;
            float* dst = gradient + j * rows;
            for (int r = 0; r < rows; r += 4)
                vst1q_f32(dst + r,vfmaq_n_f32(vld1q_f32(dst + r),vld1q_f32(delta + r),a));
        }
    }
    return 0;
}
