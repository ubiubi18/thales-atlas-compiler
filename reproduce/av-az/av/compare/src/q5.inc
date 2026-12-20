// Excerpts from llama.cpp PR 33374, e68527f9bc0a2d117d67efec04fb65abff9ddf91.
// ggml authors and rjtokenring, MIT. See LICENSE.ggml. Only the non-DOTPROD paths are included.
struct block_q5_Kx8 {
    ggml_half d[8];              // super-block scale for quantized scales
    ggml_half dmin[8];           // super-block scale for quantized mins
    uint8_t   scales[96];        // scales and mins, quantized with 6 bits
    uint8_t   qh[QK_K * 8 / 8];  // high bits of 5-bit quants
    uint8_t   qs[QK_K * 8 / 2];  // low bits of 5-bit quants (in groups of 4)
};

static block_q5_Kx8 make_block_q5_Kx8(block_q5_K * in, unsigned int blck_size_interleave) {
    block_q5_Kx8 out;
    //Delta(scale) and dmin values of the eight Q5_K structures are copied onto the output interleaved structure
    for (int i = 0; i < 8; i++) {
        out.d[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
    }

    for (int i = 0; i < 8; i++) {
        out.dmin[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
    }

    const int end = QK_K * 4 / blck_size_interleave;

    // Interleave Q5_K quants by taking blck_size_interleave bytes at a time
    for (int i = 0; i < end; ++i) {
        int src_id     = i % 8;
        int src_offset = (i / 8) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        memcpy(&out.qs[dst_offset], &in[src_id].qs[src_offset], blck_size_interleave);
    }

    // Repeat for high bits with the same chunk size, since
    // the high bits are interleaved in Q5_K and the index is
    // qh_idx = (qs_idx % 32);
    // qh_val = qh[qh_idx] >> (qs_idx / 32);
    for (int i = 0; i < end / 4; ++i) {
        int src_id     = i % 8;
        int src_offset = (i / 8) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        memcpy(&out.qh[dst_offset], &in[src_id].qh[src_offset], blck_size_interleave);
    }

    // The below logic is copied over from Q4_K
    // The point is to unpack all the scales and mins for each sub block every time we load 12 bytes.
    // Currently the Q5_K structure has 8 scales and 8 mins packed in 12 bytes ( 6 bits for each value)
    // The output Q5_Kx8 structure has 96 bytes
    // Every 12 byte is packed such that it contains scales and mins for corresponding sub blocks from Q5_K structure
    // For eg - First 12 bytes contains 8 scales and 8 mins - each of first sub block from different Q5_K structures
    uint8_t s[8], m[8];

    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) {
            s[j] = in[j].scales[i] & 63;
            m[j] = in[j].scales[i + 4] & 63;
        }

        out.scales[i * 12]      = (s[0] & 63) + ((s[4] & 48) << 2);
        out.scales[i * 12 + 1]  = (s[1] & 63) + ((s[5] & 48) << 2);
        out.scales[i * 12 + 2]  = (s[2] & 63) + ((s[6] & 48) << 2);
        out.scales[i * 12 + 3]  = (s[3] & 63) + ((s[7] & 48) << 2);
        out.scales[i * 12 + 4]  = (m[0] & 63) + ((m[4] & 48) << 2);
        out.scales[i * 12 + 5]  = (m[1] & 63) + ((m[5] & 48) << 2);
        out.scales[i * 12 + 6]  = (m[2] & 63) + ((m[6] & 48) << 2);
        out.scales[i * 12 + 7]  = (m[3] & 63) + ((m[7] & 48) << 2);
        out.scales[i * 12 + 8]  = (s[4] & 15) + ((m[4] & 15) << 4);
        out.scales[i * 12 + 9]  = (s[5] & 15) + ((m[5] & 15) << 4);
        out.scales[i * 12 + 10] = (s[6] & 15) + ((m[6] & 15) << 4);
        out.scales[i * 12 + 11] = (s[7] & 15) + ((m[7] & 15) << 4);
    }

    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) {
            s[j] = ((in[j].scales[i] & 192) >> 2) | (in[j].scales[i + 8] & 15);
            m[j] = ((in[j].scales[i + 4] & 192) >> 2) | ((in[j].scales[i + 8] & 240) >> 4);
        }

        out.scales[i * 12 + 48] = (s[0] & 63) + ((s[4] & 48) << 2);
        out.scales[i * 12 + 49] = (s[1] & 63) + ((s[5] & 48) << 2);
        out.scales[i * 12 + 50] = (s[2] & 63) + ((s[6] & 48) << 2);
        out.scales[i * 12 + 51] = (s[3] & 63) + ((s[7] & 48) << 2);
        out.scales[i * 12 + 52] = (m[0] & 63) + ((m[4] & 48) << 2);
        out.scales[i * 12 + 53] = (m[1] & 63) + ((m[5] & 48) << 2);
        out.scales[i * 12 + 54] = (m[2] & 63) + ((m[6] & 48) << 2);
        out.scales[i * 12 + 55] = (m[3] & 63) + ((m[7] & 48) << 2);
        out.scales[i * 12 + 56] = (s[4] & 15) + ((m[4] & 15) << 4);
        out.scales[i * 12 + 57] = (s[5] & 15) + ((m[5] & 15) << 4);
        out.scales[i * 12 + 58] = (s[6] & 15) + ((m[6] & 15) << 4);
        out.scales[i * 12 + 59] = (s[7] & 15) + ((m[7] & 15) << 4);
    }

    return out;
}

static inline void decode_q_Kx8_6bit_scales(const uint8_t * scales_in, int16x8_t * out_mins, int8_t * out_scales) {
    constexpr uint32_t kmask1 = 0x3f3f3f3f;
    constexpr uint32_t kmask2 = 0x0f0f0f0f;
    constexpr uint32_t kmask3 = 0x03030303;
    constexpr uint8_t  scales_size = 12;

    uint32_t sm[3];
    memcpy(sm, scales_in, scales_size);

    const uint32_t   mins_0_3 = sm[1] & kmask1;
    const uint32_t   mins_4_7 = ((sm[2] >> 4) & kmask2) | (((sm[1] >> 6) & kmask3) << 4);
    const uint32x2_t mins_u32 = { mins_0_3, mins_4_7 };

    *out_mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins_u32)));

    uint32_t scales_u32[2];
    scales_u32[0] = sm[0] & kmask1;
    scales_u32[1] = (sm[2] & kmask2) | (((sm[0] >> 6) & kmask3) << 4);
    memcpy(out_scales, scales_u32, 8);
}

static inline void ggml_mla_2x8_s16(int16x8_t * acc, int8x16_t w, int8x16_t a) {
    acc[0] = vmlal_s8(acc[0], vget_low_s8(w), vget_low_s8(a));
    acc[1] = vmlal_high_s8(acc[1], w, a);
}

static inline void ggml_q5_Kx8_unpack_2x(const uint8_t * qs,
                                         const uint8_t * qh,
                                         int8x16_t       sh_lo,
                                         int8x16_t       sh_hi,
                                         int8x16_t *     w) {
    const uint8x16_t m01 = vdupq_n_u8(0x01);
    const uint8x16_t m10 = vdupq_n_u8(0x10);
    const uint8x16_t l0  = vld1q_u8(qs);
    const uint8x16_t l1  = vld1q_u8(qs + 64);
    const uint8x16_t h0  = vld1q_u8(qh);
    const uint8x16_t h1  = vld1q_u8(qh + 64);

    w[0] = vreinterpretq_s8_u8(vsliq_n_u8(l0, vandq_u8(vshlq_u8(h0, sh_lo), m01), 4));
    w[1] = vreinterpretq_s8_u8(vsliq_n_u8(l1, vandq_u8(vshlq_u8(h1, sh_lo), m01), 4));
    w[2] = vreinterpretq_s8_u8(vsriq_n_u8(vandq_u8(vshlq_u8(h0, sh_hi), m10), l0, 4));
    w[3] = vreinterpretq_s8_u8(vsriq_n_u8(vandq_u8(vshlq_u8(h1, sh_hi), m10), l1, 4));
}

static inline void ggml_q_Kx8_scales_mins(const uint8_t * scales_in, int16_t scales[8][8], int16_t mins[8][8]) {
    for (int sb = 0; sb < 8; sb++) {
        int16x8_t m;
        int8_t    sc[8];

        decode_q_Kx8_6bit_scales(scales_in + 12 * sb, &m, sc);
        vst1q_s16(mins[sb], m);
        vst1q_s16(scales[sb], vmovl_s8(vld1_s8(sc)));
    }
}

static inline int16x8_t ggml_dot16_2x_s16(int8x16_t w0, int8x16_t w1, int8x16_t a0, int8x16_t a1) {
    int16x8_t p[2] = { vmull_s8(vget_low_s8(w0), vget_low_s8(a0)), vmull_high_s8(w0, a0) };

    ggml_mla_2x8_s16(p, w1, a1);
    return vpaddq_s16(p[0], p[1]);
}

static inline void ggml_mla_4x_s32(int32x4_t * acc, int16x8_t s01, int16x8_t s23, int16x8_t scales) {
    const int16x8_t sums = vpaddq_s16(s01, s23);

    acc[0] = vmlal_s16(acc[0], vget_low_s16(sums), vget_low_s16(scales));
    acc[1] = vmlal_high_s16(acc[1], sums, scales);
}

void ggml_gemv_q5_K_8x8_q8_K(int                        n,
                             float * GGML_RESTRICT      s,
                             size_t                     bs,
                             const void * GGML_RESTRICT vx,
                             const void * GGML_RESTRICT vy,
                             int                        nr,
                             int                        nc) {
    constexpr int qk = QK_K;
    const int     nb = n / qk;

    constexpr int ncols_interleaved = 8;
    constexpr int blocklen          = 8;

    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__ARM_FEATURE_DOTPROD)
    // No dotprod: same scheme as ggml_gemv_q6_K_8x8_q8_K with the weights as 0..31 (8 * 31 * 127 < 32767).
    // The mins are applied through the sums of 32 activations.
    const block_q8_K * GGML_RESTRICT a_ptr = (const block_q8_K *) vy;

    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q5_Kx8 * GGML_RESTRICT b_ptr = (const block_q5_Kx8 *) vx + (x * nb);

        float32x4_t acc_f32[2] = { vdupq_n_f32(0), vdupq_n_f32(0) };

        for (int b = 0; b < nb; b++) {
            int16_t scales[8][8];
            int16_t mins[8][8];
            int16_t bsums[8];
            ggml_q_Kx8_scales_mins(b_ptr[b].scales, scales, mins);
            vst1q_s16(bsums, vpaddq_s16(vld1q_s16(a_ptr[b].bsums), vld1q_s16(a_ptr[b].bsums + 8)));

            // 2 lanes per column, 1 lane per column
            int32x4_t acc[4]     = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
            int32x4_t acc_min[2] = { vdupq_n_s32(0), vdupq_n_s32(0) };

            for (int sb = 0; sb < 8; sb++) {
                const int16x8_t mn = vld1q_s16(mins[sb]);
                acc_min[0]         = vmlal_n_s16(acc_min[0], vget_low_s16(mn), bsums[sb]);
                acc_min[1]         = vmlal_high_n_s16(acc_min[1], mn, bsums[sb]);
            }

            for (int k = 0; k < 8; k++) {
                // 16 weights of sub-block sb in the low nibbles, 16 of sub-block sb + 1 in the high nibbles
                const int       sb    = k & ~1;
                const uint8_t * qs    = b_ptr[b].qs + 128 * k;
                const uint8_t * qh    = b_ptr[b].qh + 128 * (k & 1);
                const int8x16_t sh_lo = vdupq_n_s8(-sb);
                const int8x16_t sh_hi = vdupq_n_s8(3 - sb);
                const int8_t *  qa    = a_ptr[b].qs + 32 * sb + 16 * (k & 1);
                const int8x16_t al0   = (int8x16_t) vld1q_dup_s64((const int64_t *) qa);
                const int8x16_t al1   = (int8x16_t) vld1q_dup_s64((const int64_t *) (qa + 8));
                const int8x16_t ah0   = (int8x16_t) vld1q_dup_s64((const int64_t *) (qa + 32));
                const int8x16_t ah1   = (int8x16_t) vld1q_dup_s64((const int64_t *) (qa + 40));
                const int16x8_t sl    = vld1q_s16(scales[sb]);
                const int16x8_t sh    = vld1q_s16(scales[sb + 1]);

                int8x16_t w[4][4];
                int16x8_t lo[4];
                int16x8_t hi[4];

                for (int p = 0; p < 4; p++) {
                    ggml_q5_Kx8_unpack_2x(qs + 16 * p, qh + 16 * p, sh_lo, sh_hi, w[p]);
                    lo[p] = ggml_dot16_2x_s16(w[p][0], w[p][1], al0, al1);
                    hi[p] = ggml_dot16_2x_s16(w[p][2], w[p][3], ah0, ah1);
                }
                ggml_mla_4x_s32(&acc[0], lo[0], lo[1], vzip1q_s16(sl, sl));
                ggml_mla_4x_s32(&acc[2], lo[2], lo[3], vzip2q_s16(sl, sl));
                ggml_mla_4x_s32(&acc[0], hi[0], hi[1], vzip1q_s16(sh, sh));
                ggml_mla_4x_s32(&acc[2], hi[2], hi[3], vzip2q_s16(sh, sh));
            }

            const float32x4_t ad = vdupq_n_f32(a_ptr[b].d);
            const float32x4_t d0 = vcvt_f32_f16(vld1_f16((const __fp16 *) b_ptr[b].d));
            const float32x4_t d1 = vcvt_f32_f16(vld1_f16((const __fp16 *) b_ptr[b].d + 4));
            const float32x4_t m0 = vcvt_f32_f16(vld1_f16((const __fp16 *) b_ptr[b].dmin));
            const float32x4_t m1 = vcvt_f32_f16(vld1_f16((const __fp16 *) b_ptr[b].dmin + 4));

            acc_f32[0] = vfmaq_f32(acc_f32[0], vcvtq_f32_s32(vpaddq_s32(acc[0], acc[1])), vmulq_f32(d0, ad));
            acc_f32[1] = vfmaq_f32(acc_f32[1], vcvtq_f32_s32(vpaddq_s32(acc[2], acc[3])), vmulq_f32(d1, ad));
            acc_f32[0] = vfmsq_f32(acc_f32[0], vcvtq_f32_s32(acc_min[0]), vmulq_f32(m0, ad));
            acc_f32[1] = vfmsq_f32(acc_f32[1], vcvtq_f32_s32(acc_min[1]), vmulq_f32(m1, ad));
        }

        vst1q_f32(s + x * ncols_interleaved, acc_f32[0]);
        vst1q_f32(s + x * ncols_interleaved + 4, acc_f32[1]);
    }
    return;
#endif  // defined(__aarch64__) && defined(__ARM_NEON) && !defined(__ARM_FEATURE_DOTPROD)
}

void ggml_gemm_q5_K_8x8_q8_K(int                        n,
                             float * GGML_RESTRICT      s,
                             size_t                     bs,
                             const void * GGML_RESTRICT vx,
                             const void * GGML_RESTRICT vy,
                             int                        nr,
                             int                        nc) {
    constexpr int qk = QK_K;
    const int     nb = n / qk;

    constexpr int ncols_interleaved = 8;
    constexpr int blocklen          = 8;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__ARM_FEATURE_DOTPROD)
    // No dotprod: same scheme as ggml_gemv_q5_K_8x8_q8_K, the weights are unpacked once for the 4 rows.
    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * GGML_RESTRICT a_ptr = (const block_q8_Kx4 *) vy + (y * nb);

        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q5_Kx8 * GGML_RESTRICT b_ptr = (const block_q5_Kx8 *) vx + (x * nb);

            float32x4_t acc_f32[4][2];
            for (int m = 0; m < 4; m++) {
                acc_f32[m][0] = vdupq_n_f32(0);
                acc_f32[m][1] = vdupq_n_f32(0);
            }

            for (int b = 0; b < nb; b++) {
                int16_t scales[8][8];
                int16_t mins[8][8];
                // sums of 32 activations: bsums[q][2 * m + i] for row m and sub-block 2 * q + i
                int16_t bsums[4][8];
                ggml_q_Kx8_scales_mins(b_ptr[b].scales, scales, mins);
                for (int q = 0; q < 4; q++) {
                    vst1q_s16(bsums[q],
                              vpaddq_s16(vld1q_s16(a_ptr[b].bsums + 16 * q), vld1q_s16(a_ptr[b].bsums + 16 * q + 8)));
                }

                // 4 columns at a time, so that the int32 accumulators of the 4 rows stay in registers
                for (int h = 0; h < 2; h++) {
                    // 2 lanes per column, 1 lane per column
                    int32x4_t acc[4][2];
                    int32x4_t acc_min[4];
                    for (int m = 0; m < 4; m++) {
                        acc[m][0]  = vdupq_n_s32(0);
                        acc[m][1]  = vdupq_n_s32(0);
                        acc_min[m] = vdupq_n_s32(0);
                    }

                    for (int sb = 0; sb < 8; sb++) {
                        const int16x4_t mn = vld1_s16(mins[sb] + 4 * h);
                        for (int m = 0; m < 4; m++) {
                            acc_min[m] = vmlal_n_s16(acc_min[m], mn, bsums[sb >> 1][2 * m + (sb & 1)]);
                        }
                    }

                    for (int k = 0; k < 8; k++) {
                        // 16 weights of sub-block sb in the low nibbles, 16 of sub-block sb + 1 in the high nibbles
                        const int       sb    = k & ~1;
                        const uint8_t * qs    = b_ptr[b].qs + 128 * k + 32 * h;
                        const uint8_t * qh    = b_ptr[b].qh + 128 * (k & 1) + 32 * h;
                        const int8x16_t sh_lo = vdupq_n_s8(-sb);
                        const int8x16_t sh_hi = vdupq_n_s8(3 - sb);
                        const int16x4_t sl4   = vld1_s16(scales[sb] + 4 * h);
                        const int16x4_t sh4   = vld1_s16(scales[sb + 1] + 4 * h);
                        const int16x8_t sl    = vzip1q_s16(vcombine_s16(sl4, sl4), vcombine_s16(sl4, sl4));
                        const int16x8_t sh    = vzip1q_s16(vcombine_s16(sh4, sh4), vcombine_s16(sh4, sh4));

                        int8x16_t w[2][4];
                        ggml_q5_Kx8_unpack_2x(qs, qh, sh_lo, sh_hi, w[0]);
                        ggml_q5_Kx8_unpack_2x(qs + 16, qh + 16, sh_lo, sh_hi, w[1]);

                        for (int m = 0; m < 4; m++) {
                            // 8 activations of row m, twice
                            const int64_t * qa  = (const int64_t *) (a_ptr[b].qs + 128 * sb + 64 * (k & 1) + 8 * m);
                            const int8x16_t al0 = (int8x16_t) vld1q_dup_s64(qa);
                            const int8x16_t al1 = (int8x16_t) vld1q_dup_s64(qa + 4);
                            const int8x16_t ah0 = (int8x16_t) vld1q_dup_s64(qa + 16);
                            const int8x16_t ah1 = (int8x16_t) vld1q_dup_s64(qa + 20);

                            ggml_mla_4x_s32(acc[m], ggml_dot16_2x_s16(w[0][0], w[0][1], al0, al1),
                                            ggml_dot16_2x_s16(w[1][0], w[1][1], al0, al1), sl);
                            ggml_mla_4x_s32(acc[m], ggml_dot16_2x_s16(w[0][2], w[0][3], ah0, ah1),
                                            ggml_dot16_2x_s16(w[1][2], w[1][3], ah0, ah1), sh);
                        }
                    }

                    const float32x4_t bd = vcvt_f32_f16(vld1_f16((const __fp16 *) b_ptr[b].d + 4 * h));
                    const float32x4_t bm = vcvt_f32_f16(vld1_f16((const __fp16 *) b_ptr[b].dmin + 4 * h));
                    for (int m = 0; m < 4; m++) {
                        acc_f32[m][h] = vfmaq_f32(acc_f32[m][h], vcvtq_f32_s32(vpaddq_s32(acc[m][0], acc[m][1])),
                                                  vmulq_n_f32(bd, a_ptr[b].d[m]));
                        acc_f32[m][h] =
                            vfmsq_f32(acc_f32[m][h], vcvtq_f32_s32(acc_min[m]), vmulq_n_f32(bm, a_ptr[b].d[m]));
                    }
                }
            }

            for (int m = 0; m < 4; m++) {
                vst1q_f32(s + (y * 4 + m) * bs + x * ncols_interleaved, acc_f32[m][0]);
                vst1q_f32(s + (y * 4 + m) * bs + x * ncols_interleaved + 4, acc_f32[m][1]);
            }
        }
    }
    return;
#endif  // defined(__aarch64__) && defined(__ARM_NEON) && !defined(__ARM_FEATURE_DOTPROD)
}
