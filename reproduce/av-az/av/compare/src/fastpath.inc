// Excerpts from Marc Donovici, FastPath64, MIT (LICENSE.fastpath64).
// Patches 0001, 0002 and 0003, revision afc0825d4d08b2dbfaa9d9b493089793659e40f6.
struct block_iq4_xsx8 {
    ggml_half d[8];                       // super-block scales for 8 iq4_xs blocks
    uint16_t  scales_h[8];                // 2 high bits per sub-block scale, per row
    uint8_t   scales_l[8 * (QK_K / 64)];  // 4 low bits per sub-block scale, per row
    uint8_t   qs[8 * (QK_K / 2)];         // codebook indices for 8 iq4_xs blocks
};

static inline int q8_Kx4_offset(int e, int m) {
    const int g    = e / 64;
    const int r    = e % 64;
    const int half = (r >= 32) ? 128 : 0;
    const int rr   = (r >= 32) ? (r - 32) : r;
    return g * 256 + (rr / 8) * 32 + m * 8 + (rr % 8) + half;
}

static block_iq4_xsx8 make_block_iq4_xsx8(block_iq4_xs * in, unsigned int blck_size_interleave) {
    block_iq4_xsx8 out;

    // iq4_xs carries a single super-block scale plus 6-bit sub-block scales split across
    // scales_h (2 bits) and scales_l (4 bits). Those stay in their source encoding here and
    // are decoded in the kernel; the interleaved block has no spare room to pre-decode them.
    for (int i = 0; i < 8; i++) {
        out.d[i] = in[i].d;
    }

    for (int i = 0; i < 8; i++) {
        out.scales_h[i] = in[i].scales_h;
    }

    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < QK_K / 64; j++) {
            out.scales_l[i * (QK_K / 64) + j] = in[i].scales_l[j];
        }
    }

    const int end = QK_K * 4 / blck_size_interleave;

    // Interleave the quants by taking blck_size_interleave bytes at a time, round-robin over
    // the eight source rows - identical to the q4_K path, since both store QK_K/2 bytes a row.
    for (int i = 0; i < end; ++i) {
        int src_id = i % 8;
        int src_offset = (i / 8) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        // buffer large enough for the max interleave block size (8 bytes)
        uint64_t elems;
        memcpy(&elems, &in[src_id].qs[src_offset], blck_size_interleave);
        memcpy(&out.qs[dst_offset], &elems, blck_size_interleave);
    }

    return out;
}

void ggml_gemv_iq4_xs_8x8_q8_K(int                        n,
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

    UNUSED(bs);
    UNUSED(nr);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m4b     = vdupq_n_u8(0x0f);
    const int8x16_t  kvalues = vld1q_s8(kvalues_iq4nl);

    const block_q8_K * a_ptr = (const block_q8_K *) vy;

    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_iq4_xsx8 * b_ptr = (const block_iq4_xsx8 *) vx + (x * nb);

        float32x4_t sumf[2] = { vdupq_n_f32(0), vdupq_n_f32(0) };

        for (int l = 0; l < nb; l++) {
            int32x2_t acc_pair[4] = { vdup_n_s32(0), vdup_n_s32(0), vdup_n_s32(0), vdup_n_s32(0) };

            for (int sb = 0; sb < QK_K / 32; sb++) {
                // one 6-bit scale per (sub-block, column)
                int32_t sc[8];
                for (int j = 0; j < ncols_interleaved; j++) {
                    const int ls = ((b_ptr[l].scales_l[j * (QK_K / 64) + sb / 2] >> (4 * (sb % 2))) & 0xF) |
                                   (((b_ptr[l].scales_h[j] >> (2 * sb)) & 3) << 4);
                    sc[j] = ls - 32;
                }

                // activations for this sub-block, each 8-element run duplicated so one vdotq
                // serves both columns of a pair
                const int8_t * a_base = a_ptr[l].qs + sb * 32;
                const int8x16_t a_dup[4] = {
                    vcombine_s8(vld1_s8(a_base +  0), vld1_s8(a_base +  0)),
                    vcombine_s8(vld1_s8(a_base +  8), vld1_s8(a_base +  8)),
                    vcombine_s8(vld1_s8(a_base + 16), vld1_s8(a_base + 16)),
                    vcombine_s8(vld1_s8(a_base + 24), vld1_s8(a_base + 24)),
                };

                for (int cp = 0; cp < ncols_interleaved / 2; cp++) {
                    const uint8x16_t raw0 = vld1q_u8(b_ptr[l].qs + sb * 128 +      16 * cp);
                    const uint8x16_t raw1 = vld1q_u8(b_ptr[l].qs + sb * 128 + 64 + 16 * cp);

                    // local elements 0-7, 8-15 (low nibbles) then 16-23, 24-31 (high nibbles)
                    const int8x16_t w[4] = {
                        vqtbl1q_s8(kvalues, vandq_u8(raw0, m4b)),
                        vqtbl1q_s8(kvalues, vandq_u8(raw1, m4b)),
                        vqtbl1q_s8(kvalues, vshrq_n_u8(raw0, 4)),
                        vqtbl1q_s8(kvalues, vshrq_n_u8(raw1, 4)),
                    };

                    int32x4_t d = vdupq_n_s32(0);
                    for (int t = 0; t < 4; t++) {
                        d = vdotq_s32(d, w[t], a_dup[t]);
                    }

                    // d = [c0 lo, c0 hi, c1 lo, c1 hi] -> [c0, c1]
                    const int32x2_t pair = vpadd_s32(vget_low_s32(d), vget_high_s32(d));
                    const int32x2_t scl  = vcreate_s32(((uint64_t) (uint32_t) sc[2 * cp]) |
                                                       ((uint64_t) (uint32_t) sc[2 * cp + 1] << 32));
                    acc_pair[cp] = vmla_s32(acc_pair[cp], pair, scl);
                }
            }

            const int32x4_t acc_lo = vcombine_s32(acc_pair[0], acc_pair[1]);
            const int32x4_t acc_hi = vcombine_s32(acc_pair[2], acc_pair[3]);

            const float32x4_t a_d = vdupq_n_f32(a_ptr[l].d);
            const float32x4_t b_d_lo = vcvt_f32_f16(vld1_f16((const __fp16 *) (b_ptr[l].d + 0)));
            const float32x4_t b_d_hi = vcvt_f32_f16(vld1_f16((const __fp16 *) (b_ptr[l].d + 4)));

            sumf[0] = vmlaq_f32(sumf[0], vcvtq_f32_s32(acc_lo), vmulq_f32(b_d_lo, a_d));
            sumf[1] = vmlaq_f32(sumf[1], vcvtq_f32_s32(acc_hi), vmulq_f32(b_d_hi, a_d));
        }

        vst1q_f32(s + x * ncols_interleaved + 0, sumf[0]);
        vst1q_f32(s + x * ncols_interleaved + 4, sumf[1]);
    }
    return;
#endif  // defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    ggml_gemv_iq4_xs_8x8_q8_K_generic(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemm_iq4_xs_8x8_q8_K(int                        n,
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

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_MATMUL_INT8)
    constexpr int    q8_k_blocklen = 4;
    const uint8x16_t m4b           = vdupq_n_u8(0x0f);
    const int8x16_t  kvalues       = vld1q_s8(kvalues_iq4nl);

    float32x4_t acc_f32[8];

    for (int y = 0; y < nr / q8_k_blocklen; y++) {
        const block_q8_Kx4 * GGML_RESTRICT q8_ptr = (const block_q8_Kx4 *) vy + (y * nb);

        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_iq4_xsx8 * GGML_RESTRICT q4_ptr = (const block_iq4_xsx8 *) vx + (x * nb);

            for (int i = 0; i < 8; i++) {
                acc_f32[i] = vdupq_n_f32(0);
            }

            for (int b = 0; b < nb; b++) {
                int32x4_t acc[8];  // [cp] -> rows 01, [cp + 4] -> rows 23
                for (int i = 0; i < 8; i++) {
                    acc[i] = vdupq_n_s32(0);
                }

                for (int sb = 0; sb < QK_K / 32; sb++) {
                    int32_t sc[8];
                    for (int j = 0; j < ncols_interleaved; j++) {
                        const int ls = ((q4_ptr[b].scales_l[j * (QK_K / 64) + sb / 2] >> (4 * (sb % 2))) & 0xF) |
                                       (((q4_ptr[b].scales_h[j] >> (2 * sb)) & 3) << 4);
                        sc[j] = ls - 32;
                    }

                    const int8_t * q8_base = q8_ptr[b].qs + (sb / 2) * 256 + (sb % 2) * 128;

                    int8x16_t q8_01[4];
                    int8x16_t q8_23[4];
                    for (int i = 0; i < 4; i++) {
                        q8_01[i] = vld1q_s8(q8_base + i * 32);
                        q8_23[i] = vld1q_s8(q8_base + i * 32 + 16);
                    }

                    for (int cp = 0; cp < ncols_interleaved / 2; cp++) {
                        const uint8x16_t raw0 = vld1q_u8(q4_ptr[b].qs + sb * 128 +      16 * cp);
                        const uint8x16_t raw1 = vld1q_u8(q4_ptr[b].qs + sb * 128 + 64 + 16 * cp);

                        // ordered to match q8 groups 0..3 (local elements 0-7, 8-15, 16-23, 24-31)
                        const int8x16_t w[4] = {
                            vqtbl1q_s8(kvalues, vandq_u8(raw0, m4b)),
                            vqtbl1q_s8(kvalues, vandq_u8(raw1, m4b)),
                            vqtbl1q_s8(kvalues, vshrq_n_u8(raw0, 4)),
                            vqtbl1q_s8(kvalues, vshrq_n_u8(raw1, 4)),
                        };

                        int32x4_t sb01 = vdupq_n_s32(0);
                        int32x4_t sb23 = vdupq_n_s32(0);
                        for (int t = 0; t < 4; t++) {
                            sb01 = vmmlaq_s32(sb01, w[t], q8_01[t]);
                            sb23 = vmmlaq_s32(sb23, w[t], q8_23[t]);
                        }

                        const int32x4_t bscale =
                            vcombine_s32(vdup_n_s32(sc[2 * cp]), vdup_n_s32(sc[2 * cp + 1]));

                        acc[cp]     = vmlaq_s32(acc[cp],     sb01, bscale);
                        acc[cp + 4] = vmlaq_s32(acc[cp + 4], sb23, bscale);
                    }
                }

                // untangle the i8mm 2x2 tiles into row-major order
                for (int i = 0; i < 8; i++) {
                    int32x2x2_t aux = vzip_s32(vget_low_s32(acc[i]), vget_high_s32(acc[i]));
                    acc[i]          = vcombine_s32(aux.val[0], aux.val[1]);
                }
                const int32x4_t reorder_acc[8] = {
                    vcombine_s32(vget_low_s32(acc[0]), vget_low_s32(acc[1])),
                    vcombine_s32(vget_low_s32(acc[2]), vget_low_s32(acc[3])),
                    vcombine_s32(vget_high_s32(acc[0]), vget_high_s32(acc[1])),
                    vcombine_s32(vget_high_s32(acc[2]), vget_high_s32(acc[3])),
                    vcombine_s32(vget_low_s32(acc[4]), vget_low_s32(acc[5])),
                    vcombine_s32(vget_low_s32(acc[6]), vget_low_s32(acc[7])),
                    vcombine_s32(vget_high_s32(acc[4]), vget_high_s32(acc[5])),
                    vcombine_s32(vget_high_s32(acc[6]), vget_high_s32(acc[7])),
                };

                for (int i = 0; i < q8_k_blocklen; i++) {
                    for (int j = 0; j < 2; j++) {
                        const float32x4_t q8_d = vdupq_n_f32(q8_ptr[b].d[i]);
                        const float32x4_t q4_d =
                            vcvt_f32_f16(vld1_f16((const __fp16 *) (q4_ptr[b].d + j * 4)));
                        const float32x4_t scale = vmulq_f32(q4_d, q8_d);

                        acc_f32[2 * i + j] =
                            vmlaq_f32(acc_f32[2 * i + j], vcvtq_f32_s32(reorder_acc[2 * i + j]), scale);
                    }
                }
            }  // for b

            for (int i = 0; i < q8_k_blocklen; i++) {
                const int row = y * q8_k_blocklen + i;
                for (int j = 0; j < 2; j++) {
                    const int col = x * ncols_interleaved + j * 4;
                    vst1q_f32(s + row * bs + col, acc_f32[2 * i + j]);
                }
            }
        }  // for x
    }  // for y
    return;
#elif defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    // DOTPROD-only cores (Neoverse N1 / Graviton2, Ampere Altra) have no smmla. sdot covers
    // 2 columns x 1 row per instruction against smmla's 2x2, so this costs roughly twice the
    // instructions - still far better than dropping to the portable reference.
    constexpr int    q8_k_blocklen = 4;
    const uint8x16_t m4b           = vdupq_n_u8(0x0f);
    const int8x16_t  kvalues       = vld1q_s8(kvalues_iq4nl);

    float32x4_t acc_f32[8];

    for (int y = 0; y < nr / q8_k_blocklen; y++) {
        const block_q8_Kx4 * GGML_RESTRICT q8_ptr = (const block_q8_Kx4 *) vy + (y * nb);

        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_iq4_xsx8 * GGML_RESTRICT q4_ptr = (const block_iq4_xsx8 *) vx + (x * nb);

            for (int i = 0; i < 8; i++) {
                acc_f32[i] = vdupq_n_f32(0);
            }

            for (int b = 0; b < nb; b++) {
                // acc2[m][cp]: activation row m, column pair cp - kept in registers so the
                // inner loop never round-trips through memory
                int32x2_t acc2[4][4];
                for (int m = 0; m < 4; m++) {
                    for (int cp = 0; cp < 4; cp++) {
                        acc2[m][cp] = vdup_n_s32(0);
                    }
                }

                for (int sb = 0; sb < QK_K / 32; sb++) {
                    int32_t sc[8];
                    for (int j = 0; j < ncols_interleaved; j++) {
                        const int ls = ((q4_ptr[b].scales_l[j * (QK_K / 64) + sb / 2] >> (4 * (sb % 2))) & 0xF) |
                                       (((q4_ptr[b].scales_h[j] >> (2 * sb)) & 3) << 4);
                        sc[j] = ls - 32;
                    }

                    const int8_t * q8_base = q8_ptr[b].qs + (sb / 2) * 256 + (sb % 2) * 128;

                    // per activation row, each 8-element run duplicated so one sdot serves a
                    // whole column pair
                    int8x16_t a_dup[4][4];
                    for (int t = 0; t < 4; t++) {
                        const int8x16_t rows01 = vld1q_s8(q8_base + t * 32);
                        const int8x16_t rows23 = vld1q_s8(q8_base + t * 32 + 16);
                        a_dup[0][t] = vcombine_s8(vget_low_s8(rows01),  vget_low_s8(rows01));
                        a_dup[1][t] = vcombine_s8(vget_high_s8(rows01), vget_high_s8(rows01));
                        a_dup[2][t] = vcombine_s8(vget_low_s8(rows23),  vget_low_s8(rows23));
                        a_dup[3][t] = vcombine_s8(vget_high_s8(rows23), vget_high_s8(rows23));
                    }

                    for (int cp = 0; cp < ncols_interleaved / 2; cp++) {
                        const uint8x16_t raw0 = vld1q_u8(q4_ptr[b].qs + sb * 128 +      16 * cp);
                        const uint8x16_t raw1 = vld1q_u8(q4_ptr[b].qs + sb * 128 + 64 + 16 * cp);

                        const int8x16_t w[4] = {
                            vqtbl1q_s8(kvalues, vandq_u8(raw0, m4b)),
                            vqtbl1q_s8(kvalues, vandq_u8(raw1, m4b)),
                            vqtbl1q_s8(kvalues, vshrq_n_u8(raw0, 4)),
                            vqtbl1q_s8(kvalues, vshrq_n_u8(raw1, 4)),
                        };

                        const int32x2_t scl = vcreate_s32(((uint64_t) (uint32_t) sc[2 * cp]) |
                                                          ((uint64_t) (uint32_t) sc[2 * cp + 1] << 32));

                        for (int m = 0; m < 4; m++) {
                            int32x4_t d = vdupq_n_s32(0);
                            for (int t = 0; t < 4; t++) {
                                d = vdotq_s32(d, w[t], a_dup[m][t]);
                            }
                            // d = [c0 lo, c0 hi, c1 lo, c1 hi] -> [c0, c1], then scale
                            const int32x2_t pair = vpadd_s32(vget_low_s32(d), vget_high_s32(d));
                            acc2[m][cp] = vmla_s32(acc2[m][cp], pair, scl);
                        }
                    }
                }

                // column pairs 0,1 form the low group of four columns; 2,3 the high group
                int32x4_t acc[4][2];
                for (int m = 0; m < 4; m++) {
                    acc[m][0] = vcombine_s32(acc2[m][0], acc2[m][1]);
                    acc[m][1] = vcombine_s32(acc2[m][2], acc2[m][3]);
                }

                for (int m = 0; m < q8_k_blocklen; m++) {
                    for (int j = 0; j < 2; j++) {
                        const float32x4_t q8_d = vdupq_n_f32(q8_ptr[b].d[m]);
                        const float32x4_t q4_d =
                            vcvt_f32_f16(vld1_f16((const __fp16 *) (q4_ptr[b].d + j * 4)));
                        const float32x4_t scale = vmulq_f32(q4_d, q8_d);

                        acc_f32[2 * m + j] =
                            vmlaq_f32(acc_f32[2 * m + j], vcvtq_f32_s32(acc[m][j]), scale);
                    }
                }
            }  // for b

            for (int i = 0; i < q8_k_blocklen; i++) {
                const int row = y * q8_k_blocklen + i;
                for (int j = 0; j < 2; j++) {
                    const int col = x * ncols_interleaved + j * 4;
                    vst1q_f32(s + row * bs + col, acc_f32[2 * i + j]);
                }
            }
        }  // for x
    }  // for y
    return;
#endif  // MATMUL_INT8 / DOTPROD
    ggml_gemm_iq4_xs_8x8_q8_K_generic(n, s, bs, vx, vy, nr, nc);
}
