/*
 * tiny_koharu.c - Ultra-tiny zero-dependency C / WebAssembly inference engine
 *
 * Implements TinyKoharuV2 (TKH2 binary format, <= 2KB weights) with exact
 * integer BT.601 RGB -> YCbCr conversion, HardSwish, 3x3/5x5 DWConv, PWConv
 * (INT8 & packed INT4), residual connections, GAP + GMP + 2x2 AvgPool, and Sigmoid.
 *
 * Zero libc / libm dependencies (-nostdlib compatible for wasm32-freestanding).
 * On native builds (!__wasm__), also exports thread-safe workspace API for multi-threaded batching.
 */

#include <stdint.h>

#ifdef TKH_EMBED_MODEL
#include "model_weights.h"
#endif

#if defined(__wasm__)
#define TKH_EXPORT __attribute__((visibility("default")))
#elif defined(_WIN32)
#include <stdlib.h>
#define TKH_EXPORT __declspec(dllexport)
#else
#include <stdlib.h>
#define TKH_EXPORT __attribute__((visibility("default")))
#endif

/* Maximum supported input size & feature map dimensions (override via -DTKH_MAX_SIZE / -DTKH_MAX_CH) */
#ifndef TKH_MAX_SIZE
#define TKH_MAX_SIZE 256
#endif
#ifndef TKH_MAX_CH
#define TKH_MAX_CH   224
#endif

#if TKH_MAX_SIZE <= 128 && TKH_MAX_CH <= 48
#define TKH_BUF_A_LEN 196608
#define TKH_BUF_B_LEN 196608
#define TKH_BUF_R_LEN  65536
#else
#define TKH_BUF_A_LEN 1048576  /* 128x128x64 */
#define TKH_BUF_B_LEN 1048576  /* 128x128x64 */
#define TKH_BUF_R_LEN  524288  /*  64x64x128 */
#endif

#define TKH_W_PW   (TKH_MAX_CH * TKH_MAX_CH)
#define TKH_W_STEM (TKH_MAX_CH * 27)
#define TKH_MAX_W  ((TKH_W_PW > TKH_W_STEM) ? TKH_W_PW : TKH_W_STEM)

typedef struct {
    float buf_a[TKH_BUF_A_LEN];
    float buf_b[TKH_BUF_B_LEN];
    float buf_r[TKH_BUF_R_LEN];
    float w_tmp[TKH_MAX_W];
    float b_tmp[TKH_MAX_CH];
    float feat[6 * TKH_MAX_CH];
} TkhWorkspace;

/* Default static buffers (BSS -> 0 bytes in binary!) */
static uint8_t      g_rgb_buf[TKH_MAX_SIZE * TKH_MAX_SIZE * 3];
static TkhWorkspace g_ws;

/* IEEE-754 float16 (little-endian uint16) -> float32 */
static float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1F;
    uint32_t m = h & 0x3FF;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            e = 1;
            while ((m & 0x400) == 0) {
                m <<= 1;
                e--;
            }
            m &= 0x3FF;
            bits = s | ((e + 112) << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112) << 23) | (m << 13);
    }
    union { uint32_t u; float f; } cvt;
    cvt.u = bits;
    return cvt.f;
}

static uint16_t read_u16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

/* Fast, libc-free expf(x) using range reduction x = k*ln(2) + r, accurate to < 1e-6 */
static float fast_expf(float x) {
    if (x < -80.0f) return 0.0f;
    if (x > 80.0f) return 1e35f;
    const float inv_ln2 = 1.4426950408889634f;
    const float ln2 = 0.6931471805599453f;
    float kf = x * inv_ln2;
    int32_t k = (int32_t)(kf >= 0.0f ? (kf + 0.5f) : (kf - 0.5f));
    float r = x - (float)k * ln2;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
    union { uint32_t u; float f; } scale;
    scale.u = (uint32_t)(k + 127) << 23;
    return p * scale.f;
}

static inline float hardswish(float x) {
    float t = x + 3.0f;
    t = (t < 0.0f) ? 0.0f : ((t > 6.0f) ? 6.0f : t);
    return x * t * (1.0f / 6.0f);
}

static const uint8_t *load_layer(
    TkhWorkspace *ws,
    const uint8_t *p,
    int out_ch,
    int num_w,
    int w_bits,
    int bias_is_int8
) {
    float w_scale = f16_to_f32(read_u16(p));
    p += 2;

    if (bias_is_int8) {
        float b_scale = f16_to_f32(read_u16(p));
        p += 2;
        for (int i = 0; i < out_ch; i++) {
            ws->b_tmp[i] = (float)(int8_t)(*p++) * b_scale;
        }
    } else {
        for (int i = 0; i < out_ch; i++) {
            ws->b_tmp[i] = f16_to_f32(read_u16(p));
            p += 2;
        }
    }

    if (w_bits == 8) {
        for (int i = 0; i < num_w; i++) {
            ws->w_tmp[i] = (float)(int8_t)(*p++) * w_scale;
        }
    } else {
        int n_bytes = (num_w + 1) >> 1;
        int idx = 0;
        for (int i = 0; i < n_bytes; i++) {
            uint8_t byte = *p++;
            int lo = (int)(byte & 0x0Fu) - 8;
            ws->w_tmp[idx++] = (float)lo * w_scale;
            if (idx < num_w) {
                int hi = (int)((byte >> 4) & 0x0Fu) - 8;
                ws->w_tmp[idx++] = (float)hi * w_scale;
            }
        }
    }
    return p;
}

static void rgb_to_ycbcr(const uint8_t * __restrict rgb, float * __restrict dst, int h, int w, int in_ch) {
    int hw = h * w;
    float *py = dst;
    if (in_ch == 1) {
        for (int i = 0; i < hw; i++) {
            int32_t r = rgb[3 * i + 0];
            int32_t g = rgb[3 * i + 1];
            int32_t b = rgb[3 * i + 2];
            int32_t y = ((77 * r + 150 * g + 29 * b) >> 8) - 128;
            py[i] = (float)y * (1.0f / 128.0f);
        }
        return;
    }
    float *pcb = dst + hw;
    float *pcr = dst + 2 * hw;
    for (int i = 0; i < hw; i++) {
        int32_t r = rgb[3 * i + 0];
        int32_t g = rgb[3 * i + 1];
        int32_t b = rgb[3 * i + 2];
        int32_t y  = (( 77 * r + 150 * g +  29 * b) >> 8) - 128;
        int32_t cb = ((-43 * r -  85 * g + 128 * b) >> 8);
        int32_t cr = ((128 * r - 107 * g -  21 * b) >> 8);
        py[i]  = (float)y  * (1.0f / 128.0f);
        pcb[i] = (float)cb * (1.0f / 128.0f);
        pcr[i] = (float)cr * (1.0f / 128.0f);
    }
}

static void conv3x3_s2_stem(const TkhWorkspace * __restrict ws, const float * __restrict in, float * __restrict out, int h, int w, int in_ch, int out_ch) {
    int oh = h >> 1;
    int ow = w >> 1;
    int hw = h * w;
    int ohw = oh * ow;
    int w_stride = in_ch * 9;
    for (int oc = 0; oc < out_ch; oc++) {
        const float *w_oc = ws->w_tmp + oc * w_stride;
        float bias = ws->b_tmp[oc];
        float *out_c = out + oc * ohw;
        for (int i = 0; i < ohw; i++) out_c[i] = bias;

        for (int ic = 0; ic < in_ch; ic++) {
            const float *in_c = in + ic * hw;
            const float *wk = w_oc + ic * 9;
            for (int oy = 0; oy < oh; oy++) {
                int iy0 = oy * 2 - 1;
                float *orow = out_c + oy * ow;
                for (int ky = 0; ky < 3; ky++) {
                    int iy = iy0 + ky;
                    if ((unsigned)iy >= (unsigned)h) continue;
                    const float *irow = in_c + iy * w;
                    float w0 = wk[ky * 3 + 0];
                    float w1 = wk[ky * 3 + 1];
                    float w2 = wk[ky * 3 + 2];
                    /* ox = 0 (left edge: ix = -1 is padded 0) */
                    orow[0] += irow[0] * w1 + irow[1] * w2;
                    /* interior: branch-free stride-2 vectorizable loop */
                    for (int ox = 1; ox < ow - 1; ox++) {
                        int ix = ox * 2;
                        orow[ox] += irow[ix - 1] * w0 + irow[ix] * w1 + irow[ix + 1] * w2;
                    }
                    /* ox = ow - 1 (right edge) */
                    if (ow > 1) {
                        int ox = ow - 1;
                        int ix = ox * 2;
                        float s = irow[ix - 1] * w0 + irow[ix] * w1;
                        if (ix + 1 < w) s += irow[ix + 1] * w2;
                        orow[ox] += s;
                    }
                }
            }
        }
        for (int i = 0; i < ohw; i++) out_c[i] = hardswish(out_c[i]);
    }
}

static void dwconv(const TkhWorkspace * __restrict ws, const float * __restrict in, float * __restrict out, int ch, int h, int w, int k, int stride) {
    int pad = k >> 1;
    int oh = (stride == 2) ? (h >> 1) : h;
    int ow = (stride == 2) ? (w >> 1) : w;
    int hw = h * w;
    int ohw = oh * ow;
    int kk = k * k;
    for (int c = 0; c < ch; c++) {
        const float * __restrict in_c = in + c * hw;
        const float * __restrict wk = ws->w_tmp + c * kk;
        float bias = ws->b_tmp[c];
        float * __restrict out_c = out + c * ohw;
        for (int i = 0; i < ohw; i++) out_c[i] = bias;

        if (stride == 1) {
            /* Fused 5-tap horizontal kernel (TinyKoharuV2 always uses k=5 for stride=1) */
            for (int oy = 0; oy < oh; oy++) {
                int iy0 = oy - 2;
                float * __restrict orow = out_c + oy * ow;
                for (int ky = 0; ky < 5; ky++) {
                    int iy = iy0 + ky;
                    if ((unsigned)iy >= (unsigned)h) continue;
                    const float * __restrict irow = in_c + iy * w;
                    float w0 = wk[ky * 5 + 0];
                    float w1 = wk[ky * 5 + 1];
                    float w2 = wk[ky * 5 + 2];
                    float w3 = wk[ky * 5 + 3];
                    float w4 = wk[ky * 5 + 4];
                    orow[0] += irow[0] * w2 + irow[1] * w3 + irow[2] * w4;
                    orow[1] += irow[0] * w1 + irow[1] * w2 + irow[2] * w3 + irow[3] * w4;
                    for (int ox = 2; ox < ow - 2; ox++) {
                        orow[ox] += irow[ox - 2] * w0 + irow[ox - 1] * w1 + irow[ox] * w2 + irow[ox + 1] * w3 + irow[ox + 2] * w4;
                    }
                    orow[ow - 2] += irow[ow - 4] * w0 + irow[ow - 3] * w1 + irow[ow - 2] * w2 + irow[ow - 1] * w3;
                    orow[ow - 1] += irow[ow - 3] * w0 + irow[ow - 2] * w1 + irow[ow - 1] * w2;
                }
            }
        } else {
            /* stride == 2, k == 3 */
            for (int oy = 0; oy < oh; oy++) {
                int iy0 = oy * 2 - 1;
                float * __restrict orow = out_c + oy * ow;
                for (int ky = 0; ky < 3; ky++) {
                    int iy = iy0 + ky;
                    if ((unsigned)iy >= (unsigned)h) continue;
                    const float * __restrict irow = in_c + iy * w;
                    float w0 = wk[ky * 3 + 0];
                    float w1 = wk[ky * 3 + 1];
                    float w2 = wk[ky * 3 + 2];
                    orow[0] += irow[0] * w1 + irow[1] * w2;
                    for (int ox = 1; ox < ow - 1; ox++) {
                        int ix = ox * 2;
                        orow[ox] += irow[ix - 1] * w0 + irow[ix] * w1 + irow[ix + 1] * w2;
                    }
                    if (ow > 1) {
                        int ox = ow - 1;
                        int ix = ox * 2;
                        float s = irow[ix - 1] * w0 + irow[ix] * w1;
                        if (ix + 1 < w) s += irow[ix + 1] * w2;
                        orow[ox] += s;
                    }
                }
            }
        }
        for (int i = 0; i < ohw; i++) out_c[i] = hardswish(out_c[i]);
    }
}

#define TKH_PW_TILE 64

static void pwconv(
    const TkhWorkspace * __restrict ws,
    const float * __restrict in,
    float * __restrict out,
    const float * __restrict residual,
    int in_ch,
    int out_ch,
    int h,
    int w
) {
    int hw = h * w;
    int oc = 0;

    /* 4-output-channel x 4-input-channel L1-tiled micro-kernel (16 FMAs per 4 input loads!) */
    for (; oc + 4 <= out_ch; oc += 4) {
        const float * __restrict w0 = ws->w_tmp + (oc + 0) * in_ch;
        const float * __restrict w1 = ws->w_tmp + (oc + 1) * in_ch;
        const float * __restrict w2 = ws->w_tmp + (oc + 2) * in_ch;
        const float * __restrict w3 = ws->w_tmp + (oc + 3) * in_ch;
        float b0 = ws->b_tmp[oc + 0];
        float b1 = ws->b_tmp[oc + 1];
        float b2 = ws->b_tmp[oc + 2];
        float b3 = ws->b_tmp[oc + 3];

        for (int i0 = 0; i0 < hw; i0 += TKH_PW_TILE) {
            int len = (hw - i0 < TKH_PW_TILE) ? (hw - i0) : TKH_PW_TILE;
            float acc0[TKH_PW_TILE];
            float acc1[TKH_PW_TILE];
            float acc2[TKH_PW_TILE];
            float acc3[TKH_PW_TILE];

            if (residual) {
                const float * __restrict r0 = residual + (oc + 0) * hw + i0;
                const float * __restrict r1 = residual + (oc + 1) * hw + i0;
                const float * __restrict r2 = residual + (oc + 2) * hw + i0;
                const float * __restrict r3 = residual + (oc + 3) * hw + i0;
                for (int i = 0; i < len; i++) {
                    acc0[i] = b0 + r0[i];
                    acc1[i] = b1 + r1[i];
                    acc2[i] = b2 + r2[i];
                    acc3[i] = b3 + r3[i];
                }
            } else {
                for (int i = 0; i < len; i++) {
                    acc0[i] = b0;
                    acc1[i] = b1;
                    acc2[i] = b2;
                    acc3[i] = b3;
                }
            }

            int ic = 0;
#if !defined(__wasm__)
            for (; ic + 8 <= in_ch; ic += 8) {
                const float * __restrict in0 = in + (ic + 0) * hw + i0;
                const float * __restrict in1 = in + (ic + 1) * hw + i0;
                const float * __restrict in2 = in + (ic + 2) * hw + i0;
                const float * __restrict in3 = in + (ic + 3) * hw + i0;
                const float * __restrict in4 = in + (ic + 4) * hw + i0;
                const float * __restrict in5 = in + (ic + 5) * hw + i0;
                const float * __restrict in6 = in + (ic + 6) * hw + i0;
                const float * __restrict in7 = in + (ic + 7) * hw + i0;

                float w00 = w0[ic+0], w01 = w0[ic+1], w02 = w0[ic+2], w03 = w0[ic+3];
                float w04 = w0[ic+4], w05 = w0[ic+5], w06 = w0[ic+6], w07 = w0[ic+7];
                float w10 = w1[ic+0], w11 = w1[ic+1], w12 = w1[ic+2], w13 = w1[ic+3];
                float w14 = w1[ic+4], w15 = w1[ic+5], w16 = w1[ic+6], w17 = w1[ic+7];
                float w20 = w2[ic+0], w21 = w2[ic+1], w22 = w2[ic+2], w23 = w2[ic+3];
                float w24 = w2[ic+4], w25 = w2[ic+5], w26 = w2[ic+6], w27 = w2[ic+7];
                float w30 = w3[ic+0], w31 = w3[ic+1], w32 = w3[ic+2], w33 = w3[ic+3];
                float w34 = w3[ic+4], w35 = w3[ic+5], w36 = w3[ic+6], w37 = w3[ic+7];

                for (int i = 0; i < len; i++) {
                    float x0 = in0[i], x1 = in1[i], x2 = in2[i], x3 = in3[i];
                    float x4 = in4[i], x5 = in5[i], x6 = in6[i], x7 = in7[i];
                    acc0[i] += (x0*w00 + x1*w01 + x2*w02 + x3*w03) + (x4*w04 + x5*w05 + x6*w06 + x7*w07);
                    acc1[i] += (x0*w10 + x1*w11 + x2*w12 + x3*w13) + (x4*w14 + x5*w15 + x6*w16 + x7*w17);
                    acc2[i] += (x0*w20 + x1*w21 + x2*w22 + x3*w23) + (x4*w24 + x5*w25 + x6*w26 + x7*w27);
                    acc3[i] += (x0*w30 + x1*w31 + x2*w32 + x3*w33) + (x4*w34 + x5*w35 + x6*w36 + x7*w37);
                }
            }
#endif
            for (; ic + 4 <= in_ch; ic += 4) {
                const float * __restrict in0 = in + (ic + 0) * hw + i0;
                const float * __restrict in1 = in + (ic + 1) * hw + i0;
                const float * __restrict in2 = in + (ic + 2) * hw + i0;
                const float * __restrict in3 = in + (ic + 3) * hw + i0;

                float w00 = w0[ic + 0], w01 = w0[ic + 1], w02 = w0[ic + 2], w03 = w0[ic + 3];
                float w10 = w1[ic + 0], w11 = w1[ic + 1], w12 = w1[ic + 2], w13 = w1[ic + 3];
                float w20 = w2[ic + 0], w21 = w2[ic + 1], w22 = w2[ic + 2], w23 = w2[ic + 3];
                float w30 = w3[ic + 0], w31 = w3[ic + 1], w32 = w3[ic + 2], w33 = w3[ic + 3];

                for (int i = 0; i < len; i++) {
                    float x0 = in0[i];
                    float x1 = in1[i];
                    float x2 = in2[i];
                    float x3 = in3[i];
                    acc0[i] += x0 * w00 + x1 * w01 + x2 * w02 + x3 * w03;
                    acc1[i] += x0 * w10 + x1 * w11 + x2 * w12 + x3 * w13;
                    acc2[i] += x0 * w20 + x1 * w21 + x2 * w22 + x3 * w23;
                    acc3[i] += x0 * w30 + x1 * w31 + x2 * w32 + x3 * w33;
                }
            }
            for (; ic < in_ch; ic++) {
                const float * __restrict in0 = in + ic * hw + i0;
                float w00 = w0[ic], w10 = w1[ic], w20 = w2[ic], w30 = w3[ic];
                for (int i = 0; i < len; i++) {
                    float x0 = in0[i];
                    acc0[i] += x0 * w00;
                    acc1[i] += x0 * w10;
                    acc2[i] += x0 * w20;
                    acc3[i] += x0 * w30;
                }
            }

            float * __restrict o0 = out + (oc + 0) * hw + i0;
            float * __restrict o1 = out + (oc + 1) * hw + i0;
            float * __restrict o2 = out + (oc + 2) * hw + i0;
            float * __restrict o3 = out + (oc + 3) * hw + i0;
            for (int i = 0; i < len; i++) {
                o0[i] = hardswish(acc0[i]);
                o1[i] = hardswish(acc1[i]);
                o2[i] = hardswish(acc2[i]);
                o3[i] = hardswish(acc3[i]);
            }
        }
    }

    /* Tail output channels (if out_ch % 4 != 0) */
    for (; oc < out_ch; oc++) {
        const float * __restrict w_oc = ws->w_tmp + oc * in_ch;
        float bias = ws->b_tmp[oc];
        float * __restrict out_c = out + oc * hw;
        if (residual) {
            const float * __restrict res_c = residual + oc * hw;
            for (int i = 0; i < hw; i++) out_c[i] = bias + res_c[i];
        } else {
            for (int i = 0; i < hw; i++) out_c[i] = bias;
        }
        for (int ic = 0; ic < in_ch; ic++) {
            float wv = w_oc[ic];
            const float * __restrict in_c = in + ic * hw;
            for (int i = 0; i < hw; i++) {
                out_c[i] += in_c[i] * wv;
            }
        }
        for (int i = 0; i < hw; i++) {
            out_c[i] = hardswish(out_c[i]);
        }
    }
}

static float tkh_score_internal(
    TkhWorkspace *ws,
    const uint8_t *rgb_u8,
    int img_size,
    const uint8_t *model_data,
    int model_len
) {
    if (model_len < 12 || img_size <= 0 || img_size > TKH_MAX_SIZE) return -1.0f;
    if (model_data[0] != 'T' || model_data[1] != 'K' || model_data[2] != 'H' || model_data[3] != '2') {
        return -1.0f;
    }

    uint8_t flags = model_data[4];
    int pw_bits = flags & 0x0F;
    int bias_is_int8 = (flags >> 4) & 1;
    int c0 = model_data[5];
    int c1 = model_data[6];
    int c2 = model_data[7];
    int in_ch = model_data[8] ? (int)model_data[8] : 3;
    if (c0 > TKH_MAX_CH || c1 > TKH_MAX_CH || c2 > TKH_MAX_CH || (in_ch != 1 && in_ch != 3)) return -1.0f;

    const uint8_t *p = model_data + 12;
    int h = img_size;
    int w = img_size;

    rgb_to_ycbcr(rgb_u8, ws->buf_a, h, w, in_ch);

    p = load_layer(ws, p, c0, in_ch * c0 * 9, 8, bias_is_int8);
    conv3x3_s2_stem(ws, ws->buf_a, ws->buf_b, h, w, in_ch, c0);
    h >>= 1; w >>= 1;

    p = load_layer(ws, p, c0, c0 * 9, 8, bias_is_int8);
    dwconv(ws, ws->buf_b, ws->buf_a, c0, h, w, 3, 2);
    h >>= 1; w >>= 1;

    p = load_layer(ws, p, c1, c0 * c1, pw_bits, bias_is_int8);
    pwconv(ws, ws->buf_a, ws->buf_r, (const float *)0, c0, c1, h, w);

    p = load_layer(ws, p, c1, c1 * 25, 8, bias_is_int8);
    dwconv(ws, ws->buf_r, ws->buf_a, c1, h, w, 5, 1);

    p = load_layer(ws, p, c1, c1 * c1, pw_bits, bias_is_int8);
    pwconv(ws, ws->buf_a, ws->buf_b, ws->buf_r, c1, c1, h, w);

    p = load_layer(ws, p, c1, c1 * 9, 8, bias_is_int8);
    dwconv(ws, ws->buf_b, ws->buf_a, c1, h, w, 3, 2);
    h >>= 1; w >>= 1;

    p = load_layer(ws, p, c2, c1 * c2, pw_bits, bias_is_int8);
    pwconv(ws, ws->buf_a, ws->buf_r, (const float *)0, c1, c2, h, w);

    p = load_layer(ws, p, c2, c2 * 25, 8, bias_is_int8);
    dwconv(ws, ws->buf_r, ws->buf_a, c2, h, w, 5, 1);

    p = load_layer(ws, p, c2, c2 * c2, pw_bits, bias_is_int8);
    pwconv(ws, ws->buf_a, ws->buf_b, ws->buf_r, c2, c2, h, w);

    p = load_layer(ws, p, c2, c2 * 9, 8, bias_is_int8);
    dwconv(ws, ws->buf_b, ws->buf_a, c2, h, w, 3, 2);
    h >>= 1; w >>= 1;

    int hw = h * w;
    float inv_hw = 1.0f / (float)hw;
    int hh = h >> 1;
    int ww = w >> 1;
    float inv_q = 1.0f / (float)(hh * ww);

    for (int c = 0; c < c2; c++) {
        const float *fm = ws->buf_a + c * hw;
        float sum = 0.0f;
        float mx = fm[0];
        float q00 = 0.0f, q01 = 0.0f, q10 = 0.0f, q11 = 0.0f;
        for (int y = 0; y < h; y++) {
            const float *row = fm + y * w;
            for (int x = 0; x < w; x++) {
                float v = row[x];
                sum += v;
                if (v > mx) mx = v;
                if (y < hh) {
                    if (x < ww) q00 += v; else q01 += v;
                } else {
                    if (x < ww) q10 += v; else q11 += v;
                }
            }
        }
        ws->feat[c] = sum * inv_hw;
        ws->feat[c2 + c] = mx;
        ws->feat[2 * c2 + c * 4 + 0] = q00 * inv_q;
        ws->feat[2 * c2 + c * 4 + 1] = q01 * inv_q;
        ws->feat[2 * c2 + c * 4 + 2] = q10 * inv_q;
        ws->feat[2 * c2 + c * 4 + 3] = q11 * inv_q;
    }

    int feat_dim = 6 * c2;
    p = load_layer(ws, p, 1, feat_dim, 8, bias_is_int8);
    float logit = ws->b_tmp[0];
    for (int i = 0; i < feat_dim; i++) {
        logit += ws->feat[i] * ws->w_tmp[i];
    }
    return 1.0f / (1.0f + fast_expf(-logit));
}

TKH_EXPORT float tkh_score_with_model(
    const uint8_t *rgb_u8,
    int img_size,
    const uint8_t *model_data,
    int model_len
) {
    return tkh_score_internal(&g_ws, rgb_u8, img_size, model_data, model_len);
}

TKH_EXPORT uint8_t *tkh_get_input_buffer(void) {
    return g_rgb_buf;
}

#ifdef TKH_EMBED_MODEL
TKH_EXPORT float tkh_score(int img_size) {
    return tkh_score_internal(&g_ws, g_rgb_buf, img_size, TKH_EMBEDDED_MODEL, TKH_EMBEDDED_MODEL_SIZE);
}

TKH_EXPORT int tkh_get_model_size(void) {
    return TKH_EMBEDDED_MODEL_SIZE;
}
#endif

#if !defined(__wasm__)
/* Thread-safe workspace & batch API for native DLL multi-threaded inference */
TKH_EXPORT void *tkh_ws_create(void) {
    return malloc(sizeof(TkhWorkspace));
}

TKH_EXPORT void tkh_ws_free(void *ws) {
    free(ws);
}

TKH_EXPORT void tkh_score_batch_ws(
    void *ws_ptr,
    const uint8_t *rgb_batch,
    int count,
    int img_size,
    const uint8_t *model_data,
    int model_len,
    float *out_scores
) {
    TkhWorkspace *ws = (TkhWorkspace *)ws_ptr;
    int stride = img_size * img_size * 3;
    for (int i = 0; i < count; i++) {
        out_scores[i] = tkh_score_internal(ws, rgb_batch + (size_t)i * stride, img_size, model_data, model_len);
    }
}
#endif
