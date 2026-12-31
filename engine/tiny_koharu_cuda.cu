/*
 * tiny_koharu_cuda.cu - Zero-dependency pure CUDA C inference engine & benchmark for tiny-koharu (.tkh2)
 *
 * No PyTorch, no cuDNN, no TensorRT.
 * Runs the entire 11-layer TinyKoharuV2 network (BT.601 RGB->YCbCr, Stem, DWConv,
 * 4-oc register-tiled PWConv, Residual, GAP+GMP+2x2 AvgPool, Linear, Sigmoid)
 * inside a SINGLE fused CUDA kernel launch with grid-stride L2-hot scratchpad slots.
 *
 * Build (Linux Mint / Windows with CUDA Toolkit):
 *   nvcc -O3 -arch=sm_89 -use_fast_math engine/tiny_koharu_cuda.cu -o tiny_koharu_cuda_bench
 *
 * Run:
 *   ./tiny_koharu_cuda_bench [release/models]
 */

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(err));                                 \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

/* IEEE-754 float16 -> float32 (host) */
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
            while ((m & 0x400) == 0) { m <<= 1; e--; }
            m &= 0x3FF;
            bits = s | ((e + 112) << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static uint16_t read_u16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static const uint8_t *unpack_layer(
    const uint8_t *p,
    int out_ch,
    int num_w,
    int w_bits,
    int bias_is_int8,
    float *w_out,
    float *b_out
) {
    float w_scale = f16_to_f32(read_u16(p));
    p += 2;
    if (bias_is_int8) {
        float b_scale = f16_to_f32(read_u16(p));
        p += 2;
        for (int i = 0; i < out_ch; i++) b_out[i] = (float)(int8_t)(*p++) * b_scale;
    } else {
        for (int i = 0; i < out_ch; i++) {
            b_out[i] = f16_to_f32(read_u16(p));
            p += 2;
        }
    }
    if (w_bits == 8) {
        for (int i = 0; i < num_w; i++) w_out[i] = (float)(int8_t)(*p++) * w_scale;
    } else {
        int n_bytes = (num_w + 1) >> 1;
        int idx = 0;
        for (int i = 0; i < n_bytes; i++) {
            uint8_t byte = *p++;
            w_out[idx++] = (float)((int)(byte & 0x0Fu) - 8) * w_scale;
            if (idx < num_w) {
                w_out[idx++] = (float)((int)((byte >> 4) & 0x0Fu) - 8) * w_scale;
            }
        }
    }
    return p;
}

typedef struct {
    int c0, c1, c2, in_ch;
    float *d_w;
    float *d_b;
    int w_off[11];
    int b_off[11];
} GpuModel;

static GpuModel load_tkh2_to_gpu(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open model: %s\n", path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *raw = (uint8_t *)malloc((size_t)sz);
    if (fread(raw, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "Failed to read model: %s\n", path);
        exit(1);
    }
    fclose(f);

    if (sz < 12 || memcmp(raw, "TKH2", 4) != 0) {
        fprintf(stderr, "Invalid TKH2 header: %s\n", path);
        exit(1);
    }

    uint8_t flags = raw[4];
    int pw_bits = flags & 0x0F;
    int bias_is_int8 = (flags >> 4) & 1;
    int c0 = raw[5], c1 = raw[6], c2 = raw[7];
    int in_ch = raw[8] ? (int)raw[8] : 3;

    int layer_out[11] = { c0, c0, c1, c1, c1, c1, c2, c2, c2, c2, 1 };
    int layer_nw[11]  = {
        in_ch * c0 * 9,
        c0 * 9,
        c0 * c1,
        c1 * 25,
        c1 * c1,
        c1 * 9,
        c1 * c2,
        c2 * 25,
        c2 * c2,
        c2 * 9,
        6 * c2
    };
    int layer_bits[11] = { 8, 8, pw_bits, 8, pw_bits, 8, pw_bits, 8, pw_bits, 8, 8 };

    GpuModel gm;
    gm.c0 = c0; gm.c1 = c1; gm.c2 = c2; gm.in_ch = in_ch;

    int total_w = 0, total_b = 0;
    for (int l = 0; l < 11; l++) {
        gm.w_off[l] = total_w;
        gm.b_off[l] = total_b;
        total_w += layer_nw[l];
        total_b += layer_out[l];
    }

    float *h_w = (float *)malloc((size_t)total_w * sizeof(float));
    float *h_b = (float *)malloc((size_t)total_b * sizeof(float));
    const uint8_t *p = raw + 12;
    for (int l = 0; l < 11; l++) {
        p = unpack_layer(p, layer_out[l], layer_nw[l], layer_bits[l], bias_is_int8,
                         h_w + gm.w_off[l], h_b + gm.b_off[l]);
    }

    CUDA_CHECK(cudaMalloc(&gm.d_w, (size_t)total_w * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&gm.d_b, (size_t)total_b * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(gm.d_w, h_w, (size_t)total_w * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(gm.d_b, h_b, (size_t)total_b * sizeof(float), cudaMemcpyHostToDevice));

    free(h_w);
    free(h_b);
    free(raw);
    return gm;
}

static void free_gpu_model(GpuModel *gm) {
    cudaFree(gm->d_w);
    cudaFree(gm->d_b);
}

__device__ __forceinline__ float d_hardswish(float x) {
    float t = fminf(fmaxf(x + 3.0f, 0.0f), 6.0f);
    return x * t * (1.0f / 6.0f);
}

__device__ void d_rgb_to_ycbcr(const uint8_t * __restrict__ rgb, float * __restrict__ dst, int h, int w, int in_ch) {
    int hw = h * w;
    for (int i = threadIdx.x; i < hw; i += blockDim.x) {
        int32_t r = rgb[3 * i + 0];
        int32_t g = rgb[3 * i + 1];
        int32_t b = rgb[3 * i + 2];
        int32_t y = ((77 * r + 150 * g + 29 * b) >> 8) - 128;
        dst[i] = (float)y * (1.0f / 128.0f);
        if (in_ch == 3) {
            int32_t cb = ((-43 * r - 85 * g + 128 * b) >> 8);
            int32_t cr = ((128 * r - 107 * g - 21 * b) >> 8);
            dst[hw + i]     = (float)cb * (1.0f / 128.0f);
            dst[2 * hw + i] = (float)cr * (1.0f / 128.0f);
        }
    }
}

__device__ void d_conv3x3_s2_stem(
    const float * __restrict__ in,
    float * __restrict__ out,
    const float * __restrict__ w_ptr,
    const float * __restrict__ b_ptr,
    int h, int w, int in_ch, int out_ch
) {
    int oh = h >> 1, ow = w >> 1;
    int hw = h * w, ohw = oh * ow;
    int total = out_ch * ohw;
    int w_stride = in_ch * 9;

    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        int oc = idx / ohw;
        int rem = idx - oc * ohw;
        int oy = rem / ow;
        int ox = rem - oy * ow;

        float acc = __ldg(&b_ptr[oc]);
        const float *w_oc = w_ptr + oc * w_stride;
        int iy0 = oy * 2 - 1;
        int ix0 = ox * 2 - 1;

        for (int ic = 0; ic < in_ch; ic++) {
            const float *in_c = in + ic * hw;
            const float *wk = w_oc + ic * 9;
            #pragma unroll
            for (int ky = 0; ky < 3; ky++) {
                int iy = iy0 + ky;
                if ((unsigned)iy < (unsigned)h) {
                    const float *irow = in_c + iy * w;
                    #pragma unroll
                    for (int kx = 0; kx < 3; kx++) {
                        int ix = ix0 + kx;
                        if ((unsigned)ix < (unsigned)w) {
                            acc = fmaf(irow[ix], __ldg(&wk[ky * 3 + kx]), acc);
                        }
                    }
                }
            }
        }
        out[idx] = d_hardswish(acc);
    }
}

__device__ void d_dwconv3x3_s2(
    const float * __restrict__ in,
    float * __restrict__ out,
    const float * __restrict__ w_ptr,
    const float * __restrict__ b_ptr,
    int ch, int h, int w
) {
    int oh = h >> 1, ow = w >> 1;
    int hw = h * w, ohw = oh * ow;
    int total = ch * ohw;

    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        int c = idx / ohw;
        int rem = idx - c * ohw;
        int oy = rem / ow;
        int ox = rem - oy * ow;

        float acc = __ldg(&b_ptr[c]);
        const float *in_c = in + c * hw;
        const float *wk = w_ptr + c * 9;
        int iy0 = oy * 2 - 1;
        int ix0 = ox * 2 - 1;

        #pragma unroll
        for (int ky = 0; ky < 3; ky++) {
            int iy = iy0 + ky;
            if ((unsigned)iy < (unsigned)h) {
                const float *irow = in_c + iy * w;
                #pragma unroll
                for (int kx = 0; kx < 3; kx++) {
                    int ix = ix0 + kx;
                    if ((unsigned)ix < (unsigned)w) {
                        acc = fmaf(irow[ix], __ldg(&wk[ky * 3 + kx]), acc);
                    }
                }
            }
        }
        out[idx] = d_hardswish(acc);
    }
}

__device__ void d_dwconv5x5_s1(
    const float * __restrict__ in,
    float * __restrict__ out,
    const float * __restrict__ w_ptr,
    const float * __restrict__ b_ptr,
    int ch, int h, int w
) {
    int hw = h * w;
    int total = ch * hw;

    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        int c = idx / hw;
        int rem = idx - c * hw;
        int oy = rem / w;
        int ox = rem - oy * w;

        float acc = __ldg(&b_ptr[c]);
        const float *in_c = in + c * hw;
        const float *wk = w_ptr + c * 25;
        int iy0 = oy - 2;
        int ix0 = ox - 2;

        #pragma unroll
        for (int ky = 0; ky < 5; ky++) {
            int iy = iy0 + ky;
            if ((unsigned)iy < (unsigned)h) {
                const float *irow = in_c + iy * w;
                #pragma unroll
                for (int kx = 0; kx < 5; kx++) {
                    int ix = ix0 + kx;
                    if ((unsigned)ix < (unsigned)w) {
                        acc = fmaf(irow[ix], __ldg(&wk[ky * 5 + kx]), acc);
                    }
                }
            }
        }
        out[idx] = d_hardswish(acc);
    }
}

/* 4-output-channel register-tiled PWConv: 4x less input read traffic, 100% warp-coalesced! */
__device__ void d_pwconv(
    const float * __restrict__ in,
    float * __restrict__ out,
    const float * __restrict__ residual,
    const float * __restrict__ w_ptr,
    const float * __restrict__ b_ptr,
    int in_ch, int out_ch, int h, int w
) {
    int hw = h * w;
    int oc_groups = out_ch >> 2;
    int total = oc_groups * hw;

    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        int og = idx / hw;
        int pos = idx - og * hw;
        int oc = og << 2;

        float a0 = __ldg(&b_ptr[oc + 0]);
        float a1 = __ldg(&b_ptr[oc + 1]);
        float a2 = __ldg(&b_ptr[oc + 2]);
        float a3 = __ldg(&b_ptr[oc + 3]);

        if (residual) {
            a0 += residual[(oc + 0) * hw + pos];
            a1 += residual[(oc + 1) * hw + pos];
            a2 += residual[(oc + 2) * hw + pos];
            a3 += residual[(oc + 3) * hw + pos];
        }

        const float *w0 = w_ptr + (oc + 0) * in_ch;
        const float *w1 = w_ptr + (oc + 1) * in_ch;
        const float *w2 = w_ptr + (oc + 2) * in_ch;
        const float *w3 = w_ptr + (oc + 3) * in_ch;

        for (int ic = 0; ic < in_ch; ic++) {
            float xv = in[ic * hw + pos];
            a0 = fmaf(xv, __ldg(&w0[ic]), a0);
            a1 = fmaf(xv, __ldg(&w1[ic]), a1);
            a2 = fmaf(xv, __ldg(&w2[ic]), a2);
            a3 = fmaf(xv, __ldg(&w3[ic]), a3);
        }

        out[(oc + 0) * hw + pos] = d_hardswish(a0);
        out[(oc + 1) * hw + pos] = d_hardswish(a1);
        out[(oc + 2) * hw + pos] = d_hardswish(a2);
        out[(oc + 3) * hw + pos] = d_hardswish(a3);
    }

    /* Tail output channels when out_ch % 4 != 0 (e.g. c1=30, c2=14, c2=42) */
    int oc_base = oc_groups << 2;
    int rem_ch = out_ch - oc_base;
    if (rem_ch > 0) {
        int tail_total = rem_ch * hw;
        for (int idx = threadIdx.x; idx < tail_total; idx += blockDim.x) {
            int oc = oc_base + idx / hw;
            int pos = idx % hw;
            float acc = __ldg(&b_ptr[oc]);
            if (residual) acc += residual[oc * hw + pos];
            const float *w_oc = w_ptr + oc * in_ch;
            for (int ic = 0; ic < in_ch; ic++) {
                acc = fmaf(in[ic * hw + pos], __ldg(&w_oc[ic]), acc);
            }
            out[oc * hw + pos] = d_hardswish(acc);
        }
    }
}

__global__ void tkh_fused_batch_kernel(
    const uint8_t * __restrict__ rgb_batch,
    int batch_size,
    int img_size,
    GpuModel gm,
    float * __restrict__ scratch_pool,
    size_t slot_a_len,
    size_t slot_b_len,
    size_t slot_r_len,
    float * __restrict__ out_scores
) {
    __shared__ float s_feat[6 * 224];

    size_t slot_stride = slot_a_len + slot_b_len + slot_r_len;
    float *buf_a = scratch_pool + (size_t)blockIdx.x * slot_stride;
    float *buf_b = buf_a + slot_a_len;
    float *buf_r = buf_b + slot_b_len;

    size_t img_stride = (size_t)img_size * img_size * 3;
    int c0 = gm.c0, c1 = gm.c1, c2 = gm.c2, in_ch = gm.in_ch;

    for (int img_idx = blockIdx.x; img_idx < batch_size; img_idx += gridDim.x) {
        const uint8_t *rgb = rgb_batch + (size_t)img_idx * img_stride;
        int h = img_size, w = img_size;

        d_rgb_to_ycbcr(rgb, buf_a, h, w, in_ch);
        __syncthreads();

        /* 0: Stem 3x3 s2 */
        d_conv3x3_s2_stem(buf_a, buf_b, gm.d_w + gm.w_off[0], gm.d_b + gm.b_off[0], h, w, in_ch, c0);
        h >>= 1; w >>= 1;
        __syncthreads();

        /* 1: DW 3x3 s2 */
        d_dwconv3x3_s2(buf_b, buf_a, gm.d_w + gm.w_off[1], gm.d_b + gm.b_off[1], c0, h, w);
        h >>= 1; w >>= 1;
        __syncthreads();

        /* 2: PW c0 -> c1 */
        d_pwconv(buf_a, buf_r, NULL, gm.d_w + gm.w_off[2], gm.d_b + gm.b_off[2], c0, c1, h, w);
        __syncthreads();

        /* 3: DW 5x5 s1 */
        d_dwconv5x5_s1(buf_r, buf_a, gm.d_w + gm.w_off[3], gm.d_b + gm.b_off[3], c1, h, w);
        __syncthreads();

        /* 4: PW c1 -> c1 + residual */
        d_pwconv(buf_a, buf_b, buf_r, gm.d_w + gm.w_off[4], gm.d_b + gm.b_off[4], c1, c1, h, w);
        __syncthreads();

        /* 5: DW 3x3 s2 */
        d_dwconv3x3_s2(buf_b, buf_a, gm.d_w + gm.w_off[5], gm.d_b + gm.b_off[5], c1, h, w);
        h >>= 1; w >>= 1;
        __syncthreads();

        /* 6: PW c1 -> c2 */
        d_pwconv(buf_a, buf_r, NULL, gm.d_w + gm.w_off[6], gm.d_b + gm.b_off[6], c1, c2, h, w);
        __syncthreads();

        /* 7: DW 5x5 s1 */
        d_dwconv5x5_s1(buf_r, buf_a, gm.d_w + gm.w_off[7], gm.d_b + gm.b_off[7], c2, h, w);
        __syncthreads();

        /* 8: PW c2 -> c2 + residual */
        d_pwconv(buf_a, buf_b, buf_r, gm.d_w + gm.w_off[8], gm.d_b + gm.b_off[8], c2, c2, h, w);
        __syncthreads();

        /* 9: DW 3x3 s2 */
        d_dwconv3x3_s2(buf_b, buf_a, gm.d_w + gm.w_off[9], gm.d_b + gm.b_off[9], c2, h, w);
        h >>= 1; w >>= 1;
        __syncthreads();

        /* GAP + GMP + 2x2 AvgPool (1 thread per channel c < c2) */
        if (threadIdx.x < c2) {
            int c = threadIdx.x;
            int hw = h * w;
            int hh = h >> 1, ww = w >> 1;
            float inv_hw = 1.0f / (float)hw;
            float inv_q = 1.0f / (float)(hh * ww);
            const float *fm = buf_a + c * hw;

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
            s_feat[c] = sum * inv_hw;
            s_feat[c2 + c] = mx;
            s_feat[2 * c2 + c * 4 + 0] = q00 * inv_q;
            s_feat[2 * c2 + c * 4 + 1] = q01 * inv_q;
            s_feat[2 * c2 + c * 4 + 2] = q10 * inv_q;
            s_feat[2 * c2 + c * 4 + 3] = q11 * inv_q;
        }
        __syncthreads();

        /* 10: Linear + Sigmoid */
        if (threadIdx.x == 0) {
            int feat_dim = 6 * c2;
            const float *wh = gm.d_w + gm.w_off[10];
            float logit = __ldg(&gm.d_b[gm.b_off[10]]);
            for (int i = 0; i < feat_dim; i++) {
                logit = fmaf(s_feat[i], __ldg(&wh[i]), logit);
            }
            out_scores[img_idx] = 1.0f / (1.0f + expf(-logit));
        }
        __syncthreads();
    }
}

int main(int argc, char **argv) {
    const char *model_dir = (argc > 1) ? argv[1] : "release/models";

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("================================================================================\n");
    printf(" tiny-koharu Pure CUDA Fused Engine Benchmark (Zero PyTorch / Zero cuDNN)\n");
    printf(" GPU: %s (SM %d.%d, %d SMs, L2=%.1f MB, VRAM=%.1f GB)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (double)prop.l2CacheSize / (1024.0 * 1024.0),
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    printf("================================================================================\n");

    struct {
        const char *name;
        int img_size;
        int batch;
        int iters;
    } specs[5] = {
        { "tiny-koharu-e2k-comic", 128, 2048, 80 },
        { "tiny-koharu-e2k",       128, 2048, 60 },
        { "tiny-koharu-e8k",       128, 2048, 40 },
        { "tiny-koharu-30k",       256,  512, 30 },
        { "tiny-koharu-120k",      256,  256, 20 },
    };

    /* Deterministic test image (same xorshift32 seed as PID 1 CPU benchmark!) */
    static uint8_t img128[128 * 128 * 3];
    static uint8_t img256[256 * 256 * 3];
    uint32_t x = 0x12345678u;
    for (size_t i = 0; i < sizeof(img128); i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; img128[i] = (uint8_t)x; }
    for (size_t i = 0; i < sizeof(img256); i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; img256[i] = (uint8_t)x; }

    printf("%-22s | %8s | %7s | %14s | %14s\n", "Model", "Score", "Batch", "Kernel Only", "H2D+Kern+D2H");
    printf("--------------------------------------------------------------------------------\n");

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    for (int m = 0; m < 5; m++) {
        char path[512];
        snprintf(path, sizeof(path), "%s/%s.tkh2", model_dir, specs[m].name);
        GpuModel gm = load_tkh2_to_gpu(path);

        int sz = specs[m].img_size;
        int B = specs[m].batch;
        size_t img_bytes = (size_t)sz * sz * 3;
        size_t batch_bytes = (size_t)B * img_bytes;

        /* Pinned host batch buffer */
        uint8_t *h_batch = NULL;
        float *h_scores = NULL;
        CUDA_CHECK(cudaMallocHost(&h_batch, batch_bytes));
        CUDA_CHECK(cudaMallocHost(&h_scores, (size_t)B * sizeof(float)));
        const uint8_t *src = (sz == 128) ? img128 : img256;
        for (int b = 0; b < B; b++) memcpy(h_batch + (size_t)b * img_bytes, src, img_bytes);

        uint8_t *d_batch = NULL;
        float *d_scores = NULL;
        CUDA_CHECK(cudaMalloc(&d_batch, batch_bytes));
        CUDA_CHECK(cudaMalloc(&d_scores, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_batch, h_batch, batch_bytes, cudaMemcpyHostToDevice));

        /* Exact per-slot scratchpad sizes */
        size_t s_rgb = (size_t)sz * sz * gm.in_ch;
        size_t s_st  = (size_t)(sz >> 1) * (sz >> 1) * gm.c0;
        size_t s_c1  = (size_t)(sz >> 2) * (sz >> 2) * gm.c1;
        size_t s_c2  = (size_t)(sz >> 3) * (sz >> 3) * gm.c2;
        size_t slot_a = (s_rgb > s_st) ? s_rgb : s_st;
        if (s_c1 > slot_a) slot_a = s_c1;
        if (s_c2 > slot_a) slot_a = s_c2;
        size_t slot_b = slot_a;
        size_t slot_r = (s_c1 > s_c2) ? s_c1 : s_c2;

        int grid = prop.multiProcessorCount * ((sz == 128) ? 4 : 2);
        if (grid > B) grid = B;
        float *d_scratch = NULL;
        CUDA_CHECK(cudaMalloc(&d_scratch, (size_t)grid * (slot_a + slot_b + slot_r) * sizeof(float)));

        /* Warmup */
        for (int w = 0; w < 5; w++) {
            tkh_fused_batch_kernel<<<grid, 256>>>(d_batch, B, sz, gm, d_scratch, slot_a, slot_b, slot_r, d_scores);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        /* 1. Kernel-only throughput (images already in VRAM) */
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int it = 0; it < specs[m].iters; it++) {
            tkh_fused_batch_kernel<<<grid, 256>>>(d_batch, B, sz, gm, d_scratch, slot_a, slot_b, slot_r, d_scores);
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms_kern = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_kern, ev0, ev1));
        double ips_kern = ((double)B * specs[m].iters) / (ms_kern * 1e-3);

        /* 2. End-to-end (H2D pinned copy + Kernel + D2H copy) */
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int it = 0; it < specs[m].iters; it++) {
            CUDA_CHECK(cudaMemcpyAsync(d_batch, h_batch, batch_bytes, cudaMemcpyHostToDevice));
            tkh_fused_batch_kernel<<<grid, 256>>>(d_batch, B, sz, gm, d_scratch, slot_a, slot_b, slot_r, d_scores);
            CUDA_CHECK(cudaMemcpyAsync(h_scores, d_scores, (size_t)B * sizeof(float), cudaMemcpyDeviceToHost));
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms_e2e = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_e2e, ev0, ev1));
        double ips_e2e = ((double)B * specs[m].iters) / (ms_e2e * 1e-3);

        printf("%-22s | %.6f | %7d | %12.0f/s | %12.0f/s\n",
               specs[m].name, h_scores[0], B, ips_kern, ips_e2e);

        cudaFree(d_scratch);
        cudaFree(d_scores);
        cudaFree(d_batch);
        cudaFreeHost(h_scores);
        cudaFreeHost(h_batch);
        free_gpu_model(&gm);
    }
    printf("--------------------------------------------------------------------------------\n");
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return 0;
}
