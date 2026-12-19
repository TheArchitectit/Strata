// src/museglimmer/muse_impl.cuh - the Muse Glimmer 30B load, state and one-token forward that the exactness reference
// (muse_ref.cu) and the serve engine (muse_engine.cu) share.  Included by one translation unit each.
#pragma once
#include "strata/artifact/gguf_reader.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#define CK(x)                                                                  \
    do {                                                                       \
        const cudaError_t e_ = (x);                                            \
        if (e_ != cudaSuccess) {                                               \
            std::fprintf(stderr, "muse-ref: %s:%d: %s\n", __FILE__, __LINE__,  \
                         cudaGetErrorString(e_));                              \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

namespace {

enum : int { T_F32 = 0, T_F16 = 1, T_Q8_0 = 8, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_IQ4_XS = 23, T_BF16 = 30 };

int g_dump = 0;   // MUSE_DUMP=1 prints the first values of each stage

void dump3(const char* tag, int l, const float* d) {
    if (!g_dump) return;
    float v[3];
    cudaMemcpy(v, d, sizeof v, cudaMemcpyDeviceToHost);
    std::fprintf(stderr, "muse-ref: %s l=%d %.6f %.6f %.6f\n", tag, l, v[0], v[1], v[2]);
}

__device__ __forceinline__ float h2f(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e == 0) {
        const float v = ldexpf((float) m, -24);
        return s ? -v : v;
    }
    const uint32_t f = e == 31 ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112) << 23) | (m << 13));
    return __uint_as_float(f);
}
__device__ __forceinline__ uint16_t ld16(const uint8_t* p) { return (uint16_t) (p[0] | (p[1] << 8)); }

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __constant__ int8_t kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

/// The 32 values of chunk `c` of one row (`row` = the row's first byte).
template <int T> __device__ void deq32(const uint8_t* row, int c, float* out) {
    if constexpr (T == T_F32) {
        const float* r = (const float*) row + 32 * c;
        for (int l = 0; l < 32; ++l) out[l] = r[l];
    } else if constexpr (T == T_F16) {
        const uint8_t* r = row + 64 * c;
        for (int l = 0; l < 32; ++l) out[l] = h2f(ld16(r + 2 * l));
    } else if constexpr (T == T_BF16) {
        const uint8_t* r = row + 64 * c;
        for (int l = 0; l < 32; ++l) out[l] = __uint_as_float((uint32_t) ld16(r + 2 * l) << 16);
    } else if constexpr (T == T_Q8_0) {
        const uint8_t* b = row + 34 * c;
        const float d = h2f(ld16(b));
        const int8_t* q = (const int8_t*) (b + 2);
        for (int l = 0; l < 32; ++l) out[l] = d * (float) q[l];
    } else if constexpr (T == T_Q4_K) {
        const uint8_t* b = row + 144 * (c >> 3);
        const int j = c & 7;
        const float d = h2f(ld16(b)), dmin = h2f(ld16(b + 2));
        int sc, m;
        scale_min_k4(j, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const uint8_t* qs = b + 16 + 32 * (j >> 1);
        for (int l = 0; l < 32; ++l) out[l] = d1 * (float) ((j & 1) ? (qs[l] >> 4) : (qs[l] & 0xF)) - m1;
    } else if constexpr (T == T_Q5_K) {
        const uint8_t* b = row + 176 * (c >> 3);
        const int j = c & 7;
        const float d = h2f(ld16(b)), dmin = h2f(ld16(b + 2));
        int sc, m;
        scale_min_k4(j, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const uint8_t* qh = b + 16;
        const uint8_t* qs = b + 48 + 32 * (j >> 1);
        for (int l = 0; l < 32; ++l) {
            const int q = ((j & 1) ? (qs[l] >> 4) : (qs[l] & 0xF)) + ((qh[l] >> j) & 1 ? 16 : 0);
            out[l] = d1 * (float) q - m1;
        }
    } else if constexpr (T == T_Q6_K) {
        const uint8_t* b = row + 210 * (c >> 3);
        const int j = c & 7, n = j >> 2, r = j & 3;
        const uint8_t* ql = b + 64 * n;
        const uint8_t* qh = b + 128 + 32 * n;
        const int8_t* sc = (const int8_t*) (b + 192) + 8 * n;
        const float d = h2f(ld16(b + 208));
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            int q;
            if (r == 0) q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
            else if (r == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
            else if (r == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
            out[l] = d * (float) sc[is + 2 * r] * (float) (q - 32);
        }
    } else if constexpr (T == T_IQ4_XS) {
        // block 136 bytes: d (f16), scales_h (u16), scales_l[4], qs[128]; one block is 256 values (8 chunks of 32)
        const uint8_t* b = row + 136 * (c >> 3);
        const int ib = c & 7;
        const float d = h2f(ld16(b));
        const uint16_t scales_h = ld16(b + 2);
        const uint8_t* scales_l = b + 4;
        const uint8_t* qs = b + 8 + 16 * ib;
        const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * (float) (ls - 32);
        for (int j = 0; j < 16; ++j) {
            out[j] = dl * (float) kvalues_iq4nl[qs[j] & 0xf];
            out[j + 16] = dl * (float) kvalues_iq4nl[qs[j] >> 4];
        }
    }
}

__device__ float block_sum(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}

constexpr int kThreads = 128;

/// y[o] = W[o] . x for row o (grid.x = n_out): one block per row.
template <int T>
__global__ void k_gemv(const uint8_t* W, size_t row_bytes, int n_in, const float* x, float* y, int n_out) {
    __shared__ float sh[kThreads];
    const int o = blockIdx.x;
    const uint8_t* row = W + (size_t) o * row_bytes;
    float acc = 0.f, v[32];
    for (int c = threadIdx.x; c < n_in / 32; c += blockDim.x) {
        deq32<T>(row, c, v);
        const float* xc = x + 32 * c;
        for (int l = 0; l < 32; ++l) acc += v[l] * xc[l];
    }
    acc = block_sum(acc, sh);
    if (threadIdx.x == 0) y[o] = acc;
}

template <int T> __global__ void k_row(const uint8_t* W, size_t row_bytes, int row, int n, float* out) {
    const uint8_t* r = W + (size_t) row * row_bytes;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < n / 32; c += gridDim.x * blockDim.x) deq32<T>(r, c, out + 32 * c);
}

/// y = x / sqrt(mean(x^2) + eps) * w, per group of n (grid = groups); w (length n) may be null.
__global__ void k_rms(const float* x, const float* w, float* y, int n, float eps) {
    __shared__ float sh[kThreads];
    const float* xg = x + (size_t) blockIdx.x * n;
    float* yg = y + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xg[i] * xg[i];
    s = block_sum(s, sh);
    const float r = 1.0f / sqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yg[i] = xg[i] * r * (w ? w[i] : 1.0f);
}

__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }
__device__ __forceinline__ float sigm(float v) { return 1.0f / (1.0f + expf(-v)); }

/// Per-head RMS norm on q or k (grid = heads): q/k are written in place.
__global__ void k_qk_norm(float* qk, const float* w, int D, float eps) {
    __shared__ float sh[kThreads];
    float* h = qk + (size_t) blockIdx.x * D;
    float s = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += h[i] * h[i];
    s = block_sum(s, sh);
    const float r = 1.0f / sqrtf(s / (float) D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) h[i] *= r * w[i];
}

/// NORM (adjacent-pair) RoPE over the first n_rot dims, in place, per head (grid = heads).
__global__ void k_rope(float* qk, int D, int n_rot, int pos, float base) {
    float* h = qk + (size_t) blockIdx.x * D;
    const int half = n_rot / 2;
    if (threadIdx.x < half) {
        const int i = threadIdx.x;
        const float theta = (float) pos * powf(base, -2.0f * (float) i / (float) n_rot);
        const float cs = cosf(theta), sn = sinf(theta);
        const int a_i = 2 * i, b_i = 2 * i + 1;
        const float a = h[a_i], b = h[b_i];
        h[a_i] = a * cs - b * sn;
        h[b_i] = a * sn + b * cs;
    }
}

/// k and v of this position into the cache.
__global__ void k_append(float* kc, float* vc, const float* k, const float* v, int pos, int ctx, int HKV, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HKV * D) return;
    ((float*) kc)[(size_t) pos * HKV * D + i] = k[i];
    ((float*) vc)[(size_t) pos * HKV * D + i] = v[i];
}

/// The same, half width (--kv fp16).
__global__ void k_append16(__half* kc, __half* vc, const float* k, const float* v, int pos, int HKV, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HKV * D) return;
    kc[(size_t) pos * HKV * D + i] = __float2half(k[i]);
    vc[(size_t) pos * HKV * D + i] = __float2half(v[i]);
}

constexpr int kTile = 4096;   // scores per pass: a row is read in tiles of this many positions (online softmax)

__device__ float block_max(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}

/// softmax(q k^T * scale) v for one query head per block (GQA: KV head = head / (H / HKV)) over [p0, pos],
/// times sigmoid(gate).  A row longer than kTile runs online (flash) over tiles; a row that fits one tile is the
/// plain softmax, in the same arithmetic order.  A ring is the window cache's cell count (a position lives at
/// p % ring); 0 reads linearly.
__global__ void k_attn(const float* q, const float* kc, const float* vc, const float* gate, float* out, int H, int HKV,
                       int D, int pos, int p0, int ctx, int ring, float scale) {
    extern __shared__ float sc[];   // one tile of scores
    __shared__ float sh[kThreads];
    const int h = blockIdx.x, kvh = h / (H / HKV);
    const float* qh = q + (size_t) h * D;
    const int n_pos = pos + 1 - p0;
    const bool has = threadIdx.x < D;
    float m = -INFINITY, l = 0.f, a = 0.f;   // the running max, the running denominator, this thread's output element
    for (int beg = 0; beg < n_pos; beg += kTile) {
        const int n = min(kTile, n_pos - beg);
        for (int p = threadIdx.x; p < n; p += blockDim.x) {
            const int c = ring ? (p0 + beg + p) % ring : p0 + beg + p;
            const float* kp = kc + ((size_t) c * HKV + kvh) * D;
            float s = 0.f;
            for (int i = 0; i < D; ++i) s += qh[i] * kp[i];
            sc[p] = s * scale;
        }
        __syncthreads();
        float mx = -INFINITY;
        for (int p = threadIdx.x; p < n; p += blockDim.x) mx = fmaxf(mx, sc[p]);
        mx = block_max(mx, sh);
        const float nm = fmaxf(m, mx), corr = expf(m - nm);
        float sum = 0.f;
        for (int p = threadIdx.x; p < n; p += blockDim.x) {
            sc[p] = expf(sc[p] - nm);
            sum += sc[p];
        }
        sum = block_sum(sum, sh);
        if (has) {
            a *= corr;
            for (int p = 0; p < n; ++p)
                a += sc[p] * vc[((size_t) ((ring ? (p0 + beg + p) % ring : p0 + beg + p) * HKV) + kvh) * D + threadIdx.x];
        }
        l = l * corr + sum;
        m = nm;
        __syncthreads();
    }
    if (has) out[(size_t) h * D + threadIdx.x] = a / l * sigm(gate[(size_t) h * D + threadIdx.x]);
}

__global__ void k_attn16(const float* q, const __half* kc, const __half* vc, const float* gate, float* out, int H,
                         int HKV, int D, int pos, int p0, int ctx, int ring, float scale) {
    extern __shared__ float sc[];
    __shared__ float sh[kThreads];
    const int h = blockIdx.x, kvh = h / (H / HKV);
    const float* qh = q + (size_t) h * D;
    const int n_pos = pos + 1 - p0;
    const bool has = threadIdx.x < D;
    float m = -INFINITY, l = 0.f, a = 0.f;
    for (int beg = 0; beg < n_pos; beg += kTile) {
        const int n = min(kTile, n_pos - beg);
        for (int p = threadIdx.x; p < n; p += blockDim.x) {
            const int c = ring ? (p0 + beg + p) % ring : p0 + beg + p;
            const __half* kp = kc + ((size_t) c * HKV + kvh) * D;
            float s = 0.f;
            for (int i = 0; i < D; ++i) s += qh[i] * __half2float(kp[i]);
            sc[p] = s * scale;
        }
        __syncthreads();
        float mx = -INFINITY;
        for (int p = threadIdx.x; p < n; p += blockDim.x) mx = fmaxf(mx, sc[p]);
        mx = block_max(mx, sh);
        const float nm = fmaxf(m, mx), corr = expf(m - nm);
        float sum = 0.f;
        for (int p = threadIdx.x; p < n; p += blockDim.x) {
            sc[p] = expf(sc[p] - nm);
            sum += sc[p];
        }
        sum = block_sum(sum, sh);
        if (has) {
            a *= corr;
            for (int p = 0; p < n; ++p)
                a += sc[p] * __half2float(
                                vc[((size_t) ((ring ? (p0 + beg + p) % ring : p0 + beg + p) * HKV) + kvh) * D + threadIdx.x]);
        }
        l = l * corr + sum;
        m = nm;
        __syncthreads();
    }
    if (has) out[(size_t) h * D + threadIdx.x] = a / l * sigm(gate[(size_t) h * D + threadIdx.x]);
}

__global__ void k_swiglu(const float* g, const float* u, float* h, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = silu(g[i]) * u[i];
}
__global__ void k_add(float* x, const float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}
/// The output multiplier, in place.
__global__ void k_scale(float* x, int n, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= scale;
}
/// The final tanh softcap, in place.
__global__ void k_softcap(float* x, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] / cap);
}

// ------------------------------------------------------------------------------------------------ the model
struct Tensor {
    const uint8_t* d = nullptr;   // device
    const uint8_t* h = nullptr;   // pinned host (a tiered tensor: streamed into the scratch before each use)
    int type = -1;
    std::vector<int64_t> shape;
    size_t row_bytes = 0;
    size_t bytes() const { return row_bytes * (size_t) shape[1]; }
};

size_t row_bytes_of(int type, int64_t n) {
    int be = 0, bb = 0;
    if (!strata::block_geometry((uint32_t) type, be, bb)) return 0;
    return (size_t) (n / be) * (size_t) bb;
}

struct Model;

template <int T> void gemv_t(const uint8_t* w, size_t row_bytes, int64_t n_in, int64_t n_out, const float* x,
                             float* y) {
    k_gemv<T><<<(int) n_out, kThreads>>>(w, row_bytes, (int) n_in, x, y, (int) n_out);
}

void gemv_rows(const Tensor& w, const float* x, float* y) {
    switch (w.type) {
    case T_F32: gemv_t<T_F32>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_F16: gemv_t<T_F16>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_BF16: gemv_t<T_BF16>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_Q8_0: gemv_t<T_Q8_0>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_Q4_K: gemv_t<T_Q4_K>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_Q5_K: gemv_t<T_Q5_K>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_Q6_K: gemv_t<T_Q6_K>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_IQ4_XS: gemv_t<T_IQ4_XS>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    default:
        std::fprintf(stderr, "muse-ref: no kernel for ggml type %d\n", w.type);
        std::exit(1);
    }
    CK(cudaGetLastError());
}

/// y = W x.  A tiered tensor's bytes are copied from pinned host memory into the model's scratch first (the same
/// quantized bytes the resident copy would hold, so the numbers do not change).
void gemv(const Model& m, const Tensor& w, const float* x, float* y);

/// A 1-D tensor as f32 on the device (F32 as is, BF16/F16 widened at load).
struct Model {
    int64_t n_embd = 0, n_layers = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_ff = 0, n_vocab = 0;
    int64_t n_rot = 128, swa = 2048, mtp = 0, eos = -1;
    float eps = 1e-5f, post_eps = 1e-8f, rope_base = 500000.f, logit_scale = 1.f, softcap = 0.f;
    std::vector<char> swa_layer;   // the pack's attention.sliding_window_pattern; empty => every 4th layer full
    std::map<std::string, Tensor> t;
    std::map<std::string, float*> f32;
    // tiering: the FFN tensors of layers at or past hot_ffn stream from pinned host memory, a whole layer's three
    // tensors into one of two scratch blobs, so the next layer's copy runs under the current layer's multiplies.
    static constexpr int kSlots = 2;
    int64_t hot_ffn = -1;
    size_t scratch_bytes = 0;                   // per slot (the largest layer's ffn blob)
    std::map<std::string, size_t> off;          // a tiered tensor's byte offset in its layer's blob
    uint8_t* sbuf[kSlots] = {};
    cudaStream_t cstream = nullptr;
    cudaEvent_t sready[kSlots] = {}, sfree[kSlots] = {};
    uint64_t tiered_bytes = 0;                  // what one token streams out of host memory

    const Tensor& W(const std::string& n) const {
        auto it = t.find(n);
        if (it == t.end()) {
            std::fprintf(stderr, "muse-ref: missing tensor %s\n", n.c_str());
            std::exit(1);
        }
        return it->second;
    }
    const float* F(const std::string& n) const {
        auto it = f32.find(n);
        if (it == f32.end()) {
            std::fprintf(stderr, "muse-ref: missing vector %s\n", n.c_str());
            std::exit(1);
        }
        return it->second;
    }
};

void gemv(const Model& m, const Tensor& w, const float* x, float* y) {
    if (!w.h) {
        gemv_rows(w, x, y);
        return;
    }
    // the pipelined path (forward's FFN) uses the slot ring; this is the one-off fallback
    CK(cudaStreamSynchronize(m.cstream));
    CK(cudaMemcpyAsync(m.sbuf[0], w.h, w.bytes(), cudaMemcpyHostToDevice, m.cstream));
    CK(cudaStreamSynchronize(m.cstream));
    Tensor r = w;
    r.d = m.sbuf[0];
    gemv_rows(r, x, y);
}

float h2f_host(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e == 0) return (s ? -1.f : 1.f) * std::ldexp((float) m, -24);
    const uint32_t f = e == 31 ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112) << 23) | (m << 13));
    float r;
    std::memcpy(&r, &f, 4);
    return r;
}

int64_t meta_u(const strata::GgufFile& f, const std::string& k, bool& ok) {
    const strata::MetaValue* v = f.get(k);
    if (!v || !v->is_num()) {
        ok = false;
        return 0;
    }
    return (int64_t) v->u;
}

/// The FFN tensors of layers hot_ffn and past go to pinned host memory (tiering); a negative hot_ffn keeps all resident.
bool load(const std::string& path, Model& m, std::string& err, int hot_ffn = -1) {
    const auto t0 = std::chrono::steady_clock::now();
    m.hot_ffn = hot_ffn;
    const strata::GgufModel gm = strata::GgufModel::open(path);
    const strata::GgufFile& f0 = gm.shard(0);
    if (!strata::check_architecture_muse_glimmer(f0).empty()) {
        err = strata::check_architecture_muse_glimmer(f0);
        return false;
    }
    bool ok = true;
    const std::string p = "muse-glimmer.";
    m.n_layers = meta_u(f0, p + "block_count", ok);
    m.n_embd = meta_u(f0, p + "embedding_length", ok);
    m.n_ff = meta_u(f0, p + "feed_forward_length", ok);
    m.n_head = meta_u(f0, p + "attention.head_count", ok);
    m.n_head_kv = meta_u(f0, p + "attention.head_count_kv", ok);
    m.head_dim = meta_u(f0, p + "attention.key_length", ok);
    m.n_rot = meta_u(f0, p + "rope.dimension_count", ok);
    if (!ok) {
        ok = true;
        m.n_rot = m.head_dim;
    }
    m.swa = meta_u(f0, p + "attention.sliding_window", ok);
    if (const strata::MetaValue* pat = f0.get(p + "attention.sliding_window_pattern"); pat && pat->count > 0) {
        m.swa_layer.clear();
        for (size_t i = 0; i < pat->items.size(); ++i) m.swa_layer.push_back(pat->items[i].num() != 0 ? 1 : 0);
    }
    if (const strata::MetaValue* v = f0.get(p + "attention.layer_norm_rms_epsilon")) m.eps = (float) v->num();
    if (const strata::MetaValue* v = f0.get(p + "rope.freq_base")) m.rope_base = (float) v->num();
    if (const strata::MetaValue* v = f0.get(p + "logit_scale")) m.logit_scale = (float) v->num();
    if (const strata::MetaValue* v = f0.get(p + "final_logit_softcapping")) m.softcap = (float) v->num();
    if (const strata::MetaValue* v = f0.get(p + "nextn_predict_layers")) m.mtp = (int64_t) v->u;
    if (const strata::MetaValue* v = f0.get("tokenizer.ggml.eos_token_id")) m.eos = (int64_t) v->u;
    if (!ok || m.n_layers <= 0 || m.n_embd <= 0 || m.n_head <= 0 || m.head_dim <= 0) {
        err = "muse-glimmer metadata incomplete";
        return false;
    }
    const strata::MetaValue* tok = f0.get("tokenizer.ggml.tokens");
    m.n_vocab = tok ? (int64_t) tok->count : 0;
    if (m.n_vocab <= 0) {
        err = "missing tokenizer.ggml.tokens";
        return false;
    }
    size_t count = 0;
    uint64_t bytes = 0;
    std::map<int64_t, size_t> blob_bytes;   // per tiered layer, its FFN blob's size so far
    for (size_t s = 0; s < gm.size(); ++s) {
        const strata::GgufFile& f = gm.shard(s);
        for (const strata::TensorInfo& ti : f.tensors()) {
            if (ti.name.rfind("blk." + std::to_string(m.n_layers) + ".", 0) == 0) continue;   // no MTP block in 30B
            const uint64_t nb = strata::tensor_payload_bytes(ti);
            const uint8_t* src = f.tensor_data(ti);
            bool one_d = true;
            for (size_t i = 1; i < ti.shape.size(); ++i)
                if (ti.shape[i] != 1) one_d = false;
            if (one_d) {
                std::vector<float> h(ti.elements());
                if (ti.type == T_F32) std::memcpy(h.data(), src, h.size() * 4);
                else if (ti.type == T_BF16)
                    for (size_t i = 0; i < h.size(); ++i) {
                        const uint32_t u = (uint32_t) (src[2 * i] | (src[2 * i + 1] << 8)) << 16;
                        std::memcpy(&h[i], &u, 4);
                    }
                else if (ti.type == T_F16)
                    for (size_t i = 0; i < h.size(); ++i) h[i] = h2f_host((uint16_t) (src[2 * i] | (src[2 * i + 1] << 8)));
                else {
                    err = ti.name + ": a 1-D tensor of type " + ti.type_name();
                    return false;
                }
                float* d = nullptr;
                CK(cudaMalloc(&d, h.size() * 4));
                CK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
                m.f32[ti.name] = d;
                bytes += h.size() * 4;
                ++count;
                continue;
            }
            Tensor w;
            w.type = (int) ti.type;
            for (uint64_t dim : ti.shape) w.shape.push_back((int64_t) dim);
            w.row_bytes = row_bytes_of(w.type, w.shape[0]);
            if (w.row_bytes == 0) {
                err = ti.name + ": no row geometry for type " + ti.type_name();
                return false;
            }
            uint8_t* d = nullptr;
            // a tiered tensor (the FFN of a layer at or past hot_ffn): pinned host memory, streamed into the scratch
            bool cold = false;
            if (hot_ffn >= 0 && ti.name.rfind("blk.", 0) == 0 && ti.shape.size() >= 2 && ti.shape[1] > 1) {
                const size_t dot = ti.name.find('.', 4);
                if (dot != std::string::npos && ti.name.compare(dot, 5, ".ffn_") == 0 &&
                    std::atol(ti.name.c_str() + 4) >= hot_ffn)
                    cold = true;
            }
            if (cold) {
                void* h = nullptr;
                CK(cudaHostAlloc(&h, nb, cudaHostAllocDefault));
                std::memcpy(h, src, nb);
                w.h = (const uint8_t*) h;
                const int64_t l = std::atol(ti.name.c_str() + 4);
                m.off[ti.name] = blob_bytes[l];
                blob_bytes[l] += nb;
                m.scratch_bytes = std::max(m.scratch_bytes, blob_bytes[l]);
                m.tiered_bytes += nb;
            } else {
                CK(cudaMalloc(&d, nb));
                CK(cudaMemcpy(d, src, nb, cudaMemcpyHostToDevice));
                w.d = d;
                bytes += nb;
            }
            m.t[ti.name] = w;
            ++count;
        }
    }
    if (m.scratch_bytes > 0) {
        CK(cudaStreamCreateWithFlags(&m.cstream, cudaStreamNonBlocking));
        for (int i = 0; i < Model::kSlots; ++i) {
            CK(cudaMalloc(&m.sbuf[i], m.scratch_bytes));
            CK(cudaEventCreateWithFlags(&m.sready[i], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&m.sfree[i], cudaEventDisableTiming));
            CK(cudaEventRecord(m.sfree[i], nullptr));
            CK(cudaEventRecord(m.sready[i], nullptr));
        }
    }
    std::fprintf(stderr, "muse-ref: %s: %zu tensors, %.2f GiB on the GPU%s in %.1f s\n", path.c_str(), count,
                 (double) bytes / (1 << 30),
                 m.tiered_bytes ? (", " + std::to_string(m.tiered_bytes / (1u << 20)) + " MiB tiered in host memory")
                                      .c_str()
                                : "",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

struct State {
    int ctx = 4096, pos = 0;
    bool kv16 = false;   // the K / V caches are half width (the serve engine's default; the reference keeps f32)
    float *x, *h, *y, *q, *k, *v, *gate, *att, *fg, *fu, *fh, *logits;
    std::vector<void*> kc, vc;
    std::vector<int> ring;   // cells per layer (a sliding-window layer keeps its window only); 0 = all ctx positions
};

float* dalloc(size_t n) {
    float* p = nullptr;
    CK(cudaMalloc(&p, n * 4));
    CK(cudaMemset(p, 0, n * 4));
    return p;
}

void init_state(const Model& m, State& s) {
    const int N = (int) m.n_embd, FF = (int) m.n_ff, H = (int) m.n_head, HKV = (int) m.n_head_kv, D = (int) m.head_dim;
    s.x = dalloc(N);
    s.h = dalloc(N);
    s.y = dalloc(N);
    s.q = dalloc((size_t) H * D);
    s.k = dalloc((size_t) HKV * D);
    s.v = dalloc((size_t) HKV * D);
    s.gate = dalloc((size_t) H * D);
    s.att = dalloc((size_t) H * D);
    s.fg = dalloc(FF);
    s.fu = dalloc(FF);
    s.fh = dalloc(FF);
    s.logits = dalloc((size_t) m.n_vocab);
    for (int64_t l = 0; l < m.n_layers; ++l) {
        const bool full = m.swa_layer.empty() ? (l % 4) == 3 : !m.swa_layer[(size_t) l];
        const int ring = full || m.swa <= 0 ? 0 : (int) std::min<int64_t>(s.ctx, m.swa);
        void* k = nullptr;
        void* v = nullptr;
        const size_t cells = (size_t) HKV * (size_t) (ring ? ring : s.ctx) * D;
        if (s.kv16) {
            CK(cudaMalloc(&k, cells * 2));
            CK(cudaMalloc(&v, cells * 2));
            CK(cudaMemset(k, 0, cells * 2));
            CK(cudaMemset(v, 0, cells * 2));
        } else {
            k = dalloc(cells);
            v = dalloc(cells);
        }
        s.kc.push_back(k);
        s.vc.push_back(v);
        s.ring.push_back(ring);
    }
    // the attention row is read in tiles of kTile scores, so only one tile of shared memory is ever needed
    CK(cudaFuncSetAttribute((const void*) k_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, kTile * 4));
    CK(cudaFuncSetAttribute((const void*) k_attn16, cudaFuncAttributeMaxDynamicSharedMemorySize, kTile * 4));
}

std::string L(int64_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; }

void embed(const Model& m, State& s, int tok) {
    const Tensor& e = m.W("token_embd.weight");
    const int N = (int) m.n_embd;
    switch (e.type) {
    case T_Q8_0: k_row<T_Q8_0><<<4, 128>>>(e.d, e.row_bytes, tok, N, s.x); break;
    case T_Q4_K: k_row<T_Q4_K><<<4, 128>>>(e.d, e.row_bytes, tok, N, s.x); break;
    case T_Q5_K: k_row<T_Q5_K><<<4, 128>>>(e.d, e.row_bytes, tok, N, s.x); break;
    case T_Q6_K: k_row<T_Q6_K><<<4, 128>>>(e.d, e.row_bytes, tok, N, s.x); break;
    case T_IQ4_XS: k_row<T_IQ4_XS><<<4, 128>>>(e.d, e.row_bytes, tok, N, s.x); break;
    case T_BF16: k_row<T_BF16><<<4, 128>>>(e.d, e.row_bytes, tok, N, s.x); break;
    case T_F16: k_row<T_F16><<<4, 128>>>(e.d, e.row_bytes, tok, N, s.x); break;
    default:
        std::fprintf(stderr, "muse-ref: token_embd type %d has no row reader\n", e.type);
        std::exit(1);
    }
    CK(cudaGetLastError());
}

/// One token through the model at position s.pos; the token's logits in s.logits (skipped, with want_logits false,
/// for prompt rows whose logits nothing reads).
void forward(const Model& m, State& s, int tok, bool want_logits = true) {
    const int N = (int) m.n_embd, H = (int) m.n_head, HKV = (int) m.n_head_kv, D = (int) m.head_dim,
              FF = (int) m.n_ff;
    const int B = 256;
    // the tiered layers, in order: each layer's three FFN tensors land in one scratch blob, and the next layer's
    // copy runs under the current layer's multiplies
    std::vector<int64_t> tl;
    if (m.hot_ffn >= 0)
        for (int64_t l = m.hot_ffn; l < m.n_layers; ++l) tl.push_back(l);
    auto off_of = [&](const std::string& n) { return m.off.find(n) != m.off.end() ? m.off.find(n)->second : 0; };
    auto prefetch = [&](size_t li) {
        if (li >= tl.size()) return;
        const int sl = (int) (li % Model::kSlots);
        CK(cudaStreamWaitEvent(m.cstream, m.sfree[sl], 0));
        for (const char* s : {"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) {
            const std::string n = L(tl[li], s);
            const Tensor& w = m.W(n);
            CK(cudaMemcpyAsync(m.sbuf[sl] + off_of(n), w.h, w.bytes(), cudaMemcpyHostToDevice, m.cstream));
        }
        CK(cudaEventRecord(m.sready[sl], m.cstream));
    };
    if (!tl.empty()) prefetch(0);
    embed(m, s, tok);
    k_rms<<<1, kThreads>>>(s.x, nullptr, s.x, N, m.eps);   // the embedding norm
    dump3("embd_norm", -1, s.x);
    for (int64_t l = 0; l < m.n_layers; ++l) {
        k_rms<<<1, kThreads>>>(s.x, m.F(L(l, "attn_norm.weight")), s.h, N, m.eps);
        dump3("attn_norm", (int) l, s.h);
        gemv(m, m.W(L(l, "attn_q.weight")), s.h, s.q);
        gemv(m, m.W(L(l, "attn_k.weight")), s.h, s.k);
        gemv(m, m.W(L(l, "attn_v.weight")), s.h, s.v);
        gemv(m, m.W(L(l, "attn_gate.weight")), s.h, s.gate);
        dump3("Qcur", (int) l, s.q);
        dump3("Kcur", (int) l, s.k);
        dump3("Vcur", (int) l, s.v);
        k_qk_norm<<<H, kThreads>>>(s.q, m.F(L(l, "attn_q_norm.weight")), D, m.eps);
        k_qk_norm<<<HKV, kThreads>>>(s.k, m.F(L(l, "attn_k_norm.weight")), D, m.eps);
        k_rope<<<H, kThreads>>>(s.q, D, (int) m.n_rot, s.pos, m.rope_base);
        k_rope<<<HKV, kThreads>>>(s.k, D, (int) m.n_rot, s.pos, m.rope_base);
        dump3("Qcur_rope", (int) l, s.q);
        dump3("Kcur_rope", (int) l, s.k);
        const int ring = s.ring[(size_t) l];
        if (s.kv16)
            k_append16<<<(HKV * D + B - 1) / B, B>>>((__half*) s.kc[l], (__half*) s.vc[l], s.k, s.v,
                                                     ring ? s.pos % ring : s.pos, HKV, D);
        else
            k_append<<<(HKV * D + B - 1) / B, B>>>((float*) s.kc[l], (float*) s.vc[l], s.k, s.v,
                                                   ring ? s.pos % ring : s.pos, s.ctx, HKV, D);
        const bool full = m.swa_layer.empty() ? (l % 4) == 3 : !m.swa_layer[(size_t) l];
        const int p0 = full ? 0 : (int) std::max<int64_t>(0, (int64_t) s.pos + 1 - m.swa);
        const size_t sc_bytes = (size_t) std::min<int64_t>(s.pos + 1 - p0, kTile) * sizeof(float);
        if (s.kv16)
            k_attn16<<<H, kThreads, sc_bytes>>>((const float*) s.q, (const __half*) s.kc[l], (const __half*) s.vc[l],
                                                s.gate, s.att, H, HKV, D, s.pos, p0, s.ctx, ring, 1.0f / sqrtf((float) D));
        else
            k_attn<<<H, kThreads, sc_bytes>>>((const float*) s.q, (const float*) s.kc[l], (const float*) s.vc[l],
                                              s.gate, s.att, H, HKV, D, s.pos, p0, s.ctx, ring, 1.0f / sqrtf((float) D));
        dump3("attn_raw", (int) l, s.att);
        gemv(m, m.W(L(l, "attn_output.weight")), s.att, s.y);
        dump3("attn_out", (int) l, s.y);
        k_rms<<<1, kThreads>>>(s.y, m.F(L(l, "post_attention_norm.weight")), s.y, N, m.post_eps);
        k_add<<<(N + B - 1) / B, B>>>(s.x, s.y, N);
        dump3("ffn_inp", (int) l, s.x);
        k_rms<<<1, kThreads>>>(s.x, m.F(L(l, "ffn_norm.weight")), s.h, N, m.eps);
        const bool tiered = !tl.empty() && (int64_t) l >= m.hot_ffn;
        const int sl = tiered ? (int) ((size_t) (l - m.hot_ffn) % Model::kSlots) : 0;
        if (tiered) {
            CK(cudaStreamWaitEvent(nullptr, m.sready[sl], 0));
            prefetch((size_t) (l - m.hot_ffn) + 1);
        }
        auto gv = [&](const char* s, const float* x, float* y) {
            if (!tiered) {
                gemv(m, m.W(L(l, s)), x, y);
                return;
            }
            const std::string n = L(l, s);
            Tensor r = m.W(n);
            r.d = m.sbuf[sl] + off_of(n);
            gemv_rows(r, x, y);
        };
        gv("ffn_gate.weight", s.h, s.fg);
        gv("ffn_up.weight", s.h, s.fu);
        k_swiglu<<<(FF + B - 1) / B, B>>>(s.fg, s.fu, s.fh, FF);
        gv("ffn_down.weight", s.fh, s.y);
        if (tiered) CK(cudaEventRecord(m.sfree[sl], nullptr));
        k_rms<<<1, kThreads>>>(s.y, m.F(L(l, "post_ffw_norm.weight")), s.y, N, m.post_eps);
        k_add<<<(N + B - 1) / B, B>>>(s.x, s.y, N);
        dump3("l_out", (int) l, s.x);
        CK(cudaGetLastError());
    }
    if (want_logits) {
        k_rms<<<1, kThreads>>>(s.x, m.F("output_norm.weight"), s.h, N, m.eps);
        gemv(m, m.W("output.weight"), s.h, s.logits);
        k_scale<<<((int) m.n_vocab + B - 1) / B, B>>>(s.logits, (int) m.n_vocab, m.logit_scale);
        if (m.softcap > 0.f) k_softcap<<<((int) m.n_vocab + B - 1) / B, B>>>(s.logits, (int) m.n_vocab, m.softcap);
    }
    CK(cudaDeviceSynchronize());
    ++s.pos;
}

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ',' || s[i] == ' ' || s[i] == '\n' || s[i] == '\r')) ++i;
        if (i >= s.size()) break;
        v.push_back(std::atoi(s.c_str() + i));
        while (i < s.size() && s[i] != ',' && s[i] != ' ' && s[i] != '\n') ++i;
    }
    return v;
}

}  // namespace
