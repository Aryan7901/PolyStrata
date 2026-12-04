// src/poly/kernels_qwen4.cu - Qwen4's kernels (kernels_qwen4.hpp).  The reference for every formula is llama.cpp's
// qwen4exp graph (src/models/qwen4exp.cpp): build_hc_mix, build_hc_combine, build_ple and build_qsa_sel, and the
// ggml ops they use (rms_norm, rope NeoX, lightning_indexer, top_k_mask, flash attention).
#include "kernels_qwen4.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr int WARP = 32;

cudaStream_t cs(void* s) { return (cudaStream_t) s; }
int grid(int64_t n, int b) { return (int) ((n + b - 1) / b); }

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o /= 2) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float block_sum(float x, float* part) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < int(blockDim.x) / WARP; ++k) s += part[k];
    __syncthreads();
    return s;
}

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x / (1.0f + expf(-x)); }

// ---- hyper-connections

// A block a token's stream: block b is stream b % hc of token b / hc.
__global__ void hc_norm_kernel(const float* __restrict__ r, const float* __restrict__ w, float* __restrict__ y,
                               int n, int hc, float eps) {
    __shared__ float part[32];
    const size_t at = size_t(blockIdx.x) * n;
    const int stream = blockIdx.x % hc;
    const float* x = r + at;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
    ss = block_sum(ss, part);
    const float scale = 1.0f / sqrtf(ss / float(n) + eps);
    const float* ws = w + size_t(stream) * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[at + i] = x[i] * scale * ws[i];
}

__global__ void hc_lo_kernel(const float* __restrict__ li, float* __restrict__ lo, float* __restrict__ inject,
                             int lr, int extra, float inv) {
    const int row = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const float* src = li + size_t(row) * (lr + extra);
    if (j < lr) lo[size_t(row) * lr + j] = siluf_(src[j] * inv);
    else if (j < lr + extra) inject[size_t(row) * extra + (j - lr)] = src[j] * inv;
}

__global__ void hc_mean_kernel(const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ out,
                               int n, int hc, float inv) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t row = blockIdx.y, base = row * hc * n + i;
    float sum = 0.0f;
    for (int s = 0; s < hc; ++s) sum += xn[base + size_t(s) * n] * sigmoidf_(gate[base + size_t(s) * n]);
    out[row * n + i] = inv * sum;
}

__global__ void hc_post_kernel(const float* __restrict__ x, const float* __restrict__ inject, float* __restrict__ r,
                               int n, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t row = blockIdx.z, s = blockIdx.y;
    const float p = 2.0f * sigmoidf_(inject[row * hc + s]);
    float* dst = r + (row * hc + s) * n + i;
    *dst = x[row * n + i] * p + *dst;
}

__global__ void mtp_cat_kernel(const float* __restrict__ e, const float* __restrict__ h, float* __restrict__ cat,
                               int n, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * n) return;
    const size_t t = blockIdx.z, s = blockIdx.y;
    cat[(t * hc + s) * 2 * n + i] = i < n ? e[t * n + i] : h[(t * hc + s) * n + (i - n)];
}

// ---- PLE

// A block a token's stream: the gate of the stream from its key and its residual, then the gated value.
__global__ void ple_gate_kernel(const float* __restrict__ key, const float* __restrict__ r,
                                const float* __restrict__ nk, const float* __restrict__ nq,
                                const float* __restrict__ value, float* __restrict__ gated, int n, int hc, float eps,
                                float inv_sqrt_n) {
    __shared__ float part[32];
    const int row = blockIdx.y, s = blockIdx.x;
    const size_t at = (size_t(row) * hc + s) * n;
    const float* k = key + at;
    const float* x = r + at;
    float ks = 0.0f, xs = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        ks += k[i] * k[i];
        xs += x[i] * x[i];
    }
    ks = block_sum(ks, part);
    xs = block_sum(xs, part);
    const float kscale = 1.0f / sqrtf(ks / float(n) + eps), xscale = 1.0f / sqrtf(xs / float(n) + eps);
    const float* wk = nk + size_t(s) * n;
    const float* wq = nq + size_t(s) * n;
    float dot = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dot += (k[i] * kscale * wk[i]) * (x[i] * xscale * wq[i]);
    dot = block_sum(dot, part);
    const float g = dot * inv_sqrt_n;
    const float sg = g > 0.0f ? 1.0f : g < 0.0f ? -1.0f : 0.0f;
    const float mag = sqrtf(fmaxf(fabsf(g), 1e-6f));
    const float gate = sigmoidf_(sg * mag);
    const float* v = value + size_t(row) * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) gated[at + i] = v[i] * gate;
}

constexpr int PLE_MAX_HIST = 32;

__device__ __forceinline__ float* snap_of(float* snap, size_t stride, unsigned snaps, int row) {
    return row < 32 && (snaps >> row & 1u) ? snap + size_t(__popc(snaps & ((1u << row) - 1u))) * stride : nullptr;
}

// A thread a channel, walking the call's tokens with the history in registers.
template <int HIST>
__global__ void ple_conv_walk_kernel(const float* __restrict__ x, const float* __restrict__ gated,
                                     float* __restrict__ hist, const float* __restrict__ w, float* __restrict__ r,
                                     int ch, int taps, int dil, int rows, float* __restrict__ snap, size_t stride,
                                     unsigned snaps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float h[HIST];
#pragma unroll
    for (int j = 0; j < HIST; ++j) h[j] = hist[size_t(j) * ch + c];
    const float* wc = w + size_t(c) * taps;
    for (int row = 0; row < rows; ++row) {
        const size_t at = size_t(row) * ch + c;
        const float v = x[at];
        // taps k = 0 .. taps-1 read the input (taps - 1 - k) * dil tokens back; the last tap is the token itself
        float y = 0.0f;
        for (int k = 0; k < taps - 1; ++k) y = fmaf(wc[k], h[HIST - (taps - 1 - k) * dil], y);
        y = fmaf(wc[taps - 1], v, y);
#pragma unroll
        for (int j = 0; j < HIST - 1; ++j) h[j] = h[j + 1];
        h[HIST - 1] = v;
        r[at] = r[at] + (gated[at] + siluf_(y));
        if (float* m = snap_of(snap, stride, snaps, row)) {
#pragma unroll
            for (int j = 0; j < HIST; ++j) m[size_t(j) * ch + c] = h[j];
        }
    }
#pragma unroll
    for (int j = 0; j < HIST; ++j) hist[size_t(j) * ch + c] = h[j];
}

// A thread a channel of a token: its inputs from the call or from the history before it.
__global__ void ple_conv_rows_kernel(const float* __restrict__ x, const float* __restrict__ gated,
                                     const float* __restrict__ hist, int hist_rows, const float* __restrict__ w,
                                     float* __restrict__ r, int ch, int taps, int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const int row = blockIdx.y;
    const auto in = [&](int t) {   // t < 0: hist row hist_rows + t
        return t < 0 ? hist[size_t(hist_rows + t) * ch + c] : x[size_t(t) * ch + c];
    };
    const float* wc = w + size_t(c) * taps;
    float y = 0.0f;
    for (int k = 0; k < taps; ++k) y = fmaf(wc[k], in(row - (taps - 1 - k) * dil), y);
    const size_t at = size_t(row) * ch + c;
    r[at] = r[at] + (gated[at] + siluf_(y));
}

// The history after the call: its last hist_rows inputs.
__global__ void ple_conv_hist_kernel(const float* __restrict__ x, float* __restrict__ hist, int hist_rows, int ch,
                                     int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float v[PLE_MAX_HIST];
    for (int j = 0; j < hist_rows; ++j) {
        const int t = rows - hist_rows + j;   // the input's token in the call, < 0 from the old history
        v[j] = t < 0 ? hist[size_t(hist_rows + t) * ch + c] : x[size_t(t) * ch + c];
    }
    for (int j = 0; j < hist_rows; ++j) hist[size_t(j) * ch + c] = v[j];
}

// ---- QSA

__global__ void idx_store_kernel(const float* __restrict__ key, half* __restrict__ ring, int ring_rows, int dim,
                                 long long pos, const long long* __restrict__ at) {
    const int d = threadIdx.x;
    if (d >= dim) return;
    const long long p = (at ? *at : pos) + blockIdx.x;
    ring[size_t(p % ring_rows) * dim + d] = __float2half(key[size_t(blockIdx.x) * dim + d]);
}

// One block a token of the call; the tokens that do not end a block of kpool have nothing to do.  dim threads.
__global__ void idx_pool_kernel(const half* __restrict__ ring, int ring_rows, half* __restrict__ pool,
                                const float* __restrict__ w, int dim, int kpool, int n_rot, float theta_scale,
                                float eps, long long pos, const long long* __restrict__ at) {
    __shared__ float part[32];
    __shared__ float vals[256];
    const long long last = (at ? *at : pos) + blockIdx.x;
    if ((last + 1) % kpool != 0) return;
    const long long first = last - kpool + 1;
    const int d = threadIdx.x;
    float m = 0.0f;
    if (d < dim) {
        m = __half2float(ring[size_t(first % ring_rows) * dim + d]);
        for (int k = 1; k < kpool; ++k) m += __half2float(ring[size_t((first + k) % ring_rows) * dim + d]);
        m *= 1.0f / float(kpool);
    }
    const float ss = block_sum(d < dim ? m * m : 0.0f, part);
    const float scale = 1.0f / sqrtf(ss / float(dim) + eps);
    if (d < dim) vals[d] = m * scale * w[d];
    __syncthreads();
    if (d >= dim) return;
    float y = vals[d];
    const int half_rot = n_rot / 2;
    if (d < n_rot) {
        const int j = d < half_rot ? d : d - half_rot;
        const float theta = float(first) * powf(theta_scale, float(j));
        const float x0 = vals[j], x1 = vals[j + half_rot];
        y = d < half_rot ? x0 * cosf(theta) - x1 * sinf(theta) : x0 * sinf(theta) + x1 * cosf(theta);
    }
    pool[size_t(last / kpool) * dim + d] = __float2half(y);
}

constexpr int SCORE_TOK = 8, SCORE_POOLS = 32, SCORE_DIM = 128, SCORE_HEADS = 4;

// A block: SCORE_TOK tokens against SCORE_POOLS blocks' keys; a thread a (token, block) pair, a head's product along
// the key in order, then the heads in order, as llama.cpp's lightning-indexer tile kernel sums them.
__global__ void __launch_bounds__(256) idx_score_kernel(const float* __restrict__ q, const half* __restrict__ pool,
                                                        float* __restrict__ score, int score_stride, int kpool,
                                                        float scale, long long pos, int rows,
                                                        const long long* __restrict__ at) {
    if (at) pos = *at;
    __shared__ float qs[SCORE_TOK][SCORE_HEADS * SCORE_DIM];
    __shared__ float ks[SCORE_POOLS][SCORE_DIM + 1];
    const int t0 = blockIdx.y * SCORE_TOK, p0 = blockIdx.x * SCORE_POOLS;
    const int t_last = min(rows, t0 + SCORE_TOK) - 1;
    const int n_last = int((pos + t_last + 1) / kpool);   // the most blocks a token of this block sees
    if (p0 >= n_last) return;
    for (int i = threadIdx.x; i < SCORE_TOK * SCORE_HEADS * SCORE_DIM; i += blockDim.x) {
        const int t = i / (SCORE_HEADS * SCORE_DIM), e = i % (SCORE_HEADS * SCORE_DIM);
        qs[t][e] = t0 + t < rows ? q[size_t(t0 + t) * SCORE_HEADS * SCORE_DIM + e] : 0.0f;
    }
    for (int i = threadIdx.x; i < SCORE_POOLS * SCORE_DIM; i += blockDim.x) {
        const int p = i / SCORE_DIM, d = i % SCORE_DIM;
        ks[p][d] = p0 + p < n_last ? __half2float(pool[size_t(p0 + p) * SCORE_DIM + d]) : 0.0f;
    }
    __syncthreads();
    const int t = threadIdx.x / SCORE_POOLS, p = threadIdx.x % SCORE_POOLS;
    const int tok = t0 + t, b = p0 + p;
    if (tok >= rows || b >= int((pos + tok + 1) / kpool)) return;
    float s = 0.0f;
#pragma unroll
    for (int h = 0; h < SCORE_HEADS; ++h) {
        const float* qh = qs[t] + h * SCORE_DIM;
        float acc = 0.0f;
#pragma unroll 16
        for (int d = 0; d < SCORE_DIM; ++d) acc = fmaf(ks[p][d], qh[d], acc);
        s += fmaxf(acc, 0.0f) * scale;
    }
    score[size_t(tok) * score_stride + b] = s;
}

constexpr int ATT_DIM = 256, ATT_TILE = 16;

// A block a token, a key head and a split of its picked rows; a warp a query head of the group, lane l holding
// values l, l + 32, ... of the head.  The picked rows come a tile at a time through shared memory as floats.
template <bool Q8>
__global__ void __launch_bounds__(256) sel_attend_kernel(const float* __restrict__ q, const half* __restrict__ kc,
                                                         const half* __restrict__ vc, const int8_t* __restrict__ kcode,
                                                         const half* __restrict__ kscale,
                                                         const int8_t* __restrict__ vcode,
                                                         const half* __restrict__ vscale,
                                                         const int32_t* __restrict__ sel, int sel_stride, int n_top,
                                                         int kpool, long long pos, float* __restrict__ part,
                                                         float* __restrict__ out, int n_head, int kv_heads,
                                                         float scale, const long long* __restrict__ at) {
    if (at) pos = *at;
    constexpr int PER = ATT_DIM / WARP;
    __shared__ float kt[ATT_TILE][ATT_DIM];
    __shared__ float vt[ATT_TILE][ATT_DIM];
    __shared__ int rows_s[ATT_TILE];
    const int splits = gridDim.x, split = blockIdx.x, kvh = blockIdx.y, tok = blockIdx.z;
    const int group = n_head / kv_heads;
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    const int h = kvh * group + warp;
    const long long p = pos + tok;
    const int n_sel = n_top * kpool + int((p + 1) % kpool);
    const int chunk = (n_sel + splits - 1) / splits;
    const int lo = min(n_sel, split * chunk), hi = min(n_sel, lo + chunk);
    const int32_t* list = sel + size_t(tok) * sel_stride;
    const size_t row_n = size_t(kv_heads) * ATT_DIM;
    float qv[PER], acc[PER];
    const float* qh = q + (size_t(tok) * n_head + h) * ATT_DIM;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        qv[k] = warp < group ? qh[lane + k * WARP] : 0.0f;
        acc[k] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    for (int j0 = lo; j0 < hi; j0 += ATT_TILE) {
        const int nt = min(ATT_TILE, hi - j0);
        if (threadIdx.x < ATT_TILE) rows_s[threadIdx.x] = threadIdx.x < nt ? list[j0 + threadIdx.x] : 0;
        __syncthreads();
        for (int i = threadIdx.x; i < nt * ATT_DIM; i += blockDim.x) {
            const int r = i / ATT_DIM, d = i % ATT_DIM;
            const size_t e = size_t(rows_s[r]) * row_n + size_t(kvh) * ATT_DIM + d;
            if constexpr (Q8) {
                kt[r][d] = float(kcode[e]) * __half2float(kscale[e / 32]);
                vt[r][d] = float(vcode[e]) * __half2float(vscale[e / 32]);
            } else {
                kt[r][d] = __half2float(kc[e]);
                vt[r][d] = __half2float(vc[e]);
            }
        }
        __syncthreads();
        if (warp < group) {
            for (int r = 0; r < nt; ++r) {
                float s = 0.0f;
#pragma unroll
                for (int k = 0; k < PER; ++k) s = fmaf(qv[k], kt[r][lane + k * WARP], s);
                s = warp_sum(s) * scale;
                const float mn = fmaxf(m, s);
                const float corr = expf(m - mn), e = expf(s - mn);
                l = l * corr + e;
#pragma unroll
                for (int k = 0; k < PER; ++k) acc[k] = acc[k] * corr + e * vt[r][lane + k * WARP];
                m = mn;
            }
        }
        __syncthreads();
    }
    if (warp >= group) return;
    if (splits == 1) {
        float* o = out + (size_t(tok) * n_head + h) * ATT_DIM;
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) o[lane + k * WARP] = acc[k] * inv;
        return;
    }
    float* pp = part + ((size_t(tok) * n_head + h) * splits + split) * (ATT_DIM + 2);
#pragma unroll
    for (int k = 0; k < PER; ++k) pp[lane + k * WARP] = acc[k];
    if (lane == 0) {
        pp[ATT_DIM] = m;
        pp[ATT_DIM + 1] = l;
    }
}

__global__ void sel_combine_kernel(const float* __restrict__ part, float* __restrict__ out, int splits) {
    const size_t th = blockIdx.x;   // token * n_head + head
    const float* pp = part + th * splits * (ATT_DIM + 2);
    float mx = -INFINITY;
    for (int s = 0; s < splits; ++s) mx = fmaxf(mx, pp[size_t(s) * (ATT_DIM + 2) + ATT_DIM]);
    float l = 0.0f, acc = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float* ps = pp + size_t(s) * (ATT_DIM + 2);
        const float ms = ps[ATT_DIM];
        if (ms == -INFINITY) continue;
        const float f = expf(ms - mx);
        l += ps[ATT_DIM + 1] * f;
        acc += ps[threadIdx.x] * f;
    }
    out[th * ATT_DIM + threadIdx.x] = l > 0.0f ? acc / l : 0.0f;
}

}  // namespace

void q4_hc_norm(const float* r, const float* w, float* y, int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    hc_norm_kernel<<<rows * hc, 256, 0, cs(stream)>>>(r, w, y, n_embd, hc, eps);
    ck("q4_hc_norm");
}

void q4_hc_lo(const float* li, float* lo, float* inject, int lr, int extra, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    hc_lo_kernel<<<dim3(grid(lr + extra, 256), rows), 256, 0, cs(stream)>>>(li, lo, inject, lr, extra, 1.0f / float(hc));
    ck("q4_hc_lo");
}

void q4_hc_mean(const float* xn, const float* gate, float* out, int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    hc_mean_kernel<<<dim3(grid(n_embd, 256), rows), 256, 0, cs(stream)>>>(xn, gate, out, n_embd, hc, 1.0f / float(hc));
    ck("q4_hc_mean");
}

void q4_hc_post(const float* x, const float* inject, float* r, int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    hc_post_kernel<<<dim3(grid(n_embd, 256), hc, rows), 256, 0, cs(stream)>>>(x, inject, r, n_embd, hc);
    ck("q4_hc_post");
}

void q4_mtp_cat(const float* e, const float* h, float* cat, int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    mtp_cat_kernel<<<dim3(grid(2 * n_embd, 256), hc, rows), 256, 0, cs(stream)>>>(e, h, cat, n_embd, hc);
    ck("q4_mtp_cat");
}

void q4_ple_gate(const float* key, const float* r, const float* nk, const float* nq, const float* value, float* gated,
                 int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    ple_gate_kernel<<<dim3(hc, rows), 256, 0, cs(stream)>>>(key, r, nk, nq, value, gated, n_embd, hc, eps,
                                                            1.0f / sqrtf((float) n_embd));
    ck("q4_ple_gate");
}

void q4_ple_conv(const float* x, const float* gated, float* hist, const float* w, float* r, int ch, int taps, int dil,
                 int rows, void* stream, float* snap, size_t stride, unsigned snaps) {
    if (rows <= 0) return;
    const int hist_rows = (taps - 1) * dil;
    if (hist_rows != 9) throw std::invalid_argument("q4_ple_conv: a history of 9 inputs (4 taps 3 apart) only");
    if (rows >= 16 && !(snap && snaps)) {
        ple_conv_rows_kernel<<<dim3(grid(ch, 256), rows), 256, 0, cs(stream)>>>(x, gated, hist, hist_rows, w, r, ch,
                                                                                taps, dil);
        ple_conv_hist_kernel<<<grid(ch, 256), 256, 0, cs(stream)>>>(x, hist, hist_rows, ch, rows);
    } else {
        ple_conv_walk_kernel<9><<<grid(ch, 256), 256, 0, cs(stream)>>>(x, gated, hist, w, r, ch, taps, dil, rows,
                                                                        snap, stride, snap ? snaps : 0u);
    }
    ck("q4_ple_conv");
}

void q4_idx_store(const float* key, uint16_t* ring, int ring_rows, int dim, int64_t pos, const long long* at,
                  int rows, void* stream) {
    if (rows <= 0) return;
    idx_store_kernel<<<rows, dim, 0, cs(stream)>>>(key, (half*) ring, ring_rows, dim, (long long) pos, at);
    ck("q4_idx_store");
}

void q4_idx_pool(const uint16_t* ring, int ring_rows, uint16_t* pool, const float* w, int dim, int kpool, int n_rot,
                 float theta_scale, float eps, int64_t pos, const long long* at, int rows, void* stream) {
    if (rows <= 0) return;
    if (dim > 256) throw std::invalid_argument("q4_idx_pool: keys of 256 values at most");
    idx_pool_kernel<<<rows, std::max(32, (dim + 31) / 32 * 32), 0, cs(stream)>>>(
        (const half*) ring, ring_rows, (half*) pool, w, dim, kpool, n_rot, theta_scale, eps, (long long) pos, at);
    ck("q4_idx_pool");
}

void q4_idx_score(const float* q, const uint16_t* pool, float* score, int score_stride, int dim, int n_head,
                  int kpool, float scale, int64_t pos, int rows, void* stream, const long long* at, int max_pools) {
    if (rows <= 0) return;
    if (dim != SCORE_DIM || n_head != SCORE_HEADS)
        throw std::invalid_argument("q4_idx_score: 4 heads of 128 values only");
    const int n_pool = at ? max_pools : int((pos + rows) / kpool);
    if (n_pool <= 0) return;
    idx_score_kernel<<<dim3(grid(n_pool, SCORE_POOLS), grid(rows, SCORE_TOK)), 256, 0, cs(stream)>>>(
        q, (const half*) pool, score, score_stride, kpool, scale, (long long) pos, rows, at);
    ck("q4_idx_score");
}

size_t q4_sel_part_floats(int rows, int n_head, int splits, int dim) {
    return size_t(rows) * n_head * splits * (dim + 2);
}

void q4_sel_attend(const float* q, const uint16_t* kc, const uint16_t* vc, Kvq8 kq, Kvq8 vq, const int32_t* sel,
                   int sel_stride, int n_top, int kpool, int64_t pos, int rows, float* part, int splits, float* out,
                   int dim, int n_head, int kv_heads, float scale, void* stream, const long long* at) {
    if (rows <= 0) return;
    if (dim != ATT_DIM || n_head % kv_heads != 0 || n_head / kv_heads > 8)
        throw std::invalid_argument("q4_sel_attend: heads of 256 values, 8 query heads a key head at most");
    splits = std::max(1, splits);
    const dim3 g(splits, kv_heads, rows);
    if (kq.codes)
        sel_attend_kernel<true><<<g, 256, 0, cs(stream)>>>(q, nullptr, nullptr, kq.codes, (const half*) kq.scales,
                                                            vq.codes, (const half*) vq.scales, sel, sel_stride, n_top,
                                                            kpool, (long long) pos, part, out, n_head, kv_heads, scale,
                                                            at);
    else
        sel_attend_kernel<false><<<g, 256, 0, cs(stream)>>>(q, (const half*) kc, (const half*) vc, nullptr, nullptr,
                                                             nullptr, nullptr, sel, sel_stride, n_top, kpool,
                                                             (long long) pos, part, out, n_head, kv_heads, scale,
                                                             at);
    if (splits > 1) sel_combine_kernel<<<rows * n_head, ATT_DIM, 0, cs(stream)>>>(part, out, splits);
    ck("q4_sel_attend");
}

}  // namespace strata::poly
