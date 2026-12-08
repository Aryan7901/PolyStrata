// src/poly/kernels_qwen4.cu - Qwen4's kernels (kernels_qwen4.hpp).  The reference for every formula is llama.cpp's
// qwen4exp graph (src/models/qwen4exp.cpp): build_hc_mix, build_hc_combine, build_ple and build_qsa_sel, and the
// ggml ops they use (rms_norm, rope NeoX, lightning_indexer, top_k_mask, flash attention).
#include "kernels_qwen4.hpp"

#include "qwen4_kv_nvfp4.hpp"
#include "strata/kernels/q8_1_finite.hpp"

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


// ---- the mixers' fused forms: the same arithmetic as the kernels above, and the Q8_1 blocks of what they write for
// the product after them (native_quantize_q8_1_kernel's, a warp a 32-value block: the store of kernels_inkling.cu,
// whose division is the fast-math one that kernel is built with)

struct Q81 {
    __half2 ds;
    int8_t qs[32];
};

__device__ __forceinline__ void store_q8_1(float xi, Q81* y, size_t i) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, WARP));
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o, WARP);
    const float d = kernels::q8_1_finite(__fdividef(amax, 127.0f));
    int8_t q = 0;
    if (amax != 0.0f) {
        const float r = roundf(__fdividef(xi, d));
        q = (int8_t) (r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : r);
    }
    y[i / 32].qs[i % 32] = q;
    if (i % 32 == 0) y[i / 32].ds = kernels::q8_1_ds(d, sum);
}

// ---- fused decode forms (ported from upstream 316008cc7 / eb5ff835a): the same arithmetic as the kernels they
// replace (conv4_silu_kernel, gdn_norm_kernel, gdn_gates_kernel, gdn_out_kernel<true>, mul_sigmoid_kernel,
// swiglu_clamp_kernel, swiglu_clamp_rows_kernel) and their output's Q8_1 as native_quantize_q8_1() writes it.

// conv4_silu's snapshot place (kernels.cu's snap_of)
__device__ __forceinline__ float* snap_at(float* snap, size_t stride, unsigned snaps, int row) {
    return row < 32 && (snaps >> row & 1u) ? snap + size_t(__popc(snaps & ((1u << row) - 1u))) * stride : nullptr;
}

// Block b < conv_heads: channel b * dim + threadIdx.x of the convolution (input x, `x_stride` floats a token), its
// SiLU, and for a query or key head its L2 norm (queries also times 1 / sqrt(dim)), into qkv (conv_dim a token).
// Block conv_heads: the decay and share of every token and value head from ba ([beta | alpha], 2 v_heads a token).
__global__ void __launch_bounds__(128)
gdn_conv_gates_kernel(const float* __restrict__ x, size_t x_stride, const float* __restrict__ ba,
                      const float* __restrict__ w, float* __restrict__ past, float* __restrict__ qkv,
                      float* __restrict__ decay, float* __restrict__ share, const float* __restrict__ dt,
                      const float* __restrict__ a, int dim, int k_heads, int v_heads, int rows, float eps,
                      float* __restrict__ snap, size_t stride, unsigned snaps) {
    const int conv_heads = 2 * k_heads + v_heads, b = blockIdx.x;
    if (b == conv_heads) {
        const int n = rows * v_heads;
        for (int at = threadIdx.x; at < n; at += blockDim.x) {
            const int t = at / v_heads, h = at - t * v_heads;
            const float* r = ba + size_t(t) * 2 * v_heads;
            const float g = r[v_heads + h] + dt[h];
            decay[at] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
            share[at] = sigmoidf_(r[h]);
        }
        return;
    }
    __shared__ float part[32];
    const int channels = conv_heads * dim, c = b * dim + threadIdx.x;
    const bool qk = b < 2 * k_heads, q = b < k_heads;
    const float* wc = w + 4 * size_t(c);
    float* st = past + size_t(c) * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    for (int row = 0; row < rows; ++row) {
        const float v = x[size_t(row) * x_stride + c];
        const float y = s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + v * wc[3];
        s0 = s1;
        s1 = s2;
        s2 = v;
        float o = y * sigmoidf_(y);
        if (float* m = snap_at(snap, stride, snaps, row)) {
            m += size_t(c) * 3;
            m[0] = s0;
            m[1] = s1;
            m[2] = s2;
        }
        if (qk) {
            const float ss = block_sum(o * o, part);
            o = q ? o / sqrtf(ss + eps) * (1.0f / sqrtf(float(dim))) : o / sqrtf(ss + eps);
        }
        qkv[size_t(row) * channels + c] = o;
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

// A block a token and value head (dim threads): the output's norm, its weights and the sigmoid of z (`z_stride`
// floats a token), in place, and its Q8_1 (n_head * dim values a token).
__global__ void __launch_bounds__(128)
gdn_out_q8_kernel(float* __restrict__ out, const float* __restrict__ z, size_t z_stride,
                  const float* __restrict__ o_norm, Q81* __restrict__ outq, int dim, int n_head, float eps) {
    __shared__ float part[32];
    const int t = blockIdx.x / n_head, h = blockIdx.x - t * n_head;
    const size_t at = size_t(blockIdx.x) * dim + threadIdx.x;
    const float o = out[at];
    const float os = block_sum(o * o, part);
    const float gate = z[size_t(t) * z_stride + size_t(h) * dim + threadIdx.x];
    const float y = o / sqrtf(os / float(dim) + eps) * o_norm[threadIdx.x] * sigmoidf_(gate);
    out[at] = y;
    store_q8_1(y, outq, at);
}

// acc[row][i] *= sigmoid(g[row * g_stride + i]), and acc's Q8_1 (rows of n back to back; n a multiple of 32).
__global__ void mul_sigmoid_q8_kernel(float* __restrict__ acc, const float* __restrict__ g, Q81* __restrict__ q,
                                      int n, int g_stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t at = size_t(blockIdx.y) * n + i;
    const float y = acc[at] * sigmoidf_(g[size_t(blockIdx.y) * g_stride + i]);
    acc[at] = y;
    store_q8_1(y, q, at);
}

// swiglu_clamp_kernel's value of gate[i], up[i] (or of a row of gate_up: n gate values then n up values) straight
// into its Q8_1 (n a multiple of 32): the float output is not written.
__global__ void swiglu_q8_kernel(const float* __restrict__ gate, const float* __restrict__ up, Q81* __restrict__ q,
                                 int n, float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t at = size_t(blockIdx.y) * n + i;
    const float g = fminf(gate[at], limit);
    const float u = fminf(fmaxf(up[at], -limit), limit);
    store_q8_1(g / (1.0f + expf(-g)) * u, q, at);
}

__global__ void swiglu_rows_q8_kernel(const float* __restrict__ gate_up, Q81* __restrict__ q, int n, float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* row = gate_up + size_t(blockIdx.y) * 2 * n;
    const float g = fminf(row[i], limit);
    const float u = fminf(fmaxf(row[n + i], -limit), limit);
    store_q8_1(g / (1.0f + expf(-g)) * u, q, size_t(blockIdx.y) * n + i);
}

// ---- the mixer's two products with their reductions fused in (ported from upstream 316008cc7's
// q4_gr_down_silu_quant and q4_gr_up_gate_mean_quant).  Each product is native_small_mmvq_kernel's for Q8_0 weights
// and Q8_1 activations, transcribed: the same lanes read the same blocks, the warps' sums meet in the same order, and
// a row's value is the lane's that kernel takes, so every product is the same bits as lin()'s, and so is what the
// fused reductions make of it (hc_lo_kernel's, hc_mean_kernel's and native_quantize_q8_1()'s arithmetic).

constexpr int kHcMaxRows = 8;   // tokens a launch

struct Q80 {
    __half d;
    int8_t qs[32];
};

__device__ __forceinline__ int q80_int(const Q80* b, int i) {   // load_int_b2: the codes are 2-byte aligned
    const uint16_t* p = reinterpret_cast<const uint16_t*>(b->qs) + 2 * i;
    return int(uint32_t(p[0]) | (uint32_t(p[1]) << 16));
}

// small_q8_dot (Q8_0 x Q8_1, two ints a lane from int kqs)
__device__ __forceinline__ float q80_dot(const Q80* w, const Q81* x, int kqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) sumi = __dp4a(q80_int(w, kqs + i), reinterpret_cast<const int*>(x->qs)[kqs + i], sumi);
    const float d0 = __half2float(w->d);
    const float d1 = __low2float(x->ds);
    return d0 * d1 * float(sumi);
}

// The down product (n_in values a row, one block of 4 warps a row as native_small_mmvq_kernel takes n_in >= 1024),
// then hc_lo_kernel: lo = silu(v / hc) for rows below lr, inject = v / hc for the extra rows after them.
__global__ void __launch_bounds__(128)
hc_down_lo_kernel(const Q80* __restrict__ w, const Q81* __restrict__ xq, float* __restrict__ lo,
                  float* __restrict__ inject, int n_in, int lr, int extra, float inv, int rows) {
    const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nb = n_in / 32;
    float tmp[kHcMaxRows];
#pragma unroll
    for (int t = 0; t < kHcMaxRows; ++t) tmp[t] = 0.0f;
    const Q80* wr = w + size_t(r) * nb;
    const int kqs = 2 * (tid % 4);
    for (int kbx = tid / 4; kbx < nb; kbx += 32) {
#pragma unroll
        for (int t = 0; t < kHcMaxRows; ++t)
            if (t < rows) tmp[t] += q80_dot(wr + kbx, xq + size_t(t) * nb + kbx, kqs);
    }
    __shared__ float partial[3][kHcMaxRows][32];
    if (warp > 0)
#pragma unroll
        for (int t = 0; t < kHcMaxRows; ++t) partial[warp - 1][t][lane] = tmp[t];
    __syncthreads();
    if (warp > 0) return;
#pragma unroll
    for (int t = 0; t < kHcMaxRows; ++t) {
        if (t >= rows) break;
        float v = tmp[t];
#pragma unroll
        for (int l = 0; l < 3; ++l) v += partial[l][t][lane];
        v = warp_sum(v);
        if (lane != 0) continue;
        if (r < lr) lo[size_t(t) * lr + r] = siluf_(v * inv);
        else inject[size_t(t) * extra + (r - lr)] = v * inv;
    }
}

// The up product (lr inputs: native_small_mmvq_kernel's small-n_in form, four rows a block, every row's sum from
// warp 0, row R's from lane R % 4), lo's Q8_1 made in the block first as native_quantize_q8_1() makes it; then
// hc_mean_q8_kernel: out[i] = mean over the streams of xn * sigmoid(gate), and with outq its Q8_1, by the last of
// the 8 blocks that finish a 32-value block (cnt: n / 32 counters, zero, left zero).  A warp a column, 4 a block.
__global__ void __launch_bounds__(128)
hc_up_mean_kernel(const Q80* __restrict__ w, const float* __restrict__ lo, const float* __restrict__ xn,
                  float* __restrict__ out, Q81* __restrict__ outq, unsigned* __restrict__ cnt, int n, int hc, int lr,
                  float inv, int rows) {
    __shared__ Q81 sq[kHcMaxRows][8];   // lo's Q8_1: lr <= 256
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nb = lr / 32;
    for (int t = 0; t < rows; ++t)
        for (int j = tid; j < lr; j += blockDim.x) store_q8_1(lo[size_t(t) * lr + j], sq[t], j);
    __syncthreads();
    const int i = blockIdx.x * 4 + warp;   // the column
    const int kbx = lane / 4, kqs = 2 * (lane % 4);
    float sum[kHcMaxRows];
#pragma unroll
    for (int t = 0; t < kHcMaxRows; ++t) sum[t] = 0.0f;
    for (int st = 0; st < hc; ++st) {
        const size_t R = size_t(st) * n + i;
        const Q80* wr = w + R * nb;
#pragma unroll
        for (int t = 0; t < kHcMaxRows; ++t) {
            if (t >= rows) break;
            float v = kbx < nb ? q80_dot(wr + kbx, &sq[t][kbx], kqs) : 0.0f;
            // the three other warps' partials, all zero (their blocks are past n_in), added as that kernel adds them
#pragma unroll
            for (int l = 0; l < 3; ++l) v += 0.0f;
            v = warp_sum(v);
            const float g = __shfl_sync(0xffffffffu, v, int(R & 3));
            const size_t base = size_t(t) * hc * n + i;
            sum[t] += xn[base + size_t(st) * n] * sigmoidf_(g);
        }
    }
    if (lane == 0)
#pragma unroll
        for (int t = 0; t < kHcMaxRows; ++t) {
            if (t >= rows) break;
            const float v = inv * sum[t];
            out[size_t(t) * n + i] = v;
        }
    if (!outq) return;
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        unsigned* c = cnt + blockIdx.x / 8;
        last = atomicAdd(c, 1u) == 7u;
        if (last) atomicExch(c, 0u);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int g0 = (blockIdx.x / 8) * 32;
    for (int t = warp; t < rows; t += 4) {
        const float v = *reinterpret_cast<const volatile float*>(out + size_t(t) * n + g0 + lane);
        store_q8_1(v, outq, size_t(t) * n + g0 + lane);
    }
}

// hc_post_kernel (when x is given) then hc_norm_kernel on the stream, and the normed stream's Q8_1.  A block of 256 a
// token's stream; n a multiple of 256.
__global__ void hc_post_norm_q8_kernel(const float* __restrict__ x, const float* __restrict__ inject,
                                       float* __restrict__ r, const float* __restrict__ w, float* __restrict__ y,
                                       Q81* __restrict__ yq, int n, int hc, float eps) {
    __shared__ float part[32];
    const size_t at = size_t(blockIdx.x) * n;
    const int stream = blockIdx.x % hc;
    const size_t row = blockIdx.x / hc;
    float* rs = r + at;
    float ss = 0.0f;
    if (x) {
        const float p = 2.0f * sigmoidf_(inject[row * hc + stream]);
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const float v = x[row * n + i] * p + rs[i];
            rs[i] = v;
            ss += v * v;
        }
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) ss += rs[i] * rs[i];
    }
    ss = block_sum(ss, part);
    const float scale = 1.0f / sqrtf(ss / float(n) + eps);
    const float* ws = w + size_t(stream) * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = rs[i] * scale * ws[i];
        y[at + i] = v;
        store_q8_1(v, yq, at + i);
    }
}

// hc_lo_kernel and lo's Q8_1 (lr a multiple of 32).  A block a token.
__global__ void hc_lo_q8_kernel(const float* __restrict__ li, float* __restrict__ lo, Q81* __restrict__ loq,
                                float* __restrict__ inject, int lr, int extra, float inv) {
    const int row = blockIdx.x;
    const float* src = li + size_t(row) * (lr + extra);
    for (int j = threadIdx.x; j < lr; j += blockDim.x) {
        const float v = siluf_(src[j] * inv);
        lo[size_t(row) * lr + j] = v;
        store_q8_1(v, loq, size_t(row) * lr + j);
    }
    if (threadIdx.x < extra) inject[size_t(row) * extra + threadIdx.x] = src[lr + threadIdx.x] * inv;
}

// hc_mean_kernel and its output's Q8_1 (n a multiple of 32).
__global__ void hc_mean_q8_kernel(const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ out,
                                  Q81* __restrict__ outq, int n, int hc, float inv) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t row = blockIdx.y, base = row * hc * n + i;
    float sum = 0.0f;
    for (int s = 0; s < hc; ++s) sum += xn[base + size_t(s) * n] * sigmoidf_(gate[base + size_t(s) * n]);
    const float v = inv * sum;
    out[row * n + i] = v;
    store_q8_1(v, outq, row * n + i);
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
                                float eps, long long pos, const long long* __restrict__ at, int pool_ring,
                                long long shift, const int* __restrict__ thw, int sections) {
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
        // the block's first row's rotary position: its row, moved by the pictures before it (`shift`, or a recorded
        // launch's turn less its row), or its own place on the three axes (thw, a picture's row nearby)
        const float p = thw ? float(thw[size_t(blockIdx.x) * 3 + (j % sections) % 3])
                            : float(first + (at ? at[1] - at[0] : shift));
        const float theta = p * powf(theta_scale, float(j));
        const float x0 = vals[j], x1 = vals[j + half_rot];
        y = d < half_rot ? x0 * cosf(theta) - x1 * sinf(theta) : x0 * sinf(theta) + x1 * cosf(theta);
    }
    const long long b = last / kpool;
    pool[size_t(pool_ring > 0 ? b % pool_ring : b) * dim + d] = __float2half(y);
}

constexpr int SCORE_TOK = 8, SCORE_POOLS = 32, SCORE_DIM = 128, SCORE_HEADS = 4;

// A block: SCORE_TOK tokens against SCORE_POOLS blocks' keys; a thread a (token, block) pair, a head's product along
// the key in order, then the heads in order, as llama.cpp's lightning-indexer tile kernel sums them.
__global__ void __launch_bounds__(256) idx_score_kernel(const float* __restrict__ q, const half* __restrict__ pool,
                                                        float* __restrict__ score, int score_stride, int kpool,
                                                        float scale, long long pos, int rows,
                                                        const long long* __restrict__ at, long long base,
                                                        int pool_ring) {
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
        const long long b = base + p0 + p;
        ks[p][d] = p0 + p < n_last ? __half2float(pool[size_t(pool_ring > 0 ? b % pool_ring : b) * SCORE_DIM + d])
                                   : 0.0f;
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
// The caches' formats the attention kernels read: fp16, q8_0 (codes and fp16 scales apart), NVFP4 (qwen4_kv_nvfp4.hpp)
constexpr int KV_F16 = 0, KV_Q8 = 1, KV_FP4 = 2;
constexpr int FP4_HEAD = (int) kv_nvfp4_head_bytes(ATT_DIM);   // 144

// Eight NVFP4 values (the nibbles of w, the first in bits 3:0) times the block scale `sc` (its E4M3 byte), as the
// halves of an fp16 cache would hold them, two to a word: exact (every E2M1 * E4M3 product is an fp16).
//  - a nibble's sign and magnitude bits go to bits 15 and 11:9 of a half, which is then its value * 2^-14 (0.5 a
//    subnormal): for a byte y, y * (2^9 + 2^21) puts the magnitudes at 11:9 and 27:25, y * (2^12 + 2^24) the signs
//    at 15 and 31;
//  - an E4M3 byte c shifted to a half's bits 14:7 is its value * 2^-8, subnormals too; times 2^14 that is the scale
//    * 2^6, a normal half (2^-3 .. 28672);
//  - value * 2^-14 times scale * 2^6 is value * scale * 2^-8: a multiple of 2^-18 of at most 6 significant bits,
//    exact; times 2^8 it is the value.
// A NaN scale (0x7F) gives NaN halves, as vLLM reads it.
__device__ __forceinline__ uint32_t fp4_scale6(uint32_t sc) {
    const uint32_t b = (sc & 0xFFu) * 0x00800080u;   // the byte at bits 14:7 of both halves
    half2 s = __hmul2(*reinterpret_cast<const half2*>(&b), __float2half2_rn(16384.0f));
    if ((sc & 0x7Fu) == 0x7Fu) s = __float2half2_rn(__int_as_float(0x7fc00000));
    return *reinterpret_cast<uint32_t*>(&s);
}
__device__ __forceinline__ uint32_t fp4_pair(uint32_t y, uint32_t s6) {   // y: one byte, two values
    const uint32_t h = ((y * 0x00200200u) & 0x0E000E00u) | ((y * 0x01001000u) & 0x80008000u);
    half2 v = __hmul2(__hmul2(*reinterpret_cast<const half2*>(&h), *reinterpret_cast<const half2*>(&s6)),
                      __float2half2_rn(256.0f));
    return *reinterpret_cast<uint32_t*>(&v);
}
// (The card's own conversion, cvt.rn.f16x2.e2m1x2, needs a family-specific build (sm_120f): measured bit-identical
// and 2-2.5% faster in these kernels, ~0.05% of a prompt's time; not worth a family-specific target.)
__device__ __forceinline__ uint4 fp4x8_halves(uint32_t w, uint32_t sc) {
    const uint32_t s6 = fp4_scale6(sc);
    return make_uint4(fp4_pair(w & 0xFFu, s6), fp4_pair((w >> 8) & 0xFFu, s6), fp4_pair((w >> 16) & 0xFFu, s6),
                      fp4_pair(w >> 24, s6));
}
// the same eight values as floats
__device__ __forceinline__ void fp4x8_floats(uint32_t w, uint32_t sc, float* out) {
    const uint4 h = fp4x8_halves(w, sc);
    const uint32_t hw[4] = {h.x, h.y, h.z, h.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 f = __half22float2(*reinterpret_cast<const half2*>(&hw[k]));
        out[2 * k] = f.x;
        out[2 * k + 1] = f.y;
    }
}

// A block a token, a key head and a split of its picked rows; a warp a query head of the group, lane l holding
// values l, l + 32, ... of the head.  The picked rows come a tile at a time through shared memory as floats.
// DENSE: no list - token t's rows are 0 .. pos + t, in order (QSA's attention up to its dense limit).
template <int KV, bool DENSE>
__global__ void __launch_bounds__(256) sel_attend_kernel(const float* __restrict__ q, const half* __restrict__ kc,
                                                         const half* __restrict__ vc, const int8_t* __restrict__ kcode,
                                                         const half* __restrict__ kscale,
                                                         const int8_t* __restrict__ vcode,
                                                         const half* __restrict__ vscale,
                                                         const uint8_t* __restrict__ k4,
                                                         const uint8_t* __restrict__ v4,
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
    const int n_sel = DENSE ? int(p + 1) : n_top * kpool + int((p + 1) % kpool);
    const int chunk = (n_sel + splits - 1) / splits;
    const int lo = min(n_sel, split * chunk), hi = min(n_sel, lo + chunk);
    const int32_t* list = DENSE ? nullptr : sel + size_t(tok) * sel_stride;
    const size_t row_n = size_t(kv_heads) * ATT_DIM, row_b = size_t(kv_heads) * FP4_HEAD;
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
        if (threadIdx.x < ATT_TILE)
            rows_s[threadIdx.x] = threadIdx.x < nt ? (DENSE ? j0 + int(threadIdx.x) : list[j0 + threadIdx.x]) : 0;
        __syncthreads();
        if constexpr (KV == KV_FP4) {   // eight values a thread: a word of codes and its block's scale
            for (int i = threadIdx.x; i < nt * (ATT_DIM / 8); i += blockDim.x) {
                const int r = i / (ATT_DIM / 8), d = 8 * (i % (ATT_DIM / 8));
                const size_t b = size_t(rows_s[r]) * row_b + size_t(kvh) * FP4_HEAD;
                fp4x8_floats(*reinterpret_cast<const uint32_t*>(k4 + b + d / 2), k4[b + ATT_DIM / 2 + d / 16], &kt[r][d]);
                fp4x8_floats(*reinterpret_cast<const uint32_t*>(v4 + b + d / 2), v4[b + ATT_DIM / 2 + d / 16], &vt[r][d]);
            }
        }
        for (int i = threadIdx.x; i < nt * ATT_DIM && KV != KV_FP4; i += blockDim.x) {
            const int r = i / ATT_DIM, d = i % ATT_DIM;
            const size_t e = size_t(rows_s[r]) * row_n + size_t(kvh) * ATT_DIM + d;
            if constexpr (KV == KV_Q8) {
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


// ---- QSA for a prompt batch: tiles of TT consecutive tokens over the union of their picked blocks

constexpr int TILE_KEYS = 64, TILE_WARPS = 4, TILE_TOKENS = 4;   // keys a step, warps a block, tokens a tile

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    __trap();
#endif
}

// two int8 of `w` (top bits flipped) as a half2, exactly: 0x64XX is 1024 + XX (fattn.cu's i8pair)
__device__ __forceinline__ uint32_t i8pair(uint32_t w, uint32_t sel) {
    uint32_t x = __byte_perm(w, 0x64646464u, sel);
    half2 h = __hsub2(*reinterpret_cast<half2*>(&x), __float2half2_rn(1152.0f));
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t mul2(uint32_t x, half2 s) {
    half2 h = __hmul2(*reinterpret_cast<half2*>(&x), s);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint4 widen(uint2 v) { return make_uint4(v.x, v.y, 0u, 0u); }
__device__ __forceinline__ uint32_t word(const uint4& v, int i) {
    return i < 2 ? (i == 0 ? v.x : v.y) : (i == 2 ? v.z : v.w);
}
__device__ __forceinline__ float scale_of(const uint4& v, int b) {
    const uint32_t w = b < 4 ? (b < 2 ? v.x : v.y) : (b < 6 ? v.z : v.w);
    return __half2float(__ushort_as_half((unsigned short) (b & 1 ? w >> 16 : w & 0xffff)));
}

// Each token's picked blocks (sel: n_top blocks of kpool cells, then its incomplete block's cells) as a bit of its
// tile's byte a block (masks: a row of mpools bytes a tile).  A block a token.
__global__ void tile_mark_kernel(const int32_t* __restrict__ sel, int sel_stride, int n_top, int kpool, long long pos,
                                 unsigned char* __restrict__ masks, size_t mpools) {
    const int tok = blockIdx.x;
    const int tile = tok / TILE_TOKENS, bit = tok % TILE_TOKENS;
    unsigned int* m = reinterpret_cast<unsigned int*>(masks + (size_t) tile * mpools);
    const int32_t* list = sel + (size_t) tok * sel_stride;
    const auto mark = [&](long long b) {
        atomicOr(m + b / 4, 1u << (8 * (b % 4) + bit));
    };
    for (int i = threadIdx.x; i < n_top; i += blockDim.x) mark(list[(size_t) i * kpool] / kpool);
    const long long p = pos + tok;
    if (threadIdx.x == 0 && (p + 1) % kpool) mark((p + 1) / kpool);
}

// A tile's blocks with any bit, in order, as (block << 8 | bits) into list (list_stride a tile), how many into
// count.  A block of 1024 threads a tile.
__global__ void __launch_bounds__(1024) tile_compact_kernel(const unsigned char* __restrict__ masks, size_t mpools,
                                                          int32_t* __restrict__ list, int list_stride,
                                                          int* __restrict__ count, int pools) {
    __shared__ int part[32];
    __shared__ int base;
    const int tile = blockIdx.x;
    const unsigned char* m = masks + (size_t) tile * mpools;
    int32_t* out = list + (size_t) tile * list_stride;
    if (threadIdx.x == 0) base = 0;
    __syncthreads();
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP;
    for (int b0 = 0; b0 < pools; b0 += blockDim.x) {
        const int b = b0 + threadIdx.x;
        const unsigned v = b < pools ? m[b] : 0u;
        const int f = v != 0;
        int x = f;
#pragma unroll
        for (int o = 1; o < WARP; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= o) x += y;
        }
        if (lane == WARP - 1) part[wid] = x;
        __syncthreads();
        if (wid == 0) {
            int y = lane < (int) (blockDim.x / WARP) ? part[lane] : 0;
#pragma unroll
            for (int o = 1; o < WARP; o <<= 1) {
                const int z = __shfl_up_sync(0xffffffffu, y, o);
                if (lane >= o) y += z;
            }
            part[lane] = y;
        }
        __syncthreads();
        const int before = base + (wid ? part[wid - 1] : 0) + x - f;
        if (f && before < list_stride) out[before] = (int32_t) ((b << 8) | v);
        __syncthreads();
        if (threadIdx.x == 0) base += part[blockDim.x / WARP - 1];
        __syncthreads();
    }
    if (threadIdx.x == 0) count[tile] = min(base, list_stride);
}

// --kv nvfp4's dense prompt rows: tile t's list is every block up to its last token's, each with every token's bit
// (the attention kernel masks a row to the cells not after its own token).  A block of threads a tile.
__global__ void tile_dense_kernel(int32_t* __restrict__ list, int list_stride, int* __restrict__ count, long long pos,
                                  int n, int kpool) {
    const int tile = blockIdx.x, tok0 = tile * TILE_TOKENS, tokens = min(TILE_TOKENS, n - tok0);
    const int blocks = int((pos + tok0 + tokens - 1) / kpool) + 1;
    int32_t* out = list + (size_t) tile * list_stride;
    for (int b = threadIdx.x; b < blocks; b += blockDim.x) out[b] = (int32_t) ((b << 8) | ((1 << TILE_TOKENS) - 1));
    if (threadIdx.x == 0) count[tile] = blocks;
}

// A tile's attention, as fattn.cu's fdec_kernel (S = Q K^T and O += P V on m16n8k16 tensor-core steps, the softmax's
// max and sum per row, the keys' q8_0 codes exact as halves with their block scales on the sums), over its blocks'
// cells 64 at a time: a row (token, head of the group) sees a cell where its token picked the cell's block (its bit)
// and the cell is not after the token.  One CUDA block a tile and key group; rows: MT * 16 = TILE_TOKENS * Group.
// KV_FP4: kc and vc are NVFP4 rows, decoded to the halves an fp16 cache holds as they are loaded (fp4x8_halves), and
// from there it is the fp16 path.
template <int MT, int KV, int Group>
__global__ void __launch_bounds__(TILE_WARPS * WARP)
tile_attend_kernel(const float* __restrict__ q, const void* __restrict__ kc, const uint16_t* __restrict__ ks,
                   const void* __restrict__ vc, const uint16_t* __restrict__ vs, const int32_t* __restrict__ list,
                   int list_stride, const int* __restrict__ count, long long pos, int n, int n_head, int kv_heads,
                   float scale, float* __restrict__ out) {
    constexpr int kD = ATT_DIM, Q = MT * 16, QS = kD + 8, PS = TILE_KEYS + 8;
    static_assert(Q == TILE_TOKENS * Group, "a tile's rows");
    __shared__ __align__(16) half Qs[Q * QS];
    __shared__ __align__(16) half Ps[Q * PS];
    __shared__ float red[2][TILE_WARPS][Q];
    __shared__ int cells[TILE_KEYS];
    __shared__ unsigned char bits[TILE_KEYS];
    const int w = threadIdx.x / WARP, lane = threadIdx.x % WARP, g8 = lane / 4, t = lane % 4;
    const int tile = blockIdx.x, grp = blockIdx.y;
    const int tok0 = tile * TILE_TOKENS, tokens = min(TILE_TOKENS, n - tok0);
    const int cnt = count[tile];
    const int32_t* lst = list + (size_t) tile * list_stride;
    const long long p0 = pos + tok0;
    for (int i = threadIdx.x; i < Q * kD; i += blockDim.x) {
        const int row = i / kD, d = i % kD, tok = row / Group;
        const float x = tok < tokens ? q[((size_t) (tok0 + tok) * n_head + grp * Group + row % Group) * kD + d] : 0.f;
        Qs[row * QS + d] = __float2half(x);
    }
    constexpr bool F16 = KV != KV_Q8, FP4 = KV == KV_FP4;   // NVFP4 takes the fp16 path's arithmetic
    constexpr int E = F16 ? 2 : 1;
    constexpr uint32_t kZero = F16 ? 0u : 0x80808080u;
    const size_t width = (size_t) kv_heads * kD, swidth = width / 32, row_b = (size_t) kv_heads * FP4_HEAD;
    const char* kg = FP4 ? (const char*) kc + (size_t) grp * FP4_HEAD : (const char*) kc + (size_t) grp * kD * E;
    const char* vg = FP4 ? (const char*) vc + (size_t) grp * FP4_HEAD
                         : (const char*) vc + ((size_t) grp * kD + 64 * w + 8 * g8) * E;
    const uint16_t* ksg = F16 ? nullptr : ks + (size_t) grp * (kD / 32);
    const uint16_t* vsg = F16 ? nullptr : vs + (size_t) grp * (kD / 32) + (64 * w + 8 * g8) / 32;
    float m[MT][2], l[MT][2], o[MT][8][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        m[mt][0] = m[mt][1] = -INFINITY;
        l[mt][0] = l[mt][1] = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) o[mt][j][0] = o[mt][j][1] = o[mt][j][2] = o[mt][j][3] = 0.f;
    }
    for (int e0 = 0; e0 < cnt; e0 += TILE_KEYS / 4) {
        if (threadIdx.x < TILE_KEYS) {
            const int e = e0 + threadIdx.x / 4;
            const int32_t v = e < cnt ? lst[e] : -1;
            cells[threadIdx.x] = v < 0 ? -1 : (v >> 8) * 4 + (threadIdx.x & 3);
            bits[threadIdx.x] = v < 0 ? 0 : (unsigned char) (v & 0xff);
        }
        __syncthreads();
        uint4 kx[2][8];
        uint4 ksc[2][2] = {};
        uint4 vx[4][4];
        uint16_t vsc[4][4] = {};
        uint32_t kw[2][8], kss[2][8], vw[4][4], vss[4][4];   // FP4: words and scale bytes, decoded where used
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c = cells[16 * w + 8 * nt + g8];
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                if constexpr (FP4) {   // values 32b + 8t .. +7: 4 bytes and their block's scale (0, 0: zeros)
                    const char* hb = kg + (size_t) c * row_b;
                    kw[nt][b] = c < 0 ? 0u : *reinterpret_cast<const uint32_t*>(hb + 16 * b + 4 * t);
                    kss[nt][b] = c < 0 ? 0u : (unsigned char) hb[kD / 2 + 2 * b + t / 2];
                    continue;
                }
                kx[nt][b] = c < 0 ? make_uint4(kZero, kZero, kZero, kZero)
                          : F16 ? *reinterpret_cast<const uint4*>(kg + ((size_t) c * width + 32 * b + 8 * t) * E)
                                : widen(*reinterpret_cast<const uint2*>(kg + (size_t) c * width + 32 * b + 8 * t));
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c2 = cells[16 * w + 8 * nt + 2 * t + j];
                if (!F16 && c2 >= 0) ksc[nt][j] = *reinterpret_cast<const uint4*>(ksg + (size_t) c2 * swidth);
            }
        }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = cells[16 * kk + 2 * t + (i & 1) + 8 * (i >> 1)];
                if constexpr (FP4) {   // values 64w + 8g8 .. +7
                    const char* hb = vg + (size_t) c * row_b;
                    vw[kk][i] = c < 0 ? 0u : *reinterpret_cast<const uint32_t*>(hb + 32 * w + 4 * g8);
                    vss[kk][i] = c < 0 ? 0u : (unsigned char) hb[kD / 2 + 4 * w + g8 / 2];
                    continue;
                }
                vx[kk][i] = c < 0 ? make_uint4(kZero, kZero, kZero, kZero)
                          : F16 ? *reinterpret_cast<const uint4*>(vg + (size_t) c * width * E)
                                : widen(*reinterpret_cast<const uint2*>(vg + (size_t) c * width));
                if (!F16 && c >= 0) vsc[kk][i] = vsg[(size_t) c * swidth];
            }
        float s[MT][2][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) s[mt][nt][0] = s[mt][nt][1] = s[mt][nt][2] = s[mt][nt][3] = 0.f;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            float c[MT][2][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) c[mt][nt][0] = c[mt][nt][1] = c[mt][nt][2] = c[mt][nt][3] = 0.f;
            uint4 kd[2];
            if constexpr (FP4) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) kd[nt] = fp4x8_halves(kw[nt][b], kss[nt][b]);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int d = 32 * b + 8 * t + 4 * h;
                uint32_t bk[2][2];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    if constexpr (F16) {
                        const uint4& kv = FP4 ? kd[nt] : kx[nt][b];
                        bk[nt][0] = h ? kv.z : kv.x;
                        bk[nt][1] = h ? kv.w : kv.y;
                    } else {
                        const uint32_t wd = (h ? kx[nt][b].y : kx[nt][b].x) ^ 0x80808080u;
                        bk[nt][0] = i8pair(wd, 0x4140);
                        bk[nt][1] = i8pair(wd, 0x4342);
                    }
                }
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const uint2 lo = *reinterpret_cast<const uint2*>(&Qs[(mt * 16 + g8) * QS + d]);
                    const uint2 hi = *reinterpret_cast<const uint2*>(&Qs[(mt * 16 + g8 + 8) * QS + d]);
                    const uint32_t a[4] = {lo.x, hi.x, lo.y, hi.y};
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) mma16816(c[mt][nt], a, bk[nt][0], bk[nt][1]);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float sc = F16 ? 1.f : scale_of(ksc[nt][j], b);
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        s[mt][nt][j] += c[mt][nt][j] * sc;
                        s[mt][nt][2 + j] += c[mt][nt][2 + j] * sc;
                    }
                }
        }
        float alpha[MT][2];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int row = mt * 16 + g8 + 8 * r, tok = row / Group;
                float mx = -INFINITY;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int x = 16 * w + 8 * nt + 2 * t + j;
                        const int c = cells[x];
                        float& v = s[mt][nt][2 * r + j];
                        v = tok < tokens && c >= 0 && (bits[x] >> tok & 1) && c <= p0 + tok ? v * scale : -INFINITY;
                        mx = fmaxf(mx, v);
                    }
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                if (t == 0) red[0][w][row] = mx;
            }
        __syncthreads();
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int row = mt * 16 + g8 + 8 * r;
                float top = m[mt][r];
#pragma unroll
                for (int k = 0; k < TILE_WARPS; ++k) top = fmaxf(top, red[0][k][row]);
                alpha[mt][r] = top == -INFINITY ? 1.f : expf(m[mt][r] - top);
                m[mt][r] = top;
                float sum = 0.f;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const float x0 = s[mt][nt][2 * r], x1 = s[mt][nt][2 * r + 1];
                    const half2 pp = __floats2half2_rn(x0 == -INFINITY ? 0.f : expf(x0 - top),
                                                       x1 == -INFINITY ? 0.f : expf(x1 - top));
                    sum += __low2float(pp) + __high2float(pp);
                    *reinterpret_cast<half2*>(&Ps[row * PS + 16 * w + 8 * nt + 2 * t]) = pp;
                }
                sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                if (t == 0) red[1][w][row] = sum;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    o[mt][j][2 * r] *= alpha[mt][r];
                    o[mt][j][2 * r + 1] *= alpha[mt][r];
                }
            }
        __syncthreads();
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int row = mt * 16 + g8 + 8 * r;
                float sum = 0.f;
#pragma unroll
                for (int k = 0; k < TILE_WARPS; ++k) sum += red[1][k][row];
                l[mt][r] = l[mt][r] * alpha[mt][r] + sum;
            }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t a[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const half* pp = &Ps[(mt * 16 + g8) * PS + 16 * kk + 2 * t];
                a[mt][0] = *reinterpret_cast<const uint32_t*>(pp);
                a[mt][1] = *reinterpret_cast<const uint32_t*>(pp + 8 * PS);
                a[mt][2] = *reinterpret_cast<const uint32_t*>(pp + 8);
                a[mt][3] = *reinterpret_cast<const uint32_t*>(pp + 8 * PS + 8);
            }
            if constexpr (F16) {
                uint4 vd[4];
                if constexpr (FP4) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) vd[i] = fp4x8_halves(vw[kk][i], vss[kk][i]);
                }
                const uint4* vr = FP4 ? vd : vx[kk];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t sel = j & 1 ? 0x7632 : 0x5410;
                    const uint32_t b0 = __byte_perm(word(vr[0], j / 2), word(vr[1], j / 2), sel);
                    const uint32_t b1 = __byte_perm(word(vr[2], j / 2), word(vr[3], j / 2), sel);
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) mma16816(o[mt][j], a[mt], b0, b1);
                }
                continue;
            }
            const half2 s01 = __halves2half2(__ushort_as_half(vsc[kk][0]), __ushort_as_half(vsc[kk][1]));
            const half2 s89 = __halves2half2(__ushort_as_half(vsc[kk][2]), __ushort_as_half(vsc[kk][3]));
#pragma unroll
            for (int wd = 0; wd < 2; ++wd) {
                const uint32_t x0 = (wd ? vx[kk][0].y : vx[kk][0].x) ^ 0x80808080u;
                const uint32_t x1 = (wd ? vx[kk][1].y : vx[kk][1].x) ^ 0x80808080u;
                const uint32_t x2 = (wd ? vx[kk][2].y : vx[kk][2].x) ^ 0x80808080u;
                const uint32_t x3 = (wd ? vx[kk][3].y : vx[kk][3].x) ^ 0x80808080u;
                const uint32_t lo01 = __byte_perm(x0, x1, 0x5140), hi01 = __byte_perm(x0, x1, 0x7362);
                const uint32_t lo89 = __byte_perm(x2, x3, 0x5140), hi89 = __byte_perm(x2, x3, 0x7362);
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const uint32_t sel = jj & 1 ? 0x4342 : 0x4140;
                    const uint32_t b0 = mul2(i8pair(jj < 2 ? lo01 : hi01, sel), s01);
                    const uint32_t b1 = mul2(i8pair(jj < 2 ? lo89 : hi89, sel), s89);
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) mma16816(o[mt][4 * wd + jj], a[mt], b0, b1);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = mt * 16 + g8 + 8 * r, tok = row / Group;
            if (tok >= tokens) continue;
            const float inv = l[mt][r] > 0.f ? 1.f / l[mt][r] : 0.f;
            float4* dst = reinterpret_cast<float4*>(
                out + ((size_t) (tok0 + tok) * n_head + grp * Group + row % Group) * kD + 64 * w + 16 * t);
            dst[0] = make_float4(o[mt][0][2 * r] * inv, o[mt][1][2 * r] * inv, o[mt][2][2 * r] * inv, o[mt][3][2 * r] * inv);
            dst[1] = make_float4(o[mt][4][2 * r] * inv, o[mt][5][2 * r] * inv, o[mt][6][2 * r] * inv, o[mt][7][2 * r] * inv);
            dst[2] = make_float4(o[mt][0][2 * r + 1] * inv, o[mt][1][2 * r + 1] * inv, o[mt][2][2 * r + 1] * inv,
                                 o[mt][3][2 * r + 1] * inv);
            dst[3] = make_float4(o[mt][4][2 * r + 1] * inv, o[mt][5][2 * r + 1] * inv, o[mt][6][2 * r + 1] * inv,
                                 o[mt][7][2 * r + 1] * inv);
        }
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

void q4_hc_post_norm_q8(const float* x, const float* inject, float* r, const float* w, float* y, void* yq, int n_embd,
                        int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (n_embd % 256 != 0) throw std::invalid_argument("q4_hc_post_norm_q8: streams of a multiple of 256 values");
    hc_post_norm_q8_kernel<<<rows * hc, 256, 0, cs(stream)>>>(x, inject, r, w, y, (Q81*) yq, n_embd, hc, eps);
    ck("q4_hc_post_norm_q8");
}

bool q4_hc_down_lo(const void* w, const void* xq, float* lo, float* inject, int n_in, int lr, int extra, int hc,
                   int rows, void* stream) {
    if (rows < 1 || rows > kHcMaxRows || n_in % 1024 != 0 || lr % 32 != 0) return false;
    hc_down_lo_kernel<<<lr + extra, 128, 0, cs(stream)>>>((const Q80*) w, (const Q81*) xq, lo, inject, n_in, lr, extra,
                                                          1.0f / float(hc), rows);
    ck("q4_hc_down_lo");
    return true;
}

bool q4_hc_up_mean(const void* w, const float* lo, const float* xn, float* out, void* outq, unsigned* cnt, int n_embd,
                   int hc, int lr, int rows, void* stream) {
    if (rows < 1 || rows > kHcMaxRows || lr % 32 != 0 || lr > 256 || n_embd % 32 != 0 || (outq && !cnt)) return false;
    hc_up_mean_kernel<<<n_embd / 4, 128, 0, cs(stream)>>>((const Q80*) w, lo, xn, out, (Q81*) outq, cnt, n_embd, hc,
                                                          lr, 1.0f / float(hc), rows);
    ck("q4_hc_up_mean");
    return true;
}

void q4_gdn_conv_gates(const float* x, size_t x_stride, const float* ba, const float* w, float* past, float* qkv,
                       float* decay, float* share, const float* dt, const float* a, int dim, int k_heads, int v_heads,
                       int rows, float eps, void* stream, float* snap, size_t stride, unsigned snaps) {
    if (rows <= 0) return;
    if (dim != 128) throw std::invalid_argument("q4_gdn_conv_gates: heads of 128 values");
    gdn_conv_gates_kernel<<<2 * k_heads + v_heads + 1, dim, 0, cs(stream)>>>(
        x, x_stride, ba, w, past, qkv, decay, share, dt, a, dim, k_heads, v_heads, rows, eps, snap, stride,
        snap ? snaps : 0u);
    ck("q4_gdn_conv_gates");
}

void q4_gdn_out_q8(float* out, const float* z, size_t z_stride, const float* o_norm, void* outq, int dim, int n_head,
                   int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (dim != 128) throw std::invalid_argument("q4_gdn_out_q8: heads of 128 values");
    gdn_out_q8_kernel<<<rows * n_head, dim, 0, cs(stream)>>>(out, z, z_stride, o_norm, (Q81*) outq, dim, n_head, eps);
    ck("q4_gdn_out_q8");
}

void q4_mul_sigmoid_q8(float* acc, const float* g, void* q, int n, int rows, int g_stride, void* stream) {
    if (rows <= 0) return;
    if (n % 32 != 0 || rows > 65535) throw std::invalid_argument("q4_mul_sigmoid_q8: rows of a multiple of 32");
    mul_sigmoid_q8_kernel<<<dim3(grid(n, 256), rows), 256, 0, cs(stream)>>>(acc, g, (Q81*) q, n, g_stride);
    ck("q4_mul_sigmoid_q8");
}

void q4_swiglu_q8(const float* gate, const float* up, void* q, int n, int rows, float limit, void* stream) {
    if (rows <= 0) return;
    if (n % 32 != 0) throw std::invalid_argument("q4_swiglu_q8: rows of a multiple of 32");
    swiglu_q8_kernel<<<dim3(grid(n, 256), rows), 256, 0, cs(stream)>>>(gate, up, (Q81*) q, n, limit);
    ck("q4_swiglu_q8");
}

void q4_swiglu_rows_q8(const float* gate_up, void* q, int n, int rows, float limit, void* stream) {
    if (rows <= 0) return;
    if (n % 32 != 0) throw std::invalid_argument("q4_swiglu_rows_q8: rows of a multiple of 32");
    swiglu_rows_q8_kernel<<<dim3(grid(n, 256), rows), 256, 0, cs(stream)>>>(gate_up, (Q81*) q, n, limit);
    ck("q4_swiglu_rows_q8");
}

void q4_hc_lo_q8(const float* li, float* lo, void* loq, float* inject, int lr, int extra, int hc, int rows,
                 void* stream) {
    if (rows <= 0) return;
    if (lr % 32 != 0 || extra > 32) throw std::invalid_argument("q4_hc_lo_q8: lr a multiple of 32");
    hc_lo_q8_kernel<<<rows, std::min(1024, std::max(lr, 32)), 0, cs(stream)>>>(li, lo, (Q81*) loq, inject, lr, extra,
                                                                              1.0f / float(hc));
    ck("q4_hc_lo_q8");
}

void q4_hc_mean_q8(const float* xn, const float* gate, float* out, void* outq, int n_embd, int hc, int rows,
                   void* stream) {
    if (rows <= 0) return;
    hc_mean_q8_kernel<<<dim3(grid(n_embd, 256), rows), 256, 0, cs(stream)>>>(xn, gate, out, (Q81*) outq, n_embd, hc,
                                                                            1.0f / float(hc));
    ck("q4_hc_mean_q8");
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
                 float theta_scale, float eps, int64_t pos, const long long* at, int rows, void* stream, int pool_ring,
                 int64_t shift, const int32_t* thw, int sections) {
    if (rows <= 0) return;
    if (dim > 256) throw std::invalid_argument("q4_idx_pool: keys of 256 values at most");
    idx_pool_kernel<<<rows, std::max(32, (dim + 31) / 32 * 32), 0, cs(stream)>>>(
        (const half*) ring, ring_rows, (half*) pool, w, dim, kpool, n_rot, theta_scale, eps, (long long) pos, at,
        pool_ring, (long long) shift, thw, sections);
    ck("q4_idx_pool");
}

void q4_idx_score(const float* q, const uint16_t* pool, float* score, int score_stride, int dim, int n_head,
                  int kpool, float scale, int64_t pos, int rows, void* stream, const long long* at, int max_pools,
                  int64_t base, int pool_ring) {
    if (rows <= 0) return;
    if (dim != SCORE_DIM || n_head != SCORE_HEADS)
        throw std::invalid_argument("q4_idx_score: 4 heads of 128 values only");
    const int n_pool = at ? max_pools : int((pos + rows) / kpool);
    if (n_pool <= 0) return;
    idx_score_kernel<<<dim3(grid(n_pool, SCORE_POOLS), grid(rows, SCORE_TOK)), 256, 0, cs(stream)>>>(
        q, (const half*) pool, score, score_stride, kpool, scale, (long long) pos, rows, at, (long long) base, pool_ring);
    ck("q4_idx_score");
}

__global__ void sel_ring_kernel(int32_t* __restrict__ sel, int n, long long add, int ring) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) sel[i] = int32_t((sel[i] + add) % ring);
}

void q4_sel_ring(int32_t* sel, int n, int64_t add, int ring, void* stream) {
    if (n <= 0) return;
    sel_ring_kernel<<<grid(n, 256), 256, 0, cs(stream)>>>(sel, n, (long long) add, ring);
    ck("q4_sel_ring");
}

// ---- --kv-host

namespace {

__global__ void hc_invalidate_kernel(int32_t* __restrict__ slot_of, int32_t* __restrict__ owner, int kpool,
                                     long long pos, const long long* __restrict__ at, int rows) {
    if (at) pos = *at;
    const long long b0 = pos / kpool, b1 = (pos + rows - 1) / kpool;
    for (long long b = b0 + blockIdx.x * blockDim.x + threadIdx.x; b <= b1; b += (long long) gridDim.x * blockDim.x) {
        const int s = slot_of[b];
        if (s >= 0) {
            owner[s] = -1;
            slot_of[b] = -1;
        }
    }
}

// a new call: its number, no misses yet
__global__ void hc_begin_kernel(uint32_t* ctr) {
    ++ctr[0];
    ctr[1] = 0;
}

// token blockIdx.y's picks: a hit stamps its slot with the call, a miss joins the call's list once
__global__ void hc_mark_kernel(const int32_t* __restrict__ sel, int sel_stride, int n_top, int kpool,
                               int32_t* __restrict__ slot_of, int32_t* __restrict__ want, int32_t* __restrict__ stamp,
                               int32_t* __restrict__ misses, uint32_t* __restrict__ ctr) {
    const int t = blockIdx.y;
    const int call = (int) ctr[0];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_top; i += gridDim.x * blockDim.x) {
        const int b = sel[(size_t) t * sel_stride + (size_t) i * kpool] / kpool;
        const int s = slot_of[b];
        if (s >= 0) stamp[s] = call;
        else if (atomicExch(&want[b], call) != call) misses[atomicAdd(&ctr[1], 1u)] = b;
    }
}

// each missed block takes a slot no pick of this call holds, from the clock hand on
__global__ void hc_alloc_kernel(int32_t* __restrict__ slot_of, int32_t* __restrict__ owner,
                                int32_t* __restrict__ stamp, int32_t* __restrict__ misses, uint32_t* __restrict__ ctr,
                                int slots) {
    const int call = (int) ctr[0];
    const int n = (int) ctr[1];
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        int s;
        for (;;) {
            s = (int) (atomicAdd(&ctr[2], 1u) % (unsigned) slots);
            const int o = stamp[s];
            if (o != call && atomicCAS(&stamp[s], o, call) == o) break;
        }
        const int b = misses[i];
        const int old = owner[s];
        if (old >= 0 && slot_of[old] == s) slot_of[old] = -1;
        owner[s] = b;
        slot_of[b] = s;
    }
}

// a block's kpool rows (codes then scales, K then V) from the host into slot `s`: 16 bytes a thread.  code_b and
// scale_b: a block's bytes of codes and of scales (NVFP4 rows: all codes, no scales).
__device__ __forceinline__ void hc_copy_block(const int8_t* hkc, const uint16_t* hks, const int8_t* hvc,
                                              const uint16_t* hvs, int8_t* kc, uint16_t* ks, int8_t* vc,
                                              uint16_t* vs, long long b, int s, size_t code_b, size_t scale_b) {
    const size_t n_code = code_b / 16, n_scale = scale_b / 16;
    const int4* src[4] = {(const int4*) (hkc + b * code_b), (const int4*) ((const uint8_t*) hks + b * scale_b),
                          (const int4*) (hvc + b * code_b), (const int4*) ((const uint8_t*) hvs + b * scale_b)};
    int4* dst[4] = {(int4*) (kc + (size_t) s * code_b), (int4*) ((uint8_t*) ks + (size_t) s * scale_b),
                    (int4*) (vc + (size_t) s * code_b), (int4*) ((uint8_t*) vs + (size_t) s * scale_b)};
    for (size_t i = threadIdx.x; i < 2 * (n_code + n_scale); i += blockDim.x) {
        const int side = i < n_code ? 0 : i < n_code + n_scale ? 1 : i < 2 * n_code + n_scale ? 2 : 3;
        const size_t j = side == 0 ? i : side == 1 ? i - n_code : side == 2 ? i - n_code - n_scale : i - 2 * n_code - n_scale;
        dst[side][j] = src[side][j];
    }
}

// blocks [0, n misses) of the call, then block tails + t: token t's incomplete block
__global__ void hc_copy_kernel(const int8_t* __restrict__ hkc, const uint16_t* __restrict__ hks,
                               const int8_t* __restrict__ hvc, const uint16_t* __restrict__ hvs, int8_t* kc,
                               uint16_t* ks, int8_t* vc, uint16_t* vs, const int32_t* __restrict__ slot_of,
                               const int32_t* __restrict__ misses, const uint32_t* __restrict__ ctr, int slots,
                               int kpool, size_t code_b, size_t scale_b, long long pos,
                               const long long* __restrict__ at, int rows) {
    if (at) pos = *at;
    const int n = (int) ctr[1];
    for (int i = blockIdx.x; i < n + rows; i += gridDim.x) {
        long long b;
        int s;
        if (i < n) {
            b = misses[i];
            s = slot_of[b];
        } else {
            const int t = i - n;
            b = (pos + t + 1) / kpool;   // the block its own rows past the whole ones are in
            s = slots + t;
        }
        hc_copy_block(hkc, hks, hvc, hvs, kc, ks, vc, vs, b, s, code_b, scale_b);
    }
}

// the lists as rows of the VRAM cache
__global__ void hc_remap_kernel(int32_t* __restrict__ sel, int sel_stride, int n_top, int kpool,
                                const int32_t* __restrict__ slot_of, int slots, long long pos,
                                const long long* __restrict__ at) {
    if (at) pos = *at;
    const int t = blockIdx.y;
    const long long p = pos + t;
    const int whole = n_top * kpool, n_sel = whole + int((p + 1) % kpool);
    int32_t* list = sel + (size_t) t * sel_stride;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_sel; i += gridDim.x * blockDim.x) {
        const int c = list[i];
        const int s = i < whole ? slot_of[c / kpool] : slots + t;
        list[i] = s * kpool + c % kpool;
    }
}

__global__ void hc_mirror_kernel(const int8_t* __restrict__ hkc, const uint16_t* __restrict__ hks,
                                 const int8_t* __restrict__ hvc, const uint16_t* __restrict__ hvs, int8_t* mkc,
                                 uint16_t* mks, int8_t* mvc, uint16_t* mvs, size_t cb, size_t sb, long long pos,
                                 const long long* __restrict__ at, int rows, int mrows) {
    if (at) pos = *at;
    const long long end = min(pos + rows, (long long) mrows);
    if (pos >= end) return;
    const size_t n_code = (size_t) (end - pos) * cb / 16, n_scale = (size_t) (end - pos) * sb / 16;
    const size_t c0 = (size_t) pos * cb / 16, s0 = (size_t) pos * sb / 16;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_code; i += (size_t) gridDim.x * blockDim.x) {
        ((int4*) mkc)[c0 + i] = ((const int4*) hkc)[c0 + i];
        ((int4*) mvc)[c0 + i] = ((const int4*) hvc)[c0 + i];
    }
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_scale; i += (size_t) gridDim.x * blockDim.x) {
        ((int4*) mks)[s0 + i] = ((const int4*) hks)[s0 + i];
        ((int4*) mvs)[s0 + i] = ((const int4*) hvs)[s0 + i];
    }
}

}  // namespace

void q4_hc_invalidate(const Q4HostCache& c, int kpool, int64_t pos, const long long* at, int rows, void* stream) {
    if (rows <= 0) return;
    hc_invalidate_kernel<<<std::max(1, std::min(64, grid(rows / kpool + 2, 256))), 256, 0, cs(stream)>>>(
        c.slot_of, c.owner, kpool, (long long) pos, at, rows);
    ck("q4_hc_invalidate");
}

// A row's bytes of codes and of scales: q8_0 (row_n codes, row_n / 32 fp16 scales) or NVFP4 (all in its codes).
static void hc_row_bytes(int row_n, bool fp4, size_t& cb, size_t& sb) {
    cb = fp4 ? (size_t) (row_n / ATT_DIM) * FP4_HEAD : (size_t) row_n;
    sb = fp4 ? 0 : (size_t) (row_n / 32) * sizeof(uint16_t);
}

void q4_hc_resolve(const Q4HostCache& c, int32_t* sel, int sel_stride, int n_top, int kpool, int64_t pos,
                   const long long* at, int rows, Kvq8 hk, Kvq8 hv, int row_n, void* stream, bool fp4) {
    if (rows <= 0) return;
    if (rows > c.tails || rows * n_top > c.slots) throw std::logic_error("q4_hc_resolve: more picks than slots");
    size_t cb, sb;
    hc_row_bytes(row_n, fp4, cb, sb);
    if ((kpool * cb) % 16 || (kpool * sb) % 16 || (fp4 && row_n % ATT_DIM))
        throw std::invalid_argument("q4_hc_resolve: row size");
    hc_begin_kernel<<<1, 1, 0, cs(stream)>>>(c.ctr);
    hc_mark_kernel<<<dim3(grid(n_top, 256), rows), 256, 0, cs(stream)>>>(sel, sel_stride, n_top, kpool, c.slot_of,
                                                                        c.want, c.stamp, c.misses, c.ctr);
    hc_alloc_kernel<<<1, 1024, 0, cs(stream)>>>(c.slot_of, c.owner, c.stamp, c.misses, c.ctr, c.slots);
    hc_copy_kernel<<<256, 128, 0, cs(stream)>>>(hk.codes, hk.scales, hv.codes, hv.scales, c.kc, c.ks, c.vc, c.vs,
                                                c.slot_of, c.misses, c.ctr, c.slots, kpool, (size_t) kpool * cb,
                                                (size_t) kpool * sb, (long long) pos, at, rows);
    hc_remap_kernel<<<dim3(grid(n_top * kpool + kpool, 256), rows), 256, 0, cs(stream)>>>(
        sel, sel_stride, n_top, kpool, c.slot_of, c.slots, (long long) pos, at);
    ck("q4_hc_resolve");
}

void q4_hc_mirror(Kvq8 hk, Kvq8 hv, int8_t* mkc, uint16_t* mks, int8_t* mvc, uint16_t* mvs, int row_n, int64_t pos,
                  const long long* at, int rows, int mrows, void* stream, bool fp4) {
    if (rows <= 0 || (!at && pos >= mrows)) return;
    size_t cb, sb;
    hc_row_bytes(row_n, fp4, cb, sb);
    if (cb % 16 || sb % 16) throw std::invalid_argument("q4_hc_mirror: row size");
    hc_mirror_kernel<<<64, 256, 0, cs(stream)>>>(hk.codes, hk.scales, hv.codes, hv.scales, mkc, mks, mvc, mvs, cb, sb,
                                                 (long long) pos, at, rows, mrows);
    ck("q4_hc_mirror");
}

size_t q4_sel_part_floats(int rows, int n_head, int splits, int dim) {
    return size_t(rows) * n_head * splits * (dim + 2);
}

void q4_sel_attend(const float* q, const uint16_t* kc, const uint16_t* vc, Kvq8 kq, Kvq8 vq, const int32_t* sel,
                   int sel_stride, int n_top, int kpool, int64_t pos, int rows, float* part, int splits, float* out,
                   int dim, int n_head, int kv_heads, float scale, void* stream, const long long* at,
                   const uint8_t* k4, const uint8_t* v4) {
    if (rows <= 0) return;
    if (dim != ATT_DIM || n_head % kv_heads != 0 || n_head / kv_heads > 8)
        throw std::invalid_argument("q4_sel_attend: heads of 256 values, 8 query heads a key head at most");
    if (!sel && !k4) throw std::invalid_argument("q4_sel_attend: the dense form reads NVFP4 caches only");
    splits = std::max(1, splits);
    const dim3 g(splits, kv_heads, rows);
    const auto run = [&](auto kernel) {
        kernel<<<g, 256, 0, cs(stream)>>>(q, (const half*) kc, (const half*) vc, kq.codes, (const half*) kq.scales,
                                          vq.codes, (const half*) vq.scales, k4, v4, sel, sel_stride, n_top, kpool,
                                          (long long) pos, part, out, n_head, kv_heads, scale, at);
    };
    if (k4 && !sel) run(sel_attend_kernel<KV_FP4, true>);
    else if (k4) run(sel_attend_kernel<KV_FP4, false>);
    else if (kq.codes) run(sel_attend_kernel<KV_Q8, false>);
    else run(sel_attend_kernel<KV_F16, false>);
    if (splits > 1) sel_combine_kernel<<<rows * n_head, ATT_DIM, 0, cs(stream)>>>(part, out, splits);
    ck("q4_sel_attend");
}


size_t q4_tile_mask_bytes(int rows, int max_context, int kpool) {
    return size_t((rows + TILE_TOKENS - 1) / TILE_TOKENS) * (size_t(max_context / kpool + 8) / 4 * 4);
}
int q4_tile_list_stride(int n_top) { return TILE_TOKENS * (n_top + 1); }
int q4_tile_tokens() { return TILE_TOKENS; }

bool q4_sel_attend_tiles(const float* q, const uint16_t* kc, const uint16_t* vc, Kvq8 kq, Kvq8 vq, const int32_t* sel,
                         int sel_stride, int n_top, int kpool, int64_t pos, int n, unsigned char* masks,
                         size_t mask_bytes, int32_t* list, int* count, float* out, int dim, int n_head, int kv_heads,
                         float scale, void* stream, const uint8_t* k4, const uint8_t* v4) {
    if (n <= 0) return true;
    if (dim != ATT_DIM || n_head / kv_heads != 8 || n_head % kv_heads != 0) return false;
    const int tiles = (n + TILE_TOKENS - 1) / TILE_TOKENS;
    const int pools = int((pos + n) / kpool) + 1;
    const size_t mpools = size_t(pools + 7) / 4 * 4;
    const int stride = q4_tile_list_stride(n_top);
    if (!sel) {   // dense: a tile's every block up to its last token's (the kernel masks each row causally)
        if (!k4) return false;
        if (pools > stride) return false;
        tile_dense_kernel<<<tiles, 256, 0, cs(stream)>>>(list, stride, count, (long long) pos, n, kpool);
    } else {
        if ((size_t) tiles * mpools > mask_bytes) return false;
        cudaMemsetAsync(masks, 0, (size_t) tiles * mpools, cs(stream));
        tile_mark_kernel<<<n, 256, 0, cs(stream)>>>(sel, sel_stride, n_top, kpool, (long long) pos, masks, mpools);
        tile_compact_kernel<<<tiles, 1024, 0, cs(stream)>>>(masks, mpools, list, stride, count, pools);
    }
    const dim3 g(tiles, kv_heads);
    if (k4)
        tile_attend_kernel<2, KV_FP4, 8><<<g, TILE_WARPS * WARP, 0, cs(stream)>>>(
            q, k4, nullptr, v4, nullptr, list, stride, count, (long long) pos, n, n_head, kv_heads, scale, out);
    else if (kq.codes)
        tile_attend_kernel<2, KV_Q8, 8><<<g, TILE_WARPS * WARP, 0, cs(stream)>>>(
            q, kq.codes, kq.scales, vq.codes, vq.scales, list, stride, count, (long long) pos, n, n_head, kv_heads,
            scale, out);
    else
        tile_attend_kernel<2, KV_F16, 8><<<g, TILE_WARPS * WARP, 0, cs(stream)>>>(
            q, kc, nullptr, vc, nullptr, list, stride, count, (long long) pos, n, n_head, kv_heads, scale, out);
    ck("q4_sel_attend_tiles");
    return true;
}

// ---- --kv nvfp4: the store

namespace {

// A block of 128 threads a token's head: thread i the values 2i and 2i + 1, the 8 threads of a block of 16 values
// together for its largest magnitude; vLLM's rule (qwen4_kv_nvfp4.hpp).  The row: *at (a recorded launch) or pos,
// plus the token, modulo ring when ring > 0.
__global__ void __launch_bounds__(128) store_fp4_kernel(const float* __restrict__ x, uint8_t* __restrict__ dst,
                                                        int kv_heads, long long pos, const long long* __restrict__ at,
                                                        int ring) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const float2 v = reinterpret_cast<const float2*>(x + ((size_t) t * kv_heads + h) * ATT_DIM)[i];
    float amax = kv_nvfp4_absmax(kv_nvfp4_absmax(0.0f, v.x), v.y);
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float s = kv_nvfp4_code_scale(amax);
    long long row = (at ? *at : pos) + t;
    if (ring > 0) row %= ring;
    uint8_t* head = dst + ((size_t) row * kv_heads + h) * FP4_HEAD;
    head[i] = (uint8_t) (kv_nvfp4_code(v.x, s) | (kv_nvfp4_code(v.y, s) << 4));
    if ((i & 7) == 0) head[ATT_DIM / 2 + i / 8] = (uint8_t) kv_nvfp4_scale_byte(amax);
}

}  // namespace

void q4_store_fp4(const float* x, uint8_t* cache, int dim, int kv_heads, int64_t pos, const long long* at, int rows,
                  int ring, void* stream) {
    if (rows <= 0) return;
    if (dim != ATT_DIM) throw std::invalid_argument("q4_store_fp4: heads of 256 values");
    store_fp4_kernel<<<dim3(kv_heads, rows), 128, 0, cs(stream)>>>(x, cache, kv_heads, (long long) pos, at, ring);
    ck("q4_store_fp4");
}

}  // namespace strata::poly
