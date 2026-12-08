// src/poly/route_test.cu - route_rows() against the hosts' routing: the same experts for every token, and the same
// weights up to a few units in the last place.  The host side is the architectures' route() written out once more
// (softmax: Qwen3.6, Gemma 4's with its scale and each expert's own; sigmoid with a bias: GLM 5.3 Flash and
// LFM2.5; sqrt of softplus with a bias: DeepSeek V4; sigmoid with the pick on the bare scores: Kolibri 1).  Random
// scores, and some tokens whose top scores tie.
//
// Then the guard against non-finite scores (upstream d72af6801): on finite logits route_rows() is the kernel before it
// bit for bit, and NaN / -inf / +inf rows give ids inside the layer, distinct, with finite weights.
//
// usage: poly_route_test   (exit 0: every pick the same and every weight close)
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace strata::poly;

// What the hosts do, gate 0 softmax / 1 sigmoid / 2 sqrt(softplus), as their route() functions have it.  `by`
// gets what the experts were picked by.
void host_route(const float* lg, int n_expert, int n_used, int gate, float in_scale, const float* bias,
                const float* escale, bool norm, float w_scale, int* ids, float* w, std::vector<float>& by) {
    std::vector<float> p(n_expert), pick(n_expert);
    double all = 0.0;
    float mx = -INFINITY;
    for (int e = 0; e < n_expert; ++e) mx = std::max(mx, lg[e] * in_scale);
    for (int e = 0; e < n_expert; ++e) {
        const float x = lg[e] * in_scale;
        // gate 3 (SIGMOID_LOGIT_ADD, Kolibri 1): the weight is the sigmoid of the score, the pick is on the score
        p[e] = gate == 0 ? std::exp(x - mx)
             : gate == 2 ? std::sqrt(x > 20.0f ? x : std::log(1.0f + std::exp(x)))
                         : 1.f / (1.f + std::exp(-x));
        all += p[e];
        pick[e] = (gate == 3 ? x : p[e]) + (bias ? bias[e] : 0.f);
    }
    by = pick;
    const float inv = gate == 0 ? (float) (1.0 / all) : 1.f;
    float sum = 0.f;
    for (int k = 0; k < n_used; ++k) {
        int best = 0;
        for (int e = 1; e < n_expert; ++e)
            if (pick[e] > pick[best]) best = e;
        pick[best] = -INFINITY;
        ids[k] = best;
        w[k] = p[best] * inv;
        sum += w[k];
    }
    for (int k = 0; k < n_used; ++k) {
        if (norm) w[k] /= std::max(sum, 6.103515625e-5f);
        if (escale) w[k] *= escale[ids[k]];
        if (w_scale != 0.f) w[k] *= w_scale;
    }
}

int check(int gate, int n_expert, int n_used, float in_scale, bool with_bias, bool with_escale, bool norm,
          float w_scale, std::mt19937& rng) {
    const int rows = 4096;
    std::normal_distribution<float> nd(0.f, 2.f);
    std::vector<float> lg((size_t) rows * n_expert), bias(n_expert), escale(n_expert);
    for (float& x : lg) x = nd(rng);
    for (int t = 0; t < rows; t += 7)   // ties at the top: the lower expert goes first on both sides
        lg[(size_t) t * n_expert + 5] = lg[(size_t) t * n_expert + 9] = 9.f;
    for (float& b : bias) b = with_bias ? 0.05f * nd(rng) : 0.f;
    for (float& s : escale) s = 0.5f + std::abs(nd(rng)) * 0.1f;
    float *d_lg, *d_bias, *d_escale, *d_w;
    int32_t* d_ids;
    cudaMalloc(&d_lg, lg.size() * sizeof(float));
    cudaMalloc(&d_bias, n_expert * sizeof(float));
    cudaMalloc(&d_escale, n_expert * sizeof(float));
    cudaMalloc(&d_w, (size_t) rows * n_used * sizeof(float));
    cudaMalloc(&d_ids, (size_t) rows * n_used * sizeof(int32_t));
    cudaMemcpy(d_lg, lg.data(), lg.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bias, bias.data(), n_expert * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_escale, escale.data(), n_expert * sizeof(float), cudaMemcpyHostToDevice);
    route_rows(d_lg, n_expert, n_used, rows, gate, in_scale, with_bias ? d_bias : nullptr,
               with_escale ? d_escale : nullptr, norm, w_scale, d_ids, d_w, nullptr);
    std::vector<int32_t> ids((size_t) rows * n_used);
    std::vector<float> w((size_t) rows * n_used);
    cudaMemcpy(ids.data(), d_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(w.data(), d_w, w.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_lg), cudaFree(d_bias), cudaFree(d_escale), cudaFree(d_w), cudaFree(d_ids);
    // A pick may go the other way where two experts' scores are a rounding apart: the card's expf and the host's
    // std::exp differ in the last bit now and then (MSVC's more often than glibc's).  That is a tie, and the token's
    // later picks are not compared.
    int bad_ids = 0, ties = 0;
    double worst = 0.0;
    std::vector<int> hi(n_used);
    std::vector<float> hw(n_used), by;
    for (int t = 0; t < rows; ++t) {
        host_route(lg.data() + (size_t) t * n_expert, n_expert, n_used, gate, in_scale,
                   with_bias ? bias.data() : nullptr, with_escale ? escale.data() : nullptr, norm, w_scale, hi.data(),
                   hw.data(), by);
        for (int k = 0; k < n_used; ++k) {
            const size_t i = (size_t) t * n_used + k;
            if (ids[i] != hi[k]) {
                const double a = by[(size_t) hi[k]], b = by[(size_t) ids[i]];
                if (std::abs(a - b) <= 4e-7 * std::max(std::abs(a), std::abs(b))) ++ties;
                else ++bad_ids;
                break;
            }
            worst = std::max(worst, std::abs((double) w[i] - hw[k]) / std::max(1e-12, (double) std::abs(hw[k])));
        }
    }
    const bool ok = bad_ids == 0 && worst < 1e-5;
    std::printf("gate %d, %d experts, %d used: %d picks differ, %d rounding ties, weights within %.2g relative: %s\n",
                gate, n_expert, n_used, bad_ids, ties, worst, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}

// route_kernel as it was before its guard against non-finite scores (kernels.cu before upstream d72af6801's fix),
// word for word: on finite logits the guarded kernel must give these ids and weights to the bit.
constexpr int kWarp = 32;
__device__ __forceinline__ float ref_warp_sum(float x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, kWarp);
    return x;
}
template <int PER>
__global__ void route_kernel_unguarded(const float* __restrict__ logits, int n_expert, int n_used, int rows, int gate,
                                       float in_scale, const float* __restrict__ bias, const float* __restrict__ escale,
                                       bool norm, float w_scale, int32_t* __restrict__ ids, float* __restrict__ w) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / kWarp, lane = threadIdx.x % kWarp;
    if (row >= rows) return;
    const float* lg = logits + size_t(row) * n_expert;
    float p[PER], pick[PER];
    float mx = -INFINITY;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int e = lane + k * kWarp;
        p[k] = e < n_expert ? lg[e] * in_scale : -INFINITY;
        mx = fmaxf(mx, p[k]);
    }
    if (gate == 0) {
#pragma unroll
        for (int o = kWarp / 2; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o, kWarp));
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            p[k] = lane + k * kWarp < n_expert ? expf(p[k] - mx) : 0.0f;
            sum += p[k];
        }
        const float inv = 1.0f / ref_warp_sum(sum);
#pragma unroll
        for (int k = 0; k < PER; ++k) p[k] *= inv;
    } else if (gate == 3) {
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int e = lane + k * kWarp;
            pick[k] = e < n_expert ? p[k] + (bias ? bias[e] : 0.0f) : -INFINITY;
            p[k] = e < n_expert ? 1.0f / (1.0f + expf(-p[k])) : -INFINITY;
        }
    } else {
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const float x = p[k];
            p[k] = gate == 1 ? 1.0f / (1.0f + expf(-x)) : sqrtf(x > 20.0f ? x : logf(1.0f + expf(x)));
        }
    }
    if (gate != 3) {
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int e = lane + k * kWarp;
            pick[k] = e < n_expert ? p[k] + (bias ? bias[e] : 0.0f) : -INFINITY;
        }
    }
    float sum = 0.0f, mine = 0.0f;
    int my_id = 0;
    for (int j = 0; j < n_used; ++j) {
        float best = -INFINITY;
        int at = n_expert;
#pragma unroll
        for (int k = 0; k < PER; ++k)
            if (pick[k] > best) best = pick[k], at = lane + k * kWarp;
#pragma unroll
        for (int o = kWarp / 2; o > 0; o >>= 1) {
            const float b = __shfl_xor_sync(0xffffffff, best, o, kWarp);
            const int a = __shfl_xor_sync(0xffffffff, at, o, kWarp);
            if (b > best || (b == best && a < at)) best = b, at = a;
        }
        float pw = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k)
            if (lane + k * kWarp == at) pw = p[k], pick[k] = -INFINITY;
        pw = __shfl_sync(0xffffffff, pw, at % kWarp, kWarp);
        sum += pw;
        if (lane == j) mine = pw, my_id = at;
    }
    if (lane >= n_used) return;
    float v = mine;
    if (norm) v /= fmaxf(sum, 6.103515625e-5f);
    if (escale && my_id < n_expert) v *= escale[my_id];   // (the test's only change: no read past escale)
    if (w_scale != 0.0f) v *= w_scale;
    ids[size_t(row) * n_used + lane] = my_id;
    w[size_t(row) * n_used + lane] = v;
}

void route_unguarded(const float* d_lg, int n_expert, int n_used, int rows, int gate, float in_scale,
                     const float* d_bias, const float* d_escale, bool norm, float w_scale, int32_t* d_ids, float* d_w) {
    const int blocks = (rows * kWarp + 255) / 256;
    if (n_expert <= 2 * kWarp)
        route_kernel_unguarded<2><<<blocks, 256>>>(d_lg, n_expert, n_used, rows, gate, in_scale, d_bias, d_escale,
                                                   norm, w_scale, d_ids, d_w);
    else if (n_expert <= 4 * kWarp)
        route_kernel_unguarded<4><<<blocks, 256>>>(d_lg, n_expert, n_used, rows, gate, in_scale, d_bias, d_escale,
                                                   norm, w_scale, d_ids, d_w);
    else if (n_expert <= 8 * kWarp)
        route_kernel_unguarded<8><<<blocks, 256>>>(d_lg, n_expert, n_used, rows, gate, in_scale, d_bias, d_escale,
                                                   norm, w_scale, d_ids, d_w);
    else
        route_kernel_unguarded<16><<<blocks, 256>>>(d_lg, n_expert, n_used, rows, gate, in_scale, d_bias, d_escale,
                                                    norm, w_scale, d_ids, d_w);
}

// route_rows() and the unguarded kernel on the same rows
struct Routed {
    std::vector<int32_t> ids, ref_ids;
    std::vector<float> w, ref_w;
};
Routed route_both(const std::vector<float>& lg, int rows, int n_expert, int n_used, int gate, float in_scale,
                  const std::vector<float>* bias, const std::vector<float>* escale, bool norm, float w_scale) {
    float *d_lg, *d_bias = nullptr, *d_escale = nullptr, *d_w, *d_rw;
    int32_t *d_ids, *d_rids;
    cudaMalloc(&d_lg, lg.size() * sizeof(float));
    cudaMemcpy(d_lg, lg.data(), lg.size() * sizeof(float), cudaMemcpyHostToDevice);
    if (bias) {
        cudaMalloc(&d_bias, n_expert * sizeof(float));
        cudaMemcpy(d_bias, bias->data(), n_expert * sizeof(float), cudaMemcpyHostToDevice);
    }
    if (escale) {
        cudaMalloc(&d_escale, n_expert * sizeof(float));
        cudaMemcpy(d_escale, escale->data(), n_expert * sizeof(float), cudaMemcpyHostToDevice);
    }
    const size_t out = (size_t) rows * n_used;
    cudaMalloc(&d_w, out * sizeof(float));
    cudaMalloc(&d_rw, out * sizeof(float));
    cudaMalloc(&d_ids, out * sizeof(int32_t));
    cudaMalloc(&d_rids, out * sizeof(int32_t));
    route_rows(d_lg, n_expert, n_used, rows, gate, in_scale, d_bias, d_escale, norm, w_scale, d_ids, d_w, nullptr);
    route_unguarded(d_lg, n_expert, n_used, rows, gate, in_scale, d_bias, d_escale, norm, w_scale, d_rids, d_rw);
    Routed r;
    r.ids.resize(out), r.ref_ids.resize(out), r.w.resize(out), r.ref_w.resize(out);
    cudaMemcpy(r.ids.data(), d_ids, out * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(r.ref_ids.data(), d_rids, out * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(r.w.data(), d_w, out * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(r.ref_w.data(), d_rw, out * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_lg), cudaFree(d_bias), cudaFree(d_escale), cudaFree(d_w), cudaFree(d_rw), cudaFree(d_ids),
        cudaFree(d_rids);
    return r;
}

// Finite logits: the guarded kernel's ids and weights are the unguarded one's, bit for bit.  Random scores, ties,
// wide ones (softmax terms that underflow to 0, sigmoids that saturate), a row all tied.
int check_exact(int gate, int n_expert, int n_used, float in_scale, bool with_bias, bool with_escale, bool norm,
                float w_scale, std::mt19937& rng) {
    const int rows = 8192;
    std::normal_distribution<float> nd(0.f, 2.f);
    std::uniform_real_distribution<float> wide(-90.f, 90.f);
    std::vector<float> lg((size_t) rows * n_expert), bias(n_expert), escale(n_expert);
    for (int t = 0; t < rows; ++t)
        for (int e = 0; e < n_expert; ++e) lg[(size_t) t * n_expert + e] = t % 3 == 2 ? wide(rng) : nd(rng);
    for (int t = 0; t < rows; t += 7) lg[(size_t) t * n_expert + 5] = lg[(size_t) t * n_expert + 9] = 9.f;
    for (int t = 1; t < rows; t += 11)
        for (int e = 0; e < n_expert; ++e) lg[(size_t) t * n_expert + e] = 0.25f;
    for (float& b : bias) b = 0.05f * nd(rng);
    for (float& s : escale) s = 0.5f + std::abs(nd(rng)) * 0.1f;
    const Routed r = route_both(lg, rows, n_expert, n_used, gate, in_scale, with_bias ? &bias : nullptr,
                                with_escale ? &escale : nullptr, norm, w_scale);
    long diff = 0;
    for (size_t i = 0; i < r.ids.size(); ++i)
        diff += r.ids[i] != r.ref_ids[i] || std::memcmp(&r.w[i], &r.ref_w[i], sizeof(float)) != 0;
    std::printf("gate %d, %d experts, %d used, finite logits: %ld of %zu picks differ from the unguarded kernel in "
                "any bit: %s\n", gate, n_expert, n_used, diff, r.ids.size(), diff ? "FAIL" : "ok");
    return diff ? 1 : 0;
}

// Non-finite logits: every id inside the layer, no expert twice in a token, every weight finite, and the finite
// row's order kept.  The unguarded kernel's ids past the layer are counted: what the guard is for.
int check_degenerate(int gate, int n_expert, int n_used, bool with_bias) {
    const float qnan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    const int rows = 6;
    std::vector<float> lg((size_t) rows * n_expert, 0.f), bias(n_expert, 0.01f);
    for (int e = 0; e < n_expert; ++e) {
        lg[(size_t) 0 * n_expert + e] = qnan;                                                  // all NaN
        lg[(size_t) 1 * n_expert + e] = -inf;                                                  // all -inf
        lg[(size_t) 2 * n_expert + e] = e == 7 ? 2.f : e == 42 ? 5.f : e == 2 ? 3.f : qnan;   // three finite
        lg[(size_t) 3 * n_expert + e] = e == 13 ? inf : 0.01f * (float) e;                    // one +inf
        lg[(size_t) 4 * n_expert + e] = 0.05f * (float) e;                                     // finite, rising
        lg[(size_t) 5 * n_expert + e] = e % 2 ? -inf : qnan;                                   // NaN and -inf
    }
    const Routed r = route_both(lg, rows, n_expert, n_used, gate, 1.f, with_bias ? &bias : nullptr, nullptr, true, 0.f);
    int bad = 0, past = 0;
    for (int t = 0; t < rows; ++t) {
        std::vector<char> seen(n_expert, 0);
        for (int k = 0; k < n_used; ++k) {
            const size_t i = (size_t) t * n_used + k;
            past += r.ref_ids[i] < 0 || r.ref_ids[i] >= n_expert;
            const int id = r.ids[i];
            if (id < 0 || id >= n_expert || seen[(size_t) id] || !std::isfinite(r.w[i])) {
                ++bad;
                continue;
            }
            seen[(size_t) id] = 1;
            if (t == 4 && id != n_expert - 1 - k) ++bad;
        }
    }
    std::printf("gate %d, %d experts, %d used, NaN/inf rows: %d bad picks (unguarded kernel: %d ids past the layer): "
                "%s\n", gate, n_expert, n_used, bad, past, bad ? "FAIL" : "ok");
    return bad ? 1 : 0;
}

}  // namespace

int main() {
    std::mt19937 rng(1234);
    int bad = 0;
    bad += check(0, 256, 8, 1.f, false, false, true, 0.f, rng);                     // Qwen3.6
    bad += check(0, 128, 8, 1.f / std::sqrt(2816.f), false, true, true, 0.f, rng);  // Gemma 4
    bad += check(1, 256, 8, 1.f, true, false, true, 2.5f, rng);                    // GLM 5.3 Flash
    bad += check(2, 256, 6, 1.f, true, false, true, 1.5f, rng);                    // DeepSeek V4
    bad += check(1, 64, 4, 1.f, true, false, true, 0.f, rng);                      // LFM2.5-24B-A2B
    bad += check(3, 384, 6, 1.f, true, false, false, 0.f, rng);                    // Kolibri 1
    bad += check_exact(0, 256, 8, 1.f, false, false, true, 0.f, rng);                // Qwen3.6 / Qwen4
    bad += check_exact(0, 128, 8, 1.f / std::sqrt(2816.f), false, true, true, 0.f, rng);
    bad += check_exact(1, 256, 8, 1.f, true, false, true, 2.5f, rng);
    bad += check_exact(2, 256, 6, 1.f, true, false, true, 1.5f, rng);
    bad += check_exact(1, 64, 4, 1.f, true, false, true, 0.f, rng);
    bad += check_exact(3, 384, 6, 1.f, true, false, false, 0.f, rng);
    bad += check_exact(0, 512, 10, 1.f, false, false, true, 0.f, rng);
    for (int gate : {0, 1, 2, 3}) {
        bad += check_degenerate(gate, 256, 8, gate != 0);
        bad += check_degenerate(gate, 64, 4, false);
    }
    if (cudaGetLastError() != cudaSuccess) {
        std::printf("CUDA error\n");
        return 2;
    }
    return bad ? 1 : 0;
}
