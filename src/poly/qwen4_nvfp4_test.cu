// src/poly/qwen4_nvfp4_test.cu - --kv nvfp4 (qwen4_kv_nvfp4.hpp, kernels_qwen4.cu): the codec exhaustively, the
// card's store against the host's reference bit for bit, and every NVFP4 reader against the fp16 reader of the same
// values (which an NVFP4 read must equal bit for bit: every E2M1 * E4M3 product is an fp16) and an fp64 reference.
//
// usage: poly_qwen4_nvfp4_test   (exit 0: all pass; 77: no card)
#include "kernels_qwen4.hpp"
#include "qwen4_kv_nvfp4.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace strata::poly;

constexpr int kDim = 256, kKv = 2, kHeads = 16, kPool = 4;
constexpr size_t kHead4 = 144, kRow4 = kKv * kHead4, kRowN = (size_t) kKv * kDim;

int failures = 0;
std::mt19937 rng(20261207);

void check(bool ok, const char* what) {
    std::printf("%-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

template <class T>
T* dev(const std::vector<T>& v) {
    T* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(1, v.size()) * sizeof(T));
    cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> v(n);
    cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return v;
}
float fbits(uint32_t b) {
    float x;
    std::memcpy(&x, &b, 4);
    return x;
}
uint32_t bitsf(float x) {
    uint32_t b;
    std::memcpy(&b, &x, 4);
    return b;
}

// ---- upstream PolyStrata 25c777690's rule, to count where vLLM's differs

uint8_t legacy_e2m1(float x) {
    const uint8_t sign = x < 0.0f ? 8u : 0u;
    const float a = x < 0.0f ? -x : x;
    uint8_t mag;
    if (!(a > 0.25f)) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a <= 2.50f) mag = 4u;
    else if (a < 3.50f) mag = 5u;
    else if (a <= 5.00f) mag = 6u;
    else mag = 7u;
    return (uint8_t) (sign | mag);
}
void legacy_quantize_head(const float* x, uint8_t* out) {
    for (int g = 0; g < kDim / 16; ++g) {
        const float* xg = x + g * 16;
        float amax = 0.0f;
        for (int i = 0; i < 16; ++i) amax = std::fmax(amax, std::fabs(xg[i]));
        const uint8_t sc = (uint8_t) kv_nvfp4_f32_to_ue4m3(amax * (1.0f / 6.0f));   // no floor
        out[128 + g] = sc;
        const float sf = sc ? kv_nvfp4_ue4m3_to_f32(sc) : 0.0f;
        const float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
        for (int i = 0; i < 16; i += 2)
            out[g * 8 + i / 2] = (uint8_t) (legacy_e2m1(xg[i] * inv) | (legacy_e2m1(xg[i + 1] * inv) << 4));
    }
}

// ---- 1. the codec on the host

// RNE of a / s on the grid {0,.5,1,1.5,2,3,4,6}, ties to the even code, saturating; in double
uint32_t ref_code(double a, double s) {
    static const double grid[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    const double q = a / s;
    if (q > 5.0) return 7;   // saturates (6 and beyond, inf)
    int best = 0;
    for (int c = 1; c < 8; ++c) {
        const double d = std::fabs(q - grid[c]), e = std::fabs(q - grid[best]);
        if (d < e || (d == e && (c & 1) == 0)) best = c;
    }
    return (uint32_t) best;
}

void test_codec_host() {
    // E2M1: every nibble
    static const float grid[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    bool ok = true;
    for (uint32_t n = 0; n < 16; ++n) {
        const float want = (n & 8) ? -grid[n & 7] : grid[n & 7];
        const float got = kv_nvfp4_e2m1_to_f32(n);
        ok &= got == want && std::signbit(got) == ((n & 8) != 0);
    }
    check(ok, "e2m1: the 16 codes' values");
    // E4M3: every byte against cuda_fp8's (host) conversion
    ok = true;
    for (uint32_t c = 0; c < 256; ++c) {
        const __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) c, __NV_E4M3);
        const float want = __half2float(__half(h));
        const float got = kv_nvfp4_ue4m3_to_f32(c);
        ok &= (std::isnan(want) && std::isnan(got)) || bitsf(want) == bitsf(got);
    }
    check(ok, "e4m3: the 256 bytes' values = cuda_fp8's");
    // every E2M1 * E4M3 product (scale 0x01..0x7E) is an fp16, and its float is that half's
    ok = true;
    int pairs = 0;
    for (uint32_t n = 0; n < 16; ++n)
        for (uint32_t c = 1; c < 0x7F; ++c) {
            const float p = kv_nvfp4_e2m1_to_f32(n) * kv_nvfp4_ue4m3_to_f32(c);
            ok &= bitsf(__half2float(__float2half(p))) == bitsf(p);
            ++pairs;
        }
    std::printf("  (%d products)\n", pairs);
    check(ok, "every E2M1 * E4M3 product exact in fp16");
    // the code of |x| against each of the 126 scales: right at, above and below every boundary, which (the code is
    // a monotonic step function of |x|) covers every |x| for that scale
    static const float bounds[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
    ok = true;
    size_t tried = 0;
    for (uint32_t c = 1; c < 0x7F; ++c) {
        const float s = kv_nvfp4_ue4m3_to_f32(c);
        std::vector<float> as = {0.0f, 6 * s, 7 * s, 1e30f, INFINITY};
        for (float b : bounds) {
            const float at = b * s;
            as.push_back(at);
            as.push_back(std::nextafter(at, 0.0f));
            as.push_back(std::nextafter(at, INFINITY));
        }
        for (float a : as) {
            ok &= kv_nvfp4_mag_code(a, s) == ref_code(a, s);
            ok &= kv_nvfp4_code(-a, s) == (ref_code(a, s) | 8u);
            tried += 2;
        }
    }
    ok &= kv_nvfp4_mag_code(NAN, 1.0f) == 0;
    std::printf("  (%zu values)\n", tried);
    check(ok, "codes: RNE on the grid at every boundary of every scale");
    // scales: every amax from 0 to 2^-9 * 6 * 4 and its neighbors, the floor
    ok = kv_nvfp4_scale_byte(0.0f) == 0x01 && kv_nvfp4_scale_byte(1e-30f) == 0x01 && kv_nvfp4_scale_byte(INFINITY) == 0x7F &&
         kv_nvfp4_scale_byte(1e30f) == 0x7E && kv_nvfp4_code_scale(INFINITY) == 448.0f &&
         kv_nvfp4_scale_byte(6.0f) == 0x38 && kv_nvfp4_scale_byte(6 * 448.0f) == 0x7E;
    check(ok, "scales: the 2^-9 floor, 448 ceiling, NaN/inf byte, 6 -> 1.0");
}

// ---- 2. the codec on the card: every float against the card's own conversion

__global__ void e4m3_sweep_kernel(uint32_t lo, uint32_t hi, unsigned long long* bad, uint32_t* first) {
    for (uint64_t b = lo + (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; b < hi;
         b += (uint64_t) gridDim.x * blockDim.x) {
        const float x = __uint_as_float((uint32_t) b);
        const uint32_t got = kv_nvfp4_f32_to_ue4m3(x);
        const uint32_t want = (uint32_t) __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
        // the scale byte of a block whose largest magnitude is x, against the card's cvt of vLLM's clamp
        const uint32_t sg = kv_nvfp4_scale_byte(x);
        const float cl = fminf(fmaxf(x * (1.0f / 6.0f), 0.001953125f), 448.0f);
        const uint32_t sw = isinf(x) ? 0x7Fu : (uint32_t) __nv_cvt_float_to_fp8(cl, __NV_SATFINITE, __NV_E4M3);
        if ((x <= 448.0f && got != want) || sg != sw) {
            if (atomicAdd(bad, 1ull) == 0) *first = (uint32_t) b;
        }
    }
}

void test_codec_card() {
    unsigned long long* bad = nullptr;
    uint32_t* first = nullptr;
    cudaMalloc(&bad, 8);
    cudaMalloc(&first, 4);
    cudaMemset(bad, 0, 8);
    e4m3_sweep_kernel<<<4096, 256>>>(0u, 0x7F800001u, bad, first);   // +0 .. +inf, every float
    cudaDeviceSynchronize();
    const auto b = host(bad, 1)[0];
    const auto f = host(first, 1)[0];
    if (b) std::printf("  %llu differ, first %08x (%g)\n", b, f, fbits(f));
    check(cudaGetLastError() == cudaSuccess && b == 0,
          "e4m3 and scale bytes: every float 0..inf = cvt.rn.satfinite (card)");
    cudaFree(bad);
    cudaFree(first);
}

// ---- K/V-like data: rows of kv heads, with outlier dimensions, tiny, zero and tie-laden blocks

std::vector<float> kv_rows(int rows, float scale, bool large = true) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> dimw(kKv * kDim);
    for (float& w : dimw) w = std::exp(0.8f * nd(rng)) * scale;   // per-dimension spread, as after k_norm
    std::vector<float> v((size_t) rows * kRowN);
    for (int r = 0; r < rows; ++r)
        for (size_t i = 0; i < kRowN; ++i) v[(size_t) r * kRowN + i] = nd(rng) * dimw[i];
    for (int r = 0; r < rows; r += 7) {   // special blocks
        float* g = v.data() + (size_t) r * kRowN + 16 * (r % 32);
        switch (r % 4) {
        case 0: for (int i = 0; i < 16; ++i) g[i] = 0.0f; g[3] = -0.0f; break;      // zero (and -0)
        case 1: for (int i = 0; i < 16; ++i) g[i] = 1e-5f * nd(rng); break;         // under the floor
        case 2: {                                                                   // ties: s = 0.75 exactly
            static const float m[8] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f, 6.0f};
            for (int i = 0; i < 16; ++i) g[i] = (i & 1 ? -0.75f : 0.75f) * m[i % 8];
            break;
        }
        default: for (int i = 0; i < 16; ++i) g[i] *= large ? 300.0f : 3.0f;        // large
        }
    }
    return v;
}

std::vector<uint8_t> quantize_host(const std::vector<float>& x, int rows) {
    std::vector<uint8_t> q((size_t) rows * kRow4);
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < kKv; ++h)
            kv_nvfp4_quantize_head_host(x.data() + (size_t) r * kRowN + (size_t) h * kDim, kDim,
                                        q.data() + (size_t) r * kRow4 + (size_t) h * kHead4);
    return q;
}
std::vector<float> dequantize_host(const std::vector<uint8_t>& q, int rows) {
    std::vector<float> x((size_t) rows * kRowN);
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < kKv; ++h)
            kv_nvfp4_dequantize_head_host(q.data() + (size_t) r * kRow4 + (size_t) h * kHead4, kDim,
                                          x.data() + (size_t) r * kRowN + (size_t) h * kDim);
    return x;
}
std::vector<uint16_t> to_f16(const std::vector<float>& v) {
    std::vector<uint16_t> h(v.size());
    for (size_t i = 0; i < v.size(); ++i) h[i] = __half_as_ushort(__float2half(v[i]));
    return h;
}

// ---- 3. the store

void test_store() {
    const int rows = 300;
    const auto x = kv_rows(rows, 1.0f);
    const auto want = quantize_host(x, rows);
    float* dx = dev(x);
    uint8_t* dq = nullptr;
    const int cache_rows = 512;
    cudaMalloc(&dq, cache_rows * kRow4);
    // plain, from row 37
    cudaMemset(dq, 0xAB, cache_rows * kRow4);
    q4_store_fp4(dx, dq, kDim, kKv, 37, nullptr, rows, 0, nullptr);
    auto got = host(dq, cache_rows * kRow4);
    check(cudaDeviceSynchronize() == cudaSuccess && std::memcmp(got.data() + 37 * kRow4, want.data(), want.size()) == 0 &&
              got[36 * kRow4] == 0xAB && got[(37 + rows) * kRow4] == 0xAB,
          "store: 300 rows from row 37 = host reference, bit for bit");
    // the position on the card, and a ring of 512 rows (wraps after 112)
    long long* at = dev(std::vector<long long>{400, 0});
    cudaMemset(dq, 0, cache_rows * kRow4);
    q4_store_fp4(dx, dq, kDim, kKv, 0, at, rows, cache_rows, nullptr);
    got = host(dq, cache_rows * kRow4);
    bool ok = true;
    for (int t = 0; t < rows; ++t)
        ok &= std::memcmp(got.data() + (size_t) ((400 + t) % cache_rows) * kRow4, want.data() + (size_t) t * kRow4,
                          kRow4) == 0;
    check(cudaDeviceSynchronize() == cudaSuccess && ok, "store: position on the card, ring of 512 (wrapping)");
    // NaN and infinity poison their block only: scale byte 0x7F, codes against 448
    std::vector<float> y(x.begin(), x.begin() + kRowN);
    y[5] = NAN;
    y[16 * 3 + 2] = -INFINITY;
    float* dy = dev(y);
    q4_store_fp4(dy, dq, kDim, kKv, 0, nullptr, 1, 0, nullptr);
    got = host(dq, kRow4);
    const auto w1 = quantize_host(y, 1);
    check(std::memcmp(got.data(), w1.data(), kRow4) == 0 && got[128] == 0x7F && got[131] == 0x7F && got[129] != 0x7F,
          "store: NaN / inf blocks as vLLM's (0x7F), the others untouched");
    // how often upstream's rule (no floor, x * 1/s) writes other bytes than vLLM's on these rows
    size_t codes_diff = 0, ties_diff = 0, scales_diff = 0, codes = 0, scales = 0;
    std::vector<uint8_t> leg(kHead4);
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < kKv; ++h) {
            legacy_quantize_head(x.data() + (size_t) r * kRowN + (size_t) h * kDim, leg.data());
            const uint8_t* v = want.data() + (size_t) r * kRow4 + (size_t) h * kHead4;
            for (int i = 0; i < 128; ++i) {
                const int d = (((leg[i] ^ v[i]) & 0x0F) != 0) + (((leg[i] ^ v[i]) & 0xF0) != 0);
                codes_diff += d;
                if (leg[128 + i / 8] == v[128 + i / 8]) ties_diff += d;   // same scale: the rounding rule alone
                codes += 2;
            }
            for (int i = 128; i < 144; ++i) scales_diff += leg[i] != v[i], ++scales;
        }
    std::printf("  upstream's rule vs vLLM's on these rows: %zu of %zu codes (%zu under the same scale), %zu of %zu "
                "scales (the floor) differ\n", codes_diff, codes, ties_diff, scales_diff, scales);
    // and on plain Gaussian rows (no crafted blocks): the rounding rule alone
    {
        std::normal_distribution<float> nd(0.f, 1.f);
        size_t diff = 0, all = 0;
        std::vector<float> g(kDim);
        std::vector<uint8_t> a(kHead4), b(kHead4);
        for (int r = 0; r < 20000; ++r) {
            for (float& z : g) z = nd(rng);
            legacy_quantize_head(g.data(), a.data());
            kv_nvfp4_quantize_head_host(g.data(), kDim, b.data());
            for (int i = 0; i < 128; ++i) diff += (((a[i] ^ b[i]) & 0x0F) != 0) + (((a[i] ^ b[i]) & 0xF0) != 0);
            all += kDim;
        }
        std::printf("  Gaussian heads: %zu of %zu codes differ (%.2g)\n", diff, all, (double) diff / all);
    }
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(dq);
    cudaFree(at);
}

// ---- 4. the readers

// fp64 attention of one token over `list` (rows of the dequantized caches): out[h][d]
void ref_attend(const float* q, const std::vector<float>& K, const std::vector<float>& V, const std::vector<int>& list,
                float scale, std::vector<double>& out) {
    out.assign((size_t) kHeads * kDim, 0.0);
    const int group = kHeads / kKv;
    for (int h = 0; h < kHeads; ++h) {
        const int kvh = h / group;
        std::vector<double> s(list.size());
        double mx = -1e300;
        for (size_t j = 0; j < list.size(); ++j) {
            double d = 0;
            const float* k = K.data() + (size_t) list[j] * kRowN + (size_t) kvh * kDim;
            for (int i = 0; i < kDim; ++i) d += (double) q[h * kDim + i] * k[i];
            s[j] = d * scale;
            mx = std::max(mx, s[j]);
        }
        double l = 0;
        for (double& e : s) l += (e = std::exp(e - mx));
        for (size_t j = 0; j < list.size(); ++j) {
            const float* v = V.data() + (size_t) list[j] * kRowN + (size_t) kvh * kDim;
            for (int i = 0; i < kDim; ++i) out[(size_t) h * kDim + i] += s[j] / l * v[i];
        }
    }
}

// the largest error of a head's output, as a share of that head's largest output value
double worst_rel(const std::vector<float>& got, const std::vector<std::vector<double>>& want) {
    double w = 0;
    for (size_t t = 0; t < want.size(); ++t)
        for (int h = 0; h < kHeads; ++h) {
            double big = 1e-30, err = 0;
            for (int i = 0; i < kDim; ++i) {
                const size_t k = (size_t) h * kDim + i;
                big = std::max(big, std::fabs(want[t][k]));
                err = std::max(err, std::fabs(got[t * want[t].size() + k] - want[t][k]));
            }
            w = std::max(w, err / big);
        }
    return w;
}

struct Caches {
    int rows = 0;
    std::vector<float> Kf, Vf;           // dequantized
    uint8_t *k4 = nullptr, *v4 = nullptr;   // NVFP4 on the card
    uint16_t *kh = nullptr, *vh = nullptr;  // the same values as fp16 on the card
};

Caches make_caches(int rows) {
    Caches c;
    c.rows = rows;
    const auto k = kv_rows(rows, 1.0f, false), v = kv_rows(rows, 0.5f, false);   // scores of a few units
    const auto kq = quantize_host(k, rows), vq = quantize_host(v, rows);
    c.Kf = dequantize_host(kq, rows);
    c.Vf = dequantize_host(vq, rows);
    c.k4 = dev(kq);
    c.v4 = dev(vq);
    c.kh = dev(to_f16(c.Kf));
    c.vh = dev(to_f16(c.Vf));
    return c;
}

// token t's picks: n_top distinct complete blocks (random order), then its incomplete block's rows
std::vector<int32_t> random_sel(int64_t pos, int n, int n_top, int stride) {
    std::vector<int32_t> sel((size_t) n * stride, 0);
    for (int t = 0; t < n; ++t) {
        const int64_t p = pos + t, whole = (p + 1) / kPool;
        std::vector<int> blocks((size_t) whole);
        for (int b = 0; b < whole; ++b) blocks[(size_t) b] = b;
        std::shuffle(blocks.begin(), blocks.end(), rng);
        for (int i = 0; i < n_top; ++i)
            for (int j = 0; j < kPool; ++j) sel[(size_t) t * stride + i * kPool + j] = blocks[(size_t) i] * kPool + j;
        for (int j = 0; j < (int) ((p + 1) % kPool); ++j) sel[(size_t) t * stride + n_top * kPool + j] = (int32_t) (whole * kPool + j);
    }
    return sel;
}
std::vector<int> list_of(const std::vector<int32_t>& sel, int t, int stride, int n_top, int64_t p) {
    const int n = n_top * kPool + (int) ((p + 1) % kPool);
    return std::vector<int>(sel.begin() + (size_t) t * stride, sel.begin() + (size_t) t * stride + n);
}

void test_sparse(const Caches& c) {
    const float scale = 1.0f / 16.0f;
    const int n_top = 24, stride = n_top * kPool + kPool;
    float* part = nullptr;
    cudaMalloc(&part, q4_sel_part_floats(8, kHeads, 16, kDim) * sizeof(float));
    bool same = true, close = true;
    for (int n : {1, 3, 8})
        for (int splits : {1, 16}) {
            const int64_t pos = c.rows - n - 5;
            std::normal_distribution<float> nd(0.f, 1.f);
            std::vector<float> q((size_t) n * kHeads * kDim);
            for (float& x : q) x = nd(rng);
            const auto sel = random_sel(pos, n, n_top, stride);
            float* dq = dev(q);
            int32_t* ds = dev(sel);
            float *o4 = nullptr, *oh = nullptr;
            cudaMalloc(&o4, q.size() * 4);
            cudaMalloc(&oh, q.size() * 4);
            long long* at = dev(std::vector<long long>{pos, 0});
            q4_sel_attend(dq, nullptr, nullptr, Kvq8{}, Kvq8{}, ds, stride, n_top, kPool, 0, n, part, splits, o4, kDim,
                          kHeads, kKv, scale, nullptr, at, c.k4, c.v4);
            q4_sel_attend(dq, c.kh, c.vh, Kvq8{}, Kvq8{}, ds, stride, n_top, kPool, pos, n, part, splits, oh, kDim,
                          kHeads, kKv, scale, nullptr);
            const auto g4 = host(o4, q.size()), gh = host(oh, q.size());
            same &= std::memcmp(g4.data(), gh.data(), q.size() * 4) == 0;
            std::vector<std::vector<double>> want((size_t) n);
            for (int t = 0; t < n; ++t)
                ref_attend(q.data() + (size_t) t * kHeads * kDim, c.Kf, c.Vf, list_of(sel, t, stride, n_top, pos + t),
                           scale, want[(size_t) t]);
            const double w = worst_rel(g4, want);
            close &= w < 1e-5;
            std::printf("  sparse n=%d splits=%2d: worst vs fp64 %.2g\n", n, splits, w);
            cudaFree(dq);
            cudaFree(ds);
            cudaFree(o4);
            cudaFree(oh);
            cudaFree(at);
        }
    check(cudaDeviceSynchronize() == cudaSuccess && same, "q4_sel_attend nvfp4 = fp16 of the same values, bit for bit");
    check(close, "q4_sel_attend nvfp4 within 1e-5 of fp64 (of a head's largest)");
    cudaFree(part);
}

// the dense form (sel null) against the sparse kernel's fp16 read with a list of every row, a token at a time
void test_dense(const Caches& c) {
    const float scale = 1.0f / 16.0f;
    float* part = nullptr;
    cudaMalloc(&part, q4_sel_part_floats(8, kHeads, 16, kDim) * sizeof(float));
    bool same = true, close = true;
    for (int64_t pos : {0LL, 5LL, 200LL, (long long) c.rows - 9})
        for (int splits : {1, 16}) {
            const int n = 8;
            std::normal_distribution<float> nd(0.f, 1.f);
            std::vector<float> q((size_t) n * kHeads * kDim);
            for (float& x : q) x = nd(rng);
            float* dq = dev(q);
            float* o4 = nullptr;
            cudaMalloc(&o4, q.size() * 4);
            q4_sel_attend(dq, nullptr, nullptr, Kvq8{}, Kvq8{}, nullptr, 0, 0, kPool, pos, n, part, splits, o4, kDim,
                          kHeads, kKv, scale, nullptr, nullptr, c.k4, c.v4);
            const auto g4 = host(o4, q.size());
            std::vector<std::vector<double>> want((size_t) n);
            for (int t = 0; t < n; ++t) {
                const int64_t p = pos + t;
                const int n_top = (int) ((p + 1) / kPool), stride = n_top * kPool + kPool;
                std::vector<int32_t> sel((size_t) stride);
                std::vector<int> list;
                for (int r = 0; r <= p; ++r) sel[(size_t) r] = r, list.push_back(r);
                int32_t* ds = dev(sel);
                float* oh = nullptr;
                cudaMalloc(&oh, (size_t) kHeads * kDim * 4);
                q4_sel_attend(dq + (size_t) t * kHeads * kDim, c.kh, c.vh, Kvq8{}, Kvq8{}, ds, stride, n_top, kPool, p,
                              1, part, splits, oh, kDim, kHeads, kKv, scale, nullptr);
                const auto gh = host(oh, (size_t) kHeads * kDim);
                same &= std::memcmp(gh.data(), g4.data() + (size_t) t * kHeads * kDim, gh.size() * 4) == 0;
                ref_attend(q.data() + (size_t) t * kHeads * kDim, c.Kf, c.Vf, list, scale, want[(size_t) t]);
                cudaFree(ds);
                cudaFree(oh);
            }
            const double w = worst_rel(g4, want);
            close &= w < 1e-5;
            std::printf("  dense pos=%lld splits=%2d: worst vs fp64 %.2g\n", (long long) pos, splits, w);
            cudaFree(dq);
            cudaFree(o4);
        }
    check(cudaDeviceSynchronize() == cudaSuccess && same,
          "dense nvfp4 = the fp16 read with a list of every row, bit for bit");
    check(close, "dense nvfp4 within 1e-5 of fp64 (of a head's largest)");
    cudaFree(part);
}

// the tensor-core tiles: sparse nvfp4 = sparse fp16 bit for bit; dense nvfp4 = fp16 tiles whose lists pick every
// block (padded with block 0 again) bit for bit; both near fp64 (queries and weights are halves there)
void test_tiles(const Caches& c) {
    const float scale = 1.0f / 16.0f;
    const int max_ctx = c.rows + 64;
    bool same = true, close = true;
    for (int pass = 0; pass < 2; ++pass) {
        const bool dense = pass == 1;
        const int n = dense ? 61 : 45;
        const int64_t pos = dense ? 300 : c.rows - n - 3;
        const int n_top = dense ? (int) ((pos + n) / kPool) : 24, stride = n_top * kPool + kPool;
        std::vector<int32_t> sel;
        if (dense) {   // every complete block (padded with block 0), then the incomplete one's rows
            sel.assign((size_t) n * stride, 0);
            for (int t = 0; t < n; ++t) {
                const int64_t p = pos + t, whole = (p + 1) / kPool;
                for (int i = 0; i < n_top; ++i)
                    for (int j = 0; j < kPool; ++j)
                        sel[(size_t) t * stride + i * kPool + j] = (i < whole ? i : 0) * kPool + j;
                for (int j = 0; j < (int) ((p + 1) % kPool); ++j)
                    sel[(size_t) t * stride + n_top * kPool + j] = (int32_t) (whole * kPool + j);
            }
        } else {
            sel = random_sel(pos, n, n_top, stride);
        }
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> q((size_t) n * kHeads * kDim);
        for (float& x : q) x = nd(rng);
        float* dq = dev(q);
        int32_t* ds = dev(sel);
        const size_t mbytes = q4_tile_mask_bytes(n, max_ctx, kPool);
        const int tiles = (n + q4_tile_tokens() - 1) / q4_tile_tokens();
        unsigned char* masks = nullptr;
        int32_t* list = nullptr;
        int* count = nullptr;
        cudaMalloc(&masks, mbytes);
        cudaMalloc(&list, (size_t) tiles * q4_tile_list_stride(std::max(n_top, 512)) * 4);
        cudaMalloc(&count, tiles * 4);
        float *o4 = nullptr, *oh = nullptr;
        cudaMalloc(&o4, q.size() * 4);
        cudaMalloc(&oh, q.size() * 4);
        bool ran = q4_sel_attend_tiles(dq, nullptr, nullptr, Kvq8{}, Kvq8{}, dense ? nullptr : ds, stride, n_top, kPool,
                                       pos, n, masks, mbytes, list, count, o4, kDim, kHeads, kKv, scale, nullptr,
                                       c.k4, c.v4);
        ran &= q4_sel_attend_tiles(dq, c.kh, c.vh, Kvq8{}, Kvq8{}, ds, stride, n_top, kPool, pos, n, masks, mbytes,
                                   list, count, oh, kDim, kHeads, kKv, scale, nullptr);
        const auto g4 = host(o4, q.size()), gh = host(oh, q.size());
        same &= ran && std::memcmp(g4.data(), gh.data(), q.size() * 4) == 0;
        std::vector<std::vector<double>> want((size_t) n);
        for (int t = 0; t < n; ++t) {
            std::vector<int> l;
            if (dense) for (int r = 0; r <= pos + t; ++r) l.push_back(r);
            else l = list_of(sel, t, stride, n_top, pos + t);
            ref_attend(q.data() + (size_t) t * kHeads * kDim, c.Kf, c.Vf, l, scale, want[(size_t) t]);
        }
        const double w = worst_rel(g4, want);
        close &= w < 1e-2;
        std::printf("  tiles %s n=%d: worst vs fp64 %.2g\n", dense ? "dense" : "sparse", n, w);
        for (void* p : {(void*) dq, (void*) ds, (void*) masks, (void*) list, (void*) count, (void*) o4, (void*) oh}) cudaFree(p);
    }
    check(cudaDeviceSynchronize() == cudaSuccess && same, "tiles nvfp4 (sparse, dense) = fp16 tiles, bit for bit");
    check(close, "tiles nvfp4 within 1e-2 of fp64 (fp16 queries and weights)");
}

// --kv-host: picks through the VRAM block cache read what the rows themselves hold; the mirror copies rows
void test_host_cache(const Caches& c) {
    const float scale = 1.0f / 16.0f;
    const int n = 4, n_top = 24, stride = n_top * kPool + kPool;
    const int64_t pos = c.rows - n - 1;
    Q4HostCache hc;
    hc.tails = 8;
    hc.slots = 256;
    const size_t nb = (size_t) c.rows / kPool + 1, cells = (size_t) (hc.slots + hc.tails) * kPool;
    const auto ints = [&](size_t k, int v) {
        int32_t* p = nullptr;
        cudaMalloc(&p, k * 4);
        cudaMemset(p, v, k * 4);
        return p;
    };
    hc.slot_of = ints(nb, -1);
    hc.want = ints(nb, -1);
    hc.owner = ints((size_t) hc.slots, -1);
    hc.stamp = ints((size_t) hc.slots, 0);
    hc.misses = ints((size_t) hc.tails * n_top, 0);
    hc.ctr = (uint32_t*) ints(4, 0);
    cudaMalloc(&hc.kc, cells * kRow4);
    cudaMalloc(&hc.vc, cells * kRow4);
    float* part = nullptr;
    cudaMalloc(&part, q4_sel_part_floats(8, kHeads, 16, kDim) * sizeof(float));
    bool same = true;
    for (int call = 0; call < 3; ++call) {   // the second and third calls hit some blocks the first brought
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> q((size_t) n * kHeads * kDim);
        for (float& x : q) x = nd(rng);
        const auto sel = random_sel(pos, n, n_top, stride);
        float* dq = dev(q);
        int32_t* ds = dev(sel);
        int32_t* dr = dev(sel);
        float *o1 = nullptr, *o2 = nullptr;
        cudaMalloc(&o1, q.size() * 4);
        cudaMalloc(&o2, q.size() * 4);
        q4_sel_attend(dq, nullptr, nullptr, Kvq8{}, Kvq8{}, ds, stride, n_top, kPool, pos, n, part, 16, o1, kDim, kHeads,
                      kKv, scale, nullptr, nullptr, c.k4, c.v4);
        q4_hc_resolve(hc, dr, stride, n_top, kPool, pos, nullptr, n, Kvq8{(const int8_t*) c.k4, nullptr},
                      Kvq8{(const int8_t*) c.v4, nullptr}, (int) kRowN, nullptr, true);
        q4_sel_attend(dq, nullptr, nullptr, Kvq8{}, Kvq8{}, dr, stride, n_top, kPool, pos, n, part, 16, o2, kDim, kHeads,
                      kKv, scale, nullptr, nullptr, (const uint8_t*) hc.kc, (const uint8_t*) hc.vc);
        const auto g1 = host(o1, q.size()), g2 = host(o2, q.size());
        same &= std::memcmp(g1.data(), g2.data(), q.size() * 4) == 0;
        for (void* p : {(void*) dq, (void*) ds, (void*) dr, (void*) o1, (void*) o2}) cudaFree(p);
    }
    check(cudaDeviceSynchronize() == cudaSuccess && same, "--kv-host block cache (nvfp4 rows) = the rows, bit for bit");
    // the mirror: rows [pos, pos + n) below mrows
    uint8_t *mk = nullptr, *mv = nullptr;
    const int mrows = 100;
    cudaMalloc(&mk, mrows * kRow4);
    cudaMalloc(&mv, mrows * kRow4);
    cudaMemset(mk, 0, mrows * kRow4);
    cudaMemset(mv, 0, mrows * kRow4);
    q4_hc_mirror(Kvq8{(const int8_t*) c.k4, nullptr}, Kvq8{(const int8_t*) c.v4, nullptr}, (int8_t*) mk, nullptr,
                 (int8_t*) mv, nullptr, (int) kRowN, 90, nullptr, 20, mrows, nullptr, true);
    const auto gk = host(mk, mrows * kRow4), gv = host(mv, mrows * kRow4);
    const auto ck = host(c.k4, mrows * kRow4), cv = host(c.v4, mrows * kRow4);
    const bool mok = std::memcmp(gk.data() + 90 * kRow4, ck.data() + 90 * kRow4, 10 * kRow4) == 0 &&
                     std::memcmp(gv.data() + 90 * kRow4, cv.data() + 90 * kRow4, 10 * kRow4) == 0 && gk[89 * kRow4] == 0;
    check(cudaDeviceSynchronize() == cudaSuccess && mok, "--kv-host mirror copies nvfp4 rows [90, 100)");
    for (void* p : {(void*) hc.slot_of, (void*) hc.want, (void*) hc.owner, (void*) hc.stamp, (void*) hc.misses,
                    (void*) hc.ctr, (void*) hc.kc, (void*) hc.vc, (void*) part, (void*) mk, (void*) mv})
        cudaFree(p);
}

// --bench: the readers' times for each format, the shapes of a decode token (2048 picked rows, 16 splits), of a
// window of 8 and of a prompt batch (tiles: 1024 tokens, 512 blocks each), and the store's
void bench() {
    const int rows = 32768;
    const auto k = kv_rows(rows, 1.0f, false), v = kv_rows(rows, 0.5f, false);
    const auto kq = quantize_host(k, rows), vq = quantize_host(v, rows);
    const auto kf = dequantize_host(kq, rows), vf = dequantize_host(vq, rows);
    // q8_0 of the same values (ggml's rule), codes and scales apart
    const auto q8 = [&](const std::vector<float>& x, std::vector<int8_t>& c, std::vector<uint16_t>& sc) {
        c.resize(x.size());
        sc.resize(x.size() / 32);
        for (size_t b = 0; b < sc.size(); ++b) {
            float amax = 0;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b * 32 + j]));
            const float d = amax / 127.f, id = d ? 1.f / d : 0.f;
            sc[b] = __half_as_ushort(__float2half(d));
            for (int j = 0; j < 32; ++j) c[b * 32 + j] = (int8_t) std::lround(x[b * 32 + j] * id);
        }
    };
    std::vector<int8_t> kc, vc;
    std::vector<uint16_t> ks, vs;
    q8(kf, kc, ks);
    q8(vf, vc, vs);
    uint8_t *k4 = dev(kq), *v4 = dev(vq);
    uint16_t *kh = dev(to_f16(kf)), *vh = dev(to_f16(vf));
    int8_t *kcd = dev(kc), *vcd = dev(vc);
    uint16_t *ksd = dev(ks), *vsd = dev(vs);
    const Kvq8 K8{kcd, ksd}, V8{vcd, vsd};
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    const auto timed = [&](auto f) {
        for (int i = 0; i < 3; ++i) f();
        cudaEventRecord(e0);
        const int reps = 50;
        for (int i = 0; i < reps; ++i) f();
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        return 1000.0 * ms / reps;
    };
    const float scale = 1.0f / 16.0f;
    const int n_top = 512, stride = n_top * kPool + kPool;
    float* part = nullptr;
    cudaMalloc(&part, q4_sel_part_floats(8, kHeads, 16, kDim) * sizeof(float));
    for (int n : {1, 8}) {
        const int64_t pos = rows - n - 1;
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> q((size_t) n * kHeads * kDim);
        for (float& x : q) x = nd(rng);
        float* dq = dev(q);
        int32_t* ds = dev(random_sel(pos, n, n_top, stride));
        float* o = nullptr;
        cudaMalloc(&o, q.size() * 4);
        const double tf = timed([&] { q4_sel_attend(dq, kh, vh, Kvq8{}, Kvq8{}, ds, stride, n_top, kPool, pos, n, part, 16, o, kDim, kHeads, kKv, scale, nullptr); });
        const double t8 = timed([&] { q4_sel_attend(dq, nullptr, nullptr, K8, V8, ds, stride, n_top, kPool, pos, n, part, 16, o, kDim, kHeads, kKv, scale, nullptr); });
        const double t4 = timed([&] { q4_sel_attend(dq, nullptr, nullptr, Kvq8{}, Kvq8{}, ds, stride, n_top, kPool, pos, n, part, 16, o, kDim, kHeads, kKv, scale, nullptr, nullptr, k4, v4); });
        std::printf("bench sel_attend %d token(s), 2048 rows, 16 splits: fp16 %.1f us, q8_0 %.1f us, nvfp4 %.1f us\n", n, tf, t8, t4);
        if (n == 1) {
            const double d4 = timed([&] { q4_sel_attend(dq, nullptr, nullptr, Kvq8{}, Kvq8{}, nullptr, 0, 0, kPool, 2047, 1, part, 16, o, kDim, kHeads, kKv, scale, nullptr, nullptr, k4, v4); });
            std::printf("bench dense nvfp4 1 token at 2048 rows, 16 splits: %.1f us\n", d4);
        }
        cudaFree(dq);
        cudaFree(ds);
        cudaFree(o);
    }
    {
        const int n = 1024;
        const int64_t pos = rows - n - 1;
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> q((size_t) n * kHeads * kDim);
        for (float& x : q) x = nd(rng);
        float* dq = dev(q);
        int32_t* ds = dev(random_sel(pos, n, n_top, stride));
        const size_t mbytes = q4_tile_mask_bytes(n, rows + 64, kPool);
        const int tiles = (n + q4_tile_tokens() - 1) / q4_tile_tokens();
        unsigned char* masks = nullptr;
        int32_t* list = nullptr;
        int* count = nullptr;
        float* o = nullptr;
        cudaMalloc(&masks, mbytes);
        cudaMalloc(&list, (size_t) tiles * q4_tile_list_stride(n_top) * 4);
        cudaMalloc(&count, tiles * 4);
        cudaMalloc(&o, q.size() * 4);
        const auto tile = [&](const uint16_t* a, const uint16_t* b, Kvq8 x, Kvq8 y, const uint8_t* c4, const uint8_t* d4) {
            return timed([&] { q4_sel_attend_tiles(dq, a, b, x, y, ds, stride, n_top, kPool, pos, n, masks, mbytes, list, count, o, kDim, kHeads, kKv, scale, nullptr, c4, d4); });
        };
        const double tf = tile(kh, vh, Kvq8{}, Kvq8{}, nullptr, nullptr);
        const double t8 = tile(nullptr, nullptr, K8, V8, nullptr, nullptr);
        const double t4 = tile(nullptr, nullptr, Kvq8{}, Kvq8{}, k4, v4);
        std::printf("bench tiles 1024 tokens x 512 picked blocks: fp16 %.0f us, q8_0 %.0f us, nvfp4 %.0f us\n", tf, t8, t4);
        const double dd = timed([&] { q4_sel_attend_tiles(dq, nullptr, nullptr, Kvq8{}, Kvq8{}, nullptr, 0, n_top, kPool, 1023, n, masks, mbytes, list, count, o, kDim, kHeads, kKv, scale, nullptr, k4, v4); });
        std::printf("bench dense tiles nvfp4 1024 tokens at 0..2047: %.0f us\n", dd);
        float* xs = nullptr;
        cudaMalloc(&xs, (size_t) n * kRowN * 4);
        cudaMemset(xs, 0, (size_t) n * kRowN * 4);
        const double ts = timed([&] { q4_store_fp4(xs, k4, kDim, kKv, 0, nullptr, n, 0, nullptr); });
        std::printf("bench store nvfp4 1024 rows: %.1f us; 1 row: %.1f us\n", ts,
                    timed([&] { q4_store_fp4(xs, k4, kDim, kKv, 5, nullptr, 1, 0, nullptr); }));
        for (void* p : {(void*) dq, (void*) ds, (void*) masks, (void*) list, (void*) count, (void*) o, (void*) xs}) cudaFree(p);
    }
    for (void* p : {(void*) k4, (void*) v4, (void*) kh, (void*) vh, (void*) kcd, (void*) vcd, (void*) ksd, (void*) vsd, (void*) part}) cudaFree(p);
}

}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device\n");
        return 77;
    }
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        bench();
        return 0;
    }
    test_codec_host();
    test_codec_card();
    test_store();
    const Caches c = make_caches(1100);
    test_sparse(c);
    test_dense(c);
    test_tiles(c);
    test_host_cache(c);
    std::printf("%s (%d failed)\n", failures ? "FAIL" : "all passed", failures);
    return failures ? 1 : 0;
}
