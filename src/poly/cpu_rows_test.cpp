// src/poly/cpu_rows_test.cpp - cpu_experts()'s several-rows products (an expert that several of a call's tokens
// chose, its rows against their activations at once: cpu_dots.inc *_rows) against the one-row products, bit for bit.
// For each format pair of Qwen4-35B-A3B's routed experts (gate|up IQ4_XS, Q4_K or Q5_K; down Q5_K or Q6_K) and a few
// others, calls of 2 to 8 tokens whose experts overlap all or in part:
//   (a) the call with the several-rows products against the same call with them off (a token at a time);
//   (b) each token's output against a call of that token alone (rows = 1, the one-row products: for a Q6_K down row
//       ggml's own product, which the engine uses for one row).
//   (c) the call in the four rounds of the workers it took before (cpu_experts_two_rounds(false)).
// Every output value must have the same bits.  No GPU.
//
// usage: poly_cpu_rows_test   (exit 0: no value differs)
#include "cpu_experts.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::poly;

namespace {

int type_of(const char* name) {
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char* n = ggml_type_name((ggml_type) t);
        if (n && std::strcmp(name, n) == 0) return t;
    }
    std::fprintf(stderr, "unknown type %s\n", name);
    std::exit(2);
}

struct Pool {
    int n_embd, n_ff, gt, dt;
    size_t gu, dn, one;
    std::vector<uint8_t> bytes;
    const uint8_t* at(int e) const { return bytes.data() + one * (size_t) e; }
};

Pool make_pool(int gt, int dt, int n_embd, int n_ff, int experts, std::mt19937& rng) {
    Pool p{n_embd, n_ff, gt, dt, 0, 0, 0, {}};
    const size_t gu_row = ggml_row_size((ggml_type) gt, n_embd), d_row = ggml_row_size((ggml_type) dt, n_ff);
    p.gu = gu_row * n_ff;
    p.dn = d_row * n_embd;
    p.one = (2 * p.gu + p.dn + 63) / 64 * 64;
    p.bytes.assign(p.one * (size_t) experts, 0);
    std::normal_distribution<float> nd(0.f, 0.02f);
    std::vector<float> f((size_t) n_embd * n_ff), g((size_t) n_ff * n_embd);
    for (int e = 0; e < experts; ++e) {
        uint8_t* q = p.bytes.data() + p.one * (size_t) e;
        for (float& v : f) v = nd(rng);
        ggml_quantize_chunk((ggml_type) gt, f.data(), q, 0, n_ff, n_embd, nullptr);   // gate
        for (float& v : f) v = nd(rng);
        ggml_quantize_chunk((ggml_type) gt, f.data(), q + p.gu, 0, n_ff, n_embd, nullptr);   // up
        for (float& v : g) v = nd(rng);
        ggml_quantize_chunk((ggml_type) dt, g.data(), q + 2 * p.gu, 0, n_embd, n_ff, nullptr);   // down
    }
    return p;
}

long long differ(const float* a, const float* b, size_t n) {
    long long d = 0;
    for (size_t i = 0; i < n; ++i) d += std::memcmp(a + i, b + i, sizeof(float)) != 0;
    return d;
}

}  // namespace

int main() {
    ggml_cpu_init();
    std::mt19937 rng(20261207);
    Workers workers(8);
    Act act;   // SiLU, as Qwen4's experts
    const char* pairs[][2] = {{"iq4_xs", "q5_K"}, {"q4_K", "q5_K"}, {"q5_K", "q6_K"},   // Qwen4-35B-A3B UD-Q4_K_M
                              {"q4_K", "q6_K"}, {"iq4_xs", "q6_K"}, {"q5_K", "q5_K"}, {"q4_K", "q4_K"}};
    const int n_embd = 2048, n_ff = 512, experts = 10, n_used = 8;
    long long bad = 0, total = 0;
    for (const auto& pr : pairs) {
        const int gt = type_of(pr[0]), dt = type_of(pr[1]);
        const Pool pool = make_pool(gt, dt, n_embd, n_ff, experts, rng);
        std::uniform_int_distribution<int> pick(0, experts - 1);
        std::uniform_real_distribution<double> coin(0.0, 1.0);
        long long pair_bad = 0, pair_values = 0, together = 0;
        for (int rows = 1; rows <= 8; ++rows) {
            for (const double share : {1.0, 0.6, 0.25}) {
                for (int rep = 0; rep < 3; ++rep) {
                    // each token's n_used distinct experts: token 0's at random, the others' token 0's k-th or another
                    std::vector<CpuExpert> ex((size_t) rows * n_used);
                    for (int t = 0; t < rows; ++t) {
                        std::vector<int> mine;
                        for (int k = 0; k < n_used; ++k) {
                            int e = t > 0 && coin(rng) < share ? (int) ((ex[(size_t) k].gate - pool.at(0)) / pool.one)
                                                               : pick(rng);
                            while (std::find(mine.begin(), mine.end(), e) != mine.end()) e = pick(rng);
                            mine.push_back(e);
                            const uint8_t* q = pool.at(e);
                            ex[(size_t) t * n_used + k] = CpuExpert{q, q + pool.gu, q + 2 * pool.gu,
                                                                    0.05f + 0.1f * (float) coin(rng), t, 1.f, 1.f};
                        }
                    }
                    std::vector<float> x((size_t) rows * n_embd);
                    std::normal_distribution<float> nd(0.f, 1.f);
                    for (float& v : x) v = nd(rng);
                    const size_t n_out = (size_t) rows * n_embd;
                    std::vector<float> on(n_out), off(n_out), alone(n_out);
                    const int n = rows * n_used;
                    cpu_experts_use_rows(true);
                    cpu_experts(workers, ex.data(), n, rows, gt, gt, dt, n_embd, n_ff, x.data(), INFINITY, act, on.data());
                    cpu_experts_use_rows(false);
                    cpu_experts(workers, ex.data(), n, rows, gt, gt, dt, n_embd, n_ff, x.data(), INFINITY, act, off.data());
                    cpu_experts_use_rows(true);
                    // the four rounds of the workers as before (cpu_experts_two_rounds(false)), the same bits
                    std::vector<float> four(n_out);
                    cpu_experts_two_rounds(false);
                    cpu_experts(workers, ex.data(), n, rows, gt, gt, dt, n_embd, n_ff, x.data(), INFINITY, act, four.data());
                    cpu_experts_two_rounds(true);
                    pair_bad += differ(on.data(), four.data(), n_out);
                    pair_values += (long long) n_out;
                    for (int t = 0; t < rows; ++t) {
                        std::vector<CpuExpert> mine(ex.begin() + (ptrdiff_t) t * n_used,
                                                    ex.begin() + (ptrdiff_t) (t + 1) * n_used);
                        for (CpuExpert& c : mine) c.row = 0;
                        cpu_experts(workers, mine.data(), n_used, 1, gt, gt, dt, n_embd, n_ff,
                                    x.data() + (size_t) t * n_embd, INFINITY, act, alone.data() + (size_t) t * n_embd);
                    }
                    // the call had experts that several tokens chose (else it tests nothing)
                    for (int i = 0; i < n; ++i)
                        for (int j = i + 1; j < n; ++j)
                            if (ex[(size_t) i].gate == ex[(size_t) j].gate) {
                                ++together;
                                i = n;
                                break;
                            }
                    pair_bad += differ(on.data(), off.data(), n_out) + differ(on.data(), alone.data(), n_out);
                    pair_values += 2 * (long long) n_out;
                }
            }
        }
        std::printf("%s/%s: %lld of %lld values differ in any bit (%lld calls with shared experts): %s\n", pr[0], pr[1],
                    pair_bad, pair_values, together, pair_bad ? "FAIL" : "ok");
        bad += pair_bad;
        total += pair_values;
    }
    std::printf("cpu rows: %lld of %lld values differ: %s\n", bad, total, bad ? "FAILED" : "OK (bit-identical)");
    return bad ? 1 : 0;
}
