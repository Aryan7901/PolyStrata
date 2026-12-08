// src/poly/cpu_experts.hpp - routed experts computed on the CPU from their GGUF bytes.
//
// The dot products and the activation quantizers are ggml-cpu's (ggml_get_type_traits_cpu), so an expert here
// computes what llama.cpp's CPU backend computes for the same tensor.  The workers are this file's own: the pool
// in strata/kernels/cpu/pool.hpp is built around the other model's expert blob.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::poly {

/// Runs fn(0..n-1) on the workers and the calling thread, and returns when all of them are done.  A call from
/// inside fn does its work on the thread it is on.
class Workers {
public:
    explicit Workers(int threads);
    ~Workers();
    Workers(const Workers&) = delete;
    Workers& operator=(const Workers&) = delete;

    void run(int n, const std::function<void(int)>& fn);
    int threads() const { return (int) th_.size() + 1; }

private:
    // Every thread takes tasks from next and counts what it ran down from left once, when it finds no more: with a
    // count down a task, and both counts in one cache line, every batch was a few hundred writes to one line
    // (upstream a77fd1af3: an empty batch of 32 tasks 11.3 -> 4.3 us on 32 threads).
    struct Batch {
        const std::function<void(int)>* fn;
        int n;
        alignas(64) std::atomic<int> next{0};
        alignas(64) std::atomic<int> left{0};
    };
    // A worker's mark that it may hold a Batch pointer, on a line of its own: run() waits for every one of them to
    // be down before its Batch goes.  One count of them all was two writes a worker to the same line, every batch.
    struct alignas(64) Busy {
        std::atomic<int> on{0};
    };
    void loop(int i);
    static bool drain(Batch& b);

    std::vector<std::thread> th_;
    std::vector<Busy> busy_;                     ///< a worker's Busy
    alignas(64) std::atomic<Batch*> cur_{nullptr};   ///< every idle worker reads it in a loop
    alignas(64) std::atomic<int> sleepers_{0};
    std::mutex one_;                             ///< one batch at a time: on several cards, each card's thread posts
    std::atomic<uint32_t> posted_{0};            ///< counts the batches: what a sleeping worker waits on
    std::atomic<bool> quit_{false};
};

/// One routed expert of a token: its three matrices in the GGUF, its router weight, and which of the call's tokens
/// it is for.
struct CpuExpert {
    const uint8_t* gate;
    const uint8_t* up;
    const uint8_t* down;
    float weight;
    int row = 0;
    float gate_scale = 1.f, up_scale = 1.f;   ///< NVFP4's global scales (ExpertScales), on the products
};

/// The routed experts' activation of gate and up: SiLU within the layer's limits, GELU (tanh form), or Inkling 2's
/// SITU: beta * tanh(g / beta) * sigmoid(g) * lb * tanh(u / lb), the tanh of up left out where lb <= 0.
struct Act {
    enum Kind { kSilu, kGelu, kSitu } kind = kSilu;
    float beta = 0.f, lb = 0.f;
};

/// Tests and benchmarks: every product through ggml-cpu's own dot products (true), or through this file's kernels
/// where the CPU and the format have one (false, the default; STRATA_CPU_GGML=1 starts it at true).
void cpu_experts_use_ggml(bool on);

/// Tests and benchmarks: an expert several of a call's tokens chose computed for them together (true, the default;
/// STRATA_CPU_ROWS=0 starts it at false), or for each on its own.  The results are the same bits either way.
void cpu_experts_use_rows(bool on);

/// Tests and benchmarks: a call in two rounds of the workers (true, the default; STRATA_CPU_ROUNDS=4 starts it at
/// false) or four (activations, gate and up, h, down, as before).  The results are the same bits either way.
void cpu_experts_two_rounds(bool on);

/// Checks that ggml-cpu has a dot product for both types.  Call once per layer format at load.
bool cpu_expert_types_ok(int gu_type, int d_type, int n_embd, int n_ff, std::string& err);


/// For each of `rows` tokens, with n_embd values of x and of out each:
/// out = sum over the token's experts of weight * down(silu(min(gate x, limit)) * clamp(up x, -limit, limit)),
/// or with act GELU of weight * down(gelu(gate x) * up x), in the tanh form of GELU the GPU experts compute, or
/// with act SITU of weight * down(situ(gate x, up x)) (limit unused for both).
/// The n experts come token after token, a token's together.  An expert that several of the tokens use is read
/// once for all of them: reading it is most of the work.  A token's result is the one it has in a call of its own.
/// `meanwhile`, when given, is run once by one of the threads, beside the first products.  It must not throw.
/// u_type is up's type: gate's in every file but the few that quantize the two apart.
/// `late`, when given, marks the experts whose weights are still being read: their products come after the others',
/// and `wait(j)` is called before experts[j]'s are read.  The sums are as without them.
void cpu_experts(Workers& workers, const CpuExpert* experts, int n, int rows, int gu_type, int u_type, int d_type,
                 int n_embd, int n_ff, const float* x, float limit, const Act& act, float* out,
                 const std::function<void()>* meanwhile = nullptr, const uint8_t* late = nullptr,
                 const std::function<void(int)>* wait = nullptr);

}  // namespace strata::poly
