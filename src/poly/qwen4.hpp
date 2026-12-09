// src/poly/qwen4.hpp - Qwen4 (llama.cpp architecture "qwen4exp"): Qwen4-35B-A3B and its family.
//
// Four residual streams joined by hyper-connections: before each token mixer and each FFN a mixer norms every
// stream, weighs the streams by a low-rank gate and averages them into the block's input, and the block's output
// goes back into each stream with a weight of its own.  Three layers in four have Qwen3.5's gated delta net (with a
// sigmoid output gate); the fourth has gated attention with QSA, which attends only to the blocks of four cells an
// indexer picks.  Layer 1 adds an n-gram embedding (PLE) to the streams.  Every FFN is routed experts with a gated
// shared one.  One more block after the model's guesses ahead.
#pragma once

#include "engine.hpp"
#include "kernels_qwen4.hpp"

#include <array>
#include <memory>
#include <vector>

namespace strata {
class GgufFile;
}

namespace strata::ngram {
class PleReader;
}

namespace strata::poly {

class Qwen4 final : public Engine {
public:
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;
    /// Pictures: rows of the vision encoder (strata-vision with the model's mmproj), with M-RoPE positions.
    bool sees() const override { return true; }

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    void check_draft_block() override;
    void load_drafter() override;
    void draft_step(int32_t token, int i) override;
    float* draft_input(const int32_t* tokens, int64_t row, const float* h, int n) override;
    int draft_width() const override { return hc_ * n_embd_; }
    void draft_out(int first, int rows, float* h) override;
    size_t recurrent_floats() const override;
    bool snaps_spread() const override { return true; }
    int guess_vocab() const override { return 131072; }
    size_t extra_bytes() const override;
    void load_extra(const uint8_t* src, int64_t pos) override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void alloc_caches() override;
    void assign_scratch() override;
    int widest() const override;
    int streams() const override { return hc_; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void shift_rows(ptrdiff_t by) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    void moe_shared(const Layer& L, int il, int n) override;
    void block_attend(int64_t pos, int n) override;
    void block_rows(int64_t pos, int n) override;
    bool out_norm() const override { return false; }
    int head_key(int il, int n) const override;
    void after_load() override;
    void call_start(int n) override;
    void cover_host(int64_t end) override;
    bool router_bf16() const override;
    void output_logits(const float* h, float* logits, int rows) override;
    bool output_in_vram() const override { return !head_short_; }
    void router_scores(const Layer& L, int n) override;
    bool act_q8_rows(const float* gate_up, void* q8, int n, int rows, float limit, const ExpertScales& es) override;
    bool merge_heads() const override;
    int64_t turn(int64_t row) const override;
    int picture_reach() const override { return kpool_ - 1; }
    /// step(): every row's head in one call, each row with its own sequence's state, caches and tokens (rows_of_)
    bool batch_heads() const override { return true; }
    bool lazy_seqs() const override { return true; }
    /// step() with guesses (--batch-mtp): each sequence's recurrent layers leave their state after its first row
    bool rows_snaps() const override { return true; }
    void draft_rows_of(const Row* rows, const int32_t* tokens, int n, Likeliest* out) override;
    void copy_host_seq(int from, int to, int64_t pos) override;
    void move_host_seq(int from, int to) override;

private:
    /// A hyper-connection mixer: its per-stream norm, its low-rank down projection (with the hc scatter logits as
    /// its last rows, for a layer's mixers) and its up projection.
    struct Hc {
        Dev norm, down, up;
    };
    /// A layer's weights beside the ones every architecture has (Layer), and its places in the state and caches.
    struct Block {
        bool gdn = false, ple = false;
        Hc hc_attn, hc_ffn;
        Dev wo;
        // gated delta net
        Dev wqkv, wz, conv, dt, a, alpha, beta, o_norm;
        Dev wqkvz, wba;   ///< the qkv|z and beta|alpha projections whole (the fused decode: one product each)
        float* past = nullptr;   ///< the convolution's: 3 * conv_dim
        float* s = nullptr;      ///< v_heads * s_dim * s_dim
        // attention
        Dev wq, wk, wv, q_norm, k_norm;
        uint16_t* keys = nullptr;   ///< fp16 caches (debugging fallback, --kv f16)
        uint16_t* vals = nullptr;
        int8_t* k_codes = nullptr;   ///< q8_0 caches
        uint16_t* k_scales = nullptr;
        int8_t* v_codes = nullptr;
        uint16_t* v_scales = nullptr;
        uint8_t* k_fp4 = nullptr;   ///< NVFP4 caches (--kv nvfp4, qwen4_kv_nvfp4.hpp)
        uint8_t* v_fp4 = nullptr;
        // QSA's indexer
        Dev iq, ik, iq_norm, ik_norm;
        uint16_t* pool = nullptr;   ///< a block's key a kpool rows, fp16
        uint16_t* ring = nullptr;   ///< the latest ring_ rows' raw keys, fp16
        bool host = false;          ///< --kv-host: k_codes .. v_fp4 are pinned host memory the card maps
        Q4HostCache hc;             ///< --kv-host: the VRAM cache of the blocks a few tokens pick
        int8_t *m_kc = nullptr, *m_vc = nullptr;   ///< --kv-host: VRAM mirror of the rows up to QSA's dense limit
                                                   ///< (NVFP4: these hold its rows, m_ks/m_vs unused)
        uint16_t *m_ks = nullptr, *m_vs = nullptr;
        int kv_ring = 0;            ///< the draft block's: its caches hold the rows of the last kv_ring positions,
                                    ///< position p in row p % kv_ring, and pool block b's key in b % (kv_ring / kpool)
        // the n-gram embedding
        Dev ple_key, ple_value, ple_nk, ple_nq, ple_nc, ple_conv;
        float* hist = nullptr;   ///< the convolution's last (taps - 1) * dil inputs, hc * n_embd each
        Dev sh_gate_inp;
        // the draft block
        Dev eh_proj, enorm, hnorm;
        Hc head;
    };

    void hc_mix(const Hc& h, float* r, float* out, float* inject, int n, const float* post_x = nullptr,
                const float* post_inject = nullptr, void* out_q8 = nullptr);
    void gdn(Block& B, int n);
    void gdn_rows(Block& B, int n);
    void attn(Block& B, int64_t pos, int n);
    void attn_rows(Block& B, int n);
    void attn_store(Block& B, int64_t pos, int n, const long long* at = nullptr);
    void qsa_store(Block& B, int64_t pos, int n, const long long* at = nullptr);
    void dense_attend(Block& B, int64_t pos, int n, const long long* at = nullptr);
    void sparse_attend(Block& B, int64_t pos, int first, int n, const long long* at = nullptr);
    int dense_rows(int64_t pos, int n) const;
    // Pictures' rotary positions (as Qwen35's): a row's three axes, a call's rows' axes when a picture's row is among
    // them, and the axes of the first rows of the blocks a call's rows end, when a picture's row is near.
    void turn_of(int64_t row, int32_t* thw) const;
    const int32_t* turns(int64_t pos, int n, int64_t* first);
    const int32_t* pool_turns(int64_t pos, int n, int64_t* shift);
    struct Axes {
        int32_t* dev = nullptr;
        std::vector<int32_t> host;
        int64_t pos = -1;
        int n = 0;
        uint64_t set = 0;
    };
    const int32_t* upload_axes(Axes& a, int64_t pos, int n, bool pool);
    Axes axes_, pool_axes_;
    void ple(Block& B, int n);
    void draft_streams(const float* h, int n);
    void ple_gather_rows(int n);
    int32_t ple_token(int64_t row) const;
    template <class Before> void ple_rows_at(int64_t p, int32_t cur, const Before& before, int32_t* rows) const;
    void ple_hash(int64_t pos, const int32_t* tokens, int n, int32_t* rows);
    void ple_issue(int64_t pos, const int32_t* tokens, int n);
    void ple_read_ahead(int32_t token, int64_t pos);
    void ple_gather(int n);
public:
    Qwen4();
    ~Qwen4() override;
private:
    bool q8() const { return opt_.kv_format == KvFmt::kQ8_0; }
    bool fp4() const { return opt_.kv_format == KvFmt::kNvfp4; }
    size_t fp4_row() const;   ///< an NVFP4 cache row's bytes
    /// --kv-host: a layer's host caches as the block cache's kernels take them (NVFP4: its rows as the codes)
    Kvq8 host_k(const Block& B) const { return fp4() ? Kvq8{(const int8_t*) B.k_fp4, nullptr} : Kvq8{B.k_codes, B.k_scales}; }
    Kvq8 host_v(const Block& B) const { return fp4() ? Kvq8{(const int8_t*) B.v_fp4, nullptr} : Kvq8{B.v_codes, B.v_scales}; }

    // --kv-host: a cache's rows in pinned host memory at one address range the card maps.  The range is reserved for
    // the whole context and pinned a piece at a time as the conversation grows (cover_host()).
    struct HostKv {
        uint8_t* base = nullptr;
        size_t row = 0;        ///< bytes a position
        size_t reserved = 0;   ///< bytes of address range
        size_t pinned = 0;     ///< bytes registered with the card from base on
    };
    std::vector<HostKv> host_kv_;
    size_t host_next_ = 0;   ///< alloc_caches(): the next of host_kv_ it hands out
    bool host_zc_ = false;   ///< Q4_HOST_ZC=1: every read straight from host memory (no VRAM block cache)
    void* host_kv_alloc(size_t row);
    size_t host_kv_bytes() const;
    std::vector<Block> blocks_;   ///< one a layer of layers_
    Hc out_hc_;                   ///< the output's mixer, which is its norm
    int hc_ = 4, lr_ = 0;
    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0, n_rot_ = 0;
    float theta_scale_ = 0;
    int sections_ = 1;
    int s_dim_ = 0, k_heads_ = 0, v_heads_ = 0, d_inner_ = 0, conv_dim_ = 0;
    int n_gdn_ = 0, n_attn_ = 0, n_ple_ = 0;
    // QSA
    int idx_heads_ = 0, idx_dim_ = 0, idx_top_k_ = 0, kpool_ = 0;
    int ring_ = 0;           ///< the rows of a layer's ring: a call's and the block before it
    int score_stride_ = 0;   ///< one token's indexer scores
    int score_rows_ = 0;     ///< the tokens whose scores iscore_ holds at once
    int sel_stride_ = 0;
    int dense_last_ = 0;     ///< the last position whose QSA attention is plain causal attention
    int mtp_window_ = 0;     ///< Q4_MTP_WINDOW: the draft block attends within its last this many rows (0: all)
    /// What a sequence keeps on the host (--batch: one a sequence, bind() points toks_ at the bound one's): its
    /// tokens by position, which PLE's n-gram hash reads, and where the draft block's ring's positions end.
    struct SeqHost {
        std::vector<int32_t> toks;
        int64_t ring_top = 0;
    };
    std::vector<SeqHost> seq_host_;
    int64_t& ring_top() { return seq_host_[(size_t) bound_].ring_top; }
    int head_rows_ = 8;      ///< the most rows output_logits() rescores from the Q8_0 matrix (a window, step()'s rows)
    int chunk_ = 1;          ///< tokens attend() takes at a time
    bool hc_fused_ = false;  ///< fuse the mixers' activation preparation and reductions
    // Decode fusions ported from upstream 316008cc7 / eb5ff835a, each bit for bit the launches it replaces:
    bool fuse_gdn_ = true;   ///< Q4_FUSE_GDN (default on): qkv|z and beta|alpha one product each, conv+norm+gates, out+gate+Q8_1
    int fuse_state_ = 4;     ///< Q4_FUSE_STATE=W (default 4): the GDN state update W warps a block, snapshots streamed (0: 32, plain)
    bool fuse_q8_ = true;    ///< Q4_FUSE_Q8 (default on): SwiGLU (shared and cached experts) and the attention's gate into Q8_1
    bool fuse_hc_ = false;   ///< Q4_FUSE_HC: the mixer's down and up products with its reductions (3 launches, not 5)
    unsigned* hc_cnt_ = nullptr;   ///< q4_hc_up_mean's counters
    void* gq_ = nullptr;     ///< the Q8_1 rows those fused launches write for the product after them
    float *fpz_ = nullptr, *fqkv_ = nullptr, *fgated_ = nullptr, *fba_ = nullptr, *fdec_ = nullptr, *fshr_ = nullptr;
    // PLE
    int ple_layer_ = -1, ngram_ = 0, per_gram_ = 0, ple_heads_ = 0, ple_dim_ = 0, ple_taps_ = 0;
    int32_t ple_eos_ = -1, ple_img_ = -1;
    std::array<uint64_t, 8> ple_mult_{};
    std::vector<uint64_t> ple_off_, ple_voc_;
    const uint8_t* ple_tab_ = nullptr;   ///< the table in the mapped file
    size_t ple_row_ = 0;                 ///< a row's bytes
    uint32_t ple_type_ = 0;
    uint64_t ple_rows_ = 0;
    uint64_t ple_offset_ = 0;           ///< the external table's byte offset in its GGUF
    int32_t* toks_ = nullptr;            ///< the bound sequence's tokens by position (PLE reads the ones before)
    std::vector<int32_t> ple_idx_;       ///< a call's table rows
    // The output's shortlist (Inkling 2's; Q4_HEAD=0 turns it off): a Q4_0 copy of the output matrix scores every
    // token on the card, and the best of those are scored again from the Q8_0 matrix, which
    // stays in pinned host memory and is read over the bus.  The draft block guesses from the Q4_0 copy.  Here the
    // shortlist is a row's kHeadTop best by the copy, not Inkling's margin.
    Dev out_q4_;
    bool head_short_ = false;
    int* head_ids_ = nullptr;
    int* head_count_ = nullptr;
    void* head_host_ = nullptr;
    const void* head_dev_ = nullptr;
    float* head_exact_ = nullptr;   ///< Q4_HEAD_CHECK=1: the exact logits beside, to compare (head_check())
    void head_check(const float* got, const float* h, int rows);
    // The table is read with O_DIRECT into a row cache of its own (PleReader), never through the mapping, whose
    // pages would push the CPU's experts out of the page cache.  Q4_PLE_IO=mmap: the mapping, as before.
    std::unique_ptr<strata::ngram::PleReader> ple_io_;
    std::unique_ptr<GgufFile> ple_file_; ///< --ple: the file the table comes from in place of the model's
    struct PleRead {                     ///< a call's rows on their way: the call, its ticket and its raw rows
        int64_t pos = -1;
        int n = 0;
        int seq = -1;                    ///< the sequence whose tokens these are (--batch)
        uint32_t ticket = 0;
        std::vector<uint32_t> rows;
        std::vector<uint8_t> raw;
        std::vector<const uint8_t*> src; ///< each token's ple_heads_ raw rows: in raw, or a read ahead's
        uint32_t ahead_mask = 0;         ///< the reads ahead (ple_ahead_) it takes rows from
        bool pending = false;            ///< issued and not yet waited for (ple_settle())
        bool decode = false;             ///< a decode call's (eval / window), for the wait figures
    };
    PleRead ple_reads_[2];
    PleRead ple_rows_read_;              ///< step()'s rows' read (each row of its own sequence)
    int ple_next_ = 0;                   ///< which of the two the next issue takes
    // A verify window's tokens' rows read while the draft block guesses (ple_read_ahead()): token i of the window
    // at pos() + i in ple_ahead_[i].
    static constexpr int kPleAhead = 8, kPleAheadHeads = 64;
    struct PleAhead {
        int64_t pos = -1;
        int seq = -1;
        int32_t tok = 0;
        uint32_t ticket = 0;
        std::vector<uint32_t> rows;
        std::vector<uint8_t> raw;
    };
    PleAhead ple_ahead_[kPleAhead];
    bool ple_ahead_on_ = true;           ///< Q4_PLE_AHEAD=0: off
    void ple_settle(PleRead& r);
    uint64_t ple_dec_calls_ = 0, ple_waits_ = 0, ple_ahead_n_ = 0, ple_ahead_used_ = 0;
    double ple_wait_us_ = 0;             ///< decode calls' time waiting for their rows (ple_settle())
    double ple_prompt_wait_us_ = 0;      ///< and the prompt's calls
    int ple_check_fd_ = -1;              ///< Q4_PLE_CHECK=1: the table's file, read again to check the rows
    uint64_t ple_check_off_ = 0, ple_checked_ = 0, ple_check_bad_ = 0;

    // device scratch
    float *xh_ = nullptr, *li_ = nullptr, *lo_ = nullptr, *gate_ = nullptr, *inj_a_ = nullptr, *inj_f_ = nullptr;
    void *xhq_ = nullptr, *loq_ = nullptr;   ///< the normed streams' and lo's Q8_1 blocks (the fused mixer)
    float *proj_ = nullptr, *qkv_ = nullptr, *z_ = nullptr, *alpha_ = nullptr, *beta_ = nullptr, *gated_ = nullptr;
    float *qg_ = nullptr, *q_ = nullptr, *kraw_ = nullptr, *k_ = nullptr, *v_ = nullptr, *att_ = nullptr,
          *score_ = nullptr, *sg_ = nullptr, *awork_ = nullptr, *q8w_ = nullptr;
    size_t work_halves_ = 0;
    float *iqr_ = nullptr, *iq_ = nullptr, *ikr_ = nullptr, *iscore_ = nullptr, *part_ = nullptr;
    int32_t* sel_ = nullptr;
    unsigned char* tmask_ = nullptr;   ///< a prompt batch's sparse attention: its tiles' picked blocks
    size_t tmask_bytes_ = 0;
    int32_t* tlist_ = nullptr;
    int* tcount_ = nullptr;
    float* emb_ = nullptr;     ///< a call's gathered n-gram rows, ple_heads * ple_dim a token
    float* h_emb_ = nullptr;   ///< pinned: the same, gathered on the host
    void* ev_emb_ = nullptr;   ///< marks the copy out of h_emb_
    float* dh_ = nullptr;      ///< the draft block's concatenated [enorm(e) ; hnorm(h)] rows, hc of them
};

}  // namespace strata::poly
