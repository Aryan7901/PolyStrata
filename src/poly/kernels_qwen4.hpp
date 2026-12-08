// src/poly/kernels_qwen4.hpp - Qwen4's kernels (llama.cpp architecture "qwen4exp"): the hyper-connection mixer and
// its write-back, the n-gram embedding (PLE) of layer 1, and QSA, the sparse attention over the picked blocks of
// four cells.  The reference for every formula is llama.cpp's qwen4exp graph (src/models/qwen4exp.cpp) and its
// k-pool bookkeeping (src/llama-memory-hybrid-idx.cpp).  Every call enqueues on `stream` and returns.
#pragma once

#include "strata/poly/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly {

// ---- hyper-connections: hc residual streams of n_embd values a token, row after row

/// y[row][s][i] = r[row][s][i] / sqrt(mean_i r[row][s]^2 + eps) * w[s * n_embd + i]: each stream normed on its own,
/// with its own weights (llama.cpp's grouped RMS norm with an [n_embd, hc] gamma).
void q4_hc_norm(const float* r, const float* w, float* y, int n_embd, int hc, int rows, float eps, void* stream);
/// The low-rank projection's output li (lr + extra values a row): lo = silu(li[0, lr) / hc), and inject = li[lr,
/// lr + extra) / hc when extra > 0 (the hc scatter logits of a layer's mixer; the output mixer has none).
void q4_hc_lo(const float* li, float* lo, float* inject, int lr, int extra, int hc, int rows, void* stream);
/// out[row][i] = mean over the streams s of xn[row][s][i] * sigmoid(gate[row][s][i]).
void q4_hc_mean(const float* xn, const float* gate, float* out, int n_embd, int hc, int rows, void* stream);
/// r[row][s][i] += x[row][i] * 2 * sigmoid(inject[row][s]).
void q4_hc_post(const float* x, const float* inject, float* r, int n_embd, int hc, int rows, void* stream);

/// The MTP block's input rows: row (t * hc + s) = [e[t] (n_embd) ; h[t][s] (n_embd)], 2 * n_embd floats.
void q4_mtp_cat(const float* e, const float* h, float* cat, int n_embd, int hc, int rows, void* stream);

/// The mixers' fused forms (the same values as q4_hc_post + q4_hc_norm, q4_hc_lo and q4_hc_mean), each also
/// writing the Q8_1 blocks of its output that native_quantize_q8_1() would (yq, loq, outq), for the product after
/// it.  q4_hc_post_norm_q8: x null leaves r as it is (no post).
void q4_hc_post_norm_q8(const float* x, const float* inject, float* r, const float* w, float* y, void* yq, int n_embd,
                        int hc, int rows, float eps, void* stream);
void q4_hc_lo_q8(const float* li, float* lo, void* loq, float* inject, int lr, int extra, int hc, int rows,
                 void* stream);
void q4_hc_mean_q8(const float* xn, const float* gate, float* out, void* outq, int n_embd, int hc, int rows,
                   void* stream);

// ---- fused decode forms (ported from upstream 316008cc7 / eb5ff835a), bit for bit the launches they replace

/// The mixer's down product (Q8_0 w, n_in -> lr + extra rows, xq the normed streams' Q8_1) and q4_hc_lo's
/// reduction (lo, inject), in one launch; and its up product (Q8_0, lr -> hc * n_embd) of lo with q4_hc_mean_q8's
/// (outq null: q4_hc_mean's) in another.  cnt: n_embd / 32 zeroed counters, left zero.  1 to 8 tokens.  The same
/// bits as lin() and the unfused kernels.  False, with nothing launched, for a shape they do not take.
bool q4_hc_down_lo(const void* w, const void* xq, float* lo, float* inject, int n_in, int lr, int extra, int hc,
                   int rows, void* stream);
bool q4_hc_up_mean(const void* w, const float* lo, const float* xn, float* out, void* outq, unsigned* cnt, int n_embd,
                   int hc, int lr, int rows, void* stream);
/// conv4_silu + gdn_step's query/key norm and gates in one launch: x the convolution's input (x_stride floats a
/// token: the qkv|z projection's rows), ba [beta | alpha] (2 * v_heads a token); qkv gets conv_dim a token, decay and
/// share v_heads a token.  Snapshots as conv4_silu's.  Heads of 128.
void q4_gdn_conv_gates(const float* x, size_t x_stride, const float* ba, const float* w, float* past, float* qkv,
                       float* decay, float* share, const float* dt, const float* a, int dim, int k_heads, int v_heads,
                       int rows, float eps, void* stream, float* snap = nullptr, size_t stride = 0,
                       unsigned snaps = 0);
/// gdn_step's output norm and sigmoid gate (z: z_stride floats a token), in place, and the output's Q8_1 into outq.
void q4_gdn_out_q8(float* out, const float* z, size_t z_stride, const float* o_norm, void* outq, int dim, int n_head,
                   int rows, float eps, void* stream);
/// mul_sigmoid(acc, g, n, rows, g_stride, false) and acc's Q8_1 (rows of n back to back).
void q4_mul_sigmoid_q8(float* acc, const float* g, void* q, int n, int rows, int g_stride, void* stream);
/// swiglu_clamp(gate, up, h, rows * n) quantized into q (h not written).
void q4_swiglu_q8(const float* gate, const float* up, void* q, int n, int rows, float limit, void* stream);
/// swiglu_clamp_rows (no expert scales) quantized into q (the float rows not written).
void q4_swiglu_rows_q8(const float* gate_up, void* q, int n, int rows, float limit, void* stream);

// ---- the n-gram embedding (PLE)

/// For each token and stream: g = <rmsnorm(key_s) * nk_s, rmsnorm(r_s) * nq_s> / sqrt(n_embd), gate =
/// sigmoid(sign(g) * sqrt(max(|g|, 1e-6))), gated[row][s] = value[row] * gate.  key: hc * n_embd a row; value:
/// n_embd a row; r: the residual streams.
void q4_ple_gate(const float* key, const float* r, const float* nk, const float* nq, const float* value, float* gated,
                 int n_embd, int hc, int rows, float eps, void* stream);
/// The causal depthwise convolution of x (ch values a token) with `taps` taps `dil` tokens apart, w (taps, ch) a
/// channel's taps together, oldest first; hist: the (taps - 1) * dil inputs before the call, oldest first, a row of ch
/// each, advanced here.  r[row] += gated[row] + silu(conv).  snap/stride/snaps: as conv4_silu's.
void q4_ple_conv(const float* x, const float* gated, float* hist, const float* w, float* r, int ch, int taps, int dil,
                 int rows, void* stream, float* snap = nullptr, size_t stride = 0, unsigned snaps = 0);

// ---- QSA: the indexer and the attention over the picked cells

/// The raw indexer keys of `rows` tokens from position `pos` (or *at), rounded to fp16, into ring row p % ring_rows.
void q4_idx_store(const float* key, uint16_t* ring, int ring_rows, int dim, int64_t pos, const long long* at,
                  int rows, void* stream);
/// For each position of the call that ends a block of kpool: the block's key, the mean of its kpool raw keys,
/// RMS-normed with w, turned by the block's first position (NeoX pairs on the first n_rot values) and rounded to
/// fp16, into pool[block] (pool[block % pool_ring] when pool_ring > 0: the keys of a ring of blocks).
/// The first position's rotary position is its row plus `shift` (a recorded launch: plus at[1] - at[0], its turn less
/// its row), or, with thw, the three axes' positions thw[3 * t ..] for the call's token t that ends the block
/// (pair j on axis (j % sections) % 3): pictures before the block, or among its rows.
void q4_idx_pool(const uint16_t* ring, int ring_rows, uint16_t* pool, const float* w, int dim, int kpool, int n_rot,
                 float theta_scale, float eps, int64_t pos, const long long* at, int rows, void* stream,
                 int pool_ring = 0, int64_t shift = 0, const int32_t* thw = nullptr, int sections = 1);
/// score[t][b] = scale * sum_h relu(q[t][h] . pool[b]) for the blocks b complete at token t ((pos + t + 1) / kpool of
/// them); a token's scores start score_stride apart.  q: n_head * dim a token, dim 128.
/// With `at` (a recorded launch) the first token's position is what the card holds there, and the launch covers
/// max_pools blocks.  base, pool_ring: score[t][b] is block base + b's, whose key is pool[(base + b) % pool_ring] (a
/// ring of keys; pos is then the token's position less base * kpool).
void q4_idx_score(const float* q, const uint16_t* pool, float* score, int score_stride, int dim, int n_head,
                  int kpool, float scale, int64_t pos, int rows, void* stream, const long long* at = nullptr,
                  int max_pools = 0, int64_t base = 0, int pool_ring = 0);
/// sel[i] = (sel[i] + add) % ring for i < n: a selection of cells counted from a later block, as the rows of a ring.
void q4_sel_ring(int32_t* sel, int n, int64_t add, int ring, void* stream);
/// Attention of `rows` tokens over the cache rows each one picked: token t's list is sel[t * sel_stride ...], n_top *
/// kpool rows and then the (pos + t + 1) % kpool rows of its own incomplete block.  The caches are fp16 (kc, vc),
/// q8_0 (kq, vq codes not null) or NVFP4 (k4, v4 not null: kv_nvfp4_row_bytes(kv_heads, dim) bytes a row,
/// qwen4_kv_nvfp4.hpp), kv_heads * dim values a row; any row may be read.  sel null (NVFP4 only): token t attends to
/// every row 0 .. pos + t (QSA up to its dense limit).  part: scratch of rows * n_head * splits * (dim + 2) floats
/// when splits > 1.  out: n_head * dim a token.  An NVFP4 read is the fp16 read of the same values bit for bit.
void q4_sel_attend(const float* q, const uint16_t* kc, const uint16_t* vc, Kvq8 kq, Kvq8 vq, const int32_t* sel,
                   int sel_stride, int n_top, int kpool, int64_t pos, int rows, float* part, int splits, float* out,
                   int dim, int n_head, int kv_heads, float scale, void* stream, const long long* at = nullptr,
                   const uint8_t* k4 = nullptr, const uint8_t* v4 = nullptr);
size_t q4_sel_part_floats(int rows, int n_head, int splits, int dim);
/// q4_sel_attend() for a prompt batch (no splits, no `at`): tiles of q4_tile_tokens() consecutive tokens attend
/// together over the union of their picked blocks, each row masked to its own token's picks and causally, on the
/// tensor cores (the queries and the softmax weights as halves, q8_0 codes exact).  masks: q4_tile_mask_bytes() bytes
/// of scratch; list: tiles * q4_tile_list_stride() ints; count: tiles ints.  False, with nothing enqueued, for a
/// shape it does not take (8 query heads a key head, heads of 256) or masks too small.  k4/v4 and sel null: as
/// q4_sel_attend()'s (NVFP4 caches decoded to their exact halves; dense up to as many blocks as a list holds).
bool q4_sel_attend_tiles(const float* q, const uint16_t* kc, const uint16_t* vc, Kvq8 kq, Kvq8 vq, const int32_t* sel,
                         int sel_stride, int n_top, int kpool, int64_t pos, int n, unsigned char* masks,
                         size_t mask_bytes, int32_t* list, int* count, float* out, int dim, int n_head, int kv_heads,
                         float scale, void* stream, const uint8_t* k4 = nullptr, const uint8_t* v4 = nullptr);
/// --kv nvfp4: `rows` tokens' K or V rows (kv_heads * dim floats a token, heads of 256) into an NVFP4 cache
/// (kv_nvfp4_row_bytes(kv_heads, dim) bytes a row) at row pos + t, or *at + t with `at` (a recorded launch), modulo
/// ring when ring > 0.  vLLM's rule, the bytes of kv_nvfp4_quantize_head_host().
void q4_store_fp4(const float* x, uint8_t* cache, int dim, int kv_heads, int64_t pos, const long long* at, int rows,
                  int ring, void* stream);
size_t q4_tile_mask_bytes(int rows, int max_context, int kpool);

// ---- --kv-host: the attention caches in pinned host memory, and a VRAM cache of the blocks QSA picks

/// A layer's VRAM cache of whole blocks of kpool rows, by block: `slots` blocks (each kept until a call picks
/// `slots` others) and `tails` more, one a token of a call for the rows of its own incomplete block.  Its rows are
/// Q8_0 as the host cache's (kc/ks, vc/vs: (slots + tails) * kpool rows), or NVFP4 (kc/vc only).  slot_of: a block's slot or -1, one a block
/// of the context; want: a block's last call that missed it; owner/stamp: a slot's block and last call; ctr: the
/// call count, the call's misses, the clock hand; misses: a call's missed blocks.
struct Q4HostCache {
    int32_t *slot_of = nullptr, *want = nullptr, *owner = nullptr, *stamp = nullptr, *misses = nullptr;
    uint32_t* ctr = nullptr;
    int8_t *kc = nullptr, *vc = nullptr;
    uint16_t *ks = nullptr, *vs = nullptr;
    int slots = 0, tails = 0;
};
/// The cached blocks that hold any of the rows [pos, pos + rows) (at: the first from the card) forgotten: the host
/// cache's rows there are being written.
void q4_hc_invalidate(const Q4HostCache& c, int kpool, int64_t pos, const long long* at, int rows, void* stream);
/// Every block of `rows` tokens' picks (sel, as idx_select() lists them) brought into the VRAM cache from the host
/// cache (hk, hv: row_n values a row), and the lists rewritten as rows of the VRAM cache, in the same order: a token
/// then reads the same values from c's caches that it read from the host's.  Needs rows <= c.tails and
/// rows * n_top <= c.slots.
/// fp4: the caches are NVFP4 rows (codes only, kv_nvfp4_row_bytes() a row of row_n values; scales unused).
void q4_hc_resolve(const Q4HostCache& c, int32_t* sel, int sel_stride, int n_top, int kpool, int64_t pos,
                   const long long* at, int rows, Kvq8 hk, Kvq8 hv, int row_n, void* stream, bool fp4 = false);
/// Rows [pos, pos + rows) of the host cache that are below `mrows`, copied to the same rows of the VRAM mirror m
/// (the rows every token up to QSA's dense limit attends to).
void q4_hc_mirror(Kvq8 hk, Kvq8 hv, int8_t* mkc, uint16_t* mks, int8_t* mvc, uint16_t* mvs, int row_n, int64_t pos,
                  const long long* at, int rows, int mrows, void* stream, bool fp4 = false);
int q4_tile_list_stride(int n_top);
int q4_tile_tokens();

}  // namespace strata::poly
