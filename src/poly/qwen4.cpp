// src/poly/qwen4.cpp - the layers of Qwen4 (qwen4exp).  The reference for the math is llama.cpp's qwen4exp graph
// (src/models/qwen4exp.cpp) and its QSA bookkeeping (src/llama-memory-hybrid-idx.cpp).
#include "qwen4.hpp"

#include "kernels_qwen4.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "runtime.hpp"
#include "stage_copy.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/ngram/ple_reader.hpp"

#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace strata::poly {
namespace {

constexpr int kConv = 4;                           // what conv4_silu is written for; checked at load
constexpr float kMinWeightSum = 6.103515625e-5f;   // the floor ggml's MoE graph puts under the gate sum
constexpr size_t kScoreFloats = size_t(4) << 20;   // the dense attention's scores of the tokens it takes at a time
constexpr size_t kQ8WorkRows = 2048;               // a q8 prompt batch's dequantized K/V block (qwen35.cpp)
constexpr size_t kIdxScoreBytes = size_t(32) << 20;   // the indexer's scores of a prompt batch's tokens at once
constexpr int kSplits = 16;                        // the splits of a few tokens' picked rows (q4_sel_attend)
constexpr int kSplitTokens = 8;                    // up to this many tokens a call take them
constexpr int kHeadTop = 256;                      // the output's shortlist: a row's best tokens by the Q4_0 copy
constexpr int kRingSlack = 4096;                   // the draft block's ring: rows beyond its window (alloc_caches())

// rows [first, first + count) of a matrix in VRAM, as a matrix of its own
Dev rows_of(const Dev& d, int first, int count) {
    Dev r = d;
    r.n_out = count;
    if (r.p) r.p = (uint8_t*) d.p + (size_t) first * ggml_row_size((ggml_type) d.type, d.n_in);
    return r;
}

}  // namespace

void Qwen4::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    n_gdn_ = n_attn_ = n_ple_ = 0;
}

void Qwen4::check_draft_block() {
    if (blocks_[(size_t) n_layer_].gdn)
        throw std::runtime_error("the block that guesses ahead is not one this engine runs; --no-draft loads "
                                 "the model without it");
}

void Qwen4::load_geometry() {
    load_shape();
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };
    if (opt_.batch > 0 && opt_.kv_host) throw std::runtime_error("--kv-host takes one sequence (no --batch)");
    n_head_ = shape_i("attention.head_count");
    n_kv_ = shape_i("attention.head_count_kv");
    head_dim_ = shape_i("attention.key_length");
    const MetaValue* rot = find("rope.dimension_count");
    n_rot_ = rot ? (int) rot->u : head_dim_;
    s_dim_ = shape_i("ssm.state_size");
    k_heads_ = shape_i("ssm.group_count");
    v_heads_ = shape_i("ssm.time_step_rank");
    d_inner_ = shape_i("ssm.inner_size");
    conv_dim_ = 2 * k_heads_ * s_dim_ + d_inner_;
    hc_ = shape_i("hyper_connection.count");
    lr_ = shape_i("hyper_connection.low_rank");
    idx_heads_ = shape_i("attention.indexer.head_count");
    idx_dim_ = shape_i("attention.indexer.key_length");
    idx_top_k_ = shape_i("attention.indexer.top_k");
    if (const MetaValue* cr = find("attention.compress_ratios"); cr && cr->type == MetaType::ARRAY)
        for (const MetaValue& v : cr->items)
            if (v.u > 0) kpool_ = (int) v.u;

    need(n_kv_ > 0 && n_head_ % n_kv_ == 0 && n_head_ / n_kv_ <= 8, "bad attention.head_count");
    need(head_dim_ == 256 && shape_i("attention.value_length") == head_dim_, "attention heads are not 256 values");
    need(n_rot_ > 0 && n_rot_ % 2 == 0 && n_rot_ <= idx_dim_, "bad rope.dimension_count");
    need(shape_i("ssm.conv_kernel") == kConv, "ssm.conv_kernel is not 4");
    need(s_dim_ > 0 && s_dim_ % 32 == 0 && s_dim_ <= 256, "ssm.state_size is not a multiple of 32 up to 256");
    need(k_heads_ > 0 && v_heads_ % k_heads_ == 0 && d_inner_ == v_heads_ * s_dim_, "bad ssm head counts");
    need(hc_ > 1 && lr_ > 0, "bad hyper_connection");
    need(idx_heads_ == 4 && idx_dim_ == 128, "the QSA indexer is not 4 heads of 128");
    need(kpool_ > 1 && idx_top_k_ % kpool_ == 0, "the QSA blocks do not divide indexer.top_k");

    const MetaValue* sec = find("rope.dimension_sections");
    need(sec && sec->type == MetaType::ARRAY && sec->items.size() >= 3, "no rope.dimension_sections");
    int sections[4] = {}, covered = 0;
    for (size_t i = 0; i < 4 && i < sec->items.size(); ++i) covered += sections[i] = (int) sec->items[i].u;
    need(covered > 0, "empty rope.dimension_sections");
    for (int pair = 0; pair < n_rot_ / 2; ++pair) {
        const int s = pair % covered;
        need(s < 3 * sections[s % 3], "the rotary embedding leaves pairs to an axis text has no position on");
    }
    sections_ = covered;
    theta_scale_ = std::pow(shape_f("rope.freq_base"), -2.f / (float) n_rot_);

    // the n-gram embedding
    if (const MetaValue* pl = find("ple.layers"); pl && pl->type == MetaType::ARRAY && !pl->items.empty()) {
        need(pl->items.size() == 1, "more than one PLE layer");
        ple_layer_ = (int) pl->items[0].u;
        ngram_ = shape_i("ple.ngram_size");
        per_gram_ = shape_i("ple.heads_per_ngram");
        ple_taps_ = shape_i("ple.conv_kernel");
        ple_eos_ = shape_i("ple.eos_token_id");
        const MetaValue* img = find("ple.image_token_id");
        ple_img_ = img && img->u ? (int32_t) img->u : ple_eos_;
        ple_dim_ = shape_i("embedding_length_per_layer_input");
        ple_heads_ = (ngram_ - 1) * per_gram_;
        need(ngram_ >= 2 && ngram_ <= 8 && ple_heads_ > 0 && ple_heads_ <= 64, "bad PLE n-gram shape");
        need(ple_heads_ * ple_dim_ == n_embd_, "the PLE rows do not make a token's embedding");
        need((ple_taps_ - 1) * ngram_ == 9, "the PLE convolution is not 4 taps 3 apart");
        const MetaValue* mult = find("ple.layer_multipliers");
        const MetaValue* off = find("ple.head_offsets");
        const MetaValue* voc = find("ple.head_vocab_sizes");
        need(mult && mult->items.size() >= (size_t) ngram_ && off && off->items.size() >= (size_t) ple_heads_ && voc &&
                 voc->items.size() >= (size_t) ple_heads_,
             "the PLE hash constants are missing");
        for (int j = 0; j < ngram_; ++j) ple_mult_[(size_t) j] = mult->items[(size_t) j].u;
        ple_off_.resize((size_t) ple_heads_);
        ple_voc_.resize((size_t) ple_heads_);
        for (int h = 0; h < ple_heads_; ++h) {
            ple_off_[(size_t) h] = off->items[(size_t) h].u;
            ple_voc_[(size_t) h] = voc->items[(size_t) h].u;
            need(ple_voc_[(size_t) h] > 0, "a PLE head has no rows");
        }
        // The override is a single GGUF, which can carry split metadata from a numbered model shard.
        if (!opt_.ple_table.empty()) ple_file_ = std::make_unique<GgufFile>(opt_.ple_table);
        const TensorInfo* t = ple_file_ ? ple_file_->find("per_layer_token_embd.weight")
                                        : gg_->find("per_layer_token_embd.weight");
        if (ple_file_ && !t) throw std::runtime_error(opt_.ple_table + " has no per_layer_token_embd.weight");
        need(t && t->shape.size() == 2 && (int64_t) t->shape[0] == ple_dim_, "no per_layer_token_embd.weight");
        const ggml_type_traits* tt = ggml_get_type_traits((ggml_type) t->type);
        need(tt && tt->to_float && ple_dim_ % tt->blck_size == 0, "per_layer_token_embd.weight is of a type ggml cannot read");
        ple_type_ = t->type;
        ple_rows_ = t->shape[1];
        ple_row_ = ggml_row_size((ggml_type) t->type, ple_dim_);
        if (ple_file_) {
            const uint64_t start = ple_file_->data_start(), size = ple_file_->file_size();
            if (start > size || t->offset > size - start || ple_rows_ > (size - start - t->offset) / ple_row_)
                throw std::runtime_error(opt_.ple_table + ": per_layer_token_embd.weight does not fit its file");
            ple_offset_ = start + t->offset;
            ple_tab_ = ple_file_->tensor_data(*t);
            std::fprintf(stderr, "strata-poly: qwen4exp: the n-gram table from %s (%s, %llu rows)\n",
                         opt_.ple_table.c_str(), ggml_type_name((ggml_type) t->type), (unsigned long long) ple_rows_);
        } else {
            ple_tab_ = home(*t).data(*t);
        }
        for (int h = 0; h < ple_heads_; ++h)
            need(ple_off_[(size_t) h] + ple_voc_[(size_t) h] <= ple_rows_, "a PLE head is past the table's end");
    }

    // the cached experts' wide slot launches (kernels::native_mmvq_slots_wide; upstream 316008cc7 turns its
    // lane_slots_ on for Qwen4): the same bits, measured faster here.  STRATA_SLOTS_WARP=0 keeps them off.
    if (!std::getenv("STRATA_SLOTS_WARP")) kernels::native_mmvq_set_slots_wide(1);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    // In a prompt's read of several calls, a call's row tables go to the card by a kernel, not behind the experts'
    // copies, as Inkling 2's do upstream (kernel_tables_; upstream f674f9fd4): the same tables reach the same
    // buffers.  STRATA_QWEN4_KERNEL_TABLES=0 turns it off.
    {
        const char* v = std::getenv("STRATA_QWEN4_KERNEL_TABLES");
        kernel_tables_ = !(v && v[0] == '0');
    }
    // The staging ring with its stager thread (--stage-ring, Options::stage_ring), for a lone call too with the
    // narrow buffer's own rounds (STRATA_POLY_STAGE_RING_SMALL=2), and streaming stores into the pinned staging
    // buffers (STRATA_POLY_STREAM_STAGE): the same bits as without them, measured faster on every prompt here
    // (par/qwen4-prompt.md).  --stage-ring 0 / STRATA_POLY_STAGE_RING=0, STRATA_POLY_STAGE_RING_SMALL=0 and
    // STRATA_POLY_STREAM_STAGE=0 turn them off.
    ring_default_ = true;
    ring_small_ = 2;
    if (!std::getenv("STRATA_POLY_STREAM_STAGE")) stream_stage_ = stage_copy_streaming_available();
#endif
    // this architecture puts no limit on a SwiGLU's inputs
    clamp_exp_.assign((size_t) n_layer_ + 1, INFINITY);
    clamp_shexp_ = clamp_exp_;
}

void Qwen4::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };
    auto has = [&](const char* n) { return tensor(il, n) != nullptr; };
    const int hcw = hc_ * n_embd_;
    if (il == 0) {   // the output's shortlist: decided before load() uploads the output matrix (output_in_vram())
        const char* hs = std::getenv("Q4_HEAD");
        const TensorInfo* head = gg_->find("output.weight");
        head_short_ = !(hs && std::atoi(hs) == 0) && head && ink_rescore_supported((int) head->type) &&
                      (head->type != GGML_TYPE_Q6_K || n_embd_ % 256 == 0);
        if (head_short_) {
            out_q4_ = upload(head, "output.weight", n_embd_, n_vocab_, kGuessMat);
            if (dense_ && !head_host_) {   // the Q8_0 matrix in pinned host memory, once: the bus reads its rows
                const size_t bytes = home(*head).payload(*head);
                ck(cudaHostAlloc(&head_host_, bytes, cudaHostAllocMapped), "the output matrix in host memory");
                std::memcpy(head_host_, home(*head).data(*head), bytes);
                void* dev = nullptr;
                ck(cudaHostGetDevicePointer(&dev, head_host_, 0), "the output matrix's card address");
                head_dev_ = dev;
            }
        }
    }
    auto mixer = [&](const char* norm, const char* down, const char* up, bool inject) {
        Hc h;
        h.norm = f32(norm, hcw);
        h.down = mat(down, hcw, lr_ + (inject ? hc_ : 0));
        h.up = mat(up, lr_, hcw);
        return h;
    };
    if (!has("hc_attn_down_inject.weight"))
        throw std::runtime_error(blk(il, "hc_attn_down_inject.weight") + " is missing (a file with hc_attn_down and "
                                 "hc_attn_inject apart is not supported)");
    B.hc_attn = mixer("hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight", true);
    B.hc_ffn = mixer("hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight", true);

    B.gdn = has("attn_qkv_gate.weight") || has("attn_qkv.weight");
    B.ple = il == ple_layer_;
    if (B.gdn) {
        if (has("attn_qkv_gate.weight")) {
            const Dev qkvz = mat("attn_qkv_gate.weight", n_embd_, conv_dim_ + d_inner_);
            B.wqkvz = qkvz;
            B.wqkv = rows_of(qkvz, 0, conv_dim_);
            B.wz = rows_of(qkvz, conv_dim_, d_inner_);
        } else {
            B.wqkv = mat("attn_qkv.weight", n_embd_, conv_dim_);
            B.wz = mat("attn_gate.weight", n_embd_, d_inner_);
        }
        B.conv = f32("ssm_conv1d.weight", kConv, conv_dim_);
        B.dt = f32("ssm_dt.bias", v_heads_);
        B.a = f32("ssm_a", v_heads_);   // -exp(A_log), as llama.cpp's converter stores it
        if (has("ssm_beta_alpha.weight")) {
            const Dev ba = mat("ssm_beta_alpha.weight", n_embd_, 2 * v_heads_);
            B.wba = ba;
            B.beta = rows_of(ba, 0, v_heads_);
            B.alpha = rows_of(ba, v_heads_, v_heads_);
        } else {
            B.beta = mat("ssm_beta.weight", n_embd_, v_heads_);
            B.alpha = mat("ssm_alpha.weight", n_embd_, v_heads_);
        }
        B.o_norm = f32("ssm_norm.weight", s_dim_);
        B.wo = mat("ssm_out.weight", d_inner_, n_embd_);
        ++n_gdn_;
    } else {
        // the query projection gives every head its query and then the gate of its output
        B.wq = mat("attn_q.weight", n_embd_, (int64_t) 2 * n_head_ * head_dim_);
        B.wk = mat("attn_k.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
        B.wv = mat("attn_v.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
        B.q_norm = f32("attn_q_norm.weight", head_dim_);
        B.k_norm = f32("attn_k_norm.weight", head_dim_);
        B.wo = mat("attn_output.weight", (int64_t) n_head_ * head_dim_, n_embd_);
        B.iq = mat("indexer.q_proj.weight", n_embd_, (int64_t) idx_heads_ * idx_dim_);
        B.ik = mat("indexer.k_proj.weight", n_embd_, idx_dim_);
        B.iq_norm = f32("indexer.q_norm.weight", idx_dim_);
        B.ik_norm = f32("indexer.k_norm.weight", idx_dim_);
        ++n_attn_;
    }
    if (B.ple) {
        if (!B.gdn) throw std::runtime_error("the PLE layer is not a recurrent layer");
        B.ple_key = mat("ple_key.weight", (int64_t) ple_heads_ * ple_dim_, hcw);
        B.ple_value = mat("ple_value.weight", (int64_t) ple_heads_ * ple_dim_, n_embd_);
        B.ple_nk = f32("ple_norm_key.weight", hcw);
        B.ple_nq = f32("ple_norm_query.weight", hcw);
        B.ple_nc = f32("ple_norm_conv.weight", hcw);
        B.ple_conv = f32("ple_conv1d.weight", ple_taps_, hcw);
        ++n_ple_;
    }
    // A layer's launches are the same for every token (the attention's read the position on the card, and are
    // recorded again for each size of the context, head_key()), but the PLE layer's, which read the rows the host
    // gathers: those launch as they go.
    L.fixed = !B.ple;
    load_moe(il);
    B.sh_gate_inp = f32("ffn_gate_inp_shexp.weight", n_embd_);
    if (il == n_layer_ - 1) {   // the output's mixer, the model's output norm
        auto top = [&](const char* n, int64_t a, int64_t b, Want w) { return upload(gg_->find(n), n, a, b, w); };
        out_hc_.norm = top("output_hc_norm.weight", hcw, 1, kF32);
        out_hc_.down = top("output_hc_down.weight", hcw, lr_, kAnyMat);
        out_hc_.up = top("output_hc_up.weight", lr_, hcw, kAnyMat);
    }
}

size_t Qwen4::recurrent_floats() const {
    return size_t(n_gdn_) * (size_t(3) * conv_dim_ + size_t(v_heads_) * s_dim_ * s_dim_) +
           size_t(n_ple_) * (size_t(ple_taps_ - 1) * ngram_ * hc_ * n_embd_);
}

int Qwen4::widest() const {
    return std::max({d_inner_, n_head_ * head_dim_, hc_ * n_embd_, ple_heads_ * ple_dim_, idx_heads_ * idx_dim_});
}

size_t Qwen4::fp4_row() const { return kv_nvfp4_row_bytes(n_kv_, head_dim_); }

// The attention layers' caches, the indexer's blocks and ring, and each recurrent layer's convolution and
// delta-rule state (and the PLE layer's convolution history behind it) in state_.
void Qwen4::alloc_caches() {
    const size_t past_n = size_t(3) * conv_dim_, s_n = size_t(v_heads_) * s_dim_ * s_dim_;
    const size_t hist_n = size_t(ple_taps_ - 1) * ngram_ * hc_ * n_embd_;
    ring_ = rows_ + kpool_;
    const size_t ring_n = (size_t) ring_ * idx_dim_;
    uint16_t* ring = (uint16_t*) seq_alloc(std::max<size_t>(1, (size_t) n_attn_ * ring_n) * sizeof(uint16_t),
                                           "the indexer's ring");
    dense_last_ = idx_top_k_ + kpool_ - 2;
    // Q4_DENSE=1 (a check): every token attends to every row, as if the indexer picked them all
    if (const char* v = std::getenv("Q4_DENSE"); v && std::atoi(v) == 1) dense_last_ = opt_.max_context;
    const size_t row = (size_t) n_kv_ * head_dim_;
    // The draft block's attention within its last mtp_window_ rows (Q4_MTP_WINDOW, a multiple of kpool from
    // idx_top_k up; 0: all of them, as llama.cpp's MTP context keeps): its caches are then a ring of that many rows
    // and kRingSlack more, so that a rewind of up to kRingSlack positions finds the rows before it, instead of a row
    // a position of the whole context.  A guess is checked by the model, so the window changes the guesses only.
    mtp_window_ = 0;
    if (const char* v = std::getenv("Q4_MTP_WINDOW"); v && draft_ && dense_last_ < opt_.max_context)
        mtp_window_ = std::max(0, std::atoi(v));
    if (mtp_window_ > 0) {
        mtp_window_ = std::max(mtp_window_ / kpool_ * kpool_, idx_top_k_);
        if ((int64_t) mtp_window_ + kRingSlack >= opt_.max_context) mtp_window_ = 0;
    }
    if (fp4()) {   // the readers' shape: heads of 256, at most 8 query heads a key head (q4_sel_attend)
        if (head_dim_ != 256 || n_head_ % n_kv_ != 0 || n_head_ / n_kv_ > 8 || kpool_ != 4)
            throw std::runtime_error("--kv nvfp4 takes heads of 256 values, 8 query heads a key head at most and "
                                     "blocks of 4 (this is not Qwen4-35B's geometry)");
        if (dense_last_ >= opt_.max_context) throw std::runtime_error("--kv nvfp4 does not take Q4_DENSE=1");
    }
    const size_t row4 = fp4_row();
    host_next_ = 0;
    float* st = state_;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        if (B.gdn) {
            B.past = st;
            st += past_n;
            B.s = st;
            st += s_n;
            if (B.ple) {
                B.hist = st;
                st += hist_n;
            }
            continue;
        }
        B.kv_ring = il == n_layer_ && mtp_window_ > 0 ? mtp_window_ + kRingSlack : 0;
        const size_t R = (size_t) B.kv_ring;
        B.host = opt_.kv_host && il < n_layer_;
        if (B.host && !q8() && !fp4()) throw std::runtime_error("--kv-host takes --kv q8_0 or nvfp4");
        // a cache of a row a position, or the ring's rows
        const auto cache = [&](size_t bytes, int per) {
            return R ? seq_alloc(R / (size_t) per * bytes, "the draft block's ring") : kv_alloc(bytes, per);
        };
        if (B.host) {   // --kv-host: the rows in pinned host memory, the indexer's keys in VRAM below
            if (fp4()) {
                B.k_fp4 = (uint8_t*) host_kv_alloc(row4);
                B.v_fp4 = (uint8_t*) host_kv_alloc(row4);
            } else {
                B.k_codes = (int8_t*) host_kv_alloc(row);
                B.k_scales = (uint16_t*) host_kv_alloc(row / 32 * sizeof(uint16_t));
                B.v_codes = (int8_t*) host_kv_alloc(row);
                B.v_scales = (uint16_t*) host_kv_alloc(row / 32 * sizeof(uint16_t));
            }
            if (!B.hc.slot_of) {   // the VRAM cache and mirror, once: they are the engine's, not a sequence's
                if (dense_last_ >= opt_.max_context) throw std::runtime_error("--kv-host does not take Q4_DENSE=1");
                const char* sv = std::getenv("Q4_HOST_SLOTS");
                Q4HostCache& c = B.hc;
                c.tails = std::max(8, opt_.window);
                c.slots = std::max(sv ? std::atoi(sv) : 8192, c.tails * (idx_top_k_ / kpool_));
                const size_t nb = (size_t) opt_.max_context / kpool_ + 1, cells = (size_t) (c.slots + c.tails) * kpool_;
                const auto ints = [&](size_t n, int v) {
                    int32_t* p = (int32_t*) dmalloc(n * sizeof(int32_t), "--kv-host block cache");
                    ck(cudaMemset(p, v, n * sizeof(int32_t)), "--kv-host block cache");
                    return p;
                };
                c.slot_of = ints(nb, -1);
                c.want = ints(nb, -1);
                c.owner = ints((size_t) c.slots, -1);
                c.stamp = ints((size_t) c.slots, 0);
                c.misses = ints((size_t) c.tails * (idx_top_k_ / kpool_), 0);
                c.ctr = (uint32_t*) ints(4, 0);
                const size_t m = (size_t) dense_last_ + 1;
                if (fp4()) {   // NVFP4 rows: codes and scales together, in kc/vc
                    c.kc = (int8_t*) dmalloc(cells * row4, "--kv-host block cache");
                    c.vc = (int8_t*) dmalloc(cells * row4, "--kv-host block cache");
                    B.m_kc = (int8_t*) dmalloc(m * row4, "--kv-host mirror");
                    B.m_vc = (int8_t*) dmalloc(m * row4, "--kv-host mirror");
                } else {
                    c.kc = (int8_t*) dmalloc(cells * row, "--kv-host block cache");
                    c.vc = (int8_t*) dmalloc(cells * row, "--kv-host block cache");
                    c.ks = (uint16_t*) dmalloc(cells * (row / 32) * sizeof(uint16_t), "--kv-host block cache");
                    c.vs = (uint16_t*) dmalloc(cells * (row / 32) * sizeof(uint16_t), "--kv-host block cache");
                    B.m_kc = (int8_t*) dmalloc(m * row, "--kv-host mirror");
                    B.m_vc = (int8_t*) dmalloc(m * row, "--kv-host mirror");
                    B.m_ks = (uint16_t*) dmalloc(m * (row / 32) * sizeof(uint16_t), "--kv-host mirror");
                    B.m_vs = (uint16_t*) dmalloc(m * (row / 32) * sizeof(uint16_t), "--kv-host mirror");
                }
                if (const char* zc = std::getenv("Q4_HOST_ZC")) host_zc_ = std::atoi(zc) == 1;
            }
        } else if (fp4()) {
            B.k_fp4 = (uint8_t*) cache(row4, 1);
            B.v_fp4 = (uint8_t*) cache(row4, 1);
        } else if (q8()) {
            B.k_codes = (int8_t*) cache(row, 1);
            B.k_scales = (uint16_t*) cache(row / 32 * sizeof(uint16_t), 1);
            B.v_codes = (int8_t*) cache(row, 1);
            B.v_scales = (uint16_t*) cache(row / 32 * sizeof(uint16_t), 1);
        } else {
            B.keys = (uint16_t*) cache(row * sizeof(uint16_t), 1);
            B.vals = (uint16_t*) cache(row * sizeof(uint16_t), 1);
        }
        B.pool = (uint16_t*) cache((size_t) idx_dim_ * sizeof(uint16_t), kpool_);
        B.ring = ring;
        ring += ring_n;
    }
    if (opt_.kv_host && opt_.batch > 0) throw std::runtime_error("--kv-host takes one sequence (no --batch)");
    if (opt_.kv_host && host_next_ == host_kv_.size() && !host_kv_.empty() && again_ == SIZE_MAX)
        std::fprintf(stderr, "strata-poly: qwen4exp: --kv-host: %d QSA layers' %s K/V in pinned host RAM (%.2f GiB "
                     "at %d tokens, pinned as the conversation grows); the indexer's keys in VRAM; VRAM block cache %d blocks a layer%s\n",
                     (int) host_kv_.size() / (fp4() ? 2 : 4), fp4() ? "nvfp4" : "q8_0", host_kv_bytes() / 1073741824.0,
                     opt_.max_context,
                     [&] { for (const Block& b : blocks_) if (b.hc.slots) return b.hc.slots; return 0; }(),
                     host_zc_ ? " (Q4_HOST_ZC=1: not used)" : "");
    if (mtp_window_ > 0 && again_ == SIZE_MAX && bound_ == 0)
        std::fprintf(stderr, "strata-poly: qwen4exp: MTP attention window %d, ring %d rows\n",
                     mtp_window_, mtp_window_ + kRingSlack);
    const size_t att_ctx = (size_t) std::min(opt_.max_context, dense_last_ + 1);
    chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * att_ctx), 1, (size_t) rows_);
    score_stride_ = opt_.max_context / kpool_ + 1;
    score_rows_ = (int) std::clamp<size_t>(kIdxScoreBytes / ((size_t) score_stride_ * sizeof(float)), 1, (size_t) rows_);
    sel_stride_ = idx_top_k_ + kpool_;
    if (!sel_) {   // bind(): a call's scratch is every sequence's
        sel_ = (int32_t*) dmalloc((size_t) rows_ * sel_stride_ * sizeof(int32_t), "scratch");
        h_emb_ = (float*) hmalloc((size_t) rows_ * std::max(1, ple_heads_ * ple_dim_) * sizeof(float), "pinned memory");
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        ev_emb_ = ev;
        ck(cudaEventRecord(ev, cs(st_)), "cudaEventRecord");
        ple_idx_.resize((size_t) rows_ * std::max(1, ple_heads_));
    }
    // the bound sequence's host side (bind() calls this again for the sequence it takes)
    if (seq_host_.size() <= (size_t) bound_) seq_host_.resize((size_t) bound_ + 1);
    SeqHost& h = seq_host_[(size_t) bound_];
    if (h.toks.empty()) h.toks.assign((size_t) opt_.max_context, -1);
    toks_ = h.toks.data();
}

void Qwen4::copy_host_seq(int from, int to, int64_t pos) {
    if (from == to || (size_t) std::max(from, to) >= seq_host_.size()) return;
    const SeqHost& a = seq_host_[(size_t) from];
    SeqHost& b = seq_host_[(size_t) to];
    std::copy(a.toks.begin(), a.toks.begin() + std::min<int64_t>(pos, (int64_t) a.toks.size()), b.toks.begin());
    b.ring_top = a.ring_top;
}

void Qwen4::move_host_seq(int from, int to) {
    if (from == to) return;
    if (seq_host_.size() <= (size_t) std::max(from, to)) seq_host_.resize((size_t) std::max(from, to) + 1);
    seq_host_[(size_t) to] = std::move(seq_host_[(size_t) from]);
    seq_host_[(size_t) from] = SeqHost{};
}

// Per-token buffers hold rows_ tokens, row after row.  The recurrent layer's and the attention's buffers are used
// in separate phases of a layer on the same stream, so they share one region; the n-gram embedding, ahead of
// layer 1's mixer, works in the mixer's and the recurrent layer's buffers.
void Qwen4::assign_scratch() {
    const size_t n = (size_t) rows_, hcw = (size_t) hc_ * n_embd_;
    xh_ = fbuf(n * hcw);
    li_ = fbuf(n * (lr_ + hc_));
    lo_ = fbuf(n * lr_);
    gate_ = fbuf(n * hcw);
    inj_a_ = fbuf(n * hc_);
    inj_f_ = fbuf(n * hc_);
    if (const char* value = std::getenv("Q4_HC_FUSE")) hc_fused_ = std::atoi(value) == 1;
    if (const char* value = std::getenv("Q4_FUSE_GDN")) fuse_gdn_ = std::atoi(value) == 1;
    if (const char* value = std::getenv("Q4_FUSE_STATE")) fuse_state_ = std::max(0, std::atoi(value));
    if (const char* value = std::getenv("Q4_FUSE_Q8")) fuse_q8_ = std::atoi(value) == 1;
    if (const char* value = std::getenv("Q4_FUSE_HC")) fuse_hc_ = std::atoi(value) == 1;
    // The fused launches' scratch is sized for the few tokens they take and allocated whether they are on or not,
    // so that switching them leaves the same room for experts (the same placement: an A/B of the same bits).
    const size_t few = std::min<size_t>(n, kStageRows);
    const int widest_q8 = std::max({d_inner_, n_head_ * head_dim_, n_ff_shexp_});
    gq_ = fbuf(kernels::native_q8_1_bytes(widest_q8) * few / sizeof(float) + 1);
    if (!hc_fused_) xhq_ = fbuf(kernels::native_q8_1_bytes((int) hcw) * std::min<size_t>(n, 8) / sizeof(float) + 1);
    if (scratch_ && !hc_cnt_) {
        const size_t bytes = (size_t) (n_embd_ / 32 + 1) * sizeof(unsigned);
        hc_cnt_ = (unsigned*) dmalloc(bytes, "the mixer's counters");
        ck(cudaMemset(hc_cnt_, 0, bytes), "the mixer's counters");
    }
    if (hc_fused_) {
        xhq_ = fbuf(kernels::native_q8_1_bytes((int) hcw) * n / sizeof(float) + 1);
        loq_ = fbuf(kernels::native_q8_1_bytes(lr_) * n / sizeof(float) + 1);
    }

    const size_t heads = n * n_head_ * head_dim_, kv = n * n_kv_ * head_dim_;
    const size_t rec = n * (2 * (size_t) conv_dim_ + 2 * (size_t) d_inner_ + 2 * (size_t) v_heads_);
    const size_t work = rows_ >= kStageRows ? heads + heads / 2 + 1 + 3 * n * n_head_ : 0;
    const size_t att = 2 * heads + heads + 3 * kv + heads + work;
    // the fused decode's own layout of the same region: qkv|z rows, the conv's output, the gated output,
    // beta|alpha rows, decay and share
    // (decode only, n < 16: within rec for any rows_ above 16)
    const size_t rec_fused = std::min<size_t>(n, 16) * (2 * (size_t) conv_dim_ + 2 * (size_t) d_inner_ + 4 * (size_t) v_heads_);
    float* shared = fbuf(std::max({rec, rec_fused, att}));
    auto at = [&](size_t& off, size_t count) {
        float* p = shared ? shared + off : nullptr;
        off += count;
        return p;
    };
    size_t o = 0;
    proj_ = at(o, n * conv_dim_);
    qkv_ = at(o, n * conv_dim_);
    z_ = at(o, n * d_inner_);
    gated_ = at(o, n * d_inner_);
    alpha_ = at(o, n * v_heads_);
    beta_ = at(o, n * v_heads_);
    {
        o = 0;
        const size_t m = std::min<size_t>(n, 16);
        fpz_ = at(o, m * (conv_dim_ + d_inner_));
        fqkv_ = at(o, m * conv_dim_);
        fgated_ = at(o, m * d_inner_);
        fba_ = at(o, m * 2 * v_heads_);
        fdec_ = at(o, m * v_heads_);
        fshr_ = at(o, m * v_heads_);
    }
    o = 0;
    qg_ = at(o, 2 * heads);
    q_ = at(o, heads);
    kraw_ = at(o, kv);
    k_ = at(o, kv);
    v_ = at(o, kv);
    att_ = at(o, heads);
    awork_ = work ? at(o, work) : nullptr;

    const size_t att_ctx = (size_t) std::min(opt_.max_context, dense_last_ + 1);
    score_ = fbuf((size_t) chunk_ * n_head_ * att_ctx);
    if (rows_ >= kStageRows && q8()) {
        work_halves_ = kQ8WorkRows * (size_t) n_kv_ * head_dim_;
        q8w_ = fbuf((2 * work_halves_ + 1) / 2);
    }
    sg_ = fbuf(n);
    iqr_ = fbuf(n * idx_heads_ * idx_dim_);
    iq_ = fbuf(n * idx_heads_ * idx_dim_);
    ikr_ = fbuf(n * idx_dim_);
    iscore_ = fbuf((size_t) score_rows_ * score_stride_);
    part_ = fbuf(q4_sel_part_floats(kSplitTokens, n_head_, kSplits, head_dim_));
    if (head_short_ && !head_ids_ && scratch_) {
        // a window's rows, or step()'s (two a sequence with guesses)
        head_rows_ = std::max({opt_.window, 8, (opt_.batch_mtp ? 2 : 1) * (opt_.batch + 1)});
        const size_t r = (size_t) head_rows_;
        head_ids_ = (int*) dmalloc(r * kHeadTop * sizeof(int), "the output's shortlist");
        head_count_ = (int*) dmalloc(r * sizeof(int), "the output's shortlist");
        const std::vector<int> top(r, kHeadTop);   // every row rescores kHeadTop tokens
        ck(cudaMemcpy(head_count_, top.data(), r * sizeof(int), cudaMemcpyHostToDevice), "the output's shortlist");
        if (const char* hc = std::getenv("Q4_HEAD_CHECK"); hc && std::atoi(hc) == 1)
            head_exact_ = (float*) dmalloc(r * (size_t) n_vocab_ * sizeof(float), "head check");
    }
    emb_ = fbuf(n * std::max(1, ple_heads_ * ple_dim_));
    const char* tiles_env = std::getenv("Q4_TILES");
    if (rows_ >= kStageRows && !tmask_ && scratch_ && !(tiles_env && std::atoi(tiles_env) == 0)) {
        const int tiles = (rows_ + q4_tile_tokens() - 1) / q4_tile_tokens();
        tmask_bytes_ = q4_tile_mask_bytes(rows_, opt_.max_context, kpool_);
        tmask_ = (unsigned char*) dmalloc(tmask_bytes_, "the sparse attention's tiles");
        tlist_ = (int32_t*) dmalloc((size_t) tiles * q4_tile_list_stride(idx_top_k_ / kpool_) * sizeof(int32_t),
                                    "the sparse attention's tiles");
        tcount_ = (int*) dmalloc((size_t) tiles * sizeof(int), "the sparse attention's tiles");
    }
}

// The hyper-connection mixer of n tokens' streams r: their gated mean into out (n_embd a token), and the scatter
// logits of the block's output into inject (hc a token) when the mixer has them.  With post_x, the block before it
// is first added to the streams (q4_hc_post: r += post_x * 2 sigmoid(post_inject)); with out_q8, out's Q8_1 blocks
// are written there too.  Five launches: the norm, the low-rank down and up products each with its input's Q8_1
// made by the kernel before it, and the gated mean. Q4_HC_FUSE=1 enables these fused launches.
void Qwen4::hc_mix(const Hc& h, float* r, float* out, float* inject, int n, const float* post_x,
                   const float* post_inject, void* out_q8) {
    const int extra = inject ? hc_ : 0;
    // Q4_FUSE_HC (1 to 8 tokens, Q8_0 mixers): the norm with its Q8_1, the down product with lo/inject, the up
    // product with the gated mean (and its Q8_1): ported from upstream 316008cc7's q4_gr_down_silu_quant and
    // q4_gr_up_gate_mean_quant, transcribing our own Q8_0 product so the bits stay lin()'s.
    const int hcw = hc_ * n_embd_;
    if (fuse_hc_ && hc_cnt_ && xhq_ && n >= 1 && n <= 8 && h.down.type == 8 && h.up.type == 8 && h.down.scale == 1.0f &&
        h.up.scale == 1.0f && hcw % 1024 == 0 && lr_ % 32 == 0 && lr_ <= 256 && n_embd_ % 32 == 0) {
        q4_hc_post_norm_q8(post_x, post_inject, r, fp(h.norm), xh_, xhq_, n_embd_, hc_, n, rms_eps_, st_);
        if (!q4_hc_down_lo(h.down.p, xhq_, lo_, inject, hcw, lr_, extra, hc_, n, st_) ||
            !q4_hc_up_mean(h.up.p, lo_, xh_, out, out_q8, hc_cnt_, n_embd_, hc_, lr_, n, st_))
            throw std::logic_error("qwen4exp: the fused mixer refused a shape it was checked for");
        return;
    }
    if (!hc_fused_) {
        if (post_x) q4_hc_post(post_x, post_inject, r, n_embd_, hc_, n, st_);
        q4_hc_norm(r, fp(h.norm), xh_, n_embd_, hc_, n, rms_eps_, st_);
        lin(h.down, xh_, li_, n);
        q4_hc_lo(li_, lo_, inject, lr_, extra, hc_, n, st_);
        lin(h.up, lo_, gate_, n);
        q4_hc_mean(xh_, gate_, out, n_embd_, hc_, n, st_);
        if (out_q8) kernels::native_quantize_q8_1(out, out_q8, n_embd_ * n, 1, st_);
        return;
    }
    q4_hc_post_norm_q8(post_x, post_inject, r, fp(h.norm), xh_, xhq_, n_embd_, hc_, n, rms_eps_, st_);
    lin(h.down, xh_, li_, n, xhq_);
    q4_hc_lo_q8(li_, lo_, loq_, inject, lr_, extra, hc_, n, st_);
    lin(h.up, lo_, gate_, n, loq_);
    if (out_q8) q4_hc_mean_q8(xh_, gate_, out, out_q8, n_embd_, hc_, n, st_);
    else q4_hc_mean(xh_, gate_, out, n_embd_, hc_, n, st_);
}

// The token the n-gram hash reads at a row: a picture's row hashes as the image token.
int32_t Qwen4::ple_token(int64_t row) const { return toks_[(size_t) row]; }

Qwen4::Qwen4() = default;
Qwen4::~Qwen4() {
    if (ple_io_) {   // the reads' report; then the reader stops (its last reads land) before their buffers go
        const strata::ngram::ReaderStats s = ple_io_->snapshot();
        std::fprintf(stderr,
                     "strata-poly: qwen4exp: n-gram rows: %llu asked, %llu from the row cache, %llu SSD reads (p50 %.0f, "
                     "p99 %.0f us), %llu keep-alive reads; decode calls %llu waited %.2f ms in all (%llu over 50 us); "
                     "read ahead %llu tokens, %llu taken; prompt calls waited %.1f ms%s\n",
                     (unsigned long long) s.requests, (unsigned long long) s.cache_hits, (unsigned long long) s.reads,
                     s.percentile(0.5), s.percentile(0.99), (unsigned long long) s.keepalive_reads,
                     (unsigned long long) ple_dec_calls_, ple_wait_us_ / 1000.0, (unsigned long long) ple_waits_,
                     (unsigned long long) ple_ahead_n_, (unsigned long long) ple_ahead_used_, ple_prompt_wait_us_ / 1000.0,
                     ple_check_fd_ >= 0 ? ("; checked " + std::to_string(ple_checked_) + " rows against the file, " +
                                           std::to_string(ple_check_bad_) + " differ").c_str() : "");
        if (ple_check_fd_ >= 0) ::close(ple_check_fd_);
        ple_io_->close();
    }
    if (head_host_) cudaFreeHost(head_host_);
    if (axes_.dev) cudaFree(axes_.dev);
    if (pool_axes_.dev) cudaFree(pool_axes_.dev);
    for (HostKv& h : host_kv_) {
        if (h.pinned) cudaHostUnregister(h.base);
        munmap(h.base, h.reserved);
    }
}

// The n-gram table through O_DIRECT reads into a row cache (PleReader) unless Q4_PLE_IO=mmap.  Its 72-byte rows lie
// on random pages: read through the mapping, a session's pages took 0.4-4 GB of page cache (the CPU's experts' room)
// where the rows themselves are 7-86 MB.  The SSD is kept awake while rows are asked for: after a few ms idle its
// first read took 0.4-2 ms.
void Qwen4::after_load() {
    if (!ple_tab_) return;
    if (const char* io = std::getenv("Q4_PLE_IO"); io && std::strcmp(io, "mmap") == 0) {
        std::fprintf(stderr, "strata-poly: qwen4exp: the n-gram table is read through the mapping (Q4_PLE_IO=mmap)\n");
        return;
    }
    const std::string* path = &opt_.ple_table;
    uint64_t offset = ple_offset_;
    if (!ple_file_) {
        const auto [file, start] = gg_->place(ple_tab_);
        if (file < 0) {
            std::fprintf(stderr, "strata-poly: qwen4exp: the n-gram table's file is not found; read through the mapping\n");
            return;
        }
        path = &gg_->paths()[(size_t) file];
        offset = start;
    }
    uint64_t cache_rows = uint64_t(4) << 20;
    if (const char* v = std::getenv("Q4_PLE_CACHE_ROWS")) cache_rows = std::strtoull(v, nullptr, 10);
    auto rd = std::make_unique<strata::ngram::PleReader>();
    std::string err;
    if (!rd->open(*path, offset, ple_rows_, 256, cache_rows, err, true,
                  (uint32_t) ple_row_)) {
        std::fprintf(stderr, "strata-poly: qwen4exp: %s; the n-gram table is read through the mapping\n", err.c_str());
        return;
    }
    rd->set_keepalive(3.0, 2.0);
    ple_io_ = std::move(rd);
    // Q4_PLE_CHECK=1: every row a call gathers compared with the file's bytes, read again (buffered); the count of
    // rows that differ is in the exit line.  A check of the reader, the row cache and the reads ahead.
    if (const char* v = std::getenv("Q4_PLE_CHECK"); v && std::atoi(v) == 1) {
        ple_check_fd_ = ::open(path->c_str(), O_RDONLY | O_CLOEXEC);
        ple_check_off_ = offset;
    }
    if (ple_file_) {
        ple_file_.reset();
        ple_tab_ = nullptr;
    }
    for (PleRead& r : ple_reads_) {
        r.rows.resize((size_t) rows_ * ple_heads_);
        r.raw.resize((size_t) rows_ * ple_heads_ * ple_row_);
        r.src.resize((size_t) rows_);
    }
    if (const char* v = std::getenv("Q4_PLE_AHEAD")) ple_ahead_on_ = std::atoi(v) != 0;
    std::fprintf(stderr, "strata-poly: qwen4exp: n-gram rows read with O_DIRECT into a cache of %llu rows (%.0f MiB)\n",
                 (unsigned long long) cache_rows, (double) cache_rows * (double) ple_row_ / 1048576.0);
}

// The ple_heads_ table rows of the token `cur` at p: the hash of llm_graph_input_qwen4exp_ple::set_input over it and
// the ngram_ - 1 tokens before it, an EOS among them (or no token there) cutting it.  before(q): the token at q < p.
template <class Before>
void Qwen4::ple_rows_at(int64_t p, int32_t cur, const Before& before, int32_t* rows) const {
    int64_t ctx[8];
    ctx[0] = cur;
    bool cut = false;
    for (int s = 1; s < ngram_; ++s) {
        const int64_t at = p - s;
        const int32_t prev = cut || at < 0 ? -1 : before(at);
        cut = cut || prev < 0 || prev == ple_eos_;
        ctx[s] = cut ? ple_eos_ : prev;
    }
    for (int g = 2; g <= ngram_; ++g) {
        uint64_t mixed = (uint64_t) ctx[0] * ple_mult_[0];
        for (int j = 1; j < g; ++j) mixed ^= (uint64_t) ctx[j] * ple_mult_[(size_t) j];
        const int base = (g - 2) * per_gram_;
        for (int k = 0; k < per_gram_; ++k) {
            const int h = base + k;
            rows[h] = (int32_t) (mixed % ple_voc_[(size_t) h] + ple_off_[(size_t) h]);
        }
    }
}

// The table rows of n tokens from `pos` (ple_heads_ a token).  The tokens go into toks_ first: a later call's hash
// reads them.
void Qwen4::ple_hash(int64_t pos, const int32_t* tokens, int n, int32_t* rows) {
    for (int t = 0; t < n; ++t) toks_[(size_t) (pos + t)] = image_at(pos + t) ? ple_img_ : tokens[t];
    const auto before = [&](int64_t at) { return toks_[(size_t) at]; };
    for (int t = 0; t < n; ++t)
        ple_rows_at(pos + t, toks_[(size_t) (pos + t)], before, rows + (size_t) t * ple_heads_);
}

// The reads a buffer is waiting for, its own and the reads ahead it takes rows from: done once this returns.
void Qwen4::ple_settle(PleRead& r) {
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = true;
    if (r.ticket) {
        const strata::ngram::PleReader::Ticket t{r.ticket};
        r.ticket = 0;
        ok = ple_io_->collect(t, err);
    }
    for (int a = 0; ok && r.ahead_mask >> a; ++a)
        if ((r.ahead_mask >> a & 1u) && ple_ahead_[a].ticket) {
            const strata::ngram::PleReader::Ticket t{ple_ahead_[a].ticket};
            ple_ahead_[a].ticket = 0;
            ok = ple_io_->collect(t, err);
        }
    r.pending = false;
    if (!ok) throw std::runtime_error("the n-gram table: " + err);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    if (r.decode) {
        ple_wait_us_ += us;
        ple_waits_ += us > 50.0;
        ++ple_dec_calls_;
    } else {
        ple_prompt_wait_us_ += us;
    }
}

// The rows of n tokens from `pos` asked of the reader now, to be gathered when their layer runs (ple_gather()).
// A buffer still being read into is waited for first: its reads write into it.  A token whose rows were read ahead
// (ple_read_ahead(), the same rows: the same bytes, whichever read brought them) takes them from there.
void Qwen4::ple_issue(int64_t pos, const int32_t* tokens, int n) {
    if (!ple_io_ || n > rows_) return;
    PleRead& r = ple_reads_[ple_next_];
    ple_next_ ^= 1;
    if (r.pending) ple_settle(r);
    uint32_t* rows = r.rows.data();
    ple_hash(pos, tokens, n, (int32_t*) rows);
    r.pos = pos;
    r.n = n;
    r.seq = bound_;
    r.decode = read_at_ < 0 && n <= opt_.window;
    r.ahead_mask = 0;
    const size_t H = (size_t) ple_heads_;
    size_t k = 0;   // the tokens still to read, their rows moved to the front of `rows`
    for (int t = 0; t < n; ++t) {
        const uint32_t* want = rows + (size_t) t * H;
        int found = -1;
        for (int a = 0; a < kPleAhead && found < 0; ++a)
            if (ple_ahead_[a].pos == pos + t && std::memcmp(ple_ahead_[a].rows.data(), want, H * sizeof(uint32_t)) == 0)
                found = a;
        if (found >= 0) {
            r.src[(size_t) t] = ple_ahead_[found].raw.data();
            r.ahead_mask |= 1u << found;
            ++ple_ahead_used_;
            continue;
        }
        if (k != (size_t) t) std::memmove(rows + k * H, want, H * sizeof(uint32_t));
        r.src[(size_t) t] = r.raw.data() + k * H * ple_row_;
        ++k;
    }
    r.ticket = k ? ple_io_->issue(rows, k * H, r.raw.data()).id : 0;
    r.pending = true;
}

void Qwen4::call_start(int n) {
    if (ple_layer_ >= 0 && tok_ && runs(ple_layer_)) ple_issue(pos_, tok_, n);
}

// The rows of a verify window's token, asked for while the draft block guesses the tokens after it (draft_step()):
// by the time the window runs they are in, and its own read (ple_issue()) takes them.  The window's tokens come in
// order from its first, at pos(); the hash reads the ones before from the window, then from toks_.  Only which read
// brings a row changes; the rows are the window's own.  Q4_PLE_AHEAD=0 turns it off.
void Qwen4::ple_read_ahead(int32_t token, int64_t pos) {
    if (!ple_io_ || !ple_ahead_on_ || ple_layer_ < 0 || !runs(ple_layer_) || ple_heads_ > kPleAheadHeads) return;
    const int64_t i = pos - pos_;
    if (i < 0 || i >= kPleAhead) return;
    if (i == 0) {   // a new window: what the last one read ahead has been taken or is not wanted
        for (const PleRead& r : ple_reads_)
            if (r.pending && r.ahead_mask) return;   // still to be gathered (not in decode): leave them be
        std::string err;
        for (PleAhead& a : ple_ahead_) {
            if (a.ticket) {
                const strata::ngram::PleReader::Ticket t{a.ticket};
                a.ticket = 0;
                if (!ple_io_->collect(t, err)) return;   // the window's own read reports the error
            }
            a.pos = -1;
        }
    } else if (ple_ahead_[i - 1].pos != pos - 1 || ple_ahead_[i - 1].seq != bound_) {
        return;
    }
    PleAhead& a = ple_ahead_[i];
    if (a.ticket) return;   // (cannot be: a window's tokens come once each)
    a.tok = image_at(pos) ? ple_img_ : token;
    const auto before = [&](int64_t at) { return at >= pos_ ? ple_ahead_[at - pos_].tok : toks_[(size_t) at]; };
    if (a.rows.empty()) {
        a.rows.resize((size_t) ple_heads_);
        a.raw.resize((size_t) ple_heads_ * ple_row_);
    }
    ple_rows_at(pos, a.tok, before, (int32_t*) a.rows.data());
    a.pos = pos;
    a.seq = bound_;
    a.ticket = ple_io_->issue(a.rows.data(), (size_t) ple_heads_, a.raw.data()).id;
    ++ple_ahead_n_;
}

// The call's rows as floats into h_emb_ (pinned), once the card has read the last call's out of it.  A read that
// holds them (a window's, whose halves take its rows in turn) is used where it lies.
void Qwen4::ple_gather(int n) {
    const ggml_to_float_t to_float = ggml_get_type_traits((ggml_type) ple_type_)->to_float;
    const size_t row_f = (size_t) ple_heads_ * ple_dim_;
    if (ple_io_) {
        // The newest read that holds the rows first.  A window's first half (halves) lies inside the last window's
        // positions too, whose tokens after the ones taken were other guesses: their rows are not this call's.
        PleRead* r = nullptr;
        for (int q = 0; q < 2 && !r; ++q) {
            PleRead& c = ple_reads_[ple_next_ ^ 1 ^ q];
            if (c.seq == bound_ && c.pos >= 0 && c.pos <= pos_ && pos_ + n <= c.pos + c.n) r = &c;
        }
        if (!r) {   // not asked for yet: a read()'s first call, or a call that did not go through run()
            ple_issue(pos_, tok_, n);
            r = &ple_reads_[ple_next_ ^ 1];
        }
        const size_t skip = (size_t) (pos_ - r->pos);
        if (r->pending) ple_settle(*r);
        if (ple_check_fd_ >= 0) {   // Q4_PLE_CHECK: the rows against the file
            std::vector<uint8_t> want(ple_row_);
            std::vector<int32_t> ids((size_t) ple_heads_);
            const auto before = [&](int64_t at) { return toks_[(size_t) at]; };
            for (int t = 0; t < n; ++t) {
                ple_rows_at(pos_ + t, toks_[(size_t) (pos_ + t)], before, ids.data());
                for (int h = 0; h < ple_heads_; ++h) {
                    const uint64_t at = ple_check_off_ + (uint64_t) ids[(size_t) h] * ple_row_;
                    const bool ok = (uint64_t) ids[(size_t) h] < ple_rows_ &&
                                    ::pread(ple_check_fd_, want.data(), ple_row_, (off_t) at) == (ssize_t) ple_row_;
                    ++ple_checked_;
                    if (!ok || std::memcmp(want.data(), r->src[skip + (size_t) t] + (size_t) h * ple_row_, ple_row_))
                        ++ple_check_bad_;
                }
            }
        }
        ck(cudaEventSynchronize((cudaEvent_t) ev_emb_), "the n-gram rows");
        for (int t = 0; t < n; ++t)
            for (int h = 0; h < ple_heads_; ++h)
                to_float(r->src[skip + (size_t) t] + (size_t) h * ple_row_,
                         h_emb_ + (size_t) t * row_f + (size_t) h * ple_dim_, ple_dim_);
        // during a read of several calls the next call's rows are asked for now, while this call runs
        if (read_at_ >= 0 && pos_ + n == r->pos + r->n)
            for (const Call& c : calls_)
                if (read_at_ + c.at == pos_ + n) {
                    ple_issue(pos_ + n, tok_ + n, c.m);
                    break;
                }
        return;
    }
    ple_hash(pos_, tok_, n, ple_idx_.data());
    ck(cudaEventSynchronize((cudaEvent_t) ev_emb_), "the n-gram rows");
    for (int t = 0; t < n; ++t)
        for (int h = 0; h < ple_heads_; ++h)
            to_float(ple_tab_ + (size_t) ple_idx_[(size_t) t * ple_heads_ + h] * ple_row_,
                     h_emb_ + (size_t) t * row_f + (size_t) h * ple_dim_, ple_dim_);
}

// Layer 1's n-gram embedding: each token's ple_heads rows of the table, by a hash of it and the tokens before it
// (llm_graph_input_qwen4exp_ple::set_input), gathered on the host; then the gate of each stream and the causal
// convolution over the gated values, both added to the streams (build_ple).
void Qwen4::ple(Block& B, int n) {
    if (!tok_) throw std::logic_error("the PLE layer needs the call's tokens");
    if (rows_of_) ple_gather_rows(n);
    else ple_gather(n);
    const size_t row_f = (size_t) ple_heads_ * ple_dim_;
    ck(cudaMemcpyAsync(emb_, h_emb_, (size_t) n * row_f * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
       "the n-gram rows");
    ck(cudaEventRecord((cudaEvent_t) ev_emb_, cs(st_)), "the n-gram rows");
    const int hcw = hc_ * n_embd_;
    float *key = xh_, *value = proj_, *gated = gate_, *normed = qkv_;
    lin(B.ple_key, emb_, key, n);
    lin(B.ple_value, emb_, value, n);
    q4_ple_gate(key, r_, fp(B.ple_nk), fp(B.ple_nq), value, gated, n_embd_, hc_, n, rms_eps_, st_);
    q4_hc_norm(gated, fp(B.ple_nc), normed, n_embd_, hc_, n, rms_eps_, st_);
    if (rows_of_) {   // step(): each sequence's rows with its own convolution history
        for (int i = 0, m; i < n; i += m) {
            const int s = rows_of_[i].seq;
            m = i + 1 < n && rows_of_[i + 1].seq == s ? 2 : 1;
            float* snap = rows_of_[i].snap;
            const size_t c = (size_t) i * hcw;
            q4_ple_conv(normed + c, gated + c, seq_state(s, B.hist), fp(B.ple_conv), r_ + c, hcw, ple_taps_, ngram_, m,
                        st_, snap ? snap + (B.hist - state_) : nullptr, rec_n_, snap ? 1u : 0u);
        }
    } else {
        q4_ple_conv(normed, gated, B.hist, fp(B.ple_conv), r_, hcw, ple_taps_, ngram_, n, st_,
                    snap_bits_ ? snap_at_ + (B.hist - state_) : nullptr, rec_n_, snap_bits_);
    }
    dbg("ple", 1, r_, n_embd_);
}

// ple_gather() for step()'s rows: row i is token tok_[i] at rows_of_[i].pos of its own sequence, whose tokens the
// hash reads (a token and its guess: the guess's hash reads the token).  The rows are read and waited for here.
void Qwen4::ple_gather_rows(int n) {
    const ggml_to_float_t to_float = ggml_get_type_traits((ggml_type) ple_type_)->to_float;
    const size_t H = (size_t) ple_heads_, row_f = H * ple_dim_;
    int32_t* ids = ple_idx_.data();
    for (int i = 0; i < n; ++i) {
        const Row& r = rows_of_[i];
        int32_t* T = seq_host_[(size_t) r.seq].toks.data();
        T[(size_t) r.pos] = tok_[i];
        ple_rows_at(r.pos, tok_[i], [&](int64_t at) { return T[(size_t) at]; }, ids + (size_t) i * H);
    }
    const uint8_t* raw = nullptr;
    if (ple_io_) {
        PleRead& b = ple_rows_read_;
        if (b.raw.size() < (size_t) n * H * ple_row_) {
            b.rows.resize((size_t) rows_ * H);
            b.raw.resize((size_t) rows_ * H * ple_row_);
        }
        std::memcpy(b.rows.data(), ids, (size_t) n * H * sizeof(uint32_t));
        b.pos = -1;
        b.n = n;
        b.decode = true;
        b.ahead_mask = 0;
        b.ticket = ple_io_->issue(b.rows.data(), (size_t) n * H, b.raw.data()).id;
        b.pending = true;
        ple_settle(b);
        raw = b.raw.data();
    }
    ck(cudaEventSynchronize((cudaEvent_t) ev_emb_), "the n-gram rows");
    for (int t = 0; t < n; ++t)
        for (size_t h = 0; h < H; ++h) {
            const uint8_t* src = raw ? raw + ((size_t) t * H + h) * ple_row_
                                     : ple_tab_ + (size_t) ids[(size_t) t * H + h] * ple_row_;
            to_float(src, h_emb_ + (size_t) t * row_f + h * ple_dim_, ple_dim_);
        }
}

// The gated delta net, as Qwen3.5's with a sigmoid output gate.
void Qwen4::gdn(Block& B, int n) {
    if (rows_of_) return gdn_rows(B, n);
    // Q4_FUSE_GDN (a few tokens): 11 launches -> 6.  The qkv|z and beta|alpha products whole, the convolution with
    // the query/key norm and the gates in one launch, the state, and the output's norm and gate with its Q8_1 for
    // ssm_out (ported from upstream eb5ff835a's q4_gdn_decode_fused; the same arithmetic as the launches below).
    if (fuse_gdn_ && B.wqkvz.p && B.wba.p && s_dim_ == 128 && n < 16 && fpz_) {
        const size_t xs = (size_t) conv_dim_ + d_inner_;
        lin(B.wqkvz, xn_, fpz_, n, xq_);
        lin(B.wba, xn_, fba_, n, xq_);
        q4_gdn_conv_gates(fpz_, xs, fba_, fp(B.conv), B.past, fqkv_, fdec_, fshr_, fp(B.dt), fp(B.a), s_dim_, k_heads_,
                          v_heads_, n, rms_eps_, st_, snap_bits_ ? snap_at_ + (B.past - state_) : nullptr, rec_n_,
                          snap_bits_);
        gdn_state(fqkv_, fdec_, fshr_, B.s, fgated_, s_dim_, v_heads_, k_heads_, n, st_,
                  snap_bits_ ? snap_at_ + (B.s - state_) : nullptr, rec_n_, snap_bits_,
                  fuse_state_ > 0 ? fuse_state_ : 32, fuse_state_ > 0);
        q4_gdn_out_q8(fgated_, fpz_ + conv_dim_, xs, fp(B.o_norm), gq_, s_dim_, v_heads_, n, rms_eps_, st_);
        lin(B.wo, fgated_, ao_, n, gq_);
        return;
    }
    lin(B.wqkv, xn_, proj_, n, xq_);
    lin(B.wz, xn_, z_, n, xq_);
    lin(B.alpha, xn_, alpha_, n, xq_);
    lin(B.beta, xn_, beta_, n, xq_);
    conv4_silu(proj_, B.past, fp(B.conv), qkv_, conv_dim_, n, st_,
               snap_bits_ ? snap_at_ + (B.past - state_) : nullptr, rec_n_, snap_bits_);
    gdn_step(qkv_, alpha_, beta_, fp(B.dt), fp(B.a), B.s, z_, fp(B.o_norm), gated_, s_dim_, v_heads_, k_heads_, n,
             rms_eps_, st_, snap_bits_ ? snap_at_ + (B.s - state_) : nullptr, rec_n_, snap_bits_, true);
    lin(B.wo, gated_, ao_, n);
}

// gdn() for step()'s rows: the products for every row at once, the convolution and the state a sequence at a time
// (one row, or a token and its guess), each with its own sequence's state, by the same launches as gdn()'s.
void Qwen4::gdn_rows(Block& B, int n) {
    const auto each = [&](auto&& f) {
        for (int i = 0, m; i < n; i += m) {
            const int s = rows_of_[i].seq;
            m = i + 1 < n && rows_of_[i + 1].seq == s ? 2 : 1;
            f(i, m, s, rows_of_[i].snap);
        }
    };
    if (fuse_gdn_ && B.wqkvz.p && B.wba.p && s_dim_ == 128 && n < 16 && fpz_) {
        const size_t xs = (size_t) conv_dim_ + d_inner_;
        lin(B.wqkvz, xn_, fpz_, n, xq_);
        lin(B.wba, xn_, fba_, n, xq_);
        each([&](int i, int m, int s, float* snap) {
            const size_t vh = (size_t) i * v_heads_;
            q4_gdn_conv_gates(fpz_ + (size_t) i * xs, xs, fba_ + 2 * vh, fp(B.conv), seq_state(s, B.past),
                              fqkv_ + (size_t) i * conv_dim_, fdec_ + vh, fshr_ + vh, fp(B.dt), fp(B.a), s_dim_,
                              k_heads_, v_heads_, m, rms_eps_, st_, snap ? snap + (B.past - state_) : nullptr, rec_n_,
                              snap ? 1u : 0u);
            gdn_state(fqkv_ + (size_t) i * conv_dim_, fdec_ + vh, fshr_ + vh, seq_state(s, B.s),
                      fgated_ + (size_t) i * d_inner_, s_dim_, v_heads_, k_heads_, m, st_,
                      snap ? snap + (B.s - state_) : nullptr, rec_n_, snap ? 1u : 0u, fuse_state_ > 0 ? fuse_state_ : 32,
                      fuse_state_ > 0);
        });
        q4_gdn_out_q8(fgated_, fpz_ + conv_dim_, xs, fp(B.o_norm), gq_, s_dim_, v_heads_, n, rms_eps_, st_);
        lin(B.wo, fgated_, ao_, n, gq_);
        return;
    }
    lin(B.wqkv, xn_, proj_, n, xq_);
    lin(B.wz, xn_, z_, n, xq_);
    lin(B.alpha, xn_, alpha_, n, xq_);
    lin(B.beta, xn_, beta_, n, xq_);
    each([&](int i, int m, int s, float* snap) {
        const size_t c = (size_t) i * conv_dim_, h = (size_t) i * v_heads_, d = (size_t) i * d_inner_;
        conv4_silu(proj_ + c, seq_state(s, B.past), fp(B.conv), qkv_ + c, conv_dim_, m, st_,
                   snap ? snap + (B.past - state_) : nullptr, rec_n_, snap ? 1u : 0u);
        gdn_step(qkv_ + c, alpha_ + h, beta_ + h, fp(B.dt), fp(B.a), seq_state(s, B.s), z_ + d, fp(B.o_norm), gated_ + d,
                 s_dim_, v_heads_, k_heads_, m, rms_eps_, st_, snap ? snap + (B.s - state_) : nullptr, rec_n_,
                 snap ? 1u : 0u, true);
    });
    lin(B.wo, gated_, ao_, n);
}

// The rows n tokens from position `pos` leave in an attention layer's caches: each head group's key, normed and
// turned by the position, and its value.  xn_ and xq_ hold the layer's input.
void Qwen4::attn_store(Block& B, int64_t pos, int n, const long long* at) {
    int64_t first = pos;
    const int32_t* axes = at ? nullptr : turns(pos, n, &first);
    lin(B.wk, xn_, kraw_, n, xq_);
    head_norm_rope(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, first, n, rms_eps_, st_,
                   nullptr, axes, sections_, at ? at + 1 : nullptr);
    lin(B.wv, xn_, v_, n, xq_);
    const int w = n_kv_ * head_dim_;
    if (B.kv_ring) {   // the draft block's ring: up to two runs of rows
        if (at) throw std::logic_error("qwen4exp: the draft block's ring is not recorded");
        const int64_t R = B.kv_ring;
        for (int done = 0, c; done < n; done += c) {
            const int64_t row = (pos + done) % R;
            c = (int) std::min<int64_t>(n - done, R - row);
            const float* kx = k_ + (size_t) done * w;
            const float* vx = v_ + (size_t) done * w;
            if (fp4()) {
                q4_store_fp4(kx, B.k_fp4, head_dim_, n_kv_, row, nullptr, c, 0, st_);
                q4_store_fp4(vx, B.v_fp4, head_dim_, n_kv_, row, nullptr, c, 0, st_);
            } else if (q8()) {
                store_q8(kx, B.k_codes, B.k_scales, w, row, c, st_);
                store_q8(vx, B.v_codes, B.v_scales, w, row, c, st_);
            } else {
                store_f16(kx, B.keys, w, row, c, st_);
                store_f16(vx, B.vals, w, row, c, st_);
            }
        }
        ring_top() = pos + n;
        return;
    }
    if (fp4()) {
        q4_store_fp4(k_, B.k_fp4, head_dim_, n_kv_, pos, at, n, 0, st_);
        q4_store_fp4(v_, B.v_fp4, head_dim_, n_kv_, pos, at, n, 0, st_);
    } else if (q8() && at) {
        store_q8_at(k_, B.k_codes, B.k_scales, w, at, n, 0, st_);
        store_q8_at(v_, B.v_codes, B.v_scales, w, at, n, 0, st_);
    } else if (q8()) {
        store_q8(k_, B.k_codes, B.k_scales, w, pos, n, st_);
        store_q8(v_, B.v_codes, B.v_scales, w, pos, n, st_);
    } else if (at) {
        store_f16_at(k_, B.keys, w, at, n, 0, st_);
        store_f16_at(v_, B.vals, w, at, n, 0, st_);
    } else {
        store_f16(k_, B.keys, w, pos, n, st_);
        store_f16(v_, B.vals, w, pos, n, st_);
    }
    if (B.host) {   // the VRAM copies of these rows: the cached blocks that hold them go, the mirror takes them
        q4_hc_invalidate(B.hc, kpool_, pos, at, n, st_);
        q4_hc_mirror(host_k(B), host_v(B), B.m_kc, B.m_ks, B.m_vc, B.m_vs, w, pos, at, n, dense_last_ + 1, st_, fp4());
    }
}

// The indexer's raw keys into the ring, and the keys of the blocks of kpool cells the tokens complete.
void Qwen4::qsa_store(Block& B, int64_t pos, int n, const long long* at) {
    lin(B.ik, xn_, ikr_, n);
    q4_idx_store(ikr_, B.ring, ring_, idx_dim_, pos, at, n, st_);
    int64_t shift = 0;
    const int32_t* thw = at ? nullptr : pool_turns(pos, n, &shift);
    q4_idx_pool(B.ring, ring_, B.pool, fp(B.ik_norm), idx_dim_, kpool_, n_rot_, theta_scale_, rms_eps_, pos, at, n,
                st_, B.kv_ring / kpool_, shift, thw, sections_);
}

// A row's position on the rotary embedding's three axes, as llama.cpp's mtmd counts them for Qwen's M-RoPE (and
// Qwen35::turn_of()): text has the same on all three and counts up; a picture's rows share the position the picture
// starts at on the first axis and add their line on the second and their column on the third; the text after a
// picture goes on max(lines, columns) positions later.
void Qwen4::turn_of(int64_t row, int32_t* thw) const {
    int64_t skipped = 0;   // the rows before this one that took no position of their own
    for (const Image& im : images_) {
        if (row < im.at) break;
        if (row < im.at + im.n) {
            const int64_t p = im.at - skipped, j = row - im.at;
            thw[0] = (int32_t) p;
            thw[1] = (int32_t) (p + j / im.nx);
            thw[2] = (int32_t) (p + j % im.nx);
            return;
        }
        skipped += im.n - std::max(im.nx, im.n / im.nx);
    }
    thw[0] = thw[1] = thw[2] = (int32_t) (row - skipped);
}

int64_t Qwen4::turn(int64_t row) const {
    if (images_.empty()) return row;
    int32_t thw[3];
    turn_of(row, thw);
    return thw[0];
}

// A call's rows' axes (pool: the axes of the first row of the block each row ends) on the card, made again only
// for another call or other pictures.
const int32_t* Qwen4::upload_axes(Axes& a, int64_t pos, int n, bool pool) {
    if (a.pos == pos && a.n == n && a.set == images_set_) return a.dev;
    if (!a.dev) ck(cudaMalloc(&a.dev, (size_t) rows_ * 3 * sizeof(int32_t)), "rotary positions");
    if (n > rows_) throw std::logic_error("qwen4exp: a call's rotary positions outgrow their buffer");
    a.host.assign((size_t) n * 3, 0);
    for (int t = 0; t < n; ++t) {
        const int64_t row = pool ? pos + t - (kpool_ - 1) : pos + t;
        if (row >= 0) turn_of(row, a.host.data() + (size_t) t * 3);
    }
    // the launches that read the positions of the call before this one have to be through
    ck(cudaStreamSynchronize(cs(st_)), "rotary positions");
    ck(cudaMemcpy(a.dev, a.host.data(), (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice), "rotary positions");
    a.pos = pos;
    a.n = n;
    a.set = images_set_;
    return a.dev;
}

// The rotary positions of n rows from row `pos`.  Rows of text alone count up from *first, and the result is null
// (always, for a sequence without pictures).  With a picture's rows among them: each row's three axes, on the card.
const int32_t* Qwen4::turns(int64_t pos, int n, int64_t* first) {
    *first = pos;
    if (images_.empty()) return nullptr;
    *first = turn(pos);
    const bool pictures = std::any_of(images_.begin(), images_.end(), [&](const Image& im) {
        return im.at < pos + n && im.at + im.n > pos;
    });
    return pictures ? upload_axes(axes_, pos, n, false) : nullptr;
}

// The positions of the first rows of the blocks n rows from `pos` end, for their pooled keys: each the row moved by
// *shift, and a null result, unless a picture's row lies among them or the kpool - 1 rows before them.
const int32_t* Qwen4::pool_turns(int64_t pos, int n, int64_t* shift) {
    *shift = 0;
    if (images_.empty()) return nullptr;
    const int64_t lo = pos - (kpool_ - 1);
    const bool pictures = std::any_of(images_.begin(), images_.end(), [&](const Image& im) {
        return im.at < pos + n && im.at + im.n > lo;
    });
    if (pictures) return upload_axes(pool_axes_, pos, n, true);
    *shift = turn(pos) - pos;
    return nullptr;
}

// Of n tokens from position pos, how many attend to every row (dense_last_ and before).
int Qwen4::dense_rows(int64_t pos, int n) const { return (int) std::clamp<int64_t>(dense_last_ - pos + 1, 0, n); }

// The recordings of an attention layer's head: by the rows they are sized for, and by how many of the call's
// tokens attend to every row.
int Qwen4::head_key(int il, int n) const {
    if (blocks_[(size_t) il].gdn) return 0;
    return room_key(n) * 16 + dense_rows(pos_, n);
}

// Tokens [0, n) of the call, whose QSA attention is causal attention over every row up to their own.
void Qwen4::dense_attend(Block& B, int64_t pos, int n, const long long* at) {
    const float scale = 1.f / std::sqrt((float) head_dim_);
    if (fp4()) {   // QSA's own kernels with every row: tiles on the tensor cores for a prompt batch, else a few tokens'
        const uint8_t* k4 = B.host ? (const uint8_t*) B.m_kc : B.k_fp4;
        const uint8_t* v4 = B.host ? (const uint8_t*) B.m_vc : B.v_fp4;
        if (n >= kStageRows && !at && tmask_ &&
            q4_sel_attend_tiles(q_, nullptr, nullptr, Kvq8{}, Kvq8{}, nullptr, 0, idx_top_k_ / kpool_, kpool_, pos, n,
                                tmask_, tmask_bytes_, tlist_, tcount_, att_, head_dim_, n_head_, n_kv_, scale, st_, k4,
                                v4))
            return;
        q4_sel_attend(q_, nullptr, nullptr, Kvq8{}, Kvq8{}, nullptr, 0, 0, kpool_, pos, n, part_,
                      n <= kSplitTokens ? kSplits : 1, att_, head_dim_, n_head_, n_kv_, scale, st_, at, k4, v4);
        return;
    }
    const bool q8c = q8();
    const Kvq8 kq = B.host ? Kvq8{B.m_kc, B.m_ks} : q8c ? Kvq8{B.k_codes, B.k_scales} : Kvq8{};
    const Kvq8 vq = B.host ? Kvq8{B.m_vc, B.m_vs} : q8c ? Kvq8{B.v_codes, B.v_scales} : Kvq8{};
    const size_t att_ctx = (size_t) std::min(opt_.max_context, dense_last_ + 1);
    const size_t score_floats = (size_t) chunk_ * n_head_ * att_ctx;
    if (n >= kStageRows && awork_) {
        uint16_t* kw = q8c ? (uint16_t*) q8w_ : nullptr;
        uint16_t* vw = q8c ? kw + work_halves_ : nullptr;
        attend_batch(blas_, q_, q8c ? nullptr : B.keys, q8c ? nullptr : B.vals, pos, n, score_, score_floats, awork_,
                     att_, head_dim_, n_head_, n_kv_, scale, st_, 0, 0, false, kq, vq, kw, vw, q8c ? work_halves_ : 0);
    } else {
        // a recorded launch is sized for the rows the dense tokens can attend to
        const int room_rows = at ? std::min(room(n), dense_last_ + 1) : 0;
        attend(q_, q8c ? nullptr : B.keys, q8c ? nullptr : B.vals, pos, n, score_, chunk_, att_, head_dim_, n_head_,
               n_kv_, scale, st_, 0, 0, false, at, room_rows, 0, kq, vq);
    }
}

// Tokens [first, first + n) of the call, past dense_last_: each attends to the kpool rows of the idx_top_k / kpool
// blocks its indexer scores highest, and to the rows of its own incomplete block.
void Qwen4::sparse_attend(Block& B, int64_t pos, int first, int n, const long long* at) {
    const int64_t p0 = pos + first;
    const long long* a0 = at ? at + 2 * first : nullptr;   // at_ holds a (position, turn) pair a token
    const size_t hq = (size_t) n_head_ * head_dim_, iw = (size_t) idx_heads_ * idx_dim_;
    const int n_top = idx_top_k_ / kpool_;
    int64_t t0 = pos;
    const int32_t* axes = a0 ? nullptr : turns(pos, first + n, &t0);
    lin(B.iq, xn_ + (size_t) first * n_embd_, iqr_, n);
    head_norm_rope(iqr_, idx_dim_, fp(B.iq_norm), iq_, idx_dim_, idx_heads_, n_rot_, theta_scale_, t0 + first, n,
                   rms_eps_, st_, nullptr, axes ? axes + (size_t) 3 * first : nullptr, sections_, a0 ? a0 + 1 : nullptr);
    const float iscale = 1.f / std::sqrt((float) idx_dim_);
    if (a0 && n > score_rows_) throw std::logic_error("qwen4exp: a recorded call has more tokens than the scores hold");
    if (B.kv_ring) {
        // the draft block's ring: a guess (one token) picks among the blocks of its window, counted from the first
        // of them (base), as a token at position p0 - base * kpool would among all; then the picks' rows of the ring
        if (n != 1 || a0) throw std::logic_error("qwen4exp: the draft block's ring takes one token at a time");
        const int64_t nb = (p0 + 1) / kpool_, base = std::max<int64_t>(0, nb - mtp_window_ / kpool_);
        const int64_t pv = p0 - base * kpool_;
        q4_idx_score(iq_, B.pool, iscore_, score_stride_, idx_dim_, idx_heads_, kpool_, iscale, pv, 1, st_, nullptr, 0,
                     base, B.kv_ring / kpool_);
        idx_select(iscore_, score_stride_, sel_, sel_stride_, n_top, kpool_, pv, 1, st_);
        q4_sel_ring(sel_, n_top * kpool_ + (int) ((p0 + 1) % kpool_), base * kpool_, B.kv_ring, st_);
    }
    for (int t = 0, c; t < n && !B.kv_ring; t += c) {
        c = std::min(score_rows_, n - t);
        q4_idx_score(iq_ + (size_t) t * iw, B.pool, iscore_, score_stride_, idx_dim_, idx_heads_, kpool_, iscale, p0 + t,
                     c, st_, a0, a0 ? room(n) / kpool_ + 1 : 0);
        idx_select(iscore_, score_stride_, sel_ + (size_t) t * sel_stride_, sel_stride_, n_top, kpool_, p0 + t, c, st_,
                   a0);
    }
    const bool q8c = q8();
    Kvq8 kq = q8c ? Kvq8{B.k_codes, B.k_scales} : Kvq8{};
    Kvq8 vq = q8c ? Kvq8{B.v_codes, B.v_scales} : Kvq8{};
    const uint8_t* k4 = B.k_fp4;
    const uint8_t* v4 = B.v_fp4;
    // --kv-host: a few tokens' picks through the VRAM block cache (a prompt batch reads the host's rows directly)
    if (B.host && !host_zc_ && n <= B.hc.tails && n < kStageRows) {
        q4_hc_resolve(B.hc, sel_, sel_stride_, n_top, kpool_, p0, a0, n, host_k(B), host_v(B), n_kv_ * head_dim_, st_,
                      fp4());
        if (fp4()) {
            k4 = (const uint8_t*) B.hc.kc;
            v4 = (const uint8_t*) B.hc.vc;
        } else {
            kq = Kvq8{B.hc.kc, B.hc.ks};
            vq = Kvq8{B.hc.vc, B.hc.vs};
        }
    }
    const float ascale = 1.f / std::sqrt((float) head_dim_);
    // a prompt batch: tiles of consecutive tokens over the union of their picks, on the tensor cores (Q4_TILES=0:
    // a token at a time, as a few tokens go)
    if (n >= kStageRows && !a0 && tmask_ &&
        q4_sel_attend_tiles(q_ + (size_t) first * hq, B.keys, B.vals, kq, vq, sel_, sel_stride_, n_top, kpool_, p0, n,
                            tmask_, tmask_bytes_, tlist_, tcount_, att_ + (size_t) first * hq, head_dim_, n_head_, n_kv_,
                            ascale, st_, k4, v4))
        return;
    const int splits = n <= kSplitTokens ? kSplits : 1;
    q4_sel_attend(q_ + (size_t) first * hq, B.keys, B.vals, kq, vq, sel_, sel_stride_, n_top, kpool_, p0, n, part_,
                  splits, att_ + (size_t) first * hq, head_dim_, n_head_, n_kv_, 1.f / std::sqrt((float) head_dim_), st_,
                  a0, k4, v4);
}

void Qwen4::attn(Block& B, int64_t pos, int n) {
    if (rows_of_) return attn_rows(B, n);
    const long long* at = recording_ ? at_ : nullptr;   // a recorded launch: the positions from the card
    int64_t first = pos;
    const int32_t* axes = at ? nullptr : turns(pos, n, &first);
    lin(B.wq, xn_, qg_, n, xq_);
    head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n, rms_eps_,
                   st_, nullptr, axes, sections_, at ? at + 1 : nullptr);
    attn_store(B, pos, n, at);
    qsa_store(B, pos, n, at);
    // While a token's blocks all fit in the budget, every one is picked and its attention is plain causal
    // attention: up to dense_last_, so a call's tokens are dense first and sparse after.
    const int dense = dense_rows(pos, n);
    if (dense > 0) dense_attend(B, pos, dense, at);
    if (dense < n) sparse_attend(B, pos, dense, n - dense, at);
    // Q4_FUSE_Q8: the gate and the Q8_1 of ssm_out's input in one launch (upstream 316008cc7's q4_mul_sigmoid_q8_1)
    if (fuse_q8_ && gq_ && n < kStageRows && head_dim_ % 32 == 0 && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16) {
        q4_mul_sigmoid_q8(att_, qg_ + head_dim_, gq_, head_dim_, n * n_head_, 2 * head_dim_, st_);
        lin(B.wo, att_, ao_, n, gq_);
        return;
    }
    mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
    lin(B.wo, att_, ao_, n);
}

// attn() for step()'s rows, each of its own sequence: the products for every row at once, and a sequence at a time
// (one row, or a token and its guess) its keys and values, its indexer's ring and blocks and its attention in its own
// sequence's caches, by the launches attn() records for that many tokens at that position.
void Qwen4::attn_rows(Block& B, int n) {
    if (B.kv_ring || B.host) throw std::logic_error("qwen4exp: step() rows take no ring or --kv-host caches");
    const long long* at = at_;
    const size_t hq = (size_t) n_head_ * head_dim_, kv = (size_t) n_kv_ * head_dim_, iw = (size_t) idx_heads_ * idx_dim_;
    const int w = n_kv_ * head_dim_, n_top = idx_top_k_ / kpool_;
    const float scale = 1.f / std::sqrt((float) head_dim_), iscale = 1.f / std::sqrt((float) idx_dim_);
    lin(B.wq, xn_, qg_, n, xq_);
    lin(B.wk, xn_, kraw_, n, xq_);
    lin(B.wv, xn_, v_, n, xq_);
    lin(B.ik, xn_, ikr_, n);
    lin(B.iq, xn_, iqr_, n);
    const bool q8c = q8();
    for (int i = 0, m; i < n; i += m) {
        const Row& r = rows_of_[i];
        const int s = r.seq;
        m = i + 1 < n && rows_of_[i + 1].seq == s ? 2 : 1;
        const long long* ai = at + 2 * i;
        const int64_t p = r.pos;
        head_norm_rope(qg_ + 2 * i * hq, 2 * head_dim_, fp(B.q_norm), q_ + i * hq, head_dim_, n_head_, n_rot_,
                       theta_scale_, p, m, rms_eps_, st_, nullptr, nullptr, sections_, ai + 1);
        head_norm_rope(kraw_ + i * kv, head_dim_, fp(B.k_norm), k_ + i * kv, head_dim_, n_kv_, n_rot_, theta_scale_, p, m,
                       rms_eps_, st_, nullptr, nullptr, sections_, ai + 1);
        // this sequence's caches
        uint16_t* keys = B.keys ? (uint16_t*) seq_buf(s, B.keys) : nullptr;
        uint16_t* vals = B.vals ? (uint16_t*) seq_buf(s, B.vals) : nullptr;
        Kvq8 kq{}, vq{};
        if (q8c) {
            kq = Kvq8{(int8_t*) seq_buf(s, B.k_codes), (uint16_t*) seq_buf(s, B.k_scales)};
            vq = Kvq8{(int8_t*) seq_buf(s, B.v_codes), (uint16_t*) seq_buf(s, B.v_scales)};
        }
        uint8_t* k4 = fp4() ? (uint8_t*) seq_buf(s, B.k_fp4) : nullptr;
        uint8_t* v4 = fp4() ? (uint8_t*) seq_buf(s, B.v_fp4) : nullptr;
        uint16_t* ring = (uint16_t*) seq_buf(s, B.ring);
        uint16_t* pool = (uint16_t*) seq_buf(s, B.pool);
        if (fp4()) {
            q4_store_fp4(k_ + i * kv, k4, head_dim_, n_kv_, p, ai, m, 0, st_);
            q4_store_fp4(v_ + i * kv, v4, head_dim_, n_kv_, p, ai, m, 0, st_);
        } else if (q8c) {
            store_q8_at(k_ + i * kv, (int8_t*) kq.codes, (uint16_t*) kq.scales, w, ai, m, 0, st_);
            store_q8_at(v_ + i * kv, (int8_t*) vq.codes, (uint16_t*) vq.scales, w, ai, m, 0, st_);
        } else {
            store_f16_at(k_ + i * kv, keys, w, ai, m, 0, st_);
            store_f16_at(v_ + i * kv, vals, w, ai, m, 0, st_);
        }
        q4_idx_store(ikr_ + i * idx_dim_, ring, ring_, idx_dim_, p, ai, m, st_);
        q4_idx_pool(ring, ring_, pool, fp(B.ik_norm), idx_dim_, kpool_, n_rot_, theta_scale_, rms_eps_, p, ai, m, st_, 0,
                    0, nullptr, sections_);
        // the launches' sizes: as a call of m tokens at this sequence's position
        const int64_t keep = pos_;
        pos_ = p;
        const int sized = room(m);
        pos_ = keep;
        const int dense = dense_rows(p, m);
        if (dense > 0) {
            if (fp4()) {
                q4_sel_attend(q_ + i * hq, nullptr, nullptr, Kvq8{}, Kvq8{}, nullptr, 0, 0, kpool_, p, dense, part_,
                              dense <= kSplitTokens ? kSplits : 1, att_ + i * hq, head_dim_, n_head_, n_kv_, scale, st_,
                              ai, k4, v4);
            } else {
                attend(q_ + i * hq, q8c ? nullptr : keys, q8c ? nullptr : vals, p, dense, score_, chunk_, att_ + i * hq,
                       head_dim_, n_head_, n_kv_, scale, st_, 0, 0, false, ai, std::min(sized, dense_last_ + 1), 0, kq,
                       vq);
            }
        }
        if (dense < m) {
            const int c = m - dense;
            const size_t f = (size_t) (i + dense);
            const long long* a0 = ai + 2 * dense;
            head_norm_rope(iqr_ + f * iw, idx_dim_, fp(B.iq_norm), iq_ + f * iw, idx_dim_, idx_heads_, n_rot_,
                           theta_scale_, p + dense, c, rms_eps_, st_, nullptr, nullptr, sections_, a0 + 1);
            q4_idx_score(iq_ + f * iw, pool, iscore_, score_stride_, idx_dim_, idx_heads_, kpool_, iscale, p + dense, c,
                         st_, a0, sized / kpool_ + 1);
            idx_select(iscore_, score_stride_, sel_ + f * sel_stride_, sel_stride_, n_top, kpool_, p + dense, c, st_, a0);
            q4_sel_attend(q_ + f * hq, keys, vals, kq, vq, sel_ + f * sel_stride_, sel_stride_, n_top, kpool_, p + dense,
                          c, part_, c <= kSplitTokens ? kSplits : 1, att_ + f * hq, head_dim_, n_head_, n_kv_, scale,
                          st_, a0, k4, v4);
        }
    }
    if (fuse_q8_ && gq_ && n < kStageRows && head_dim_ % 32 == 0 && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16) {
        q4_mul_sigmoid_q8(att_, qg_ + head_dim_, gq_, head_dim_, n * n_head_, 2 * head_dim_, st_);
        lin(B.wo, att_, ao_, n, gq_);
        return;
    }
    mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
    lin(B.wo, att_, ao_, n);
}

// --kv-host: a cache of `row` bytes a position in pinned host memory: an address range for the whole context,
// pinned from its start as cover_host() is asked for rows.  The card reads and writes it at the same addresses
// (needs cudaDevAttrCanUseHostPointerForRegisteredMem, checked when the first piece is pinned).
void* Qwen4::host_kv_alloc(size_t row) {
    if (host_next_ < host_kv_.size()) return host_kv_[host_next_++].base;   // bound again: the same caches
    HostKv h;
    h.row = row;
    h.reserved = (size_t) opt_.max_context * row;
    h.reserved = (h.reserved + 4095) / 4096 * 4096;
    void* p = mmap(nullptr, h.reserved, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) throw std::runtime_error("--kv-host: no address range for the attention cache");
    h.base = (uint8_t*) p;
    host_kv_.push_back(h);
    ++host_next_;
    return h.base;
}

size_t Qwen4::host_kv_bytes() const {
    size_t b = 0;
    for (const HostKv& h : host_kv_) b += h.reserved;
    return b;
}

// --kv-host: the host caches pinned for the rows below `end` and a margin, in pieces of kHostGrow rows.  Pinned
// memory stays pinned for the engine's run (a shorter conversation after a long one keeps it).
void Qwen4::cover_host(int64_t end) {
    constexpr int64_t kHostGrow = 16384;
    if (host_kv_.empty()) return;
    const int64_t rows = std::min<int64_t>(opt_.max_context, (end + 4096 + kHostGrow - 1) / kHostGrow * kHostGrow);
    for (HostKv& h : host_kv_) {
        const size_t want = std::min(h.reserved, ((size_t) rows * h.row + 4095) / 4096 * 4096);
        if (want <= h.pinned) continue;
        uint8_t* at = h.base + h.pinned;
        ck(cudaHostRegister(at, want - h.pinned, cudaHostRegisterMapped | cudaHostRegisterPortable),
           "--kv-host: pinning the attention cache");
        void* dev = nullptr;
        ck(cudaHostGetDevicePointer(&dev, at, 0), "--kv-host: the attention cache's card address");
        if (dev != at)
            throw std::runtime_error("--kv-host: the card does not read pinned memory at its host address");
        h.pinned = want;
    }
}

// A layer from its input to its router's copy.  A prompt batch's MoE (moe_rows) does its own routing.
void Qwen4::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    if (B.ple) ple(B, n);
    hc_mix(B.hc_attn, r_, xn_, inj_a_, n, nullptr, nullptr, xq_);
    dbg("attn_in", il, xn_, n_embd_);
    if (B.gdn) gdn(B, n);
    else attn(B, pos_, n);
    dbg("attn", il, ao_, n_embd_);
    hc_mix(B.hc_ffn, r_, xn_, inj_f_, n, ao_, inj_a_, xq_);   // the attention's output into the streams first
    dbg("ffn_in", il, xn_, n_embd_);
    if (!batched(L, n)) moe_router(L, n);
}

void Qwen4::layer_tail(Layer&, int, int n) { q4_hc_post(fo_, inj_f_, r_, n_embd_, hc_, n, st_); }

void Qwen4::shift_rows(ptrdiff_t by) {
    Engine::shift_rows(by);
    inj_f_ += by * hc_;
}

// The model's output for `rows` tokens from row `first` of the call: the output mixer's mean of the streams, which
// is its norm.
void Qwen4::output_rows(int first, int rows, float* h) {
    hc_mix(out_hc_, r_ + (size_t) first * hc_ * n_embd_, h, nullptr, rows);
}

// A few tokens' logits: every token from the Q4_0 copy, then the shortlist's again from the Q8_0 matrix.  A prompt
// batch's rows (more than a window) keep the Q4_0 scores (only step() asks for those).
void Qwen4::output_logits(const float* h, float* logits, int rows) {
    if (!head_short_) return lin(output_, h, logits, rows);
    lin(out_q4_, h, logits, rows);
    if (rows > head_rows_) return;
    // a row's kHeadTop best by the approximation (the indexer's radix select, blocks of one token, the lower id first
    // among equals), then their logits from the Q8_0 matrix.  Inkling's margin list overflowed its cap on 20% of
    // Qwen4's rows (flat distributions), and a cut list can drop the best token.
    for (int r = 0; r < rows; ++r)
        idx_select(logits + (size_t) r * n_vocab_, n_vocab_, head_ids_ + (size_t) r * kHeadTop, kHeadTop, kHeadTop, 1,
                   n_vocab_ - 1, 1, st_);
    ink_rescore((int) output_.type, head_dev_, h, n_embd_, head_ids_, head_count_, kHeadTop, logits, n_vocab_, rows,
                st_);
    if (head_exact_ && !recording_) head_check(logits, h, rows);
}

// Q4_HEAD_CHECK=1 (needs --no-graphs): the exact logits (the Q8_0 matrix through lin(), read from host memory) beside
// the shortlist's: the mean KL divergence, how often the top token is the same, and how often fewer than 20 tokens
// were rescored (top_k 20 then sees an approximate logit), printed every 64 tokens.
void Qwen4::head_check(const float* got, const float* h, int rows) {
    static double kl_sum = 0;
    static long n = 0, same = 0, under20 = 0, over = 0;
    Dev exact = out_q4_;
    exact.p = const_cast<void*>(head_dev_);
    exact.type = output_.type;
    lin(exact, h, head_exact_, rows);
    std::vector<float> a((size_t) rows * n_vocab_), b(a.size());
    std::vector<int> cnt((size_t) rows);
    ck(cudaMemcpyAsync(a.data(), head_exact_, a.size() * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)), "check");
    ck(cudaMemcpyAsync(b.data(), got, b.size() * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)), "check");
    ck(cudaMemcpyAsync(cnt.data(), head_count_, rows * sizeof(int), cudaMemcpyDeviceToHost, cs(st_)), "check");
    ck(cudaStreamSynchronize(cs(st_)), "check");
    for (int r = 0; r < rows; ++r) {
        const float* x = a.data() + (size_t) r * n_vocab_;
        const float* y = b.data() + (size_t) r * n_vocab_;
        double mx = -1e30, my = -1e30;
        int ax = 0, ay = 0;
        for (int i = 0; i < n_vocab_; ++i) {
            if (x[i] > mx) mx = x[i], ax = i;
            if (y[i] > my) my = y[i], ay = i;
        }
        double zx = 0, zy = 0;
        for (int i = 0; i < n_vocab_; ++i) zx += std::exp(x[i] - mx), zy += std::exp(y[i] - my);
        double kl = 0;
        for (int i = 0; i < n_vocab_; ++i) {
            const double px = std::exp(x[i] - mx) / zx;
            if (px > 0) kl += px * ((x[i] - mx - std::log(zx)) - (y[i] - my - std::log(zy)));
        }
        kl_sum += kl;
        same += ax == ay;
        under20 += cnt[(size_t) r] < 20;
        over += cnt[(size_t) r] > kHeadTop;
        ++n;
    }
    if (n % 64 == 0)
        std::fprintf(stderr, "head check: %ld rows, mean KL %.2e, same top token %.2f%%, fewer than 20 rescored %ld, "
                     "over cap %ld\n", n, kl_sum / n, 100.0 * same / n, under20, over);
}

// What ggml's MoE graph does for this model: a softmax over every expert's score, the n_used most likely, and
// their weights made to sum to one.
void Qwen4::route(int, const float* logits, int32_t, int* ids, float* w, float* probs) const {
    float mx = logits[0];
    for (int e = 1; e < n_expert_; ++e) mx = std::max(mx, logits[e]);
    double all = 0.0;
    for (int e = 0; e < n_expert_; ++e) all += probs[e] = std::exp(logits[e] - mx);
    const float inv = (float) (1.0 / all);
    float sum = 0.f;
    for (int k = 0; k < n_used_; ++k) {
        int best = 0;
        for (int e = 1; e < n_expert_; ++e)
            if (probs[e] > probs[best]) best = e;
        ids[k] = best;
        w[k] = probs[best] * inv;
        sum += w[k];
        probs[best] = -1.f;
    }
    const float denom = std::max(sum, kMinWeightSum);
    for (int k = 0; k < n_used_; ++k) w[k] /= denom;
}

// The routers' F32 values are all BF16 ones (checked at upload, kExactBF16): they go to the card as BF16, the same
// values in half the bytes, and a few tokens' scores come from ink_gemv_bf16(), a prompt batch's from the matrix
// widened again (Inkling 2's way).  Q4_ROUTER_BF16=0: the F32 matrix through lin(), as before.
bool Qwen4::router_bf16() const {
    static const bool on = [] {
        const char* e = std::getenv("Q4_ROUTER_BF16");
        return !(e && std::atoi(e) == 0);
    }();
    const int rows = opt_.dump ? 1 : std::min(opt_.prompt_batch, opt_.max_context);
    return on && (rows <= 8 || rows >= kStageRows);
}

void Qwen4::router_scores(const Layer& L, int n) {
    const Dev& w = L.gate_inp;
    if (w.type != kTypeBF16) return lin(w, xn_, rl_, n, xq_);
    if (n < kStageRows && ink_gemv_bf16((const uint16_t*) w.p, xn_, rl_, w.n_in, w.n_out, n, st_)) return;
    const size_t count = (size_t) w.n_in * (size_t) w.n_out;
    if (!wf_ || count > bf16_max_) throw std::logic_error("a BF16 router without room to widen it");
    bf16_to_f32((const uint16_t*) w.p, wf_, count, st_);
    gemm_f32_blas(blas_, wf_, xn_, rl_, w.n_in, w.n_out, n);
}

bool Qwen4::route_card(int, int n, int32_t* ids, float* w) {
    route_rows(rl_, n_expert_, n_used_, n, 0, 1.f, nullptr, nullptr, true, 0.f, ids, w, st_);
    return true;
}

// The shared expert, times the sigmoid of its own gate.  It runs on the GPU while the host routes.
void Qwen4::moe_shared(const Layer& L, int il, int n) {
    lin(L.sh_gate, xn_, g_, n, xq_);
    lin(L.sh_up, xn_, u_, n, xq_);
    // Q4_FUSE_Q8: the activation straight into sh_down's Q8_1 (upstream 316008cc7's q4_swiglu_clamp_q8_1)
    if (fuse_q8_ && gq_ && n < kStageRows && n_ff_shexp_ % 32 == 0 && L.sh_down.type != kTypeF32 &&
        L.sh_down.type != kTypeBF16) {
        q4_swiglu_q8(g_, u_, gq_, n_ff_shexp_, n, clamp_shexp_[(size_t) il], st_);
        lin(L.sh_down, h_, fo_, n, gq_);
    } else {
        swiglu_clamp(g_, u_, h_, n * n_ff_shexp_, clamp_shexp_[(size_t) il], st_);
        lin(L.sh_down, h_, fo_, n);
    }
    lin(blocks_[(size_t) il].sh_gate_inp, xn_, sg_, n);
    mul_sigmoid(fo_, sg_, n_embd_, n, 1, true, st_);
}

// Q4_FUSE_Q8: the cached experts' SwiGLU straight into the down product's Q8_1 (upstream 316008cc7's
// swiglu_clamp_q8_rows), where they have no scales.
bool Qwen4::act_q8_rows(const float* gate_up, void* q8, int n, int rows, float limit, const ExpertScales& es) {
    if (!fuse_q8_ || es.gate || es.up || gelu_ || situ_.kind == Act::kSitu || n % 32 != 0) return false;
    q4_swiglu_rows_q8(gate_up, q8, n, rows, limit, st_);
    return true;
}

// Q4_MERGE (default on; =0 off): a layer's tail (the experts' sum into the streams) and the next layer's head recorded as one graph,
// as Inkling 2 does: one launch less a layer after the CPU's experts (the role of upstream 316008cc7's
// q4_moe_combine_gr_write, which folds the tail into the experts' sum).  The same launches, in the same order.
bool Qwen4::merge_heads() const {
    static const bool on = [] {
        const char* e = std::getenv("Q4_MERGE");
        return !(e && std::atoi(e) == 0);
    }();
    return on;
}

// The draft block is one more attention layer.
void Qwen4::block_attend(int64_t pos, int n) { attn(blocks_[(size_t) n_layer_], pos, n); }
void Qwen4::block_rows(int64_t pos, int n) {
    Block& B = blocks_[(size_t) n_layer_];
    attn_store(B, pos, n);
    qsa_store(B, pos, n);
}

// ---- the draft block (MTP): one more QSA attention layer and MoE layer with hyper-connections of its own, fed by
// [enorm(e) ; hnorm(h)_s] through eh_proj for each stream s, where h is the model's residual streams for the token
// before (or the block's own, from the second guess on); its own mixer before the shared output matrix.

void Qwen4::load_drafter() {
    check_draft_block();
    Block& B = blocks_[(size_t) n_layer_];
    auto part = [&](const char* n, int64_t a, int64_t b, Want w) {
        return upload(tensor(n_layer_, n), blk(n_layer_, n), a, b, w);
    };
    const int hcw = hc_ * n_embd_;
    B.eh_proj = part("nextn.eh_proj.weight", 2 * n_embd_, n_embd_, kAnyMat);
    B.enorm = part("nextn.enorm.weight", n_embd_, 1, kF32);
    B.hnorm = part("nextn.hnorm.weight", hcw, 1, kF32);
    B.head.norm = part("nextn.hc_head_norm.weight", hcw, 1, kF32);
    B.head.down = part("nextn.hc_head_down.weight", hcw, lr_, kAnyMat);
    B.head.up = part("nextn.hc_head_up.weight", lr_, hcw, kAnyMat);
}

// The model's residual streams of `rows` tokens from row `first`: what the draft block reads.
void Qwen4::draft_out(int first, int rows, float* h) {
    const size_t hcw = (size_t) hc_ * n_embd_;
    ck(cudaMemcpyAsync(h, r_ + (size_t) first * hcw, (size_t) rows * hcw * sizeof(float), cudaMemcpyDeviceToDevice,
                       cs(st_)),
       "draft rows");
}

// The draft block's residual streams for n tokens from `row` (in r_, which is free between the model's calls), from
// each token's embedding and h, the streams it pairs with (draft_width() a token).  Leaves the block's attention
// mixer output in xn_ and xq_ and its scatter logits in inj_a_.
float* Qwen4::draft_input(const int32_t* tokens, int64_t row, const float* h, int n) {
    const size_t e = (size_t) n_embd_;
    if (!ev_hr_) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        ev_hr_ = ev;
    } else {
        ck(cudaEventSynchronize((cudaEvent_t) ev_hr_), "embed");
    }
    for (int t = 0; t < n; ++t) input(tokens[t], row + t, h_r_ + (size_t) t * e);
    if (n < kStageRows) copy2(h_r_, cur_, n * n_embd_, nullptr, nullptr, 0, st_);
    else ck(cudaMemcpyAsync(cur_, h_r_, (size_t) n * e * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "embed");
    ck(cudaEventRecord((cudaEvent_t) ev_hr_, cs(st_)), "embed");
    draft_streams(h, n);
    return r_;
}

// draft_input() from the n tokens' embeddings in cur_ on: the block's streams in r_, its attention mixer's output in
// xn_ and xq_, its scatter logits in inj_a_.
void Qwen4::draft_streams(const float* h, int n) {
    const size_t e = (size_t) n_embd_, hcw = (size_t) hc_ * n_embd_;
    Block& B = blocks_[(size_t) n_layer_];
    rms_norm(cur_, fp(B.enorm), ao_, n_embd_, n, rms_eps_, st_);
    // one RMS over the token's whole hc * n_embd residual, then split into streams, as the reference MTP does (vLLM,
    // SGLang; llama.cpp #33778): not one per stream
    rms_norm(h, fp(B.hnorm), xh_, hc_ * n_embd_, n, rms_eps_, st_);
    float* cat = proj_;   // the recurrent layers' scratch: n * hc rows of 2 * n_embd
    q4_mtp_cat(ao_, xh_, cat, n_embd_, hc_, n, st_);
    // lin()'s quantized input has room for rows_ * widest() values: half a call's tokens at a time
    const int step = std::max(1, rows_ * widest() / (hc_ * 2 * n_embd_));
    for (int t = 0, c; t < n; t += c) {
        c = std::min(step, n - t);
        lin(B.eh_proj, cat + (size_t) t * hc_ * 2 * e, r_ + (size_t) t * hcw, c * hc_);
    }
    hc_mix(B.hc_attn, r_, xn_, inj_a_, n);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
}

// The draft block over rows of different sequences (step() with guesses, Engine::draft_many() and keep_step()): row
// i is tokens[i] at rows[i].pos of its sequence, with step_h_'s row i (the model's streams for the token before it).
// The streams, mixers, experts and head take the rows together; the attention goes a row at a time with the row's
// sequence bound, as draft_step()'s does (its ring's places are counted on the host).  With `out`, out[i] gets row
// i's guess; without, the rows are only left in the block's caches (block_rows()).  The card is left working.
void Qwen4::draft_rows_of(const Row* rows, const int32_t* tokens, int n, Likeliest* out) {
    Layer& L = layers_[(size_t) n_layer_];
    Block& B = blocks_[(size_t) n_layer_];
    const size_t e = (size_t) n_embd_;
    if (!ev_hr_) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        ev_hr_ = ev;
    } else {
        ck(cudaEventSynchronize((cudaEvent_t) ev_hr_), "embed");
    }
    for (int i = 0; i < n; ++i) {
        hold(rows[i].seq);
        input(tokens[i], rows[i].pos, h_r_ + (size_t) i * e);
    }
    copy2(h_r_, cur_, n * n_embd_, nullptr, nullptr, 0, st_);
    ck(cudaEventRecord((cudaEvent_t) ev_hr_, cs(st_)), "embed");
    draft_streams(step_h_, n);
    // a row at a time, the last first: each one's attention output lands in ao_'s first row and moves to its own
    for (int i = n - 1; i >= 0; --i) {
        hold(rows[i].seq);
        shift_rows(i);
        if (out) attn(B, rows[i].pos, 1);
        else block_rows(rows[i].pos, 1);
        shift_rows(-i);
        if (out && i > 0)
            ck(cudaMemcpyAsync(ao_ + (size_t) i * e, ao_, e * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
               "draft");
    }
    if (!out) return;
    q4_hc_post(ao_, inj_a_, r_, n_embd_, hc_, n, st_);
    hc_mix(B.hc_ffn, r_, xn_, inj_f_, n);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    moe_router(L, n);
    ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
    moe_shared(L, n_layer_, n);
    tok_ = nullptr;   // a guess's row has no token of the sequence
    if (moe(L, n_layer_, n)) moe_add(n);
    q4_hc_post(fo_, inj_f_, r_, n_embd_, hc_, n, st_);
    hc_mix(B.head, r_, xn_, nullptr, n);
    Dev head = head_short_ ? out_q4_ : output_;   // the matrix's first rows are the common tokens'
    head.n_out = draft_rows();
    lin(head, xn_, wlogits_, n);
    finish_logits(wlogits_, n);
    for (int r = 0; r < n; ++r) likeliest(wlogits_ + (size_t) r * head.n_out, head.n_out, out + r, st_);
}

// One token through the draft block at pos() + i; its scores into logits_, and its residual streams into hn_'s
// second row for the next guess.
void Qwen4::draft_step(int32_t token, int i) {
    Layer& L = layers_[(size_t) n_layer_];
    Block& B = blocks_[(size_t) n_layer_];
    const size_t hcw = (size_t) hc_ * n_embd_;
    float* own = hn_ + hcw;
    draft_input(&token, pos_ + i, i == 0 ? hn_ : own, 1);
    attn(B, pos_ + i, 1);
    ple_read_ahead(token, pos_ + i);   // the window's token i: its rows read while the guesses after it are drafted
    q4_hc_post(ao_, inj_a_, r_, n_embd_, hc_, 1, st_);
    hc_mix(B.hc_ffn, r_, xn_, inj_f_, 1);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_, 1, st_);
    moe_router(L, 1);
    ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
    moe_shared(L, n_layer_, 1);
    tok_ = nullptr;   // a guess's row has no token of the sequence
    if (moe(L, n_layer_, 1)) moe_add(1);
    q4_hc_post(fo_, inj_f_, r_, n_embd_, hc_, 1, st_);
    ck(cudaMemcpyAsync(own, r_, hcw * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "draft");
    hc_mix(B.head, r_, xn_, nullptr, 1);
    Dev head = head_short_ ? out_q4_ : output_;   // the matrix's first rows are the common tokens'
    head.n_out = draft_rows();
    lin(head, xn_, logits_, 1);
    finish_logits(logits_, 1);
}

// ---- the sequence's state and rows

// Beside the recurrent state: the two tokens before the position (PLE's n-gram reads them), and each attention
// layer's raw indexer keys of the incomplete block the position is in, which the ring no longer has when the
// sequence comes back to that position.
size_t Qwen4::extra_bytes() const {
    return 2 * sizeof(int32_t) + (size_t) n_attn_ * (kpool_ - 1) * idx_dim_ * sizeof(uint16_t);
}

void Qwen4::load_extra(const uint8_t* src, int64_t pos) {
    int32_t prev[2];
    std::memcpy(prev, src, sizeof prev);
    if (pos >= 2) toks_[(size_t) (pos - 2)] = prev[0];
    if (pos >= 1) toks_[(size_t) (pos - 1)] = prev[1];
    src += sizeof prev;
    const size_t row = (size_t) idx_dim_ * sizeof(uint16_t);
    for (const Block& B : blocks_) {
        if (!B.ring) continue;
        for (int64_t p = pos - pos % kpool_; p < pos; ++p)
            ck(cudaMemcpy(B.ring + (size_t) (p % ring_) * idx_dim_, src + (size_t) (p % kpool_) * row, row,
                          cudaMemcpyHostToDevice),
               "load state");
        src += (size_t) (kpool_ - 1) * row;
    }
}

void Qwen4::save_layer(int il, int64_t pos, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    uint8_t* extra = dst + state_n_ * sizeof(float);
    if (B.gdn) {
        size_t n = size_t(3) * conv_dim_ + size_t(v_heads_) * s_dim_ * s_dim_;
        if (B.hist) n += size_t(ple_taps_ - 1) * ngram_ * hc_ * n_embd_;
        ck(cudaMemcpy(dst + (size_t) (B.past - state_) * sizeof(float), B.past, n * sizeof(float),
                      cudaMemcpyDeviceToHost),
           "save state");
        if (B.ple) {
            const int32_t prev[2] = {pos >= 2 ? toks_[(size_t) (pos - 2)] : -1, pos >= 1 ? toks_[(size_t) (pos - 1)] : -1};
            std::memcpy(extra, prev, sizeof prev);
        }
        return;
    }
    const size_t row = (size_t) idx_dim_ * sizeof(uint16_t), part = (size_t) (kpool_ - 1) * row;
    uint8_t* at = extra + 2 * sizeof(int32_t);
    for (int j = 0; j < il; ++j) at += blocks_[(size_t) j].ring ? part : 0;
    std::memset(at, 0, part);
    for (int64_t p = pos - pos % kpool_; p < pos; ++p)
        ck(cudaMemcpy(at + (size_t) (p % kpool_) * row, B.ring + (size_t) (p % ring_) * idx_dim_, row,
                      cudaMemcpyDeviceToHost),
           "save state");
}

// A row: each attention layer's key and value (nvfp4, q8_0 or fp16), and room for a block's indexer key, which the row
// that ends the block has.
size_t Qwen4::card_row_bytes() const {
    const size_t kv = fp4() ? 2 * fp4_row()
                    : q8() ? 2 * ((size_t) n_kv_ * head_dim_ + (size_t) n_kv_ * head_dim_ / 32 * sizeof(uint16_t))
                           : 2 * (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    return (size_t) n_attn_ * (kv + (size_t) idx_dim_ * sizeof(uint16_t));
}

namespace {
// The caches of an attention layer a row holds, in the order a row's bytes go: K then V (codes and scales apart).
struct Side {
    uint8_t* p;
    size_t row;
};
// f(p, row, count) for the runs of positions [lo, hi) whose rows are consecutive: one run when ring is 0 (a row a
// position), else the runs of rows p % ring.
template <class F>
void each_run(int64_t lo, int64_t hi, int64_t ring, F f) {
    if (ring <= 0) {
        if (hi > lo) f(lo, lo, hi - lo);
        return;
    }
    for (int64_t p = lo, c; p < hi; p += c) {
        const int64_t row = p % ring;
        c = std::min(hi - p, ring - row);
        f(p, row, c);
    }
}
}  // namespace

void Qwen4::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    const size_t crow = (size_t) n_kv_ * head_dim_, srow = crow / 32 * sizeof(uint16_t);
    const size_t key = (size_t) idx_dim_ * sizeof(uint16_t);
    const int64_t p0 = first / kpool_, p1 = (first + n) / kpool_;   // the blocks that end in these rows
    for (const Block& B : blocks_) {
        if (!B.pool || n == 0) continue;
        std::vector<Side> sides;
        if (fp4()) sides = {{B.k_fp4, fp4_row()}, {B.v_fp4, fp4_row()}};
        else if (q8()) sides = {{(uint8_t*) B.k_codes, crow}, {(uint8_t*) B.k_scales, srow}, {(uint8_t*) B.v_codes, crow},
                           {(uint8_t*) B.v_scales, srow}};
        else sides = {{(uint8_t*) B.keys, 2 * crow}, {(uint8_t*) B.vals, 2 * crow}};
        // the draft block's ring holds the last kv_ring positions written: the rows before them are saved as zeros
        const int64_t R = B.kv_ring, P = R / kpool_;
        const int64_t lo = R ? std::max(first, ring_top() - R) : first, hi = R ? std::min(first + n, ring_top()) : first + n;
        for (const Side& s : sides) {
            if (lo > first || hi < first + n) std::memset(dst, 0, (size_t) n * s.row);
            each_run(lo, hi, R, [&](int64_t p, int64_t row, int64_t c) {
                ck(cudaMemcpy(dst + (size_t) (p - first) * s.row, s.p + (size_t) row * s.row, (size_t) c * s.row,
                              B.host ? cudaMemcpyDefault : cudaMemcpyDeviceToHost),
                   "save rows");
            });
            dst += (size_t) n * s.row;
        }
        std::memset(dst, 0, (size_t) n * key);
        const int64_t bl = R ? std::max(p0, ring_top() / kpool_ - P) : p0, bh = R ? std::min(p1, ring_top() / kpool_) : p1;
        each_run(bl, bh, P, [&](int64_t b, int64_t slot, int64_t c) {
            ck(cudaMemcpy2D(dst + (size_t) (b * kpool_ + kpool_ - 1 - first) * key, kpool_ * key,
                            B.pool + (size_t) slot * idx_dim_, key, key, (size_t) c, cudaMemcpyDeviceToHost),
               "save rows");
        });
        dst += (size_t) n * key;
    }
}

void Qwen4::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    const size_t crow = (size_t) n_kv_ * head_dim_, srow = crow / 32 * sizeof(uint16_t);
    const size_t key = (size_t) idx_dim_ * sizeof(uint16_t);
    const size_t all = (size_t) count;
    const int64_t p0 = first / kpool_, p1 = (first + n) / kpool_;
    for (const Block& B : blocks_) {
        if (!B.pool || n == 0) continue;
        std::vector<Side> sides;
        if (fp4()) sides = {{B.k_fp4, fp4_row()}, {B.v_fp4, fp4_row()}};
        else if (q8()) sides = {{(uint8_t*) B.k_codes, crow}, {(uint8_t*) B.k_scales, srow}, {(uint8_t*) B.v_codes, crow},
                           {(uint8_t*) B.v_scales, srow}};
        else sides = {{(uint8_t*) B.keys, 2 * crow}, {(uint8_t*) B.vals, 2 * crow}};
        // the draft block's ring takes the last kv_ring of the rows
        const int64_t R = B.kv_ring, P = R / kpool_;
        const int64_t lo = R ? std::max(first, first + n - R) : first;
        for (const Side& s : sides) {
            each_run(lo, first + n, R, [&](int64_t p, int64_t row, int64_t c) {
                ck(cudaMemcpy(s.p + (size_t) row * s.row, src + (size_t) (p - from) * s.row, (size_t) c * s.row,
                              B.host ? cudaMemcpyDefault : cudaMemcpyHostToDevice),
                   "load rows");
            });
            src += all * s.row;
        }
        each_run(R ? std::max(p0, p1 - P) : p0, p1, P, [&](int64_t b, int64_t slot, int64_t c) {
            ck(cudaMemcpy2D(B.pool + (size_t) slot * idx_dim_, key, src + (size_t) (b * kpool_ + kpool_ - 1 - from) * key,
                            kpool_ * key, key, (size_t) c, cudaMemcpyHostToDevice),
               "load rows");
        });
        src += all * key;
        if (R) ring_top() = first + n;
        if (B.host && n > 0) {
            q4_hc_invalidate(B.hc, kpool_, first, nullptr, (int) n, st_);
            q4_hc_mirror(host_k(B), host_v(B), B.m_kc, B.m_ks, B.m_vc, B.m_vs, n_kv_ * head_dim_, first, nullptr, (int) n,
                         dense_last_ + 1, st_, fp4());
        }
    }
}

}  // namespace strata::poly
