// src/poly/qwen4_kv_nvfp4.hpp - Qwen4's native NVFP4 KV cache (--kv nvfp4): the codec and the row layout.
//
// Qwen4-35B-A3B is trained (quantization-aware) for a KV cache of E2M1 4-bit values with one unsigned E4M3 scale a
// block of 16, no rotation and no per-tensor scale; vLLM serves it with --kv-cache-dtype nvfp4.  The codec is
// upstream PolyStrata's (25c777690, qwen4_kv_nvfp4.hpp) with vLLM's own rule where the two differ: vLLM's Qwen4 store
// (vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py, _store_qat_row), which the model is served with:
//   scale = e4m3_rne(clamp(amax * fp32(1/6), 2^-9, 448))   (the 2^-9 floor: a tiny or zero block is not zeroed)
//   code  = (|x| > 0.25 s) + (|x| >= 0.75 s) + (|x| > 1.25 s) + (|x| >= 1.75 s) + (|x| > 2.5 s) + (|x| >= 3.5 s)
//           + (|x| > 5 s), with s the scale's value: exact round-to-nearest-even of x / s on {0,.5,1,1.5,2,3,4,6},
//           saturating at 6 (upstream multiplies x by an fp32 1/s, which rounds a value at a tie either way)
//   sign  = the float's sign bit; a block with a NaN or an infinity: amax = inf, scale byte 0x7F (NaN), codes
//           against s = 448.
// The value read back is e2m1 * scale, exact in fp16 (and in fp32).
//
// A head's 256 values take 144 bytes: [0, 128) the packed codes (byte i: value 2i in bits 3:0, 2i+1 in bits 7:4),
// [128, 144) the 16 scales (scale j: values 16j .. 16j + 15).  A cache row is its kv heads' 144-byte runs one after
// the other (288 bytes for Qwen4's two), the K and V caches apart.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::poly {

inline constexpr int kKvNvfp4Group = 16;

/// Bytes a head: dim / 2 packed codes and dim / 16 scales (144 for heads of 256).
inline constexpr size_t kv_nvfp4_head_bytes(int dim) { return (size_t) (dim / 2) + (size_t) (dim / kKvNvfp4Group); }
/// Bytes a cache row of kv_heads heads (one of K or V).
inline constexpr size_t kv_nvfp4_row_bytes(int kv_heads, int dim) { return (size_t) kv_heads * kv_nvfp4_head_bytes(dim); }

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_NVFP4_HD __host__ __device__ __forceinline__
#else
#define STRATA_NVFP4_HD inline
#endif

STRATA_NVFP4_HD uint32_t kv_nvfp4_bits(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __float_as_uint(x);
#else
    uint32_t b;
    std::memcpy(&b, &x, sizeof(b));
    return b;
#endif
}

STRATA_NVFP4_HD float kv_nvfp4_float(uint32_t b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(b);
#else
    float x;
    std::memcpy(&x, &b, sizeof(x));
    return x;
#endif
}

/// A 4-bit code's value: bit 3 the sign, bits 2:0 the magnitude's index in {0, .5, 1, 1.5, 2, 3, 4, 6}.  The
/// magnitudes times two are the nibbles of 0xC8643210.
STRATA_NVFP4_HD float kv_nvfp4_e2m1_to_f32(uint32_t nibble) {
    const float v = (float) ((0xC8643210u >> (4u * (nibble & 7u))) & 15u) * 0.5f;
    return (nibble & 8u) ? -v : v;
}

/// An E4M3FN byte's value (0x7F and 0xFF are NaN; the sign bit is never set by the store).
STRATA_NVFP4_HD float kv_nvfp4_ue4m3_to_f32(uint32_t c) {
    c &= 0xFFu;
    const bool neg = (c & 0x80u) != 0;
    c &= 0x7Fu;
    float v;
    if (c == 0x7Fu) v = kv_nvfp4_float(0x7FC00000u);
    else if (c < 8u) v = (float) c * (1.0f / 512.0f);
    else v = kv_nvfp4_float(((((c >> 3) + 120u) << 23) | ((c & 7u) << 20)));
    return neg ? -v : v;
}

/// A non-negative float as E4M3FN, round-to-nearest-even, saturating at 448 (0x7E); 0 or less, and NaN, give 0.
/// The same bytes as cvt.rn.satfinite.e4m3x2.f32 for every x in [0, 448] (the test checks it on the card).
STRATA_NVFP4_HD uint32_t kv_nvfp4_f32_to_ue4m3(float x) {
    if (!(x > 0.0f)) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    if (x < 0.015625f) {   // subnormal: units of 2^-9
        const float v = x * 512.0f;
        int n = (int) v;
        const float f = v - (float) n;
        if (f > 0.5f || (f == 0.5f && (n & 1) != 0)) ++n;
        return (uint32_t) n;   // 8 is 0x08, 2^-6, the smallest normal
    }
    const uint32_t bits = kv_nvfp4_bits(x);
    const uint32_t rounded = bits + (0x7FFFFu + ((bits >> 20) & 1u));
    const uint32_t code = ((((rounded >> 23) & 0xFFu) - 120u) << 3) | ((rounded >> 20) & 7u);
    return code > 0x7Eu ? 0x7Eu : code;
}

/// vLLM's scale of a block whose largest magnitude is amax (inf for a block with a NaN or an infinity): its byte.
STRATA_NVFP4_HD uint32_t kv_nvfp4_scale_byte(float amax) {
    if (!(amax < INFINITY)) return 0x7Fu;
    const float s = fminf(fmaxf(amax * (1.0f / 6.0f), 0.001953125f), 448.0f);   // clamp(amax / 6, 2^-9, 448)
    return kv_nvfp4_f32_to_ue4m3(s);
}

/// The scale's value the codes are rounded against (448 for the NaN byte, as vLLM's clamp of inf).
STRATA_NVFP4_HD float kv_nvfp4_code_scale(float amax) {
    if (!(amax < INFINITY)) return 448.0f;
    return kv_nvfp4_ue4m3_to_f32(kv_nvfp4_scale_byte(amax));
}

/// The magnitude code of |x| = a against scale value s: comparisons with exact multiples of s, alternating > and >=
/// so that a tie goes to the even code (vLLM's _store_qat_row).  NaN gives 0.
STRATA_NVFP4_HD uint32_t kv_nvfp4_mag_code(float a, float s) {
    return (uint32_t) (a > 0.25f * s) + (uint32_t) (a >= 0.75f * s) + (uint32_t) (a > 1.25f * s) +
           (uint32_t) (a >= 1.75f * s) + (uint32_t) (a > 2.5f * s) + (uint32_t) (a >= 3.5f * s) +
           (uint32_t) (a > 5.0f * s);
}

/// A value's 4-bit code against scale value s.
STRATA_NVFP4_HD uint32_t kv_nvfp4_code(float x, float s) {
    return kv_nvfp4_mag_code(fabsf(x), s) | ((kv_nvfp4_bits(x) >> 31) << 3);
}

/// A block's largest magnitude as vLLM's store takes it: NaN counts as infinity.
STRATA_NVFP4_HD float kv_nvfp4_absmax(float acc, float x) {
    const float a = fabsf(x);
    return fmaxf(acc, a == a ? a : INFINITY);
}

#undef STRATA_NVFP4_HD

/// The host's reference: one head of dim values (dim a multiple of 16) into its kv_nvfp4_head_bytes(dim) bytes.
inline void kv_nvfp4_quantize_head_host(const float* x, int dim, uint8_t* out) {
    const int packed = dim / 2;
    for (int g = 0; g < dim / kKvNvfp4Group; ++g) {
        const float* xg = x + g * kKvNvfp4Group;
        float amax = 0.0f;
        for (int i = 0; i < kKvNvfp4Group; ++i) amax = kv_nvfp4_absmax(amax, xg[i]);
        out[packed + g] = (uint8_t) kv_nvfp4_scale_byte(amax);
        const float s = kv_nvfp4_code_scale(amax);
        for (int i = 0; i < kKvNvfp4Group; i += 2)
            out[g * (kKvNvfp4Group / 2) + i / 2] =
                (uint8_t) (kv_nvfp4_code(xg[i], s) | (kv_nvfp4_code(xg[i + 1], s) << 4));
    }
}

/// The host's reference read of one head.
inline void kv_nvfp4_dequantize_head_host(const uint8_t* in, int dim, float* out) {
    const int packed = dim / 2;
    for (int i = 0; i < dim; ++i) {
        const uint32_t nib = (i & 1) ? (in[i >> 1] >> 4) : (in[i >> 1] & 0xFu);
        out[i] = kv_nvfp4_e2m1_to_f32(nib) * kv_nvfp4_ue4m3_to_f32(in[packed + (i >> 4)]);
    }
}

}  // namespace strata::poly
