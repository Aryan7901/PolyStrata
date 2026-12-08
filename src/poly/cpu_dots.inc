// src/poly/cpu_dots.inc - the CPU experts' own dot products (cpu_experts.cpp), written once and compiled for each
// instruction set that has a byte dot product.  cpu_experts.cpp includes this file inside a namespace per set, with
//   KT              the functions' target attribute
//   DPBUSD(a, u, s) a plus the sums of each four products of u's unsigned bytes and s's signed ones (vpdpbusd)
//   DPWSSD(a, b, c) a plus the sums of each two products of b's and c's signed 16-bit values (vpdpwssd)
// The sets compute the same integers and the same float operations in the same order, so the same bits: the AVX-512
// VNNI build (Zen 4, which has no AVX-VNNI) gives what the AVX-VNNI one gives.
//
// The types it reads (Ready, ReadyK4, Ready32, the block layouts and the tables) are cpu_experts.cpp's.

// ---- NVFP4 x Q8_0 -------------------------------------------------------------------------------------------------

// One block of one row into acc: the scale lanes of A are (s0 x4, s2 x4), of B (s1 x4, s3 x4).
KT inline void fp4_block(const block_nvfp4& x, const Ready& r, __m256& acc, const __m256i lut, const __m256i m4) {
    // lanes: lane 0 = qs 0..15 (sub 0, 1), lane 1 = qs 16..31 (sub 2, 3)
    const __m256i qs = _mm256_loadu2_m128i((const __m128i*) (x.qs + 16), (const __m128i*) x.qs);
    const __m256i lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(qs, m4));
    const __m256i hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(qs, 4), m4));
    const __m256i wa = _mm256_unpacklo_epi64(lo, hi);   // lane 0: sub 0, lane 1: sub 2
    const __m256i wb = _mm256_unpackhi_epi64(lo, hi);   // lane 0: sub 1, lane 1: sub 3
    __m256i sa = DPBUSD(_mm256_setzero_si256(), wa, _mm256_loadu_si256((const __m256i*) r.a));
    __m256i sb = DPBUSD(_mm256_setzero_si256(), wb, _mm256_loadu_si256((const __m256i*) r.b));
    sa = _mm256_sub_epi32(sa, _mm256_loadu_si256((const __m256i*) r.ca));
    sb = _mm256_sub_epi32(sb, _mm256_loadu_si256((const __m256i*) r.cb));
    int32_t d4;
    std::memcpy(&d4, x.d, 4);
    const __m128i di = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(d4));
    // ggml_ue4m3_to_fp32 without a gather (slow on the E-cores): 2^(e-7) (1 + m/8) / 2 = float bits (e + 119, m),
    // m 2^-10 where e is 0, and 0 for 0x7f
    const __m128i e = _mm_and_si128(_mm_srli_epi32(di, 3), _mm_set1_epi32(15));
    const __m128i m = _mm_and_si128(di, _mm_set1_epi32(7));
    const __m128 normal = _mm_castsi128_ps(
        _mm_or_si128(_mm_slli_epi32(_mm_add_epi32(e, _mm_set1_epi32(119)), 23), _mm_slli_epi32(m, 20)));
    const __m128 sub = _mm_mul_ps(_mm_cvtepi32_ps(m), _mm_set1_ps(0.0009765625f));
    __m128 ue = _mm_blendv_ps(normal, sub, _mm_castsi128_ps(_mm_cmpeq_epi32(e, _mm_setzero_si128())));
    ue = _mm_andnot_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(di, _mm_set1_epi32(0x7f)), _mm_set1_epi32(0x7f))), ue);
    const __m128 sc = _mm_mul_ps(ue, _mm_loadu_ps(r.dy));   // s0..s3
    const __m256 sc8 = _mm256_castps128_ps256(sc);
    const __m256 scale_a = _mm256_permutevar8x32_ps(sc8, _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2));
    const __m256 scale_b = _mm256_permutevar8x32_ps(sc8, _mm256_setr_epi32(1, 1, 1, 1, 3, 3, 3, 3));
    acc = _mm256_fmadd_ps(scale_a, _mm256_cvtepi32_ps(sa), acc);
    acc = _mm256_fmadd_ps(scale_b, _mm256_cvtepi32_ps(sb), acc);
}

KT inline float hsum8(__m256 v) {
    const __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 t = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(t, _mm_movehdup_ps(t)));
}

// rows w0 and w1 (nb blocks each) against one ready activation
KT void fp4_dot2(const block_nvfp4* w0, const block_nvfp4* w1, const Ready* r, int nb, float* s0, float* s1) {
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kFp4Plus12));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        fp4_block(w0[ib], r[ib], a0, lut, m4);
        fp4_block(w1[ib], r[ib], a1, lut, m4);
    }
    *s0 = hsum8(a0);
    *s1 = hsum8(a1);
}

KT float fp4_dot1(const block_nvfp4* w, const Ready* r, int nb) {
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kFp4Plus12));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        fp4_block(w[ib], r[ib], a0, lut, m4);
        fp4_block(w[ib + 1], r[ib + 1], a1, lut, m4);
    }
    for (; ib < nb; ++ib) fp4_block(w[ib], r[ib], a0, lut, m4);
    return hsum8(_mm256_add_ps(a0, a1));
}

// ---- IQ4_XS x Q8_K ------------------------------------------------------------------------------------------------
// ggml's ggml_vec_dot_iq4_xs_q8_K looks the codes up as signed bytes and multiplies them with sign + maddubs + madd
// for every row.  Here a code looks up its value + 128 (unsigned, 1..241) so one vpdpbusd multiplies and sums four,
// and the 128 is taken off with the activation's sums (ReadyK4::corr, made once a call).  A super-block's sum is
// the integer ggml's is, (ls - 32) times each sub-block's; only the float adds of the lanes come in another order.

// The 8 sub-blocks' scales of a super-block, ls - 32, as int32 lanes
KT inline __m256i iq4xs_scales(const block_iq4_xs& x) {
    uint32_t sl;
    std::memcpy(&sl, x.scales_l, 4);
    const __m256i lo = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) sl),
                                                          _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)),
                                        _mm256_set1_epi32(0xf));
    const __m256i hi = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) x.scales_h),
                                                          _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)),
                                        _mm256_set1_epi32(3));
    return _mm256_sub_epi32(_mm256_or_si256(lo, _mm256_slli_epi32(hi, 4)), _mm256_set1_epi32(32));
}

// pair p (sub-blocks 2p and 2p + 1) of one row: lanes 0-3 sub-block 2p, 4-7 sub-block 2p + 1, times their scales
KT inline __m256i iq4xs_pair(const uint8_t* qs, const __m256i al, const __m256i ah, const __m256i corr,
                             const __m256i sc, const __m256i idx, const __m256i lut, const __m256i m4) {
    const __m256i q = _mm256_loadu_si256((const __m256i*) qs);   // lane 0: sub-block 2p's 16 bytes, lane 1: 2p + 1's
    const __m256i lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(q, m4));
    const __m256i hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q, 4), m4));
    const __m256i d = _mm256_sub_epi32(DPBUSD(DPBUSD(_mm256_setzero_si256(), lo, al), hi, ah), corr);
    return _mm256_mullo_epi32(d, _mm256_permutevar8x32_epi32(sc, idx));
}

// rows w0 and w1 (nb super-blocks each) against one ready activation
KT void iq4xs_dot2(const block_iq4_xs* w0, const block_iq4_xs* w1, const ReadyK4* r, int nb, float* s0, float* s1) {
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kIq4Plus128));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i idx[4] = {_mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1), _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3),
                            _mm256_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5), _mm256_setr_epi32(6, 6, 6, 6, 7, 7, 7, 7)};
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const ReadyK4& R = r[ib];
        const block_iq4_xs& x0 = w0[ib];
        const block_iq4_xs& x1 = w1[ib];
        const __m256i sc0 = iq4xs_scales(x0), sc1 = iq4xs_scales(x1);
        __m256i i0 = _mm256_setzero_si256(), i1 = _mm256_setzero_si256();
        for (int p = 0; p < 4; ++p) {
            const __m256i al = _mm256_load_si256((const __m256i*) R.lo[p]);
            const __m256i ah = _mm256_load_si256((const __m256i*) R.hi[p]);
            const __m256i c = _mm256_load_si256((const __m256i*) R.corr[p]);
            i0 = _mm256_add_epi32(i0, iq4xs_pair(x0.qs + 32 * p, al, ah, c, sc0, idx[p], lut, m4));
            i1 = _mm256_add_epi32(i1, iq4xs_pair(x1.qs + 32 * p, al, ah, c, sc1, idx[p], lut, m4));
        }
        a0 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(x0.d) * R.d), _mm256_cvtepi32_ps(i0), a0);
        a1 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(x1.d) * R.d), _mm256_cvtepi32_ps(i1), a1);
    }
    *s0 = hsum8(a0);
    *s1 = hsum8(a1);
}

// ---- IQ4_NL and Q5_0 x Q8_0 ---------------------------------------------------------------------------------------
// Two 32-value blocks a step (Ready32): a block's 16 bytes of codes in each 128-bit lane, the low nibbles against
// the activation's values 0..15 and the high ones against 16..31.  IQ4_NL looks its codes up as value + 128; Q5_0's
// codes with their fifth bit are value + 16 as they are.  The offset comes off with the activation's sums.

// [d(b) x4, d(b + 1) x4] of two fp16 block scales
KT inline __m256 scale_pair(uint16_t d0, uint16_t d1) {
    const __m128i h = _mm_shuffle_epi8(_mm_cvtsi32_si128((int) (d0 | (uint32_t) d1 << 16)),
                                       _mm_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3));
    return _mm256_cvtph_ps(h);
}

KT float iq4nl_dot1(const block_iq4_nl* w, const Ready32* r, int nb) {
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kIq4Plus128));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int i = 0; i + 1 < nb; i += 2) {
        const Ready32& R = r[i / 2];
        const __m256i q = _mm256_loadu2_m128i((const __m128i*) w[i + 1].qs, (const __m128i*) w[i].qs);
        const __m256i lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(q, m4));
        const __m256i hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q, 4), m4));
        __m256i d = DPBUSD(_mm256_setzero_si256(), lo, _mm256_load_si256((const __m256i*) R.lo));
        d = DPBUSD(d, hi, _mm256_load_si256((const __m256i*) R.hi));
        d = _mm256_sub_epi32(d, _mm256_slli_epi32(_mm256_load_si256((const __m256i*) R.sum), 7));
        const __m256 s = _mm256_mul_ps(scale_pair(w[i].d, w[i + 1].d), _mm256_load_ps(R.dy));
        if (i & 2) a1 = _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(d), a1);
        else a0 = _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(d), a0);
    }
    return hsum8(_mm256_add_ps(a0, a1));
}

// Q5_0's fifth bits of two blocks' values: of values 0..15 (lo) or 16..31 (hi), as 0 or 16 in the codes' bytes
KT inline __m256i q50_bits(const __m256i hv, const __m256i spread, const __m256i sel) {
    const __m256i b = _mm256_and_si256(_mm256_shuffle_epi8(hv, spread), sel);
    return _mm256_and_si256(_mm256_cmpeq_epi8(b, sel), _mm256_set1_epi8(0x10));
}

KT float q50_dot1(const block_q5_0* w, const Ready32* r, int nb) {
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    // the bytes of qh each value's bit is in: values 0..7 byte 0, 8..15 byte 1 (lo), 16..23 byte 2, 24..31 byte 3
    const __m256i spread_lo = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                               0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m256i spread_hi = _mm256_setr_epi8(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
                                               2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i sel = _mm256_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
                                         1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int i = 0; i + 1 < nb; i += 2) {
        const Ready32& R = r[i / 2];
        uint32_t h0, h1;
        std::memcpy(&h0, w[i].qh, 4);
        std::memcpy(&h1, w[i + 1].qh, 4);
        const __m256i hv = _mm256_set_m128i(_mm_cvtsi32_si128((int) h1), _mm_cvtsi32_si128((int) h0));
        const __m256i q = _mm256_loadu2_m128i((const __m128i*) w[i + 1].qs, (const __m128i*) w[i].qs);
        const __m256i lo = _mm256_or_si256(_mm256_and_si256(q, m4), q50_bits(hv, spread_lo, sel));
        const __m256i hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), m4), q50_bits(hv, spread_hi, sel));
        __m256i d = DPBUSD(_mm256_setzero_si256(), lo, _mm256_load_si256((const __m256i*) R.lo));
        d = DPBUSD(d, hi, _mm256_load_si256((const __m256i*) R.hi));
        d = _mm256_sub_epi32(d, _mm256_slli_epi32(_mm256_load_si256((const __m256i*) R.sum), 4));
        const __m256 s = _mm256_mul_ps(scale_pair(w[i].d, w[i + 1].d), _mm256_load_ps(R.dy));
        if (i & 2) a1 = _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(d), a1);
        else a0 = _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(d), a0);
    }
    return hsum8(_mm256_add_ps(a0, a1));
}

// ---- Q4_K and Q5_K x Q8_K -----------------------------------------------------------------------------------------
// ggml's products (ggml_vec_dot_q4_K_q8_K, ggml_vec_dot_q5_K_q8_K) multiply a sub-block's 32 codes with maddubs, its
// scale in with madd, and add.  Here one vpdpbusd multiplies and sums each four codes, and one vpdpwssd multiplies
// those sums by the scale and adds them in: the scale in each lane's low 16 bits and 0 in the high ones, as a sum of
// four fits 16 bits (31 * 128 * 4).  Every lane holds ggml's integer, and the mins and the float operations are
// ggml's in ggml's order: the same bits as ggml's AVX2 products.

template <bool kQ5> using KBlock = std::conditional_t<kQ5, block_q5_K, block_q4_K>;

// ggml's unpacking of the 6-bit scales: u[0..1] the 8 sub-blocks' scales, u[2..3] their mins, a byte each
inline void k_scales(const uint8_t* s12, uint32_t u[4]) {
    constexpr uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    std::memcpy(u, s12, 12);
    u[3] = ((u[2] >> 4) & kmask2) | (((u[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = u[1] & kmask1;
    u[1] = (u[2] & kmask2) | (((u[0] >> 6) & kmask3) << 4);
    u[2] = uaux;
    u[0] &= kmask1;
}

// bit B of each byte of qh at bit 4 (16 in the code), the others 0.  A 16-bit shift by at most 4 moves no bit the
// mask keeps across a byte.
template <int B> KT inline __m256i k_bit4(__m256i qh) {
    __m256i v = qh;
    if constexpr (B < 4) v = _mm256_slli_epi16(qh, 4 - B);
    else if constexpr (B > 4) v = _mm256_srli_epi16(qh, B - 4);
    return _mm256_and_si256(v, _mm256_set1_epi8(0x10));
}

// values 64J .. 64J + 63 of a super-block (sub-blocks 2J and 2J + 1, the low and high nibbles of qs[32J ..)) into
// the scaled sums s; sc: lane t the scale of sub-block t
template <int J, bool kQ5>
KT inline __m256i k_step(__m256i s, const uint8_t* qs, __m256i qh, const int8_t* q8, __m256i sc) {
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i q = _mm256_loadu_si256((const __m256i*) (qs + 32 * J));
    __m256i lo = _mm256_and_si256(q, m4);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
    if constexpr (kQ5) {
        lo = _mm256_or_si256(lo, k_bit4<2 * J>(qh));
        hi = _mm256_or_si256(hi, k_bit4<2 * J + 1>(qh));
    }
    const __m256i z = _mm256_setzero_si256();
    const __m256i y0 = _mm256_loadu_si256((const __m256i*) (q8 + 64 * J));
    const __m256i y1 = _mm256_loadu_si256((const __m256i*) (q8 + 64 * J + 32));
    s = DPWSSD(s, DPBUSD(z, lo, y0), _mm256_permutevar8x32_epi32(sc, _mm256_set1_epi32(2 * J)));
    return DPWSSD(s, DPBUSD(z, hi, y1), _mm256_permutevar8x32_epi32(sc, _mm256_set1_epi32(2 * J + 1)));
}

// one super-block of one row: d times its scaled sums into acc, its mins into acc_m (Q4_K) or summs (Q5_K), as
// ggml's.  q8s: the activation's sums of each sub-block (bsums by twos).
template <bool kQ5>
KT inline void k_block(const KBlock<kQ5>& x, const block_q8_K& y, __m128i q8s, __m256& acc, __m128& acc_m,
                       float& summs) {
    const float d = y.d * _cvtsh_ss(x.d);
    const float dmin = -y.d * _cvtsh_ss(x.dmin);
    uint32_t u[4];
    k_scales(x.scales, u);
    const __m256i ms = _mm256_cvtepu8_epi16(_mm_set_epi32((int) u[3], (int) u[2], (int) u[1], (int) u[0]));
    const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(ms, 1), q8s);
    if constexpr (kQ5) {
        const __m128i z = _mm_setzero_si128();
        summs += dmin * _mm_extract_epi32(_mm_hadd_epi32(_mm_hadd_epi32(prod, z), z), 0);
    } else {
        acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);
    }
    const __m256i sc = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(ms));
    __m256i qh = _mm256_setzero_si256();
    if constexpr (kQ5) qh = _mm256_loadu_si256((const __m256i*) x.qh);
    __m256i s = _mm256_setzero_si256();
    s = k_step<0, kQ5>(s, x.qs, qh, y.qs, sc);
    s = k_step<1, kQ5>(s, x.qs, qh, y.qs, sc);
    s = k_step<2, kQ5>(s, x.qs, qh, y.qs, sc);
    s = k_step<3, kQ5>(s, x.qs, qh, y.qs, sc);
    acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(s), acc);
}

KT inline __m128i k_q8s(const block_q8_K& y) {
    const __m256i b = _mm256_loadu_si256((const __m256i*) y.bsums);
    return _mm_hadd_epi16(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1));
}

template <bool kQ5> KT inline float k_total(__m256 acc, __m128 acc_m, float summs) {
    if constexpr (kQ5) {
        return hsum8(acc) + summs;
    } else {
        acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
        acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));
        return hsum8(acc) + _mm_cvtss_f32(acc_m);
    }
}

// rows w0 and w1 (nb super-blocks each) against one activation
template <bool kQ5>
KT void k_dot2(const KBlock<kQ5>* w0, const KBlock<kQ5>* w1, const block_q8_K* y, int nb, float* s0, float* s1) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m128 m0 = _mm_setzero_ps(), m1 = _mm_setzero_ps();
    float sm0 = 0.f, sm1 = 0.f;
    for (int i = 0; i < nb; ++i) {
        const __m128i q8s = k_q8s(y[i]);
        k_block<kQ5>(w0[i], y[i], q8s, a0, m0, sm0);
        k_block<kQ5>(w1[i], y[i], q8s, a1, m1, sm1);
    }
    *s0 = k_total<kQ5>(a0, m0, sm0);
    *s1 = k_total<kQ5>(a1, m1, sm1);
}

template <bool kQ5>
KT float k_dot1(const KBlock<kQ5>* w, const block_q8_K* y, int nb) {
    __m256 a = _mm256_setzero_ps();
    __m128 m = _mm_setzero_ps();
    float sm = 0.f;
    for (int i = 0; i < nb; ++i) k_block<kQ5>(w[i], y[i], k_q8s(y[i]), a, m, sm);
    return k_total<kQ5>(a, m, sm);
}

// ---- Q6_K x Q8_K -------------------------------------------------------------------------------------------------
// ggml's product (ggml_vec_dot_q6_K_q8_K) puts each 32 values' 6-bit codes (0..63; the -32 is left for the end)
// together with masks and shifts, multiplies them with maddubs, the 16-value scales in with madd, adds, and takes
// 32 times the scales times the activation's sums of 16 off.  Here the codes are put together the same way, one
// vpdpbusd multiplies and sums each four and one vpdpwssd multiplies those sums by the scale and adds them in: a
// sum of four fits 16 bits (63 * 128 * 4 < 2^15), and the scale goes in each lane's low 16 bits, sign-extended
// there, with 0 in the high ones.  Lane k of 32 values takes their scale (32g + 4k) / 16 as ggml's madd does, so
// every lane holds ggml's integer; the -32 is ggml's madd of the sums, and the float operations are ggml's in
// ggml's order: the same bits as ggml's AVX2 product.

// values 32G .. 32G + 31 of a super-block: their codes q (unsigned) against q8, times the scales of their two
// 16-value halves (lanes 0-3 and 4-7 of sc, a scale a lane), into s
template <int G>
KT inline __m256i q6k_step(__m256i s, __m256i q, const int8_t* q8, __m256i sc) {
    const __m256i y = _mm256_loadu_si256((const __m256i*) (q8 + 32 * G));
    constexpr int a = (2 * G) % 8, b = (2 * G + 1) % 8;
    const __m256i scg = _mm256_permutevar8x32_epi32(sc, _mm256_setr_epi32(a, a, a, a, b, b, b, b));
    return DPWSSD(s, DPBUSD(_mm256_setzero_si256(), q, y), scg);
}

KT inline void q6k_block(const block_q6_K& x, const block_q8_K& y, __m256& acc) {
    const __m256i m3 = _mm256_set1_epi8(3), m15 = _mm256_set1_epi8(15);
    const float d = y.d * _cvtsh_ss(x.d);
    const __m128i scales = _mm_loadu_si128((const __m128i*) x.scales);
    const __m256i q8sclsub = _mm256_slli_epi32(
        _mm256_madd_epi16(_mm256_loadu_si256((const __m256i*) y.bsums), _mm256_cvtepi8_epi16(scales)), 5);
    const __m256i low16 = _mm256_set1_epi32(0xffff);
    const __m256i sc_lo = _mm256_and_si256(_mm256_cvtepi8_epi32(scales), low16);                       // 0..7
    const __m256i sc_hi = _mm256_and_si256(_mm256_cvtepi8_epi32(_mm_srli_si128(scales, 8)), low16);   // 8..15
    __m256i s = _mm256_setzero_si256();
    // values 0..127 (j = 0) and 128..255 (j = 1): ql[64j ..) and qh[32j ..), as ggml unpacks them
    for (int j = 0; j < 2; ++j) {
        const __m256i l1 = _mm256_loadu_si256((const __m256i*) (x.ql + 64 * j));
        const __m256i l2 = _mm256_loadu_si256((const __m256i*) (x.ql + 64 * j + 32));
        const __m256i h = _mm256_loadu_si256((const __m256i*) (x.qh + 32 * j));
        const __m256i q0 = _mm256_or_si256(_mm256_and_si256(l1, m15), _mm256_slli_epi16(_mm256_and_si256(h, m3), 4));
        const __m256i q1 = _mm256_or_si256(_mm256_and_si256(l2, m15),
                                           _mm256_slli_epi16(_mm256_and_si256(h, _mm256_set1_epi8(12)), 2));
        const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m15),
                                           _mm256_and_si256(h, _mm256_set1_epi8(48)));
        const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l2, 4), m15),
                                           _mm256_srli_epi16(_mm256_and_si256(h, _mm256_set1_epi8(-64)), 2));
        if (j == 0) {
            s = q6k_step<0>(s, q0, y.qs, sc_lo);
            s = q6k_step<1>(s, q1, y.qs, sc_lo);
            s = q6k_step<2>(s, q2, y.qs, sc_lo);
            s = q6k_step<3>(s, q3, y.qs, sc_lo);
        } else {
            s = q6k_step<4>(s, q0, y.qs, sc_hi);
            s = q6k_step<5>(s, q1, y.qs, sc_hi);
            s = q6k_step<6>(s, q2, y.qs, sc_hi);
            s = q6k_step<7>(s, q3, y.qs, sc_hi);
        }
    }
    s = _mm256_sub_epi32(s, q8sclsub);
    acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(s), acc);
}

KT float q6k_dot1(const block_q6_K* w, const block_q8_K* y, int nb) {
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) q6k_block(w[i], y[i], acc);
    return hsum8(acc);
}

// ---- one weight row against several activation rows ----------------------------------------------------------
// An expert's row against the activations of the R tokens of a call that chose that expert (a window's tokens): the
// row's codes and scales are unpacked once for all R, and each token's integer sums, its float operations and their
// order are those of the one-row product above (iq4xs_dot2 / k_dot2 / k_dot1 for one of its rows, q6k_dot1), so
// each result is that product's bits.  The unpacking is most of a one-row product's work, and a window's tokens that
// share an expert took it once each.  R is 1 to 4: more rows' accumulators do not fit the registers.

template <int R>
KT void iq4xs_rows(const block_iq4_xs* w, const ReadyK4* const* r, int nb, float* s) {
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kIq4Plus128));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i idx[4] = {_mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1), _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3),
                            _mm256_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5), _mm256_setr_epi32(6, 6, 6, 6, 7, 7, 7, 7)};
    __m256 a[R];
    for (int k = 0; k < R; ++k) a[k] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const block_iq4_xs& x = w[ib];
        const __m256i sc = iq4xs_scales(x);
        __m256i acc[R];
        for (int k = 0; k < R; ++k) acc[k] = _mm256_setzero_si256();
        for (int p = 0; p < 4; ++p) {
            const __m256i q = _mm256_loadu_si256((const __m256i*) (x.qs + 32 * p));
            const __m256i lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(q, m4));
            const __m256i hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q, 4), m4));
            const __m256i scp = _mm256_permutevar8x32_epi32(sc, idx[p]);
            for (int k = 0; k < R; ++k) {
                const ReadyK4& Q = r[k][ib];
                const __m256i al = _mm256_load_si256((const __m256i*) Q.lo[p]);
                const __m256i ah = _mm256_load_si256((const __m256i*) Q.hi[p]);
                const __m256i c = _mm256_load_si256((const __m256i*) Q.corr[p]);
                const __m256i d = _mm256_sub_epi32(DPBUSD(DPBUSD(_mm256_setzero_si256(), lo, al), hi, ah), c);
                acc[k] = _mm256_add_epi32(acc[k], _mm256_mullo_epi32(d, scp));
            }
        }
        for (int k = 0; k < R; ++k)
            a[k] = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(x.d) * r[k][ib].d), _mm256_cvtepi32_ps(acc[k]), a[k]);
    }
    for (int k = 0; k < R; ++k) s[k] = hsum8(a[k]);
}

// k_step for R activations: values 64J .. 64J + 63 of the super-block, unpacked once
template <int J, bool kQ5, int R>
KT inline void k_rows_step(__m256i* acc, const uint8_t* qs, __m256i qh, const block_q8_K* const* y, int i, __m256i sc) {
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i q = _mm256_loadu_si256((const __m256i*) (qs + 32 * J));
    __m256i lo = _mm256_and_si256(q, m4);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
    if constexpr (kQ5) {
        lo = _mm256_or_si256(lo, k_bit4<2 * J>(qh));
        hi = _mm256_or_si256(hi, k_bit4<2 * J + 1>(qh));
    }
    const __m256i scl = _mm256_permutevar8x32_epi32(sc, _mm256_set1_epi32(2 * J));
    const __m256i sch = _mm256_permutevar8x32_epi32(sc, _mm256_set1_epi32(2 * J + 1));
    const __m256i z = _mm256_setzero_si256();
    for (int k = 0; k < R; ++k) {
        const int8_t* q8 = y[k][i].qs;
        const __m256i y0 = _mm256_loadu_si256((const __m256i*) (q8 + 64 * J));
        const __m256i y1 = _mm256_loadu_si256((const __m256i*) (q8 + 64 * J + 32));
        acc[k] = DPWSSD(acc[k], DPBUSD(z, lo, y0), scl);
        acc[k] = DPWSSD(acc[k], DPBUSD(z, hi, y1), sch);
    }
}

template <bool kQ5, int R>
KT void k_rows(const KBlock<kQ5>* w, const block_q8_K* const* y, int nb, float* s) {
    __m256 a[R];
    __m128 m[R];
    float sm[R];
    for (int k = 0; k < R; ++k) a[k] = _mm256_setzero_ps(), m[k] = _mm_setzero_ps(), sm[k] = 0.f;
    for (int i = 0; i < nb; ++i) {
        const KBlock<kQ5>& x = w[i];
        uint32_t u[4];
        k_scales(x.scales, u);
        const __m256i ms = _mm256_cvtepu8_epi16(_mm_set_epi32((int) u[3], (int) u[2], (int) u[1], (int) u[0]));
        const __m128i mins = _mm256_extracti128_si256(ms, 1);
        const __m256i sc = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(ms));
        __m256i qh = _mm256_setzero_si256();
        if constexpr (kQ5) qh = _mm256_loadu_si256((const __m256i*) x.qh);
        __m256i acc[R];
        for (int k = 0; k < R; ++k) acc[k] = _mm256_setzero_si256();
        k_rows_step<0, kQ5, R>(acc, x.qs, qh, y, i, sc);
        k_rows_step<1, kQ5, R>(acc, x.qs, qh, y, i, sc);
        k_rows_step<2, kQ5, R>(acc, x.qs, qh, y, i, sc);
        k_rows_step<3, kQ5, R>(acc, x.qs, qh, y, i, sc);
        for (int k = 0; k < R; ++k) {   // k_block's float part, as it has it
            const block_q8_K& Y = y[k][i];
            const float d = Y.d * _cvtsh_ss(x.d);
            const float dmin = -Y.d * _cvtsh_ss(x.dmin);
            const __m128i prod = _mm_madd_epi16(mins, k_q8s(Y));
            if constexpr (kQ5) {
                const __m128i z = _mm_setzero_si128();
                sm[k] += dmin * _mm_extract_epi32(_mm_hadd_epi32(_mm_hadd_epi32(prod, z), z), 0);
            } else {
                m[k] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), m[k]);
            }
            a[k] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc[k]), a[k]);
        }
    }
    for (int k = 0; k < R; ++k) s[k] = k_total<kQ5>(a[k], m[k], sm[k]);
}

template <int G, int R>
KT inline void q6k_rows_step(__m256i* acc, __m256i q, const block_q8_K* const* y, int i, __m256i sc) {
    constexpr int a = (2 * G) % 8, b = (2 * G + 1) % 8;
    const __m256i scg = _mm256_permutevar8x32_epi32(sc, _mm256_setr_epi32(a, a, a, a, b, b, b, b));
    for (int k = 0; k < R; ++k) {
        const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[k][i].qs + 32 * G));
        acc[k] = DPWSSD(acc[k], DPBUSD(_mm256_setzero_si256(), q, yv), scg);
    }
}

template <int R>
KT void q6k_rows(const block_q6_K* w, const block_q8_K* const* y, int nb, float* s) {
    const __m256i m3 = _mm256_set1_epi8(3), m15 = _mm256_set1_epi8(15);
    const __m256i low16 = _mm256_set1_epi32(0xffff);
    __m256 a[R];
    for (int k = 0; k < R; ++k) a[k] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const block_q6_K& x = w[i];
        const __m128i scales = _mm_loadu_si128((const __m128i*) x.scales);
        const __m256i sc_lo = _mm256_and_si256(_mm256_cvtepi8_epi32(scales), low16);
        const __m256i sc_hi = _mm256_and_si256(_mm256_cvtepi8_epi32(_mm_srli_si128(scales, 8)), low16);
        __m256i acc[R];
        for (int k = 0; k < R; ++k) acc[k] = _mm256_setzero_si256();
        for (int j = 0; j < 2; ++j) {
            const __m256i l1 = _mm256_loadu_si256((const __m256i*) (x.ql + 64 * j));
            const __m256i l2 = _mm256_loadu_si256((const __m256i*) (x.ql + 64 * j + 32));
            const __m256i h = _mm256_loadu_si256((const __m256i*) (x.qh + 32 * j));
            const __m256i q0 = _mm256_or_si256(_mm256_and_si256(l1, m15), _mm256_slli_epi16(_mm256_and_si256(h, m3), 4));
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(l2, m15),
                                               _mm256_slli_epi16(_mm256_and_si256(h, _mm256_set1_epi8(12)), 2));
            const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m15),
                                               _mm256_and_si256(h, _mm256_set1_epi8(48)));
            const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l2, 4), m15),
                                               _mm256_srli_epi16(_mm256_and_si256(h, _mm256_set1_epi8(-64)), 2));
            if (j == 0) {
                q6k_rows_step<0, R>(acc, q0, y, i, sc_lo);
                q6k_rows_step<1, R>(acc, q1, y, i, sc_lo);
                q6k_rows_step<2, R>(acc, q2, y, i, sc_lo);
                q6k_rows_step<3, R>(acc, q3, y, i, sc_lo);
            } else {
                q6k_rows_step<4, R>(acc, q0, y, i, sc_hi);
                q6k_rows_step<5, R>(acc, q1, y, i, sc_hi);
                q6k_rows_step<6, R>(acc, q2, y, i, sc_hi);
                q6k_rows_step<7, R>(acc, q3, y, i, sc_hi);
            }
        }
        const __m256i sc16 = _mm256_cvtepi8_epi16(scales);
        for (int k = 0; k < R; ++k) {   // q6k_block's tail, as it has it
            const block_q8_K& Y = y[k][i];
            const float d = Y.d * _cvtsh_ss(x.d);
            const __m256i q8sclsub =
                _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*) Y.bsums), sc16), 5);
            const __m256i sk = _mm256_sub_epi32(acc[k], q8sclsub);
            a[k] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sk), a[k]);
        }
    }
    for (int k = 0; k < R; ++k) s[k] = hsum8(a[k]);
}

const Dots kDots = {STRATA_DOTS_NAME, fp4_dot2, fp4_dot1, iq4xs_dot2, iq4nl_dot1, q50_dot1,
                    k_dot2<false>, k_dot2<true>, k_dot1<false>, k_dot1<true>, q6k_dot1,
                    {nullptr, iq4xs_rows<1>, iq4xs_rows<2>, iq4xs_rows<3>, iq4xs_rows<4>},
                    {nullptr, k_rows<false, 1>, k_rows<false, 2>, k_rows<false, 3>, k_rows<false, 4>},
                    {nullptr, k_rows<true, 1>, k_rows<true, 2>, k_rows<true, 3>, k_rows<true, 4>},
                    {nullptr, q6k_rows<1>, q6k_rows<2>, q6k_rows<3>, q6k_rows<4>}};
