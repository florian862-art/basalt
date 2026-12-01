// src/kernels/cpu/kq_avx2.cpp - AVX-2 multi-token expert rows for K-quants (Q4_K, Q5_K, Q6_K against Q8_K activations)
// plus Q5_1 and Q8_0, BIT-EXACT against ggml-cpu's own AVX2 dot products.
//
// ggml-cpu is built for AVX2 here, so its vec_dot for these formats is the __AVX2__ branch of ggml_cpu_dots.c:
// ggml_vec_dot_q4_K_q8_K, ggml_vec_dot_q5_K_q8_K, ggml_vec_dot_q6_K_q8_K, ggml_vec_dot_q5_1_q8_1, ggml_vec_dot_q8_0_q8_0.
// The functions below move the token loop inside the weight-block unpack: every weight block is read from DDR5 and
// unpacked once per verify window (up to MAXT = 8 tokens) instead of once per token, and activation-only helpers
// (Q6_K's `32 * (q8[2m] + q8[2m+1])`, Q4_K/Q5_K's `bsums` pair sums) are precomputed once per call across all rows.
// Every token runs ggml's exact integer chain and FP32 accumulation order, so every output float is bit-identical to
// ggml-cpu's AVX2 vec_dot regardless of window size `nt`.
#include "basalt/kernels/cpu/kq_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>

namespace basalt::kernels::cpu {
namespace {

constexpr int MAXT = 8;      // the verify window's tokens per group (kVerifyMaxT)
constexpr int kMaxKBlocks = 64;   // up to 16384 columns (64 * QK_K = 16384) for L1-resident activation prep

inline float h2f(ggml_half h) {
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) u)));
}
// the fp16 pair {d, dmin} / {d, m} / {d, s} a block starts with (a union in ggml_common.h's C++ declarations)
inline float half_at(const void* block, int i) {
    ggml_half h;
    std::memcpy(&h, (const uint8_t*) block + 2 * i, 2);
    return h2f(h);
}

// ---- ggml's helpers (ggml_cpu_dots.c, the AVX2 / non-VNNI forms), verbatim
inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}
inline __m256i bytes_from_bits_32(const uint8_t* x) {
    uint32_t x32;
    std::memcpy(&x32, x, sizeof(uint32_t));
    const __m256i shuf_mask = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101,
                                                0x0000000000000000);
    __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32((int) x32), shuf_mask);
    const __m256i bit_mask = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe);
    bytes = _mm256_or_si256(bytes, bit_mask);
    return _mm256_cmpeq_epi8(bytes, _mm256_set1_epi64x(-1));
}
inline __m256i bytes_from_nibbles_32(const uint8_t* rsi) {
    const __m128i tmp = _mm_loadu_si128((const __m128i*) rsi);
    const __m256i bytes = _mm256_insertf128_si256(_mm256_castsi128_si256(tmp), _mm_srli_epi16(tmp, 4), 1);
    const __m256i lowMask = _mm256_set1_epi8(0xF);
    return _mm256_and_si256(lowMask, bytes);
}
inline __m256 sum_i16_pairs_float(const __m256i x) {
    const __m256i ones = _mm256_set1_epi16(1);
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, x));
}
inline __m256 mul_sum_us8_pairs_float(const __m256i ax, const __m256i sy) {
    return sum_i16_pairs_float(_mm256_maddubs_epi16(ax, sy));
}

alignas(32) const uint8_t k_shuffle_k4[256] = {
     0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
     2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
     4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
     6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
     8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
    10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
    12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
    14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15};
inline __m256i get_scale_shuffle_k4(int i) { return _mm256_loadu_si256((const __m256i*) k_shuffle_k4 + i); }

alignas(16) const uint8_t k_shuffle_q6[128] = {
     0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
     2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
     4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
     6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
     8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
    10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
    12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
    14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15};
inline __m128i get_scale_shuffle_q6(int i) { return _mm_loadu_si128((const __m128i*) k_shuffle_q6 + i); }

// Precomputed activation-only helpers per Q8_K block and token (reused across all rows in [r0, r1)).
struct alignas(16) KQ8Sums {
    __m128i q8s;
};
struct alignas(32) Q6kActBlk {
    __m256i q8s[8];   // _mm256_maddubs_epi16(32, y->qs + 32 * k) for k = 0..7
};

KQ8Sums* kq8_sums_buf() {
    alignas(16) static thread_local KQ8Sums buf[kMaxKBlocks * MAXT];
    return buf;
}
Q6kActBlk* q6k_act_buf() {
    alignas(32) static thread_local Q6kActBlk buf[kMaxKBlocks * MAXT];
    return buf;
}

template <int NT>
void prep_q8k_sums(const void* const* act, int nb, KQ8Sums* out) {
    for (int i = 0; i < nb; ++i) {
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            out[(size_t) i * NT + t].q8s =
                _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
        }
    }
}

template <int NT>
void prep_q6k_act(const void* const* act, int nb, Q6kActBlk* out) {
    const __m256i m32s = _mm256_set1_epi8(32);
    for (int i = 0; i < nb; ++i) {
        for (int t = 0; t < NT; ++t) {
            const int8_t* q8 = ((const block_q8_K*) act[t] + i)->qs;
            Q6kActBlk& dst = out[(size_t) i * NT + t];
            for (int k = 0; k < 8; ++k) {
                dst.q8s[k] = _mm256_maddubs_epi16(m32s, _mm256_loadu_si256((const __m256i*) (q8 + 32 * k)));
            }
        }
    }
}

// ---- Q4_K x Q8_K (ggml_vec_dot_q4_K_q8_K, __AVX2__), templated over NT = 1..8
// Weight unpack runs one j-slice at a time (4 YMM regs live) outside the token loop so weights/scales never spill.
template <int NT>
void q4k_dot_t(const block_q4_K* x, int nb, const void* const* act, const KQ8Sums* sums, float* res) {
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc[NT];
    __m128 acc_m[NT];
    for (int t = 0; t < NT; ++t) {
        acc[t] = _mm256_setzero_ps();
        acc_m[t] = _mm_setzero_ps();
    }
    for (int i = 0; i < nb; ++i) {
        const float xd = half_at(&x[i], 0), xdmin = half_at(&x[i], 1);
        uint32_t utmp[4];
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2],
                                                                           (int) utmp[1], (int) utmp[0]));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);

        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float dmin = -y->d * xdmin;
            const __m128i q8s = sums ? sums[(size_t) i * NT + t].q8s : [&] {
                const __m256i qs = _mm256_loadu_si256((const __m256i*) y->bsums);
                return _mm_hadd_epi16(_mm256_extracti128_si256(qs, 0), _mm256_extracti128_si256(qs, 1));
            }();
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m[t]);
            sumi[t] = _mm256_setzero_si256();
        }
        const uint8_t* q4 = x[i].qs;
        for (int j = 0; j < QK_K / 64; ++j) {
            const __m256i scale_l = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 0));
            const __m256i scale_h = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));
            const __m256i q4bits = _mm256_loadu_si256((const __m256i*) (q4 + 32 * j));
            const __m256i q4l = _mm256_and_si256(q4bits, m4);
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
            for (int t = 0; t < NT; ++t) {
                const int8_t* q8 = ((const block_q8_K*) act[t] + i)->qs + 64 * j;
                const __m256i q8l = _mm256_loadu_si256((const __m256i*) q8);
                const __m256i q8h = _mm256_loadu_si256((const __m256i*) (q8 + 32));
                const __m256i p16l = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, q8l));
                const __m256i p16h = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, q8h));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(p16l, p16h));
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float d = ((const block_q8_K*) act[t] + i)->d * xd;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m128 m = acc_m[t];
        m = _mm_add_ps(m, _mm_movehl_ps(m, m));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        res[t] = hsum_float_8(acc[t]) + _mm_cvtss_f32(m);
    }
}

// ---- Q5_K x Q8_K (ggml_vec_dot_q5_K_q8_K, __AVX2__), templated over NT = 1..8
template <int NT>
void q5k_dot_t(const block_q5_K* x, int nb, const void* const* act, const KQ8Sums* sums, float* res) {
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m128i mzero = _mm_setzero_si128();
    const __m256i mone = _mm256_set1_epi8(1);
    __m256 acc[NT];
    float summs[NT];
    for (int t = 0; t < NT; ++t) {
        acc[t] = _mm256_setzero_ps();
        summs[t] = 0.0f;
    }
    for (int i = 0; i < nb; ++i) {
        const float xd = half_at(&x[i], 0), xdmin = half_at(&x[i], 1);
        uint32_t utmp[4];
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2],
                                                                           (int) utmp[1], (int) utmp[0]));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);

        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float dmin = -y->d * xdmin;
            const __m128i q8s = sums ? sums[(size_t) i * NT + t].q8s : [&] {
                const __m256i qs = _mm256_loadu_si256((const __m256i*) y->bsums);
                return _mm_hadd_epi16(_mm256_extracti128_si256(qs, 0), _mm256_extracti128_si256(qs, 1));
            }();
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs[t] += dmin * (float) _mm_extract_epi32(hsum, 0);
            sumi[t] = _mm256_setzero_si256();
        }
        const __m256i hbits = _mm256_loadu_si256((const __m256i*) x[i].qh);
        __m256i hmask = mone;
        const uint8_t* q5 = x[i].qs;
        int bit = 0;
        for (int j = 0; j < QK_K / 64; ++j) {
            const __m256i scale_0 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 0));
            const __m256i scale_1 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));
            const __m256i q5bits = _mm256_loadu_si256((const __m256i*) (q5 + 32 * j));
            const __m256i q5h_0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_0 = _mm256_add_epi8(_mm256_and_si256(q5bits, m4), q5h_0);
            hmask = _mm256_slli_epi16(hmask, 1);
            const __m256i q5h_1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_1 = _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4), q5h_1);
            hmask = _mm256_slli_epi16(hmask, 1);
            for (int t = 0; t < NT; ++t) {
                const int8_t* q8 = ((const block_q8_K*) act[t] + i)->qs + 64 * j;
                const __m256i q8_0 = _mm256_loadu_si256((const __m256i*) q8);
                const __m256i q8_1 = _mm256_loadu_si256((const __m256i*) (q8 + 32));
                const __m256i p16_0 = _mm256_madd_epi16(scale_0, _mm256_maddubs_epi16(q5_0, q8_0));
                const __m256i p16_1 = _mm256_madd_epi16(scale_1, _mm256_maddubs_epi16(q5_1, q8_1));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(p16_0, p16_1));
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float d = ((const block_q8_K*) act[t] + i)->d * xd;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]) + summs[t];
}

// ---- Q6_K x Q8_K (ggml_vec_dot_q6_K_q8_K, __AVX2__), templated over NT = 1..8
// Precomputed `q6a` holds `maddubs(32, q8)` per 32-byte chunk across all rows in [r0, r1), eliminating 8 vpmaddubsw
// instructions per block per token while staying bit-identical to ggml_vec_dot_q6_K_q8_K.
template <int NT>
void q6k_dot_t(const block_q6_K* x, int nb, const void* const* act, const Q6kActBlk* q6a, float* res) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m256i m2 = _mm256_set1_epi8(3);
    const __m256i m32s = _mm256_set1_epi8(32);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float xd = h2f(x[i].d);
        const __m128i scales = _mm_loadu_si128((const __m128i*) x[i].scales);
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
        for (int j = 0; j < QK_K / 128; ++j) {
            const uint8_t* q4 = x[i].ql + 64 * j;
            const uint8_t* qh = x[i].qh + 32 * j;
            const __m256i q4bits1 = _mm256_loadu_si256((const __m256i*) q4);
            const __m256i q4bits2 = _mm256_loadu_si256((const __m256i*) (q4 + 32));
            const __m256i q4bitsH = _mm256_loadu_si256((const __m256i*) qh);

            // First pair (chunks 4*j + 0, 4*j + 1): only 4 weight/scale YMM regs live across token loop
            {
                const __m256i sc_0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6(4 * j + 0)));
                const __m256i sc_1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6(4 * j + 1)));
                const __m256i q4_0 =
                    _mm256_or_si256(_mm256_and_si256(q4bits1, m4), _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m2), 4));
                const __m256i q4_1 = _mm256_or_si256(
                    _mm256_and_si256(q4bits2, m4),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(q4bitsH, 2), m2), 4));
                for (int t = 0; t < NT; ++t) {
                    const int8_t* q8 = ((const block_q8_K*) act[t] + i)->qs + 128 * j;
                    const __m256i q8_0 = _mm256_loadu_si256((const __m256i*) q8);
                    const __m256i q8_1 = _mm256_loadu_si256((const __m256i*) (q8 + 32));
                    const __m256i q8s_0 = q6a ? q6a[(size_t) i * NT + t].q8s[4 * j + 0] : _mm256_maddubs_epi16(m32s, q8_0);
                    const __m256i q8s_1 = q6a ? q6a[(size_t) i * NT + t].q8s[4 * j + 1] : _mm256_maddubs_epi16(m32s, q8_1);
                    const __m256i p0 = _mm256_madd_epi16(sc_0, _mm256_sub_epi16(_mm256_maddubs_epi16(q4_0, q8_0), q8s_0));
                    const __m256i p1 = _mm256_madd_epi16(sc_1, _mm256_sub_epi16(_mm256_maddubs_epi16(q4_1, q8_1), q8s_1));
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(p0, p1));
                }
            }
            // Second pair (chunks 4*j + 2, 4*j + 3)
            {
                const __m256i sc_2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6(4 * j + 2)));
                const __m256i sc_3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6(4 * j + 3)));
                const __m256i q4_2 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m4),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(q4bitsH, 4), m2), 4));
                const __m256i q4_3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m4),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(q4bitsH, 6), m2), 4));
                for (int t = 0; t < NT; ++t) {
                    const int8_t* q8 = ((const block_q8_K*) act[t] + i)->qs + 128 * j + 64;
                    const __m256i q8_2 = _mm256_loadu_si256((const __m256i*) q8);
                    const __m256i q8_3 = _mm256_loadu_si256((const __m256i*) (q8 + 32));
                    const __m256i q8s_2 = q6a ? q6a[(size_t) i * NT + t].q8s[4 * j + 2] : _mm256_maddubs_epi16(m32s, q8_2);
                    const __m256i q8s_3 = q6a ? q6a[(size_t) i * NT + t].q8s[4 * j + 3] : _mm256_maddubs_epi16(m32s, q8_3);
                    const __m256i p2 = _mm256_madd_epi16(sc_2, _mm256_sub_epi16(_mm256_maddubs_epi16(q4_2, q8_2), q8s_2));
                    const __m256i p3 = _mm256_madd_epi16(sc_3, _mm256_sub_epi16(_mm256_maddubs_epi16(q4_3, q8_3), q8s_3));
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(p2, p3));
                }
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float d = ((const block_q8_K*) act[t] + i)->d * xd;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

// ---- Q5_1 x Q8_1 (ggml_vec_dot_q5_1_q8_1, __AVX2__)
void q5_1_dot(const block_q5_1* x, int nb, const void* const* act, int nt, float* res) {
    __m256 acc[MAXT];
    float summs[MAXT];
    for (int t = 0; t < nt; ++t) {
        acc[t] = _mm256_setzero_ps();
        summs[t] = 0.0f;
    }
    for (int ib = 0; ib < nb; ++ib) {
        const __m256 dx = _mm256_set1_ps(half_at(&x[ib], 0));
        const float xm = half_at(&x[ib], 1);
        __m256i qx = bytes_from_nibbles_32(x[ib].qs);
        __m256i bxhi = bytes_from_bits_32(x[ib].qh);
        bxhi = _mm256_and_si256(bxhi, _mm256_set1_epi8(0x10));
        qx = _mm256_or_si256(qx, bxhi);
        for (int t = 0; t < nt; ++t) {
            const block_q8_1* y = (const block_q8_1*) act[t] + ib;
            summs[t] += xm * half_at(y, 1);
            const __m256 dy = _mm256_set1_ps(half_at(y, 0));
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256 q = mul_sum_us8_pairs_float(qx, qy);
            acc[t] = _mm256_fmadd_ps(q, _mm256_mul_ps(dx, dy), acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = hsum_float_8(acc[t]) + summs[t];
}

// ---- Q8_0 x Q8_0 (ggml_vec_dot_q8_0_q8_0, __AVX2__; mul_sum_i8_pairs_float without AVX-VNNI-INT8)
void q8_0_dot(const block_q8_0* x, int nb, const void* const* act, int nt, float* res) {
    __m256 acc[MAXT];
    for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const float xd = h2f(x[ib].d);
        const __m256i qx = _mm256_loadu_si256((const __m256i*) x[ib].qs);
        const __m256i ax = _mm256_sign_epi8(qx, qx);
        for (int t = 0; t < nt; ++t) {
            const block_q8_0* y = (const block_q8_0*) act[t] + ib;
            const __m256 d = _mm256_set1_ps(xd * h2f(y->d));
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256i sy = _mm256_sign_epi8(qy, qx);
            const __m256 q = mul_sum_us8_pairs_float(ax, sy);
            acc[t] = _mm256_fmadd_ps(d, q, acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = hsum_float_8(acc[t]);
}

template <int NT>
void dot_row_t(int type, const uint8_t* row, int n, const void* const* act, const KQ8Sums* sums, const Q6kActBlk* q6a,
               float* res) {
    switch (type) {
        case 12: q4k_dot_t<NT>((const block_q4_K*) row, n / QK_K, act, sums, res); break;
        case 13: q5k_dot_t<NT>((const block_q5_K*) row, n / QK_K, act, sums, res); break;
        case 14: q6k_dot_t<NT>((const block_q6_K*) row, n / QK_K, act, q6a, res); break;
        case 7: q5_1_dot((const block_q5_1*) row, n / QK5_1, act, NT, res); break;
        case 8: q8_0_dot((const block_q8_0*) row, n / QK8_0, act, NT, res); break;
        default: break;
    }
}

template <int NT>
void gu_rows_t(int gu_type, int up_type, const uint8_t* blob, size_t gu_row, size_t up_off, size_t up_row, int n,
               const SwiGlu& glu, const void* const* act, float* const* ff, int r0, int r1) {
    const int nb = n / QK_K;
    const bool need_sums = (gu_type == 12 || gu_type == 13 || up_type == 12 || up_type == 13) && nb <= kMaxKBlocks;
    const bool need_q6a = (gu_type == 14 || up_type == 14) && nb <= kMaxKBlocks;
    KQ8Sums* sums = need_sums ? kq8_sums_buf() : nullptr;
    Q6kActBlk* q6a = need_q6a ? q6k_act_buf() : nullptr;
    if (sums) prep_q8k_sums<NT>(act, nb, sums);
    if (q6a) prep_q6k_act<NT>(act, nb, q6a);
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        dot_row_t<NT>(gu_type, blob + (size_t) r * gu_row, n, act, sums, q6a, g);
        dot_row_t<NT>(up_type, blob + up_off + (size_t) r * up_row, n, act, sums, q6a, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = swiglu(glu, g[t], u[t]);
    }
}

template <int NT>
void down_rows_t(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0,
                 int r1) {
    const int nb = n / QK_K;
    const bool need_sums = (type == 12 || type == 13) && nb <= kMaxKBlocks;
    const bool need_q6a = (type == 14) && nb <= kMaxKBlocks;
    KQ8Sums* sums = need_sums ? kq8_sums_buf() : nullptr;
    Q6kActBlk* q6a = need_q6a ? q6k_act_buf() : nullptr;
    if (sums) prep_q8k_sums<NT>(act, nb, sums);
    if (q6a) prep_q6k_act<NT>(act, nb, q6a);
    float s[NT];
    for (int r = r0; r < r1; ++r) {
        dot_row_t<NT>(type, w + (size_t) r * row_bytes, n, act, sums, q6a, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

}  // namespace

bool kq256_supported(int type) noexcept { return type == 12 || type == 13 || type == 14 || type == 7 || type == 8; }
bool kq256_kquant(int type) noexcept { return type == 12 || type == 13 || type == 14; }

void bf16_rows_dot_multi(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out) {
    if (rows <= 0 || nt <= 0) return;
    // each row is read once per chunk of up to MAXT tokens: the router streams once per prediction
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        for (int r = 0; r < rows; ++r) {
            const uint16_t* wr = w + (size_t) r * (size_t) cols;
            __m256 acc[MAXT];
            for (int t = 0; t < m; ++t) acc[t] = _mm256_setzero_ps();
            int c = 0;
            for (; c + 8 <= cols; c += 8) {
                const __m256 wf = _mm256_castsi256_ps(
                    _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (wr + c))), 16));
                for (int t = 0; t < m; ++t)
                    acc[t] = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + (size_t) (t0 + t) * (size_t) cols + c), acc[t]);
            }
            for (int t = 0; t < m; ++t) {
                float s = hsum_float_8(acc[t]);
                for (int cc = c; cc < cols; ++cc) {
                    const uint32_t bits = (uint32_t) wr[cc] << 16;
                    float wf; std::memcpy(&wf, &bits, sizeof wf);
                    s = std::fma(wf, x[(size_t) (t0 + t) * (size_t) cols + cc], s);
                }
                out[(size_t) (t0 + t) * (size_t) rows + r] = s;
            }
        }
    }
}

void kq256_gu_rows(int gu_type, int up_type, const uint8_t* blob, size_t gu_row, size_t up_off, size_t up_row, int n,
                   const SwiGlu& glu, const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (r0 >= r1 || nt <= 0) return;
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        const void* const* a = act + t0;
        float* const* o = ff + t0;
        switch (m) {
            case 1: gu_rows_t<1>(gu_type, up_type, blob, gu_row, up_off, up_row, n, glu, a, o, r0, r1); break;
            case 2: gu_rows_t<2>(gu_type, up_type, blob, gu_row, up_off, up_row, n, glu, a, o, r0, r1); break;
            case 3: gu_rows_t<3>(gu_type, up_type, blob, gu_row, up_off, up_row, n, glu, a, o, r0, r1); break;
            case 4: gu_rows_t<4>(gu_type, up_type, blob, gu_row, up_off, up_row, n, glu, a, o, r0, r1); break;
            case 5: gu_rows_t<5>(gu_type, up_type, blob, gu_row, up_off, up_row, n, glu, a, o, r0, r1); break;
            case 6: gu_rows_t<6>(gu_type, up_type, blob, gu_row, up_off, up_row, n, glu, a, o, r0, r1); break;
            case 7: gu_rows_t<7>(gu_type, up_type, blob, gu_row, up_off, up_row, n, glu, a, o, r0, r1); break;
            case 8: gu_rows_t<8>(gu_type, up_type, blob, gu_row, up_off, up_row, n, glu, a, o, r0, r1); break;
        }
    }
}

void kq256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    if (r0 >= r1 || nt <= 0) return;
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        switch (m) {
            case 1: down_rows_t<1>(type, w, row_bytes, n, a, o, r0, r1); break;
            case 2: down_rows_t<2>(type, w, row_bytes, n, a, o, r0, r1); break;
            case 3: down_rows_t<3>(type, w, row_bytes, n, a, o, r0, r1); break;
            case 4: down_rows_t<4>(type, w, row_bytes, n, a, o, r0, r1); break;
            case 5: down_rows_t<5>(type, w, row_bytes, n, a, o, r0, r1); break;
            case 6: down_rows_t<6>(type, w, row_bytes, n, a, o, r0, r1); break;
            case 7: down_rows_t<7>(type, w, row_bytes, n, a, o, r0, r1); break;
            case 8: down_rows_t<8>(type, w, row_bytes, n, a, o, r0, r1); break;
        }
    }
}

}  // namespace basalt::kernels::cpu
