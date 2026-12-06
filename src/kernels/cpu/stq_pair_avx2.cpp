// src/kernels/cpu/stq_pair_avx2.cpp - the STQ-Trellis (PAIR1) rows on AVX2 + FMA + F16C.  See
// include/basalt/kernels/cpu/exl3_cpu.hpp for the format and stq_pair_cpu.cpp for the arithmetic.
// Compiled for AVX2 only and reached behind cpu_avx2_ok(), so nothing here can fault on an older CPU.
//
// Fast path (mirrors exl3_avx2.cpp's INT16 vpmaddwd + reduce8 structure, zero L2 LUT / gather traffic):
// 1. Odd-step-only extraction tables reordered per chunk so low 128-bit lane = output g (inputs
//    {0,1,2,3,8,9,10,11} for ch0, {4,5,6,7,12,13,14,15} for ch1) and high 128-bit lane = output g + 8
//    with the identical input order.
// 2. Pure-integer exact FP16 halfSum decode (zero vcvtph2ps, zero vpgatherdd / L2 LUT contention across
//    shared E-core L2 clusters): every PAIR1 mask (n = 24..64) clears FP16 exponent bits 14..12, so each
//    masked half has exponent e in {0, 1, 2, 3}.  Scaled by 2^24, its magnitude is sig * {1, 1, 2, 4}[e]
//    where sig = (h & 0x3ff) | min(h & 0xc00, 1024).  Applying sign via vpsignw and summing both halves per
//    dword via vpmaddwd(sig, sc) yields w * 4096 (max |w * 4096| = 15464).
// 3. Keeping exact w * 4096 (|w_q| <= 15464) and rounding activations to signed 15-bit via unbiased
//    `mulhrs(qi, 16384)` (|q15| <= 16384), splitting k = 0..7 into four 2-tile quarters gives 8 products per
//    int32 lane: max |acc| = 8 * 15464 * 16384 = 2.027e9 < INT32_MAX (mathematically overflow-free, so
//    AVX-VNNI `vpdpwssd` never saturates and is bit-exact with `vpmaddwd + vpaddd`).
// 4. One `__m256i acc[NT]` per token holds both output g and g + 8 (zero register spilling up to NT = 8),
//    accumulated per quarter into float and horizontally reduced by `reduce8_f32`, then scaled by d[b] / 2048.
// 5. Pair-major band pairing (`band` and `band + 1` together) reads each 2 KiB pair-major weight block and
//    builds `qa`/`qb` once per 32 output rows instead of twice; non-unrolled g/k loops keep code compact in L1i.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"

#include <cstdlib>
#include <immintrin.h>

namespace basalt::kernels::cpu::exl3_detail {
namespace {

#if defined(_MSC_VER)
#define STQ_FORCEINLINE __forceinline
#else
#define STQ_FORCEINLINE __attribute__((always_inline)) inline
#endif

struct OddChunk {
    alignas(32) uint8_t bctl[32];
    alignas(32) uint32_t bshr[8];
    int boff;
};

struct OddTables {
    OddChunk c[16];
    int share;   // 2: one 16-byte load serves both chunks of a group (n <= 40); 1: one load per chunk
};

// Reorder each chunk's 8 pairs so low 128-bit lane holds output g (inputs {0,1,2,3,8,9,10,11} for ch0,
// {4,5,6,7,12,13,14,15} for ch1) and high 128-bit lane holds output g + 8 with the identical input order.
constexpr int kLanePair[8] = {0, 4, 1, 5, 2, 6, 3, 7};

inline OddTables make_odd_tables(int n) {
    OddTables t{};
    const int bytes = 2 * n;
    const auto step_end = [&](int s) { return ((s + 1) * n) >> 4; };
    int pos[16][8][3], lo[16], hi[16];
    for (int u = 0; u < 16; ++u) {
        lo[u] = 1 << 30;
        hi[u] = -1;
        for (int m = 0; m < 8; ++m) {
            const int r = kLanePair[m];
            const int s = 16 * u + 2 * r + 1;   // odd step 2*(8*u + r) + 1
            const int e = step_end(s), s0 = e - 16;
            const int sb = s0 >= 0 ? s0 / 8 : -((-s0 + 7) / 8), off = s0 - 8 * sb;
            for (int j = 0; j < 3; ++j) {
                const int sj = sb + 2 - j, fl = sj >= 0 ? sj / 4 : -((-sj + 3) / 4);
                const int p = (j == 0 && off == 0) ? -1 : 4 * (fl + 1) + 3 - (sj - 4 * fl);
                pos[u][m][j] = p;
                if (p >= 0) {
                    lo[u] = p < lo[u] ? p : lo[u];
                    hi[u] = p > hi[u] ? p : hi[u];
                }
            }
            t.c[u].bshr[m] = (uint32_t) (8 - off);
        }
    }
    const auto place = [&](int u0, int cnt, bool set) {
        int l = 1 << 30, h = -1;
        for (int u = u0; u < u0 + cnt; ++u) {
            l = lo[u] < l ? lo[u] : l;
            h = hi[u] > h ? hi[u] : h;
        }
        const int boff = l < 4 ? -1 : (l - 4 + 16 <= bytes ? l - 4 : bytes - 16), at = boff < 0 ? 0 : boff + 4;
        if ((l < 4 && u0 != 0) || l < at || h - at > 15) return false;
        for (int u = u0; set && u < u0 + cnt; ++u) {
            OddChunk& ch = t.c[u];
            ch.boff = boff;
            for (int m = 0; m < 8; ++m)
                for (int j = 0; j < 4; ++j)
                    ch.bctl[4 * m + j] = (uint8_t) (j < 3 && pos[u][m][j] >= 0 ? pos[u][m][j] - at : 0x80);
        }
        return true;
    };
    t.share = 2;
    for (;; t.share /= 2) {
        bool ok = true;
        for (int u = 0; u < 16; u += t.share) ok = ok && place(u, t.share, false);
        if (ok) break;
        if (t.share == 1) {
            basalt::log::error("basalt", "stq pair avx2 tables: no window fits rate n=%d", n);
            std::abort();
        }
    }
    for (int u = 0; u < 16; u += t.share) place(u, t.share, true);
    return t;
}

inline const OddTables& odd_tables(int n) {
    struct All {
        OddTables t[65];
        All() {
            for (int r = kStqPairMinN; r <= kStqPairMaxN; r += 2) t[r] = make_odd_tables(r);
        }
    };
    static const All all;
    return all.t[n];
}

STQ_FORCEINLINE __m256i bcast16(const uint8_t* p) { return _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) p)); }

STQ_FORCEINLINE __m256i extract8(__m256i v, __m256i bctl, __m256i bshr) {
    return _mm256_and_si256(_mm256_srlv_epi32(_mm256_shuffle_epi8(v, bctl), bshr), _mm256_set1_epi32(0xffff));
}

constexpr float kInvBlockScale = 1.0f / 2048.0f;   // 1 / (4096 / 2)

// Exact pure-integer decode of 16 masked FP16 halves (exponent e in 0..3) into 16 signed int16 magnitudes scaled by 4096.
// Every PAIR1 mask clears FP16 exponent bits 14..12, so x = h & 0x0fff equals 1024*e + m (m in 0..1023).
// Letting y = max(x - 2048, 0) and z = max(x - 3072, 0), mag = x + y + 2*z gives exact m (e=0), 1024+m (e=1),
// 2048+2m (e=2), 4096+4m (e=3) <= 8188 with zero vpshufb Port-5 pressure and zero vpmaddwd multiply-port pressure.
STQ_FORCEINLINE __m256i half_signed_i16(__m256i h) {
    const __m256i x = _mm256_and_si256(h, _mm256_set1_epi16(0x0fff));
    const __m256i y = _mm256_subs_epu16(x, _mm256_set1_epi16(2048));
    const __m256i z = _mm256_subs_epu16(x, _mm256_set1_epi16(3072));
    const __m256i mag = _mm256_add_epi16(_mm256_add_epi16(x, y), _mm256_add_epi16(z, z));
    return _mm256_sign_epi16(mag, h);
}

// Pure-integer decode of 8 PAIR1 codewords into 8 packed `(int16_t w0, int16_t w1)` pairs scaled by 4096 (exact, |w_q| <= 15464).
template<int ROT>
STQ_FORCEINLINE __m256i decode8_int_i16(__m256i cw, __m256i v_mult, __m256i v_m0, __m256i v_m1) {
    const __m256i prod = _mm256_mullo_epi32(cw, v_mult);
    const __m256i s0 = half_signed_i16(_mm256_and_si256(prod, v_m0));
    const __m256i rot = _mm256_or_si256(_mm256_slli_epi32(prod, ROT), _mm256_srli_epi32(prod, 32 - ROT));
    const __m256i s1 = half_signed_i16(_mm256_and_si256(rot, v_m1));
    // Sum the two signed int16 halves per dword directly in their target 16-bit lanes (no overflow: |w0|,|w1| <= 15464).
    const __m256i w0 = _mm256_add_epi16(s0, _mm256_srli_epi32(s0, 16));   // low 16 bits of each dword
    const __m256i w1 = _mm256_add_epi16(s1, _mm256_slli_epi32(s1, 16));   // high 16 bits of each dword
    return _mm256_blend_epi16(w0, w1, 0xAA);
}

// Horizontally sum 8 groups' 4-lane float accumulators: low 128-bit lane of acc[g] -> output g,
// high 128-bit lane -> output g + 8.
STQ_FORCEINLINE void reduce8_f32(const __m256 (&acc)[8], __m256& lo, __m256& hi) {
    __m256 q[2];
    for (int h = 0; h < 2; ++h) {
        const __m256* x = acc + 4 * h;
        const __m256 b01 = _mm256_add_ps(_mm256_unpacklo_ps(x[0], x[1]), _mm256_unpackhi_ps(x[0], x[1]));
        const __m256 b23 = _mm256_add_ps(_mm256_unpacklo_ps(x[2], x[3]), _mm256_unpackhi_ps(x[2], x[3]));
        const __m256 lo64 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(b01), _mm256_castps_pd(b23)));
        const __m256 hi64 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(b01), _mm256_castps_pd(b23)));
        q[h] = _mm256_add_ps(lo64, hi64);
    }
    lo = _mm256_permute2f128_ps(q[0], q[1], 0x20);   // outputs 0 .. 7
    hi = _mm256_permute2f128_ps(q[0], q[1], 0x31);   // outputs 8 .. 15
}

STQ_FORCEINLINE __m256i stq_dpwssd(__m256i acc, __m256i w, __m256i q) {
#if defined(BASALT_STQ_VNNI) && BASALT_STQ_VNNI
    return _mm256_dpwssd_avx_epi32(acc, w, q);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(w, q));
#endif
}

template<int NT, int SH, int ROT>
STQ_FORCEINLINE void accum_band_block(const OddTables& tb, const StqPair& p, const uint8_t* blk_base, size_t tile,
                                      size_t tile_stride, const __m256i (&qa)[8][NT], const __m256i (&qb)[8][NT],
                                      const Exl3Act* const* a, int b, __m256 (&facc)[NT][2]) {
    const __m256i v_mult = _mm256_set1_epi32((int) p.mult);
    const __m256i v_m0 = _mm256_set1_epi32((int) p.mask0);
    const __m256i v_m1 = _mm256_set1_epi32((int) p.mask1);
    __m256 blk[NT][8];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
    for (int g = 0; g < 8; ++g) {
        const OddChunk& ch0 = tb.c[2 * g];
        const OddChunk& ch1 = tb.c[2 * g + 1];
        const __m256i bctl0 = _mm256_load_si256((const __m256i*) ch0.bctl);
        const __m256i bshr0 = _mm256_load_si256((const __m256i*) ch0.bshr);
        const __m256i bctl1 = _mm256_load_si256((const __m256i*) ch1.bctl);
        const __m256i bshr1 = _mm256_load_si256((const __m256i*) ch1.bshr);
        const int off0 = ch0.boff, off1 = ch1.boff;
        for (int t = 0; t < NT; ++t) blk[t][g] = _mm256_setzero_ps();
        // Split k = 0..7 into four 2-tile quarters (8 products/lane each): 8 * 15464 * 16384 = 2.027e9 < INT32_MAX.
        for (int kh = 0; kh < 4; ++kh) {
            __m256i acc[NT];
            for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_si256();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
            for (int k = 2 * kh; k < 2 * kh + 2; ++k) {
                const uint8_t* tp = blk_base + (size_t) k * tile_stride;
                __m256i v0, v1;
                if (g == 0 && (off0 < 0 || (SH == 1 && off1 < 0))) {
                    const __m128i last = _mm_loadu_si128((const __m128i*) (tp + tile - 16));
                    const __m256i first = _mm256_broadcastsi128_si256(
                        _mm_alignr_epi8(_mm_loadu_si128((const __m128i*) tp), last, 12));
                    v0 = off0 < 0 ? first : bcast16(tp + off0);
                    v1 = (SH == 2) ? v0 : (off1 < 0 ? first : bcast16(tp + off1));
                } else {
                    v0 = bcast16(tp + off0);
                    v1 = (SH == 2) ? v0 : bcast16(tp + off1);
                }
                const __m256i w0 = decode8_int_i16<ROT>(extract8(v0, bctl0, bshr0), v_mult, v_m0, v_m1);
                for (int t = 0; t < NT; ++t) acc[t] = stq_dpwssd(acc[t], w0, qa[k][t]);
                const __m256i w1 = decode8_int_i16<ROT>(extract8(v1, bctl1, bshr1), v_mult, v_m0, v_m1);
                for (int t = 0; t < NT; ++t) acc[t] = stq_dpwssd(acc[t], w1, qb[k][t]);
            }
            for (int t = 0; t < NT; ++t) blk[t][g] = _mm256_add_ps(blk[t][g], _mm256_cvtepi32_ps(acc[t]));
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m256 s0, s1;
        reduce8_f32(blk[t], s0, s1);
        const __m256 d = _mm256_set1_ps(a[t]->d[b] * kInvBlockScale);
        facc[t][0] = _mm256_fmadd_ps(s0, d, facc[t][0]);
        facc[t][1] = _mm256_fmadd_ps(s1, d, facc[t][1]);
    }
}

template<int NT>
STQ_FORCEINLINE void prep_block_q(const Exl3Act* const* a, int b, __m256i (&qa)[8][NT], __m256i (&qb)[8][NT]) {
    const __m256i mul_q15 = _mm256_set1_epi16(16384);   // unbiased round-to-nearest qi / 2, range [-16384, +16384]
    for (int k = 0; k < 8; ++k) {
        const int base_i = 16 * (8 * b + k);
        for (int t = 0; t < NT; ++t) {
            const __m256i q15 = _mm256_mulhrs_epi16(_mm256_loadu_si256((const __m256i*) (a[t]->qi + base_i)), mul_q15);
            const __m128i lo = _mm256_castsi256_si128(q15);
            const __m128i hi = _mm256_extracti128_si256(q15, 1);
            qa[k][t] = _mm256_broadcastsi128_si256(_mm_unpacklo_epi64(lo, hi));
            qb[k][t] = _mm256_broadcastsi128_si256(_mm_unpackhi_epi64(lo, hi));
        }
    }
}

template<int NT, int SH, int ROT>
void stq_rows_nt(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, float* const* out, int r0, int r1) {
    const OddTables& tb = odd_tables(n);
    const StqPair& p = stq_pair_row(n);
    const int it = n_in / 16;
    const size_t tile = (size_t) 2 * n;
    const size_t tile_stride = (size_t) 4 * n;   // pair-major: 2 tiles per (pair, kt)
    const int band0 = r0 / 16, band1 = r1 / 16;
    for (int band = band0; band < band1;) {
        const bool paired = (band & 1) == 0 && band + 1 < band1;
        __m256 facc0[NT][2], facc1[NT][2];
        for (int t = 0; t < NT; ++t) {
            facc0[t][0] = facc0[t][1] = _mm256_setzero_ps();
            facc1[t][0] = facc1[t][1] = _mm256_setzero_ps();
        }
        const uint8_t* band_base = w + (size_t) ((band / 2) * it) * tile_stride + (size_t) (band % 2) * tile;
        for (int b = 0; b < it / 8; ++b) {
            __m256i qa[8][NT], qb[8][NT];
            prep_block_q<NT>(a, b, qa, qb);
            const uint8_t* blk_base = band_base + (size_t) (8 * b) * tile_stride;
            accum_band_block<NT, SH, ROT>(tb, p, blk_base, tile, tile_stride, qa, qb, a, b, facc0);
            if (paired) accum_band_block<NT, SH, ROT>(tb, p, blk_base + tile, tile, tile_stride, qa, qb, a, b, facc1);
        }
        for (int t = 0; t < NT; ++t) {
            _mm256_storeu_ps(out[t] + 16 * band, facc0[t][0]);
            _mm256_storeu_ps(out[t] + 16 * band + 8, facc0[t][1]);
            if (paired) {
                _mm256_storeu_ps(out[t] + 16 * (band + 1), facc1[t][0]);
                _mm256_storeu_ps(out[t] + 16 * (band + 1) + 8, facc1[t][1]);
            }
        }
        band += paired ? 2 : 1;
    }
}

template<int SH, int ROT>
void stq_rows_sh(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: stq_rows_nt<1, SH, ROT>(n, w, n_in, a, out, r0, r1); break;
        case 2: stq_rows_nt<2, SH, ROT>(n, w, n_in, a, out, r0, r1); break;
        case 3: stq_rows_nt<3, SH, ROT>(n, w, n_in, a, out, r0, r1); break;
        case 4: stq_rows_nt<4, SH, ROT>(n, w, n_in, a, out, r0, r1); break;
        case 5: stq_rows_nt<5, SH, ROT>(n, w, n_in, a, out, r0, r1); break;
        case 6: stq_rows_nt<6, SH, ROT>(n, w, n_in, a, out, r0, r1); break;
        case 7: stq_rows_nt<7, SH, ROT>(n, w, n_in, a, out, r0, r1); break;
        default: stq_rows_nt<8, SH, ROT>(n, w, n_in, a, out, r0, r1); break;
    }
}

}  // namespace

#if defined(BASALT_STQ_VNNI) && BASALT_STQ_VNNI
void stq_rows_avx2_vnni(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0,
                        int r1) {
#else
void stq_rows_avx2(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0,
                   int r1) {
#endif
    const int sh = odd_tables(n).share;
    const uint32_t rot = stq_pair_row(n).rot;
    if (sh == 2) {
        if (rot == 3) stq_rows_sh<2, 3>(n, w, n_in, a, nt, out, r0, r1);
        else stq_rows_sh<2, 19>(n, w, n_in, a, nt, out, r0, r1);
    } else {
        if (rot == 3) stq_rows_sh<1, 3>(n, w, n_in, a, nt, out, r0, r1);
        else stq_rows_sh<1, 19>(n, w, n_in, a, nt, out, r0, r1);
    }
}

}  // namespace basalt::kernels::cpu::exl3_detail
