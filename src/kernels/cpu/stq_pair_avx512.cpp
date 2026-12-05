// src/kernels/cpu/stq_pair_avx512.cpp - the STQ-Trellis (PAIR1) rows on AVX-512 (F + BW + VL + DQ).  See
// include/basalt/kernels/cpu/exl3_cpu.hpp for the format and stq_pair_cpu.cpp for the arithmetic; this file computes
// the same floats as the scalar and AVX2 kernels, in the same order (input 0 .. 127 in block order, then the block
// scale).  Compiled for AVX-512 only and reached behind cpu_avx512_ok(), so nothing here can fault on an older CPU.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/log.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>

namespace basalt::kernels::cpu::exl3_detail {
namespace {
#include "exl3_avx512_tables.hpp"

// the 8 low 16-bit halves of 8 uint32, as 8 fp16 bits in a __m128i
inline __m128i pack16(__m256i v) {
    const __m256i sh = _mm256_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
                                        0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i p = _mm256_shuffle_epi8(v, sh);
    return _mm_unpacklo_epi64(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
}

// halfSumScaled of 8 uint32: f16(lo) + f16(hi), f16, * 4096, f16, all round-to-nearest-even as the reference
inline __m128i half_sum_scaled8(__m256i h) {
    const __m256 lo = _mm256_cvtph_ps(pack16(h));
    const __m256 hi = _mm256_cvtph_ps(pack16(_mm256_srli_epi32(h, 16)));
    const __m128i sum = _mm256_cvtps_ph(_mm256_add_ps(lo, hi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 s = _mm256_mul_ps(_mm256_cvtph_ps(sum), _mm256_set1_ps(4096.0f));
    return _mm256_cvtps_ph(s, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}

// the 8 odd lanes 1, 3, .., 15 of a 16-lane state vector, as 8 codewords
inline __m256i odd8(__m512i st) {
    const __m512i idx = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 0, 0, 0, 0, 0, 0, 0, 0);
    return _mm512_extracti64x4_epi64(_mm512_permutexvar_epi32(idx, st), 0);
}

// the 8 pairs' two weights: w0 lane m = weight at (in, out) of pair m, w1 lane m = (in + 1, out)
inline void pair_weights(__m256i cw, const StqPair& p, __m256& w0, __m256& w1) {
    const __m256i prod = _mm256_mullo_epi32(cw, _mm256_set1_epi32((int) p.mult));
    const __m128i b0 = half_sum_scaled8(_mm256_and_si256(prod, _mm256_set1_epi32((int) p.mask0)));
    const __m256i rot = _mm256_or_si256(_mm256_slli_epi32(prod, (int) p.rot),
                                        _mm256_srli_epi32(prod, 32 - (int) p.rot));
    const __m128i b1 = half_sum_scaled8(_mm256_and_si256(rot, _mm256_set1_epi32((int) p.mask1)));
    w0 = _mm256_cvtph_ps(b0);
    w1 = _mm256_cvtph_ps(b1);
}

// one tile's 256 weights in row-major order, w[16 input + output]
template<int SH>
inline void decode_tile(const uint8_t* tp, size_t tile, const Tables512& tb, const StqPair& p, float w[256]) {
    for (int g = 0; g < 8; ++g) {
        __m512i st0, st1;
        states32_512<SH>(tp, tile, g == 0, tb.c[2 * g], tb.c[2 * g + 1], st0, st1);
        for (int mm = 0; mm < 2; ++mm) {
            __m256 w0, w1;
            pair_weights(odd8(mm ? st1 : st0), p, w0, w1);
            alignas(32) float a0[8], a1[8];
            _mm256_store_ps(a0, w0);
            _mm256_store_ps(a1, w1);
            for (int m = 0; m < 8; ++m) {
                const int j = 16 * g + 8 * mm + m;
                const int in = 2 * ((j / 4) % 4) + 8 * (j % 2), out = j / 16 + 8 * ((j % 4) / 2);
                w[16 * in + out] = a0[m];
                w[16 * (in + 1) + out] = a1[m];
            }
        }
    }
}

template<int NT, int SH>
void stq_rows_nt(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, float* const* out, int r0, int r1) {
    const Tables512& tb = pair_tables512(n);
    const int it = n_in / 16;
    const size_t tile = (size_t) 2 * n;
    const StqPair& p = stq_pair_row(n);
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        __m512 facc[NT];
        for (int t = 0; t < NT; ++t) facc[t] = _mm512_setzero_ps();
        for (int b = 0; b < it / 8; ++b) {
            __m512 bacc[NT];
            for (int t = 0; t < NT; ++t) bacc[t] = _mm512_setzero_ps();
            for (int kt = 8 * b; kt < 8 * b + 8; ++kt) {
                const uint8_t* tp = w + (size_t) ((band / 2) * it + kt) * 4 * n + (size_t) (band % 2) * 2 * n;
                float wv[256];
                decode_tile<SH>(tp, tile, tb, p, wv);
                for (int i = 0; i < 16; ++i) {
                    const __m512 wr = _mm512_loadu_ps(wv + 16 * i);
                    for (int t = 0; t < NT; ++t)
                        bacc[t] = _mm512_fmadd_ps(wr, _mm512_set1_ps((float) a[t]->qi[16 * kt + i]), bacc[t]);
                }
            }
            for (int t = 0; t < NT; ++t) facc[t] = _mm512_fmadd_ps(bacc[t], _mm512_set1_ps(a[t]->d[b]), facc[t]);
        }
        for (int t = 0; t < NT; ++t) _mm512_storeu_ps(out[t] + 16 * band, facc[t]);
    }
}

template<int SH>
void stq_rows_sh(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: stq_rows_nt<1, SH>(n, w, n_in, a, out, r0, r1); break;
        case 2: stq_rows_nt<2, SH>(n, w, n_in, a, out, r0, r1); break;
        case 3: stq_rows_nt<3, SH>(n, w, n_in, a, out, r0, r1); break;
        case 4: stq_rows_nt<4, SH>(n, w, n_in, a, out, r0, r1); break;
        case 5: stq_rows_nt<5, SH>(n, w, n_in, a, out, r0, r1); break;
        case 6: stq_rows_nt<6, SH>(n, w, n_in, a, out, r0, r1); break;
        case 7: stq_rows_nt<7, SH>(n, w, n_in, a, out, r0, r1); break;
        default: stq_rows_nt<8, SH>(n, w, n_in, a, out, r0, r1); break;
    }
}

}  // namespace

void stq_rows_avx512(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0,
                     int r1) {
    const int sh = pair_tables512(n).share;
    if (sh == 4) stq_rows_sh<4>(n, w, n_in, a, nt, out, r0, r1);
    else if (sh == 2) stq_rows_sh<2>(n, w, n_in, a, nt, out, r0, r1);
    else stq_rows_sh<1>(n, w, n_in, a, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu::exl3_detail
