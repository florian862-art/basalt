// src/kernels/cpu/stq_pair_avx2.cpp - the STQ-Trellis (PAIR1) rows on AVX2 + FMA + F16C.  See
// include/basalt/kernels/cpu/exl3_cpu.hpp for the format and stq_pair_cpu.cpp for the arithmetic; this file computes
// the same floats as the scalar kernel, in the same order (input 0 .. 127 in block order, then the block scale).
// Compiled for AVX2 only and reached behind cpu_avx2_ok(), so nothing here can fault on an older CPU.
//
// A tile is decoded to its 256 weights in row-major order, w[16 input + output]: the 128 codewords come 8 at a time
// from the state vectors (odd steps only, the even weight's window is the pair's), each pair giving two weights of
// two inputs at one output.  The rows then accumulate 16 outputs at a time, two 8-float vectors per input.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/log.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>

namespace basalt::kernels::cpu::exl3_detail {
namespace {
#include "exl3_avx2_tables.hpp"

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

// the 8 codewords (odd weight of each pair) of the 8 pairs 16 g + 8 mm + 0 .. + 7: st[mm] holds pairs +0 .. +3 in
// its odd lanes and st[mm + 2] pairs +4 .. +7 (states32's st[0] / st[1] are steps 0 .. 7 / 16 .. 23 of the group,
// st[2] / st[3] steps 8 .. 15 / 24 .. 31)
inline __m256i codewords8(const __m256i (&st)[4], int mm) {
    const __m256i odd = _mm256_setr_epi32(1, 3, 5, 7, 1, 3, 5, 7);
    const __m256i a = _mm256_permutevar8x32_epi32(st[mm], odd);
    const __m256i b = _mm256_permutevar8x32_epi32(st[mm + 2], odd);
    return _mm256_blend_epi32(a, b, 0xF0);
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
inline void decode_tile(const uint8_t* tp, size_t tile, const Tables& tb, const StqPair& p, float w[256]) {
    for (int g = 0; g < 8; ++g) {
        __m256i st[4];
        states32<SH>(tp, tile, g == 0, tb.c[2 * g], tb.c[2 * g + 1], st);
        for (int mm = 0; mm < 2; ++mm) {
            __m256 w0, w1;
            pair_weights(codewords8(st, mm), p, w0, w1);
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
    const Tables& tb = pair_tables(n);
    const int it = n_in / 16;
    const size_t tile = (size_t) 2 * n;   // a pair-major tile is 2 n bytes
    const StqPair& p = stq_pair_row(n);
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        __m256 facc[NT][2];
        for (int t = 0; t < NT; ++t) facc[t][0] = facc[t][1] = _mm256_setzero_ps();
        for (int b = 0; b < it / 8; ++b) {
            __m256 bacc[NT][2];
            for (int t = 0; t < NT; ++t) bacc[t][0] = bacc[t][1] = _mm256_setzero_ps();
            for (int kt = 8 * b; kt < 8 * b + 8; ++kt) {
                const uint8_t* tp = w + (size_t) ((band / 2) * it + kt) * 4 * n + (size_t) (band % 2) * 2 * n;
                float wv[256];
                decode_tile<SH>(tp, tile, tb, p, wv);
                for (int i = 0; i < 16; ++i) {
                    const float* wr = wv + 16 * i;
                    for (int t = 0; t < NT; ++t) {
                        const __m256 q = _mm256_set1_ps((float) a[t]->qi[16 * kt + i]);
                        bacc[t][0] = _mm256_fmadd_ps(_mm256_loadu_ps(wr), q, bacc[t][0]);
                        bacc[t][1] = _mm256_fmadd_ps(_mm256_loadu_ps(wr + 8), q, bacc[t][1]);
                    }
                }
            }
            for (int t = 0; t < NT; ++t) {
                const __m256 d = _mm256_set1_ps(a[t]->d[b]);
                facc[t][0] = _mm256_fmadd_ps(bacc[t][0], d, facc[t][0]);
                facc[t][1] = _mm256_fmadd_ps(bacc[t][1], d, facc[t][1]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            _mm256_storeu_ps(out[t] + 16 * band, facc[t][0]);
            _mm256_storeu_ps(out[t] + 16 * band + 8, facc[t][1]);
        }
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

void stq_rows_avx2(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0,
                   int r1) {
    const int sh = pair_tables(n).share;
    if (sh == 4) stq_rows_sh<4>(n, w, n_in, a, nt, out, r0, r1);
    else if (sh == 2) stq_rows_sh<2>(n, w, n_in, a, nt, out, r0, r1);
    else stq_rows_sh<1>(n, w, n_in, a, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu::exl3_detail
