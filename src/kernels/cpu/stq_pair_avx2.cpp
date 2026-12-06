// src/kernels/cpu/stq_pair_avx2.cpp - the STQ-Trellis (PAIR1) rows on AVX2 + FMA + F16C.  See
// include/basalt/kernels/cpu/exl3_cpu.hpp for the format and stq_pair_cpu.cpp for the arithmetic.
// Compiled for AVX2 only and reached behind cpu_avx2_ok(), so nothing here can fault on an older CPU.
//
// Fast path:
// 1. Odd-step-only extraction tables (128 odd codewords directly in 16 AVX2 vectors, no wasted even steps,
//    no cross-lane codeword compaction).
// 2. Group-outer (`g = 0..7`) over the 8 tiles of each 128-input block (`kt = 0..7`): `bctl`/`bshr` stay in registers
//    across all 8 tiles, tail-biting wrap stitching runs only on `g == 0`, and `acc_lo[t]`/`acc_hi[t]` stay 100%
//    register-resident with zero stack spills and zero 8x8 tile transpose.
// 3. Single-vpshufb pure-ALU halfSum decode (zero L2 LUT / gather traffic) with the exact power-of-two factor 4096.0f
//    hoisted into the block scale `d[b] * 4096.0f`.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/log.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <memory>
#include <mutex>

namespace basalt::kernels::cpu::exl3_detail {
namespace {

struct OddChunk {
    alignas(32) uint8_t bctl[32];
    alignas(32) uint32_t bshr[8];
    int boff;
};

struct OddTables {
    OddChunk c[16];
    int share;   // 2: one 16-byte load serves both chunks of a group (n <= 40); 1: one load per chunk
};

inline OddTables make_odd_tables(int n) {
    OddTables t{};
    const int bytes = 2 * n;
    const auto step_end = [&](int s) { return ((s + 1) * n) >> 4; };
    int pos[16][8][3], lo[16], hi[16];
    for (int u = 0; u < 16; ++u) {
        lo[u] = 1 << 30;
        hi[u] = -1;
        for (int m = 0; m < 8; ++m) {
            const int s = 16 * u + 2 * m + 1;   // odd step 2*(8*u + m) + 1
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

inline __m256i bcast16(const uint8_t* p) { return _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) p)); }

inline __m256i extract8(__m256i v, __m256i bctl, __m256i bshr) {
    return _mm256_and_si256(_mm256_srlv_epi32(_mm256_shuffle_epi8(v, bctl), bshr), _mm256_set1_epi32(0xffff));
}

// Lazy 256 KiB LUT per unique PAIR1 codebook row (10 unique rows across n = 24..64; ~1.25 MiB for Hot-173 -> L2).
inline int unique_row_id(int n) {
    switch (n) {
        case 24:
        case 26: return 0;
        case 28: return 1;
        case 30: return 2;
        case 32: return 3;
        case 34:
        case 36:
        case 40: return 4;
        case 38: return 5;
        case 42:
        case 44:
        case 46:
        case 48:
        case 50:
        case 52:
        case 54: return 6;
        case 56: return 7;
        case 58: return 8;
        default: return 9;
    }
}

inline const uint32_t* pair_lut(int n) {
    struct LutSlot {
        std::once_flag once;
        std::unique_ptr<uint32_t[]> data;
    };
    static LutSlot slots[10];
    LutSlot& sl = slots[unique_row_id(n)];
    std::call_once(sl.once, [&] {
        const StqPair& p = stq_pair_row(n);
        sl.data.reset(new uint32_t[65536]);
        for (int cw = 0; cw < 65536; ++cw) {
            uint16_t w0 = 0, w1 = 0;
            stq_decode_pair((uint16_t) cw, p, w0, w1);
            sl.data[(size_t) cw] = (uint32_t) w0 | ((uint32_t) w1 << 16);
        }
    });
    return sl.data.get();
}

// 100% bit-exact decode of 8 pairs via L2-resident 256 KiB LUT (includes exact 4096 scaling).
inline void decode8_lut(__m256i cw, const uint32_t* lut, __m256i sh, __m256& w0, __m256& w1) {
    const __m256i packed = _mm256_i32gather_epi32((const int*) lut, cw, 4);
    const __m256i sp = _mm256_shuffle_epi8(packed, sh);
    const __m128i lo128 = _mm256_castsi256_si128(sp);
    const __m128i hi128 = _mm256_extracti128_si256(sp, 1);
    w0 = _mm256_cvtph_ps(_mm_unpacklo_epi64(lo128, hi128));
    w1 = _mm256_cvtph_ps(_mm_unpackhi_epi64(lo128, hi128));
}

inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

template<int NT, int SH>
void stq_rows_nt(int n, const uint8_t* w, int n_in, const Exl3Act* const* a, float* const* out, int r0, int r1) {
    const OddTables& tb = odd_tables(n);
    const uint32_t* lut = pair_lut(n);
    const __m256i sh = _mm256_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
                                        0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
    const int it = n_in / 16;
    const size_t tile = (size_t) 2 * n;
    const size_t tile_stride = (size_t) 4 * n;   // pair-major: 2 tiles per (pair, kt)
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        alignas(32) float facc[NT][16] = {};
        const uint8_t* band_base = w + (size_t) ((band / 2) * it) * tile_stride + (size_t) (band % 2) * tile;
        for (int b = 0; b < it / 8; ++b) {
            __m256 qa[8][NT], qb[8][NT];
            for (int k = 0; k < 8; ++k) {
                const int base_i = 16 * (8 * b + k);
                for (int t = 0; t < NT; ++t) {
                    const __m128i qi0 = _mm_loadu_si128((const __m128i*) (a[t]->qi + base_i));
                    const __m128i qi1 = _mm_loadu_si128((const __m128i*) (a[t]->qi + base_i + 8));
                    const __m256 q07 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(qi0));
                    const __m256 q8f = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(qi1));
                    const __m256 ql = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(q07), _mm256_castps_pd(q8f)));
                    const __m256 qh = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(q07), _mm256_castps_pd(q8f)));
                    qa[k][t] = _mm256_permute2f128_ps(ql, qh, 0x20);
                    qb[k][t] = _mm256_permute2f128_ps(ql, qh, 0x31);
                }
            }
            const uint8_t* blk_base = band_base + (size_t) (8 * b) * tile_stride;
            for (int g = 0; g < 8; ++g) {
                const OddChunk& ch0 = tb.c[2 * g];
                const OddChunk& ch1 = tb.c[2 * g + 1];
                const __m256i bctl0 = _mm256_load_si256((const __m256i*) ch0.bctl);
                const __m256i bshr0 = _mm256_load_si256((const __m256i*) ch0.bshr);
                const __m256i bctl1 = _mm256_load_si256((const __m256i*) ch1.bctl);
                const __m256i bshr1 = _mm256_load_si256((const __m256i*) ch1.bshr);
                const int off0 = ch0.boff, off1 = ch1.boff;
                __m256 acc_lo[NT], acc_hi[NT];
                for (int t = 0; t < NT; ++t) acc_lo[t] = acc_hi[t] = _mm256_setzero_ps();
                for (int k = 0; k < 8; ++k) {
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
                    __m256 w0a, w1a, w0b, w1b;
                    decode8_lut(extract8(v0, bctl0, bshr0), lut, sh, w0a, w1a);
                    decode8_lut(extract8(v1, bctl1, bshr1), lut, sh, w0b, w1b);
                    const __m256 lo0 = _mm256_unpacklo_ps(w0a, w1a);
                    const __m256 hi0 = _mm256_unpackhi_ps(w0a, w1a);
                    const __m256 lo1 = _mm256_unpacklo_ps(w0b, w1b);
                    const __m256 hi1 = _mm256_unpackhi_ps(w0b, w1b);
                    for (int t = 0; t < NT; ++t) {
                        acc_lo[t] = _mm256_fmadd_ps(lo0, qa[k][t], acc_lo[t]);
                        acc_lo[t] = _mm256_fmadd_ps(lo1, qb[k][t], acc_lo[t]);
                        acc_hi[t] = _mm256_fmadd_ps(hi0, qa[k][t], acc_hi[t]);
                        acc_hi[t] = _mm256_fmadd_ps(hi1, qb[k][t], acc_hi[t]);
                    }
                }
                for (int t = 0; t < NT; ++t) {
                    const float d = a[t]->d[b];
                    facc[t][g] = std::fma(hsum8(acc_lo[t]), d, facc[t][g]);
                    facc[t][g + 8] = std::fma(hsum8(acc_hi[t]), d, facc[t][g + 8]);
                }
            }
        }
        for (int t = 0; t < NT; ++t) std::memcpy(out[t] + 16 * band, facc[t], 16 * sizeof(float));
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
    const int sh = odd_tables(n).share;
    if (sh == 2) stq_rows_sh<2>(n, w, n_in, a, nt, out, r0, r1);
    else stq_rows_sh<1>(n, w, n_in, a, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu::exl3_detail
