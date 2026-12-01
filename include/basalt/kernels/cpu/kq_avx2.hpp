// include/basalt/kernels/cpu/kq_avx2.hpp - AVX-2 multi-token dot products for K-quant (Q4_K, Q5_K, Q6_K against Q8_K)
// and Q5_1/Q8_0 expert formats, bit-exact against ggml-cpu's AVX2 vec_dot for every token.  See src/kernels/cpu/kq_avx2.cpp.
#pragma once

#include <cstddef>
#include <cstdint>

#include "basalt/kernels/cpu/swiglu.hpp"

namespace basalt::kernels::cpu {

/// Q4_K (12), Q5_K (13), Q6_K (14), Q5_1 (7), Q8_0 (8).
bool kq256_supported(int ggml_type) noexcept;
/// Q4_K (12), Q5_K (13), Q6_K (14) — all share Q8_K activations.
bool kq256_kquant(int ggml_type) noexcept;
/// ff[t][r] = swiglu(glu, gate_r . a[t], up_r . a[t]), rows [r0, r1); gate rows at blob, up rows at blob + up_off.
void kq256_gu_rows(int gu_type, int up_type, const uint8_t* blob, size_t gu_row, size_t up_off, size_t up_row, int n,
                   const SwiGlu& glu, const void* const* act, int nt, float* const* ff, int r0, int r1);
/// out[t][r] = w_r . a[t], rows [r0, r1).
void kq256_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                float* const* out, int r0, int r1);

/// The same for `nt` <= 8 tokens (x: nt rows of cols, cols % 8 == 0), out[t * rows + r].
void bf16_rows_dot_multi(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out);

}  // namespace basalt::kernels::cpu
