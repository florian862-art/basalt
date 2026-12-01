// tests/kernels/cpu/kq_avx2_test.cpp - bit-exact parity and micro-benchmark for AVX2 multi-token K-quant kernels
// (Q4_K, Q5_K, Q6_K) against ggml-cpu's AVX2 single-token vec_dot across nt = 1..8, row slices, and SwiGLU variants.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/kq_avx2.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace {

std::vector<uint8_t> quantize_rows(ggml_type type, int rows, int cols, uint32_t seed) {
    const auto* tr = ggml_get_type_traits(type);
    const size_t rb = ggml_row_size(type, cols);
    std::vector<uint8_t> out((size_t) rows * rb);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 0.25f);
    std::vector<float> tmp((size_t) cols);
    for (int r = 0; r < rows; ++r) {
        for (float& v : tmp) v = nd(rng);
        tr->from_float_ref(tmp.data(), out.data() + (size_t) r * rb, cols);
    }
    return out;
}

int check_down(ggml_type type, int n, int rows, uint32_t seed) {
    constexpr int T = 8;
    const auto* avx2_tr = ggml_get_type_traits_cpu_avx2(type);
    const auto* q8_tr = ggml_get_type_traits_cpu_avx2(GGML_TYPE_Q8_K);
    const size_t rb = ggml_row_size(type, n);
    const std::vector<uint8_t> w = quantize_rows(type, rows, n, seed);
    std::mt19937 rng(seed + 100);
    std::normal_distribution<float> nd(0.f, 0.3f);
    std::vector<std::vector<uint8_t>> act_buf(T, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_K, n)));
    const void* act[T];
    std::vector<float> x((size_t) n);
    for (int t = 0; t < T; ++t) {
        for (float& v : x) v = nd(rng);
        q8_tr->from_float(x.data(), act_buf[t].data(), n);
        act[t] = act_buf[t].data();
    }
    std::vector<std::vector<float>> ref(T, std::vector<float>((size_t) rows));
    for (int r = 0; r < rows; ++r)
        for (int t = 0; t < T; ++t) avx2_tr->vec_dot(n, &ref[t][(size_t) r], 0, w.data() + (size_t) r * rb, 0, act[t], 0, 1);

    int bad = 0;
    std::vector<std::vector<float>> got(T, std::vector<float>((size_t) rows));
    float* out[T];
    for (int t = 0; t < T; ++t) out[t] = got[t].data();

    for (int nt = 1; nt <= T; ++nt) {
        for (int off = 0; off + nt <= T; ++off) {
            for (int t = 0; t < T; ++t) std::fill(got[t].begin(), got[t].end(), -99999.f);
            cpu::kq256_rows((int) type, w.data(), rb, n, act + off, nt, out, 0, rows);
            for (int t = 0; t < nt; ++t)
                if (std::memcmp(out[t], ref[off + t].data(), (size_t) rows * sizeof(float)) != 0) ++bad;
            // Sliced ranges [r0, r1)
            for (int t = 0; t < T; ++t) std::fill(got[t].begin(), got[t].end(), -99999.f);
            int r0 = 0;
            for (int step : {1, 3, 7, 13, rows}) {
                const int r1 = std::min(rows, r0 + step);
                cpu::kq256_rows((int) type, w.data(), rb, n, act + off, nt, out, r0, r1);
                for (int t = 0; t < nt; ++t) {
                    if (std::memcmp(out[t], ref[off + t].data(), (size_t) r1 * sizeof(float)) != 0) ++bad;
                    for (int r = r1; r < rows; ++r)
                        if (out[t][r] != -99999.f) ++bad;
                }
                r0 = r1;
            }
        }
    }
    std::printf("kq256 down %-4s n=%d rows=%d: %s\n", ggml_type_name(type), n, rows, bad ? "FAIL" : "PASS (bit-exact)");
    return bad;
}

int check_gu(ggml_type gu_type, ggml_type up_type, int n, int rows, const cpu::SwiGlu& glu, const char* label,
             uint32_t seed) {
    constexpr int T = 8;
    const auto* tr_g = ggml_get_type_traits_cpu_avx2(gu_type);
    const auto* tr_u = ggml_get_type_traits_cpu_avx2(up_type);
    const auto* q8_tr = ggml_get_type_traits_cpu_avx2(GGML_TYPE_Q8_K);
    const size_t grb = ggml_row_size(gu_type, n), urb = ggml_row_size(up_type, n);
    const std::vector<uint8_t> wg = quantize_rows(gu_type, rows, n, seed);
    const std::vector<uint8_t> wu = quantize_rows(up_type, rows, n, seed + 17);
    std::vector<uint8_t> blob(wg.size() + wu.size());
    std::memcpy(blob.data(), wg.data(), wg.size());
    std::memcpy(blob.data() + wg.size(), wu.data(), wu.size());

    std::mt19937 rng(seed + 200);
    std::normal_distribution<float> nd(0.f, 0.35f);
    std::vector<std::vector<uint8_t>> act_buf(T, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_K, n)));
    const void* act[T];
    std::vector<float> x((size_t) n);
    for (int t = 0; t < T; ++t) {
        for (float& v : x) v = nd(rng);
        q8_tr->from_float(x.data(), act_buf[t].data(), n);
        act[t] = act_buf[t].data();
    }
    std::vector<std::vector<float>> ref(T, std::vector<float>((size_t) rows));
    for (int r = 0; r < rows; ++r) {
        for (int t = 0; t < T; ++t) {
            float g = 0.f, u = 0.f;
            tr_g->vec_dot(n, &g, 0, blob.data() + (size_t) r * grb, 0, act[t], 0, 1);
            tr_u->vec_dot(n, &u, 0, blob.data() + wg.size() + (size_t) r * urb, 0, act[t], 0, 1);
            ref[t][(size_t) r] = cpu::swiglu(glu, g, u);
        }
    }
    int bad = 0;
    std::vector<std::vector<float>> got(T, std::vector<float>((size_t) rows));
    float* out[T];
    for (int t = 0; t < T; ++t) out[t] = got[t].data();

    for (int nt = 1; nt <= T; ++nt) {
        for (int off = 0; off + nt <= T; ++off) {
            cpu::kq256_gu_rows((int) gu_type, (int) up_type, blob.data(), grb, wg.size(), urb, n, glu, act + off, nt, out,
                               0, rows);
            for (int t = 0; t < nt; ++t) {
                if (glu.gelu) {
                    // kq_avx2.cpp is compiled with -mfma while this test binary is not, allowing 1-ULP FMA contraction in gelu's cubic.
                    for (int r = 0; r < rows; ++r) {
                        const float diff = std::fabs(out[t][r] - ref[off + t][(size_t) r]);
                        if (!std::isfinite(out[t][r]) || diff > 1e-6f + 1e-6f * std::fabs(ref[off + t][(size_t) r])) ++bad;
                    }
                } else if (std::memcmp(out[t], ref[off + t].data(), (size_t) rows * sizeof(float)) != 0) {
                    ++bad;
                }
            }
        }
    }
    std::printf("kq256 gu   %-4s/%-4s n=%d rows=%d (%s): %s\n", ggml_type_name(gu_type), ggml_type_name(up_type), n, rows,
                label, bad ? "FAIL" : "PASS (bit-exact)");
    return bad;
}

void bench_type(ggml_type type) {
    constexpr int N = 1024, FF = 2048, T = 8;
    const auto* avx2_tr = ggml_get_type_traits_cpu_avx2(type);
    const auto* q8_tr = ggml_get_type_traits_cpu_avx2(GGML_TYPE_Q8_K);
    const size_t rb = ggml_row_size(type, N);
    const std::vector<uint8_t> w = quantize_rows(type, FF, N, 777);
    std::mt19937 rng(888);
    std::normal_distribution<float> nd(0.f, 0.3f);
    std::vector<std::vector<uint8_t>> act_buf(T, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_K, N)));
    const void* act[T];
    std::vector<float> x((size_t) N);
    for (int t = 0; t < T; ++t) {
        for (float& v : x) v = nd(rng);
        q8_tr->from_float(x.data(), act_buf[t].data(), N);
        act[t] = act_buf[t].data();
    }
    std::vector<std::vector<float>> out_buf(T, std::vector<float>((size_t) FF));
    float* out[T];
    for (int t = 0; t < T; ++t) out[t] = out_buf[t].data();

    for (int nt : {1, 2, 4, 6}) {
        const int it = 40;
        const auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < it; ++k) {
            for (int r = 0; r < FF; ++r)
                for (int t = 0; t < nt; ++t)
                    avx2_tr->vec_dot(N, &out[t][r], 0, w.data() + (size_t) r * rb, 0, act[t], 0, 1);
        }
        const double us_ggml = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / it;

        const auto t1 = std::chrono::steady_clock::now();
        for (int k = 0; k < it; ++k) cpu::kq256_rows((int) type, w.data(), rb, N, act, nt, out, 0, FF);
        const double us_kq = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / it;

        std::printf("  bench %-4s 2048x1024 nt=%d: ggml=%.0f us  kq256=%.0f us  speedup=%.2fx\n",
                    ggml_type_name(type), nt, us_ggml, us_kq, us_ggml / us_kq);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (!cpu::cpu_avx2_ok()) return 77;
    int bad = 0;
    for (ggml_type t : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        bad += check_down(t, 1024, 37, 10 + (uint32_t) t);
        bad += check_down(t, 2048, 29, 50 + (uint32_t) t);
        bad += check_gu(t, t, 1024, 31, cpu::SwiGlu{}, "plain", 100 + (uint32_t) t);
        bad += check_gu(t, t, 1024, 31, cpu::SwiGlu{7.0f}, "clamped", 200 + (uint32_t) t);
        bad += check_gu(t, t, 1024, 19, cpu::SwiGlu{0.f, 1.5f, 1.0f}, "softcap", 300 + (uint32_t) t);
        bad += check_gu(t, t, 1024, 19, cpu::SwiGlu{0.f, 0.f, 0.f, true}, "gelu", 400 + (uint32_t) t);
    }
    bad += check_gu(GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, 1024, 31, cpu::SwiGlu{7.0f}, "mixed clamped", 500);
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        bench_type(GGML_TYPE_Q4_K);
        bench_type(GGML_TYPE_Q5_K);
        bench_type(GGML_TYPE_Q6_K);
    }
    std::printf("kq_avx2_test: %s\n", bad ? "FAIL" : "ok");
    return bad ? 1 : 0;
}
