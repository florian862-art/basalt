# STQ-Trellis (`PAIR1`) & `experts.layout` v8 Implementation Report

- **Branch:** `feat/stq-trellis` (base `07709eeed`)
- **Target pack:** `DeepSeek-V4.1-Flash-1017-STQ-Hot173-Loop.basalt` (`~269.7 GiB` on disk, `127.00 GiB` STQ routed experts, `avg 1.997 bpw`, `0 %` spill on `192 GiB RAM` + `2× RTX 5070 Ti 16 GiB`)

---

## 1. Summary of Implemented Stages

### Stage 1 — `PAIR1` Codec, CPU Kernels & CUDA Kernels
- Added 21 `PAIR1` type IDs `192..212` (`n = 24, 26, ..., 64`, step 2) with Sushi `PAIR1_ROWS` constants, pair-major `[OT/2][IT][2][n]` addressing, tail-biting 16-bit codeword extraction, and `tensorCorePerm` element mapping.
- Implemented CPU scalar reference (`stq_pair_cpu.cpp`), AVX2 (`stq_pair_avx2.cpp`), and AVX-512 (`stq_pair_avx512.cpp`) kernels with bit-exact parity across all 21 rates and ISA-isolated build verification (`tools/check_isa_isolation.py` = 0 leaks).
- Extended CUDA `exl3_kernels.cu` (`exl3_expert_grouped`, `exl3_dequant_gu_f16`, `exl3_dequant_down_f16`) to support all 21 `PAIR1` rates alongside `mul1` EXL3.
- Verified real safetensors decoding ground truth (`L24 gate_proj[0]`, `STQ-2.7bpw n=56` vs `STQ-1.75bpw n=40`): **`cosine_sim = 0.970556`**.

### Stage 2A — Per-Expert Layout v8 & Compact All-in-RAM Packing
- Fixed an 8× size bug in `stq_pair_matrix_bytes` (`n_in * n_out * n / 128`, verified against real `5120×2304 @ n=40 = 3,686,400 B`).
- Raised `kExl3MaxN` (`4096 → 8192`) and `kNativeHBytes` (`3072 → 9216`) for DeepSeek-V4.1 (`n_embd = 5120`, `n_ff = 2304`, `F32` activations).
- Extended `experts.layout` to v8 (`e layer expert gu d up blob`) across `expert_layout`, `expert_source`, and `expert_tier`, supporting both single-GPU and `--gpu-mode split` via per-layer `ExpertTierSpec::Layer` metadata.
- Implemented **compact all-in-RAM v8 packing (`ram_compact_`)** when all `n_expert` experts live in pinned RAM (`homes_.main == 0 && homes_.file == 0`): allocates exact `127.00 GiB` instead of `188.6 GiB` max-strided (`-61.6 GiB` RAM saved), while preserving slot-strided RAM with 1 spare for dynamic swapping/file tiers.
- Fixed every expert copy/DMA site (`load_ram`, `claim`, `Queued`, `move_to_peer`, `PeerMove`, `fetch_impl`, `keep_hottest`, `read_misses`) to transfer exact `blob_bytes_at(layer, e)` and fixed `cpu_start_grouped` so the final CPU format group runs asynchronously overlapping GPU work.

### Stage 2B — Clamped SwiGLU & DeepSeek-V4.1 Decode + Prefill
- Wired `swiglu_limit` (`10.0f` for DeepSeek-V4.1) through CPU (`native_expert.cpp`, `exl3_cpu.cpp`, `stq_pair_cpu.cpp`) and CUDA (`exl3_kernels.cu`, `iq_kernels.cu` routing `exl3_family` to `exl3_expert_grouped`).
- Added v8 parsing and full per-expert validation to `deepseek41/pack.{hpp,cpp}` and `deepseek41/model.cpp`, fixed `staged_stride()` divide-by-zero for EXL3/PAIR1 (`bs = 256`), and accounted `stq_dq_bytes` (`~174 MiB`, without unneeded MMQ read-ahead reserve) in `prefill_plan.hpp`.
- Updated `deepseek41/ops_kernels.cpp` decode path: allocates `F32` `ex_xf32_` + `exl3_expert_scratch_bytes` + non-aliasing multi-bucket plan slots (`kMaxPlanBuckets = 8`), keeps uniform CUDA-graph path untouched, and buckets v8 experts by `(gu_type, d_type)` (including mixed `n32/n26` experts).
- Added double-buffered 3-stage STQ prefill pipeline (`routed_stq`) in `deepseek41/prefill_ffn.{hpp,cu,cpp}` (`copy_` H2D / zero-copy VRAM → `dq_st_` FP16 dequant → `st` cuBLAS FP16 GEMMs + clamped interleaved SwiGLU + weighted sum).

### Stage 2C — Streaming DeepSeek-V4.1 Pack Converter (`tools/convert/stq_pack.py`)
- Fixed `tools/convert/stq.py` raw `uint16` cast bug (`.view("<f2").astype(np.float64)`).
- Implemented `tools/convert/stq_pack.py` (`--hybrid none|hot173-loop|full-loop-coda`, `--verify`, constant ~50 MiB RAM streaming):
  - Copies all non-expert sections (`gguf`, `dense`, `vision/mmproj`, `dspark/gguf`, `Q5_K` `engram`, tokenizer) 1:1 from `--base`.
  - Verifies cosine-1.0 router bijection and bit-exact `bias`/`bias_vl` on every layer, re-emitting experts in canonical `--base` BF16 order `0..383` (100% compatible with `data/profiles/deepseek41-40x384.prof`).
  - Added synthetic round-trip unit test `tools/convert/test_stq_pack.py` covering non-identity permutations, mixed `gu != d` rates, and SHA-256 verification.

---

## 2. Verification Results

### CPU & Build Checks (Verified)
- `ninja -C build`: **0 warnings, 0 errors** (full build including `basalt`, `basalt-bench`, `exl3_gpu_parity`, `ds41_prefill_ffn_parity`, `expert_tier_test`).
- `ctest --test-dir build -L cpu -E model_layering`: **124/124 PASSED** (including `stq_pair1_parity`, `exl3_cpu_parity`, `expert_layout_test`, `ds41_pack_test`).
- `tools/check_model_layering.py`: **PASS**.
- `tools/check_isa_isolation.py`: **0 AVX-512 leaks**.
- `tools/convert/test_stq_pack.py`: **PASS**.
- `tools/convert/stq_pack.py --hybrid hot173-loop`:
  - `40×384` experts, `127.00 GiB` (`136,366,755,840 B`), `avg 1.997 bpw`
  - `hi=3827`, `lo=11533`, `router min_cos=1.000000`, `max_bias=0.00e+00`, `cold_in_lo_g01=0`
  - Rate distribution: `n24_d24=6789`, `n26_d26=2908`, `n32_d26=1`, `n32_d32=993`, `n40_d40=2014`, `n48_d48=1105`, `n56_d56=1550`

### GPU Parity & Live Benchmarks (Verified on `2× RTX 5070 Ti`, `192 GiB RAM`)
- `build/exl3_gpu_parity`: **PASS** — all 21 PAIR1 rates (`n24..n64`), mixed `n40/n26` clamped SwiGLU (`lim=0.5`, `rel 7.44e-07`), `36/36` width `1..8` bit-identical, FP16 dequantizer `worst 0.500 ulp` (`0` of `4,915,200` beyond FP16 rounding).
- `build/ds41_prefill_ffn_parity`: **PASS**.
- `build/expert_tier_test`: **PASS** (`ok`).
- Pack build & SHA-256 verification (`DeepSeek-V4.1-Flash-1017-STQ-Hot173-Loop.basalt`, `269.71 GiB`): **14/14 sections SHA-256 ok**, loads `136.6 GiB` in **30 s** (`53.2 + 73.8 = 127.0 GiB` compact v8 RAM, **`0 %` spill**).
- `basalt-bench --kld 100` (`dsv41-bf16-base.kld`, `--gpu 1,0 --gpu-mode split --kv fp8`):
  - **PPL `2.7970 ± 0.0353`** (base `2.7314`, `ln(PPL/base) = 0.02374`)
  - **KLD mean `0.18157`**, **median `0.02349`**, **same top-1 `87.75 %`** (`-24.6 %` KLD vs `UD-IQ2_XXS` `0.2408` / `85.70 %` at `-19.1 GiB` less active RAM!)
- `basalt-bench -p 16384 -t conv,struct,prose` (`--gpu 1,0 --gpu-mode split --kv fp8 --spec 8 --draft-experts 64`):
  - **Baseline (pre-optimization):** `pp16384 = 1213 t/s`, `tg conv = 19.4 t/s`, `tg struct = 30.2 t/s`, `tg prose = 18.9 t/s`
  - **Opt 1 (Blackwell `__hadd2`/`__hmul2`, odd-only `LaneWin`, async v8 `ExpertPool`, 1-slot STQ prefill staging, fused `ne<=24` small-row prefill, odd-table AVX2):** `pp16384 = 1309 t/s`, `tg conv = 29.5 t/s`, `tg struct = 48.0 t/s`, `tg prose = 30.3 t/s`
  - **Opt 2 (+ `g`-outer register-resident AVX2 with lazy 256 KiB exact L2 LUT, 3.15× CPU speedup `2403 → 764 µs/expert`):**
    - **`pp16384`**: **`1302 t/s`** (`+7.3 %`)
    - **`tg conv`**: **`31.6 t/s`** (`75.7 %` accept, `1.70` draft len, **`+62.9 %`**)
    - **`tg struct`**: **`51.5 t/s`** (`99.6 %` accept, `5.06` draft len, **`+70.5 %`**)
    - **`tg prose`**: **`34.2 t/s`** (`64.8 %` accept, `1.06` draft len, **`+81.0 %`**)
    - Balanced PCIe/CPU roofline: CUDA0 `bus 69%/67%`, CUDA1 `bus 75%/73%`
- Loop adapter A/B (`r5a-000250` vs `r4bp-000200`): requires merging `feat/stq-trellis` with `feat/basalt-all-in-one` (upstream `main` base does not include local `--loop-adapter`).
