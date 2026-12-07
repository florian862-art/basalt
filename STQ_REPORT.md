# STQ-Trellis (`PAIR1`) & `experts.layout` v8 Implementation Report

- **Branch:** `feat/stq-loop-integration` (strictly local — **NEVER push to public GitHub**; production image `basalt-test:main-split-r19-stq`, rollback `r18-stq`)
- **Primary target pack:** `DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.basalt` (`278.73 GiB` on disk, `136.01 GiB` STQ routed experts, `avg 2.1393 bpw`, `145.6 GiB` active, `0 %` spill on `192 GiB RAM` + `2× RTX 5070 Ti 16 GiB` and on HP Z4 `2× RTX PRO 4500 32 GiB` + `128 GiB RAM`)
- **Predecessor pack:** `DeepSeek-V4.1-Flash-1017-STQ-Hot173-Loop.basalt` (`~269.7 GiB` on disk, `127.00 GiB` routed experts, `avg 1.997 bpw`)
- **Full German Reference, Rejected-Experiment Catalog & Reproducible Benchmark Cookbook:** `/home/florian/ai-stack/basalt-test/STQ-HOT173-LOOP.md`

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

---

## 3. Stage 3 & 4 — FullLoopCoda, Loop Integration, & Optimization Waves (`r16-stq` → `r18-stq`)

### Implemented & Verified Commits (`feat/stq-loop-integration`, strictly local)
- `567a76ef2`: 2-class v8 VRAM cache (`41/40` slots), byte-aware PCIe/CPU routing, bit-exact AVX2 `half_signed_i16`, 32-row GU slices & 16-task/thread work stealing (`Hot173` `tg struct 89.1 t/s`, `pp16384 1629 t/s`).
- `e762fe26d`: `--split-peer-fetch N` (`run_fetched_direct_v8_exl3`), byte-time-balanced dual-link PCIe (`Hot173` `tg struct 98.5 t/s`).
- `0828ad3c5`: Pure-integer AVX-512 + ZMM VNNI `stq_pair_avx512.cpp` (`0` AVX-512 leaks, HP Z4 Xeon W ready).
- `fe53d51f8`: CUDA redesign — warp-shuffle `fwht128` (`14 → 4` barriers), PAIR1 L2 prefetch fix, fused multi-rate `exl3_pair_rows_v8_kernel` (`REG: 63, STACK: 0`, `FullLoopCoda` `100.1 t/s`, `KLD-100 = 0.15114`, `PPL 2.7282`, `top-1 88.74%`).
- `7820aba05`: `ModelDesc::state_identity` (disk conversation-cache isolation by canonical loop adapter fingerprint + passes + LoopCD).
- `01b0799e9`: 21-op pure-int AVX2/VNNI PAIR1 decode (`-20.4%` at `nt=1`, bit-exact).
- `847cd4629`: Restored Paket-1 VRAM fixes and disabled `fetch_scratch` (`+18 ms/w` Looped `T=2`, fixes cache-freeze and saves `508 MiB` VRAM).
- `830bc2d1a`: Multi-class (3-class) v8 VRAM slots (`48/45` slots/layer), rational VMM interleave, BFS `keep_hottest` (`-5.6 ms/w` Looped `T=2`).
- `ab6dd4a1b`: `stq_prep_avx2`, parallel cross-expert prep, 16-row aligned granularity slicing.
- `3cb7621b8`: AVX-512 port of `r17` speedups (`6-op half_signed_from_raw`, `ROT=3` fold, `NT <= 2` split-half path; `0` ISA leaks).
- `50e3f5a0a` *(Welle 1)*: `n_active >= 1` routes 100% of PAIR1 decode through 63-reg `exl3_pair_rows_v8_kernel`, `float4` vectorized `exl3_copy_f4_kernel`, continuous `reclaim()`, `kStepTailTokens = 128` (short prompts `< 128` tok run without tier lend: TTFT `4.18 → 1.42 s`, `0` lends).
- `8b799811d` *(Welle 3C, `r18-stq`)*: `NWARP = 4` (32 warps/SM, `REG: 64 / STACK: 0`), `rot = 19 → 3` half-swap, `(v >> pos) & 0xffffu` replacing PTX `bfe.u32` (removes 40 `SGXT` & 88 `PRMT` on `sm_120`), late `s0/s1` load (`STACK: 0`), barrier guard, HP-Z4-safe `homes_.main == 0` guard in `reclaim_keep_free()`.

### Rejected Approaches (Anti-Regression Summary)
1. CPU 256 KiB `vpgatherdd` LUT (`+23%` slower); CPU F16C+FMA (slower + broke batch invariance); `split_s01` at `NT <= 4` (`+9%` slower at `nt=4`).
2. `fetch_scratch = 20` + `kAdmitMargin = 2` on critical path (froze LRU cache: `+18 ms/w` Looped `T=2`); `kAdmitMargin = 0` globally (exploded background `promote()` `78k → 121k`, `-10 t/s` Stock).
3. Heat-directed split fetch (`s3a`: `+3.8..7.95 ms/w` slower, overloaded Main GPU); sublinear `layer_weights` (`s3b`: `-1.3 pp` GPU 1 hit rate); `--split-peer-fetch 12` (lost 1 slot/layer on GPU 1, no win).
4. Unscaled `pair_bits` (`Welle 3A`: ~25% FP16 subnormals triggered SM 12.0 `HMMA` slowpath + `STACK: 40`); 2-band-per-block (`Welle 3D`: `+13..19%` slower); `fwht128_pair` (`Welle 3E`: noise); `exl3_rows_kernel` launch bounds (`STACK: 8`, `-30 t/s` prefill).
5. 1-pass FP16 `x.hi`-only (`Welle 3B`): `-30%` GPU microbench, **REJECTED by KLD-20 gate** (`0.13837 → 0.14078`, `p99 1.874 → 2.072`) for only `-0.7 ms/w` end-to-end (proving GPU compute is now hidden behind PCIe + DDR5 overlap on the 2× 5070 Ti rig).

### Final `r18-stq` (`8b799811d`) Verified Reference (`2× RTX 5070 Ti`, `--gpu 1,0 --gpu-mode split --kv fp8 --spec 8 --draft-experts 32 --pool-workers 20 --split-peer-fetch 8`)
- **Tests:** `check_isa_isolation.py build` (`0` leaks), `prefill_plan_test` (`ok`), `expert_tier_test` (`ok`), `stq_pair1_parity` (`0` failures), `exl3_gpu_parity` (`PAIR1 v8 BIT-EXACT ok`, `worst grouped rel 6.987e-07 -> PASS`).
- **Quality (`KLD-100`, bit-exact `0.0000` Δ):** `PPL 2.7282 ± 0.0341`, `KLD 0.15114`, `top-1 88.74%` (`KLD-20: 0.13837 / 90.94%`).
- **Stock `T=1` `basalt-bench` (`-p 16384 -t conv,struct,prose --seed 1`):** `tg struct 106.7–109.2 t/s` (`52.79 / 54.03 ms`, `w=6: 51.5–52.1 ms`), `tg conv 52.8–54.3 t/s` (`36.43 / 38.37 ms`), `tg prose 52.5 t/s` (`29.83 / 31.00 ms`), `pp16384 1588 t/s`, `48 / 45` VRAM slots/layer, `0%` spill.
- **Looped `T=2` (`r5a-000250`, `ω=0.25`, `262K`):** CLI `--greedy` `79.82 ms/w` (`1.42 s` short-prompt TTFT, `0` lends, `hit 70.9% / 63.1%`); Live `:8005` `45.1–52 t/s` (`57.6 ms/w`, `hit 81.0–83.6%`).
- **GPU microbench (`benchmarks/bench_exl3_gpu.cpp`):** `mixed(34..48)` `nc=1/2/4/6/8`: `242.5 / 249.2 / 264.9 / 340.3 / 372.9 µs`; `unif(36)` `nc=2/6`: `211.8 / 289.7 µs` (`-4.7%` to `-12.6%` vs Welle 1).

---

## 4. Stage 5 (`r19-stq`, 2026-12-07) — Automatic Hardware-Agnostic DSpark Drafter Placement & Full `KLD-100`

- **Code change (`context_policy.hpp`, `model.hpp`, `model.cpp`, `context_policy_test.cpp`):**
  - Replaced unweighted `pack_.experts[l].blob_bytes` (`max_blob`) in `DsModel::split_place()` with `ctxp::weighted_expert_slot_bytes()` using per-layer mean expert blob size (`avg_blob(l)`) multiplied by `loop_passes` in `[core_start, core_end)` when `loop_passes >= 2`.
  - All existing `choose_drafter_card()` safety guards (`same_device`, `fits(0)`, `fits(1)`, explicit `--drafter-device`) preserved 100% unchanged; verified across `2× 16 GB`, `2× 32 GB`, `32+16`, `16+32`, and single-GPU in `context_policy_test`.
- **Verified A/B & `KLD-100` (`25,500` rows vs BF16 `PPL 2.7314` on `r19-stq`):**
  - **`STQ-FullLoopCoda` (`145.6 GiB`):** `KLD-100 = 0.15183` (`median 0.02022`, `p99 1.7908`, `PPL 2.7332 ± 0.0343`, `same top-1 88.56%`); Stock `tg struct 111.2 t/s` (`w=6 p50 50.16 ms`), `48/45` slots (Drafter Card 0); Looped `T=2` CLI `18.69 s` (`42.8 t/s`, `1.41 s` TTFT, `0` lends) — **0% regression**.
  - **`STQ-1.75bpw-Q8Trunk` (`121.0 GiB`):** `KLD-100 = 0.21532` (`median 0.03044`, `p99 2.5906`, `PPL 2.8691 ± 0.0364`, `same top-1 86.23%`, beats `UD-IQ2_XXS` `0.2408 / 85.50%`); Stock `T=1` keeps Card 1 (`69/48` slots, **`134.9 t/s`** `tg struct`, `pp16384 1979 t/s`); Looped `T=2` automatically flips to **Card 0** (`45 → 60` GPU-1 slots, Loop-Core `56 → 75`, GPU-1 hit `68.2% → 75.0%`, **`67.97 ms/w = 48.6 t/s`**, `1.13 s` TTFT).
  - **30-Problem LCB v6 Overnight (`T=2`, `48K` budget):** `STQ-1.75bpw T=2` **`21/30` (70.0%, `5/10` Ultra-Ultra-Hard, `57.2 t/s`)** vs `STQ-FullLoopCoda T=2` **`20/30` (66.7%, `4/10` Ultra-Ultra-Hard, `49.8 t/s`)**.
