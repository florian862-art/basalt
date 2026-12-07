# STQ-Trellis (PAIR1) — progress log

Newest entries last. Plan: `STQ_PLAN.md`.

## 2026-12-06 — Stufe 1, part 1 (committed `ee9461c0`)

- Codec: `stq_pair_cpu.cpp` (scalar reference, tile decode, rows, GU/down wrappers), `stq_pair_avx2.cpp`,
  `stq_pair_avx512.cpp`, shared table builders `exl3_avx2_tables.hpp` / `exl3_avx512_tables.hpp`.
- `native_expert.cpp` / `pool.cpp` / `peer_experts.cpp` dispatch; `CMakeLists.txt` + `check_isa_isolation.py`.
- `tests/kernels/stq_pair1_parity.cpp`: 21 rates, dequantizer, refusals, per-rate ISA parity, every token
  position of every group size. Green.
- `ctest -L cpu`: 124/125 (only `model_layering`, which needs the git worktree the container does not mount;
  `python3 tools/check_model_layering.py` on the host passes). ISA isolation: 0 leaks.

## 2026-12-06 — Stufe 1, part 2 (CUDA)

- `exl3_kernels.cu` templated on `(K2, N)`: `N` is the PAIR1 rate, 0 the mul1 codebook. `step_end_of`,
  `tile_words`, `tile_stride` (mul1 `[OT][IT][tile]`, PAIR1 `[OT/2][IT][2][tile]`), `band_words`, `pair_bits`,
  `half_sum_scaled`, `kPairRows`, `tile_frag` (A register r holds pair `kPair[r]` = {0,2,1,3}), the dequantizer's
  stage 1 (odd step's pair), `launch_pair_rows(_w)`, `dequant_matrices` PAIR1 dispatch, `exl3_expert_supported`
  / `exl3_expert_layout` PAIR1.
- `iq_kernels.cu`: `exl3_family(type)` = EXL3 or PAIR1, used by `native_expert_layout`, scratch, grouped.
- `deepseek41/model.cpp`: the load gate routes the EXL3 family to `exl3_expert_supported`.
- `exl3_gpu_parity`: PAIR1 at all 21 rates plus mixed gate/up vs down rates; an independent PAIR1 bit-ring
  transcription (tile = 2 n bytes = 16 n bits) checks the reference decoder; the bench skips instead of
  aborting when a serving engine holds the card.
- Result on the RTX 5070 Ti (`--gpus all`): PASS, worst grouped error max abs 3.2e-06 / rel 6.9e-07 / element
  rel 4.7e-05, dequantizer within 0.5 ulp of an fp16 rounding at every rate.

### Bugs found and fixed here
- The dequantizer multiplied the word offset by `W` twice (`band_words` already returns words).
- The rows kernel and the dequantizer used one tile stride for both codebooks; PAIR1 tiles are `2 n` bytes,
  so a band's input tiles are `2 * n / 2` words apart (`tile_stride`).
- The independent PAIR1 transcription wrapped bits at `128 n` instead of `16 n` (a PAIR1 tile is `2 n` bytes).

## 2026-12-06 — Stufe 2, FullLoopCoda & Hebel 1–5 (`r16-stq`, `fe53d51f8` / `7820aba05`)

- Layout v8 (`experts.layout` per-expert rates) + compact all-in-RAM packing (`-61.6 GiB`), streaming converter `tools/convert/stq_pack.py` (`--hybrid full-loop-coda`, canonical BF16 order `0..383`, SHA-256 verified).
- Merged into strictly-local branch `feat/stq-loop-integration` with loop adapters + thinking stagnation guards + `ModelDesc::state_identity` (`7820aba05`).
- Hebel 1–5 (`567a76ef2`, `e762fe26d`), AVX-512 pure-int ZMM VNNI (`0828ad3c5`), CUDA warp-shuffle `fwht128` + fused v8 PAIR1 dispatch (`fe53d51f8`): `FullLoopCoda` `100.1 t/s` `tg struct`, `KLD-100 = 0.15114` (`PPL 2.7282`, `top-1 88.74%`).

## 2026-12-06 — Tiefenoptimierung `r17-stq` & `r18-stq` (`01b0799e9` .. `8b799811d`, strictly local)

- `01b0799e9`: 21-op pure-int PAIR1 AVX2/VNNI decode (`-20.4%` at `nt=1`, bit-exact).
- `847cd4629`: Restored Paket-1 VRAM fixes & disabled `fetch_scratch` (`+18 ms/w` Looped `T=2`, `-508 MiB` VRAM).
- `830bc2d1a`: 3-class v8 VRAM slots (`48/45` slots/layer), rational VMM interleave, BFS `keep_hottest` (`-5.6 ms/w`).
- `ab6dd4a1b`: `stq_prep_avx2`, parallel cross-expert prep, 16-row aligned gran slicing.
- `3cb7621b8`: AVX-512 port (`6-op half_signed_from_raw`, `ROT=3` fold, `NT <= 2` split-half; `0` ISA leaks).
- `50e3f5a0a` (Welle 1): `n_active >= 1` 63-reg PAIR1 dispatch, `float4` copy kernel, continuous `reclaim()`, `kStepTailTokens = 128` (`1.42 s` short-prompt TTFT, `0` lends).
- `8b799811d` (Welle 3C): `NWARP = 4` (32 warps/SM, `REG: 64 / STACK: 0`), `rot = 19 → 3` fold, shift-mask `bfe16` (no `SGXT`/`PRMT`), late `s0/s1`, HP-Z4-safe `homes_.main == 0` reclaim guard.
- Config sweet-spot on 24-core 270K Plus: `--pool-workers 20 --split-peer-fetch 8 --draft-experts 32`.
- Deployed live on `:8005` as `basalt-test:main-split-r18-stq`: Stock `tg struct 106.7–109.2 t/s` (`52.8/54.0 ms`), Looped `T=2` CLI `79.82 ms/w`, Live `45.1–52 t/s` (`hit 81–83.6%`), `0.0000` KLD delta.

## 2026-12-07 — Automatic Hardware-Agnostic DSpark Drafter Placement (`r19-stq`) & Full `KLD-100` + 30-Problem LCB v6 Verification

- Added `ctxp::weighted_expert_slot_bytes()` (`context_policy.hpp`), populated `loop_plan_core_start_/end_/passes_` before `split_open()` (`model.hpp`/`model.cpp`), and added 16 multi-platform unit tests in `context_policy_test.cpp` (`2× 16 GB`, `2× 32 GB`, asymmetric `32+16`/`16+32`, single-GPU, Stock `T=1` & Looped `T=2`).
- All checks green: `check_isa_isolation.py` (`0` leaks), `context_policy_test`, `prefill_plan_test`, `expert_tier_test`, `stq_pair1_parity` (`0` failures), `exl3_gpu_parity` (`BIT-EXACT ok`, `PASS`).
- A/B verified on `2× RTX 5070 Ti`:
  - `STQ-FullLoopCoda`: **0% regression** (Drafter card 0, `48/45` slots Stock, `111.2 t/s` `tg struct`, `18.69 s` Looped `T=2`).
  - `STQ-1.75bpw-Q8Trunk`: Looped `T=2` automatically moves Drafter to card 0 (`45 → 60` GPU-1 slots, Loop-Core `56 → 75`, GPU-1 hit `68.2% → 75.0%`, `69.27 → 67.97 ms/w = 48.6 t/s`, `1.13 s` TTFT); Stock `T=1` optimally keeps card 1 (`69/48` slots, `134.9 t/s`).
- `KLD-100` (`25,500` rows vs BF16 `PPL 2.7314` on `r19-stq`):
  - `STQ-FullLoopCoda`: `PPL 2.7332 ± 0.0343`, `KLD 0.15183` (`p99 1.7908`), `same top-1 88.56%`.
  - `STQ-1.75bpw-Q8Trunk`: `PPL 2.8691 ± 0.0364`, `KLD 0.21532` (`p99 2.5906`), `same top-1 86.23%` (beats `UD-IQ2_XXS` `0.2408 / 85.5%` at `-40.4 GiB`).
- 30-problem overnight LCB v6 (`20` baseline + `10` new Ultra-Ultra-Hard AtCoder, `T=2`, `48K` budget): `STQ-1.75bpw-Q8Trunk T=2` **`21/30` (70.0%, `5/10` UH, `57.2 t/s`)** vs `STQ-FullLoopCoda T=2` **`20/30` (66.7%, `4/10` UH, `49.8 t/s`)**, both `weird=0` and `agentic 2/2`.
- Deployed live on `:8005` as `basalt-test:main-split-r19-stq` (`r18-stq` kept as rollback). Strictly local commit only (no remote push).

## Open / Next

- Verify `./build/stq_pair1_parity` and `FullLoopCoda` on HP Z4 (`2× RTX PRO 4500 32 GB` + `Xeon W AVX-512` + `128 GiB RAM`).
- Keep strictly local (NO `git push` of STQ/PAIR1/Trellis branches or docs).
- Full benchmark cookbook & rejected-experiments reference: `/home/florian/ai-stack/basalt-test/STQ-HOT173-LOOP.md`.
