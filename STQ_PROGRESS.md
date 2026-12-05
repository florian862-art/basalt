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

## Open

- Stufe 1 converter (`--stq`, `--engram-from`), then Stufe 2 (layout v8 per-expert types).
