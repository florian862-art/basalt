# STQ-Trellis (PAIR1) support — implementation plan

Status: planning (Stufe 1 + Stufe 2). Branch `feat/stq-trellis`.
Reference: `beamivalice/sushi` (MIT), read-only at `/tmp/sushi-ref`. Authoritative files:
`src/exl3/expert_exl3.zig`, `src/exl3/codebook_tables.zig`, `src/exl3/layout.zig`, `docs/pack-format.md`.

## 1. What STQ is

A routed expert bank of an STQ pack is the same EXL3 architecture Basalt already runs (Hadamard-128 on both
sides, `suh` / `svh` fp16 vectors, 16x16 tail-biting trellis tiles), with two differences:

1. **Codebook `pair1`.** Two weights are decoded from one codeword (the odd weight's 16-bit window), by a
   hash-mask pair: `product = cw * mult` (uint32 wrap), `w0 = halfSumScaled(product & mask0)`,
   `w1 = halfSumScaled(rotl(product, rot) & mask1)`. One parameter row per even rate `n = 24, 26, ..., 64`.
2. **Tile order `pair_major`.** An expert's tiles are stored `[OT/2][IT][2][n]` instead of `[IT][OT][n]`, so an
   output tile pair's whole K range is one run.

Everything else (blob layout `[gate | up | down | suh_g svh_g suh_u svh_u suh_d svh_d]`, activation
transform, Hadamard, `suh`/`svh`, SwiGLU) is the EXL3 architecture.

## 2. PAIR1 mathematics (bit-exact)

Constants, verbatim from `expert_exl3.zig` (`PAIR1_ROWS`, 21 rows, `n = 24, 26, ..., 64`):

| n | mult | rot | mask0 | mask1 |
|---|---|---|---|---|
| 24, 26 | 0x58F41BF3 | 3 | 0x8ED78C13 | 0x8EEE8C03 |
| 28 | 0x7AA2BE15 | 3 | 0x8ED78C13 | 0x8ECE8C03 |
| 30 | 0x7B229E11 | 3 | 0x8ED78C13 | 0x8ECE8C03 |
| 32 | 0x3B22BE15 | 3 | 0x8ED78C13 | 0x8ECE8C03 |
| 34, 36, 40 | 0x46C63E17 | 19 | 0x8F9A8E6E | 0x8E258FFE |
| 38 | 0x46C63E17 | 19 | 0x8E6E8F9A | 0x8E258FFE |
| 42..54 | 0xF75D60FF | 19 | 0x8E6E8F9A | 0x8E258FFE |
| 56 | 0x82439F67 | 19 | 0x8E6E8F9A | 0x8E258FAE |
| 58 | 0xE2C7FC0D | 19 | 0x8F408FB0 | 0x8F918F89 |
| 60, 62, 64 | 0xE2C7FC0D | 19 | 0x8F408FA0 | 0x8F118FC9 |

`scale = 4096` for every row. Decode of one codeword `cw` (uint16):

```
product = cw * mult                      // uint32 wraparound
w0 = halfSumScaled(product & mask0)
w1 = halfSumScaled(rotl32(product, rot) & mask1)

halfSumScaled(h):
    lo = f16(h & 0xffff); hi = f16(h >> 16)      // the two halves read as fp16 bit patterns
    s  = f16(lo + hi)                            // fp16 add, round-to-nearest-even
    return f16(s * 4096.0)                       // fp16 multiply by a power of two, then f16 round
```

The result is an fp16 bit pattern. Every ISA must produce the same bits: the scalar path uses
`f32_from_f16` / `f16_from_f32` (round-to-nearest-even); the vector paths use F16C `vcvtph2ps` /
`vcvtps2ph` with the same rounding. `4096` is exact in fp16, so the second multiply only rounds
subnormals/overflow, exactly as the reference does.

### 2.1 Bitstream and codewords

A tile is 256 steps of `n` bits (total `16 n` bits), read as little-endian uint32 words, most significant
bit first. Step `t`'s window ends at `bitEnd(t) = ((t + 1) * n) >> 4`. For pair `j = 0..127` the codeword is
the window ending at `bitEnd(2j + 1)` (the odd weight), tail-biting:

```
bit2 = bitEnd(2j+1) + 16*n
hi   = (bit2 - 1) / 32
lo   = (hi + 1) % (n / 2)
shift = (hi + 1) * 32 - bit2
v = (u32[lo] << 32) | u32[hi]
cw = (v >> shift) & 0xffff
```

### 2.2 Step -> tile element

`tensorCorePerm` (from `expert_exl3.zig`): for `thread = 0..31`, `r0 = (thread % 4) * 2`, `c0 = thread / 4`,
the eight steps `8*thread + j` map to `(r0 + {0,1,8,9}[j%4]) * 16 + (c0 + {0,8}[j/4])`. Pair `j` decodes
`w0` to `perm[2j]` and `w1` to `perm[2j+1]`; those two are `(input even, output c)` and `(input odd, output c)`.
So a pair is two consecutive inputs at one output, and the tile's weight matrix is `w[input * 16 + output]`.

### 2.3 Tile order

`pair_major` index of tile `(kt, nt)` (`IT = in/16`, `OT = out/16`):

```
index = ((nt / 2) * IT + kt) * 2 + (nt % 2)
```

`tileMajor` (pack -> pair_major) moves `(tk, pair*2 + o)` to `((pair*IT + tk)*2 + o)`. The converter copies
the source `trellis_pm` bytes unchanged; the engine reads them with the index above.

## 3. Type ids and blob layout

Existing EXL3 mul1 ids are `160 + 2K` (162..176). PAIR1 gets its own range, keyed by the packed halfword
count `n` (even, 24..64):

```
kStqPairTypeBase = 192
type = 192 + (n - 24) / 2        // 192 .. 212, one id per PAIR1 rate
```

`stq_pair_supported(type)` / `stq_pair_n(type)` are the only predicates. `exl3_supported` stays mul1-only so
no PAIR1 blob can reach a mul1 kernel.

Blob layout is unchanged from EXL3:

```
[gate trellis | up trellis | down trellis | suh_g svh_g suh_u svh_u suh_d svh_d]
```

with `gu_row = n_in * n_out * n / 16` bytes (the same expression as `exl3_matrix_bytes` with `k2 = n`),
`up_off = gu_row * n_ff`, `down_off = 2 * up_off`, `tail = 6 * (n_embd + n_ff)`. The trellis bytes are
pair-major; `suh` / `svh` keep their names and bytes.

## 4. Activation and rows arithmetic

Activation prep is the EXL3 one (`suh`, Hadamard-128, per-128-block int16 quantization with scale `d` and
offset `off`). PAIR1 adds an input-order copy of the int16 values to `Exl3Act` (`qi[kExl3MaxN]`), because the
PAIR1 weight is not an affine function of a bytesum and cannot use the mul1 slot-order trick.

Rows, per output band of 16 and per 128-input block:

```
for each input tile kt of the block:
    decode the tile's 256 weights w[input * 16 + output]
    for input i = 0..15, in order:
        q = qi[16*kt + i]
        for output o = 0..15: s[o] = fma(w[16*i + o], q, s[o])
acc[o] = fma(s[o], d[block], acc[o])
out[16*band + o] = acc[o]
```

The per-output addition order is input 0..127 in block order, then block scale, then the next block. Scalar,
AVX2 and AVX-512 all use that order, so their results are bit-identical. There is no `k_inv` / `off` finish:
the PAIR1 weight is already the real fp16 value.

## 5. Stufe 1 — files and changes

### Core codec
- `include/basalt/kernels/cpu/exl3_cpu.hpp`: PAIR1 ids, predicates, `StqPair` row struct, `stq_pair_row(n)`,
  `stq_decode_pair(cw, row)` (inline, exact), `stq_tile_codewords`, `stq_dequant_inner`, declarations for
  `stq_prep` (reuses `exl3_prep`), `stq_rows`, `stq_gu_rows`, `stq_down_rows`, and the AVX2/AVX-512 entry
  points in `exl3_detail`.
- `src/kernels/cpu/stq_pair_cpu.cpp` (new): the scalar PAIR1 decoder, tile decode, rows, and the GU/down wrappers.
- `src/kernels/cpu/stq_pair_avx2.cpp` (new): `stq_rows_avx2` (8 outputs at a time, F16C half-sum, same order).
- `src/kernels/cpu/stq_pair_avx512.cpp` (new): `stq_rows_avx512` (16 outputs at a time).
- `src/kernels/cpu/exl3_avx2_tables.hpp`, `exl3_avx512_tables.hpp` (new): the state-table builders, shared with
  the EXL3 rows (`make_tables(bytes, rate, den)`), so one builder serves both codebooks.
- `src/kernels/cpu/native_expert.cpp`: `native_fmt` accepts PAIR1 (same geometry checks), `native_gu_rows` /
  `native_down_rows` dispatch to the PAIR1 wrappers.
- `src/kernels/cpu/pool.cpp`: the raw/finish paths for PAIR1.

### GPU
- `src/kernels/cuda/exl3_kernels.cu`: a PAIR1 template parameter on the rows kernel (`pair_frag` decodes the
  odd step's codeword to `(w0, w1)`), pair-major tile addressing, a PAIR1 dequantizer stage (same butterflies,
  pair decode), `exl3_expert_supported` / `exl3_expert_layout` / scratch / grouped accept PAIR1.
- `include/basalt/kernels/exl3_kernels.hpp`: no new symbol names; the existing ones cover PAIR1.

### Model wiring
- `src/models/hy4flash/pack.cpp`, `src/models/deepseek41/pack.cpp`: accept PAIR1 type ids (the layout parser
  already calls `native_fmt`, which now accepts them).
- `src/models/deepseek41/model.cpp`: the `native_expert_supported` gate accepts PAIR1.
- `src/models/hy4flash/session.cpp`: `native_expert_layout` already dispatches; no change beyond the gate.

### Converter
- `tools/convert/stq_checkpoint.py` (new): streaming reader of an STQ safetensors pack (`trellis_pm`, `suh`,
  `svh`, `gN` rate groups), writes `experts` + `experts.layout` and the dense/gguf sections from a BASE pack.
  `pair_major` bytes are copied unchanged; `suh`/`svh` are copied unchanged; the six vectors are concatenated
  per expert. Refuses odd `n`, a rate outside 24..64, a group count that does not match the router rows, and a
  blob whose size disagrees with the type.
- `tools/convert/convert.py`: a `--stq DIR` mode beside `--exl3`.
- `tools/convert/test_stq_checkpoint.py`: synthetic round-trip and real HTTP-range smoke.

### Tests
- `tests/kernels/stq_pair1_parity.cpp`: the 21 rows against a double reference; the Sushi ceilings
  (`max|w| = 2.734375` at n=24, `3.71875` at n=64); `tensorCorePerm`; cross-ISA bit-exactness at every rate;
  the pool entry points; a zero block and a subnormal block.
- `tests/kernels/stq_pair1_gpu_parity.cpp`: GPU rows and dequantizer against the same reference.
- `tools/convert/test_stq_checkpoint.py`: layout/round-trip, real headers, one expert per target pack.

## 6. Stufe 2 — per-expert rates

### Layout schema (v8)
`experts.layout` v8 adds a per-expert size table. To keep the streaming format simple and bounded:

```
# experts v8: layer gu_type d_type offset blob_bytes up_type (n_expert N, total T)
<layer> <gu> <d> <offset> <max_blob> <up>
<layer> <expert> <blob_bytes>          # one line per expert whose size differs from max_blob
```

The offset of expert `e` is `offset + sum(blob_bytes[0..e))`; a layer without size lines has every expert
`max_blob` (uniform, the Stufe 1 case). `ExpertLayout` gains `std::vector<uint64_t> expert_off` and
`expert_bytes` (per layer, empty for uniform) and `blob_offset(layer, expert)` uses them. `total` is the sum
of the per-expert sizes.

### ExpertTier
- Slot size stays `max_blob` (rounded to 256), so the pool and the peer share keep their fixed slot stride.
- Every read/copy uses `blob_offset(layer, expert)` and `blob_bytes(layer, expert)` instead of
  `expert * blob_bytes`.
- The RAM/VRAM accounting sums per-expert sizes; `one_each` uses `max_blob` for a slot.
- Uniform models take the old path (empty per-expert vectors), so there is no overhead.

### deepseek41
- `ExpertLayer` gains the per-expert sizes; `staged_stride` stays `max_blob` (the staging slot is the widest).
- The router rows are the concatenated rate groups; `deepseek41` already indexes experts 0..n-1, so no
  permutation is needed in the engine: the converter writes the groups in router order (the pack's own order),
  and the group boundaries only decide each expert's type. The L25 permutation observed by the oracle is a
  property of the published pack's router, not of the blob order; the converter keeps the pack's expert order
  and the router rows as they are.
- The converter maps group `gN` to experts `[cumulative, cumulative + size)` and emits the v8 size lines.

### Tests
- `tests/kernels/stq_pair1_parity.cpp --layout`: a synthetic v8 layout with 3.5/3.0/2.5 groups, `blob_offset`
  and `blob_bytes` round-trip, uniform v7 unchanged.
- `tests/core/expert_tier_layout.cpp` (or the existing tier test): slot sizing and offsets for mixed sizes.
- `tools/convert/test_stq_checkpoint.py`: the 2.7 bpw group sizes (100/73/211 at L25) and the 1.75 bpw
  four-group layout.

## 7. ISA isolation

- PAIR1 scalar code lives in `stq_pair_cpu.cpp` (baseline x86-64, no AVX).
- `stq_rows_avx2` lives in `stq_pair_avx2.cpp` (`-mavx2 -mfma`), reached only behind `cpu_avx2_ok()`.
- `stq_rows_avx512` lives in `stq_pair_avx512.cpp` (`-mavx512f/bw/vl/dq`), reached only behind `cpu_avx512_ok()`.
- The AVX2 / AVX-512 state-table builders are shared with the EXL3 rows through `exl3_avx2_tables.hpp` and
  `exl3_avx512_tables.hpp` (`make_tables(bytes, rate, den)` / `make_tables512(...)`), so EXL3 and PAIR1 use one
  builder; `stq_pair_avx512` is in `check_isa_isolation.py`'s `AVX512_OBJECTS`.
- No AVX-512 intrinsic in the baseline or AVX2 translation units; `tools/check_isa_isolation.py` must pass.

## 8. Test plan

1. **Smoke (seconds).** 21-rate decode oracle, Sushi ceilings, perm, cross-ISA bit equality, zero/subnormal
   blocks.
2. **Integration (tens of seconds).** Synthetic `.basalt` round-trip (write, verify, read) for Stufe 1 and
   Stufe 2; real HTTP-range headers and one expert per target pack decoded through the converter and checked
   against the Python PAIR1 oracle.
3. **CUDA.** Compile every target at `sm_120`; `run_gpu_tests.sh` runs the GPU parity and microbenchmarks when
   the serving container is paused. While it runs, only a tiny parity test is allowed if a GPU has >= 1024 MiB
   free.
4. **Gates.** `cmake` + `ninja` with `hy4flash;deepseek41;qwen4exp`, `ctest -L cpu`, `check_model_layering.py`,
   Python tests, and a full `-DBASALT_MODELS=all` build before the report.

## 9. Risks and follow-ups

- The PAIR1 rows kernel is float-accumulated (no exact int32 path). Cross-ISA equality is enforced by the same
  order; the reference tolerance is the fp16 codebook's own rounding.
- Prefill for PAIR1 uses the dequantizer (fp16 in the original basis) and the existing fp16 grouped path; the
  dequantizer must be validated at every rate.
- Stufe 2 touches every expert read; the uniform path must stay byte- and performance-identical.
- No `git push`, no PR, no HF upload; the running `basalt` container is never stopped.
