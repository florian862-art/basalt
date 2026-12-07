# Basalt Fork — Performance-Referenz (`feat/basalt-all-in-one`, Stand `r15` / 2026-12-05)

Vollständige Zusammenstellung aller gemessenen Performance-Werte des konsolidierten Feature-Branches [`feat/basalt-all-in-one`](../README.md) (Basis-Snapshot **`consolidated-2026-12-04-v2`**, Commit `b7a7fa2c`, erweitert um das DeepSeek-`r15`-Paket und die opt-in Recurrent Loop Adapters). Diese Werte dienen zugleich als Referenz-Baselines für die automatisierte Regressions-Suite unter [`../tests/regression-suite/`](../tests/regression-suite/README.md).

---

## 1. Referenz-Hardware & Baseline-Konfiguration

| Komponente | Spezifikation / Baseline-Einstellung |
|---|---|
| **CPU** | Intel Core Ultra 7 270K Plus (`24` physische Kerne = `8P + 16E`, kein SMT, `cpu_capacity 1024/768`, `36 MiB` L3, `AVX2 + AVX-VNNI + AVX-VNNI-INT8`) |
| **RAM** | `183 GiB` Dual-Channel DDR5 (`ram-reserve-mib: 8192`) |
| **GPUs** | 2× NVIDIA GeForce RTX 5070 Ti 16 GB (`Blackwell sm_120`, `300,00 W` Power-Limit, symmetrisch PCIe 5.0 x8) |
| **Software** | Linux x64, CUDA 13.1, Release-Build `-DWERROR=ON`, Treiber `595.99.02` |
| **CPU-Pool-Baseline** | **`--pool-affinity auto --pool-workers 15`** (PR `#1218` pinnt 15 Worker auf `7P + 16E` exkl. Host-P-Core `CPU 0`; schützt vor `#1236` `23`-Worker-Regression) |

---

## 2. Master-Performance-Referenzkarte (2× RTX 5070 Ti @ 300 W)

| Modell & Pack | RAM + VRAM | Betriebsart (`basalt_config.json`) | Prefill (16K–172K) | Decode Short-Ctx | Decode Long-Ctx (>100K) | Parallel-Betrieb |
|---|---:|---|---:|---:|---:|---:|
| **Qwen3.8-Flash-Next** (`NVFP4-DQ6_K`) | ~63–69 GiB | `peer` (`0,1`), `kv int8`, `spec 8`, `parallel 3` | **`2.440–2.856 t/s`** (16K) | **`133–193 t/s`** | **`138–151 t/s`** (@ 111–120K) | bis `3×` parallel (`~200–240 t/s` gesamt) |
| **Qwen3.8-Flash-Next Looped** (`merged_v31`, 2p) | ~69 GiB | `peer` (`0,1`), `kv int8`, `spec 8`, `cd=0.25` | 2-GPU 50/50 Split | **`108,5 t/s`** (LCB) | — | bis `2× 262K` |
| **Hy4-flash Compact** (`25L Q4_K / 16L Q3_K`) | `78,2 GiB` | `split` (`1,0`), `kv fp8`, `spec 8`, `parallel 2` | **`1.842 t/s`** (16K) | **`71–124 t/s`** (`305` VRAM-Slots) | — | `2×` Split-Pipeline |
| **Hy4-flash Quality** (`25L Q5_K / 16L Q4_K-Q5_K`) | `98,2 GiB` | `split` (`1,0`), `kv fp8`, `spec 8`, `parallel 2` | **`1.627–1.834 t/s`** (16K) | **`54–79 t/s`** live · `35–39 t/s` frozen | — | `2×` Split-Pipeline |
| **Hy4-flash Stock** (`NVFP4`) | `85,4 GiB` | `split` (`1,0`), `kv fp8`, `spec 8`, `parallel 2` | **`1.883 t/s`** (157K) | **`46–55 t/s`** | **`41–43 t/s`** (@ 158–177K) | `2×` Split-Pipeline |
| **DeepSeek-V4.1-Flash** (`UD-IQ2_XXS`, `r15`) | `266 GiB` Disk | `split` (`1,0`), `kv fp8`, `spec 8`, `dexp=64` | **`2.314–2.827 t/s`** (`8K`+PeerShare) | **`55–71,4 t/s`** (`drawn_drafts`) | — | bis `3× 262K` (KV-Pool) |
| **DeepSeek-V4.1-Flash Looped** (`r5a-250`, `r15`, 2p) | `266 GiB` Disk | `split` (`1,0`), `kv fp8`, `spec 8`, `dexp=64`, `cd=0.25` | **`2.704,8 t/s`** @ 99K (`3.455` Peak) | **`57,4 t/s`** (LCB) | **`48–50 t/s`** (@ 166K) | bis `2× 262K` |
| **ERNIE-5.5-Flash** (`MXFP4`) | `152,6 GiB` | `split` (`0,1`), `kv fp8`, `spec 8`, `parallel 2` | **`843–1.253 t/s`** (16K–172K) | **`47–57 t/s`** | **`40–55 t/s`** (@ 98K–172K) | **`51–54 t/s`** (2× 172K parallel) |

---

## 3. Detaillierte Baseline-Messwerte pro Modell (Live + Fixed-Placement-ABBA)

### 3.1 Qwen3.8-Flash-Next (`Qwen3.8-FN-NVFP4-DQ6_K.basalt`)
- **Live 2-GPU Peer (`0,1`, `parallel 3`, `kv int8`, `262K`, 554 Produktiv-Requests):**
  - Decode Solo (15K–120K): **`133–193 tok/s`** (`164,9 t/s` @ 69K, `151,0 t/s` @ 111K, `147,4 t/s` @ 120K).
  - Prefill 16K: **`2.436–2.446 tok/s`** (`r11`), auf `v2` (`#1227` + `#970` + `#1223`) bis **`2.856 tok/s`** (`+37 %` im 1-GPU-Bench).
- **Fixed-Placement 1-GPU Benchmark (`consolidated-2026-12-04-v2`, `--expert-cache 1200`, `--adapt-every 0 --adapt-swaps 0`, `--pool-affinity auto`, 15 Worker, 0 OS-Spikes):**
  - `tg conv`: **`41,27 ms/win`** (`24,23 pass/s`, **`64,04 tok/s`**)
  - `tg struct`: **`98,51 ms/win`** (`10,15 pass/s`, **`79,17 tok/s`**)
  - `tg prose`: **`36,98 ms/win`** (`27,04 pass/s`, **`62,04 tok/s`**)
  - `pp16384`: **`2.796,2 tok/s`** (`2.736` / `2.856 tok/s`)

### 3.2 ERNIE-5.5-Flash-Preview (`ERNIE-5.5-Flash-Preview-MXFP4.basalt`)
- **Live 2-GPU Split (`0,1`, `parallel 2`, `kv fp8`, `262K`, inkl. `#1140`, `#1142`, `#1241`, `core-reclaim`):**
  - Short-Ctx Decode (4,5K–6,5K): **`46,8–57,4 tok/s`** (`dl = 2,6–3,0`, `hit = 69,4–72,5 %`, `pcie = 10,6–11,8 %`).
  - Long-Ctx Solo (98K–171,6K): **`40,4–54,6 tok/s`** (`hit = 68,2–73,6 %`, **`+50 % bis +85 %`** schneller als vor `#1241` @ 149K `25,4–30,1 t/s`).
  - Long-Ctx Parallel (**2× 172K gleichzeitig**, 2-Stage Split-Pipeline, vor `#1250`): **`51–54 tok/s` gesamt**.
  - Prefill-Skalierung: **`1.253 tok/s`** @ 16K (`+7,55 %` / `−1,00 s` durch Split `PeerShare` `#1142`), **`1.215 tok/s`** @ 108K, **`989 tok/s`** @ 137K, **`843 tok/s`** @ 172,5K.
  - VRAM-Gewinn: **`+2,10 GiB`** Startup-VRAM durch 4K Elastic MLA-DSA KV (`#1142`) + **`~1,25 GiB`** VRAM-Rückgewinnung @ 137K–172K durch `reclaim_keep_free()` (`core-reclaim`).
- **1-GPU 128K Fixed-Placement ABBA (`#1241`, `14/512` Slots, 300 W):**
  - Window-Latenz: **`−14,84 ms/win` (`−14,4 %`)**, **`+16,8 % passes/s`**, **`+20,2 % tok/s`**.
  - `verify_ms_by_t`: **`−7,7 ms`** (`t=1`) bis **`−38,2 ms`** (`t=6`).
- **CUDA-Kernel-Microbenches (`#1241`, 1× RTX 5070 Ti @ 300 W):**
  - `dsa_indexer_topk_merge`: **17,3–30,8×** schneller (bis **`65,0 TFLOP/s`**)
  - `dsa_indexer_select` (Multi-Block Radix Top-K): **17,7–37,0×** schneller (bis **`202 GB/s`**)
  - `hca_attention_split` (TC Split-KV HCA): **1,86–3,36×** schneller (bis **`20,8 TFLOP/s`**)
- **2-GPU Peer-Mode ABBA (`#1140` Dual-Link Peer Bus):** `tg conv` **`+20,6 %`**, `tg prose` **`+19,6 %`** (kombiniert mit H2D `pump`/`fetch` bis `+35,4 %` / `+26,5 %`).

### 3.3 Hy4-flash (`NVFP4` & 3 Hybrid-Packs)
- **Hy4-flash Stock `NVFP4` (2-GPU Split `1,0`, `parallel 2`, `kv fp8`, `262K`):**
  - Decode Short-Ctx (7K–11K): **`45,7–54,7 tok/s`** (`hit = 69,3–73,7 %`); Long-Ctx (158K–177K): **`41–43 tok/s`**.
  - Prefill: **`1.837 tok/s`** @ 16K (`+9,2 %` durch Split `PeerShare` `#1141`), **`1.883 tok/s`** @ 157K (`83,7 s`); `AGENT2K` **`+14,7 %`** (`warme Card-1-Slots +80 %`).
  - 2-GPU Peer-Mode (`#1140`): `tg conv` **`+15,8 %`**, `tg prose` **`+11,2 %`**.
- **Hy4-flash Hybrid Quality `25L-Q5_K / 16L-Q4_K-Q5_K` (Daily Driver, benötigt `#1239`, `98,2 GiB` geladen, `242` VRAM-Slots, `25 s` Ladezeit):**
  - Live Split (`auto`-Placement): **`54,1 / 78,6 tok/s`**, `pp16K` **`1.627 tok/s`**.
  - Fixed-Placement Split (`v2`, `--diag-tier-ram 512 --diag-tier-vram 100 --diag-tier-frozen`, `--pool-affinity auto`, 15 Worker, warm, 0 OS-Spikes):
    - `tg conv`: **`58,73 ms/win`** (`17,03 pass/s`, **`36,09 tok/s`**, `hit = 35,3 %`)
    - `tg struct`: **`161,12 ms/win`** (`6,21 pass/s`, **`39,43 tok/s`**, `hit = 18,5 %`)
    - `tg prose`: **`44,60 ms/win`** (`22,42 pass/s`, **`35,03 tok/s`**, `hit = 43,9 %`)
    - `pp16384`: **`1.834,1 tok/s`**
- **Hy4-flash Hybrid Compact `25L-Q4_K / 16L-Q3_K` (`78,2 GiB` geladen, `305` VRAM-Slots, `80,5–85,3 %` Hitrate, `19,5 s` Ladezeit):**
  - Split Decode: **`72,4 / 123,9 / 70,9 tok/s`** (`conv / struct / prose`), `pp16K` **`1.842 tok/s`**.

### 3.4 DeepSeek-V4.1-Flash-1017 (`UD-IQ2_XXS`, `266 GiB`)
- **Live 2-GPU Split (`1,0`, `kv fp8`, `spec 8`, `dexp=64`, `r15` inkl. `drawn_drafts`, Split `PeerShare`, `19*n → 11*n` Prefill-Aliasing):**
  - Stock Decode: **`55–71,4 tok/s`** (LCB v6 gewichtet `71,4 t/s`, `acc = 77 %`, `hit = 76,0 %`); Prefill-8K-Chunks **`2.680–2.827 tok/s`** (`+37 %` vs. 4K-Split).
  - Looped (`r5a-000250`, 2 Passes, `cd=0.25`): **`57,4 tok/s`** (LCB v6, `acc = 79 %`, `hit = 78,5 %`), **`48,3–50,0 tok/s`** @ 166K Kontext; **99K Looped-Prefill `2.704,8 tok/s`** (`36,66 s`, **`+22,1 %`** vs. `r14`, Peak **`3.455 tok/s`** pro 8K-Chunk, `−1,25 GiB/GPU` Workspace).
  - 2-GPU Peer-Mode (`#1140`): `tg conv` **`+8,3 %`**, `tg prose` **`+4,3 %`** (Split `+1,2 % / +2,4 %`).
- **CUDA-Router-Microbench (`#970`, `ds41_router_parity`, 1× RTX 5070 Ti @ 300 W, bit-identisch):**
  - `T = 1`: **`5,94 µs/call`** (`1326,6 GB/s`, cold gate `12,39 µs`)
  - `T = 4`: **`9,82 µs/call`** (`809,5 GB/s`, cold gate `14,37 µs`)
  - `T = 68`: **`45,72 µs/call`** (`202,5 GB/s`)
  - `T = 256 / 512 / 1024 / 4096` (cold gate): **`155,4 / 244,3 / 435,8 / 1957,6 µs/call`**

### 3.5 Recurrent Loop Adapters — 80/80 LiveCodeBench-v6-Vergleich (`r15`, 2026-12-05)
Stratifiziertes 20-Aufgaben-Set (4 Ultra-Hard, 6 Hard, 6 Medium, 4 Easy), `max_tokens = 49.152`, `reasoning_effort = high`, unseeded (`drawn_drafts` aktiv), `pool-workers = 15`:

| Arm (`r15`) | Effektiv gelöst† | Hard + UH† | 48K Cap-Hits | Ø Tokens | Decode (gew.) | Gesamt-Wall |
|---|---:|---:|---:|---:|---:|---:|
| **`dsv41_looped`** (`r5a-250`, 2p, `ω=0.25`, `dexp=64`) | **`20/20` (100 %)** | **`10/10`** | **0** | **`11.098`** | `57,4 t/s` | **`65,4 min`** *(−11 % vs. DS Stock)* |
| **`dsv41_stock`** (`spec=8`, `dexp=64`) | `19/20` (95 %) | `9/10` | **0** | `15.621` | `71,4 t/s` | `73,7 min` |
| **`qwen38_looped`** (`merged_v31`, 2p, `ω=0.25`, MTP) | `17/20` (85 %) | `7/10` | 3 | `18.802` | `108,5 t/s` | `58,3 min`\* *(roh `74,4 min`)* |
| **`qwen38_stock`** (`spec=8`, MTP) | `15/20` (75 %) | `5/10` | 5 | `22.549` | `151,5 t/s` | `49,9 min` |

*† Bereinigt um `abc392_f` (2 fehlerhafte LCB-v6-Datensatz-Testfälle verletzen `1 <= P_i <= i`; alle 4 Arme bestehen `40/40` gültige Testfälle). \* Bereinigt um zwei Attempt-1-Retries vor Anhebung von `max-context` auf `262144`.*

---

## 4. Arrow Lake (`8P+16E`) CPU-Pool-Studien (`#1218` & `#1236`)

### 4.1 `--pool-affinity auto` (`15` Worker, 7P+16E ohne P0) vs. `--pool-affinity e-cores` (`16` Worker, nur E-Cores — PR `#1218`)
Gleiche Binary (`consolidated-2026-12-04-v2`), Fixed Placement, saubere 0-Spike-Läufe (`draft.log` verifiziert):

| Modell & Setup | Workload | `auto` (15 Worker, 7P+16E ohne P0) | `e-cores` (16 Worker, nur E-Cores) | `e-cores` vs. `auto` |
|---|---|---:|---:|---:|
| **Qwen3.8-FN-NVFP4-DQ6_K** *(1× 5070 Ti, `--expert-cache 1200`)* | `tg conv` | **41,27 ms/win (64,04 t/s)** | 41,89 ms/win (63,08 t/s) | −1,5 % |
| | `tg struct` | **98,51 ms/win (79,17 t/s)** | 104,65 ms/win (74,53 t/s) | −5,9 % |
| | `tg prose` | **36,98 ms/win (62,04 t/s)** | 38,01 ms/win (60,36 t/s) | −2,7 % |
| | `pp16384` | **2.796 t/s** | 2.804 t/s | +0,3 % *(Patt)* |
| **Hy4-flash Hybrid `25L-Q5_K/16L-Q4_K-Q5_K`** *(2× 5070 Ti Split, warm)* | `tg conv` | **58,73 ms/win (36,09 t/s)** | 63,17 ms/win (33,43 t/s) | −7,4 % |
| | `tg struct` | **161,12 ms/win (39,43 t/s)** | 167,20 ms/win (38,38 t/s) | −2,7 % |
| | `tg prose` | **44,60 ms/win (35,03 t/s)** | 44,92 ms/win (34,81 t/s) | −0,6 % |
| | `pp16384` | **1.834 t/s** | 1.833 t/s | 0,0 % *(Patt)* |

### 4.2 Worker-Count-Sweep: `15` (`auto`) vs. `19` / `20` / `23` (`all` — Warnung zu Upstream-PR `#1236`)
Saubere Idle-CPU-ABBA-Messungen auf dem Core Ultra 7 270K Plus (`8P+16E`, 36 MiB L3):

| Modell & Modus | `15` Worker (`auto`, Baseline) | `19` Worker | `23` Worker (`all` / `#1236`) | Ursache |
|---|---|---|---|---|
| **Qwen3.8-FN-NVFP4-DQ6_K** *(1-GPU)* | **Baseline (100 %)** | — | **`−3,4 %` bis `−4,9 %`** | E-Core-Straggler & 36-MiB-L3-Thrashing |
| **Hy4-flash Split** *(2-GPU)* | **Baseline (`48,9 / 50,0 t/s`)** | **`−4,0 %` bis `−6,3 %`** | **`−11 %` bis `−26 %`** | Massives L3-Thrashing + Straggler über 2×23 Worker |

**Verbindliche Baseline-Regel für `basalt_config.json`:** `"pool-affinity": "auto"` und `"pool-workers": 15` fest pinnen (`--pool-affinity e-cores` bleibt als Desktop-/Thermik-Opt-in nutzbar, falls alle 8 P-Cores frei bleiben sollen).

---

## 5. CPU-Microbenches & Kernel-Gewinne

- **AVX2 Multi-Token K-Quant CPU-Kernel (`kq_avx2_test`, bit-exakt `memcmp == 0`, ersetzt nach Post-Qwen4 durch Upstream `#955`):**
  - `Q6_K`: **1,05×–1,81×** · `Q5_K`: **1,36×–1,71×** · `Q4_K`: **1,17×–1,24×** (L2-Microbench).
- **Vision AVX2 GEMM (`#1116`):** `vision_gemm_cpu_test: PASS`, eliminiert Register-Spills via Cache-Blocking.
- **Automatische Überwachung:** Alle oben genannten Durchsatz-, Latenz-, Parity- und Pinning-Werte sind als `PASS` / `WARN` / `FAIL`-Schwellwerte hinterlegt in [`../tests/regression-suite/baselines_270k_2x5070ti.json`](../tests/regression-suite/baselines_270k_2x5070ti.json) und werden nach jedem Rebase über [`../tests/regression-suite/run_regression.py`](../tests/regression-suite/run_regression.py) geprüft (`--tier fast`, `gpu-parity`, `live-smoke`, `bench`, `live-full`).
