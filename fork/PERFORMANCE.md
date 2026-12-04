# Basalt Fork — Performance-Referenz & Messwerte (`consolidated-2026-12-04-v2`)

> **Referenz-Hardware:** Intel Core Ultra 7 270K Plus (`8P+16E`, `cpu_capacity 1024/768`, 36 MiB L3, AVX2/AVX-VNNI), 2× NVIDIA GeForce RTX 5070 Ti 16 GB (`sm_120`, 300,00 W Power-Limit, symmetrisch PCIe 5.0 x8), 183 GiB DDR5, Linux x64, CUDA 13.1.

---

## 1. Performance-Referenzkarte (2× RTX 5070 Ti @ 300 W)

| Modell (Format) | Speicher (RAM+VRAM) | Modus | Prefill (16K–172K) | Decode Short-Ctx | Decode Long-Ctx (>100K) |
|---|---:|---|---:|---:|---:|
| **Qwen3.8-Flash-Next** (`NVFP4-DQ6_K`) | ~63–69 GiB | Peer (`0,1`, `batch 3`, `kv int8`) | **`2.440–2.856 t/s`** (16K) | **`133–193 t/s`** | **`138–151 t/s`** (@ 111–120K) |
| **Hy4-flash Compact** (`25L Q4_K / 16L Q3_K`) | `78,2 GiB` | Split (`1,0`, `batch 2`, `kv fp8`) | **`1.842 t/s`** (16K) | **`71–124 t/s`** | — |
| **Hy4-flash Quality** (`25L Q5_K / 16L Q4_K-Q5_K`) | `98,2 GiB` | Split (`1,0`, `batch 2`, `kv fp8`) | **`1.627–1.834 t/s`** (16K) | **`54–79 t/s`** (live) · **`35–39 t/s`** (`frozen 100/512`) | — |
| **Hy4-flash Stock** (`NVFP4`) | `85,4 GiB` | Split (`1,0`, `batch 2`, `kv fp8`) | **`1.883 t/s`** (157K) | **`46–55 t/s`** | **`41–43 t/s`** (@ 158–177K) |
| **DeepSeek-V4.1-Flash** (`UD-IQ2_XXS`) | `266 GiB` Disk | Split (`1,0`, `max-running 3`, `kv fp8`) | **`1.990–2.442 t/s`** (24K–103K) | **`50–57 t/s`** | — |
| **ERNIE-5.5-Flash** (`MXFP4`) | `152,6 GiB` | Split (`0,1`, `batch 2`, `kv fp8`) | **`843–1.253 t/s`** (16K–172K) | **`47–57 t/s`** | **`40–55 t/s`** (98K–172K solo) · **`51–54 t/s`** (2× 172K parallel) |

---

## 2. Arrow Lake (`8P+16E`) CPU-Pool-Studie: `auto (15)` vs. `e-cores (16)` (`#1218`) vs. `all (23)` (`#1236`)

### 2a. `--pool-affinity auto` (`15` Worker, 7P+16E exkl. Host-P0) vs. `--pool-affinity e-cores` (`16` Worker, nur E-Cores)
Gleiche Binary (`consolidated-2026-12-04-v2`), Fixed Placement (`--adapt-every 0 --adapt-swaps 0` / `--diag-tier-frozen`), saubere 0-Spike-Läufe (`draft.log` verifiziert):

| Modell & Setup | Workload | `auto` (15 Worker, 7P+16E ohne P0) | `e-cores` (16 Worker, nur E-Cores) | `e-cores` vs. `auto` |
|---|---|---:|---:|---:|
| **Qwen3.8-FN-NVFP4-DQ6_K** *(1× 5070 Ti, `--expert-cache 1200`)* | `tg conv` | **41,27 ms/win (64,04 t/s)** | 41,89 ms/win (63,08 t/s) | −1,5 % |
| | `tg struct` | **98,51 ms/win (79,17 t/s)** | 104,65 ms/win (74,53 t/s) | −5,9 % |
| | `tg prose` | **36,98 ms/win (62,04 t/s)** | 38,01 ms/win (60,36 t/s) | −2,7 % |
| | `pp16384` | **2.796 t/s** (`+37 %` vs. `r11`) | 2.804 t/s | +0,3 % *(Patt)* |
| **Hy4-flash Hybrid `25L-Q5_K/16L-Q4_K-Q5_K`** *(2× 5070 Ti Split, warm)* | `tg conv` | **58,73 ms/win (36,09 t/s)** | 63,17 ms/win (33,43 t/s) | −7,4 % |
| | `tg struct` | **161,12 ms/win (39,43 t/s)** | 167,20 ms/win (38,38 t/s) | −2,7 % |
| | `tg prose` | **44,60 ms/win (35,03 t/s)** | 44,92 ms/win (34,81 t/s) | −0,6 % |
| | `pp16384` | **1.834 t/s** | 1.833 t/s | 0,0 % *(Patt)* |

**Fazit zu `#1218`:** Auf AVX2-rechenintensiveren Quants (`DQ6_K` / `Q5_K`) bleibt `auto (15)` durch die 7 P-Cores `+0,6 %` bis `+7,4 %` schneller als reine E-Cores, während `#1218` zusätzlich den Host-P-Core (`CPU 0`) sauber freihält. `--pool-affinity e-cores` ist ein sehr gutes **Thermik-/Desktop-Opt-in** (alle 8 P-Cores bleiben komplett frei für ~1–7 % Decode-Aufpreis).

### 2b. `15` Worker (`auto`) vs. `23` Worker (`all` — Warnung zu Upstream-PR `#1236`)
Sauberer Idle-CPU-ABBA auf dem Core Ultra 7 270K Plus (`8P+16E`):
- **Qwen3.8-FN-NVFP4-DQ6_K (1-GPU):** `23` Worker verlieren **`−3,4 %` bis `−4,9 %`** gegenüber `15` (`conv`, `struct`, `prose`).
- **Hy4-flash Split (2-GPU):** `23` Worker verlieren **`−11 %` bis `−26 %`** gegenüber `15` durch 36-MiB-L3-Thrashing & E-Core-Straggler.

**Konfig-Empfehlung:** Im `engine`-Block der `basalt_config.json` dauerhaft `"pool-affinity": "auto"` und `"pool-workers": 15` setzen.

---

## 3. Verifizierte Einzel-Gewinne der integrierten PRs

| PR | Maßnahme | Gemessener Gewinn (2× RTX 5070 Ti @ 300 W) |
|---|---|---|
| **`#1241`** | ERNIE-5.5 Long-Ctx Decode (TC-Indexer, Multi-Block Radix Top-K, TC Split-KV HCA) | Microbench: Indexer **17,3–30,8×** (`65,0 TFLOP/s`), Radix **17,7–37,0×** (`202 GB/s`), HCA **1,86–3,36×** (`20,8 TFLOP/s`). 1-GPU 128K ABBA: **`−14,4 % ms/win`**, **`+20,2 % tok/s`** (`verify_ms_by_t` `−7,7` bis `−38,2 ms`). 2-GPU Split @ 150K–172K: **`40,4–54,6 t/s`** (`+50–85 %` vs. vorher) |
| **`#1140`** | Dual-Link Peer Bus (`kPeerFetchSlots=8`), H2D `pump`/`fetch`-Entkopplung, copies-only `reclaim()` | ERNIE Peer **`+20,6 % / +19,6 %`**, Hy4 Peer **`+15,8 % / +11,2 %`**, DeepSeek Peer **`+8,3 % / +4,3 %`** |
| **`#1141`** | Hy4 Split `PeerShare`, Wave 1+2, 4K Elastic KV | `pp16384` **`+9,2 %`**, `AGENT2K` **`+14,7 %`**, warme Card-1-Slots **`+80 %`** |
| **`#1142`** | ERNIE-5.5 Elastic MLA-DSA KV (4K) + Split `PeerShare` | **`+2,10 GiB`** Startup-VRAM (`@ 262K fp8 --batch 2`), `pp16384` **`+7,6 %`** (`−1,04 s`), `tg conv` **`+11,3 %`** |
| **`core-reclaim`** | `reclaim_keep_free()` ohne Doppelzählung | **`~1,25 GiB`** VRAM zurück @ 137K–172K ERNIE |
| **`#970`** | CUDA Router Prompt-Token Register-Caching (`xreg`) | `ds41_router_parity` bit-exakt (`T=1: 5,94 µs / 1326,6 GB/s`, `T=4096: 1957,6 µs`); Qwen3.8 `pp16384` bis **`2.856 t/s`** |
| **`#1190`** *(merged)* | DeepSeek-V4.1 8K Solo-Grid + Cross-Chunk Engram-Prefetch | Prefill **`1.990–2.442 t/s`** (statt `1.393 t/s` Regression: **`+38–52 %`**) |

---

## 4. Reproduzierbare Regressionsprüfung

Alle oben genannten Zahlen sind als automatische Gates (`PASS` / `WARN` / `FAIL`) hinterlegt in [`regression-suite/baselines_270k_2x5070ti.json`](regression-suite/baselines_270k_2x5070ti.json) und werden über [`regression-suite/run_regression.py`](regression-suite/run_regression.py) geprüft (`--tier fast`, `gpu-parity`, `live-smoke`, `bench`, `live-full`).
