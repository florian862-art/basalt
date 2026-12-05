# Basalt Feature-Branch Regressions- & Benchmark-Suite

Portierbare 5-stufige Regressions- und Benchmark-Suite für [`feat/basalt-all-in-one`](../README.md), kalibriert auf **Intel Core Ultra 7 270K Plus (`8P+16E`) + 2× NVIDIA GeForce RTX 5070 Ti 16 GB (`sm_120`, 300 W) + 183 GiB DDR5**.

Sie prüft nach jedem Upstream-Merge/Rebase sowohl **harte Funktions-Invarianten** (Multi-Slot, Split/Peer, KV-Prefix-Reuse, MiB-Reserven, Linux-Kernel-CPU-Pinning) als auch **Prefill-/Decode-Durchsatz** gegen feste Referenzwerte in [`baselines_270k_2x5070ti.json`](baselines_270k_2x5070ti.json).

## Abgedeckte Schutz-Checks

| Bereich | Konkrete Prüfung | Schützt vor Regression aus |
|---|---|---|
| **Parallel Sessions** | `batch_slots >= N` + echte parallele HTTP-Requests: Qwen3.8 (`3×`), Hy4 Split (`2×`), ERNIE-5.5 Split (`2×`), DeepSeek KV-Pool (`3×`) | **#1250** (ERNIE Single-Slot-Kürzung), #1057, #1060, #1223 |
| **Split & Peer Mode** | 2-GPU Peer (`Qwen3.8`, `Hy4 Peer`) & 2-GPU Split (`Hy4 Q5_K`, `ERNIE-5.5`, `DeepSeek-V4.1`), 0 Crashes / 0 `invalid resource handle` | **#1140**, **#1141**, **#1142**, **#1225** |
| **KV-Cache & Prefix-Reuse** | `kv=int8`/`fp8`, Elastic-KV, KV-Pool (`max-running 3`), 2-Turn-Reuse (`cached_tokens >= 1000`), `reclaim_keep_free()` | **#1141**, **#1142**, **#1223**, `core-reclaim` |
| **MiB & MiB-Reserven** | `vram-reserve-mib`, `peer-reserve-mib`, `ram-reserve-mib`, `conversation-cache-mib`, `vram_free_mib`, `spill == null` | **#1185**, **#1227**, **#1238**, `core-reclaim` |
| **CPU-Bindings & Worker** | `auto_plan_test` (`8P+16E -> 15`), `pool_workers == 15` **+ Linux-Kernel `/proc/<pid>/task/*/status` (`Cpus_allowed_list`)** (`>=15` Threads exkl. Host-CPU 0 bei `auto`; `>=16` reine E-Core-Threads bei `e-cores`) | **#1218**, **#1236** (15→23 Regression) |
| **Quants, Long-Ctx & Prefill** | `Q5_K` (`X(13)`) GPU-Parity, ERNIE 32K/115K+ Decode, DeepSeek 16K Prefill, CUDA Router `T=1`/`T=4096` µs-Gates, `draft.log` 0-Spike-Prüfung | **#1239**, **#1241**, **#1190**, **#970**, **#1116** |

## Die 5 Stufen (Schnelldurchlauf vs. längerer Benchmark-Mode)

```bash
# 1) ~20s LIVE-SAFE (stoppt keinen laufenden Server):
#    Repo-Guards, 16 Source-Canaries (inkl. #1332/#1333, r15 DeepSeek & Loop-Adapter), CPU-Tests, 6-Modell-Config-Guard
python3 fork/tests/regression-suite/run_regression.py --tier fast --build-dir <build> --bin-dir <bin>

# 2) ~60s CUDA-Parity & Microbenches (#970, r15 drawn_drafts, #1241, #1141, #1239, #1227):
python3 fork/tests/regression-suite/run_regression.py --tier gpu-parity --build-dir <build>

# 3) ~10-12 Min. SCHNELLDURCHLAUF (End-to-End über serve.server, alle 4 Modelle):
#    Split/Peer, Parallel-Sessions (3x/2x), KV-Prefix-Reuse, MiB-Reserven,
#    Linux /proc CPU-Pinning + Prefill/Solo/Parallel-Stichprobe gegen Referenzwerte
python3 fork/tests/regression-suite/run_regression.py --tier live-smoke --build-dir <build> --bin-dir <bin>

# 4) ~20-25 Min. LÄNGERER BENCHMARK-MODE (reproduzierbare basalt-bench Fixtures):
#    gpu-parity + basalt-bench (conv/struct/prose + pp16384, --seed 42)
#    gegen ms/win & tok/s Baselines + automatische draft.log OS-Spike-Kontrolle
python3 fork/tests/regression-suite/run_regression.py --tier bench --build-dir <build> --bin-dir <bin>

# 5) ~35 Min. FULL RELEASE GATE (alles zusammen inkl. ERNIE 115K+, Hy4 Peer, e-cores Pinning):
python3 fork/tests/regression-suite/run_regression.py --tier live-full --build-dir <build> --bin-dir <bin>
```

### Gezielte Filter & fertiges Docker-Image
```bash
# Nur bestimmte Modelle nach gezieltem Rebase prüfen:
python3 fork/tests/regression-suite/run_regression.py --tier live-smoke --only ernie55,hy4

# Gegen ein fertiges Docker-Image (z. B. neues Release-Image) laufen lassen:
python3 fork/tests/regression-suite/run_regression.py --tier bench --target-image basalt-test:main-split-r15
```

## Auswertung & Reports
- **`PASS`:** Alle Invarianten erfüllt und Durchsatz/Latenz innerhalb `warn_min`/`warn_max`.
- **`WARN`:** Funktional OK, Messwert leicht unter `warn_min` (oder `>5` OS-Spikes im `draft.log` beim Benchmark-Lauf).
- **`FAIL`:** Harte Funktions-Regression (z. B. ERNIE auf 1 Slot beschnitten, CPU-Pinning verloren, `pool_workers != 15`, OOM/Crash, fehlender Prefix-Reuse) oder Performance unter `fail_min`/`fail_max` → Exit-Code `1`.
- Reports werden automatisch in `fork/tests/regression-suite/reports/` (gitignored) als JSON + Markdown abgelegt.
