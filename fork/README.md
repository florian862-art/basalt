# Basalt All-in-One Feature Branch (`feat/basalt-all-in-one`)

Dieser konsolidierte Branch auf [`florian862-art/basalt`](https://github.com/florian862-art/basalt/tree/feat/basalt-all-in-one) bündelt alle offenen Multi-GPU-, Long-Context-, Quant-, Prefill- und Hybrid-CPU-Verbesserungen auf einer stabilen, verifizierten Basis **vor** dem großen Upstream-Qwen4-Umbau (und **vor** der ERNIE-Single-Slot-Kürzung `#1250`).

Alle fork-spezifischen Dokumente und die Regressions-Suite liegen bewusst isoliert in diesem Top-Level-Ordner `fork/`, damit:
- künftige Upstream-Merges/Rebases gegen `jesdga95/basalt` **garantiert 0 Merge-Konflikte** in `fork/` erzeugen,
- sämtliche Upstream-PR-Branches 100 % sauber bleiben,
- alle 4 Upstream-Repo-Guards (`tools/check_*.sh`) unverändert grün laufen.

---

## Snapshot-Tags & Schnellstart

| Tag / Ref | Commit | Inhalt | Zweck |
|---|---|---|---|
| **[`consolidated-2026-12-04-v2`](https://github.com/florian862-art/basalt/tree/consolidated-2026-12-04-v2)** | `b7a7fa2c` | `v1` + 4 verifizierte Community-PRs (`#1218`, `#970`, `#1116`, `#1238`) | **Empfohlener Daily-Driver-Snapshot** |
| **[`consolidated-2026-12-04`](https://github.com/florian862-art/basalt/tree/consolidated-2026-12-04)** | `7a812e17` | Stabile Basis `8d8bb789` + alle 7 eigenen PRs + `core-reclaim` + AVX2 K-Quants | Unveränderlicher `v1`-Rollback-Anker |
| **`feat/basalt-all-in-one`** | `HEAD` | `consolidated-2026-12-04-v2` + `fork/`-Doku & Regressions-Suite | Aktiver Konsolidierungs-Branch |

```bash
# Direkt-Checkout auf einer Workstation:
git clone -b feat/basalt-all-in-one https://github.com/florian862-art/basalt.git basalt-all-in-one
cd basalt-all-in-one

# Release-Build (-DWERROR=ON, z. B. Blackwell sm_120):
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DWERROR=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build

# Schneller Live-Safe-Check (~20s):
python3 fork/regression-suite/run_regression.py --tier fast --build-dir build --bin-dir build
```

---

## Enthaltene Features & PR-Zusammensetzung

Basis: `jesdga95/basalt` `main @ 8d8bb789` (enthält bereits gemergte **#1190** DeepSeek-V4.1 8K Solo-Grid & Engram-Prefetch, **#1185** Hy4 VRAM-Reserve, **#1223** Qwen3.8 Continuous Batching).

### Eigene offene Upstream-PRs & Follow-ups (alle `MERGEABLE` auf Upstream)

| # | Upstream-PR | Branch | Scope & Nutzen |
|---:|---|---|---|
| 1 | **[#1140](https://github.com/jesdga95/basalt/pull/1140)** | `pr/1-core-peer-bus` | Link-gewichteter Dual-Link Peer-Bus (`kPeerFetchSlots=8`), H2D `pump`/`fetch`-Entkopplung, copies-only `reclaim()` (`+15–35 %` Peer-Decode) |
| 2 | **[#1141](https://github.com/jesdga95/basalt/pull/1141)** | `pr/2-hy4flash-perf` | Hy4-flash Split `PeerShare` (Idle-Card-Borrowing im Prefill, 0 MiB Decode-Overhead), Wave 1+2 Decode/Prefill, 4K Elastic KV, 4-Mat-`q8x`-Parity |
| 3 | **[#1142](https://github.com/jesdga95/basalt/pull/1142)** | `pr/3-ernie55-elastic-peershare` | ERNIE-5.5 Elastic MLA-DSA KV (4K-Schritte, `+2,1 GiB` Startup-VRAM) + Split `PeerShare` (`+7–11 %`) |
| 4 | **[#1225](https://github.com/jesdga95/basalt/pull/1225)** | `fix/hy4flash-split-file-copy` | Fix Split-Crash `invalid resource handle`, `tier_->settle()` in `open_prompt()`, Card-1-Layer-Index `tl + tier_lo_c_`, `sc->device` |
| 5 | **[#1227](https://github.com/jesdga95/basalt/pull/1227)** | `fix/qwen4exp-fp4-fused-chunk-wddm` | Fix `#1155`: `fp4_fused`-Scratch (`−410 MiB`), `chunk_plan`-Tail-Bug, WDDM Cross-Stream-Flushes |
| 6 | **[#1239](https://github.com/jesdga95/basalt/pull/1239)** | `pr/q5k-d-fmts` | `Q5_K` (`X(13)`) in `D_FMTS` + komplette Hy4-flash Hybrid-Pack-Doku (`25L Q5_K/16L Q4_K-Q5_K`, `25L Q4_K/16L Q3_K`) |
| 7 | **[#1241](https://github.com/jesdga95/basalt/pull/1241)** | `pr/ernie55-long-ctx-decode` | ERNIE-5.5 Long-Context Decode: TC-Indexer (`17–31×`), Multi-Block Radix Top-K (`18–37×`), TC Split-KV HCA (`1,9–3,4×`), `128 MiB` Lend-Segment (`+17–20 %` 1-GPU 128K, `+50–85 %` im Split @ 150K) |
| 8 | **[#1332](https://github.com/jesdga95/basalt/pull/1332)** | `fix/serve-slot0-zombie-checkpoints` | Slot-0-Solo-Checkpoints beim Parken/Trimmen sauber migrieren & leeren (`merge_prefix_checkpoints`) + `kv_valid_`-Guard in `deepseek41::Session::running_restored()` |
| 9 | **[#1333](https://github.com/jesdga95/basalt/pull/1333)** | `fix/qwen4exp-grouped-kv-prompt-split` | 2D-strided `StagedCopy::copy_2d()` + Pitch-Propagation für Elastic Grouped KV (`QsaKvGroup`, `page_mul > 1`) im `qwen4exp` Prompt-Split (26/26 2-GPU-Tests PASS) |
| 10 | *Follow-up nach `#1140`* | `pr/core-reclaim-elastic-kv` | Rein `core/`: `reclaim_keep_free()` ohne Doppelzählung bei copies-only Tiers (`~1,25 GiB` VRAM zurück @ 137K–172K ERNIE) |
| 11 | *ersetzt durch `#955`* | Cherry-Pick `3ddd68ec` | Bit-exakte AVX2 Multi-Token `Q4_K`/`Q5_K`/`Q6_K` CPU-Kernel *(beim Post-Qwen4-Rebase droppen — Community-PR `#955` ist seit 04.12. in Upstream `main`)* |
| 12 | *Feature-Branch (PR optional)* | `feat/basalt-all-in-one` / `feat/loop-adapters` | DeepSeek-V4.1 DSpark **lossless `drawn_drafts`** (Leviathan/Chen Rejection Sampling): CUDA-Graph-fähiger 2-Stage-Split-Sampler (`dspark_sample_row`, `+0,19 ms/Block`), Solo + Multi-Slot-Batch & 2-GPU-Split, `top_k <= 64` Narrow-Path-Guard, `ds41_dspark_parity` PASS (`16k`-Draw verlustfrei, `5/5` @ `V=129280`); `+6–14 pp` Draft-Akzeptanz / `+3–9,4 %` `tok/s` bei `T >= 0.7` *(aktiv bei unseeded Requests mit `top-k <= 64`)* |
| 13 | *Feature-Branch (PR optional)* | `feat/basalt-all-in-one` / `feat/loop-adapters` | DeepSeek-V4.1 **Split-Mode `PeerShare` + Windowed Short-Prompt**: temporäres Idle-Card-Borrowing im `--gpu-mode split`-Prefill (0 MiB Decode-VRAM-Overhead, fused `act_quant`, CPU-Skip ab `T >= 512`, `+12–18 %` Prefill auf Stock & Looped) + 8er-Decode-Fenster für kurze Prompts/Tails `< 48` Tokens ohne VRAM-Tier-Lend (`lends=0`) |
| 14 | *Feature-Branch (PR optional)* | `feat/basalt-all-in-one` / `feat/loop-adapters` | DeepSeek-V4.1 **Prefill-Workspace-Aliasing (`19*n → 11*n`)**: strikt disjunkte Single-Stream-Scratch-Buffer (`kv_dev`/`x2`/`attn`/`moe`, `cur`/`sh`, `normed`/`sum`) sparen **`−1,25 GiB/GPU` bei `8192`-Token-Chunks**; stellt volle `8K`-Chunks + bidirektionales `PeerShare` auf 16-GB-Karten auch neben `--draft-experts 64` wieder her (`+22,1 %` @ 99K Looped-Prefill: `2.215,7 → 2.704,8 tok/s`, `3.455 tok/s` Peak, `64/64` exakt bei gleicher Chunk-Größe) |
| 15 | *Feature-Branch (PR optional)* | `feat/basalt-all-in-one` / `feat/loop-adapters` | Opt-in **`--split-peer-fetch N`** (`core/` + `deepseek41`, Default **`0` = aus**, `1..8`): nicht-verdrängende Scratch-Slots auf der Idle-Partner-GPU im `--gpu-mode split`-Solo-Decode, um den zweiten PCIe-Link für Experten-Misses mitzunutzen (auto-deaktiviert in der 2-Stage-Split-Pipeline; Aktivierungsleitfaden siehe unten) |

### 4 geprüfte Community-PRs (neu seit `v2`)

| # | Upstream-PR | Inhalt & Nutzen |
|---:|---|---|
| 16 | **[#1218](https://github.com/jesdga95/basalt/pull/1218)** | `ExpertPool` Core-Mask-Pinning (hält Host-P-Core `CPU 0` frei) + Opt-in `--pool-affinity e-cores` |
| 17 | **[#970](https://github.com/jesdga95/basalt/pull/970)** | CUDA Router Prompt-Token Register-Caching (`xreg`-Pfad, bit-exakt, `ds41_router_parity` OK) |
| 18 | **[#1116](https://github.com/jesdga95/basalt/pull/1116)** | Vision AVX2 GEMM ohne Register-Spills + Cache-Blocking (`vision_gemm_cpu_test` PASS) |
| 19 | **[#1238](https://github.com/jesdga95/basalt/pull/1238)** | Pinned-RAM-Budget ohne CMA-Fehlzählung + Schutz vor Huge-Page-Compaction-Stalls |

---

## Wichtige Rebase- & Konfigurations-Hinweise

### 1. Upstream-PR `#1250` (`94cd2f7c`, ERNIE-5.5 Single-Slot-Kürzung)
Upstream hat mit `#1250` (*„Run ERNIE and GLM on one slot“*) den Multi-Slot-/2-Stage-Split-Pipeline-Support für ERNIE-5.5 entfernt (`--batch 2` / `51–54 tok/s` bei 2× 172K parallel). `feat/basalt-all-in-one` liegt bewusst **vor** `#1250`.

Beim späteren Rebase auf Post-Qwen4-`main` (sofern `batch_round.cpp` die `split_pipeline_capable()`-Hooks behält) lässt sich der Multi-Slot-Support gezielt über nur 2 Dateien wiederherstellen:
```bash
git revert --no-commit 94cd2f7c -- src/models/ernie55/adapter.cpp src/models/ernie55/session.cpp
# Bei #1142 Elastic KV zusätzlich `last_pos_ + kMaxDecodeWindow <= backed_` in split_pipeline_capable() prüfen.
```

### 2. Upstream-PR `#1236` (Arrow Lake `Auto` `15` → `23` Worker)
Saubere Idle-CPU-ABBA-Messungen auf dem Core Ultra 7 270K Plus (`8P+16E`) zeigen, dass `23` Worker gegenüber `15` spürbar bremsen (`−3,4 % bis −4,9 %` auf Qwen3.8, `−11 % bis −26 %` auf Hy4 Split). Empfohlenes Pinning im `engine`-Block der `basalt_config.json`:
```json
"engine": {
  "pool-affinity": "auto",
  "pool-workers": 15
}
```

### 3. Opt-in `--split-peer-fetch N` (Split-Mode Decode Peer-Fetch, Default `0` = aus)
Im `--gpu-mode split` rechnet im Solo-Decode immer nur eine der beiden GPUs gleichzeitig, während die andere Karte und ihr PCIe-Link brachliegen. Mit `--split-peer-fetch N` (`N = 1..8`) öffnet jede Split-Karte `N` nicht-verdrängende Scratch-Slots auf der Partner-GPU: Die heißesten Misses landen weiterhin mit 1 Kopie direkt im Haupt-VRAM, während überschüssige Misses über den zweiten PCIe-Link auf der Partner-GPU berechnet werden (ohne doppelte Hintergrund-Kopien). Während einer 2-Stage-Split-Pipeline (Multi-Slot) deaktiviert sich der Helper automatisch.

- **Standardwert:** `0` (**aus** — `0 MiB` VRAM-Reserve, `0` Overhead, unverändertes Verhalten ohne Flag).
- **Aktivierung per CLI:**
  ```bash
  basalt --model ... --gpu 1,0 --gpu-mode split --split-peer-fetch 2
  ```
- **Aktivierung in `basalt_config.json`** *(direkt im jeweiligen DeepSeek-Modelleintrag, nicht im globalen `"engine"`-Block)*:
  ```json
  {
    "model": "/models/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS.basalt",
    "split-peer-fetch": 2
  }
  ```
- **Wann einschalten (`2` als Startwert, ggf. `4` bei sehr schmalem Link):**
  - **Multi-Channel-Server-/Workstation-RAM (4-, 8- oder 12-Kanal, z. B. AMD EPYC / Threadripper / Intel Xeon):** Host-RAM-Bandbreite (`>= 150–400 GB/s`) ist im Solo-Decode nicht durch CPU-Worker + 1 GPU ausgelastet — der zweite PCIe-Link holt echte Zusatzbandbreite.
  - **Schmale PCIe-Links (PCIe 3.0 x8/x16, PCIe 4.0 x4/x8, Riser/OcuLink):** Ein einzelner GPU-Link (~8–16 GB/s) bremst Experten-Misses stark aus; ein zweiter paralleler Link entlastet den Bus direkt.
  - **Wenig CPU-Worker (`--pool-workers` klein / schwache Host-CPU):** Wenn der PCIe-Bus den Hauptteil der Misses trägt und noch freie RAM-Bandbreite übrig ist.
  - *Slot-Wahl:* `--split-peer-fetch 2` reserviert nur ~30–40 MiB/GPU (praktisch kein Verlust an permanenten VRAM-Experten-Slots); `4` nur bei starkem PCIe-Engpass und genügend freiem VRAM.
- **Wann NICHT einschalten (`0` = Default belassen):**
  - **Dual-Channel-Desktop-DDR5 + PCIe 5.0 x8/x16** (z. B. Intel Arrow Lake / AMD AM5 + 2× RTX 5070 Ti): 15 CPU-Worker (~70–80 GB/s) + 1× PCIe 5.0 x8 (~30 GB/s) sättigen Dual-Channel-DDR5 im Solo-Decode bereits vollständig — in unseren A/B-Messungen konvergierte `bus_share_` auf exakt dieselben `40 %` (`0 %` Netto-Gewinn auf Stock & Looped).
  - **Extrem knapper VRAM** (jeder einzelne permanente Experten-Slot zählt) oder reiner **Multi-Slot-/2-Stage-Pipeline-Betrieb** (beide GPUs arbeiten ohnehin parallel, der Helper schaltet sich dort automatisch ab).

### 4. Weiterführende Dateien
- **[`PERFORMANCE.md`](PERFORMANCE.md):** Komplette Performance-Referenzkarte, Arrow-Lake-ABBA-Studien (`#1218` & `#1236`), Long-Context- und Hybrid-Pack-Messwerte.
- **[`MODELS-AND-EVALS.md`](MODELS-AND-EVALS.md):** Übersicht aller veröffentlichten Hugging-Face-Modellkarten (`florian862-art`), KLD-/Layer-Sensitivity-Evaluierungen und Quant-Vergleiche.
- **[`LOOP-HALLUCINATION-ANALYSIS.md`](LOOP-HALLUCINATION-ANALYSIS.md):** Vollständige Postmortem- & Bisektions-Analyse zu Looped-DeepSeek-Halluzinationen und Draft-Acceptance-Einbrüchen (inkl. PR #1332/#1333, Stufen 0–4, Tail-Masse-Beweis und Diagnose-Playbook).
- **[`regression-suite/README.md`](regression-suite/README.md):** Automatisierte 5-stufige Regressions- & Benchmark-Suite gegen feste Hardware-Baselines.
