# Basalt All-in-One Feature Branch (`feat/basalt-all-in-one`)

Dieser konsolidierte Branch auf [`florian862-art/basalt`](https://github.com/florian862-art/basalt/tree/feat/basalt-all-in-one) ist der **einzige aktive Haupt-Feature-Branch** dieses Forks. Er bündelt sämtliche Multi-GPU-, Long-Context-, Quant-, Prefill-, Hybrid-CPU-Verbesserungen sowie die **opt-in Recurrent Loop Adapters (`qwen4exp` & `deepseek41`, ehemals `feat/loop-adapters`)** auf einer stabilen, verifizierten Basis **vor** dem großen Upstream-Qwen4-Umbau (und **vor** der ERNIE-Single-Slot-Kürzung `#1250`).

Alle fork-spezifischen Dokumente und die Regressions-Suite liegen bewusst isoliert in diesem Top-Level-Ordner `fork/`, damit:
- künftige Upstream-Merges/Rebases gegen `jesdga95/basalt` **garantiert 0 Merge-Konflikte** in `fork/` erzeugen,
- sämtliche Einzel-PR-Branches gegen `jesdga95/basalt` per Cherry-Pick ab `origin/main` 100 % sauber bleiben,
- sämtliche Loop-Adapter-Features **100 % opt-in** sind (`0` Laufzeit-Overhead ohne `--loop-adapter`),
- alle 4 Upstream-Repo-Guards (`tools/check_*.sh`) unverändert grün laufen.

---

## Snapshot-Tags & Schnellstart

| Tag / Ref | Commit | Inhalt | Zweck |
|---|---|---|---|
| **`feat/basalt-all-in-one`** | `HEAD` | Aktiver Konsolidierungs-Branch (`r15` + Loop-Adapters + `fork/`-Doku, Tests & 80/80-Referenzen) | **Aktiver All-in-One-Hauptbranch (Daily Driver)** |
| **[`consolidated-2026-12-05-r15`](https://github.com/florian862-art/basalt/tree/consolidated-2026-12-05-r15)** | Tag `r15` | `v2` + Loop-Adapters (`qwen4exp`/`deepseek41`) + DeepSeek `r15`-Paket (`drawn_drafts`, `PeerShare`, `19*n→11*n` Aliasing, `--split-peer-fetch`) + komplette Doku & 80/80-LCB-v6-Referenz | **Unveränderlicher `r15`-Rollback-Anker** |
| **[`consolidated-2026-12-04-v2`](https://github.com/florian862-art/basalt/tree/consolidated-2026-12-04-v2)** | `b7a7fa2c` | `v1` + 4 verifizierte Community-PRs (`#1218`, `#970`, `#1116`, `#1238`), loop-frei | Unveränderlicher `v2`-Rollback-Anker |
| **[`consolidated-2026-12-04`](https://github.com/florian862-art/basalt/tree/consolidated-2026-12-04)** | `7a812e17` | Stabile Basis `8d8bb789` + erste 7 eigene PRs + `core-reclaim` + AVX2 K-Quants | Unveränderlicher `v1`-Rollback-Anker |

> **Highlights von `consolidated-2026-12-05-r15`:**
> - **Qualität (`80/80` LiveCodeBench v6):** `DeepSeek-V4.1 Looped` **`20/20` (100 % bereinigt, `0` Caps, `−29 %` Tokens, `−11 %` schneller als Stock)** · `Qwen3.8 Looped` **`17/20` (`3/4` vs. `1/4` Ultra-Hard)** @ `108,5 t/s`.
> - **DeepSeek `r15`-Speed (verlustfrei):** Looped-Decode **`39,3 → 57,4 t/s` (`+46 %`)** mit DSpark + `drawn_drafts` + `dexp=64`; 99K Looped-Prefill **`2.704,8 t/s` (`3.455 t/s` Peak, `+22,1 %`)** via `PeerShare` + `19*n→11*n` Aliasing (`−1,25 GiB/GPU`).
> - **Upstream & Plattform-Reife:** **12 PRs** bereits in `jesdga95/basalt` gemergt (`#1140`, `#1142`, `#1225`, `#1227`, `#1239`, `#1241`, `#1332`, `#1333`, `#970`, `#1116`, `#1238`, `#955`); Teil-Spill-PCIe-Fix (`Paket 2`) + Opt-in `--split-peer-fetch N` für Home-Rig & HP Z4; vollständige Doku & 80/80-Referenzlogs unter `fork/documentation/` und `fork/tests/`.

```bash
# Direkt-Checkout auf einer Workstation:
git clone -b feat/basalt-all-in-one https://github.com/florian862-art/basalt.git basalt-all-in-one
cd basalt-all-in-one

# Release-Build (-DWERROR=ON, z. B. Blackwell sm_120):
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DWERROR=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build

# Schneller Live-Safe-Check (~20s):
python3 fork/tests/regression-suite/run_regression.py --tier fast --build-dir build --bin-dir build
```

---

## Enthaltene Features & Upstream-PR-Status *(Stand: 2026-12-05)*

Basis: `jesdga95/basalt` `main @ 8d8bb789` (enthält bereits gemergte **#1190** DeepSeek-V4.1 8K Solo-Grid & Engram-Prefetch, **#1185** Hy4 VRAM-Reserve, **#1223** Qwen3.8 Continuous Batching).

Legende PR-Status: **✅ Akzeptiert (Merged)** = bereits in `jesdga95/basalt` `main` aufgenommen · **🟡 Offen** = PR existiert auf Upstream, Review/Merge steht noch aus · **⚪ Noch kein PR** = nur in diesem Branch (PR per Cherry-Pick ab `origin/main` möglich) · **🔁 Ersetzt** = durch anderen gemergten Upstream-PR abgelöst.

### 1. Eigene Core-, Multi-GPU-, Prefill- & Decode-Features

| # | Upstream-PR | PR-Status | Ursprungs-Branch / Commit | Scope & Nutzen |
|---:|---|---|---|---|
| 1 | **[#1140](https://github.com/jesdga95/basalt/pull/1140)** | ✅ Akzeptiert *(Merged 2026-12-04)* | `pr/1-core-peer-bus` | Link-gewichteter Dual-Link Peer-Bus (`kPeerFetchSlots=8`), H2D `pump`/`fetch`-Entkopplung, copies-only `reclaim()` (`+15–35 %` Peer-Decode) |
| 2 | **[#1141](https://github.com/jesdga95/basalt/pull/1141)** | 🟡 Offen | `pr/2-hy4flash-perf` | Hy4-flash Split `PeerShare` (Idle-Card-Borrowing im Prefill, 0 MiB Decode-Overhead), Wave 1+2 Decode/Prefill, 4K Elastic KV, 4-Mat-`q8x`-Parity |
| 3 | **[#1142](https://github.com/jesdga95/basalt/pull/1142)** | ✅ Akzeptiert *(Merged 2026-12-04)* | `pr/3-ernie55-elastic-peershare` | ERNIE-5.5 Elastic MLA-DSA KV (4K-Schritte, `+2,1 GiB` Startup-VRAM) + Split `PeerShare` (`+7–11 %`) |
| 4 | **[#1225](https://github.com/jesdga95/basalt/pull/1225)** | ✅ Akzeptiert *(Merged 2026-12-04)* | `fix/hy4flash-split-file-copy` | Fix Split-Crash `invalid resource handle`, `tier_->settle()` in `open_prompt()`, Card-1-Layer-Index `tl + tier_lo_c_`, `sc->device` |
| 5 | **[#1227](https://github.com/jesdga95/basalt/pull/1227)** | ✅ Akzeptiert *(Merged 2026-12-04)* | `fix/qwen4exp-fp4-fused-chunk-wddm` | Fix `#1155`: `fp4_fused`-Scratch (`−410 MiB`), `chunk_plan`-Tail-Bug, WDDM Cross-Stream-Flushes |
| 6 | **[#1239](https://github.com/jesdga95/basalt/pull/1239)** | ✅ Akzeptiert *(Merged 2026-12-04)* | `pr/q5k-d-fmts` | `Q5_K` (`X(13)`) in `D_FMTS` + komplette Hy4-flash Hybrid-Pack-Doku (`25L Q5_K/16L Q4_K-Q5_K`, `25L Q4_K/16L Q3_K`) |
| 7 | **[#1241](https://github.com/jesdga95/basalt/pull/1241)** | ✅ Akzeptiert *(Merged 2026-12-04)* | `pr/ernie55-long-ctx-decode` | ERNIE-5.5 Long-Context Decode: TC-Indexer (`17–31×`), Multi-Block Radix Top-K (`18–37×`), TC Split-KV HCA (`1,9–3,4×`), `128 MiB` Lend-Segment (`+17–20 %` 1-GPU 128K, `+50–85 %` im Split @ 150K) |
| 8 | **[#1332](https://github.com/jesdga95/basalt/pull/1332)** | ✅ Akzeptiert *(Merged 2026-12-04)* | `fix/serve-slot0-zombie-checkpoints` | Slot-0-Solo-Checkpoints beim Parken/Trimmen sauber migrieren & leeren (`merge_prefix_checkpoints`) + `kv_valid_`-Guard in `deepseek41::Session::running_restored()` |
| 9 | **[#1333](https://github.com/jesdga95/basalt/pull/1333)** | ✅ Akzeptiert *(Merged 2026-12-04)* | `fix/qwen4exp-grouped-kv-prompt-split` | 2D-strided `StagedCopy::copy_2d()` + Pitch-Propagation für Elastic Grouped KV (`QsaKvGroup`, `page_mul > 1`) im `qwen4exp` Prompt-Split (26/26 2-GPU-Tests PASS) |
| 10 | — *(Follow-up nach `#1140`)* | ⚪ Noch kein PR | `pr/core-reclaim-elastic-kv` | Rein `core/`: `reclaim_keep_free()` ohne Doppelzählung bei copies-only Tiers (`~1,25 GiB` VRAM zurück @ 137K–172K ERNIE) |
| 11 | **[#955](https://github.com/jesdga95/basalt/pull/955)** *(Ersatz)* | 🔁 Ersetzt *(Merged 2026-12-03)* | Cherry-Pick `3ddd68ec` | Bit-exakte AVX2 Multi-Token `Q4_K`/`Q5_K`/`Q6_K` CPU-Kernel *(beim Post-Qwen4-Rebase droppen — durch Community-PR `#955` in Upstream `main` abgelöst)* |
| 12 | — | ⚪ Noch kein PR | `111e2b9b`, `4d0d7977` *(Paket 1+2)* | DeepSeek-V4.1 + `core/`: Split-RAM-Accounting, partial-spill PCIe-Fetch, gewichtete VRAM-Homes, opt-in `kVisionRoom` (nur bei aktivem `--vision`) & `--homes-max-chunk N` |
| 13 | — | ⚪ Noch kein PR *(PR-fähig)* | `996339c4` / `ea5672f9` | DeepSeek-V4.1 DSpark **lossless `drawn_drafts`** (Leviathan/Chen Rejection Sampling): CUDA-Graph-fähiger 2-Stage-Split-Sampler (`dspark_sample_row`, `+0,19 ms/Block`), Solo + Multi-Slot-Batch & 2-GPU-Split, `top_k <= 64` Narrow-Path-Guard, `ds41_dspark_parity` PASS (`16k`-Draw verlustfrei, `5/5` @ `V=129280`); `+6–14 pp` Draft-Akzeptanz / `+3–9,4 %` `tok/s` bei `T >= 0.7` |
| 14 | — | ⚪ Noch kein PR *(PR-fähig)* | `dee64dd3` / `69960826` | DeepSeek-V4.1 **Split-Mode `PeerShare` + Windowed Short-Prompt**: temporäres Idle-Card-Borrowing im `--gpu-mode split`-Prefill (0 MiB Decode-VRAM-Overhead, fused `act_quant`, CPU-Skip ab `T >= 512`, `+12–18 %` Prefill auf Stock & Looped) + 8er-Decode-Fenster für kurze Prompts/Tails `< 48` Tokens ohne VRAM-Tier-Lend (`lends=0`) |
| 15 | — | ⚪ Noch kein PR *(PR-fähig)* | `6a558ad2` / `24d73ccd` | DeepSeek-V4.1 **Prefill-Workspace-Aliasing (`19*n → 11*n`)**: strikt disjunkte Single-Stream-Scratch-Buffer sparen **`−1,25 GiB/GPU` bei `8192`-Token-Chunks**; stellt volle `8K`-Chunks + bidirektionales `PeerShare` auf 16-GB-Karten auch neben `--draft-experts 64` wieder her (`+22,1 %` @ 99K Looped-Prefill: `2.215,7 → 2.704,8 tok/s`, `3.455 tok/s` Peak, `64/64` exakt bei gleicher Chunk-Größe) |
| 16 | — | ⚪ Noch kein PR *(PR-fähig)* | `ede553c7` / `44c1066e` | Opt-in **`--split-peer-fetch N`** (`core/` + `deepseek41`, Default **`0` = aus**, `1..8`): nicht-verdrängende Scratch-Slots auf der Idle-Partner-GPU im `--gpu-mode split`-Solo-Decode (auto-deaktiviert in der 2-Stage-Split-Pipeline; Leitfaden siehe unten) |

### 2. Opt-in Recurrent Loop Adapters & Thinking-Stagnation-Guards *(integriert aus `feat/loop-adapters`)*

| # | Upstream-PR | PR-Status | Commits | Scope & Nutzen |
|---:|---|---|---|---|
| 17 | **[#1219](https://github.com/jesdga95/basalt/pull/1219)** | 🟡 Offen *(Community-PR `gynchiii` / Alexey Fateev)* | `1b69f82c`, `3bafd995` | **`qwen4exp` opt-in Recurrent Loop Adapter (`alesha-v3`)**: `--loop-adapter`, `--loop-passes`, `HCWorkspaceEntry`, `HCCrossPassMixer`, Core-LoRAs (`L16–31`) & Coda-LoRAs (`L32–39`), separate GDN/QSA-KV-Slots für Pass `1..T-1`, MTP + Peer-Tier-Integration (`0` Overhead wenn inaktiv) |
| 18 | — *(baut auf `#1219` auf)* | ⚪ Noch kein PR | `b0d63857`, `92b869c7`, `ec34a1a7` | **`qwen4exp` Loop-Erweiterungen**: 2-GPU 50/50 Looped Prompt-Split (inkl. 2D-strided `QsaKvGroup`), dynamisches LoopCD-Decay (`--loop-cd-decay-start/end`, `--loop-cd-min-omega`, `--loop-cd-answer-omega`), `--loop-lora-scale`, `loop_config`-JSON-Loader, NVFP4-Prefill `seq_start`- & Prompt-Loan-Release-Fix |
| 19 | — | ⚪ Noch kein PR | `dddef2cb`, `185be296`, `185b6688`, `c6a004cc`, `cec9668e`, `105227c7` | **`deepseek41` opt-in Recurrent Loop Adapter (`sushi-dsv41-loop-v1`) + LoopCD-Hidden + M1/M2/M3**: Loader & CUDA-Kernels (`L24–35` Core / `L36–39` Coda, SWA-Ring-Isolation je Pass), **M1** DSpark + Suffix-Drafter + CUDA-Graphs + `tail_pending` im Loop (`57,4 t/s`), **M2** loop-aware Prefill `ahead_`, `1024`-Token-Entry-Sub-Chunking (`−1,75 GiB`) & loop-gewichtetes Expert-Tiering, **M3** dynamisches LoopCD-Decay / `answer-omega` mit `</think>`-Auflösung aus dem `.basalt`-Vokabular |
| 20 | — | ⚪ Noch kein PR *(PR-fähig)* | `cec9668e`, `e92b75f2`, `4406291a` | **`serve` Thinking-Stagnation-Guards**: `--thinking-max-codeblocks N` und `--thinking-repeat-chars N` inkl. exaktem Trigger-Logging und Unit-Tests (`serve/tests/test_server.py`) |

### 3. Geprüfte Community-PRs *(integriert seit `v2`)*

| # | Upstream-PR | PR-Status | Inhalt & Nutzen |
|---:|---|---|---|
| 21 | **[#1218](https://github.com/jesdga95/basalt/pull/1218)** | 🟡 Offen | `ExpertPool` Core-Mask-Pinning (hält Host-P-Core `CPU 0` frei) + Opt-in `--pool-affinity e-cores` |
| 22 | **[#970](https://github.com/jesdga95/basalt/pull/970)** | ✅ Akzeptiert *(Merged 2026-12-04)* | CUDA Router Prompt-Token Register-Caching (`xreg`-Pfad, bit-exakt, `ds41_router_parity` OK) |
| 23 | **[#1116](https://github.com/jesdga95/basalt/pull/1116)** | ✅ Akzeptiert *(Merged 2026-12-04)* | Vision AVX2 GEMM ohne Register-Spills + Cache-Blocking (`vision_gemm_cpu_test` PASS) |
| 24 | **[#1238](https://github.com/jesdga95/basalt/pull/1238)** | ✅ Akzeptiert *(Merged 2026-12-04)* | Pinned-RAM-Budget ohne CMA-Fehlzählung + Schutz vor Huge-Page-Compaction-Stalls |

---

## Wichtige Rebase- & Konfigurations-Hinweise

### 1. Upstream-PR `#1250` (`94cd2f7c`, ERNIE-5.5 Single-Slot-Kürzung — ✅ Merged Upstream)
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
- **Aktivierung per CLI / `basalt_config.json`** *(im jeweiligen DeepSeek-Modelleintrag)*:
  ```json
  {
    "model": "/models/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS.basalt",
    "split-peer-fetch": 2
  }
  ```
- **Wann einschalten (`2` als Startwert, ggf. `4` bei sehr schmalem Link):**
  - **Multi-Channel-Server-/Workstation-RAM (4-, 8- oder 12-Kanal, z. B. AMD EPYC / Threadripper / Intel Xeon):** Host-RAM-Bandbreite (`>= 150–400 GB/s`) ist im Solo-Decode nicht durch CPU-Worker + 1 GPU ausgelastet.
  - **Schmale PCIe-Links (PCIe 3.0 x8/x16, PCIe 4.0 x4/x8, Riser/OcuLink)** oder **schwache Host-CPU / kleines `--pool-workers`**.
- **Wann `0` (Default) belassen:**
  - **Dual-Channel-Desktop-DDR5 + PCIe 5.0 x8/x16** (z. B. Arrow Lake / AM5 + 2× RTX 5070 Ti): 15 CPU-Worker (~70–80 GB/s) + 1× PCIe 5.0 x8 (~30 GB/s) sättigen Dual-Channel-DDR5 im Solo-Decode bereits vollständig (`0 %` Netto-Gewinn, `bus_share_` bleibt bei `40 %`).

### 4. Opt-in Recurrent Loop Adapters (`qwen4exp` & `deepseek41`)
Beide Loop-Integrationen sind **100 % opt-in** (ohne `--loop-adapter` unverändertes Stock-Verhalten) und nutzen unveränderte, MIT-lizenzierte Community-Checkpoints von Hugging Face:

| Modell | Getesteter Adapter (MIT-Lizenz) | Empfohlene Live-Parameter (`basalt_config.json`) |
|---|---|---|
| **DeepSeek-V4.1-Flash** (`UD-IQ2_XXS`) | [`sliderforthewin/Looped-DeepSeek-V4.1-Flash`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash) (`r5a-000250`, `sushi-dsv41-loop-v1`) | `"loop-passes": 2`, `"loop-cd-omega": 0.25`, `"loop-cd-decay-start": 6000`, `"loop-cd-decay-end": 12000`, `"loop-cd-min-omega": 0.0`, `"loop-cd-answer-omega": 0.0`, `"draft-experts": 64`, `"temperature": 0.7`, `"top-p": 0.95`, `"top-k": 64`, `"min-p": 0.05` |
| **Qwen3.8-Flash-Next** (`NVFP4-DQ6_K`) | [`sliderforthewin/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next) (`merged_v31`, Basis [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next), `alesha-v3`) | `"max-context": 262144` *(wichtig für ausreichend Elastic-KV-Pool bei langen `<think>`-Ketten)*, `"loop-passes": 2`, `"loop-cd-omega": 0.25`, `"loop-cd-decay-start": 6000`, `"loop-cd-decay-end": 12000`, `"loop-cd-min-omega": 0.0`, `"loop-cd-answer-omega": 0.0` |

*Hinweis für lange Denkprozesse:* Für beide Looped-Modelle empfehlen sich im Produktivbetrieb zusätzlich `"thinking-max-codeblocks": 8`, `"thinking-repeat-chars": 140` und `"answer-room": "auto"`. Die komplette CLI-Flag-Referenz, kopierbare Startbefehle und alle 80/80-LCB-v6-Ergebnisse stehen in **[`documentation/LOOP-ADAPTERS.md`](documentation/LOOP-ADAPTERS.md)**.

### 5. Erprobte Referenz-Konfigurationen (`basalt_config.json`)

#### 5.1 Home-Rig *(2× RTX 5070 Ti 16 GB = 32 GiB VRAM, Core Ultra 7 270K Plus, 183 GiB Dual-Channel DDR5)*

```json
{
  "version": 2,
  "models": [
    {
      "model": "/models/Qwen3.8-FN-NVFP4-DQ6_K.basalt",
      "alias": "qwen3.8-flash-next-nvfp4-nvfp4",
      "gpu": "0,1", "gpu-mode": "peer", "prefill": "auto", "resident-experts": true,
      "max-context": 262144, "kv": "int8", "vision": "dynamic", "fit-max-tokens": true,
      "max-running": 3, "spec": 8, "vram-reserve-mib": 300,
      "conversation-cache-mib": 24576, "conversation-cache-slots": 6, "conversation-cache-min-free-mib": 16384
    },
    {
      "model": "/models/Qwen3.8-FN-NVFP4-DQ6_K.basalt",
      "alias": "qwen3.8-flash-next-looped",
      "gpu": "0,1", "gpu-mode": "peer", "prefill": "auto", "resident-experts": true,
      "max-context": 262144, "kv": "int8", "vision": "dynamic", "fit-max-tokens": true,
      "max-running": 2, "spec": 8, "vram-reserve-mib": 300,
      "conversation-cache-mib": 24576, "conversation-cache-slots": 6, "conversation-cache-min-free-mib": 16384,
      "conversation-cache-dir": "/data/.cache/basalt/qwen38-looped/conversations",
      "loop-adapter": "/models/adapters/Looped-Qwen3.8-Flash-Next/merged_v31/ckpt_final.safetensors",
      "loop-passes": 2, "loop-cd-omega": 0.25, "loop-cd-decay-start": 6000, "loop-cd-decay-end": 12000,
      "loop-cd-min-omega": 0.0, "loop-cd-answer-omega": 0.0,
      "thinking-max-codeblocks": 8, "thinking-repeat-chars": 140, "answer-room": "auto"
    },
    {
      "model": "/models/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS.basalt",
      "alias": "DeepSeek-V4.1-Flash-1017",
      "gpu": "1,0", "gpu-mode": "split", "max-context": 262144, "kv": "fp8", "vision": "dynamic",
      "fit-max-tokens": true, "max-running": 3, "spec": 8, "draft-experts": 64, "split-peer-fetch": 0,
      "vram-reserve-mib": 256, "ram-reserve-mib": 6144,
      "conversation-cache-mib": 1536, "conversation-cache-slots": 4, "conversation-cache-min-free-mib": 10240,
      "temperature": 0.7, "top-p": 0.95, "top-k": 64, "min-p": 0.05
    },
    {
      "model": "/models/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS.basalt",
      "alias": "DeepSeek-V4.1-Flash-1017-Looped",
      "gpu": "1,0", "gpu-mode": "split", "max-context": 262144, "kv": "fp8", "vision": "dynamic",
      "fit-max-tokens": true, "max-running": 2, "spec": 8, "draft-experts": 64, "split-peer-fetch": 0,
      "vram-reserve-mib": 256, "ram-reserve-mib": 6144,
      "conversation-cache-mib": 1536, "conversation-cache-slots": 4, "conversation-cache-min-free-mib": 10240,
      "conversation-cache-dir": "/data/.cache/basalt/deepseek41-looped/conversations",
      "loop-adapter": "/models/adapters/Looped-DeepSeek-V4.1-Flash/r5a-000250",
      "loop-passes": 2, "loop-cd-omega": 0.25, "loop-cd-decay-start": 6000, "loop-cd-decay-end": 12000,
      "loop-cd-min-omega": 0.0, "loop-cd-answer-omega": 0.0,
      "thinking-max-codeblocks": 8, "thinking-repeat-chars": 140, "answer-room": "auto",
      "temperature": 0.7, "top-p": 0.95, "top-k": 64, "min-p": 0.05
    },
    {
      "model": "/models/Hy4-flash-Hybrid-25L-Q5_K-16L-Q4_K-Q5_K.basalt",
      "alias": "hy4-flash-nvfp4",
      "gpu": "1,0", "gpu-mode": "split", "max-context": 262144, "kv": "fp8", "vision": "dynamic",
      "fit-max-tokens": true, "parallel": 2, "spec": 8, "vram-reserve-mib": 256,
      "conversation-cache-mib": 16384, "conversation-cache-slots": 6, "conversation-cache-min-free-mib": 16384
    },
    {
      "model": "/models/ERNIE-5.5-Flash-Preview-MXFP4.basalt",
      "alias": "ernie-5.5-flash-preview-mxfp4",
      "gpu": "0,1", "gpu-mode": "split", "max-context": 262144, "kv": "fp8",
      "fit-max-tokens": true, "parallel": 2, "spec": 8, "vram-reserve-mib": 256, "ram-reserve-mib": 8192,
      "conversation-cache-mib": 4096, "conversation-cache-slots": 4, "conversation-cache-min-free-mib": 12288
    }
  ],
  "engine": {
    "pool-affinity": "auto",
    "pool-workers": 15,
    "peer-reserve-mib": 420,
    "ram-reserve-mib": 8192,
    "conversation-cache-disk-mib": 16384
  }
}
```
*(Hinweis Home-Rig: Auf 16-GB-Karten `UD-Q2_K_XL` ebenfalls ohne `--homes-max-chunk` im `r15`-Default fahren.)*

#### 5.2 HP Z4 Workstation *(2× RTX PRO 4500 Blackwell 32 GB = 64 GiB VRAM, Xeon W, 128 GiB Quad-Channel DDR5)*

**Wichtigste Unterschiede gegenüber dem Home-Rig (`16 GB / 183 GB Dual-Channel` → `32 GB / 128 GB Quad-Channel`):**

| Parameter | Home-Rig *(2× 16 GB, 183 GB 2-Ch)* | HP Z4 *(2× 32 GB, 128 GB 4-Ch)* | Warum? |
|---|---|---|---|
| **DeepSeek-Pack** | `UD-IQ2_XXS` (`146,1 GiB`) | **`UD-Q2_K_XL + Q5_K`** (`178 GiB`) oder `UD-IQ2_XXS` | `64 GiB` VRAM + `~115 GiB` RAM tragen `UD-Q2_K_XL` (PPL `2,738 ≈ BF16`) mit minimalem Spill dank Paket 2 (`P2.1`) |
| **`homes-max-chunk`** | `0` *(aus — 16 GB bleibt im Copies-Mode)* | **`4096`** *(oder `2048` bei `UD-Q2_K_XL`)* | Auf 32-GB-Homes-Karten gibt ein Chunk-Cap `~1,5–3,7 GiB` extra VRAM für residente Experten-Homes frei (`L24–35` 2:1 gewichtet via `P2.2`) |
| **`split-peer-fetch`** | `0` *(Dual-Channel DDR5 bereits satt)* | **`2`** *(Empfehlung, ggf. `4` prüfen)* | Quad-Channel Workstation-RAM hat freie Bandbreite für den zweiten PCIe-Link im Solo-Decode |
| **`draft-experts`** | `64` *(Max auf 16 GB)* | **`64`** *(optional **`96`** testen — `6,29 GiB` passt auf 32 GB!)* | Auf 32-GB-Karten kein KV-Engpass bei `96` Drafter-Experten |
| **`vision` (DeepSeek)** | `"dynamic"` | **`"off"`** *(wenn nur Text/Code)* | Spart dank Paket 2 (`P2.3`) weitere **`1,5 GiB` `kVisionRoom`** auf Card 0 für VRAM-Homes |
| **`ram-reserve-mib`** | `6144` / `8192` | **`4096`** *(DeepSeek/ERNIE)* | Maximiert pinnbares RAM auf `128 GiB` Host |
| **`pool-workers`** | fest `15` *(Arrow-Lake-Hybrid-Schutz)* | **`auto`** *(bzw. physische Kerne − 1)* | Homogene Xeon-W-P-Kerne ohne E-Core-Straggler |

**Host-Kernel-Checkliste für 128 GiB HP Z4 (Linux — Pflicht vor ersten Großmodell-Läufen):**
1. `kdump-tools` entfernen (`sudo apt purge kdump-tools && sudo update-grub`) → gewinnt `~2–4 GiB` physisches RAM.
2. Bei Linux-7.0-Kernel **`kho=off cma=0`** in `/etc/default/grub` setzen (`/proc/meminfo` → `CmaFree: 0 kB`) → verhindert Verlust von `~12–20 GiB` unpinnbarem RAM und drückt `UD-Q2_K_XL` nahe `0 %` Spill.

**Empfohlener DeepSeek-Looped- & Engine-Block für die HP Z4 (`basalt_config.json`):**
```json
{
  "model": "/models/DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL.basalt",
  "alias": "DeepSeek-V4.1-Flash-1017-Looped",
  "gpu": "1,0", "gpu-mode": "split", "max-context": 262144, "kv": "fp8", "vision": "off",
  "fit-max-tokens": true, "max-running": 2, "spec": 8,
  "draft-experts": 64, "homes-max-chunk": 4096, "split-peer-fetch": 2,
  "vram-reserve-mib": 256, "ram-reserve-mib": 4096,
  "conversation-cache-mib": 1024, "conversation-cache-slots": 4, "conversation-cache-min-free-mib": 6144,
  "conversation-cache-dir": "/data/.cache/basalt/deepseek41-looped/conversations",
  "loop-adapter": "/models/adapters/Looped-DeepSeek-V4.1-Flash/r5a-000250",
  "loop-passes": 2, "loop-cd-omega": 0.25, "loop-cd-decay-start": 6000, "loop-cd-decay-end": 12000,
  "loop-cd-min-omega": 0.0, "loop-cd-answer-omega": 0.0,
  "thinking-max-codeblocks": 8, "thinking-repeat-chars": 140, "answer-room": "auto",
  "temperature": 0.7, "top-p": 0.95, "top-k": 64, "min-p": 0.05
}
```
```json
"engine": {
  "pool-affinity": "auto",
  "peer-reserve-mib": 420,
  "ram-reserve-mib": 4096,
  "conversation-cache-disk-mib": 16384
}
```
*(Für **Qwen3.8 Stock/Looped** passen auf `2× 32 GiB` fast alle Experten direkt ins VRAM → `"gpu": "0,1", "gpu-mode": "peer", "resident-experts": true, "max-context": 262144` mit enorm hoher Hitrate; für **Hy4-flash** läuft auf der Z4 sowohl `25L-Q5_K/16L-Q4_K-Q5_K` als auch `25L-Q6_K/16L-NVFP4` komplett spill-frei.)*

---

### 6. Ordnerstruktur & weiterführende Dateien

```text
fork/
├── README.md                                       # Hauptübersicht, PR-Status-Tabelle & Home-Rig-/HP-Z4-Referenzconfigs
├── documentation/
│   ├── LOOP-ACTION-PLAN.md                         # Maßnahmenplan & Abschluss-Review (M1–M4, Paket 1–3, Phase A–B4)
│   ├── LOOP-ADAPTERS.md                            # Loop-Adapter-Doku (CLI, Adapter-Quellen, MIT-Lizenzen, 80/80-Summary)
│   ├── LOOP-HALLUCINATION-ANALYSIS.md              # Postmortem & Sampling-Playbook
│   ├── MODELS-AND-EVALS.md                         # HF-Modellkarten, Hy4 & DeepSeek UD-Q2_K_XL KLD-Evaluierungen
│   └── PERFORMANCE.md                              # Komplette Performance-Referenzkarte (Stock + Looped r15, Arrow Lake)
└── tests/
    ├── README.md                                   # Einstiegspunkt für alle Fork-Tests & Referenzen
    ├── regression-suite/                           # 5-stufige Regressions- & Benchmark-Suite
    ├── intelligence-bench/                         # LiveCodeBench-v6-Runner (lcb_eval.py, build_report.py, sets/)
    └── reference-results/
        └── looping-2026-12-05-r15/                 # Komplette 80/80-Referenzergebnisse, Lösungen, Configs & Engine-Logs
```

#### [`documentation/`](documentation/)
- **[`documentation/LOOP-ACTION-PLAN.md`](documentation/LOOP-ACTION-PLAN.md):** Konsolidierter Maßnahmenplan & finales Abschluss-Review aller Meilensteine (`M1–M4`), Hardware-Pakete (`Paket 1–3`) und `r15`-Performance-Phasen (`A` & `B1–B4`) inkl. Begründung für verworfene/abgelöste Punkte.
- **[`documentation/LOOP-ADAPTERS.md`](documentation/LOOP-ADAPTERS.md):** Komplette Loop-Adapter-Dokumentation (Quellen & MIT-Lizenzen, CLI-Referenz & Startbefehle, 80/80 LiveCodeBench-v6-Auswertung inkl. Laufzeit pro Schwierigkeitsstufe & Qualitäts-Ranking).
- **[`documentation/PERFORMANCE.md`](documentation/PERFORMANCE.md):** Komplette Performance-Referenzkarte (Stock + Looped `r15`, 80/80 LiveCodeBench-v6-Overnight-Vergleich, Arrow-Lake-ABBA-Studien `#1218` & `#1236`, Long-Context- und Hybrid-Pack-Messwerte).
- **[`documentation/MODELS-AND-EVALS.md`](documentation/MODELS-AND-EVALS.md):** Übersicht aller veröffentlichten Hugging-Face-Modellkarten (`florian862-art`), KLD-/Layer-Sensitivity-Evaluierungen inkl. `DeepSeek UD-Q2_K_XL + Q5_K` und Quant-Vergleiche.
- **[`documentation/LOOP-HALLUCINATION-ANALYSIS.md`](documentation/LOOP-HALLUCINATION-ANALYSIS.md):** Vollständige Postmortem- & Bisektions-Analyse zu Looped-DeepSeek-Halluzinationen und Draft-Acceptance-Einbrüchen (inkl. PR #1332/#1333, Stufen 0–4, Tail-Masse-Beweis und Diagnose-Playbook).

#### [`tests/`](tests/README.md)
- **[`tests/regression-suite/`](tests/regression-suite/README.md):** Automatisierte 5-stufige Regressions- & Benchmark-Suite gegen feste Hardware-Baselines.
- **[`tests/intelligence-bench/`](tests/intelligence-bench/README.md):** Reproduzierbarer LiveCodeBench-v6-Intelligenztest (`lcb_eval.py`, `build_report.py`, `overnight20`/`smoke4`/`fast4`) für beliebige Modelle.
- **[`tests/reference-results/looping-2026-12-05-r15/`](tests/reference-results/looping-2026-12-05-r15/REPORT.md):** Vollständige 80/80-Referenzergebnisse, Lösungen, Configs & Engine-Logs unseres Qwen3.8-vs.-DeepSeek-Nachtlaufs.
