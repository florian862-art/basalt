# Maßnahmenplan & Abschluss-Review: Looping & DeepSeek-V4.1 Performance (`r15`)

Konsolidierter Maßnahmenplan aus der Entwicklung von **Looped DeepSeek-V4.1-Flash**, **Looped Qwen3.8-Flash-Next** und dem **DeepSeek-V4.1 `r15`-Performance-Paket** — inklusive finalem Umsetzungs-, Mess- und Abnahmestatus *(Stand: 2026-12-05, integriert in [`feat/basalt-all-in-one`](../README.md))*.

---

## 1. Gesamtbewertung (Ausgangslage → Endstand `r15`)

| Kennzahl (`2× RTX 5070 Ti 16 GB`, `270K Plus`, `UD-IQ2_XXS`) | Ausgangslage (`1ed3f524`, 04.12.) | Endstand (`r15` / `feat/basalt-all-in-one`, 05.12.) | Veränderung |
|---|---:|---:|---|
| **DeepSeek Looped Decode** | `39,1–39,4 t/s` (`spec=0`) | **`57,4 t/s`** (LCB) · `48–50 t/s` @ 166K | **`+46 %` Decode** (verlustfrei) |
| **DeepSeek Looped Prefill (Long-Ctx)** | `~950 t/s` (8K) · `2.216 t/s` (`r14` 4K) | **`2.704,8 t/s`** @ 99K (**`3.455 t/s`** Peak 8K) | **`+22 %` bis `+185 %`** |
| **DeepSeek Looped LCB v6 (`overnight20`)** | `17/20` strict (`19/20` len., 3 Caps @ 32K) | **`20/20` (100 % bereinigt, 0 Caps)** | **100 % Lösungsquote**, `−11 %` schneller als Stock |
| **Qwen3.8 Looped LCB v6 (`overnight20`)** | *(noch nicht optimiert / 1-GPU Prefill)* | **`17/20` (85 % bereinigt, `3/4` Ultra-Hard)** @ `108,5 t/s` | **`+10 pp` vs. Stock**, 2-GPU 50/50 Split |
| **Host-RAM pinnbar (`192 GiB` Home-Rig)** | `~157 GiB` (CMA + `kdump`) | **`182,6 GiB`** (`kdump` entfernt + `kho=off cma=0`) | **`+25,5 GiB`** pinnbares RAM |

---

## 2. Vollständige Status-Matrix aller Meilensteine & Pakete

### 2.1 Looping-Meilensteine (`M1` – `M4`)

| Baustein | Inhalt | Status | Ergebnis / Begründung |
|---|---|---|---|
| **M1 — `T1.1` DSpark + Suffix-Draft im Loop** | Feature-Tap im letzten Pass, SWA-Ring-Sicherheit bei Rejections, `--spec 8` & `--suffix-draft` für Looped freigeschaltet (`185b6688`) | ✅ **Erledigt** | Greedy-Parität `spec=8 == spec=0`; Decode `39,3 → 55,8–57,4 t/s` (`acc = 79 %`) |
| **M1 — `T1.2` CUDA-Graphs `L24–39` + `tail_pending`** | Loop-Graph-Zustände für Core & Postlude statt `run_eager` (`185b6688`) | ✅ **Erledigt** | Bit-identisch zu Eager, Launch-Overhead eliminiert |
| **M2 — `T1.3` Loop-aware `ahead_` & Prefill-LoRA** | Explizites `next_il` (`L35 → L24`), tiled Prefill-LoRA + `1024`-Token-Entry-Sub-Chunking (`−1,75 GiB`) (`c6a004cc`, `185be296`) | ✅ **Erledigt** | `8,5K` Prefill `+18 %` (`1.066 t/s`); volle 8K-Chunks erhalten |
| **M2 — `T1.4` Looped-Tiering & Multi-Slot/Conv-Cache** | `2×`-Gewichtung für `L24–35`, Multi-Turn-Park/Restore- & `QsaKvGroup`-Fixes (`105227c7`, `ec34a1a7`) | ✅ **Erledigt** | VRAM-Hit `+7–8 pp`; Bugfixes als **PR [#1332](https://github.com/jesdga95/basalt/pull/1332)** & **[#1333](https://github.com/jesdga95/basalt/pull/1333)** bereits in Upstream **gemergt** |
| **M3 — `T2.1` Dynamisches LoopCD-Decay** | `--loop-cd-omega`, `--loop-cd-decay-start/end`, `--loop-cd-min-omega`, `--loop-cd-answer-omega` inkl. `</think>`-Vocab-Auflösung (DeepSeek & Qwen) (`cec9668e`, `b0d63857`) | ✅ **Erledigt** | `ω=0.25`, `6000→12000`, `answer=0.0` erreicht **`20/20`** bei `0` Caps und `−29 %` Tokens |
| **M3 — `T2.2` Stagnations-Wächter & Sampler-Hygiene** | `--thinking-max-codeblocks`, `--thinking-repeat-chars` + 38/38 Unit-Tests (`e92b75f2`, `4406291a`); Tail-Sampling-Analyse (`T=0.7, top_k=64, min_p=0.05`) | ✅ **Erledigt** | Halluzinations- & Endlosschleifen-Ursache vollständig eliminiert (siehe [`LOOP-HALLUCINATION-ANALYSIS.md`](LOOP-HALLUCINATION-ANALYSIS.md)) |
| **M4 — `T2.3` Think-Only-Looping (`1-Pass` nach `</think>`)** | Abschalten des 2. Passes in der finalen Antwortphase | ⏭️ **Bewusst übersprungen** | Antwortphase sind nur ~3–5 % der Tokens (`Ø ~350` vs. `11.000` Thinking), aber Pass-2→Pass-1 KV-Wechsel birgt Qualitätsrisiko — schlechtes Nutzen/Risiko-Verhältnis |
| **M4 — `T2.4` `--loop-lora-scale` & Checkpoint-Blend** | Multiplikator `--loop-lora-scale` eingebaut (`cec9668e`, `b0d63857`); Offline-Blend `r5a-250 + r5a-300` | ✅ **Flag drin / Blend obsolet** | `r5a-000250` erreicht ungemischt bereits **`20/20` (100 %)** ohne Cap-Hits |

---

### 2.2 Hardware-, Speicher- & DeepSeek-`r15`-Performance-Pakete

| Paket / Phase | Inhalt | Status | Messergebnis & Entscheidung |
|---|---|---|---|
| **Paket 1 — Split-RAM & VRAM-Accounting** | `128-MiB`-VMM-Arena, Partial-Lend, `prompt_dims(card)`, `kModuleRoom`, Split-RAM/CMA-Accounting (`111e2b9b`) + Host `kho=off cma=0` | ✅ **Erledigt** | `0 %` Spill auf Home-Rig (`+25,5 GiB` pinnbares RAM), stabiles Partial-Lend |
| **Paket 2 — HP Z4 & Teil-Spill (`P2.1–P2.3`)** | Partial-Spill PCIe-Fetch (kein pauschaler PCIe-Stopp bei `reads_.is_open()`), `layer_weights` im Homes-Modus, `kVisionRoom` opt-in & `--homes-max-chunk` (`4d0d7977`) | ✅ **Erledigt** | Live auf `UD-Q2_K_XL` verifiziert (`0,1–0,2 %` SSD-Lookups bei `18,3 GiB` Spill, `pcie = 7,5–11,3 %` aktiv) |
| **Phase A — Config-Sweep (`drawn_drafts` + `dexp=64`)** | Lossless DSpark `drawn_drafts` (`996339c4`), `--draft-experts 64` (vs. `32`/`96`), `T=0.7 / top-k=64 / min-p=0.05` | ✅ **Erledigt** | `+6–14 pp` Acc / `+3–9,4 %` `tok/s` durch `drawn_drafts`; **`+20,6 %`** auf Deutsch durch `dexp=64` (`96` OOM auf 16 GB, auf 32-GB-Z4 testbar) |
| **Phase B1 — Split-Mode `PeerShare`** | Temporäres Idle-Card-Borrowing im `--gpu-mode split`-Prefill (0 MiB Decode-VRAM-Overhead, `dee64dd3`) | ✅ **Erledigt** | **`+12 %` bis `+17,9 %`** schnellerer Prefill auf Stock & Looped |
| **Phase B2 — Windowed Short-Prompt (`< 48` tok)** | Kurze Follow-up-Turns in 8er-Decode-Fenstern ohne `3,36 GiB` VRAM-Tier-Lend (`dee64dd3`) | ✅ **Erledigt** | `lends=0`, keine Hot-Expert-Eviction, keine Reclaim-Warnungen |
| **Phase B3 — Decode-Mikro-Optimierungen** | `fetch_scratch=16` + `admit_uses=2` (`B3-1`), Background-MoE-Joiner-Thread (`B3-2`), Split-Mode Peer-Fetch (`--split-peer-fetch N`, `ede553c7`) | ✅ **Abgeschlossen** | `B3-1` & `B3-2` sauber A/B-verworfen (Details siehe § 2.3); **`--split-peer-fetch N`** als sauberes Opt-in (`Default 0` auf Dual-Channel DDR5, `2` für Quad-Channel HP Z4 / schmale PCIe-Links) |
| **Phase B4 — Prefill-Workspace-Aliasing (`19*n → 11*n`)** | Strikt disjunkte Single-Stream-Scratch-Buffer (`6a558ad2`) | ✅ **Erledigt** | **`−1,25 GiB/GPU`** bei 8K-Chunks → volle `8K`-Chunks + `PeerShare` trotz `dexp=64`: **`2.704,8 tok/s` (`+22,1 %`, `3.455` Peak)** @ 99K Looped-Prefill |
| **Paket 3 — `P3.1` 2-GPU Chunk-Pipelining** | Überlappung Chunk `c` (Card 1) & `c+1` (Card 0) | ⏭️ **Abgelöst durch B1+B4** | Mit `PeerShare` (B1) + `8K`-Aliasing (B4) rechnen bereits beide GPUs im Split-Prefill parallel am DDR5-Bandbreitenlimit (`3,45K t/s` Peak) — extra Chunk-Pipelining lohnt den Komplexitätsaufwand nicht mehr |

### 2.3 Dokumentierte Negativ-Ergebnisse (Phase B3 — bewusst verworfen)

Damit diese Ideen später nicht versehentlich erneut implementiert werden:

* **`B3-1` (`fetch_scratch = 16` + `admit_uses = 2` auf `deepseek41`):** Kostete ~`348 MiB` VRAM (`~21 MiB/Experte` → 1 permanenter VRAM-Slot/Layer weniger auf 16 GB) und bremste das Topic-Warmup deutlich (`−4,9` bis `−9,9 pp` VRAM-Hitrate; `Loop64 Live Free 45,7 → 39,6 t/s`, `Stock64 Free 58,5 → 52,8 t/s`). `admit_uses = 2` schadet plattformübergreifend; die `fetch_scratch`-Mechanik existiert ohnehin bereits in `src/core/expert_tier.cpp` (genutzt von ERNIE-5.5) und wäre auf 32–96-GB-Karten bei Bedarf ein 1-Zeilen-Test (`s.fetch_scratch = 8;` ohne `admit_uses = 2`), lohnt aber kein eigenes CLI-Flag.
* **`B3-2` (Background-MoE-Joiner-Thread):** `Loop64 Greedy DE 44,9 → 44,5 t/s`, `Live DE 46,1 → 44,6 t/s`, `Stock64 57,3 → 56,4 t/s`. Ein direkter `cudaGraphLaunch` (~`3 µs`) ist auf jeder Plattform schneller als ein Mutex-/Condition-Variable-Thread-Wakeup (~`5–15 µs` OS-Jitter) — dauerhaft verworfen.

---

## 3. Verbleibende optionale Ideen für die Zukunft *(kein akuter Handlungsbedarf)*

1. **Qwen3.8 Looped Qualitäts-Feinschliff (reine Config, 0 Code):** Kurzer A/B-Test auf den 10 Hard+UH-Aufgaben mit `--loop-cd-omega 0.0` vs. `0.25`, `--loop-passes 3` (`merged_v31` ist bis `T_max=9` trainiert) und `temperature=0.7` — prüft, ob Qwen Looped damit von `7/10` näher an DeepSeek heranrückt und weniger ins 48K-Cap läuft.
2. **Qwen3.8 DFlash-Block-Drafter (mittelfristig):** `merged_v31` enthält bereits `dflash_bridges` (`L25/35/45`). Sobald ein passender Qwen3.8-DFlash-Drafter verfügbar ist und in `src/models/qwen4exp/` angebunden wird, wäre das der nächste große Speed-Hebel jenseits von MTP (`dl ≈ 2,5`).
3. **HP Z4 Inbetriebnahme:** Bei Wechsel auf die `2× RTX PRO 4500 32 GB` / `128 GiB` Z4 die Einstellungen aus [`../README.md` § 5.2](../README.md#52-hp-z4-workstation-2-rtx-pro-4500-blackwell-32-gb--64-gib-vram-xeon-w-128-gib-quad-channel-ddr5) (`UD-Q2_K_XL`, `homes-max-chunk: 4096`, `split-peer-fetch: 2`, optional `draft-experts: 96`) gegenmessen.
