# DeepSeek-V4.1-Flash-1017-STQ-Loop (`Hot173` → `FullLoopCoda`, Basalt Hybrid) — Spezifikation, Optimierungen, Learnings & Regressions-Referenz

> **Status (07.12.2026, strikt lokal — NICHTS auf öffentliche Remotes/HF gepusht):**
> Produktiv live auf `:8005` läuft **`basalt-test:main-split-r19-stq`** (lokaler Branch `feat/stq-loop-integration`, alle 9 Modelle, `Release`, `sm_120`, inkl. automatischer hardware-agnostischer DSpark-Drafter-Platzierung) mit **`DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.basalt`** (`L00–23` `1,75 bpw` + **`L24–39` 100 % `2,7 bpw`**, `145,6 GiB` aktiv, `0 %` Spill) + Loop-Adapter **`r5a-000250` (`T=2, ω=0,25`)** sowie dem Speed-Profil **`DeepSeek-V4.1-Flash-1017-STQ-1.75bpw-Q8Trunk.basalt`** (`121,0 GiB` aktiv):
> - **Qualität (`KLD-100`, `25.500` Rows vs. BF16 `PPL 2,7314` auf `r19-stq`):**
>   - **`STQ-FullLoopCoda`:** **`KLD = 0,15183`** (`median 0,02022`, `p99 1,7908`, **`PPL = 2,7332 ± 0,0343`**, **`top-1 = 88,56 %`**) — **−37,0 % KLD** ggü. `UD-IQ2_XXS` (`0,2408` / `161,4 GiB`) bei `−15,8 GiB` weniger RAM!
>   - **`STQ-1.75bpw-Q8Trunk`:** **`KLD = 0,21532`** (`median 0,03044`, `p99 2,5906`, `PPL = 2,8691 ± 0,0364`, **`top-1 = 86,23 %`**) — schlägt `UD-IQ2_XXS` (`0,2408` / `85,50 %`) trotz **`−40,4 GiB`** weniger RAM!
> - **30-Aufgaben-Nachtlauf (`LCB v6` 20 Baseline + 10 neue Ultra-Ultra-Hard AtCoder, `T=2`, `48K` Budget):** **`STQ-1.75bpw-Q8Trunk T=2` `21/30` (70,0 %, `5/10` Ultra-Ultra-Hard, `57,2 t/s`)** vs. **`STQ-FullLoopCoda T=2` `20/30` (66,7 %, `4/10` Ultra-Ultra-Hard, `49,8 t/s`)** — beide 100 % Easy/Medium/LeetCode, `0` `weird_chars`, `agentic 2/2`!
> - **Durchsatz (`r19-stq`, `2× RTX 5070 Ti 16 GB`, Split, `w=20, spf=8`):**
>   - `STQ-FullLoopCoda`: Stock `tg struct` **`111,2 t/s`** (`w=6` `50,16 ms`), `tg conv` **`56,7 t/s`**, Looped `T=2` CLI **`18,69 s` (`42,8 t/s`)**, `1,41 s` TTFT (`0` Lends) — **0 % Regression**.
>   - `STQ-1.75bpw-Q8Trunk`: Stock `tg struct` **`134,9 t/s`** (`w=6` `40,66 ms`, `pp16384 1.979 t/s`), Looped `T=2` CLI **`67,97 ms/w` (`48,6 t/s`, `1,13 s` TTFT)** durch automatische Card-0-Drafter-Platzierung (GPU-1-Slots **`45 → 60`**, Loop-Core **`56 → 75`**, VRAM-Hit **`68,2 → 75,0 %`**)!
> - **Sofort-Rollbacks auf Host vorhanden:** `basalt-test:main-split-r18-stq`, `r17-stq`, `r16-stq`, `r15`.

---

## 1. Aktueller Produktivstand & Kurzüberblick (Modellkarte)

Ein für **192 GiB System-RAM + 2× 16 GiB Blackwell VRAM (`sm_120`)** sowie **HP Z4 (`2× RTX PRO 4500 32 GB + 128 GiB RAM + Xeon W AVX-512`)** und **Looped Reasoning (`T=2/3`, Core `L24–35`, Coda `L36–39`)** maßgeschneiderter **Basalt-STQ-Hybrid** von `deepseek-ai/DeepSeek-V4.1-Flash-1017`:

### 1.1 Aktive Runtime-Konfiguration (Home-Rig)

- **Docker-Image (`:8005`):** `basalt-test:main-split-r19-stq` (Standard in [basalt-haus.sh](file:///home/florian/ai-stack/basalt-test/tools/basalt-haus.sh#L114))
- **Lokaler Code-Stand:** [basalt-stq-loop](file:///home/florian/ai-stack/basalt-test/src/basalt-stq-loop), Branch `feat/stq-loop-integration` *(strikt lokal, kein Public-Push!)*
- **Konfiguration:** [basalt_config.json](file:///home/florian/ai-stack/basalt-test/basalt_config.json#L54-L108) *(Backup vor `r17`: `basalt_config.json.vor-r17-stq.bak`)*
  - **Stock (`DeepSeek-V4.1-Flash-1017`):** `--gpu 1,0 --gpu-mode split --max-context 262144 --kv fp8 --vision dynamic --max-running 3 --spec 8 --draft-experts 32 --split-peer-fetch 8 --pool-workers 20 --vram-reserve-mib 256 --ram-reserve-mib 6144`
  - **Looped (`DeepSeek-V4.1-Flash-1017-Looped`):** identische Engine-Flags (`--max-running 2`) + `--loop-adapter /models/adapters/Looped-DeepSeek-V4.1-Flash/r5a-000250 --loop-passes 2 --loop-cd-omega 0.25 --thinking-max-codeblocks 8 --thinking-repeat-chars 64 --answer-room auto --conversation-cache-dir /data/.cache/basalt/deepseek41-looped/conversations`
- **Bekannte Konfigurations-Notiz (vorbestehend seit `r16-stq`, unabhängig von STQ):** `ernie-5.5-flash-preview-mxfp4` loggt beim Server-Start `unknown argument: --max-running`, weil Upstream-`main` (PR `#1250`) `--max-running` für `ernie55` entfernt hat (DeepSeek, Qwen3.8 und Hy4 sind davon nicht betroffen).

### 1.2 Modell-Spezifikation (`FullLoopCoda` vs. Vorgänger `Hot173`)

- **Aktives Produktions-Pack (`FullLoopCoda`):** [DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.basalt](file:///home/florian/ai-stack/basalt-test/models/DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.basalt)
  - **Gesamtdatei auf NVMe (inkl. `125,89 GiB` `Q5_K`-Engram):** `299.279.363.057 B` (**`278,73 GiB`**), SHA-256: `d89d24607de500e940c3e46eff2832e125b18f49d680ba81136a94856ea96345`
  - **Aktiver Arbeitsspeicher (RAM + VRAM):** **`145,6 GiB`** (`136,01 GiB` STQ-Routed-Experts @ **`2,1393` avg bpw** + `~9,6 GiB` Dense/Attention/Shared/DSpark) → **`0 %` Spill** auf `192 GiB` DDR5 (`~32 GiB` Puffer) und auf HP Z4 (`2× 32 GB` VRAM + `128 GiB` RAM, `~15 GiB` Puffer).
  - **Vorgänger `Hot173` (ersetzt):** `~268,2 GiB` NVMe / `127,01 GiB` Experten (`avg 1,997 bpw`) / `~142,3 GiB` aktiv (`L24–35` nur `g0+g1` in `2,7 bpw`, `g2+g3` in `1,75 bpw`).
- **Engine-Anforderung:** Basalt mit `PAIR1`-Codec (Typ-IDs `192..212`) + variablen Per-Expert-Bitraten (`experts.layout` v8).
- **Kanonische Experten-Reihenfolge (`0..383`):** Alle 40 Router, `gguf`, `dense`, `dspark/gguf`, `engram` und Basalts VRAM-Profil `data/profiles/deepseek41-40x384.prof` bleiben **100 % bit-identisch** zur BF16-Originalreihenfolge (`min_cos = 1.000000`, `bias`/`bias_vl` `max_abs = 0.0` über alle `6.144` Experten in `L24..39`).

### Komponenten- & Bit-Budget-Tabelle (`FullLoopCoda`, aktiv)

| Komponente | Format / Bitrate | Quelle | Größe |
|---|---|---|---:|
| **Attention & Shared Experts (40 Layer)** | **`Q8_0` (8 Bit)** | `UD-Q2_K_XL.basalt` (`gguf`) | *(Teil von `7,90 GiB`)* |
| **Token Embeddings (`token_embd`)** | **`Q8_0` (8 Bit)** | `UD-Q2_K_XL.basalt` (`gguf`) | *(Teil von `7,90 GiB`)* |
| **Output Head (`output.weight` / `lm_head`)** | **`Q6_K` (6,5 Bit)** | `UD-Q2_K_XL.basalt` (`gguf`) | *(Teil von `7,90 GiB`)* |
| **Norms, Sinks, Router (`gate`, `bias`, `bias_vl`)** | **`F32`** (Original-Konvention, ohne `+0.50` `attn_sink`-Shift!) | `UD-Q2_K_XL.basalt` (`gguf`/`dense`) | `~0,56 GiB` |
| **Vision Tower (`vision/mmproj`)** | **BF16 / F16** (dynamic, `0` VRAM idle) | `UD-Q2_K_XL.basalt` | `0,91 GiB` |
| **DSpark Speculative Drafter (`dspark/gguf`)** | **Nativ Basalt GGUF (`Q8_0`)** | `UD-Q2_K_XL.basalt` | `7,43 GiB` |
| **Engram-Tabelle (`engram`, NVMe-mmap)** | **`Q5_K`** (`0` Extra-RAM) | `UD-Q2_K_XL.basalt` | `125,89 GiB` |
| **Routed Experts `L00–23` (Entry/Pre-Core)** | **STQ `PAIR1` 4-Group (`2.5 / 2.0 / 1.625 / 1.5 bpw`)** | `Sushi-STQ-1.75bpw` (Rev. 2.0) | `63,82 GiB` |
| **Routed Experts `L24–35` (12L Loop-Core)** | **STQ `PAIR1` komplett `3.5 / 3.0 / 2.5 bpw`** *(100 % `2.7bpw`)* | `Sushi-STQ-2.7bpw` | `55,12 GiB` |
| **Routed Experts `L36–39` (4L Coda/Readout)** | **STQ `PAIR1` komplett `3.5 / 3.0 / 2.5 bpw`** *(100 % `2.7bpw`)* | `Sushi-STQ-2.7bpw` | `17,07 GiB` |
| **Summe Aktiv (RAM + VRAM)** | `avg 2,1393 bpw` (Experten: `136,01 GiB`) | | **`145,6 GiB`** |
| **Summe Datei auf NVMe** | | | **`278,73 GiB`** |

---

## 2. Verifizierte Vorab-Prüfungen & Lokale Quellen

1. **Router-Bijektion `L24..39` (`STQ-2.7bpw` ↔ `STQ-1.75bpw`):**
   - `16/16` Layer `bij = True`, **`global min_cos = 1.000000`** über alle `6.144` Experten (zweitbester Cosine `0,55–0,95`).
   - `gate.bias` & `gate.bias_vl` Fehler: **`0.0e+00`** (bit-exakt).
   - Perfekte Gruppendeckung: `cold_in_175_g01 = 0` auf allen 16 Layern (jeder kalte Experte von `2.7bpw` fällt zu 100 % in `g2+g3` von `1.75bpw`).
2. **Base-Kompatibilität (`UD-Q2_K_XL.basalt` ↔ `STQ-2.7bpw` auf `L00, L12, L25, L39`):**
   - Router (`ffn_gate_inp.weight`, `exp_probs_b.bias`, `exp_probs_b_vl.bias`): **`max_abs = 0.000e+00`** (bit-exakt).
   - RMSNorms (`attn_norm`, `ffn_norm`, `q_norm`, `kv_norm`): **`cos = 0.999980–0.999993`**; `attn_sink`: **`cos = 0.999994–0.999999`** (vermeidet `+0.500` `attn_sink`-Offset aus `STQ-1.75bpw` Rev 2.0).
3. **Architektur-Entscheidungen:**
   - **`L00–23` bei `1.75bpw`, `L24–39` 100 % `2.7bpw`:** `L00–03` hat sehr flaches Routing (~330/384 `g3`-Experten); `L24–39` deckt den kompletten Loop-Core (`L24–35`) + Coda (`L36–39`) ohne `1.5bpw`-Ausreißer ab und bleibt zugleich spillfrei auf Home-Rig und HP Z4.
   - **Kanonische BF16-Reihenfolge `0..383`:** Vermeidet Router-Permutationen und erhält 100 % Kompatibilität zu `deepseek41-40x384.prof`.
4. **Lokale Quellen & Pfade:**
   - **Base-Pack (`--base`):** `/run/media/florian/SSD2TB/temp/DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL.basalt`
   - **STQ-1.75bpw (`120,30 GiB`, 105 Dateien):** `/run/media/florian/SSD2TB/DeepSeek-V4.1-STQ-1.75bpw`
   - **STQ-2.7bpw Hybrid-Teile (`82,65 GiB`, 74 Dateien):** `/run/media/florian/SSD2TB/DeepSeek-V4.1-STQ-2.7bpw-hybrid-parts`
   - **Aktives Ziel-Pack:** [DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.basalt](file:///home/florian/ai-stack/basalt-test/models/DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.basalt)
   - **Loop-Adapter (`models/adapters/Looped-DeepSeek-V4.1-Flash/`):**
     - `r5a-000250` (`T=2, ω=0.25`, `coda: [36..39]`) — **Gesamtsieger auf `FullLoopCoda`**
     - `r4bp-000200` (QAT auf `STQ-1.75bpw`, `coda: [36..39]`) — beste Stop-Disziplin bei `T=1,0`
     - `v41-000060` (`T=2, ω=0.0`) — konservativster Adapter ohne LoopCD
   - **Persistente Benchmark-Eingaben:** [prompt_cpp.tok](file:///home/florian/ai-stack/basalt-test/benchmarks/prompt_cpp.tok) (78-Token C++20-Prompt für Looped `T=2` `--greedy`) & [bench_exl3_gpu.cpp](file:///home/florian/ai-stack/basalt-test/benchmarks/bench_exl3_gpu.cpp) (GPU-STQ-Mikrobenchmark)

---

## 3. Regressions-Referenz-Tabellen *(Goldstandard 06.12.2026)*

> **Wofür diese Tabellen da sind:** Wenn das System sich künftig langsamer anfühlt (z. B. nach Upstream-Rebase, Treiber-/Kernel-Update oder neuen Kernel-Änderungen), sind die Zeilen **`r18-stq` (`8b799811d`)** der verbindliche Vergleichsanker gegen **`r15` (`UD-IQ2_XXS` / `UD-Q2_K_XL`)** und **`fe53d51f8` / `r16-stq`**.
> **Hardware-Referenz:** Intel Core Ultra 7 270K Plus (`8P+16E`, 24 Kerne), `192 GiB` DDR5 (`176,6 GiB` verfügbar), `2× NVIDIA RTX 5070 Ti 16 GB` (`sm_120`, 300 W), Linux, CUDA 13.1/13.2.

### 3.1 Stock `T=1` — `basalt-bench` (`--gpu 1,0 --gpu-mode split -p 16384 -t conv,struct,prose --seed 1 --kv fp8 --spec 8`)

| Modell / Engine-Stand | Flags (`d / w / spf`) | **`tg struct`** (`verify` Med / Mean, `w=6` Med) | **`tg conv`** (`verify` Med / Mean) | **`tg prose`** (`verify` Med / Mean) | `pp16384` | **WikiText KLD-100** (`top-1`) | VRAM-Slots (GPU0/GPU1) & Spill |
|---|---|---:|---:|---:|---:|---:|---|
| `UD-Q2_K_XL` (`r15`, `174 GiB` Exp.) | `d64 / w15 / —` | `83,2 t/s` | `44,5 t/s` | `46,2 t/s` | `1.712 t/s` | `0,1496` (`88,58 %`) | `18,3 GiB` Spill |
| `UD-IQ2_XXS` (`r15`, `161,4 GiB`) | `d64 / w15 / —` | `92,2–93,5 t/s` (`61,4 ms`, `w=6: 60,6 ms`) | `56,5 t/s` | `54,6 t/s` | **`1.875 t/s`** | `0,2408` (`85,70 %`) | `34 / 49` · `0 %` Spill |
| `STQ-Hot173` Baseline *(vor Perf-Paket)* | `d64 / w15 / spf=0` | `30,2 t/s` | `19,4 t/s` | `18,9 t/s` | `1.213 t/s` | `0,1816` (`87,75 %`) | `0 %` Spill |
| `STQ-Hot173` Step 2+3 (`8fdcff8c2`) | `d64 / w15 / spf=0` | `63,8 t/s` | `31,6 t/s` | `34,2 t/s` | `1.302 t/s` | `0,1816` (`87,75 %`) | `0 %` Spill |
| `STQ-Hot173` Hebel 1–4 (`567a76ef2`) | `d32 / w22 / spf=0` | `89,1 t/s` | `40,1 t/s` | `43,1 t/s` | `1.629 t/s` | `0,1816` *(20 Ch.: `0,1918`)* | `41 / 40` · `0 %` Spill |
| `STQ-Hot173` Hebel 5 (`e762fe26d`) | `d32 / w22 / spf=4` | `98,5 t/s` | `42,8 t/s` | `44,1 t/s` | `1.629 t/s` | `0,1816` *(20 Ch.: `0,1900`)* | `41 / 40` · `0 %` Spill |
| `STQ-FullLoopCoda` pre-CUDA (`0828ad3c5`) | `d32 / w22 / spf=4` | `98,4 t/s` (`58,10 / 59,78 ms`, `w=6: 56,35 ms`) | `44,0 t/s` (`43,48 / 46,43 ms`) | `47,5 t/s` (`35,11 / 36,70 ms`) | `1.549 t/s` | — | `41 / 40` · `0 %` Spill |
| `STQ-FullLoopCoda` `fe53d51f8` / `r16-stq` | `d32 / w22 / spf=4` | `100,1 t/s` (`57,82 / 59,18 ms`, `w=6: 55,96 ms`) | `47,0 t/s` (`40,92 / 44,60 ms`) | `48,1 t/s` (`33,42 / 34,56 ms`) | `1.559–1.597 t/s` | **`0,15114`** (`88,74 %`) | `41 / 40` · `0 %` Spill |
| `STQ-FullLoopCoda` `r17-stq` (`3cb7621b8`) | `d32 / w22 / spf=4` | *(gleiche Config wie `r16`)* (`57,76 / 58,90 ms`, `w=6: 55,70 ms`) | (`37,47 / 39,80 ms`) | (`30,86 / 32,68 ms`) | — | **`0,15114`** (`0 Δ`) | `49 / 45` · `0 %` Spill |
| `STQ-FullLoopCoda` `r17-stq` (`3cb7621b8`) | `d32 / w20 / spf=8` | `106,5 t/s` (`54,19 / 55,43 ms`, `w=6: 52,70 ms`) | **`54,3 t/s`** (`37,42 / 39,82 ms`) | `51,7 t/s` (`29,61 / 31,44 ms`) | **`1.610 t/s`** | **`0,15114`** (`0 Δ`) | `48 / 45` · `0 %` Spill |
| `STQ-FullLoopCoda` Welle 1 (`50e3f5a0a`) | `d32 / w20 / spf=8` | (`52,92 / 54,70 ms`, **`w=6: 51,49 ms`**) | (**`34,04 / 37,24 ms`**) | (**`28,86 / 30,13 ms`**) | — | **`0,15114`** (`0 Δ`) | `48 / 45` · `0 %` Spill |
| **`STQ-FullLoopCoda` `r18-stq` (`8b799811d`)** | **`d32 / w20 / spf=8`** | **`106,7–109,2 t/s`** (**`52,79 / 54,03 ms`**, `w=6: 51,5–52,1 ms`) | **`52,8–54,3 t/s`** (**`36,43 / 38,37 ms`**) | **`52,5 t/s`** (**`29,83 / 31,00 ms`**) | `1.588 t/s` | **`0,15114`** (`0 Δ`, 20 Ch.: `0,13837`) | **`48 / 45`** · `0 %` Spill |
| **`STQ-1.75bpw-Q8Trunk` `r18-stq` (`8b799811d`, `121 GiB`)** | **`d32 / w20 / spf=8`** | **`130,9 t/s`** (**`43,02 / 44,50 ms`**, `w=6: 41,70 ms`) | **`62,1 t/s`** (**`31,08 / 32,74 ms`**) | **`60,2 t/s`** (**`26,41 / 27,43 ms`**) | **`1.979 t/s`** | *(20 Ch.: **`0,21689`**, `p99 3,19`, `top-1 88,20 %`)* | **`69 / 48`** · `0 %` Spill |

*Hinweis zu `r18-stq` `TIER final` im `basalt-bench`-Lauf (`stq-fullloopcoda-r18-final-w20-spf8`): GPU 0 `76,8 % VRAM / 10,8 % bus / 12,4 % CPU` (`52.518` Promotions, `bus 57%/49%`), GPU 1 `72,0 % VRAM / 16,5 % bus / 11,5 % CPU` (`76.240` Promotions, `bus 66%/64%`).*

### 3.2 Produktiver `Looped T=2`-Vergleich (`r5a-000250`, `ω=0,25`, `262K` Kontext)

| Stand (`262K` Kontext, `Looped T=2`) | CLI `prompt_cpp.tok` (`800 tok`, `--greedy`) | Short-Prompt TTFT & Lends | Live `:8005` `basalt serve` (C++20, `400–600 tok`) | VRAM-Hit (CLI GPU0/GPU1 · Live) | Promotions (CLI GPU0/GPU1) |
|---|---:|---:|---:|---|---:|
| **`UD-IQ2_XXS` auf `r15`** (`d64, w15`) | `76,20 ms/w` (`18,52 s` = `43,2 t/s`, `dl=3,45`) | `5,83 s` *(2,53 GiB Lend)* | `43,8 t/s` (`dl=2,5`, `57,1 ms/w`) | `69,8 / 54,3 %` · Live `69,8 %` | — |
| **`STQ-FullLoopCoda` `fe53d51f8` / `r16-stq`** (`d32, w22, spf=4`) | `101,79 ms/w` (`23,70 s` = `33,8 t/s`, `dl=3,55`) | `4,48 s` | `34,3 t/s` (`dl=2,4`, `69,8 ms/w`) | `60,8 / 52,5 %` · Live `76,0 %` | `3.344 / 2.872` *(Cache-Freeze!)* |
| **`STQ-FullLoopCoda` `r17-stq`** (`3cb7621b8`, `d32, w20, spf=8`) | `85,75 ms/w` (`18,65 s` = `42,9 t/s`, `dl=3,81`) | `4,18 s` *(1,35 GiB Lend)* | `48,2–48,8 t/s` *(Ans `51,7 t/s`, `dl=2,8–2,9`)* | `69,0 / 59,5 %` · Live `78,9–80,3 %` | `12.884 / 12.552` |
| `STQ-FullLoopCoda` Welle 1 (`50e3f5a0a`, `d32, w20, spf=8`) | `79,48 ms/w` (`20,38 s` @ `dl=3,25`) | `1,39 s` *(0 Lends)* | — | `70,5 / 61,2 %` | `14.950 / 15.041` |
| **`STQ-FullLoopCoda` `r18-stq`** (`8b799811d`, `d32, w20, spf=8`) | **`79,82 ms/w`** (`19,39 s` @ `dl=3,44`) | **`1,42 s`** (**`4,1×` schneller**, **`0` Lends**) | **`45,1 t/s`** @ `dl=2,6` (`57,6 ms/w`), ~**`50–52 t/s`** @ `dl=2,9–3,0` *(8,4K/5,2K Praxis-Session: `41,4 t/s` @ `dl=2,1`, `hit 83,6 %`)* | **`70,9 / 63,1 %`** · Live **`81,0–83,6 %`** | `13.932 / 13.451` |
| **`STQ-1.75bpw-Q8Trunk` `r18-stq`** (`r5a-000250`, `d32, w20, spf=8`) | **`69,27 ms/w`** (`16,72 s` = **`47,9 t/s`** @ `dl=3,46`) | **`1,16 s`** (**`5,0×` schneller**, **`0` Lends**) | — *(Speed-Profil; `r4bp`: `57,12 ms/w` @ `dl=2,24` = `37,2 t/s`, `hit 77,3/77,5 %`)* | **`70,0 / 68,2 %`** | `16.411 / 11.894` |

*Hinweis zu `dl` (mittlere Draft-Fensterlänge): Bei `basalt serve` mit Sampling (`T=0,7`) schwankt `tok/s` linear mit `dl` (`tok/s ≈ dl / (ms/w)`). Deshalb für Regressionsprüfungen immer **`ms/w`** (`verify_ms` pro Fenster, im CLI-`--greedy`-Test oder `draft.log`) als primäre Metrik heranziehen, nicht nur rohe `tok/s`!*

### 3.3 GPU-STQ-Mikrobenchmark ([bench_exl3_gpu.cpp](file:///home/florian/ai-stack/basalt-test/benchmarks/bench_exl3_gpu.cpp)) & KLD-20 Qualitäts-Gate

- **GPU-Mikrobench (`H=5120, FF=2048, ng=12`, RTX 5070 Ti `sm_120`, 100 % bit-exakt):**

| Kernel-Fall | `nc` (Tokens) | Welle 1 (`50e3f5a0a`) | **`r18-stq` (`8b799811d`, `NWARP=4`, `REG:64 / STACK:0`)** | Delta |
|---|---:|---:|---:|---:|
| `mixed(34..48)` | `1 / 2 / 4 / 6 / 8` | `253,8 / 261,6 / 267,8 / 357,5 / 396,6 µs` | **`242,5 / 249,2 / 264,9 / 340,3 / 372,9 µs`** | **`−4,5 %` bis `−6,0 %`** |
| `unif(36, KIND1)` | `2 / 6` | `240,8 / 331,4 µs` | **`211,8 / 289,7 µs`** | **`−12,0 %` / `−12,6 %`** |
| `unif(46, KIND2)` | `2 / 6` | `279,5 / 371,2 µs` | **`266,6 / 362,7 µs`** | **`−4,6 %` / `−2,3 %`** |

- **KLD-20 Qualitäts-Gate (`5.100` Rows vs. `dsv41-bf16-base.kld`, `T=1`):**
  - **Goldstandard (`fe53d51f8` = `r17-stq` = `r18-stq`, bit-exakt):** `KLD-20 mean = 0,13837`, `median = 0,00739`, `p99 = 1,8742`, `max = 8,8725`, `top-1 = 90,94 %`, `|dlogp| = 0,18229`.
  - **KLD-100 (`25.500` Rows):** `PPL = 2,7282 ± 0,0341` (Base `2,7314`, `ln(PPL/base) = −0,00117`), `KLD-100 mean = 0,15114`, `median = 0,02022`, `p99 = 1,8078`, `max = 8,8725`, `top-1 = 88,74 %`, `|dlogp| = 0,20953`.
  - **Abgelehntes Beispiel (`Welle 3B` `x.hi`-only):** `KLD-20 mean = 0,14078` (`+0,00241`), `p99 = 2,0715` (`+0,1973`), `max = 9,6327`, `top-1 = 90,86 %` (`−0,08 pp`) → **hart verworfen**.

### 3.4 Loop-Adapter-Evaluierung: `STQ-Hot173` (6 Arme) vs. `STQ-FullLoopCoda` (5 Arme, inkl. `T=3`)

*(Alle Arme auf beiden Packs: **`2/2` LCB v6** (`3714` Medium + `abc390_g` Hard), **`0` Caps**, **`0` Weird-Chars**, **`2/2` Agentic Tool-Use**; `Hot173` mit `d64, w15, spf=0`, `FullLoopCoda` auf `fe53d51f8` mit `d32, w22, spf=4`.)*

| Adapter (`T / ω`) | Pack | `tail_calib` `top-1` | `tail_calib` **`TAIL`** *(think / ans)* | `stress_raw_t10` *(T=1,0)* | `de_explain_t07` | LCB Ø Tokens | **LCB Wall-Time** |
|---|---|---:|---:|---|---|---:|---:|
| Stock (`T=1`) | `Hot173` | `90,94 %` | `0,44 %` (`1,28 / 0,02`) | `2048 t` `len` (`38,3 t/s`) | `stop` (`35,3 t/s`) | `12.983` | `566,2 s` |
| Stock (`T=1`) | **`FullLoopCoda`** | **`92,53 %`** | **`0,37 %`** (`1,49 / 0,02`) | `2048 t` `len` (`40,9 t/s`) | `stop` (`41,0 t/s`) | `9.550` | `338,1 s` |
| `r5a-000250` (`T=2, ω=0,25`) | `Hot173` | `91,76 %` | `0,55 %` (`1,78 / 0,02`) | `2048 t` `len` (`28,6 t/s`) | `stop` (`27,9 t/s`) | `8.846` | `512,3 s` |
| **`r5a-000250` (`T=2, ω=0,25`)** | **`FullLoopCoda`** | **`92,76 %`** | **`0,35 %`** (`1,36 / 0,04`) | `2048 t` `len` (`33,2 t/s`) | `stop` (`30,1 t/s`) | **`5.987`** | **`289,4 s` (−14,4 % vs. Stock!)** |
| `r5a-000250` (`T=3, ω=0,25`) | **`FullLoopCoda`** | `92,05 %` | **`0,34 %`** (`1,29 / 0,05`) | `2048 t` `len` (`26,5 t/s`) | `stop` (`25,4 t/s`) | `8.949` | `526,1 s` (`+81,8 %` vs. `T=2`) |
| `v41-000060` (`T=2, ω=0,0`) | `Hot173` | `90,69 %` | `0,44 %` (`1,42 / 0,05`) | `2048 t` `len` (`28,6 t/s`) | `stop` (`28,0 t/s`) | `8.268` | `465,5 s` |
| `v41-000060` (`T=2, ω=0,0`) | **`FullLoopCoda`** | `92,27 %` | **`0,37 %`** (`1,46 / 0,05`) | `2048 t` `len` (`34,9 t/s`) | `stop` (`32,5 t/s`) | `9.563` | `437,5 s` |
| `r4bp-000200` (`T=2, ω=0,25`) | `Hot173` | `89,00 %` | `0,69 %` (`4,84 / 0,29`) | **`928 t` `stop`!** (`25,0 t/s`) | `stop` (`26,6 t/s`) | `8.479` | `484,6 s` |
| `r4bp-000200` (`T=2, ω=0,25`) | **`FullLoopCoda`** | `89,74 %` | `0,76 %` (`2,86 / 0,40`) | **`1291 t` `stop`!** (`29,7 t/s`) | `stop` (`31,2 t/s`) | `9.549` | `437,4 s` |
| `r4bp-000200` (`T=3, ω=0,25`) | `Hot173` | `88,13 %` | `0,82 %` (`3,83 / 0,52`) | **`1120 t` `stop`** (`23,2 t/s`) | `stop` (`23,0 t/s`) | `8.148` | `559,6 s` |
| `r5a-250-clean` (`T=2, ω=0,25`) | `Hot173` | `91,30 %` | `0,63 %` (`2,30 / 0,04`) | `2048 t` `len` (`31,2 t/s`) | `stop` (`30,1 t/s`) | `9.496` | `550,9 s` |

* **Fazit Adapter-Auswahl:** `STQ-FullLoopCoda + r5a-000250 (T=2, ω=0,25)` ist der klare Alltags-Sieger (`TAIL 0,35 %`, sauberer als Stock `0,37 %`, `top-1 = 92,76 %`, `−14,4 %` kürzere LCB-Wall-Time als Stock). `T=3` ist auf `FullLoopCoda` driftfrei (`TAIL 0,34 %`), kostet aber `+81,8 %` Wall-Time (nur optional für einzelne Ultra-Hard-Aufgaben). `r4bp-000200` bleibt beste Alternative bei `T=1,0`, `v41-000060` die konservativste Option ohne LoopCD.

### 3.5 Direktvergleich: `UD-IQ2_XXS` vs. `STQ-FullLoopCoda` vs. `STQ-1.75bpw-Q8Trunk` *(Speed-Profil, `r18-stq`)*

- **Speed-Profil-Pack:** `/run/media/florian/SSD2TB/temp/DeepSeek-V4.1-Flash-1017-STQ-1.75bpw-Q8Trunk.basalt` (`254,09 GiB` Disk auf `WD_BLACK SN770`, **`121,0 GiB`** aktiv = `111,38 GiB` `STQ-1.75bpw` Rev. 2.0 Experten + `Q8_0`-Trunk / `Q6_K`-`lm_head` / `F32`-Router / `Q8_0`-DSpark / `Q5_K`-Engram; `14/14` Sektionen SHA-256 `ok`, `min_cos = 1.000000`, `max_bias = 0.00e+00`).

| Metrik (`2× RTX 5070 Ti`, Split, `r18-stq` `w=20, spf=8`) | `UD-IQ2_XXS` (`r15`) | **`STQ-FullLoopCoda` (`r18-stq`)** | **`STQ-1.75bpw-Q8Trunk` (`r18-stq`)** | Einordnung (`1.75` vs. `FullLoopCoda` / `IQ2`) |
|---|---:|---:|---:|---|
| **Aktiver Speicher (RAM+VRAM)** | `161,4 GiB` | `145,6 GiB` | **`121,0 GiB`** *(lädt in `32 s`)* | **`−24,6 GiB`** vs. FLC · **`−40,4 GiB`** vs. IQ2 |
| **VRAM-Slots/Layer (GPU 0 / GPU 1)** | `34 / 49` | `48 / 45` | **`69 / 48`** (`hit 78,4 / 83,7 %`) | **`+21 / +3` Slots** vs. FLC |
| **Stock `tg struct`** (`w=6` Med) | `92–93,5 t/s` (`60,6 ms`) | `106,7–109,2 t/s` (`51,5–52,1 ms`) | **`130,9 t/s`** (**`41,70 ms`**, Med `43,02`) | **`+22 %`** vs. FLC · **`+41 %`** vs. IQ2 |
| **Stock `tg conv`** (`verify` Med/Mean) | `56,5 t/s` | `52,8–54,3 t/s` (`36,4 / 38,4 ms`) | **`62,1 t/s`** (`31,08 / 32,74 ms`) | **`+14–18 %`** vs. FLC · **`+10 %`** vs. IQ2 |
| **Stock `tg prose`** (`verify` Med/Mean) | `54,6 t/s` | `52,5 t/s` (`29,8 / 31,0 ms`) | **`60,2 t/s`** (`26,41 / 27,43 ms`) | **`+15 %`** vs. FLC · **`+10 %`** vs. IQ2 |
| **Stock `pp16384`** | `1.875 t/s` | `1.588 t/s` | **`1.979 t/s`** (`1.961` wall) | **`+25 %`** vs. FLC · **`+5,5 %`** vs. IQ2! |
| **Looped `T=2` CLI** (`r5a-000250`, `262K`) | `76,20 ms/w` (`43,2 t/s`, `5,83 s` TTFT) | `79,82 ms/w` (`41,3 t/s`, `1,42 s` TTFT) | **`69,27 ms/w`** (**`47,9 t/s`**, **`1,16 s` TTFT**, `0` Lends) | **`+15 %`** vs. FLC · **`+10 %`** vs. IQ2 (`5×` TTFT!) |
| **Looped `T=2` CLI** (`r4bp-000200` QAT) | — | — | `57,12 ms/w` (`37,2 t/s` @ `dl=2,24`, `hit 77,3/77,5 %`) | extrem schnelles Verify, aber kleineres `dl` (`2,24` vs. `3,46`) |
| **Qualität `KLD-20`** (`5.100` Rows vs. BF16) | *(100 Ch.: `0,2408`, `p99 2,53`, `top-1 85,5 %`)* | **`0,13837`** (`p99 1,87`, **`top-1 90,94 %`**, 100 Ch.: **`0,1511`**) | **`0,21689`** (`p99 3,19`, `max 12,38`, `top-1 88,20 %`) | schlägt `IQ2_XXS`, klar unter `FullLoopCoda` (`Q2_K_XL`-Klasse) |

* **Einordnung:** `STQ-1.75bpw-Q8Trunk` schlägt `UD-IQ2_XXS` in **jeder** einzelnen Disziplin (`−40,4 GiB`, besserer KLD, `+2,7 pp` `top-1`, `+41 %` `tg struct`, `+5,5 %` `pp16384`, `+10 %` Looped `T=2`, `5×` TTFT). Gegenüber `STQ-FullLoopCoda` bildet es das schnelle Speed-Profil (`+15–25 %` Speed, `−24,6 GiB`), während `FullLoopCoda` mit **−36,2 % weniger KLD** und **−41 % kleinerem `p99`-Tail** der Qualitäts- & Looped-Goldstandard bleibt. Logs: [stq-175-q8trunk-kld20](file:///home/florian/ai-stack/basalt-test/logs/stq-175-q8trunk-kld20), [stq-175-q8trunk-r18-w20-spf8](file:///home/florian/ai-stack/basalt-test/logs/stq-175-q8trunk-r18-w20-spf8), [stq-175-q8trunk-looped](file:///home/florian/ai-stack/basalt-test/logs/stq-175-q8trunk-looped).

---

## 4. Was FUNKTIONIERT hat — Alle wirksamen Optimierungen (`feat/stq-loop-integration`, strikt lokal)

### Phase A — Basis-STQ & Hebel 1–5 (`r16-stq`, `30,2 → 100,1 t/s` `tg struct`)

| Commit | Kernmaßnahme | Verifizierte Wirkung |
|---|---|---|
| `4ac7a2290` / `8fdcff8c2` | **Stufe 1+2 + Opt 1–3:** 21 `PAIR1`-Raten (`192..212`), `experts.layout` v8 + Compact-All-in-RAM (`-61,6 GiB`), Pure-Int AVX2/VNNI `PAIR1`-Kernel, Blackwell `__hadd2`/`__hmul2`, async v8 `ExpertPool`, 3-Stage-STQ-Prefill (`routed_stq`), Clamped SwiGLU (`10.0f`). | `tg struct`: `30,2 → 63,8 t/s`, `pp16384`: `1.213 → 1.302 t/s`, `0 %` Spill. |
| `b1ccd7904`..`1ef481e47` | **Thinking-Stagnation-Guards:** `--thinking-max-codeblocks` & `--thinking-repeat-chars` (opt-in, skaliertes Fenster, Reset bei Reasoning-Exit). | Beendet Endlos-Think-Loops sauber ohne Qualitätsverlust. |
| `567a76ef2` | **Hebel 1–4:** 2-Klassen-v8-VRAM-Cache (`41/40` Slots), byte-bewusstes PCIe/CPU-Routing, bit-exaktes AVX2 `half_signed_i16`, `32`-Row-GU-Slices & feineres Work-Stealing (`16` Tasks/Thread). | `tg struct`: `63,8 → 89,1 t/s`, `pp16384`: `1.629 t/s`. |
| `e762fe26d` | **Hebel 5 (`--split-peer-fetch N`):** `run_fetched_direct_v8_exl3` + byte-zeit-balanciertes Dual-Link-PCIe über die Partner-GPU (`43,4 GB/s` kombiniert). | `tg struct`: `89,1 → 98,5 t/s` (`Hot173`). |
| `0828ad3c5` | **CPU `AVX-512` Pure-Integer + ZMM VNNI (`stq_pair_avx512.cpp`):** `576× vpdpwssd`, `64× vprold`, `0× vcvtph2ps`, `0` Stack-Spills, `0` AVX-512-Leaks (`check_isa_isolation.py`). | Bereit für HP Z4 Xeon W (unmittelbarer AVX-512-VNNI-Pfad). |
| `fe53d51f8` | **CUDA-Kernel-Redesign (`exl3_kernels.cu`):** Warp-Shuffle-`fwht128` (`14 → 4` Barrieren), PAIR1-L2-Prefetch-Fix, Single-Dispatch Multi-Rate `exl3_pair_rows_v8_kernel` (`REG: 63`, `STACK: 0`, `−43 %` Launches/Fenster, `BIT-EXACT ok`). | `FullLoopCoda`: `98,4 → 100,1 t/s` (`tg conv` `44,0 → 47,0 t/s`). |
| `7820aba05` | **`ModelDesc::state_identity` (1:1 zu PR `#1439`):** Isoliert Disk-Conversation-Cache nach kanonischem Loop-Adapter-Fingerprint + `passes` + `LoopCD` (`0,0 %` Runtime-Overhead). | Verhindert Stock↔Looped-Cache-Kontamination vollständig. |

### Phase B — Tiefenoptimierung `r17-stq` & `r18-stq` (`100,1 → 106,7–109,2 t/s` Stock, `101,8 → 79,82 ms/w` Looped `T=2`)

| # | Commit | Betroffene Dateien | Mechanismus | Verifizierte Wirkung |
|---:|---|---|---|---|
| 1 | `01b0799e9` | `src/kernels/cpu/stq_pair_avx2.cpp` | **21-Op Pure-Int `PAIR1`-Decode (AVX2/VNNI):** Ersetzt die alte F16C/LUT-Mischung durch bit-exakte 21-Instruction-Integer-Extraktion inkl. `half_signed_from_raw` direkt vor `vpdpwssd`. | **`−20,4 %`** im CPU-Mikrobench bei `nt=1`, **100 % bit-exakt** über alle 21 Raten (`0` Failures). |
| 2 | `847cd4629` | `deepseek41/{model.cpp,ops_kernels.cpp,session.cpp,prefill_plan.hpp}` | **Paket-1-VRAM-Fixes + `fetch_scratch = 0`:** Stellt VRAM-Accounting-Fixes für Looped `T=2` wieder her und schaltet `fetch_scratch = 20` ab, sodass warme 2nd-Hit-Misses (`lk.again`) sofort im VRAM-Tier aufgenommen werden statt am `kAdmitMargin=2`-Gate einzufrieren (spart zusätzlich `508 MiB` VRAM). | **`+18 ms/w`** Gewinn im Looped `T=2` (Promotions `~3k → ~13k`, Hit-Rate `+8 pp`). |
| 3 | `830bc2d1a` | `include/basalt/core/expert_tier.hpp`, `src/core/expert_tier.cpp`, `tests/core/expert_tier_test.cpp` | **3-Klassen-v8-VRAM-Slots + rationales VMM-Interleave + BFS-`keep_hottest`:** Statt 2 grober Größenklassen nutzt der v8-VRAM-Tier feingranulare 3-Klassen-Pools (`41/40 → 48/45` Slots/Layer!) mit proportionalem VMM-Interleave und fairer BFS-Selektion beim Lend. | **`−5,6 ms/w`** im Looped `T=2`, **`+7` / `+5` VRAM-Slots/Layer** auf GPU 0 / GPU 1. |
| 4 | `ab6dd4a1b` | `exl3_cpu.{hpp,cpp}`, `exl3_avx2.cpp`, `pool.{hpp,cpp}` | **`stq_prep_avx2` + paralleles Cross-Expert-Prep + ausgerichtetes Granularitäts-Slicing:** Vektorisiert `stq_prep` in AVX2, parallelisiert die Aktivierungsvorbereitung über alle CPU-Experten hinweg und richtet Slice-Grenzen sauber an 16er-Bändern aus. | Reduziert CPU-Barrier-Tail und synchronisiert den DDR5-Offload-Pfad sauber mit dem PCIe-Transfer. |
| 5 | `3cb7621b8` | `src/kernels/cpu/stq_pair_avx512.cpp` | **AVX-512-Port der `r17`-Speedups (für HP Z4 Xeon W):** 6-Op `half_signed_from_raw`, `ROT=3`-Fold (spart `vprold`-Latenz bei `rot=19`) und `NT <= 2` Split-Half-Pfad. | `0` AVX-512-Leaks (`check_isa_isolation.py`), bit-exakt — sofort aktiv auf der HP Z4. |
| 6 | `50e3f5a0a` | `exl3_kernels.cu`, `expert_tier.cpp`, `session.cpp` | **Welle 1 (CUDA + Tier + Short-Prompt):** `n_active >= 1` holt 100 % aller Single-Bucket-`PAIR1`-Aufrufe in den 63-Reg-Kernel `exl3_pair_rows_v8_kernel` (weg vom 97-Reg-Fallback); `float4`-vektorisiertes `exl3_copy_f4_kernel`; stetiges `reclaim()`; `kStepTailTokens = 128` (Prompts `< 128` Tokens laufen direkt im Decode-Window ohne KV-Lend). | Stock `tg struct` `54,2 → 52,9 ms/w` (`w=6: 51,49 ms`), Looped `T=2` `85,75 → 79,48 ms/w`, **Short-Prompt TTFT `4,18 → 1,39 s` (`0` Lends)**. |
| 7 | `8b799811d` | `exl3_kernels.cu`, `expert_tier.cpp` | **Welle 3C (CUDA `NWARP=4` + SM-12.0-SASS-Bereinigung + HP-Z4-Reclaim-Guard):** `NWARP = 4` (32 Warps/SM, `REG: 64 / STACK: 0`), `rot = 19 → 3` Half-Swap, `(v >> pos) & 0xffffu` statt PTX `bfe.u32` (eliminiert 40 `SGXT` & 88 `PRMT`), spätes `s0/s1`-Laden (`STACK: 0`), race-freier Barrier-Guard, `homes_.main == 0` Guard in `reclaim_keep_free()` für HP Z4. | **GPU-Mikrobench `−4,7 %` bis `−12,6 %`**, **100 % bit-exakt** (`0,0000` KLD-Delta), HP-Z4- & `token_ == 0`-sicher. |

**Plus Config-Tuning (entscheidender Multiplikator):**
- **`--pool-workers 20`** statt `22` auf 24-Core Core Ultra 7 270K Plus (eliminiert Linux-CFS-Preemption-Spikes) + **`--split-peer-fetch 8`** statt `4` (öffnet Dual-Link-PCIe voll für `w=6`, kostet nur 1 Slot/Layer auf GPU 0) → allein `+6,4 t/s` auf `tg struct` (`100,1 → 106,5 t/s`)!

---

## 5. Anti-Regressions-Katalog — Was NICHT funktioniert hat (und strikt verworfen wurde)

> **Regel:** Keinen dieser 12 Ansätze erneut implementieren, bevor sich nicht die Hardware- oder Code-Rahmenbedingung grundlegend geändert hat!

| # | Verworfener Ansatz | Gemessenes Ergebnis | Technische Ursache / Fehlersignatur |
|---:|---|---|---|
| 1 | **CPU 256-KiB `vpgatherdd`-LUT** (AVX2) | **`+23 %` langsamer** als Pure-Int AVX2-Decode | Spült den L1d-Cache pro Kachel durch zufällige Gather-Zugriffe; Pure-Int (`01b0799e9`) skaliert vollständig in Registern. |
| 2 | **CPU F16C + FMA Prototyp** | Langsamer als `vpdpwssd` + **brach Batch-Invarianz** | F16C-Konvertierung + FP32-FMA hat niedrigeren Durchsatz als Int16-VNNI (`vpdpwssd`) und verändert Rundungsreihenfolge je Batchgröße. |
| 3 | **CPU `split_s01` bei `NT <= 4`** | **`+9 %` langsamer** bei `nt=4` | Registerdruck und doppelte Kontrollpfade überwiegen ab `nt=3`; lohnt sich ausschließlich bei **`NT <= 2`** (so in `3cb7621b8` begrenzt). |
| 4 | **`fetch_scratch = 20` + `kAdmitMargin = 2` im Critical Path** | **`+18 ms/w` langsamer** im Looped `T=2` (`101,8` vs. `85,7 ms/w`), verschwendete `508 MiB` VRAM | Fror den VRAM-LRU-Cache fast vollständig ein (`~3k` statt `~13k` Promotions im CLI; `~9k` statt `~78k` in `basalt-bench`), weil 2nd-Hit-Misses (`lk.again`) in den Scratch umgeleitet wurden statt promoviert zu werden. |
| 5 | **Heat-Directed Split Fetch (`s3a`)** | **`+3,8` bis `+7,95 ms/w` langsamer** trotz `+0,9 pp` VRAM-Hit | Routete die heißesten (größten `14,8 MiB`, höchsten `nt`) Misses alle auf die Main-GPU → überlastete Main-PCIe + Main-Compute, während die Partner-GPU hungerte. |
| 6 | **Sublineare Cost-Aware `layer_weights` `(passes/avg_bytes)^0.63` (`s3b`)** | Card-1-VRAM-Hit fiel **`−1,3 pp`** (`70,4 → 69,1 %`) | Die geloopten Core-Layer `L24–35` laufen 2 echte, unterschiedliche Hidden-States pro Token und brauchen tatsächlich das volle `2×`-Gewicht (`53` Slots). |
| 7a | **Welle 2a — Cold-Miss Partner-Scratch (`has_peer_scratch`) mit `earns_slot()` (`kAdmitMargin=2`)** | Stock `tg struct` brach auf **`98,8 t/s`** (`57,85 / 59,01 ms`) ein, Looped `T=2` auf **`104,63 ms/w`** (`hit 64,0 / 57,3 %`) | Reaktivierte exakt denselben Cache-Freeze wie #4 (`promoted` fiel von `78k` auf `9,9k`!). |
| 7b | **Welle 2b — `kAdmitMargin = 0` global** (+ `spf=12`) | Stock `tg struct` brach auf **`99,2 t/s`** (`57,63 / 59,20 ms`) ein (`−10 t/s` vs. Welle 1!); `spf=12` kostete zusätzlich 1 Slot/Layer auf GPU 1 (`45 → 44`) | Ohne `kAdmitMargin = 2` im Hintergrund-`promote()` explodierten die Promotions (`78k → 120,7k`), was den LRU-Cache durch Cold-One-Hit-Wonder zertrümmerte und PCIe verstopfte. |
| 8 | **Welle 3A — Unskaliertes `pair_bits` (Auslagern von `× 4096.0h`) + `kSub=2`** | Bit-exakt (`2,590e-06`), aber **`+1,5–3,7 ms/w` langsamer** (Stock `54,46 / 56,03 ms`, Looped `T=2` `83,15 ms/w`) + `STACK: 40` Spill | ~25 % der unskalierten `PAIR1`-Hälften haben Exponent `e=0` (FP16-Subnormal) → triggert den **SM-12.0-Hardware-Subnormal-Slowpath** in `HMMA.16816.F32`! |
| 9 | **Welle 3D — Pair-Major 2-Band-per-Block auf GPU** | `nc=6`: `340 → 383 µs` (`+12,6 %`), `nc=8`: `373 → 444 µs` (`+19,0 %`) | `STACK: 16` Local-Spill + halbierte Grid-Parallelität auf Blackwell-SMs. |
| 10 | **Welle 3E — `fwht128_pair` in `exl3_mid_kernel`** | Innerhalb des Messrauschens (`±0,5 µs`) | `exl3_mid` ist Global-Memory-Bandbreiten-limitiert, nicht Barrier-limitiert. |
| 11 | **Welle 3B — 1-Pass-FP16 `x.hi`-only für `PAIR1` (`nc=1..8`)** | Mikrobench **`−30 %` (`nc=6`) / `−33 %` (`nc=8`)**, aber **End-to-End nur `−0,7 ms/w`** (`51,49 → 50,78 ms`) und **KLD-20-Regression `0,13837 → 0,14078`** (`p99: 1,874 → 2,072`, `max: 8,87 → 9,63`) | **Am KLD-20-Qualitäts-Gate gescheitert** + bewies gleichzeitig die Hardware-Overlap-Wand (30 % weniger GPU-Kernelzeit spart im Gesamtsystem kaum 1 %). |
| 12 | **`exl3_rows_kernel` `__launch_bounds__` Min-Blocks-Cap** | `pp16384` fiel um `~30 t/s` | Erzeugte `STACK: 8` Local-Spills bei `kind=1`-Raten (`24/38/40`) im Prefill-Small-Row-Pfad; im Decode wird `exl3_rows_kernel` für `PAIR1` ohnehin nicht mehr aufgerufen (`n_active >= 1`). |

---

## 6. Hardware- & Architektur-Learnings

1. **Linux-CFS-Preemption auf 24-Core Intel Core Ultra 7 270K Plus (`w=20` vs. `w=22`):**
   - `pool-workers = 22` bedeutet `23` busy-spinning Threads (22 Worker + Host). Auf 24 Kernen bleibt nur 1 Kern für 2× CUDA-Treiber-Threads + Linux-Kernel → massive `p90/p95`-Barrier-Spikes (`2.874 µs` vs. `1.456 µs` im Mikrobench; `w=6` `p95` in `tg struct`: `67,2 → 60,1 ms`).
   - **Regel für 24-Core-Hosts:** Für STQ-DeepSeek **`--pool-workers 20`** verwenden (lässt 3 Kerne Luft für 2× CUDA + OS). Für nicht-STQ-Modelle (Qwen3.8/Hy4/ERNIE) bleibt der globale Default `pool-affinity: auto`, `pool-workers: 15` optimal.
2. **Dual-Link `--split-peer-fetch 8` Sweet-Spot:**
   - `spf=4` drosselt große Spec-Windows (`w=6`) über PCIe; `spf=8` kostet nur 1 Slot/Layer auf GPU 0 (`49 → 48`) und hebt `tg struct` gemeinsam mit `w=20` um `+6,4 t/s`. `spf=12` kostet unnötig VRAM auf GPU 1 (`45 → 44`) ohne Netto-Gewinn.
3. **Asymmetrie zwischen Critical-Path-Admission und Background-`promote()`:**
   - Im Critical Path (`fetch_impl`) müssen 2nd-Hit-Misses (`lk.again`) **sofort ohne `admit_margin`** in den VRAM-Tier aufgenommen werden (`fetch_scratch = 0`).
   - Im Hintergrund-`promote()` **muss `kAdmitMargin = 2` erhalten bleiben** — sonst spülen kalte 1-Hit-Experten den heißen LRU-Cache leer (`78k → 121k` Promotions, `−10 t/s` Stock).
4. **SM 12.0 Tensor-Core (`HMMA.16816.F32`) FP16-Subnormal-Slowpath:**
   - Gewichte **immer normalisiert (`× 4096.0h`)** in `HMMA` einspeisen! Ein scheinbar kostenloses Auslagern des Potenz-von-2-Faktors aus `pair_bits` ist numerisch zwar bit-exakt, füttert aber ~25 % FP16-Subnormals in die Blackwell-Tensor-Cores und bremst spürbar.
5. **SM 12.0 `bfe.u32`-Emulation vermeiden:**
   - Inline-PTX `bfe.u32` mit Laufzeit-Shift wird auf Blackwell in 4 Instruktionen (`2× PRMT + SHF.R + SGXT`) übersetzt. Einfaches `(v >> pos) & 0xffffu` kompiliert zu 2 Instruktionen (`SHF.R + LOP3`) und entfernt 40 `SGXT` + 88 `PRMT` aus der heißen Schleife.
6. **Hardware-Overlap-Wand auf dem Home-Rig (wichtigste Erkenntnis für künftige Tuning-Ideen!):**
   - Selbst ein `−30 %`-GPU-Kernel-Speedup (`−4,3 ms/w` isoliert im Mikrobench bei `Welle 3B`) brachte im End-to-End-`tg struct` nur **`−0,7 ms/w`** (`51,49 → 50,78 ms`).
   - **Bedeutung:** Auf dem Home-Rig (`2× RTX 5070 Ti` + DDR5) ist GPU-STQ-Compute mit `r18-stq` **nahezu vollständig hinter PCIe-H2D und DDR5-CPU-Offload versteckt**. Weitere reine GPU-Mikro-Optimierungen bringen dort `< 1 %`; nennenswerte Sprünge kommen erst durch mehr VRAM (z. B. **HP Z4** `2× 32 GB`) oder schnellere DDR5-/PCIe-Hardware.
7. **HP-Z4-Readiness (`2× RTX PRO 4500 32 GB + 128 GiB RAM + Xeon W AVX-512`):**
   - `FullLoopCoda` passt mit `~40 GiB` VRAM-Homes + `~96 GiB` Compact-RAM-Homes spillfrei in die Z4 (`~15 GiB` Puffer).
   - Commit `8b799811d` fixiert den `reclaim_keep_free()`-Guard (`homes_.main == 0`), damit VRAM-Homes auf der 32-GB-Z4 bei `reclaim()` niemals fälschlich angetastet werden.
   - Commit `3cb7621b8` bringt alle `r17`-Pure-Int-VNNI-Optimierungen direkt in den AVX-512-Kernel (`stq_pair_avx512.cpp`). **Auf der Z4 unbedingt nach dem ersten Build ausführen:** `./build/stq_pair1_parity` (verifiziert den echten AVX-512-Pfad gegen Scalar & AVX2 auf echter Xeon-W-Hardware!).

---

## 7. Reproduzierbares Benchmark-Kochbuch (Regressions-Check-Protokoll)

> **Wichtig vor jedem GPU-Benchmark:** Der produktive `basalt`-Container auf `:8005` belegt beide GPUs. Vor Benchmark-Läufen sauber pausieren (`docker stop basalt`) und danach wieder starten (`docker start basalt`)! Niemals `strata4` oder `strata3-backup` anfassen.

### Schritt 0 — Vorbereitung & Image-Auswahl

```bash
# Laufenden :8005-Server für exklusive GPU-Messungen pausieren:
docker stop basalt

# Prüfen, dass beide GPUs leer sind (< 200 MiB VRAM):
nvidia-smi --query-gpu=index,name,memory.used,power.draw,temperature.gpu --format=csv

# Variablen für alle folgenden Tests:
REPO=/home/florian/ai-stack/basalt-test/src/basalt-stq-loop
MODELS=/home/florian/ai-stack/basalt-test/models
DATA=/home/florian/ai-stack/basalt-test/data
LOGS=/home/florian/ai-stack/basalt-test/logs
BENCH=/home/florian/ai-stack/basalt-test/benchmarks
# Optional für Container-Binary statt lokalem /src/bin:
# IMG=basalt-test:main-split-r18-stq (Binaries liegen dort unter /opt/basalt/bin/)
```

### Schritt 1 — Stock `T=1` `basalt-bench` (Primärer Regressions-Test, ~6–8 Min.)

Exakt derselbe Aufruf wie für alle Referenzzeilen in Abschnitt 3.1:

```bash
TAG="stq-fullloopcoda-recheck-$(date +%Y%m%d-%H%M)"
mkdir -p "$LOGS/$TAG"
docker run --rm --gpus all --ipc host \
  --cap-add IPC_LOCK --cap-add SYS_RAWIO \
  --ulimit memlock=-1:-1 \
  -v "$REPO:/src:ro" -v "$MODELS:/models:ro" -v "$LOGS:/logs" -w /src \
  strata3-base:proven \
  /src/bin/basalt-bench \
  --model /models/DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.basalt \
  --gpu 1,0 --gpu-mode split \
  -p 16384 -t conv,struct,prose --seed 1 \
  --logs "/logs/$TAG" \
  -- --kv fp8 --spec 8 --draft-experts 32 --pool-workers 20 --vram-reserve-mib 256 --split-peer-fetch 8
```

**Auswertung der `draft.log`-Fensterlatenzen (`verify` Med/Mean + `w=6` p50/p90) & Tier-Statistik:**

```bash
python3 - "$LOGS/$TAG" <<'PY'
import pathlib, statistics, sys
d = pathlib.Path(sys.argv[1])
secs, cur = [], []
for ln in (d / "draft.log").read_text().splitlines():
    if ln.startswith("R "):
        if cur: secs.append(cur); cur = []
    elif ln.startswith("W "):
        ps = ln.split()
        cur.append((int(ps[1]), int(ps[2]), float(ps[5]), float(ps[6])))
if cur: secs.append(cur)
for nm, sc in zip(["conv", "struct", "prose"], secs):
    w6 = sorted(x[2] for x in sc if x[0] == 6)
    w6s = f" | w=6 p50={w6[len(w6)//2]:.2f} p90={w6[int(len(w6)*0.9)]:.2f} mean={statistics.mean(w6):.2f} ms" if w6 else ""
    print(f"{nm:6s}: n={len(sc):4d} verify_med={statistics.median(x[2] for x in sc):5.2f} mean={statistics.mean(x[2] for x in sc):5.2f} ms{w6s}")
PY
grep -E "VRAM expert tier|lends |takes back|TIER final" "$LOGS/$TAG/engine.log"
```

*Sollwert (`r18-stq` Referenz):* `tg struct` **`106,7–109,2 t/s`** (`verify` Med `~52,8 ms`, Mean `~54,0 ms`, `w=6` Med `~51,5–52,1 ms`), `tg conv` **`52,8–54,3 t/s`** (`36,4 / 38,4 ms`), `tg prose` **`52,5 t/s`** (`29,8 / 31,0 ms`), `pp16384` **`~1.588 t/s`**, VRAM-Slots **`48 / 45`**, Promotions **`~52k / 76k`**, `0 %` Spill.

### Schritt 2 — Looped `T=2` CLI `--greedy` (`262K` Kontext, ~1,5 Min.)

Misst deterministisch (ohne Sampling-Drift) die echte Looped-`T=2`-Verify-Latenz, Short-Prompt-TTFT (`0` Lends) und VRAM-Hit-Rate gegen [prompt_cpp.tok](file:///home/florian/ai-stack/basalt-test/benchmarks/prompt_cpp.tok):

```bash
OUT="$LOGS/looped-t2-recheck-$(date +%Y%m%d-%H%M)"
docker run --rm --gpus all --ipc host \
  --cap-add IPC_LOCK --cap-add SYS_RAWIO \
  --ulimit memlock=-1:-1 \
  -v "$REPO:/src:ro" -v "$MODELS:/models:ro" -v "$BENCH:/bench:ro" -w /src \
  strata3-base:proven \
  /src/bin/basalt \
  --model /models/DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.basalt \
  --gpu 1,0 --gpu-mode split --max-context 262144 --kv fp8 --spec 8 \
  --draft-experts 32 --pool-workers 20 --vram-reserve-mib 256 --split-peer-fetch 8 \
  --loop-adapter /models/adapters/Looped-DeepSeek-V4.1-Flash/r5a-000250 \
  --loop-passes 2 --loop-cd-omega 0.25 \
  --tokens-file /bench/prompt_cpp.tok --max-new 800 --greedy \
  > "${OUT}.stdout" 2> "${OUT}.stderr"

grep -E "lends |prompt |windows |TIER final" "${OUT}.stderr" | tail -n 10
```

*Sollwert (`r18-stq` Referenz):* `prompt ~1.420 ms` (**`0` `lends`-Zeilen**!), `verify ~79,8 ms/window` (`800` Tokens in `~19,4 s` bei `dl ≈ 3,44`), `TIER final` **`~70,9 % / 63,1 %`** VRAM-Hit, `promoted ~13.9k / 13.5k`.

### Schritt 3 — Qualitäts-Gate (`KLD-20` ~3,5 Min. / `KLD-100` ~17 Min.)

Pflicht vor jedem Release, der Numerik, Quantisierung, Rounding oder Kernel-Reihenfolge anfasst:

```bash
KLD_CHUNKS=20   # oder 100 für Voll-Gate
KLD_DIR="$LOGS/stq-fullloopcoda-kld${KLD_CHUNKS}-$(date +%Y%m%d-%H%M)"
mkdir -p "$KLD_DIR"
docker run --rm --gpus all --ipc host \
  --cap-add IPC_LOCK --cap-add SYS_RAWIO \
  --ulimit memlock=-1:-1 \
  -v "$REPO:/src:ro" -v "$MODELS:/models:ro" -v "$DATA:/data:ro" \
  -v "$KLD_DIR:/logs" -w /src \
  strata3-base:proven \
  /src/bin/basalt-bench \
  --model /models/DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.basalt \
  --gpu 1,0 --gpu-mode split \
  --kld "$KLD_CHUNKS" --kld-base /data/kld-bases/dsv41-bf16-base.kld \
  --logs /logs \
  -- --kv fp8 --draft-experts 32 --pool-workers 20 --vram-reserve-mib 256 --split-peer-fetch 8
```

*Sollwert (0,0000 Δ bei bit-exakten Optimierungen):*
- `KLD-20` (`5.100` Rows): `mean = 0,13837`, `p99 = 1,8742`, `max = 8,8725`, `top-1 = 90,94 %`.
- `KLD-100` (`25.500` Rows): `PPL = 2,7282 ± 0,0341`, `mean = 0,15114`, `p99 = 1,8078`, `top-1 = 88,74 %`.

### Schritt 4 — GPU-STQ-Mikrobenchmark & Voll-Test-Suite (Parity + ISA-Isolation)

```bash
# 4a) Build + Parity + ISA-Isolation (~15 s):
docker run --rm --gpus all -v "$REPO:/src" -w /src strata3-base:proven bash -c '
set -euo pipefail
cmake --build build --target basalt basalt-bench basalt-probe basalt-vision exl3_gpu_parity stq_pair1_parity expert_tier_test prefill_plan_test -j20
python3 tools/check_isa_isolation.py build
./build/prefill_plan_test
./build/expert_tier_test | tail -n 3
./build/stq_pair1_parity | tail -n 3
./build/exl3_gpu_parity | grep -E "PAIR1 v8|worst grouped|PASS|FAIL"
'

# 4b) Isolierter GPU-STQ-Mikrobenchmark (~10 s):
docker run --rm --gpus all \
  -v "$REPO:/src:ro" -v "$BENCH:/bench" -w /src \
  strata3-base:proven bash -c '
set -euo pipefail
g++ -O3 -std=c++20 -I/src/include -I/usr/local/cuda/include \
  /bench/bench_exl3_gpu.cpp /src/build/libkernels.a /src/build/liblog.a \
  -L/usr/local/cuda/lib64 -lcudart -lpthread -o /tmp/bench_exl3_gpu
/tmp/bench_exl3_gpu
'
```

*Sollwert:* `0` AVX-512-Leaks, `0` Failures in `stq_pair1_parity`, `PAIR1 v8 bundled multi-rate vs separate: BIT-EXACT ok`, `worst grouped error: rel < 1e-6 -> PASS`; Mikrobench `mixed nc=2/6`: `~249 / 340 µs`, `unif(36) nc=2/6`: `~212 / 290 µs`.

### Schritt 5 — Produktiv-Server wieder starten & Live-Check `:8005`

```bash
docker start basalt
docker exec -d basalt sh -c "exec sh /data/tools/basalt-serve.sh >> /data/logs/engine.log 2>&1"
sh /home/florian/ai-stack/basalt-test/tools/basalt-haus.sh status
# Live-Metriken im Betrieb beobachten (tg=, dl=, hit=, pcie=):
grep -E "s[0-9]+ done" /home/florian/ai-stack/basalt-test/logs/engine.log | tail -n 10
```

*Sollwert im Live-Serve (`DeepSeek-V4.1-Flash-1017-Looped`, warm):* `hit = 79–84 %`, `pcie = 14–18 %`, `ms/w ≈ 57–60 ms` (`~41–45 t/s` bei `dl ≈ 2,1–2,6`, `~48–52 t/s` bei `dl ≈ 2,8–3,0`).

### Schritt 6 — Regressions-Entscheidungsmatrix (Schnelldiagnose)

| Symptom | Normales Rauschen | Echte Regression — sofort prüfen |
|---|---|---|
| Stock `tg struct` (`w=6` `verify` Med) | `51,5–53,0 ms` (`±1,5 %`) | **`> 55,0 ms`** → prüfe `pool-workers` (`20`), `split-peer-fetch` (`8`), `promoted`-Zahl (`~52k/76k`), VRAM-Slots (`48/45`) |
| Looped `T=2` CLI (`prompt_cpp.tok`) `verify` | `78,5–81,5 ms/w` | **`> 84 ms/w`** → prüfe `promoted` (`< 5k` = Cache-Freeze! `> 25k` = `kAdmitMargin`-Thrash!), `lends` bei `<128` Tok (`!= 0` = Short-Prompt-Regression!) |
| Looped `T=2` Short-Prompt TTFT (`78` Tok) | `1,35–1,55 s`, **`0` Lends** | **`> 2,5 s`** → `kStepTailTokens = 128` oder Tier-Lend-Schwelle prüfen |
| Live-Serve `tok/s` schwankt | `dl` schwankt (`2,1` vs. `2,9`) bei konstantem `ms/w` (`~57–60 ms`) | **`hit < 75 %`** oder **`pcie > 22 %`** oder **`ms/w > 65 ms`** → VRAM-Slots, `reclaim()`, GPU-Power-Limit (`300 W`) oder Hintergrund-CPU-Last prüfen |
| `KLD-20` nach Kernel-Änderung | `0,13837` (bit-exakt: `0,00000` Δ) | **`> 0,1390`** oder `p99 > 1,90` → Änderung verwerfen! |

---

## 8. Übertragbarkeit von STQ-Trellis (`PAIR1`) auf `HY4-Flash`, `ERNIE-5.5` & `Qwen3.8/Qwen4`

Alle drei weiteren Modelle erfüllen die Hadamard-128-Bedingung (`n_in % 128 == 0 && n_out % 128 == 0`):

| Modell | Experten-Geometrie | Aktivierung | Basalt-Aufwand | Nutzen |
|---|---|---|---|---|
| **`HY4-Flash`** (`hy4flash`) | `1536 × 1536` (`512` Exp. × `41` L) | Clamped SwiGLU (**schon im Kernel**) | Klein (~1–2 h: Loader + `v8` + Prefill-Dequant) | **Sehr hoch:** `171 GiB` → `~85–105 GiB` bei ~2,5–3,0 bpw |
| **`ERNIE-5.5`** (`ernie55`) | `2048 × 2048` (`512` Exp.) | `SiTU-GLU` Softcap (`4.0/25.0`) | Klein (~2–3 h: 5 Zeilen Softcap GPU+CPU + `v8`) | **Hoch:** `166,7 GiB` MXFP4 → `~85–105 GiB` |
| **`Qwen3.8-FN` / `Qwen4`** (`qwen4exp`) | `2560 × 640` / `2048 × 512` | Standard-SwiGLU (**schon drin**) | Minimal (`EXL3` schon drin: ~2 Zeilen `PAIR1`, ~1–2 h `v8`) | Moderat (NVFP4 `131 GiB` läuft schon mit `367 t/s` spillfrei) |

*Engpass ist nicht Basalt, sondern die quantisierten Gewichte (Community-STQ-Packs oder eigener Sushi/STQ-Quantizer-Lauf aus BF16).*

---

## 9. Lizenz- & Quellenangaben (für spätere HF-Modellkarte)

- **Base Model:** [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (**MIT License**)
- **STQ-Trellis Packs (`1.75bpw` & `2.7bpw`):** [beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw](https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw) & [beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw](https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw) (**MIT License**)
- **STQ-Trellis Codec Referenz:** [beamivalice/sushi](https://github.com/beamivalice/sushi) (**MIT License**)
- **Dense `Q8_0`/`Q6_K` Trunk, `DSpark` & `Q5_K` Engram:** [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (**MIT License**, abgeleitet von DeepSeek-AI)
- **Looped Reasoning Adapter:** [sliderforthewin/Looped-DeepSeek-V4.1-Flash](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash) (**MIT License**)
- **Engine:** [jesdga95/basalt](https://github.com/jesdga95/basalt) (lokaler Branch `feat/stq-loop-integration`, **strikt lokal / nicht gepusht**)
- **Technischer Detailbericht (Repo-intern, lokal):** [STQ_REPORT.md](file:///home/florian/ai-stack/basalt-test/src/basalt-stq-loop/STQ_REPORT.md) & [STQ_PROGRESS.md](file:///home/florian/ai-stack/basalt-test/src/basalt-stq-loop/STQ_PROGRESS.md)

---

## 10. Status der TODOs & Nächste Schritte *(aktualisiert 07.12.2026)*

1. **✅ ERLEDIGT (`r19-stq`) — Automatisches Drafter-Placement (`context_policy.hpp` `weighted_expert_slot_bytes` + `model.hpp`/`model.cpp` + 16 neue Plattform-Unit-Tests in `context_policy_test.cpp`):**
   - `STQ-FullLoopCoda` (`T=1` & `T=2`): 0 % Regression, Drafter bleibt auf Card 0 (`48/45` Slots Stock, **`111,2 t/s`**, `18,69 s` Looped `T=2`).
   - `STQ-1.75bpw-Q8Trunk` Looped `T=2`: Drafter wandert automatisch auf Card 0 → GPU-1-Slots **`45 → 60`** (Loop-Core **`56 → 75`, +34 %**), GPU-1-Hit **`68,2 → 75,0 %`**, Verify **`69,27 → 67,97 ms/w`** (`48,6 t/s`, `1,13 s` TTFT). Im Stock `T=1` bleibt er optimal auf Card 1 (`69/48` Slots, **`134,9 t/s`**).
   - Alle 6 Gates grün (`check_isa_isolation.py`, `context_policy_test`, `prefill_plan_test`, `expert_tier_test`, `stq_pair1_parity`, `exl3_gpu_parity`).
2. **✅ ERLEDIGT (`07.12.2026`) — 30-Aufgaben-Nachtlauf (`LCB v6` + 10 neue Ultra-Ultra-Hard) & `KLD-100` für beide Modelle:**
   - `STQ-1.75bpw-Q8Trunk T=2`: **`21/30` (70,0 %)**, `5/10` Ultra-Ultra-Hard, `57,2 t/s`, `TAIL 2,65 %`, `weird=0`, `agentic 2/2`, **`KLD-100 = 0,21532`** (`top-1 86,23 %`, `PPL 2,8691`).
   - `STQ-FullLoopCoda T=2`: **`20/30` (66,7 %)**, `4/10` Ultra-Ultra-Hard, `49,8 t/s`, `TAIL 2,18 %`, `weird=0`, `agentic 2/2`, **`KLD-100 = 0,15183`** (`top-1 88,56 %`, `PPL 2,7332`).
   - Lokale PR-/Model-Card-Entwürfe (strikt lokal, nicht veröffentlicht): [PR-CARDS-STQ-DRAFT-LOCAL.md](file:///home/florian/ai-stack/basalt-test/PR-CARDS-STQ-DRAFT-LOCAL.md).
3. **Offen — System-SSD `/` (`BIWIN M350 2TB`) pflegen:**
   - Einmal `sudo fstrim -v /` nach dem Löschen von `defect-categoryv2.zip` (`91 GiB` frei) und bei Bedarf weiter entlasten (z. B. `UD-IQ2_XXS.basalt` `266 GiB` / altes Strata-Qwen `117 GiB`, Ziel `> 15–20 %` frei).
4. **Offen — HP Z4 Verifikation (`2× RTX PRO 4500 32 GB` + `Xeon W AVX-512` + `128 GiB RAM`):**
   - `./build/stq_pair1_parity` auf echter AVX-512-Hardware prüfen (`3cb7621b8`) und `FullLoopCoda` / `STQ-1.75bpw` spillfrei gegentesten.
