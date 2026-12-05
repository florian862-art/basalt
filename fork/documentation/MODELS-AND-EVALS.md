# Hugging Face Model Cards, Quantization Evaluations & Published Packs

Übersicht über alle auf Hugging Face unter **[`florian862-art`](https://huggingface.co/florian862-art)** veröffentlichten `.basalt`-Community-Packs, die zugehörigen KLD-/Layer-Sensitivity-Evaluierungen sowie die bewerteten Referenz- und Work-in-Progress-Varianten.

*(Leistungs- und Durchsatz-Referenzwerte auf 2× RTX 5070 Ti + 270K Plus stehen in [`PERFORMANCE.md`](PERFORMANCE.md); die Code-Basis und PRs in [`../README.md`](../README.md).)*

---

## 1. Final veröffentlichte Hugging-Face-Modellkarten (`florian862-art`)

| Modellkarte (Hugging Face) | Datei / Format | Disk / RAM+VRAM | 100-ch Mean KLD ↓ | p99 KLD ↓ | Top-1 ↑ | Stock Basalt | Ziel-Hardware & Rolle |
|---|---|---:|---:|---:|---:|---|---|
| **[`ERNIE-5.5-Flash-Preview-Basalt`](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt)** | `ERNIE-5.5-Flash-Preview-MXFP4.basalt` *(1:1 MXFP4 Experts + Q8_0 Dense + DSpark)* | `155,3 GiB` / `152,6 GiB` | *(native MXFP4)* | — | — | ✅ Ja *(Long-Ctx-Speedup via `#1241`, Elastic KV via `#1142`)* | **192 GB RAM** + 1–2× 16–32 GB GPU · Stärkstes ≤320B Coding-/Long-Ctx-Modell (bis 1M nativ, 2× 172K Split-Pipeline) |
| **[`Hy4-flash-Hybrid-Q6_K-NVFP4-Basalt`](https://huggingface.co/florian862-art/Hy4-flash-Hybrid-Q6_K-NVFP4-Basalt)** | `Hy4-flash-Hybrid-Q6_K-NVFP4.basalt` *(`25L Q6_K / 16L NVFP4`, 100 % direkt BF16)* | `169,6 GiB` / `107,2 GiB` | **`0.13973`** (`−33,1 %`) | `2.4752` | **`89.29 %`** | ✅ Ja *(Standard-v2-Formate)* | **192 GB RAM** · Maximale Qualität für unmodifiziertes Stock Basalt |
| **[`Hy4-flash-Hybrid-Q5_K-Q4_K-Basalt`](https://huggingface.co/florian862-art/Hy4-flash-Hybrid-Q5_K-Q4_K-Basalt)** | `Hy4-flash-Hybrid-25L-Q5_K-16L-Q4_K-Q5_K.basalt` *(`25L Q5_K / 16L Q4_K-Q5_K`, direkt BF16)* | `159,7 GiB` / `98,2 GiB` | **`0.14435`** (`−30,9 %`) | **`2.4083`** *(beste Tail-Stabilität!)* | **`88.86 %`** | ⚠️ Benötigt **[PR #1239](https://github.com/jesdga95/basalt/pull/1239)** / diesen Fork | **128–192 GB RAM** · **Empfohlener Daily-Driver-Sweetspot** (`−9,0 GiB` RAM & `+37` VRAM-Slots ggü. `Q6_K/NVFP4`, geringster p99-Tail) |
| **[`Hy4-flash-Hybrid-Q4_K-Q3_K-Basalt`](https://huggingface.co/florian862-art/Hy4-flash-Hybrid-Q4_K-Q3_K-Basalt)** | `Hy4-flash-Hybrid-25L-Q4_K-16L-Q3_K.basalt` *(Compact, direkt BF16)* | `139,7 GiB` / `78,2 GiB` | `0.23735` (`+0.028`) | `3.7949` | `85.08 %` | ✅ Ja *(Standard-v2-Formate)* | **64–96 GB RAM** / High-Speed (`305` VRAM-Slots auf 2× 16 GB → `71–124 tok/s`, `7,2 GiB` leichter als Stock NVFP4) |

### Verifizierte SHA-256-Prüfsummen & Metadaten der 4 finalen Packs

| Pack | SHA-256 | Basis-Quelle & Lizenz |
|---|---|---|
| `ERNIE-5.5-Flash-Preview-MXFP4.basalt` | `7af8cd7a90ce86c269c4fbe5a24f0b5f40266d5f72d054ba9999a7edda088728` | `baidu/ERNIE-5.5-Flash-Preview` (Apache-2.0) |
| `Hy4-flash-Hybrid-Q6_K-NVFP4.basalt` | `dc7e7747f81ef6578cb238a69f82ee18c23e2d4753b1d01fd0583a4038d67319` | `tencent/Hy4-flash` + `jesdga/Hy4-flash-Basalt` (Tencent Hy License v1.0) |
| `Hy4-flash-Hybrid-25L-Q5_K-16L-Q4_K-Q5_K.basalt` | `c1f5fd552db143f3acbd66fee4c861a18a7a826c0865feac2b011670b0a71ff7` | `tencent/Hy4-flash` BF16 direkt (Tencent Hy License v1.0) |
| `Hy4-flash-Hybrid-25L-Q4_K-16L-Q3_K.basalt` | `d6113bf118a56eac8fb1c72ae06684f9be4b6ecefa8a3696239ea0aad8cdb879` | `tencent/Hy4-flash` BF16 direkt (Tencent Hy License v1.0) |

---

## 2. Hy4-flash Quantisierungs- & Layer-Sensitivity-Evaluierung

### 2.1 Warum genau der `25L / 16L`-Split (`L01–08` + `L17–33` vs. `L09–16` + `L34–41`)?
Ein 5-Block-Layer-Sensitivity-Sweep gegen `hy4flash-bf16-base.kld` (20 WikiText-2-Chunks, `--kv fp8`) zeigte, dass **~95 % des Qualitätsgewinns** höherer Präzision auf genau 25 der 41 MoE-Layer entfallen:

| Layer-Block | Anzahl Layer | Δ Mean KLD (`Q6_K` vs. `NVFP4`) | Einordnung im Hybrid-Design |
|---|---:|---:|---|
| **`L17–24`** | 8 | **`−0.0434`** | Höchste Sensitivität → **High-Precision-Tier** (`Q6_K` / `Q5_K` / `Q4_K`) |
| **`L01–08`** | 8 | **`−0.0372`** *(davon `L05–08`: `−0.0330`)* | Sehr hohe Sensitivität → **High-Precision-Tier** |
| **`L25–33`** | 9 | **`−0.0250`** *(stärkster Median- & Top-1-Hub)* | Hohe Sensitivität → **High-Precision-Tier** |
| `L09–16` | 8 | `+0.0047` | Geringe Sensitivität → **Compact-Tier** (`NVFP4` / `Q4_K-Q5_K` / `Q3_K`) |
| `L34–41` | 8 | `+0.0014` | Geringe Sensitivität → **Compact-Tier** |

Allein das Upgrade dieser 25 Layer schließt **~74 % der KLD-Lücke** zwischen offiziellem `NVFP4` (`147,8 GiB`) und vollem 41-Layer-`Q6_K` (`184 GiB`) bei deutlicher RAM- und VRAM-Ersparnis.

### 2.2 Vollständiger 100-Chunk-KLD-Vergleich (`hy4flash-bf16-base.kld`, 25.500 Rows, `base PPL 18.4162`, `--kv fp8`)

| Pack | Disk | Loaded (RAM+GPU) | Mean KLD ↓ | Median KLD ↓ | p99 KLD ↓ | Top-1 ↑ | Mean `\|dlogp\|` ↓ | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`25L-Q6_K / 16L-NVFP4`** | `169,6 GiB` | `107,2 GiB` | **`0.13973`** | **`0.01590`** | `2.4752` | **`89.29 %`** | **`0.21104`** | ✅ Veröffentlicht |
| **`25L-Q5_K / 16L-Q4_K-Q5_K`** | `159,7 GiB` | `98,2 GiB` | **`0.14435`** | `0.01673` | **`2.4083`** | `88.86 %` | `0.21779` | ✅ Veröffentlicht *(Daily Driver)* |
| Offizielles `Hy4-flash-NVFP4` (`jesdga`) | `147,8 GiB` | `85,4 GiB` | `0.209` | — | ~`3.21` | `86.14 %` | — | Referenz |
| **`25L-Q4_K / 16L-Q3_K` (Compact)** | `139,7 GiB` | `78,2 GiB` | `0.23735` | `0.03671` | `3.7949` | `85.08 %` | `0.32346` | ✅ Veröffentlicht |

### 2.3 Bewusst verworfene Hy4-Experimente (nicht veröffentlicht)
- **INT6-Engram (`type 106`):** Verworfen zugunsten des offiziellen Standard-`F8_E4M3_RAW`-Engram-Formats (`59,01 GiB`, bleibt per `mmap` auf SSD und kostet keinen Experten-RAM; 100 % Format-Kompatibilität).
- **Kalibrierter ModelOpt-Run auf `25L-Q6_K / 16L-NVFP4`:** Verworfen — maximal ~`0.01–0.02` KLD-Restpotenzial bei sehr hohem Aufwand, da das reine `Q5_K/Q4_K-Q5_K`-Pack ohne NVFP4-Ausreißer bereits den besseren p99-Tail (`2.4083` vs. `2.4752`) liefert.

---

## 3. Weitere evaluierte Modelle & aktive Kandidaten

### 3.1 Qwen3.8-Flash-Next (offizielle Packs, `jesdga/Qwen3.8-Flash-Next-Basalt`)
- **`Qwen3.8-FN-NVFP4-DQ6_K.basalt`** (`123 GiB`, Format v2 inkl. self-distilltem MTP): **Empfohlener Daily Driver** für `parallel: 3` Peer-Betrieb.
- **Vergleich gegen `NVFP4-DQ8`:** `DQ8` ist im Decode spürbar langsamer (`−5 %` bis `−9 %` in Prose/Conv/Struct wegen größerer Dense-Projektionen) ohne relevanten Qualitätsgewinn → `DQ6_K` bleibt das globale Optimum.

### 3.2 DeepSeek-V4.1-Flash-1017 (Referenzpacks & `1A: UD-Q2_K_XL + Q5_K`)

| Pack | Experten (RAM / Spill) | **PPL ↓** *(Base `2,7314`)* | 100-ch Mean KLD ↓ | p99 KLD ↓ | Same Top-1 ↑ | Einordnung / Status |
|---|---:|---:|---:|---:|---:|---|
| Stock `UD-IQ1_M` (`jesdga`) | ~`124 GiB` | — | `0.2779` | `2.86` | `83.88 %` | Baseline |
| `Maya-S` *(verworfen)* | `157,4 GiB` | `3.1795` | `0.2657` | `2.97` | `84.38 %` | ❌ verworfen |
| **`UD-IQ2_XXS`** (`jesdga` / Unsloth, `266 GiB` Disk) | `146,1 GiB` *(0 % Spill)* | `3.1074` | `0.2408` | `2.53` | `85.15 %` | ✅ **Home-Rig Daily Driver** (`max-running: 2–3`, entspannter ~37 GiB RAM-Puffer, `57–71 t/s`, `20/20` LCB v6 Looped) |
| `Hybrid-S2` *(verworfen)* | `161,1 GiB` | `3.0416` | `0.2149` | `2.35` | `86.03 %` | ❌ verworfen (klar geschlagen von `UD-Q2_K_XL`) |
| **`1A: UD-Q2_K_XL + Q5_K-Engram`** (`320,7 GiB` Disk, SHA-256 `39fa4ed5…1099cf`) | **`178,0 GiB`** *(159,7 GiB RAM + 18,3 GiB SSD, `0,1–0,2 %` Lookups)* | **`2.7380`** *(`ln(PPL/base) = 0,0024` ≈ BF16!)* | **`0.14963`** *(−37,9 %)* | **`1.7259`** *(−31,8 %)* | **`88.58 %`** | ✅ **Verifiziert (Max-Qualität / Work Z4 & Solo-Qualitätsmodus):** `1712 t/s` `pp16K`, `44,5 / 83,2 / 46,2 t/s` (`r15` Default **ohne** `--homes-max-chunk` auf 16-GB-Karten!); besonders stark für Looped-Deutsch/Fakten/100K-Codebases, auf 183-GB-Host jedoch knapper RAM-Puffer (~15–20 GiB frei) |

### 3.3 Einordnung anderer Open-Weight-Modelle (Stand Dez. 2026)
- **≤320B-Klasse (192 GB RAM + 2× 16 GB VRAM):** `ERNIE-5.5-Flash-Preview` (`MXFP4`, 280B/14B aktiv) bleibt das stärkste Coding-/Terminal-Agent-Modell in dieser Gewichtsklasse; `Hy4-flash-Hybrid-Q5_K/Q4_K` bietet das beste Qualitäts-/Geschwindigkeits-Verhältnis mit Vision (`SigLIP2`) & ~98 GiB RAM-Bedarf.
- **>320B-Klasse (`DeepSeek-V4.1`, `MiniMax-M3.1-Flash`, `Inkling-2-Small`, `GLM-5.3`):** Überlegen im Original-BF16 bei langen Repo-Loops (z. B. DeepSWE/NL2Repo), verlieren aber bei aggressiver `2-bpw`-Quantisierung (`IQ2_XXS`) einen Großteil dieses Vorsprungs — genau das adressiert der laufende `DeepSeek-S2`-Hybrid-Versuch.

---

## 4. Schnellauswahl: Welches Pack für welche Hardware?

| System-RAM + VRAM | Empfohlene Packs |
|---|---|
| **64–96 GB RAM** + 1–2× 16–32 GB GPU | [`Hy4-flash-Hybrid-Q4_K-Q3_K`](https://huggingface.co/florian862-art/Hy4-flash-Hybrid-Q4_K-Q3_K-Basalt) (`78,2 GiB`, Stock Basalt) · `Qwen3.8-FN-NVFP4-DQ6_K` |
| **128 GB RAM** + 1–2× 16–32 GB GPU | [`Hy4-flash-Hybrid-Q5_K-Q4_K`](https://huggingface.co/florian862-art/Hy4-flash-Hybrid-Q5_K-Q4_K-Basalt) (`98,2 GiB`, mit `#1239`/Fork) · `Qwen3.8-FN-NVFP4-DQ6_K` |
| **192 GB RAM** + 2× 16 GB Blackwell (Referenz-Rig) | `Qwen3.8-FN-NVFP4-DQ6_K` (Coding Daily Driver, `133–193 t/s`) · [`Hy4-flash-Hybrid-Q5_K-Q4_K`](https://huggingface.co/florian862-art/Hy4-flash-Hybrid-Q5_K-Q4_K-Basalt) (oder `Q6_K-NVFP4` auf Stock) · [`ERNIE-5.5-Flash-Preview-MXFP4`](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) (Long-Ctx bis 172K+ / 2× parallel) · `DeepSeek-V4.1-Flash-1017` |
