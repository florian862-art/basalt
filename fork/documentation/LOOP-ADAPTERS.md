# Recurrent Loop Adapters in Basalt (`qwen4exp` & `deepseek41`)

Vollständige Dokumentation, Konfiguration, CLI-Referenz und Benchmark-Ergebnisse für die **opt-in Recurrent Loop Adapters** im Branch [`feat/basalt-all-in-one`](../README.md).

> **Grundprinzip:** Sämtlicher Loop-Code ist **100 % opt-in**. Ohne `--loop-adapter` (CLI) bzw. `"loop-adapter"` (`basalt_config.json`) verhalten sich alle 9 Modelle bit- und laufzeitidentisch zu Stock (`0` Overhead).

---

## 1. Unterstützte Modelle, Adapter-Quellen, Versionen & Lizenzen

Die Adapter-Gewichte liegen nicht in diesem Git-Repo, sondern werden **bitgenau unverändert** von Hugging Face geladen (alle unter **MIT-Lizenz**):

| Modell & Rolle | Hugging-Face-Repo & Autor (MIT) | Version / Checkpoint / Format | Geloofte Layer | Verifizierte Prüfsumme & HF-Revision |
|---|---|---|---|---|
| **DeepSeek-V4.1-Flash** *(aktiv & empfohlen)* | [`sliderforthewin/Looped-DeepSeek-V4.1-Flash`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash) *(Jason Titus)* | **`r5a-000250`** *(Step `250`, Format `sushi-dsv41-loop-v1`, trainiert bis `passes=3`)* | Core `L24–35` (`12`L) + Coda `L36–39` (`4`L) | `entry_sha256`: `53498f139916…293c073f3e` · HF-Rev [`d5e365f0`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash/tree/d5e365f06811171207f852a415678db3db4d2b28) |
| **DeepSeek-V4.1-Flash** *(Alternative, getestet)* | [`sliderforthewin/Looped-DeepSeek-V4.1-Flash`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash) *(Jason Titus)* | **`r5a-000300`** *(Step `300`, Format `sushi-dsv41-loop-v1`, `passes=3`)* | Core `L24–35` (`12`L) + Coda `L36–39` (`4`L) | `entry_sha256`: `70ff56c95a45…4af8b8a4fe` · HF-Rev [`d5e365f0`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash/tree/d5e365f06811171207f852a415678db3db4d2b28) |
| **Qwen3.8-Flash-Next** *(aktiv & empfohlen)* | [`sliderforthewin/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next) *(Jason Titus)* | **`merged_v31`** *(`version: 3`, `continual_merged_adapter_v3.1`, Step `24`, `ckpt_merge_0024.safetensors`, Format `alesha-v3`, `T_max=9`)* | Core `L16–31` (`16`L) + Coda `L32–39` (`8`L) | `ckpt_final.safetensors` SHA-256: `43d88b48fac6…fa467aca81` · HF-Rev [`a54edcdd`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next/tree/a54edcdd16e8336bb41bb128c9a1451f8b56bc1b) |
| **Qwen3.8-Flash-Next** *(Original-Basis)* | [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) *(Alexey Fateev / `@superalesha`)* | **`alesha_v3`** *(`version: 3`, `stage: flash_stage2_rlvr`, Step `200`, `ckpt_final.safetensors`, Format `alesha-v3`)* | Core `L16–31` (`16`L) + Coda `L32–39` (`8`L) | HF-Rev [`6dd1db3e`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next/tree/6dd1db3e9e66ae80e29cfc816f604cc0960e0cec) |

**Zugehörige Upstream- & Forschungsquellen:**
* **Qwen3.8 Basalt-Basis-Integration:** Community-PR [`jesdga95/basalt#1219`](https://github.com/jesdga95/basalt/pull/1219) (`gynchiii` & Alexey Fateev, Commit `1b69f82c`)
* **LoopCD-Hidden (Contrastive Decoding über Loop-Passes):** [`arXiv:2610.02185`](https://arxiv.org/abs/2610.02185)

---

## 2. Engine-Implementierung in `feat/basalt-all-in-one`

* **`deepseek41` (`sushi-dsv41-loop-v1` + M1/M2/M3):**
  * **Loader & Kernels:** Pass-Entry-Gates (`HCWorkspaceEntry`), per-Pass Core-LoRAs (`L24–35`), Coda-LoRAs (`L36–39`), SWA-Ring-Isolation je Pass, **LoopCD-Hidden** (`arXiv:2610.02185`).
  * **M1 (Decode-Speed):** Volles DSpark-Speculative-Decoding (`--spec 8`, inkl. lossless `drawn_drafts`) + Suffix-Drafter + CUDA-Graphs + `tail_pending` im Looped-Pfad → **`57,4 t/s`** (`0,80×` von Stock bei 52/40 effektiven Layern!).
  * **M2 (Prefill & Tiering):** Loop-aware Prefill (`ahead_`), `1024`-Token-Entry-Sub-Chunking (`−1,75 GiB` auf 8K-Chunks), loop-gewichtetes Expert-Tiering + `r15` Prefill-Workspace-Aliasing (`19*n→11*n`, `−1,25 GiB/GPU`) + Split-`PeerShare` → **`2.704,8 tok/s`** (`3.455 tok/s` Peak) bei 99K Looped-Prefill.
  * **M3 (Stabilität):** Dynamisches LoopCD-Decay (`decay-start` → `decay-end` → `min-omega`) + `answer-omega` mit automatischer `</think>`-Token-ID-Auflösung aus dem `.basalt`-Vokabular.
* **`qwen4exp` (`alesha-v3`, Basis [PR #1219](https://github.com/jesdga95/basalt/pull/1219) + Fork-Erweiterungen):**
  * Separate GDN-/QSA-KV-Slots für Pass `1..T-1`, Conversation-Cache Save/Restore, MTP + Peer-Tier-Integration.
  * Fork-Erweiterungen: **2-GPU 50/50 Looped Prompt-Split** (inkl. 2D-strided `QsaKvGroup`-Copy [PR #1333](https://github.com/jesdga95/basalt/pull/1333)), dynamisches LoopCD-Decay / `answer-omega`, `--loop-lora-scale`, `loop_config`-JSON-Support, NVFP4-`seq_start`- & Prompt-Loan-Release-Fix.
* **`serve` (Thinking-Stagnation-Guards):**
  * `--thinking-max-codeblocks N` und `--thinking-repeat-chars N` brechen endlose Rewrite-/Wiederholungsschleifen im `<think>` kontrolliert ab und zwingen sauber zur finalen Antwort (verifiziert durch 38/38 `ThinkingBudget`-Unit-Tests).

---

## 3. CLI-Referenz: Aktivieren, Deaktivieren & Parameter

Alle Flags funktionieren direkt in `basalt` und `basalt serve` (CLI-Flags überschreiben Werte aus `basalt_config.json`; Aktivierung/Deaktivierung erfolgt jeweils beim Modell-Start bzw. Alias-Wechsel):

| Flag | Default | Bedeutung |
|---|---:|---|
| `--loop-adapter PATH` | *(aus)* | **Aktiviert** Looping (`r5a-000250`-Ordner oder `ckpt_final.safetensors`). Weglassen (bzw. `""` zum Überschreiben einer Config) **deaktiviert** Looping komplett. |
| `--loop-passes N` | `2` | Durchläufe über den Core (`1..16`; erprobter Sweetspot: **`2`**) |
| `--loop-cd-omega F` | `0.0` | LoopCD-Hidden-Gewicht im letzten Pass (erprobt: **`0.25`**) |
| `--loop-cd-decay-start N` | `0` | Generierte Tokens bis zum Start des linearen `omega`-Decays (erprobt: **`6000`**) |
| `--loop-cd-decay-end N` | `0` | Generierte Tokens bis zum Erreichen von `--loop-cd-min-omega` (erprobt: **`12000`**) |
| `--loop-cd-min-omega F` | `0.0` | Untergrenze von `omega` nach `decay-end` (erprobt: **`0.0`**) |
| `--loop-cd-answer-omega F` | *(unset)* | Fester `omega`-Wert ab `</think>` (erprobt: **`0.0`** für saubere Antworten) |
| `--loop-lora-scale F` | `1.0` | Multiplikator auf die Adapter-LoRA-Skalierung |
| `--thinking-max-codeblocks N` | `0` | *(nur `basalt serve`)* Beendet `<think>` nach `N` fertigen Codeblöcken (erprobt: **`8`**) |
| `--thinking-repeat-chars N` | `0` | *(nur `basalt serve`)* Beendet `<think>` bei wiederholtem Block ≥ `N` Zeichen (erprobt: **`140`**) |

### Direkt kopierbare CLI-Startbefehle

**DeepSeek-V4.1 Looped (erprobte `r15`-Settings):**
```bash
basalt serve --model /models/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS.basalt \
  --gpu 1,0 --gpu-mode split --kv fp8 --spec 8 --draft-experts 64 \
  --temperature 0.7 --top-p 0.95 --top-k 64 --min-p 0.05 \
  --loop-adapter /models/adapters/Looped-DeepSeek-V4.1-Flash/r5a-000250 \
  --loop-passes 2 --loop-cd-omega 0.25 \
  --loop-cd-decay-start 6000 --loop-cd-decay-end 12000 \
  --loop-cd-min-omega 0.0 --loop-cd-answer-omega 0.0 \
  --thinking-max-codeblocks 8 --thinking-repeat-chars 140 --answer-room auto
```

**Qwen3.8 Looped (`max-context 262144` wichtig für ausreichend Elastic-KV-Pool bei langen `<think>`-Ketten):**
```bash
basalt serve --model /models/Qwen3.8-FN-NVFP4-DQ6_K.basalt \
  --gpu 0,1 --gpu-mode peer --resident-experts --kv int8 --max-context 262144 --spec 8 \
  --loop-adapter /models/adapters/Looped-Qwen3.8-Flash-Next/merged_v31/ckpt_final.safetensors \
  --loop-passes 2 --loop-cd-omega 0.25 \
  --loop-cd-decay-start 6000 --loop-cd-decay-end 12000 \
  --loop-cd-min-omega 0.0 --loop-cd-answer-omega 0.0 \
  --thinking-max-codeblocks 8 --thinking-repeat-chars 140 --answer-room auto
```

**Stock (Loop deaktiviert):** identischer Befehl ohne alle `--loop-*`-Flags.

---

## 4. Benchmark-Ergebnisse (LiveCodeBench v6, 20 stratifizierte Aufgaben)

Hardware: `2× RTX 5070 Ti 16 GB`, `Core Ultra 7 270K Plus` (`pool-workers=15`), `183 GiB DDR5`, `basalt-test:main-split-r15`, `max_tokens = 49.152`, `reasoning_effort = high`, unseeded (`drawn_drafts` aktiv).

### 4.1 Gesamtübersicht & Qualitäts-Ranking (80/80 Aufgaben, 2026-12-05)

| Rang | Arm | Effektiv gelöst† (20) | Hard + UH† (10) | 48K Caps | Ø Tokens | Decode (gew.) | Summe LOC *(4 gem. H/UH)* | Code-Laufzeit *(4 gem.)* | Gesamt-Wall |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`dsv41_looped`** (`r5a-250`, 2p, `ω=0.25`, `dexp=64`) | **`20/20` (100 %)** | **`10/10`** | **0** | **`11.098`** | `57,4 t/s` (`acc 79 %`) | **`194`** | **`3,65 s`** | **`65,4 min`** *(−11 % vs. DS Stock)* |
| **2** | **`dsv41_stock`** (`spec=8`, `dexp=64`) | `19/20` (95 %) | `9/10` | **0** | `15.621` | `71,4 t/s` (`acc 77 %`) | `227` | `3,68 s` | `73,7 min` |
| **3** | **`qwen38_looped`** (`merged_v31`, 2p, `ω=0.25`, MTP) | `17/20` (85 %) | `7/10` | 3 | `18.802` | `108,5 t/s` (`acc 68 %`) | `301` | `4,00 s` | `58,3 min`\* *(roh `74,4 min`)* |
| **4** | **`qwen38_stock`** (`spec=8`, MTP) | `15/20` (75 %) | `5/10` | 5 | `22.549` | `151,5 t/s` (`acc 70 %`) | `359` | `4,09 s` | `49,9 min` |

*† Bereinigt um `abc392_f` (2 defekte LCB-v6-Datensatz-Testfälle verletzen `1 <= P_i <= i`; alle 4 Arme bestehen `40/40` gültige Testfälle). \* `qwen38_looped` bereinigt um zwei Attempt-1-Retries (`arc190_d`, `3770`) vor Anhebung von `max-context` auf `262144`.*

### 4.2 Laufzeit pro Schwierigkeitsstufe (Wall-Clock: Gesamt & Ø pro Aufgabe)

| Modell / Arm | Easy (4) | Medium (6) | Hard (6) | Ultra-Hard (4) | Hard + UH (10) | **Gesamt (20)** |
|---|---:|---:|---:|---:|---:|---:|
| **`dsv41_looped`** | `0,6 m` *(Ø 8,8 s)* | **`2,9 m`** *(Ø 28,6 s)* | **`32,8 m`** *(Ø 5,5 m)* | `29,2 m` *(Ø 7,3 m)* | **`62,0 m`** *(Ø 6,2 m)* | **`65,4 m`** *(Ø 3,3 m)* |
| **`dsv41_stock`** | `0,5 m` *(Ø 7,5 s)* | `4,3 m` *(Ø 42,9 s)* | `41,6 m` *(Ø 6,9 m)* | `27,3 m` *(Ø 6,8 m)* | `68,9 m` *(Ø 6,9 m)* | `73,7 m` *(Ø 3,7 m)* |
| **`qwen38_looped` *(gemessen)*** | `0,3 m` *(Ø 5,1 s)* | `3,8 m` *(Ø 37,7 s)* | `40,9 m` *(Ø 6,8 m)* | `29,5 m` *(Ø 7,4 m)* | `70,3 m` *(Ø 7,0 m)* | `74,4 m` *(Ø 3,7 m)* |
| **`qwen38_looped` *(ohne KV-Bug)***\* | `0,3 m` *(Ø 5,1 s)* | `3,8 m` *(Ø 37,7 s)* | `32,8 m` *(Ø 5,5 m)* | `21,3 m` *(Ø 5,3 m)* | `54,2 m` *(Ø 5,4 m)* | `58,3 m` *(Ø 2,9 m)* |
| **`qwen38_stock`** | `0,3 m` *(Ø 5,0 s)* | `5,3 m` *(Ø 53,1 s)* | `23,6 m` *(Ø 3,9 m, 2 Cap)* | `20,7 m` *(Ø 5,2 m, 3 Cap)* | `44,2 m` *(Ø 4,4 m, 5 Cap)* | `49,9 m` *(Ø 2,5 m)* |

**Kernaussagen aus den Läufen:**
1. **Break-even-Mechanik:** DeepSeek Looped kostet pro Token nur `−20 %` Speed (`12` Core-Layer, steigende Draft-Acc & VRAM-Hitrate) und spart im Schnitt **`−29 %` Tokens** (Medium `−50 %`, Hard `−37 %`) → **11 % schneller fertig als DeepSeek Stock** bei `20/20` vs. `19/20`. Qwen Looped kostet `−29 %` Speed (`16` Core-Layer) und spart auf Medium `−50 %` (schneller als Stock!), auf Hard aber nur `−0,7 %` (plus 3× Doppel-Cap).
2. **Checkpoint- & $\omega$-Wahl (`r5a-000250` vs. `r5a-000300`):** In der Vor-Studie (`spec=0`, 32K Cap) schlug `r5a-000250` auf `UD-IQ2_XXS` den Checkpoint `r5a-000300` (`4/4` vs. `3/4` Ultra-Hard); `ω=0.25` mit Decay `6000–12000` und `answer-omega=0.0` kombiniert die hohe Lösungsquote von `ω=0.3` mit null spätem Overthinking.
3. **Sampling-Hygiene auf 2-Bit-Packs:** Siehe [`LOOP-HALLUCINATION-ANALYSIS.md`](LOOP-HALLUCINATION-ANALYSIS.md) — auf `UD-IQ2_XXS` ist `"temperature": 0.7, "top-p": 0.95, "top-k": 64, "min-p": 0.05` zwingend empfohlen (verhindert Tail-Sampling-Drift und schaltet den schnellen `drawn_drafts`-Narrow-Path frei).
