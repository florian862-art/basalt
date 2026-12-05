# Analyse & Postmortem: Halluzinationen, Sprachzerfall und Speed-Einbruch bei Looped DeepSeek-V4.1-Flash

**Datum:** 2026-12-04  
**Hardware:** 2× RTX 5070 Ti (16 GB VRAM, `--gpu 1,0 --gpu-mode split`), Arrow Lake Core Ultra 7 270K Plus, 183 GiB RAM  
**Betroffenes Setup:** `DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS.basalt` + Loop-Adapter `r5a-000250` (`T=2` Passes, `core=[24,36)`, `coda=[36,40)`, `cd_omega=0.25`, `--spec 8` DSpark, FP8 KV-Cache) hinter Open WebUI (`:3000` → `:8005`)  
**Verwandte Branches / PRs:**
- Upstream **PR [#1332](https://github.com/jesdga95/basalt/pull/1332)** (`fix/serve-slot0-zombie-checkpoints`, `fd0b0887`, Backport auf `feat/basalt-all-in-one`: `3a590a30`)
- Upstream **PR [#1333](https://github.com/jesdga95/basalt/pull/1333)** (`fix/qwen4exp-grouped-kv-prompt-split`, `458d7bf0`, Backport auf `feat/basalt-all-in-one`: `2f2121b5`)
- `feat/loop-adapters`: `105227c7`, `ec34a1a7` (Deployment `basalt-test:main-split-r13`)

---

## 1. Kurzfassung (Executive Summary)

Bei mehrstufigen deutschen Open-WebUI-Chats auf `DeepSeek-V4.1-Flash-1017-Looped` traten zwei zusammenhängende Symptome auf:
1. **Qualitätszerfall / Halluzinationen:** Gebrochenes Deutsch, unsinnige Wortbildungen, Thinking-Stutter-Schleifen (`Run. / Fine. / Go. / Final.`) und plötzliches Abdriften in völlig fremde Coding-/System-Texte — zunehmend mit wachsendem Kontext und längerem `<think>`.
2. **Decode-Speed-Einbruch:** Live nur **`33–36 tok/s`** bei **`23–40 %` Draft-Acceptance**, obwohl dieselbe Engine in Tests **`47–55 tok/s`** bei **`78–87 %` Draft-Acceptance** erreichte.

Die mehrstufige Forensik (ca. 3 Stunden, inkl. kontrollierter Einzelvariablen-Bisektion und direkter Token-für-Token-Logit-Parität) deckte **zwei völlig getrennte Ursachenschichten** auf:

1. **Schicht 1 — Echte Engine-/State-Bugs (behoben vor dem letzten Lauf in `r13` + PR #1332 & #1333):**
   - Slot-0-Solo-Checkpoints (`runtime_.checks`) überlebten `pool_park()` / `kv_trim(0)` und montierten bei Wiederaufnahme Running-State auf leere/recycelte KV-Zellen (**PR #1332**).
   - Bei `qwen4exp` kopierte Prompt-Split im Elastic-Grouped-KV-Modus (`QsaKvGroup`, `page_mul > 1`) flach 1D statt 2D-strided (**PR #1333**).
   - Im Looped-Adapter-Code wurde die `</think>`-Token-ID nicht aus dem `.basalt`-Vokabular aufgelöst (`105227c7`), wodurch `loop-cd-answer-omega = 0.0` nach `</think>` nicht griff.
   - **Effekt dieser Fixes:** Die harte State-Korruption verschwand vollständig — deshalb trat das verbleibende Symptom im anschließenden Live-Test erst deutlich später und schleichend bei vollerem Kontext auf.

2. **Schicht 2 — Primäre Ursache der verbleibenden `r13`-Halluzinationen *und* des Speed-Einbruchs (100 % isoliert & reproduziert):**
   - `DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS.basalt` trägt als **einziges** Modell auf dem Server einen komplett ungefilterten GGUF-Sampling-Default: **`temperature=1.0, top_p=1.0, top_k=0, min_p=0.0`** (keinerlei Tail-Abschneidung über alle 129.280 Vokabular-Tokens).
   - Open WebUI sendet keine Sampling-Parameter (`params={}`), und `/data/basalt_config.json` hatte keinen Override.
   - Der Looped-Adapter `r5a-000250` auf 2-Bit-`IQ2_XXS` hat auf offenem 8K-Chat eine **3× größere Tail-Wahrscheinlichkeitsmasse** außerhalb der Top-5-Tokens als Stock (**`12,7 %` vs. `4,2 %`**) — dadurch stammen bei `T=1.0, top_p=1.0` **`17,7 %` (17/96, fast jedes 5. Token!)** aus dem unbegrenzten Tail (Stock: `2,1 %`).
   - Das erzeugt **gleichzeitig**:
     - laufende Fehlgriffe in den 129K-Tail → schiefe Wortbildungen in Turn 1 und kumulative Thinking-Entgleisung in Turn 2;
     - Kollaps der DSpark-Draft-Acceptance (`78–87 %` → `23–36 %`) → Speed-Abfall von `53–55 tok/s` auf `33–36 tok/s`.
   - **Lösung:** Per-Modell-Sampling-Defaults in `/data/basalt_config.json` (`temperature: 0.7, top-p: 0.95, min-p: 0.05` für Looped; `top-p: 0.95, min-p: 0.05` als Tail-Schutz für Stock). Im **exakt selben Engine-Prozess** sprang die Qualität sofort auf 100 % kohärent und die Geschwindigkeit auf `42–55 tok/s`.

**Wichtigstes Negativ-Ergebnis:** In `r13` wurde **kein** weiterer Engine-, KV-Cache-, RAM-Park-, `--prompt-skip`- oder `--spec 8`-Bug gefunden. Alle vier Teilsysteme wurden quantitativ über direkte Logit-Parität freigesprochen.

---

## 2. Phase 1: Behobene Engine- & State-Bugs

Alle vor und während der Analyse identifizierten Code-Bugs im Überblick:

| Bug / Fix | Scope & Ursache | Lösung | PR / Commits | Verifikation |
|---|---|---|---|---|
| **Slot-0 Zombie-Checkpoints & fehlender `kv_valid_`-Guard** | Nach Übergang von Solo auf Batch-Slot 0 oder nach `pool_park()` / `kv_trim(0)` blieben alte Solo-Checkpoints in `runtime_.checks` erhalten; `deepseek41::Session::running_restored(pos)` prüfte nicht gegen tatsächlich gültige KV-Zellen. | `merge_prefix_checkpoints()` in `prompt_parts.hpp` migriert gültige Präfixe beim Parken und leert `runtime_.checks`; `kv_valid_` in `deepseek41/session.cpp` blockt jeden Restore hinter gültige KV-Zellen. | **[PR #1332](https://github.com/jesdga95/basalt/pull/1332)** (`fd0b0887`), Backport `feat/basalt-all-in-one` (`3a590a30`), `feat/loop-adapters` (`105227c7`) | `-DWERROR=ON`, `prompt_parts_test` (`all ok`), Live-RAM-Park-Restore-Parität (`mean_matched_lp_diff = 0.022`) |
| **`qwen4exp` Elastic Grouped KV (`QsaKvGroup`) 1D-Copy** | Bei `page_mul > 1` liegt jede QSA-Layer-KV-Region als 2D-strided Slice in einer gemeinsamen Group-Allokation; Prompt-Split kopierte flach 1D über Layer-Grenzen hinweg. | `StagedCopy::copy_2d()` (`cudaMemcpy2DAsync` für P2P und pinned Host-Fallback) + Pitch/Stride-Weitergabe durch `layer`/`session`/`prompt_split` inkl. 1D-Seiten-Fallback. | **[PR #1333](https://github.com/jesdga95/basalt/pull/1333)** (`458d7bf0`), Backport `feat/basalt-all-in-one` (`2f2121b5`), `feat/loop-adapters` (`ec34a1a7`) | `-DWERROR=ON`, `prompt_split_state_test` auf 2× RTX 5070 Ti: **26/26 Fälle `ok`** (`fp16`/`int8`/`q4`/`K8V4`/`K8V5` elastic-grouped + 1D-Fallback auf `CUDA0` & `CUDA1`) |
| **`</think>`-Auflösung für `loop-cd-answer-omega`** | In `generate/adapter.cpp` / `deepseek41/session.cpp` war die `</think>`-Token-ID nicht zuverlässig aus dem `.basalt`-Vokabular aufgelöst, sodass `cd_answer_omega = 0.0` nach `</think>` inaktiv bleiben konnte. | Auflösung direkt aus dem `.basalt`-Vokabular (`think_end_id=128822`) + `note_decode_tokens()` / `apply_loop_cd_rows()` in `deepseek41/session.cpp`. | `feat/loop-adapters` (`105227c7`) | Engine-Log bestätigt `ans_omega=0.000000 (think_end_id=128822)` |
| **Frühere Loop-Integration (vor `r13`)** | Qwen4 NVFP4 `seq_start`-Index + Prompt-Loan-Release (`92b869c7`); Split-RAM-Accounting + Paket 1/2 (`111e2b9b`, `4d0d7977`); DSpark + CUDA-Graphs für Looped (`185b6688`); Loop-aware `ahead_sched_` + Tiled Prefill LoRA (`c6a004cc`). | Alle in `r13` enthalten und in dieser Analyse auf Regressionsfreiheit geprüft (siehe Abschnitt 3 & 4). | `feat/loop-adapters` (`185b6688`..`4d0d7977`) | `loop_adapter_test`, `tier_policy_test`, Stage 3C `T>1` vs. `T=1` Logit-Parität |

---

## 3. Phase 2: Strukturierte 4-Stufen-Bisektion des letzten Live-Laufs (`r13`)

### Ausgangsbeobachtung (Live-Run auf `r13`, 2026-12-04 18:01–18:13 CET)
- **Setup:** Open WebUI (`params = {}`) → `:8005` (`DeepSeek-V4.1-Flash-1017-Looped`, `--spec 8`, `cd_omega=0.25`, `decay=6000..12000->0`, `ans_omega=0`, Disk-Cache aktiv).
- **Turn 1 (`18:01`, ~8.962 Prompt-Tok inkl. 7.788 Tools/Prefix + ~1,1K `recall_memories`-Tool-Antwort, 790 Gen-Tok):**
  - Auf den ersten Blick noch verständlich, enthielt aber bereits ab dem ersten Satz lexikalische Ausreißer (*„jedes Zeugte“*, *„jedes Pierrechen“*, *„Quantenphysik wird das Modell warm nicht über“*, *„dann bremse ich das passend“*).
  - Speed: **`36,8 tok/s`**, Draft-Acceptance: **`149/432 = 34,5 %`**.
- **Turn 2 (`18:04–18:13`, *„kannst du ein ein bild dazu erstellen“*, 13.924 Gen-Tok):**
  - Rief zweimal das Zeit-Tool auf, bemerkte im `<think>` sogar selbst den seltsamen Ton von Turn 1 (*„My previous science answer persona seems odd“*), driftete dann abrupt in völlig fremde Coding-/Java-Halluzinationen (`java -jar production-list.jar -M`, `valkey-java-public`, `memmax-core`, `Nested duplicates`), geriet in Stutter-Schleifen (`Fine. / Final. / Compose.`) und endete in zerbrochenem Deutsch (`PDF/DOCX/PK`, *„fest: unregelmäßig … an sehr symmetrischen Gittern“*).
  - Speed: **`33,2 tok/s`**, Draft-Acceptance: **`28–40 %`**.

### Stufe 0 — Forensisches Cache- & Request-Audit
1. **Disk-Cache-Backup & Binär-Inspektion:** `/data/.cache/basalt/deepseek41-looped/conversations` → `conversations.bak-r12` gesichert. Alle 10 Haupt-`.bcs`-Dateien + sämtliche Block- (`-b*.bcs`) und State-Dateien (`-s*.bcs`) geparst:
   - **0 korrupte / genullte KV-Blöcke** (alle `max_z = 0.01`; Index-Row-Padding `0.15` = 12/80 B FP4-Padding normal).
   - **Kein Fremdtext-Leak im Disk-Cache:** Keiner der halluzinierten Begriffe (`valkey`, `memmax`, `production-list`, `Nested duplicates`) kam in irgendeinem `.bcs`-Tokenstrom vor.
   - Die beim Live-Start wiederhergestellte Datei (`36177cb63a1ff847.bcs`, `7.788` Tokens) stammte noch von `r12` und teilte den 7.788-Token-Open-WebUI-Tools-Präfix.
2. **Client-Parameter-Audit:** Open WebUI übergab `params = {}` — weder `temperature`, noch `top_p`, `top_k` oder `min_p`.

### Stufe 1 — Cold vs. Warm & alter `r12`-Disk-Cache (`bisect_stage1`)
Greedy (`temp=0`, `logprobs=3`, `max_new=64`, `r13` Looped `--spec 8`):
- **`1A` (alter `r12`-`.bcs`, 7.788 reused) vs. `1B` (Cold `r13`, 0 reused):** `first_token_diff = 2`, `mean_matched_lp_diff = 0.154`, beide sauber und kohärent (`57,7 %` vs. `59,3 %` Draft-Acc).
- **`1C` Warm Turn 2 (7.751 in VRAM reused) vs. Cold Turn 2:** **64/64 Tokens identisch**, `max_top1_lp_diff = 0.195`.
- **`1C` Warm Turn 3 (In-VRAM-Rewind auf 9.746) vs. Cold Turn 3:** `first_token_diff = 13`, `0.380` Logit-Swing.
- **`1D` Cold 2.500 Tokens über `pos = 12.288` (Multi-Block-Top-K-Grenze):** **`71,2 tok/s`**, **`1989/2219 = 90 %` Draft-Acc**, 0 Fehler.

### Stufe 2 — Einzelvariablen-Bisektion & realistische Repro bei `T=0.6, top_p=0.95` (`bisect_stage2`)
Exakter 2-Turn-Prompt auf Basis des originalen 7.788-Token-Open-WebUI-Tools-Präfix (`8.459` Tokens, 0 reused, **`temp=0.6, top_p=0.95, seed=42`**, `max_new=3500`):

| Arm | Konfiguration | Gen-Tok | Decode | Draft-Acc | Qualität |
|---|---|---:|---:|---:|---|
| `2A` | Stock (`--spec 8`) | 287 (Stop) | `51,1 tok/s` | `49,8 %` | 100 % sauber (`ask_user`-Call) |
| `2B` | Looped `cd_omega=0.0` (`--spec 8`) | 2.717 (Stop) | `47,0 tok/s` | **`79,4 %`** | 100 % sauber + komplettes SVG |
| `2C` | Looped `cd_omega=0.25` (`--spec 8 --no-prompt-skip`) | 3.322 (Stop) | **`53,3 tok/s`** | **`78,4 %`** | 100 % sauber + komplettes SVG |
| `2D` | Looped `cd_omega=0.25` (`--spec 0`) | 3.500 | `38,1 tok/s` | — | 100 % sauber + komplettes SVG |

**Schlüssel-Erkenntnis aus Stufe 2:**
1. Bei `temp=0.6, top_p=0.95` war das Problem **komplett verschwunden** — **und** der Speed lag sofort bei **`47–53 tok/s` (`78–79 %` Draft-Acc)**!
2. Einzige noch offene Anomalie: Bei Greedy (`temp=0`) auf `10.619` Tokens trat zwischen `--spec 8` und `--spec 0` ein **`0.462`-Logit-Swing auf Token 0** auf, und bei `--prompt-skip` vs. `--no-prompt-skip` `mean_matched_lp_diff = 0.219`.

### Stufe 3 — Sampling-Defaults, Greedy-Drift-Ursache, RAM-Park & `T > 1`-Parität (`bisect_stage3`, `3B`, `3C`)

#### 3.1 Entdeckung der `.basalt`-Sampling-Defaults
Auslesen von `serve.engine.modelfile.sampling_defaults(meta)` über alle vier Modelle auf dem Server:

| `.basalt`-Modell | GGUF `sampling_defaults` | Tail-Schutz? |
|---|---|---|
| `Qwen3.8-FN-NVFP4-DQ6_K.basalt` | `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0` | **Stark** (`top_k=20` + `top_p=0.95`) |
| `ERNIE-5.5-Flash-Preview-MXFP4.basalt` | `temperature=1.0, top_p=0.95, top_k=0` | **Ja** (`top_p=0.95`) |
| `Hy4-flash-Hybrid-25L-Q5_K-16L-Q4_K-Q5_K.basalt` | `temperature=0.9, top_p=1.0, top_k=-1` | Leicht (`T=0.9`, Q4/Q5-Quant) |
| **`DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS.basalt`** | **`temperature=1.0, top_p=1.0, top_k=0`** | **KEINER** (`min_p=0`, alle 129.280 Tokens offen!) |

#### 3.2 Vollständige kontrollierte Sampling-Matrix (exakter 8K-Chat, `--gpu 1,0`, `r13`)
Alle `3B1`, `3B2`, `3B5`, `3B6` liefen im **identischen Engine-Prozess** unmittelbar hintereinander — einzige Variable war das Sampling:

| Arm | Modell / Loop | `--spec` | Prompt | Sampling | Decode | Draft-Acc | Beobachtung |
|---|---|---:|---:|---|---:|---:|---|
| `3B4` | Stock | `8` | `7,8K / 8,5K` | `T=1.0, P=1.0, K=0` | `48,0 / 54,2 tok/s` | `43,0 / 58,9 %` | **Sauber** (klare Erklärung + `ask_user`) |
| **`3B1`** *(Live, s=42)* | **Looped `cd=0.25`** | **`8`** | `7,8K / 8,5K` | **`T=1.0, P=1.0, K=0`** | **`33,5 / 36,2 tok/s`** | **`23,6 / 36,3 %`** | **Exakte Live-Repro:** Turn 1 halluziniert `host_address`/`billing page`; Turn 2 Stutter (`Run. Fine. Go. Final.`) + gebrochenes Deutsch |
| **`3B2`** *(Live, s=1337)* | **Looped `cd=0.25`** | **`8`** | `7,8K / 8,5K` | **`T=1.0, P=1.0, K=0`** | **`38,2 / 34,7 tok/s`** | **`36,2 / 25,7 %`** | **Totaler Wortsalat:** *„beweglaufenden Teilchen“*, *„long GPT-8o“*, *„Grain criminals redden. Glassful against brandy yeah.“* |
| `3B3` | Looped `cd=0.0` | `8` | `7,8K / 8,5K` | `T=1.0, P=1.0, K=0` | `36,7 / 34,5 tok/s` | `26,9 / 31,1 %` | **Ebenfalls Wortsalat** (*„periodic call camel“*, *„some open stars“*) |
| `3B_spec0` (kurz) | Looped `cd=0.25` | `0` | **`18 Tok`** | `T=1.0, P=1.0, K=0` | `39,8 / 36,8 tok/s` | — | **Sauber** (DE & Code — erklärt sauberen LiveCodeBench-Overnight-Lauf!) |
| `3B_spec0` (8K) | Looped `cd=0.25` | `0` | `8,5K` | `T=1.0, P=1.0, K=0` | `38,3 tok/s` | — | **Selbst ohne `--spec 8`:** `seed=42` halluziniert direkt nach `</think>` (*„OLD → NEW … tearjester / terrashedend“*) |
| **`3B5`** | **Looped `cd=0.25`** | **`8`** | `8,5K` | **`T=1.0, P=0.95, min_p=0.05`** | **`42,1 tok/s`** | **`64,8 %`** | **100 % sauber!** Natürliches Stop (1.201 Tok), klares Deutsch + Diagramm |
| **`3B6`** | **Looped `cd=0.25`** | **`8`** | `8,5K` | **`T=0.6, P=0.95, min_p=0.05`** | **`54,8 tok/s`** | **`86,9 %`** | **100 % sauber + +58 % schneller!** Vollständiger `write_note`-SVG-Tool-Call |

#### 3.3 Quantitativer Beweis: `T > 1` (`--spec 8`) vs. striktes `T = 1` + Tail-Masse (`bisect_stage3c`)
Um einen versteckten Bug in `--spec 8` (`185b6688`: `loop_head_g_`, `pass_ring_`, Reject-Rollback bei ~70 % Ablehnung) endgültig auszuschließen, wurden 96 Tokens unter starker Reject-Last (`T=1.0, top_p=1.0, top_k=0`) erzeugt und im **selben Engine-Prozess** (identischer VRAM-Expert-Tier) nach Rewind Token-für-Token mit striktem `T = 1` (`max_new=1`) nachgerechnet:

| Modus (`T=1.0, P=1.0`, 96 Tok) | `spec=8` vs. `T=1` Top-1-Match | `mean_lp_diff` | Ø Top-1-Prob (`T=1`) | Ø Top-5-Masse (`T=1`) | **Tail außerhalb Top-5** | **Gezogen außerhalb Top-5** |
|---|---:|---:|---:|---:|---:|---:|
| **Looped `cd=0.25`** | **94 / 96 (`97,9 %`)** | `0.292` | `65,3 %` | `87,3 %` | **`12,7 %` (3,0× Stock)** | **`17 / 96` (`17,7 %` — 8,5× Stock!)** |
| **Looped `cd=0.0`** | **96 / 96 (`100,0 %`)** | `0.540` | `97,5 %`* | `99,0 %`* | `1,0 %`* | `0 / 96`* |
| **Stock (Kontrolle)** | **93 / 96 (`96,9 %`)** | `0.522` | `77,7 %` | `95,8 %` | **`4,2 %`** | **`2 / 96` (`2,1 %`)** |

*\*Hinweis: `cd=0.0` auf `turn3` lief im synthetischen `Notiz 119:`-Fortsetzungsmuster mit extrem hoher Vorhersagbarkeit; auf dem offenen deutschen `Teilchenmodell`-Prompt brach auch `cd=0.0` (`3B3`) bei `T=1.0, P=1.0` auf `26,9–31,1 %` Draft-Acc und Wortsalat ein.*

**Bewiesene Schlussfolgerungen aus 3A, 3C und Part C:**
1. **`--spec 8` im Looped-Modus ist 100 % verlustfrei und bugfrei:** Top-1-Übereinstimmung gegen striktes `T=1` ist sogar höher als bei Stock (`97,9–100 %` vs. `96,9 %`).
2. **Der Greedy-Token-0-Jitter (`0.05–0.46` Logits) ist kein Loop- und kein `--prompt-skip`-Bug:**
   - Auch **Stock ohne Loop** zeigt `max_top1_lp_diff = 0.317` (`mean = 0.114`) zwischen `--spec 8` (45 VRAM-Experts/Layer auf GPU 0) und `--spec 0` (62 VRAM-Experts/Layer) — reine `IQ2_XXS` GPU-(`Q8_1`-MMQ/MMVQ) vs. CPU-(`Q8_K`-AVX2) Rundungsdifferenz durch unterschiedliche Expert-Zuordnung.
   - Selbst zwei identische Cold-Läufe im selben Prozess (`A1_run1` vs. `A1_run2`, `--no-prompt-skip`) unterscheiden sich durch dynamische LRU-Expert-Promotion um `mean = 0.054`.
   - `--prompt-skip` vs. `--no-prompt-skip` (`A3_skip_fresh` vs. `A1_noskip`) lag mit `mean = 0.046` sogar unter dem normalen LRU-Jitter.
3. **RAM-Park → Odd-Checkpoint-Restore ist 100 % sauber (`Part C`):**
   - Erzwungenes `conversation cache: restored 9746 tokens (checkpoint) in 2.0 ms; parked=1 bytes=8088608` gegen Cold-Prefill auf `10.516` Tokens ergab **`mean_matched_lp_diff = 0.022`** (halb so groß wie normaler LRU-Jitter!).

### Stufe 4 — Produktions-Konfiguration & Live-Verifikation
In `/data/basalt_config.json` (Backup: `/data/basalt_config.json.vor-sampling-fix.bak`) gesetzt und alte `r12`-`.bcs`-Dateien im aktiven Cache geleert:

```json
{
  "alias": "DeepSeek-V4.1-Flash-1017-Looped",
  "temperature": 0.7,
  "top-p": 0.95,
  "min-p": 0.05
}
```
*(Und für `DeepSeek-V4.1-Flash-1017` Stock: `"top-p": 0.95, "min-p": 0.05` als Tail-Schutz.)*

**Wichtige Präzedenz-Regel (`serve/server.py:279` & `serve/service.py:1544`):**
`Client-Request` > `basalt_config.json (pro Modell)` > `.basalt` GGUF-Metadaten.  
Open WebUI (`params={}`) erbt somit sauber `0.7 / 0.95 / 0.05`, während explizite Eval-Skripte (z. B. LiveCodeBench mit `temperature=1.0`) weiterhin ihre eigenen Parameter erzwingen können.

**Live-Verifikation (`:8005/v1/chat/completions`, ohne Sampling-Parameter im Request):**
- `/props`: `{'temperature': 0.7, 'top_p': 0.95, 'min_p': 0.05}` aktiv bestätigt.
- **Turn 1** (*„Erkläre das Teilchenmodell einfach und klar auf Deutsch.“*): **`47,5 tok/s`**, 2.000 Tok, glasklares Deutsch.
- **Turn 2** (*„kannst du ein ein bild dazu erstellen“*): **`42,2 tok/s`**, 689 Tok (natürliches Stop in `18,7 s`, `52,7 %` Draft-Acc), glasklares Deutsch + saubere 3-Spalten-Teilchenmodell-Skizze.

---

## 4. Bereits geprüfte & als sauber bestätigte Code-Invarianten

Diese Punkte wurden im Rahmen der Forensik direkt im Sourcecode und per Test geprüft und müssen bei einer künftigen Fehlersuche **nicht** erneut bei Null aufgerollt werden (sofern die jeweiligen Dateien unverändert sind):

- `peer_regions` (Split-Card-Turn-State): vollständig gespeichert und wiederhergestellt in `checkpoint_transfer.cpp`, `session_engine.cpp`, `runtime.cpp`.
- `kv_source(il) = {2, 8, 14, 20} < core_start = 24`: `compress_sub` läuft nie innerhalb des Loop-Cores `[24, 36)`.
- `q_norm_q8_1` (`src/models/deepseek41/kernels/q_path.cu`): normalisiert `qr_` in-place vor `wq_b`-LoRA.
- LoRA-Scratch-Isolation (`ops_kernels.cpp`): `lora_sc_br_` (Branch-Stream `br_[0]`) und `lora_sc_` (Main-Stream) sind getrennt — kein Stream-Race.
- `prefill_ffn.cpp` (`ahead_sched_`) und `prefill.cpp` (`eff_layers = n_layers + (passes - 1) * core_len`): berücksichtigen alle Loop-Passes korrekt.
- `attn_index_parity` (`test_top_rows`): bit-exakte Multi-Block- vs. One-Block-Top-K-Parität über `12288`, `12289`, …, `1048576`.

---

## 5. Wiederverwendbares Diagnose-Playbook (falls Symptome erneut auftreten)

Falls auf einem Looped-Modell oder Low-Bit-Quant (`IQ2_XXS`, `IQ3`, `NVFP4`, neuer Adapter-Checkpoint) erneut Halluzinationen, Sprachzerfall oder ein unerwarteter Speed-Abfall auftreten, in genau dieser Reihenfolge vorgehen:

### Schritt 1 — Effektives Sampling & Draft-Acceptance prüfen (30 Sekunden)
1. `GET /props` auf dem laufenden Server abfragen und `default_generation_settings.params` prüfen:
   - Ist `top_p == 1.0` und `min_p == 0` und `top_k <= 0`? → **Sofort verdächtig auf Low-Bit + Looped!**
2. Server-Log auf `drafts accepted X of Y` prüfen:
   - **Signatur „Sampling-Tail“:** Draft-Acceptance fällt von ~65–85 % auf `< 40 %`, während `temp=0.6, top_p=0.95, min_p=0.05` sofort wieder `> 75 %` und sauberen Output liefert.
   - **Signatur „State-/KV-Korruption“:** Output ist **auch bei `temp=0.0` (Greedy)** kaputt oder zeigt fremde/abgeschnittene Sätze direkt ab Token 0–20.

### Schritt 2 — Cold vs. Warm / Cache isolieren (2 Minuten)
1. Identischen Prompt einmal **Warm** (mit aktivem Conversation-/Disk-Cache) und einmal **Cold** (`--prompt-cache 0 --conversation-cache-mib 0 --conversation-cache-disk-mib 0`) bei `temp=0.0, logprobs=5` laufen lassen:
   - Normale `IQ2_XXS` GPU/CPU-LRU-Abweichung: `mean_matched_lp_diff ≈ 0.02–0.15` (einzelne knappe Top-1/Top-2-Flips bis `~0.35` sind bei `IQ2_XXS` normal).
   - **Echter State-/Restore-Bug:** systematische Abweichungen `> 1.0–5.0` Logits über viele aufeinanderfolgende Tokens oder `ERR`/`kv_valid_`-Abbruch.
2. Nach jedem Engine-Upgrade (insbesondere Änderungen an Checkpoint-Formaten oder Loop-Struktur) alte `.bcs`-Dateien im Conversation-Cache-Verzeichnis sichern und leeren.

### Schritt 3 — `T > 1` (Speculative Verify) vs. striktes `T = 1` trennen (3 Minuten)
- 64–96 Tokens mit `--spec 8` und `logprobs=5` generieren, dann Slot 0 auf den Prompt zurückspulen und exakt dieselbe Tokenfolge mit `max_new=1` (strikt `T=1`) im **selben Prozess** nachrechnen:
  - Erwartung (gesund): `> 95 %` Top-1-Match, keine explosionsartige Divergenz nach abgelehnten Draft-Fenstern.
  - Gleichzeitig `1 - sum(exp(lp) for top5)` aus den `T=1`-Logprobs berechnen: liegt die Tail-Masse außerhalb Top-5 bei `> 10 %`, ist ein harter `top_p`/`min_p`-Filter zwingend nötig.

### Schritt 4 — Empfohlene Sampling-Profile für Looped DeepSeek (`IQ2_XXS`)

| Einsatzprofil | Empfohlene Parameter | Erwartete Draft-Acc | Erwarteter Decode |
|---|---|---:|---:|
| **Alltags-Chat / Open WebUI (Standard)** | `temperature: 0.7`, `top-p: 0.95`, `min-p: 0.05` | `~55–75 %` | `~42–50 tok/s` |
| **Maximal stabil / höchster Speed / Tool-Calls** | `temperature: 0.6`, `top-p: 0.95`, `min-p: 0.05` | `~78–87 %` | `~50–55 tok/s` |
| **Kreativer / näher am Base-Default** | `temperature: 1.0`, `top-p: 0.95`, `min-p: 0.05` | `~60–65 %` | `~42 tok/s` |
| **Unbedingt vermeiden (auf `IQ2_XXS` + Looped)** | `temperature: 1.0`, `top-p: 1.0`, `top-k: 0`, `min-p: 0` | `23–36 %` | `33–36 tok/s` *(Halluzinationsgefahr!)* |
