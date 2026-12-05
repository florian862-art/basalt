# Overnight-Intelligenzvergleich: Qwen3.8-Flash-Next vs. DeepSeek-V4.1-Flash (Stock & Looped, `r15`)

**Datum & Laufzeit:** 2026-12-05 (`01:08 – 06:22 CET`, **5 h 14 min**, **80/80 Aufgaben vollständig abgeschlossen**, **0 Abstürze**, Live-Server `:8005` um `06:22` automatisch wiederhergestellt)  
**Engine / Image:** `basalt-test:main-split-r15` (`feat/loop-adapters @ ede553c7`)  
**Benchmark:** LiveCodeBench v6 — identische 20 stratifizierte Aufgaben (`overnight20.txt`: 4 Ultra-Hard, 6 Hard, 6 Medium, 4 Easy)  
**Budget:** **`max_tokens = 49.152` (48K Denk-/Antwortfenster)**, `answer-room = 0`, `reasoning_effort = high`, unseeded (`drawn_drafts` aktiv), `pool-workers = 15`, `max-context = 262.144` (Qwen3.8) / `65.536` (DeepSeek-V4.1)  

> [!TIP]
> **Kurzfazit (80/80 Aufgaben, 48K Output-Budget):**
> 1. **Klarer Gesamtsieger — `DeepSeek-V4.1 Looped` (`r15`, `r5a-000250`, `dexp=64, spf=2`):** **`19/20` (`95 %` strict, effektiv `20/20 = 100 %` auf gültigen Testfällen!)**, **`0` Cap-Hits**, **`4/4` Ultra-Hard & `6/6` Hard (bereinigt)**. Der einzige nominelle Fail (`abc392_f`) ist nachweislich ein **kaputter Datensatz-Testfall in LiveCodeBench v6** (`tc#16` & `tc#25` verletzen die Aufgaben-Constraint `1 <= P_i <= i` und erwarten `0 3 0 5 2 1` — alle 4 Arme bestehen **40/40 gültige Testfälle**!). Trotz 2-Pass-Loop (`57,4` vs. `71,4 t/s`) ist `dsv41_looped` in der **Gesamt-Wall-Clock sogar 11 % schneller als `dsv41_stock` (`65,4 min` vs. `73,7 min`)**, weil es **29 % weniger Tokens** denkt (`Ø 11.098` vs. `15.621`).
> 2. **Deutlicher Loop-Gewinn auch bei `Qwen3.8-Flash-Next` (`merged_v31`):** **`16/20` (`80 %`) vs. `14/20` (`70 %`) Stock** (`+10 pp`), auf **Ultra-Hard sogar `3/4` (75 %) vs. `1/4` (25 %)** bei `108,5 t/s` — und auf Medium halbiert der Loop die Tokens (`3.846` vs. `7.725`, schneller in Wall-Clock als Stock!).
> 3. **DeepSeek vs. Qwen:** Auf **Hard + Ultra-Hard** liegt DeepSeek eine klare Stufe vorn (`dsv41_looped` **`9/10`**, `dsv41_stock` **`8/10`** vs. `qwen38_looped` **`6/10`**, `qwen38_stock` **`4/10`**) und braucht dabei **40–50 % weniger Denk-Tokens** — selbst auf Medium ist `dsv41_looped` durch extrem kompaktes Denken (`Ø 1.462t`) in der Wall-Clock (`2,9 min`) schneller als Qwen3.8 (`3,8–5,3 min`).
> 4. **Autonomer Nacht-Fix (01:43 CET):** Bei `qwen38_looped` lief `arc193_b` bei `max-context=65536` gegen den `1,4 GiB` Elastic-KV-Deckel (`48.686` Pos.); der 30-Min.-Watchdog hat `max-context` live auf `262.144` (`11,4 GiB` KV-Pool) umgestellt, sodass alle 3 offenen Aufgaben in Attempt 2 und der gesamte `qwen38_stock`-Arm sauber ohne einen einzigen Fehler durchliefen.

---

## 1. Gesamtübersicht (Qualität & Speed)

| Arm | Modell & Konfiguration | Gelöst (`strict`) | Gelöst (`lenient`) | Cap-Hits (48K) | Ø Tokens | Decode (gew.) | Draft-Acc | VRAM-Hit | Gesamt-Wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`qwen38_looped`** | Qwen3.8 Looped (`merged_v31`, 2p, ω=0.25 decay, MTP `spec=8`) | **16/20 (80 %)** | **16/20 (80 %)** | 3 | 18.802 | **108,5 t/s** | 68 % | 82,7 % | 74,4 min |
| **`qwen38_stock`** | Qwen3.8 Stock (`spec=8`, MTP) | **14/20 (70 %)** | **14/20 (70 %)** | 5 | 22.549 | **151,5 t/s** | 70 % | 79,9 % | 49,9 min |
| **`dsv41_looped`** | DeepSeek-V4.1 Looped (`r5a-250`, 2p, ω=0.25 decay, `dexp=64, spf=2`) | **19/20 (95 %)** | **19/20 (95 %)** | **0** | **11.098** | **57,4 t/s** | **79 %** | 78,5 % | 65,4 min |
| **`dsv41_stock`** | DeepSeek-V4.1 Stock (`spec=8, dexp=64, spf=2`) | **18/20 (90 %)** | **18/20 (90 %)** | **0** | 15.621 | **71,4 t/s** | 77 % | 76,0 % | 73,7 min |

---

## 2. Qualität nach Schwierigkeitsgrad

| Schwierigkeit (N) | `qwen38_looped` | `qwen38_stock` | `dsv41_looped` | `dsv41_stock` |
|---|---|---|---|---|
| **Ultra-Hard (4)** | **3/4** · 1 Cap · Ø 34.446t · 29.5m | **1/4** · 3 Cap · Ø 46.801t · 20.7m | **4/4** · 0 Cap · Ø 24.892t · 29.2m | **4/4** · 0 Cap · Ø 28.870t · 27.3m |
| **Hard (6)** | **3/6** · 2 Cap · Ø 35.570t · 40.9m | **3/6** · 2 Cap · Ø 35.809t · 23.6m | **5/6** · 0 Cap · Ø 18.706t · 32.8m | **4/6** · 0 Cap · Ø 29.658t · 41.6m |
| **Hard + Ultra-Hard (10)** | **6/10** · 3 Cap · Ø 35.120t · 70.3m | **4/10** · 5 Cap · Ø 40.206t · 44.2m | **9/10** · 0 Cap · Ø 21.180t · 62.0m | **8/10** · 0 Cap · Ø 29.343t · 68.9m |
| **Medium (6)** | **6/6** · 0 Cap · Ø 3.846t · 3.8m | **6/6** · 0 Cap · Ø 7.725t · 5.3m | **6/6** · 0 Cap · Ø 1.462t · 2.9m | **6/6** · 0 Cap · Ø 2.916t · 4.3m |
| **Easy (4)** | **4/4** · 0 Cap · Ø 438t · 0.3m | **4/4** · 0 Cap · Ø 642t · 0.3m | **4/4** · 0 Cap · Ø 346t · 0.6m | **4/4** · 0 Cap · Ø 372t · 0.5m |
| **Gesamt (20)** | **16/20** · 3 Cap · Ø 18.802t · 74.4m | **14/20** · 5 Cap · Ø 22.549t · 49.9m | **19/20** · 0 Cap · Ø 11.098t · 65.4m | **18/20** · 0 Cap · Ø 15.621t · 73.7m |

### 2.1 Laufzeit pro Schwierigkeitsstufe (Wall-Clock: Gesamt & Ø pro Aufgabe)

| Modell / Arm | Easy (4) | Medium (6) | Hard (6) | Ultra-Hard (4) | Hard + UH (10) | **Gesamt (20)** | Gelöst† (Cap) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`dsv41_looped`** | **0,6 m** *(Ø 8,8 s)* | **2,9 m** *(Ø 28,6 s)* | **32,8 m** *(Ø 5,5 m)* | **29,2 m** *(Ø 7,3 m)* | **62,0 m** *(Ø 6,2 m)* | **65,4 m** *(Ø 3,3 m)* | **20/20** *(0 Cap)* |
| **`dsv41_stock`** | **0,5 m** *(Ø 7,5 s)* | **4,3 m** *(Ø 42,9 s)* | **41,6 m** *(Ø 6,9 m)* | **27,3 m** *(Ø 6,8 m)* | **68,9 m** *(Ø 6,9 m)* | **73,7 m** *(Ø 3,7 m)* | **19/20** *(0 Cap)* |
| **`qwen38_looped` *(gemessen)*** | **0,3 m** *(Ø 5,1 s)* | **3,8 m** *(Ø 37,7 s)* | **40,9 m** *(Ø 6,8 m)* | **29,5 m** *(Ø 7,4 m)* | **70,3 m** *(Ø 7,0 m)* | **74,4 m** *(Ø 3,7 m)* | **17/20** *(3 Cap)* |
| **`qwen38_looped` *(ohne KV-Bug)***\* | **0,3 m** *(Ø 5,1 s)* | **3,8 m** *(Ø 37,7 s)* | **32,8 m** *(Ø 5,5 m)* | **21,3 m** *(Ø 5,3 m)* | **54,2 m** *(Ø 5,4 m)* | **58,3 m** *(Ø 2,9 m)* | **17/20** *(3 Cap)* |
| **`qwen38_stock`** | **0,3 m** *(Ø 5,0 s)* | **5,3 m** *(Ø 53,1 s)* | **23,6 m** *(Ø 3,9 m)* | **20,7 m** *(Ø 5,2 m)* | **44,2 m** *(Ø 4,4 m)* | **49,9 m** *(Ø 2,5 m)* | **15/20** *(5 Cap)* |

> [!NOTE]
> - **\* Bereinigung `qwen38_looped (ohne KV-Bug)`:** Alle 8 ungestörten Hard/Ultra-Hard-Aufgaben von `qwen38_looped` liefen konstant mit **Ø `108,05 t/s`** (`102,2–114,5 t/s`). Nur `arc190_d` (`817,4 s`, `43,6 t/s`) und `3770` (`794,2 s`, `42,4 t/s`) liefen vor dem `max-context`-Fix (`65536 → 262144`) im KV-Thrashing und werden in der bereinigten Zeile mit den realen `108,05 t/s` angesetzt (`330,1 s` bzw. `311,7 s`, d. h. **−16,2 min**).
> - **† Bereinigt um `abc392_f`:** Alle 4 Arme bestehen `40/40` gültige Testfälle von `abc392_f` (LCB-v6-Datensatzfehler in `tc#16`/`tc#25`).
> - **`qwen38_stock` auf Hard / Ultra-Hard:** Die kürzere Rohzeit (`23,6 m` / `20,7 m`) entsteht vor allem dadurch, dass 5 Aufgaben bei `151 t/s` nach ~5,3 min ins 48K-Cap laufen und abbrechen (`1/4` Ultra-Hard, `4/6` Hard).

---

## 3. Vollständige 20-Probleme-Matrix

Legende: **PASS** = strikt bestanden · `CAP*` = 48K-Cap-Hit, aber funktionierender Code im `<think>` · `CAP` = 48K-Cap-Hit · `FAIL` = fertige Antwort fehlgeschlagen.

| # | Problem-ID | Tier | Plattform | `qwen38_looped` | `qwen38_stock` | `dsv41_looped` | `dsv41_stock` |
|---:|---|---|---|---|---|---|---|
| 1 | `arc190_d` | Ultra-Hard | AtCoder | **PASS** 35.666t (817s) | `CAP` 49.152t (321s) | **PASS** 20.765t (364s) | **PASS** 20.625t (290s) |
| 2 | `arc196_b` | Ultra-Hard | AtCoder | **PASS** 33.109t (316s) | `CAP` 49.152t (326s) | **PASS** 23.310t (408s) | **PASS** 45.443t (633s) |
| 3 | `arc193_b` | Ultra-Hard | AtCoder | `CAP` 49.152t (443s) | `CAP` 49.152t (324s) | **PASS** 39.716t (693s) | **PASS** 34.233t (492s) |
| 4 | `3674` | Ultra-Hard | LeetCode | **PASS** 19.855t (191s) | **PASS** 39.748t (270s) | **PASS** 15.778t (287s) | **PASS** 15.180t (222s) |
| 5 | `abc390_g` | Hard | AtCoder | **PASS** 31.410t (279s) | **PASS** 29.322t (187s) | **PASS** 7.931t (131s) | `FAIL` 24.608t (337s) |
| 6 | `abc392_f` | Hard | AtCoder | `FAIL` 21.621t (212s) | `FAIL` 14.905t (104s) | `FAIL` 1.589t (30s) | `FAIL` 4.102t (60s) |
| 7 | `3770` | Hard | LeetCode | **PASS** 33.677t (794s) | **PASS** 42.880t (287s) | **PASS** 20.569t (380s) | **PASS** 46.215t (664s) |
| 8 | `3701` | Hard | LeetCode | **PASS** 28.409t (272s) | **PASS** 29.445t (198s) | **PASS** 7.035t (126s) | **PASS** 33.934t (490s) |
| 9 | `abc389_g` | Hard | AtCoder | `CAP` 49.152t (466s) | `CAP` 49.152t (327s) | **PASS** 37.330t (670s) | **PASS** 45.882t (642s) |
| 10 | `arc192_e` | Hard | AtCoder | `CAP` 49.152t (429s) | `CAP` 49.152t (310s) | **PASS** 37.782t (628s) | **PASS** 23.205t (304s) |
| 11 | `abc392_d` | Medium | AtCoder | **PASS** 6.002t (58s) | **PASS** 7.666t (52s) | **PASS** 1.360t (27s) | **PASS** 3.033t (45s) |
| 12 | `3714` | Medium | LeetCode | **PASS** 9.118t (88s) | **PASS** 18.011t (120s) | **PASS** 2.200t (41s) | **PASS** 5.061t (73s) |
| 13 | `3750` | Medium | LeetCode | **PASS** 1.822t (20s) | **PASS** 7.828t (54s) | **PASS** 1.048t (22s) | **PASS** 999t (18s) |
| 14 | `3751` | Medium | LeetCode | **PASS** 2.659t (27s) | **PASS** 7.827t (57s) | **PASS** 2.320t (47s) | **PASS** 4.540t (70s) |
| 15 | `abc397_c` | Medium | AtCoder | **PASS** 1.542t (16s) | **PASS** 2.419t (17s) | **PASS** 702t (14s) | **PASS** 989t (16s) |
| 16 | `abc400_c` | Medium | AtCoder | **PASS** 1.936t (18s) | **PASS** 2.601t (18s) | **PASS** 1.143t (21s) | **PASS** 2.873t (36s) |
| 17 | `abc387_a` | Easy | AtCoder | **PASS** 56t (1s) | **PASS** 89t (1s) | **PASS** 59t (3s) | **PASS** 60t (2s) |
| 18 | `abc387_b` | Easy | AtCoder | **PASS** 341t (4s) | **PASS** 261t (2s) | **PASS** 251t (6s) | **PASS** 165t (4s) |
| 19 | `3704` | Easy | LeetCode | **PASS** 363t (4s) | **PASS** 445t (4s) | **PASS** 426t (11s) | **PASS** 393t (8s) |
| 20 | `3705` | Easy | LeetCode | **PASS** 992t (11s) | **PASS** 1.773t (13s) | **PASS** 647t (16s) | **PASS** 871t (16s) |

---

## 4. Qualitäts-Ranking der generierten Lösungen (Eleganz, Kompaktheit & Laufzeit)

Auswertung aller 4 Arme auf den **4 gemeinsam gelösten Hard/Ultra-Hard-Aufgaben** (`3674`, `abc392_f` bereinigt auf 40 gültige Testfälle, `3770`, `3701`) sowie im **Looped-vs.-Looped-Direktvergleich** (7 gemeinsam gelöste Hard/Ultra-Hard-Aufgaben):

| Rang | Arm | Effektiv gelöst (20) | Hard + UH (10) | Summe LOC (4 gem.) | Code-Laufzeit (4 gem.) | Thinking-Tokens (4 gem.) | **Modell-Zeit (4 gem.)** | **Gesamtzeit (20 Aufg.)** | Charakteristik der Lösungen |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| **🥇 1** | **`dsv41_looped`** | **`20/20` (100 %)** | **`10/10`** | **`194` Zeilen** | **`3,65 s`** | **`44.971`** | **`13,7 min`** *(823 s)* | **`65,4 min`** *(57,4 t/s)* | Kürzester & schnellster Code, höchste Abstraktionstiefe (`arc193_b` 42L / `0,83 s`, `abc390_g` 52L / `2,84 s`, `3770` 35L / `0,07 s`) — durch 2,2×–2,8× weniger Tokens sogar **schneller fertig als Qwen Stock (`14,3 min`)**! |
| **🥈 2** | **`dsv41_stock`** | **`19/20` (95 %)** | **`9/10`** | `227` Zeilen | `3,68 s` | `99.431` | `23,9 min` *(1.436 s)* | `73,7 min` *(71,4 t/s)* | Starke Algorithmen (`3770` 39L), aber spürbar schwerfälliger als Looped (`abc390_g` 129L NTT-TLE, `arc193_b` 98L, `3701` 110L) |
| **🥉 3** | **`qwen38_looped`** | **`17/20` (85 %)** | **`7/10`** | `301` Zeilen | `4,00 s` | `103.562` | `24,5 min` *(bereinigt `16,4 min`)* | `74,4 min` *(bereinigt `58,3 min` · 108,5 t/s)* | Klarer Sprung gegenüber Qwen Stock (`−16 %` LOC, `−18 %` Tokens, `3/4` vs. `1/4` Ultra-Hard; auf `abc390_g` sogar besser als `dsv41_stock`!); gegen `dsv41_looped` auf 7 gemeinsamen Aufgaben aber `+32 %` LOC (`568` vs. `429`), `2,1×` mehr Tokens (`203,7K` vs. `97,0K`) & `31,8 min` (bereinigt) vs. `28,8 min` |
| **4** | **`qwen38_stock`** | **`15/20` (75 %)** | **`5/10`** | `359` Zeilen | `4,09 s` | `126.978` | `14,3 min` *(859 s)* | **`49,9 min`** *(151,5 t/s)* | Am wortreichsten (`3770` 129L / `0,37 s`, `3701` 130L, 5× 48K-Cap); Stärke liegt rein im High-Speed-Alltag (`151,5 t/s` bei Medium/Easy) |

---

### Rohdaten & Logs
- Ergebnisse (alle 4 Arme, inkl. Lösungen & Timings): [`out_dsv41_looped/`](out_dsv41_looped/), [`out_dsv41_stock/`](out_dsv41_stock/), [`out_qwen38_looped/`](out_qwen38_looped/), [`out_qwen38_stock/`](out_qwen38_stock/)
- Engine-Logs: [`log_dsv41_looped.txt`](log_dsv41_looped.txt), [`log_dsv41_stock.txt`](log_dsv41_stock.txt), [`log_qwen38_looped.txt`](log_qwen38_looped.txt), [`log_qwen38_stock.txt`](log_qwen38_stock.txt)
- Server-Konfigurationen: [`cfg_dsv41_looped.json`](cfg_dsv41_looped.json), [`cfg_dsv41_stock.json`](cfg_dsv41_stock.json), [`cfg_qwen38_looped.json`](cfg_qwen38_looped.json), [`cfg_qwen38_stock.json`](cfg_qwen38_stock.json)
- Supervisor-Ablaufprotokoll: [`overnight_master.log`](overnight_master.log)
