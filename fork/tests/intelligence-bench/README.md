# Basalt Intelligence Benchmark (LiveCodeBench v6 — `overnight20`)

Reproduzierbarer Coding- & Reasoning-Intelligenztest gegen beliebige laufende Basalt-Modelle (oder jeden OpenAI-kompatiblen Endpoint) inkl. der **vollständigen 80/80-Referenzergebnisse & Engine-Logs** aus dem Nachtlauf vom `2026-12-05` (`basalt-test:main-split-r15`, Qwen3.8 vs. DeepSeek-V4.1, Stock & Looped).

---

## 1. Struktur

| Pfad | Inhalt |
|---|---|
| [`lcb_eval.py`](lcb_eval.py) | LiveCodeBench-v6-Runner (`pass@1`, `strict` & `lenient`, `drawn_drafts`-kompatibel via `--seed -1`, `--top-k`, `--min-p`, fortsetzbar / resumable) |
| [`build_report.py`](build_report.py) | Vergleichsreport-Generator für beliebige neue Läufe gegen die gespeicherten Referenz-Arme (Gesamtscore, Laufzeit je Schwierigkeitsstufe, Aufgaben-Matrix) |
| [`sets/overnight20.txt`](sets/overnight20.txt) | Stratifiziertes **20-Aufgaben-Referenzset** (`4` Ultra-Hard, `6` Hard, `6` Medium, `4` Easy — AtCoder & LeetCode) |
| [`sets/gauntlet20.txt`](sets/gauntlet20.txt) | Reines **20-Aufgaben-Härte-Set** ohne Easy/Medium (`10` Ultra-Ultra-Hard `ARC-D/E` + `10` Ultra-Hard `ARC-C`/`ABC-G`; ~2,5–3,1 h pro Arm, 2 Arme sicher in < 7 h) |
| [`sets/smoke4.txt`](sets/smoke4.txt) | `4` Ultra-Hard-Aufgaben für schnelle Qualitäts-Stichproben (~20–30 min) |
| [`sets/fast4.txt`](sets/fast4.txt) | `4` Easy-Aufgaben für Smoke-Checks (~30 s) |
| [`../reference-results/looping-2026-12-05-r15/`](../reference-results/looping-2026-12-05-r15/) | Vollständige Referenz-Ergebnisse (`REPORT.md`, alle 4×20 `results.jsonl` inkl. generiertem Code, `summary.json`, `cfg_*.json`, Engine-Logs `log_*.txt` & `overnight_master.txt`) |

---

## 2. Schnellstart — eigenes Modell testen

### Schritt 1: LiveCodeBench-v6-Datensatz einmalig herunterladen (`~129 MB`, git-ignoriert)
```bash
curl -L -o fork/tests/intelligence-bench/test6.jsonl \
  "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test6.jsonl"
```

### Schritt 2: Beliebiges laufendes Modell auf Basalt (`:8005`) evaluieren

> **Wichtig für faire Vergleiche mit der Referenz (`r15`):**
> - `--max-tokens 49152` (48K Denk-/Antwortfenster), `--effort high`, `--seed -1` (unseeded → schaltet `drawn_drafts` frei)
> - Sampling passend zum Modell wählen (z. B. DeepSeek: `--temperature 0.7 --top-p 0.95 --top-k 64 --min-p 0.05`; Qwen3.8: `--temperature 1.0 --top-p 0.95 --top-k 20`)
> - Bei aktivem API-Key auf `:8005` einfach `--api-key-file /pfad/zur/keydatei` mitgeben (oder `api_key.txt`, git-ignoriert).

```bash
# Beispiel 1: Neues DeepSeek-Pack (z. B. UD-Q2_K_XL Looped) auf allen 20 Aufgaben testen
python3 fork/tests/intelligence-bench/lcb_eval.py \
  --server http://127.0.0.1:8005 \
  --model DeepSeek-V4.1-Flash-1017-Looped \
  --problems fork/tests/intelligence-bench/test6.jsonl \
  --ids fork/tests/intelligence-bench/sets/overnight20.txt \
  --arm dsv41_q2kxl_looped \
  --out fork/tests/intelligence-bench/runs/out_dsv41_q2kxl_looped \
  --max-tokens 49152 --effort high \
  --temperature 0.7 --top-p 0.95 --top-k 64 --min-p 0.05 --seed -1

# Beispiel 2: Schnelle Ultra-Hard-Stichprobe (4 Aufgaben) auf Hy4-flash oder ERNIE-5.5
python3 fork/tests/intelligence-bench/lcb_eval.py \
  --server http://127.0.0.1:8005 \
  --model ernie-5.5-flash-preview-mxfp4 \
  --problems fork/tests/intelligence-bench/test6.jsonl \
  --ids fork/tests/intelligence-bench/sets/smoke4.txt \
  --arm ernie55_smoke4 \
  --out fork/tests/intelligence-bench/runs/out_ernie55_smoke4 \
  --max-tokens 49152 --effort high --seed -1
```

*(Der Runner ist **resumable**: bereits in `results.jsonl` abgeschlossene Aufgaben werden bei erneutem Aufruf automatisch übersprungen.)*

### Schritt 3: Direkt mit dem Referenz-Nachtlauf vergleichen
```bash
python3 fork/tests/intelligence-bench/build_report.py \
  --arm dsv41_looped=fork/tests/reference-results/looping-2026-12-05-r15/out_dsv41_looped \
  --arm qwen38_looped=fork/tests/reference-results/looping-2026-12-05-r15/out_qwen38_looped \
  --arm dsv41_q2kxl_looped=fork/tests/intelligence-bench/runs/out_dsv41_q2kxl_looped \
  --log dsv41_looped=fork/tests/reference-results/looping-2026-12-05-r15/log_dsv41_looped.txt \
  --out fork/tests/intelligence-bench/runs/vergleich.md
```

---

## 3. Referenz-Ergebnisse (`2026-12-05`, `basalt-test:main-split-r15`)

Vollständiger Bericht inkl. Aufgaben-Matrix, Laufzeit pro Schwierigkeitsstufe und 4-Wege-Qualitätsranking: **[`../reference-results/looping-2026-12-05-r15/REPORT.md`](../reference-results/looping-2026-12-05-r15/REPORT.md)**

| Arm | Effektiv gelöst† (20) | Hard + UH† (10) | 48K Caps | Ø Tokens | Decode (gew.) | Gesamt-Wall |
|---|---:|---:|---:|---:|---:|---:|
| **`dsv41_looped`** (`r5a-250`, 2p, `ω=0.25`, `dexp=64`) | **`20/20` (100 %)** | **`10/10`** | **0** | **`11.098`** | `57,4 t/s` | **`65,4 min`** |
| **`dsv41_stock`** (`spec=8`, `dexp=64`) | `19/20` (95 %) | `9/10` | **0** | `15.621` | `71,4 t/s` | `73,7 min` |
| **`qwen38_looped`** (`merged_v31`, 2p, `ω=0.25`, MTP) | `17/20` (85 %) | `7/10` | 3 | `18.802` | `108,5 t/s` | `58,3 min`\* *(roh `74,4 min`)* |
| **`qwen38_stock`** (`spec=8`, MTP) | `15/20` (75 %) | `5/10` | 5 | `22.549` | `151,5 t/s` | `49,9 min` |

> **Bekannter LiveCodeBench-v6-Datensatzfehler (`abc392_f`):**  
> Die privaten Testfälle `tc#16` (`N=6, P=[3,3,2,5,4,6]`, erwartet `'0 3 0 5 2 1'`) und `tc#25` (`N=5, P_1=5, P_2=4`) verletzen die Aufgaben-Constraint `1 <= P_i <= i`. Alle 4 Referenz-Arme bestehen `40/40` gültige Testfälle von `abc392_f` — in der `strict`-Spalte taucht es deshalb als nominelles `FAIL` auf, in der bereinigten Spalte (`†`) als bestanden.
