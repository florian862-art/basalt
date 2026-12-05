# Basalt Fork (`florian862-art/basalt` — `feat/basalt-all-in-one`)

Übersicht über die fork-spezifische Dokumentation, Referenz-Konfigurationen (Home-Rig & HP Z4), Tests und Benchmark-Referenzergebnisse. Alle Dateien liegen bewusst unter [`fork/`](fork/README.md), um künftige Rebases/Merges gegen Upstream (`jesdga95/basalt`) konfliktfrei zu halten.

## Achievements des Snapshots [`consolidated-2026-12-05-r15`](https://github.com/florian862-art/basalt/tree/consolidated-2026-12-05-r15)

* **100 % LiveCodeBench-v6-Score mit Looped DeepSeek-V4.1 (`r5a-000250`):** **`20/20` (100 % bereinigt, `0` Cap-Hits, `10/10` Hard+Ultra-Hard)** bei kürzestem & schnellstem generierten Code im 4-Wege-Vergleich (`194` LOC vs. `227`/`301`/`359`) — und durch **−29 % weniger Denk-Tokens** in der Gesamt-Wall-Clock sogar **11 % schneller fertig als DeepSeek Stock (`65,4 min` vs. `73,7 min`)**.
* **+10 pp Qualitätssprung auf Qwen3.8-Flash-Next Looped (`merged_v31`):** **`17/20` (85 % bereinigt)** vs. `15/20` Stock, auf **Ultra-Hard `3/4` vs. `1/4`**, bei **`108,5 t/s`** und neuem **2-GPU 50/50 Looped Prompt-Split**.
* **+46 % schnellerer DeepSeek-Looped-Decode (verlustfrei):** Von `39,3 t/s` (`spec=0`) auf **`57,4 t/s`** (`acc = 79 %`, `hit = 78,5 %`) durch DSpark im Loop, CUDA-Graphs `L24–39`, lossless **`drawn_drafts`** (`+6–14 pp` Acc) und `--draft-experts 64` (`+20,6 %` auf Deutsch).
* **99K Looped-Prefill auf `2.704,8 tok/s` (`3.455 tok/s` Peak):** **`+22,1 %`** gegenüber `r14` durch `Split-Mode PeerShare` + `19*n → 11*n` Prefill-Workspace-Aliasing (`−1,25 GiB/GPU`, volle 8K-Chunks trotz `dexp=64`) + Windowed Short-Prompt (`< 48` tok, `lends=0`).
* **12 PRs bereits in Upstream `jesdga95/basalt` gemergt:** Darunter Dual-Link Peer-Bus (`#1140`), ERNIE-5.5 Long-Context Decode (`#1241`, `+50–85 %` @ 150K) & Elastic KV (`#1142`), Hy4-Hybrid-Packs (`#1239`), Qwen4Exp FP4-Fused-Fix (`#1227`) sowie die Multi-Slot-/Prompt-Split-Fixes `#1332` & `#1333`.
* **Hardware- & Quant-Reife (Home-Rig & HP Z4):** Teil-Spill-PCIe-Fix (`Paket 2`) ermöglicht BF16-nahes **`DeepSeek UD-Q2_K_XL`** (`PPL 2,738`, `KLD −37,9 %`) mit nur `0,1–0,2 %` Disk-Lookups; Opt-in `--split-peer-fetch N` (Default `0`) für Quad-/8-Kanal-Workstations wie die HP Z4; vollständige Reproduzierbarkeit über `fork/tests/` (5-Tier-Regressions-Suite + 80/80-LCB-v6-Referenz).

## Verzeichnisstruktur (`fork/`)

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

## Direkt-Links
* **Einstieg, PR-Status & Referenz-Configs (`basalt_config.json`):** [`fork/README.md`](fork/README.md)
* **Maßnahmenplan & Abschluss-Review (`M1–M4`, `Paket 1–3`, `r15`):** [`fork/documentation/LOOP-ACTION-PLAN.md`](fork/documentation/LOOP-ACTION-PLAN.md)
* **Recurrent Loop Adapters (CLI, Parameter & Benchmarks):** [`fork/documentation/LOOP-ADAPTERS.md`](fork/documentation/LOOP-ADAPTERS.md)
* **Performance-Referenz (`r15`, Stock & Looped):** [`fork/documentation/PERFORMANCE.md`](fork/documentation/PERFORMANCE.md)
* **Modellkarten & KLD-Evaluierungen (`Hy4`, `DeepSeek UD-Q2_K_XL`):** [`fork/documentation/MODELS-AND-EVALS.md`](fork/documentation/MODELS-AND-EVALS.md)
* **Halluzinations-Postmortem & Sampling-Playbook:** [`fork/documentation/LOOP-HALLUCINATION-ANALYSIS.md`](fork/documentation/LOOP-HALLUCINATION-ANALYSIS.md)
* **Tests & LiveCodeBench-v6-Intelligenztest:** [`fork/tests/README.md`](fork/tests/README.md) · [`fork/tests/intelligence-bench/README.md`](fork/tests/intelligence-bench/README.md) · [`fork/tests/regression-suite/README.md`](fork/tests/regression-suite/README.md)
* **80/80-Referenzergebnisse & Logs (`2026-12-05`, `r15`):** [`fork/tests/reference-results/looping-2026-12-05-r15/REPORT.md`](fork/tests/reference-results/looping-2026-12-05-r15/REPORT.md)
