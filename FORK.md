# Basalt Fork (`florian862-art/basalt` — `feat/basalt-all-in-one`)

Übersicht über die fork-spezifische Dokumentation, Referenz-Konfigurationen (Home-Rig & HP Z4), Tests und Benchmark-Referenzergebnisse. Alle Dateien liegen bewusst unter [`fork/`](fork/README.md), um künftige Rebases/Merges gegen Upstream (`jesdga95/basalt`) konfliktfrei zu halten.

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
