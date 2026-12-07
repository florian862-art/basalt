# Basalt Fork — Tests, Benchmarks & Referenzergebnisse

Zentraler Test-Ordner für alle fork-spezifischen Regressions-, Performance- und Intelligenztests (bewusst unter `fork/tests/` isoliert, damit es keine Kollisionen mit dem Upstream-`tests/`-Ordner von `jesdga95/basalt` gibt).

| Unterordner | Zweck | Einstieg |
|---|---|---|
| **[`regression-suite/`](regression-suite/README.md)** | 5-stufige automatisierte Regressions-, Parity- & Speed-Suite gegen feste Hardware-Baselines (`fast`, `gpu-parity`, `live-smoke`, `bench`, `live-full`) | `python3 fork/tests/regression-suite/run_regression.py --tier fast` |
| **[`intelligence-bench/`](intelligence-bench/README.md)** | Reproduzierbarer **LiveCodeBench-v6-Intelligenztest** (`lcb_eval.py`, `build_report.py`, Sets `overnight20` / `smoke4` / `fast4`) für beliebige Modelle (Stock & Looped) | `python3 fork/tests/intelligence-bench/lcb_eval.py --help` |
| **[`reference-results/`](reference-results/looping-2026-12-05-r15/REPORT.md)** | Gespeicherte Referenzläufe inkl. Roh-`results.jsonl`, generierten Lösungen, Configs & Engine-Logs (aktuell: **[`looping-2026-12-05-r15/`](reference-results/looping-2026-12-05-r15/)** — 80/80 Qwen3.8 vs. DeepSeek-V4.1 Stock & Looped) | `python3 fork/tests/intelligence-bench/build_report.py` |
