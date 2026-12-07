#!/usr/bin/env python3
"""Compare LiveCodeBench v6 runs produced by lcb_eval.py (any models/arms).

Examples:
  # Summarize the bundled 2026-12-05 r15 reference run:
  python3 fork/tests/intelligence-bench/build_report.py

  # Compare a new model run against the bundled reference arms:
  python3 fork/tests/intelligence-bench/build_report.py \
      --arm dsv41_looped=fork/tests/reference-results/looping-2026-12-05-r15/out_dsv41_looped \
      --arm hy4_quality=fork/tests/intelligence-bench/runs/hy4_quality \
      --out fork/tests/intelligence-bench/runs/compare_report.md
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_REF = HERE.parent / "reference-results" / "looping-2026-12-05-r15"
DEFAULT_IDS = HERE / "sets" / "overnight20.txt"

TIERS = {
    "arc190_d": ("Ultra-Hard", "AtCoder"),
    "arc196_b": ("Ultra-Hard", "AtCoder"),
    "arc193_b": ("Ultra-Hard", "AtCoder"),
    "3674": ("Ultra-Hard", "LeetCode"),
    "abc390_g": ("Hard", "AtCoder"),
    "abc392_f": ("Hard", "AtCoder"),
    "3770": ("Hard", "LeetCode"),
    "3701": ("Hard", "LeetCode"),
    "abc389_g": ("Hard", "AtCoder"),
    "arc192_e": ("Hard", "AtCoder"),
    "abc392_d": ("Medium", "AtCoder"),
    "3714": ("Medium", "LeetCode"),
    "3750": ("Medium", "LeetCode"),
    "3751": ("Medium", "LeetCode"),
    "abc397_c": ("Medium", "AtCoder"),
    "abc400_c": ("Medium", "AtCoder"),
    "abc387_a": ("Easy", "AtCoder"),
    "abc387_b": ("Easy", "AtCoder"),
    "3704": ("Easy", "LeetCode"),
    "3705": ("Easy", "LeetCode"),
}


def classify_problem(qid: str, legacy_overnight: bool) -> tuple[str, str]:
    """Return (tier, platform) for an LCB-v6 problem ID.

    Preserves the exact historical tier table for overnight20/smoke4/fast4 sets,
    and automatically classifies gauntlet/custom LCB-v6 sets including
    Ultra-Ultra-Hard (AtCoder ARC-D/E) and Ultra-Hard (AtCoder ARC-C / ABC-G).
    """
    if legacy_overnight and qid in TIERS:
        return TIERS[qid]
    m = re.match(r"^(a[bgr]c)\d+_([a-z])$", qid)
    if m:
        series, letter = m.group(1), m.group(2)
        if series == "agc" or (series == "arc" and letter in ("d", "e", "f")):
            return ("Ultra-Ultra-Hard", "AtCoder")
        if (series == "arc" and letter == "c") or (series == "abc" and letter in ("g", "h")):
            return ("Ultra-Hard", "AtCoder")
        if (series == "arc" and letter in ("a", "b")) or (series == "abc" and letter in ("e", "f")):
            return ("Hard", "AtCoder")
        if series == "abc" and letter in ("c", "d"):
            return ("Medium", "AtCoder")
        return ("Easy", "AtCoder")
    if qid.isdigit():
        return TIERS.get(qid, ("Hard", "LeetCode"))
    return TIERS.get(qid, ("?", "?"))


def load_arm(out_dir: Path) -> dict[str, dict]:
    p = out_dir / "results.jsonl"
    out: dict[str, dict] = {}
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            if not r.get("error") and r.get("question_id"):
                out[r["question_id"]] = r
        except Exception:
            pass
    return out


def parse_engine_stats(log_path: Path | None) -> dict:
    if not log_path or not log_path.exists():
        return {}
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    tg_toks, tg_sec, accs, hits, pcies = 0, 0.0, [], [], []
    for m in re.finditer(r"done\s+pp=\S+\s+\S+\s+(?:\S+\s+)?tg=(\d+)\s+([0-9.]+)t/s(.*)", txt):
        toks = int(m.group(1))
        tps = float(m.group(2))
        rest = m.group(3)
        if toks > 0 and tps > 0:
            tg_toks += toks
            tg_sec += toks / tps
        ma = re.search(r"acc=(\d+)%", rest)
        if ma:
            accs.append(int(ma.group(1)))
        mh = re.search(r"hit=([0-9.]+)%", rest)
        if mh:
            hits.append(float(mh.group(1)))
        mp = re.search(r"pcie=([0-9.]+)%", rest)
        if mp:
            pcies.append(float(mp.group(1)))
    return {
        "decode_tps": (tg_toks / tg_sec) if tg_sec > 0 else None,
        "acc": (sum(accs) / len(accs)) if accs else None,
        "hit": (sum(hits) / len(hits)) if hits else None,
        "pcie": (sum(pcies) / len(pcies)) if pcies else None,
    }


def fmt_cell(r: dict | None) -> str:
    if not r:
        return "—"
    toks = r.get("completion_tokens") or 0
    wall = r.get("wall_s") or 0
    if r.get("passed"):
        tag = "**PASS**"
    elif r.get("cap_hit") and r.get("passed_lenient"):
        tag = "`CAP*`"
    elif r.get("cap_hit"):
        tag = "`CAP`"
    elif r.get("passed_lenient"):
        tag = "`LEN*`"
    else:
        tag = "`FAIL`"
    return f"{tag} {toks:,}t ({wall:.0f}s)".replace(",", ".")


def fmt_tier_time(rows: dict[str, dict], qids: list[str]) -> str:
    sub = [rows[q] for q in qids if q in rows]
    if not sub:
        return "—"
    n = len(sub)
    ps = sum(1 for r in sub if r.get("passed"))
    tot_s = sum((r.get("wall_s") or 0.0) for r in sub)
    avg_s = tot_s / n
    if avg_s >= 60.0:
        avg_str = f"Ø {avg_s / 60.0:.1f} m"
    else:
        avg_str = f"Ø {avg_s:.1f} s"
    return f"**{ps}/{n}** · {tot_s / 60.0:.1f} m *({avg_str})*".replace(".", ",")


def build_markdown(arms: list[tuple[str, Path, Path | None]], ids: list[str]) -> str:
    data = {name: load_arm(out_dir) for name, out_dir, _ in arms}
    estats = {name: parse_engine_stats(log_p) for name, _, log_p in arms}
    legacy_overnight = bool(ids) and all(q in TIERS for q in ids)
    tier_map = {q: classify_problem(q, legacy_overnight) for q in ids}

    lines = [
        "# LiveCodeBench v6 — Intelligenz- & Laufzeitvergleich",
        "",
        f"**Aufgaben-Set:** `{len(ids)}` Aufgaben  ",
        "",
        "## 1. Gesamtübersicht",
        "",
        "| Arm | Gelöst (`strict`) | Gelöst (`lenient`) | Cap-Hits | Ø Tokens | Decode (gew.) | Draft-Acc | VRAM-Hit | Gesamt-Wall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, _, _ in arms:
        rows = {q: data[name][q] for q in ids if q in data[name]}
        n = len(rows)
        if n == 0:
            lines.append(f"| **`{name}`** | — | — | — | — | — | — | — | — |")
            continue
        ps = sum(1 for r in rows.values() if r.get("passed"))
        pl = sum(1 for r in rows.values() if r.get("passed_lenient", r.get("passed")))
        caps = sum(1 for r in rows.values() if r.get("cap_hit"))
        avg_t = sum((r.get("completion_tokens") or 0) for r in rows.values()) / n
        wall_m = sum((r.get("wall_s") or 0.0) for r in rows.values()) / 60.0
        es = estats.get(name, {})
        tps = f"**{es['decode_tps']:.1f} t/s**".replace(".", ",") if es.get("decode_tps") else "—"
        acc = f"{es['acc']:.0f} %" if es.get("acc") is not None else "—"
        hit = f"{es['hit']:.1f} %".replace(".", ",") if es.get("hit") is not None else "—"
        lines.append(
            f"| **`{name}`** | **{ps}/{n} ({ps * 100 // n} %)** | **{pl}/{n} ({pl * 100 // n} %)** | "
            f"{caps} | {avg_t:,.0f} | {tps} | {acc} | {hit} | {wall_m:.1f} min |".replace(",", ".")
        )

    has_uuh = any(tier_map[q][0] == "Ultra-Ultra-Hard" for q in ids)
    tier_groups = [
        ("Easy", [q for q in ids if tier_map[q][0] == "Easy"]),
        ("Medium", [q for q in ids if tier_map[q][0] == "Medium"]),
        ("Hard", [q for q in ids if tier_map[q][0] == "Hard"]),
        ("Ultra-Hard", [q for q in ids if tier_map[q][0] == "Ultra-Hard"]),
        ("Ultra-Ultra-Hard", [q for q in ids if tier_map[q][0] == "Ultra-Ultra-Hard"]),
    ]
    if not has_uuh:
        hard_uh = [q for q in ids if tier_map[q][0] in ("Hard", "Ultra-Hard")]
        if hard_uh and len(hard_uh) < len(ids):
            tier_groups.append(("Hard + UH", hard_uh))
    tier_groups.append(("Gesamt", list(ids)))
    active_tiers = [(t, qs) for t, qs in tier_groups if qs]

    lines += [
        "",
        "## 2. Ergebnis & Laufzeit pro Schwierigkeitsstufe (Wall-Clock)",
        "",
        "| Arm | " + " | ".join(f"{t} ({len(qs)})" for t, qs in active_tiers) + " |",
        "|---|" + "|".join("---:" for _ in active_tiers) + "|",
    ]
    for name, _, _ in arms:
        cells = [fmt_tier_time(data[name], qs) for _, qs in active_tiers]
        lines.append(f"| **`{name}`** | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 3. Aufgaben-Matrix",
        "",
        "| # | Problem-ID | Tier | Plattform | " + " | ".join(f"`{name}`" for name, _, _ in arms) + " |",
        "|---:|---|---|---|" + "|".join("---" for _ in arms) + "|",
    ]
    for i, q in enumerate(ids, 1):
        tier, plat = tier_map[q]
        cells = " | ".join(fmt_cell(data[name].get(q)) for name, _, _ in arms)
        lines.append(f"| {i} | `{q}` | {tier} | {plat} | {cells} |")

    if "abc392_f" in ids:
        lines += [
            "",
            "> **Hinweis zu `abc392_f`:** In LiveCodeBench v6 verletzen die privaten Testfälle `tc#16` und `tc#25` die Aufgaben-Constraint `1 <= P_i <= i` — ein `FAIL` auf `abc392_f` ist daher ein bekannter Datensatzfehler, wenn die übrigen 40/40 gültigen Testfälle bestehen.",
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Build comparison report from LiveCodeBench v6 lcb_eval.py runs.")
    ap.add_argument("--dir", type=Path, default=None, help="Directory with out_<arm>/ and optional log_<arm>.txt")
    ap.add_argument("--arm", action="append", default=[], metavar="NAME=OUT_DIR", help="Add one arm explicitly (repeatable)")
    ap.add_argument("--log", action="append", default=[], metavar="NAME=LOG_FILE", help="Optional engine log for an arm")
    ap.add_argument("--ids", type=Path, default=DEFAULT_IDS, help="Problem-ID list (default: sets/overnight20.txt)")
    ap.add_argument("--out", type=Path, default=None, help="Write markdown to file instead of stdout")
    args = ap.parse_args()

    log_map: dict[str, Path] = {}
    for item in args.log:
        k, _, v = item.partition("=")
        if k and v:
            log_map[k] = Path(v)

    arms: list[tuple[str, Path, Path | None]] = []
    if args.arm:
        for item in args.arm:
            k, _, v = item.partition("=")
            if not k or not v:
                raise SystemExit(f"Invalid --arm {item!r}; expected NAME=OUT_DIR")
            arms.append((k, Path(v), log_map.get(k)))
    else:
        base = args.dir or DEFAULT_REF
        for d in sorted(base.glob("out_*")):
            if d.is_dir():
                name = d.name[4:]
                lp = log_map.get(name) or (base / f"log_{name}.txt")
                arms.append((name, d, lp if lp.exists() else None))

    if not arms:
        raise SystemExit("No arms found. Pass --dir or --arm NAME=OUT_DIR.")

    ids = [x.strip() for x in args.ids.read_text(encoding="utf-8").splitlines() if x.strip()]
    md = build_markdown(arms, ids)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        print(md)


if __name__ == "__main__":
    main()
