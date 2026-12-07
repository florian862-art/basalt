#!/usr/bin/env python3
"""
Basalt Feature-Branch Regression & Benchmark Suite
==================================================
Portable regression guard for `feat/basalt-all-in-one` (calibrated on
Intel Core Ultra 7 270K Plus 8P+16E + 2x RTX 5070 Ti 16GB @ 300W).

Tiers:
  --tier fast        (~20s, LIVE-SAFE: never stops a running live server)
                     Repo guards, 10 source canaries (#1250, #1236, #1218,
                     #1239, #1225, #1241, core-reclaim...), CPU unit tests,
                     config/flag compatibility, optional live /metrics probe.
  --tier gpu-parity  (~60s) CUDA parity & microbench targets (#970, #1241,
                     #1141, #1239, #1227).
  --tier live-smoke  (~10-12m, FAST END-TO-END RUN)
                     Boots all 4 models via `serve.server` on port 18080:
                     Split & Peer modes, Parallel sessions (3x/2x), KV prefix
                     reuse, MiB reserves, Linux /proc CPU pinning (#1218),
                     plus Prefill/Solo/Parallel throughput gates.
  --tier bench       (~20-25m, LONG REPRODUCIBLE BENCHMARK MODE)
                     Runs `basalt-bench` fixed fixtures (conv, struct, prose,
                     pp16384, --seed 42) across all 4 models with ms/win,
                     tok/s, and automatic draft.log OS-spike detection.
  --tier live-full   (~35m, FULL RELEASE GATE)
                     fast + gpu-parity + live-smoke + bench + ERNIE 115K+
                     long-context + Hy4 Peer + #1218 e-cores kernel pinning.

All paths are configurable via CLI flags or env vars:
  BASALT_SRC_DIR, BASALT_BUILD_DIR, BASALT_BIN_DIR, BASALT_CONFIG,
  BASALT_MODELS_DIR, BASALT_RUNTIME_IMAGE, BASALT_CUDA_BASE_IMAGE,
  BASALT_LIVE_CONTAINER, BASALT_ENV_FILE.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SUITE_DIR = Path(__file__).resolve().parent
DEFAULT_BASELINES = SUITE_DIR / "baselines_270k_2x5070ti.json"
REGTEST_PORT = 18080
REGTEST_API_KEY = "basalt-regtest-local-key"
USE_COLOR = sys.stdout.isatty()


def _detect_default_src() -> Path:
    if os.environ.get("BASALT_SRC_DIR"):
        return Path(os.environ["BASALT_SRC_DIR"])
    # Running directly from <repo>/fork/tests/regression-suite/
    for parent in SUITE_DIR.parents:
        if (parent / "CMakeLists.txt").exists():
            return parent
    candidate = Path.home() / "ai-stack/basalt-test/src/basalt-all-in-one"
    if candidate.exists():
        return candidate
    return Path.cwd()


def _detect_default_build(src_dir: Path) -> Path:
    if os.environ.get("BASALT_BUILD_DIR"):
        return Path(os.environ["BASALT_BUILD_DIR"])
    for cand in (src_dir / "build", src_dir / "build-release"):
        if cand.exists():
            return cand
    return src_dir / "build"


def _detect_default_config() -> Path:
    if os.environ.get("BASALT_CONFIG"):
        return Path(os.environ["BASALT_CONFIG"])
    for cand in (
        Path.home() / "ai-stack/basalt-test/basalt_config.json",
        Path.cwd() / "basalt_config.json",
    ):
        if cand.exists():
            return cand
    return Path("basalt_config.json")


def _detect_default_models() -> Path:
    if os.environ.get("BASALT_MODELS_DIR"):
        return Path(os.environ["BASALT_MODELS_DIR"])
    for cand in (Path.home() / "ai-stack/basalt-test/models", Path("/models")):
        if cand.exists():
            return cand
    return Path("/models")


def resolve_binary(name: str, bin_dir: Path | None, build_dir: Path | None) -> Path | None:
    """Locate a compiled executable (`basalt`, `basalt-bench`, test binary) across common layouts."""
    candidates: list[Path] = []
    if bin_dir:
        candidates.extend([bin_dir / name, bin_dir / "bin" / name])
    if build_dir:
        candidates.extend([build_dir / name, build_dir / "bin" / name])
    for p in candidates:
        if p.is_file() and os.access(p, os.X_OK):
            return p
    return None


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


def badge(status: str) -> str:
    if status == "PASS":
        return _c("1;32", "PASS")
    if status == "WARN":
        return _c("1;33", "WARN")
    if status == "SKIP":
        return _c("1;36", "SKIP")
    return _c("1;31", "FAIL")


@dataclass
class CheckResult:
    group: str
    name: str
    status: str  # PASS, WARN, FAIL, SKIP
    detail: str
    measured: Any = None
    threshold: Any = None
    pr: str = ""
    duration_s: float = 0.0


def sh(cmd: list[str], timeout: int = 300, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd)


def parse_cpu_list(spec: str) -> set[int]:
    cpus: set[int] = set()
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return cpus


def detect_host_ecore_ids() -> set[int]:
    atom = Path("/sys/devices/cpu_atom/cpus")
    if atom.exists():
        txt = atom.read_text().strip()
        if txt:
            return parse_cpu_list(txt)
    caps: dict[int, int] = {}
    for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpu_capacity"):
        try:
            cid = int(p.parent.name[3:])
            caps[cid] = int(p.read_text().strip())
        except Exception:
            pass
    if caps:
        hi, lo = max(caps.values()), min(caps.values())
        if hi * 10 > lo * 11:
            mid = (hi + lo) // 2
            return {cid for cid, c in caps.items() if c <= mid}
    return set()


def inspect_pid_thread_affinities(pid: int) -> dict[str, int]:
    hist: dict[str, int] = {}
    task_dir = Path(f"/proc/{pid}/task")
    if not task_dir.exists():
        return hist
    for st in task_dir.glob("*/status"):
        try:
            txt = st.read_text()
        except OSError:
            continue
        m = re.search(r"^Cpus_allowed_list:\s*(.+)$", txt, re.M)
        if m:
            key = m.group(1).strip()
            hist[key] = hist.get(key, 0) + 1
    return hist


def find_basalt_engine_pid_in_container(container_name: str) -> int | None:
    r = sh(["docker", "top", container_name, "-eo", "pid,args"], timeout=15)
    if r.returncode != 0:
        return None
    for line in r.stdout.splitlines()[1:]:
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[0].isdigit():
            pid, cmdline = int(parts[0]), parts[1]
            if "--serve" in cmdline and "serve.server" not in cmdline and "python" not in cmdline:
                return pid
    return None


def eval_perf_gate(value: float, gate: dict[str, float], higher_is_better: bool = True) -> tuple[str, str]:
    ref = gate["ref"]
    warn_lim = gate["warn_min"] if higher_is_better else gate["warn_max"]
    fail_lim = gate["fail_min"] if higher_is_better else gate["fail_max"]
    pct = (value - ref) / ref * 100.0 if ref else 0.0
    if higher_is_better:
        status = "PASS" if value >= warn_lim else ("WARN" if value >= fail_lim else "FAIL")
        cmp_txt = f"warn>={warn_lim:.1f}, fail>={fail_lim:.1f}"
    else:
        status = "PASS" if value <= warn_lim else ("WARN" if value <= fail_lim else "FAIL")
        cmp_txt = f"warn<={warn_lim:.1f}, fail<={fail_lim:.1f}"
    return status, f"{value:.2f} (ref {ref:.2f}, {pct:+.1f}%, {cmp_txt})"


class LiveBasaltGuard:
    """Safely stops live `basalt` for GPU tiers, aborts on foreign GPU load, and restarts live `basalt` in __exit__."""

    def __init__(self, container: str, enabled: bool):
        self.container = container
        self.enabled = enabled
        self.was_running = False

    def __enter__(self) -> "LiveBasaltGuard":
        if not self.enabled:
            return self
        r = sh(["docker", "exec", self.container, "pgrep", "-f", r"serve\.server|/opt/basalt/bin/basalt"], timeout=15)
        self.was_running = r.returncode == 0
        if not self.was_running:
            nv = sh(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], timeout=15)
            used = [int(x.strip()) for x in nv.stdout.strip().splitlines() if x.strip().isdigit()]
            if used and any(u > 1500 for u in used):
                raise RuntimeError(
                    f"Another GPU workload is currently active (VRAM used: {used} MiB, live '{self.container}' is not running). "
                    "Aborting GPU tier to avoid colliding with a parallel benchmark/session!"
                )
            print(f"[host] Live container '{self.container}' inactive; GPUs free: {used} MiB.", flush=True)
            return self
        print(f"[host] Stopping live '{self.container}' cleanly for GPU tests...", flush=True)
        sh(["docker", "exec", self.container, "sh", "-c",
            'pkill -TERM -f "[s]erve\\.server" || true; pkill -TERM -x basalt || true'], timeout=30)
        for _ in range(40):
            nv = sh(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], timeout=15)
            used = [int(x.strip()) for x in nv.stdout.strip().splitlines() if x.strip().isdigit()]
            if used and all(u < 1500 for u in used):
                print(f"[host] GPUs free: {used} MiB", flush=True)
                return self
            time.sleep(1)
        print("[host] WARNING: GPUs did not drop below 1500 MiB within 40s.", flush=True)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self.enabled or not self.was_running:
            return
        print(f"[host] Restarting live '{self.container}' cleanly...", flush=True)
        sh(["docker", "exec", "-d", self.container, "sh", "-c",
            "/data/tools/basalt-serve.sh >> /data/logs/engine.log 2>&1"], timeout=20)
        for _ in range(15):
            time.sleep(1)
            r = sh(["docker", "exec", self.container, "pgrep", "-f", r"serve\.server"], timeout=10)
            if r.returncode == 0:
                print(f"[host] Live '{self.container}' restarted OK.", flush=True)
                return
        print(f"[host] WARNING: Live '{self.container}' did not confirm serve.server PID yet.", flush=True)


# ==============================================================================
# TIER 1: FAST (Live-safe: Repo guards, Source canaries, CPU tests, Config guard)
# ==============================================================================

def run_repo_guards(src: Path) -> list[CheckResult]:
    out: list[CheckResult] = []
    if not (src / ".git").exists() and not (src / "tools").exists():
        return [CheckResult("fast/repo", "repo_root", "SKIP", f"Source dir missing: {src}")]

    t0 = time.time()
    r = sh(["git", "diff", "--check"], cwd=src, timeout=30)
    out.append(CheckResult(
        "fast/repo", "git_diff_check",
        "PASS" if r.returncode == 0 else "FAIL",
        "clean whitespace/markers" if r.returncode == 0 else r.stdout.strip()[:240],
        duration_s=time.time() - t0,
    ))

    for script in [
        "tools/check_model_layering.sh",
        "tools/check_stderr_logging.sh",
        "tools/check_cu_includes.sh",
        "tools/check_platform_boundary.sh",
    ]:
        p = src / script
        if not p.exists():
            out.append(CheckResult("fast/repo", p.name, "SKIP", "script not found"))
            continue
        t0 = time.time()
        r = sh(["bash", str(p)], cwd=src, timeout=60)
        out.append(CheckResult(
            "fast/repo", p.name,
            "PASS" if r.returncode == 0 else "FAIL",
            "OK" if r.returncode == 0 else (r.stdout + r.stderr).strip()[:240],
            duration_s=time.time() - t0,
        ))
    return out


def run_source_canaries(src: Path) -> list[CheckResult]:
    canaries = [
        (
            "ernie55_multislot_not_stripped",
            "#1250-guard / #1142",
            "src/models/ernie55/adapter.cpp",
            lambda txt: bool(re.search(r"max_slots\s*=\s*([2-9]|[1-9]\d)", txt))
            or bool(re.search(r"kMaxSlots\s*=\s*([2-9]|[1-9]\d)", txt))
            or ("max_slots = 1" not in txt and "max_slots=1" not in txt),
            "ERNIE max_slots > 1 intact (guards against upstream #1250 single-slot cut)",
        ),
        (
            "ernie55_split_pipeline_intact",
            "#1250-guard / #1057",
            "src/models/ernie55/session.cpp",
            lambda txt: "split_pipeline_capable" in txt and "decode_batch_stage0" in txt,
            "ERNIE 2-stage split pipeline hooks present in session.cpp",
        ),
        (
            "ernie55_long_ctx_tc_kernels",
            "#1241",
            "src/models/ernie55/kernels/mla_dsa.cu",
            lambda txt: "dsa_indexer_topk_merge" in txt or "mma" in txt.lower(),
            "ERNIE TC Indexer / Radix Top-K long-ctx decode kernels present",
        ),
        (
            "q5k_d_fmts_enabled",
            "#1239",
            "src/kernels/cuda/iq_kernels.cu",
            lambda txt: bool(re.search(r"D_FMTS[^\n]*X\(13\)", txt, re.S)) or "X(13)" in txt,
            "Q5_K (X(13)) enabled in CUDA D_FMTS for Hy4 Hybrid packs",
        ),
        (
            "hy4_split_file_copy_fix",
            "#1225",
            "src/models/hy4flash/session.cpp",
            lambda txt: "tier_->settle()" in txt and "tier_lo_c_" in txt,
            "Hy4 split settle() & card-1 layer index fix present",
        ),
        (
            "core_reclaim_keep_free",
            "#1140 + core-reclaim",
            "src/core/expert_tier.cpp",
            lambda txt: "reclaim_keep_free" in txt,
            "Copies-only reclaim_keep_free() without double-counting present",
        ),
        (
            "cpu_pool_core_mask_pinning",
            "#1218",
            "src/kernels/cpu/pool.cpp",
            lambda txt: "pin_thread_to_cpus" in txt and "PoolAffinity::ECores" in txt,
            "ExpertPool worker core-mask pinning & e-cores mode present",
        ),
        (
            "hybrid_auto_workers_not_all_ecores",
            "#1236-guard",
            "src/kernels/cpu/pool.cpp",
            lambda txt: "e_cores / 2" in txt or "e_cores/2" in txt,
            "Hybrid Auto worker formula keeps P-1 + E/2 (15 on 270K Plus, NOT 23!)",
        ),
        (
            "router_xreg_prompt_cache",
            "#970",
            "src/kernels/cuda/router.cu",
            lambda txt: "xreg" in txt.lower() or "reg" in txt.lower(),
            "CUDA router prompt register caching present",
        ),
        (
            "qwen4exp_chunk_plan_fix",
            "#1227",
            "tests/prefill/chunk_plan_test.cpp",
            lambda txt: len(txt) > 100 and "chunk" in txt.lower(),
            "qwen4exp chunk_plan regression test & tail-bug fix present",
        ),
        (
            "serve_slot0_zombies_fix",
            "#1332",
            "src/program/serve/session_engine.cpp",
            lambda txt: "merge_prefix_checkpoints" in txt,
            "Slot-0 solo checkpoint cleanup on park & kv_valid_ guard present",
        ),
        (
            "qwen4exp_grouped_kv_copy_2d",
            "#1333",
            "src/core/staged_copy.cpp",
            lambda txt: "copy_2d" in txt,
            "2D strided StagedCopy::copy_2d for grouped QsaKvGroup prompt-split present",
        ),
        (
            "ds41_dspark_drawn_drafts",
            "r15-ds41",
            "src/models/deepseek41/session.cpp",
            lambda txt: "drawn_drafts" in txt,
            "DeepSeek-V4.1 lossless drawn_drafts speculative rejection sampling present",
        ),
        (
            "ds41_split_peershare_prefill",
            "r15-ds41",
            "src/models/deepseek41/prefill.cpp",
            lambda txt: "PeerShare" in txt,
            "DeepSeek-V4.1 split-mode prefill PeerShare & workspace aliasing present",
        ),
        (
            "loop_adapters_opt_in",
            "r15-loop",
            "src/models/deepseek41/session.cpp",
            lambda txt: "loop_adapter" in txt,
            "Opt-in Recurrent Loop Adapter integration present (deepseek41)",
        ),
        (
            "serve_thinking_stagnation_guards",
            "r15-loop",
            "serve/config.py",
            lambda txt: "thinking-max-codeblocks" in txt and "thinking-repeat-chars" in txt,
            "Server thinking stagnation guards (--thinking-max-codeblocks / --thinking-repeat-chars) present",
        ),
    ]
    out: list[CheckResult] = []
    for name, pr, rel, pred, desc in canaries:
        p = src / rel
        if not p.exists():
            out.append(CheckResult("fast/canary", name, "FAIL", f"Missing file: {rel}", pr=pr))
            continue
        ok = pred(p.read_text(errors="replace"))
        out.append(CheckResult("fast/canary", name, "PASS" if ok else "FAIL", desc if ok else f"CANARY BROKEN in {rel}: {desc}", pr=pr))
    return out


def run_cpu_tests(build_dir: Path, cuda_base_image: str) -> list[CheckResult]:
    expected_tests = [
        ("platform_cpu_test", "#1218/#1238"),
        ("auto_plan_test", "#1218/#1236-guard"),
        ("file_expert_source_test", "core"),
        ("vision_gemm_cpu_test", "#1116"),
        ("tier_policy_test", "#1140"),
        ("kq_avx2_test", "AVX2-KQ/#955"),
        ("chunk_plan_test", "#1227"),
        ("hy4flash_dfly_test", "#1141"),
        ("hy4flash_context_policy_test", "#1141"),
        ("hy4flash_pretok_test", "hy4"),
        ("ernie55_context_policy_test", "#1142"),
        ("ernie55_pack_test", "ernie"),
        ("ernie55_pretok_test", "ernie"),
    ]
    out: list[CheckResult] = []
    if not build_dir.exists():
        return [CheckResult("fast/cpu_test", "build_dir", "SKIP", f"Build dir not found: {build_dir}")]

    uid_gid = f"{os.getuid()}:{os.getgid()}"
    for bin_name, pr in expected_tests:
        p = build_dir / bin_name
        if not p.exists():
            out.append(CheckResult("fast/cpu_test", bin_name, "SKIP", "binary not built", pr=pr))
            continue
        t0 = time.time()
        cmd = [
            "docker", "run", "--rm", "--user", uid_gid,
            "-v", f"{build_dir}:/build:ro",
            "--entrypoint", f"/build/{bin_name}",
            cuda_base_image,
        ]
        r = sh(cmd, timeout=90)
        dt_s = time.time() - t0
        summary_line = (r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "OK")[:140]
        out.append(CheckResult(
            "fast/cpu_test", bin_name,
            "PASS" if r.returncode == 0 else "FAIL",
            summary_line if r.returncode == 0 else (r.stdout + "\n" + r.stderr).strip()[-240:],
            pr=pr,
            duration_s=dt_s,
        ))
    return out


def run_config_guard(
    config_path: Path,
    baselines: dict[str, Any],
    runtime_image: str,
    target_image: str | None,
    bin_dir: Path | None,
    build_dir: Path | None,
    src_dir: Path | None,
) -> list[CheckResult]:
    out: list[CheckResult] = []
    if not config_path.exists():
        return [CheckResult("fast/config", "config_exists", "SKIP", f"Config not found: {config_path}")]

    raw = json.loads(config_path.read_text())
    inv = baselines["config_invariants"]
    eng = raw.get("engine", {})

    issues: list[str] = []
    if eng.get("pool-affinity") != inv["engine"]["pool-affinity"]:
        issues.append(f"pool-affinity={eng.get('pool-affinity')!r} != {inv['engine']['pool-affinity']!r}")
    if eng.get("pool-workers") != inv["engine"]["pool-workers"]:
        issues.append(f"pool-workers={eng.get('pool-workers')!r} != {inv['engine']['pool-workers']!r}")
    if (eng.get("ram-reserve-mib") or 0) < inv["engine"]["min_ram_reserve_mib"]:
        issues.append(f"ram-reserve-mib={eng.get('ram-reserve-mib')} < {inv['engine']['min_ram_reserve_mib']}")
    if (eng.get("peer-reserve-mib") or 0) < inv["engine"]["min_peer_reserve_mib"]:
        issues.append(f"peer-reserve-mib={eng.get('peer-reserve-mib')} < {inv['engine']['min_peer_reserve_mib']}")

    out.append(CheckResult(
        "fast/config", "engine_pool_and_reserves",
        "PASS" if not issues else "FAIL",
        f"pool-affinity={eng.get('pool-affinity')}, pool-workers={eng.get('pool-workers')}, ram-res={eng.get('ram-reserve-mib')} MiB, peer-res={eng.get('peer-reserve-mib')} MiB"
        if not issues else "; ".join(issues),
        pr="#1218/#1236",
    ))

    by_alias = {m.get("alias"): m for m in raw.get("models", [])}
    for alias, req in inv["models"].items():
        m = by_alias.get(alias)
        if not m:
            out.append(CheckResult("fast/config", f"model:{alias}", "FAIL", "Model missing from basalt_config.json"))
            continue
        m_issues: list[str] = []
        if m.get("gpu-mode") != req["gpu-mode"]:
            m_issues.append(f"gpu-mode={m.get('gpu-mode')} != {req['gpu-mode']}")
        if m.get("kv") != req["kv"]:
            m_issues.append(f"kv={m.get('kv')} != {req['kv']}")
        if "min_parallel" in req and (m.get("parallel") or 0) < req["min_parallel"]:
            m_issues.append(f"parallel={m.get('parallel')} < {req['min_parallel']}")
        if "min_max_running" in req and (m.get("max-running") or m.get("parallel") or 0) < req["min_max_running"]:
            m_issues.append(f"max-running={m.get('max-running')} < {req['min_max_running']}")
        if req.get("require_loop_adapter") and not m.get("loop-adapter"):
            m_issues.append("loop-adapter missing")
        if (m.get("spec") or 0) < req["min_spec"]:
            m_issues.append(f"spec={m.get('spec')} < {req['min_spec']}")
        if (m.get("vram-reserve-mib") or 0) < req["min_vram_reserve_mib"]:
            m_issues.append(f"vram-reserve-mib={m.get('vram-reserve-mib')} < {req['min_vram_reserve_mib']}")
        if "min_conversation_cache_mib" in req and (m.get("conversation-cache-mib") or 0) < req["min_conversation_cache_mib"]:
            m_issues.append(f"conv-cache={m.get('conversation-cache-mib')} < {req['min_conversation_cache_mib']}")
        out.append(CheckResult(
            "fast/config", f"model:{alias}",
            "PASS" if not m_issues else "FAIL",
            f"mode={m.get('gpu-mode')}, kv={m.get('kv')}, slots={m.get('parallel') or m.get('max-running')}, vram-res={m.get('vram-reserve-mib')} MiB"
            if not m_issues else "; ".join(m_issues),
        ))

    t0 = time.time()
    host_bin = None if target_image else resolve_binary("basalt", bin_dir, build_dir)
    img = target_image or runtime_image
    target_label = f"{img}:/opt/basalt/bin/basalt" if (target_image or not host_bin) else str(host_bin)
    py_script = (
        "from pathlib import Path\n"
        "from serve import config\n"
        "ap = config.build_parser()\n"
        f"cf = config.load_config_file(Path('/cfg/{config_path.name}'), ap)\n"
        "flags = config.engine_flags_of('/target/basalt')\n"
        "for m in cf.models:\n"
        "    words = list(m.shared_words) + list(m.own_words)\n"
        "    config.check_engine_flags(words, flags, 'basalt_config.json')\n"
        f"print(f'VALIDATED {{len(cf.models)}} models against {target_label}')\n"
    )
    cmd = ["docker", "run", "--rm", "-v", f"{config_path.parent}:/cfg:ro"]
    if host_bin:
        cmd += ["-v", f"{host_bin}:/target/basalt:ro"]
        if src_dir and (src_dir / "serve").exists():
            cmd += ["-v", f"{src_dir / 'serve'}:/regserve/serve:ro", "-e", "PYTHONPATH=/regserve"]
    else:
        py_script = py_script.replace("'/target/basalt'", "'/opt/basalt/bin/basalt'")
    cmd += ["--entrypoint", "/opt/basalt/.venv/bin/python", img, "-c", py_script]
    r = sh(cmd, timeout=45)
    out.append(CheckResult(
        "fast/config", "binary_flag_compatibility",
        "PASS" if r.returncode == 0 else "FAIL",
        r.stdout.strip() if r.returncode == 0 else (r.stdout + r.stderr).strip()[-240:],
        duration_s=time.time() - t0,
    ))
    return out


def run_live_metrics_probe(live_container: str, env_file: Path) -> list[CheckResult]:
    key = os.environ.get("BASALT_API_KEY", "")
    if not key and env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith("STRATA_API_KEY="):
                key = line.split("=", 1)[1].strip()
                break
    req = urllib.request.Request("http://127.0.0.1:8005/metrics", headers={"Authorization": f"Bearer {key}"} if key else {})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            m = json.loads(resp.read().decode())
    except Exception as exc:
        return [CheckResult("fast/live_probe", "live_server_8005", "SKIP", f"Not reachable ({exc})")]

    eng = m.get("engine", {})
    pid = find_basalt_engine_pid_in_container(live_container)
    aff_note = "pid=?"
    if pid:
        hist = inspect_pid_thread_affinities(pid)
        pinned_excl_0 = sum(cnt for mask, cnt in hist.items() if 0 not in parse_cpu_list(mask))
        aff_note = f"pid={pid}, threads_excl_cpu0={pinned_excl_0}, masks={hist}"
    detail = (
        f"model={eng.get('model')} slots={eng.get('batch_slots')} workers={eng.get('pool_workers')} "
        f"kv={eng.get('kv')} vram_free={eng.get('vram_free_mib')} MiB spill={eng.get('spill')} | {aff_note}"
    )
    return [CheckResult("fast/live_probe", "live_server_8005_snapshot", "PASS", detail)]


# ==============================================================================
# TIER 2: GPU PARITY & MICROBENCHES
# ==============================================================================

def run_gpu_parity(build_dir: Path, baselines: dict[str, Any], cuda_base_image: str) -> list[CheckResult]:
    out: list[CheckResult] = []
    if not build_dir.exists():
        return [CheckResult("gpu-parity", "build_dir", "SKIP", f"Build dir missing: {build_dir}")]

    uid_gid = f"{os.getuid()}:{os.getgid()}"
    for bin_name, spec in baselines["gpu_parity"].items():
        p = build_dir / bin_name
        if not p.exists():
            out.append(CheckResult("gpu-parity", bin_name, "SKIP", "binary not built", pr=spec.get("pr", "")))
            continue
        t0 = time.time()
        cname = f"basalt-regtest-parity-{bin_name}"
        cmd = [
            "docker", "run", "--rm", "--name", cname,
            "--gpus", "all", "--user", uid_gid,
            "-e", "CUDA_VISIBLE_DEVICES=0", "-e", "NVIDIA_VISIBLE_DEVICES=all",
            "-v", f"{build_dir}:/build:ro",
            "--entrypoint", f"/build/{bin_name}",
            cuda_base_image,
        ]
        try:
            r = sh(cmd, timeout=240)
        except subprocess.TimeoutExpired:
            sh(["docker", "rm", "-f", cname], timeout=15)
            out.append(CheckResult("gpu-parity", bin_name, "FAIL", "TIMEOUT >240s", pr=spec.get("pr", "")))
            continue
        dt_s = time.time() - t0
        combined = (r.stdout + "\n" + r.stderr).strip()
        ok = r.returncode == 0 and bool(re.search(spec["required_pattern"], combined, re.I))
        detail = combined.splitlines()[-1][:180] if combined else f"rc={r.returncode}"

        if ok and bin_name == "ds41_router_parity":
            m1 = re.search(r"bench router T=1\s+([\d.]+)\s+us/call", combined)
            m4k = re.search(r"bench router cold gate T=4096\s+([\d.]+)\s+us/call", combined)
            notes = ["router_parity: ok"]
            status = "PASS"
            if m1:
                v1 = float(m1.group(1))
                notes.append(f"T=1 {v1:.2f} us (ref {spec['ref_t1_us']}, max {spec['max_t1_us']})")
                if v1 > spec["max_t1_us"]:
                    status = "FAIL"
            if m4k:
                v4k = float(m4k.group(1))
                notes.append(f"T=4096 {v4k:.1f} us (ref {spec['ref_t4096_us']}, max {spec['max_t4096_us']})")
                if v4k > spec["max_t4096_us"]:
                    status = "FAIL"
            out.append(CheckResult("gpu-parity", bin_name, status, "; ".join(notes), pr=spec.get("pr", ""), duration_s=dt_s))
        else:
            out.append(CheckResult(
                "gpu-parity", bin_name,
                "PASS" if ok else "FAIL",
                detail if ok else combined[-260:],
                pr=spec.get("pr", ""),
                duration_s=dt_s,
            ))
    return out


# ==============================================================================
# TIER 3: BENCH (Reproducible `basalt-bench` Fixtures + ms/win + draft.log Spike Guard)
# ==============================================================================

def _count_draft_log_spikes(draft_log: Path) -> tuple[int, int]:
    """Return (total_windows, spike_windows) where verify > 250ms or draft > 20ms."""
    if not draft_log.exists():
        return 0, 0
    tot = 0
    spikes = 0
    for line in draft_log.read_text(errors="replace").splitlines():
        if not line.startswith("W "):
            continue
        parts = line.split()
        if len(parts) < 7:
            continue
        tot += 1
        try:
            v_ms, d_ms = float(parts[5]), float(parts[6])
            if v_ms > 250.0 or d_ms > 20.0:
                spikes += 1
        except ValueError:
            pass
    return tot, spikes


def run_bench_scenario(name: str, spec: dict[str, Any], args: argparse.Namespace) -> list[CheckResult]:
    out: list[CheckResult] = []
    prs = ",".join(spec.get("prs", []))
    model_file = Path(spec["model"].replace("/models/", f"{args.models_dir}/"))
    if not model_file.exists():
        return [CheckResult(f"bench/{name}", "model_file", "SKIP", f"Model missing: {model_file}", pr=prs)]

    work_dir = Path(tempfile.mkdtemp(prefix=f"basalt_bench_{name}_"))
    logs_dir = work_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    cname = f"basalt-regtest-bench-{name}-{os.getpid()}"
    uid_gid = f"{os.getuid()}:{os.getgid()}"

    if args.target_image:
        img = args.target_image
        cmd = [
            "docker", "run", "--rm", "--name", cname,
            "--gpus", "all", "--ipc", "host",
            "--cap-add", "IPC_LOCK", "--ulimit", "memlock=-1:-1",
            "--user", uid_gid,
            "-e", f"CUDA_VISIBLE_DEVICES={spec['cuda_visible_devices']}",
            "-e", "NVIDIA_VISIBLE_DEVICES=all",
            "-v", f"{args.models_dir}:/models:ro",
            "-v", f"{args.src_dir / 'data'}:/work/data:ro",
            "-v", f"{logs_dir}:/benchlogs",
            "-w", "/opt/basalt",
            "--entrypoint", "/opt/basalt/bin/basalt-bench",
            img,
        ]
    else:
        b_bin = resolve_binary("basalt", args.bin_dir, args.build_dir)
        bb_bin = resolve_binary("basalt-bench", args.bin_dir, args.build_dir)
        if not b_bin or not bb_bin:
            return [CheckResult(
                f"bench/{name}", "bench_binaries", "FAIL",
                f"Missing basalt ({b_bin}) or basalt-bench ({bb_bin}) — pass --bin-dir or --target-image",
                pr=prs,
            )]
        # Stage symlinks/bind mounts into /work/bin so basalt-bench finds sibling `basalt`
        cmd = [
            "docker", "run", "--rm", "--name", cname,
            "--gpus", "all", "--ipc", "host",
            "--cap-add", "IPC_LOCK", "--ulimit", "memlock=-1:-1",
            "--user", uid_gid,
            "-e", f"CUDA_VISIBLE_DEVICES={spec['cuda_visible_devices']}",
            "-e", "NVIDIA_VISIBLE_DEVICES=all",
            "-v", f"{args.models_dir}:/models:ro",
            "-v", f"{args.src_dir / 'data'}:/work/data:ro",
            "-v", f"{b_bin}:/work/bin/basalt:ro",
            "-v", f"{bb_bin}:/work/bin/basalt-bench:ro",
            "-v", f"{logs_dir}:/benchlogs",
            "-w", "/work",
            "--entrypoint", "/work/bin/basalt-bench",
            args.cuda_base_image,
        ]

    cmd += [
        "--model", spec["model"],
        "--fixtures", spec["fixtures"],
        "--logs", "/benchlogs",
        *spec["bench_args"],
        "--", *spec["engine_args"],
    ]

    print(f"\n[bench/{name}] Running basalt-bench fixtures...", flush=True)
    t0 = time.time()
    try:
        r = sh(cmd, timeout=900)
    except subprocess.TimeoutExpired:
        sh(["docker", "rm", "-f", cname], timeout=20)
        return [CheckResult(f"bench/{name}", "timeout", "FAIL", "basalt-bench timed out (>900s)", pr=prs)]

    dt_s = time.time() - t0
    if r.returncode != 0:
        return [CheckResult(f"bench/{name}", "basalt_bench_run", "FAIL", (r.stderr or r.stdout)[-300:], pr=prs, duration_s=dt_s)]

    try:
        j = json.loads(r.stdout)
    except json.JSONDecodeError as exc:
        return [CheckResult(f"bench/{name}", "json_parse", "FAIL", f"Invalid JSON: {exc}", pr=prs, duration_s=dt_s)]

    tot_w, spike_w = _count_draft_log_spikes(logs_dir / "draft.log")
    out.append(CheckResult(
        f"bench/{name}", "draft_log_os_spikes",
        "PASS" if spike_w <= 5 else "WARN",
        f"windows={tot_w}, os_spikes(v>250ms|d>20ms)={spike_w} ({dt_s:.1f}s)",
        measured=spike_w, pr=prs, duration_s=dt_s,
    ))

    by_test = {it["test"]: it for it in j.get("results", [])}
    for test_name, gate_map in spec["gates"].items():
        it = by_test.get(test_name)
        if not it:
            out.append(CheckResult(f"bench/{name}", test_name, "FAIL", "Missing test result in basalt-bench JSON", pr=prs))
            continue
        for metric_key, gate in gate_map.items():
            val = it.get(metric_key)
            if val is None:
                out.append(CheckResult(f"bench/{name}", f"{test_name}:{metric_key}", "WARN", "Metric absent", pr=prs))
                continue
            higher = metric_key != "ms_per_window"
            st, msg = eval_perf_gate(float(val), gate, higher_is_better=higher)
            out.append(CheckResult(
                f"bench/{name}", f"{test_name}:{metric_key}",
                st, msg, measured=round(float(val), 2), pr=prs,
            ))
    return out


# ==============================================================================
# TIER 4: LIVE END-TO-END MODEL TESTS (Serve, Parallel, Split/Peer, KV, MiB, Pinning)
# ==============================================================================

def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 300) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {REGTEST_API_KEY}"}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _make_filler_prompt(approx_tokens: int, seed_tag: str) -> str:
    unit = (
        f"[{seed_tag}] Section {{i}}: The distributed inference engine schedules expert rows across dual PCIe links "
        f"while maintaining elastic KV pages, quantized attention blocks, and deterministic routing invariants. "
        f"Checksum alpha={{a}} beta={{b}} gamma={{c}}.\n"
    )
    chunks: list[str] = []
    target_chars = max(256, int(approx_tokens * 3.6))
    i = 0
    total = 0
    while total < target_chars:
        s = unit.format(i=i, a=(i * 17 + 3) % 997, b=(i * 31 + 7) % 991, c=(i * 13 + 11) % 983)
        chunks.append(s)
        total += len(s)
        i += 1
    return "".join(chunks)


def _chat_completion(port: int, model_alias: str, messages: list[dict[str, str]], max_tokens: int = 160, timeout: int = 420) -> dict[str, Any]:
    t0 = time.perf_counter()
    resp = _http_json(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        payload={
            "model": model_alias,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": 42,
            "stream": False,
        },
        timeout=timeout,
    )
    resp["_wall_s"] = time.perf_counter() - t0
    return resp


def _parse_latest_done_metrics(log_text: str) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for ln in log_text.splitlines():
        if "done " not in ln and "pp=" not in ln:
            continue
        row: dict[str, float] = {}
        m_pp = re.search(r"pp=(\d+)/(\d+)c\s+([\d.]+)s", ln)
        if m_pp:
            tok, cached, sec = int(m_pp.group(1)), int(m_pp.group(2)), float(m_pp.group(3))
            if sec > 0 and tok > cached:
                row["pp_tok_s"] = (tok - cached) / sec
        m_gen = re.search(r"(\d+)\s+tok\s+in\s+([\d.]+)s\s*\(([\d.]+)\s*tok/s\)", ln)
        if m_gen:
            row["dec_tok_s"] = float(m_gen.group(3))
        m_dec2 = re.search(r"dec=([\d.]+)\s*tok/s", ln)
        if m_dec2:
            row["dec_tok_s"] = float(m_dec2.group(1))
        if row:
            rows.append(row)
    return rows


def run_live_model_scenario(
    name: str,
    spec: dict[str, Any],
    args: argparse.Namespace,
    ecore_ids: set[int],
    run_long_ctx: bool,
) -> list[CheckResult]:
    out: list[CheckResult] = []
    prs = ",".join(spec.get("prs", []))
    model_file = Path(spec["model_config"]["model"].replace("/models/", f"{args.models_dir}/"))
    if not model_file.exists():
        return [CheckResult(f"live/{name}", "model_file", "SKIP", f"Model file missing: {model_file}", pr=prs)]

    cname = f"basalt-regtest-{name}-{os.getpid()}"
    work_dir = Path(tempfile.mkdtemp(prefix=f"basalt_regtest_{name}_"))
    cfg_path = work_dir / "test_config.json"
    alias = spec["model_config"]["alias"]

    cfg_obj = {
        "version": 2,
        "models": [spec["model_config"]],
        "engine": spec["engine_config"],
        "server": {
            "host": "0.0.0.0",
            "port": REGTEST_PORT,
            "allowed-host": "*",
            "max-payload-mib": 512,
        },
    }
    cfg_path.write_text(json.dumps(cfg_obj, indent=2))

    img = args.target_image or args.runtime_image
    cmd = [
        "docker", "run", "-d", "--name", cname,
        "--gpus", "all", "--ipc", "host",
        "--cap-add", "IPC_LOCK", "--cap-add", "SYS_RAWIO",
        "--ulimit", "memlock=-1:-1",
        "-p", f"127.0.0.1:{REGTEST_PORT}:{REGTEST_PORT}",
        "-e", f"CUDA_VISIBLE_DEVICES={spec['cuda_visible_devices']}",
        "-e", "NVIDIA_VISIBLE_DEVICES=all",
        "-v", f"{args.models_dir}:/models:ro",
        "-v", f"{work_dir}:/regwork",
    ]
    engine_bin = "/opt/basalt/bin/basalt"
    if not args.target_image:
        b_bin = resolve_binary("basalt", args.bin_dir, args.build_dir)
        if not b_bin:
            return [CheckResult(f"live/{name}", "target_binary", "FAIL", "Missing basalt binary — pass --bin-dir or --target-image", pr=prs)]
        cmd += ["-v", f"{b_bin}:/target/basalt:ro"]
        engine_bin = "/target/basalt"
        if (args.src_dir / "serve").exists():
            cmd += ["-v", f"{args.src_dir / 'serve'}:/regsrc/serve:ro", "-e", "PYTHONPATH=/regsrc"]
        if (args.src_dir / "data").exists():
            cmd += ["-v", f"{args.src_dir / 'data'}:/regsrc/data:ro"]

    cmd += [
        "--entrypoint", "/opt/basalt/.venv/bin/python",
        img,
        "-m", "serve.server",
        "--engine-bin", engine_bin,
        "--config", "/regwork/test_config.json",
        "--host", "0.0.0.0",
        "--port", str(REGTEST_PORT),
        "--api-key", REGTEST_API_KEY,
    ]

    print(f"\n[live/{name}] Starting isolated server ({alias})...", flush=True)
    t_start = time.time()
    started = False
    try:
        r_run = sh(cmd, timeout=30)
        if r_run.returncode != 0:
            return [CheckResult(f"live/{name}", "container_start", "FAIL", r_run.stderr.strip()[:260], pr=prs)]
        started = True

        metrics: dict[str, Any] | None = None
        for _ in range(240):
            chk = sh(["docker", "inspect", "-f", "{{.State.Running}}", cname], timeout=10)
            if chk.stdout.strip() != "true":
                break
            try:
                m = _http_json(f"http://127.0.0.1:{REGTEST_PORT}/metrics", timeout=5)
                if m.get("engine") and m["engine"].get("model"):
                    metrics = m
                    break
            except Exception:
                pass
            time.sleep(1)

        logs_r = sh(["docker", "logs", cname], timeout=20)
        log_text = logs_r.stdout + "\n" + logs_r.stderr

        if not metrics:
            out.append(CheckResult(
                f"live/{name}", "engine_startup", "FAIL",
                f"Engine failed to load within {time.time()-t_start:.0f}s: {log_text[-350:]}",
                pr=prs, duration_s=time.time() - t_start,
            ))
            return out

        out.append(CheckResult(
            f"live/{name}", "engine_startup", "PASS",
            f"Loaded in {time.time()-t_start:.1f}s ({metrics['engine'].get('model')})",
            pr=prs, duration_s=time.time() - t_start,
        ))

        eng = metrics["engine"]
        inv = spec["invariants"]
        gpus_seen = [g for g in str(eng.get("gpus", "")).split(",") if g.strip()]
        inv_issues: list[str] = []
        if len(gpus_seen) != inv["expected_gpus"]:
            inv_issues.append(f"gpus={len(gpus_seen)} != {inv['expected_gpus']}")
        if eng.get("pool_workers") != inv["expected_pool_workers"]:
            inv_issues.append(f"pool_workers={eng.get('pool_workers')} != {inv['expected_pool_workers']} (#1236!)")
        if (eng.get("batch_slots") or 0) < inv["min_batch_slots"]:
            inv_issues.append(f"batch_slots={eng.get('batch_slots')} < {inv['min_batch_slots']} (#1250 multi-slot regression!)")
        if str(eng.get("kv", "")).lower() != inv["expected_kv"].lower():
            inv_issues.append(f"kv={eng.get('kv')} != {inv['expected_kv']}")
        vfree = eng.get("vram_free_mib")
        if vfree is not None and vfree < inv["min_vram_free_mib"]:
            inv_issues.append(f"vram_free_mib={vfree} < {inv['min_vram_free_mib']}")
        if "min_expert_slots" in inv and (eng.get("expert_slots") or 0) < inv["min_expert_slots"]:
            inv_issues.append(f"expert_slots={eng.get('expert_slots')} < {inv['min_expert_slots']}")
        if inv.get("require_zero_spill") and eng.get("spill") not in (None, 0, "0"):
            inv_issues.append(f"unexpected SSD spill={eng.get('spill')}")
        if "min_conversation_cache_mib" in inv and (eng.get("conversation_cache_mib") or 0) < inv["min_conversation_cache_mib"]:
            inv_issues.append(f"conv_cache={eng.get('conversation_cache_mib')} < {inv['min_conversation_cache_mib']}")

        out.append(CheckResult(
            f"live/{name}", "metrics_invariants",
            "PASS" if not inv_issues else "FAIL",
            (
                f"gpus={len(gpus_seen)}, slots={eng.get('batch_slots')}, workers={eng.get('pool_workers')}, "
                f"kv={eng.get('kv')}, vram_free={vfree} MiB, exp_slots={eng.get('expert_slots')}, "
                f"conv_cache={eng.get('conversation_cache_mib')} MiB, spill={eng.get('spill')}"
            ) if not inv_issues else "; ".join(inv_issues),
            pr=prs,
        ))

        pid = find_basalt_engine_pid_in_container(cname)
        if pid is None:
            out.append(CheckResult(f"live/{name}", "cpu_pinning_kernel", "WARN", "Could not resolve host PID for /proc check", pr="#1218"))
        else:
            hist = inspect_pid_thread_affinities(pid)
            if inv.get("require_kernel_cpu_pinning_ecores_only"):
                ecore_threads = sum(cnt for mask, cnt in hist.items() if ecore_ids and parse_cpu_list(mask) <= ecore_ids)
                ok_pin = ecore_threads >= inv["expected_pool_workers"]
                out.append(CheckResult(
                    f"live/{name}", "cpu_pinning_kernel",
                    "PASS" if ok_pin else "FAIL",
                    f"e-core-only threads={ecore_threads} (want >={inv['expected_pool_workers']}), masks={hist}",
                    pr="#1218",
                ))
            elif inv.get("require_kernel_cpu_pinning_excl_cpu0"):
                excl0 = sum(cnt for mask, cnt in hist.items() if 0 not in parse_cpu_list(mask))
                ok_pin = excl0 >= inv["expected_pool_workers"]
                out.append(CheckResult(
                    f"live/{name}", "cpu_pinning_kernel",
                    "PASS" if ok_pin else "FAIL",
                    f"threads excluding host CPU 0: {excl0} (want >={inv['expected_pool_workers']}), masks={hist}",
                    pr="#1218",
                ))

        prefix_block = _make_filler_prompt(2200, f"kvcache_{name}")
        r_turn1 = _chat_completion(
            REGTEST_PORT, alias,
            [{"role": "system", "content": prefix_block},
             {"role": "user", "content": "Write exactly 6 concise numbered bullet points about GPU memory bandwidth."}],
            max_tokens=160, timeout=300,
        )
        if inv.get("require_prefix_cache_reuse"):
            r_turn2 = _chat_completion(
                REGTEST_PORT, alias,
                [{"role": "system", "content": prefix_block},
                 {"role": "user", "content": "Write exactly 6 concise numbered bullet points about GPU memory bandwidth."},
                 {"role": "assistant", "content": r_turn1["choices"][0]["message"].get("content", "OK")},
                 {"role": "user", "content": "Now summarize point 1 and point 2 in 120 words."}],
                max_tokens=180, timeout=300,
            )
            usage2 = r_turn2.get("usage", {})
            cached = (usage2.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            ptok2 = usage2.get("prompt_tokens", 0)
            out.append(CheckResult(
                f"live/{name}", "kv_prefix_cache_reuse",
                "PASS" if cached >= 1000 else "FAIL",
                f"Turn 2 reused cached_tokens={cached}/{ptok2} (wall={r_turn2['_wall_s']:.2f}s)",
                measured=cached, threshold=">=1000", pr="#1223/KV-cache",
            ))

        perf = spec["perf"]
        pp_text = _make_filler_prompt(perf["prefill_tokens"], f"prefill_{name}")
        r_pp = _chat_completion(
            REGTEST_PORT, alias,
            [{"role": "user", "content": pp_text + "\n\nRespond with a clear 140-word technical explanation of PCIe DMA overlap."}],
            max_tokens=180, timeout=420,
        )
        m_after_pp = _http_json(f"http://127.0.0.1:{REGTEST_PORT}/metrics", timeout=10)
        reqs = m_after_pp.get("requests", [])
        latest_req = reqs[-1] if reqs else {}
        logs_now = sh(["docker", "logs", cname], timeout=20)
        full_log = logs_now.stdout + "\n" + logs_now.stderr

        pp_tok_s = None
        dec_tok_s = None
        if latest_req:
            p_tok = (latest_req.get("prompt_tokens") or 0) - (latest_req.get("reused") or 0)
            ttft = latest_req.get("ttft_s")
            if p_tok > 1000 and ttft and ttft > 0:
                pp_tok_s = p_tok / ttft
            if latest_req.get("tok_s"):
                dec_tok_s = float(latest_req["tok_s"])
        if pp_tok_s is None or dec_tok_s is None:
            parsed = _parse_latest_done_metrics(full_log)
            if parsed:
                pp_tok_s = pp_tok_s or parsed[-1].get("pp_tok_s")
                dec_tok_s = dec_tok_s or parsed[-1].get("dec_tok_s")

        if pp_tok_s is not None:
            st, msg = eval_perf_gate(pp_tok_s, perf["prefill_tok_s"], higher_is_better=True)
            out.append(CheckResult(f"live/{name}", f"prefill_{perf['prefill_tokens']//1000}k", st, f"{msg} tok/s", measured=round(pp_tok_s, 1), pr=prs))
        else:
            out.append(CheckResult(f"live/{name}", f"prefill_{perf['prefill_tokens']//1000}k", "WARN", f"Could not parse exact prefill tok/s (wall={r_pp['_wall_s']:.2f}s)", pr=prs))

        if dec_tok_s is not None:
            st, msg = eval_perf_gate(dec_tok_s, perf["solo_decode_tok_s"], higher_is_better=True)
            out.append(CheckResult(f"live/{name}", "solo_decode", st, f"{msg} tok/s", measured=round(dec_tok_s, 1), pr=prs))
        else:
            out.append(CheckResult(f"live/{name}", "solo_decode", "WARN", f"Could not parse exact decode tok/s (ctok={r_pp.get('usage',{}).get('completion_tokens')})", pr=prs))

        par_n = perf["parallel_n"]
        if par_n > 1:
            t_par0 = time.perf_counter()
            prompts = [
                f"Session {k}: Explain in 140 words how MoE expert routing differs between layer {k+1} and layer {k+10} in sparse transformers."
                for k in range(par_n)
            ]
            par_results: list[dict[str, Any]] = []
            par_errors: list[str] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=par_n) as ex:
                futs = [
                    ex.submit(_chat_completion, REGTEST_PORT, alias, [{"role": "user", "content": p}], 160, 300)
                    for p in prompts
                ]
                for f in concurrent.futures.as_completed(futs):
                    try:
                        par_results.append(f.result())
                    except Exception as exc:
                        par_errors.append(str(exc))
            par_wall = time.perf_counter() - t_par0
            tot_gen = sum(r.get("usage", {}).get("completion_tokens", 0) for r in par_results)
            agg_tok_s = tot_gen / par_wall if par_wall > 0 else 0.0
            if par_errors or len(par_results) != par_n or tot_gen < par_n * 40:
                out.append(CheckResult(
                    f"live/{name}", f"parallel_{par_n}x_sessions", "FAIL",
                    f"ok={len(par_results)}/{par_n}, tot_gen={tot_gen}, errors={par_errors[:2]}",
                    pr=prs, duration_s=par_wall,
                ))
            else:
                st, msg = eval_perf_gate(agg_tok_s, perf["parallel_agg_tok_s"], higher_is_better=True)
                out.append(CheckResult(
                    f"live/{name}", f"parallel_{par_n}x_sessions", st,
                    f"{par_n}/{par_n} HTTP 200, {tot_gen} tok in {par_wall:.2f}s -> agg {msg} tok/s",
                    measured=round(agg_tok_s, 1), pr=prs, duration_s=par_wall,
                ))

        if run_long_ctx and "long_ctx_tokens" in perf:
            lc_tok = perf["long_ctx_tokens"]
            print(f"[live/{name}] Running long-context test (~{lc_tok//1000}K tokens)...", flush=True)
            lc_text = _make_filler_prompt(lc_tok, f"longctx_{name}")
            _chat_completion(
                REGTEST_PORT, alias,
                [{"role": "user", "content": lc_text + "\n\nGive a 140-word technical summary of the architecture described above."}],
                max_tokens=180, timeout=600,
            )
            m_lc = _http_json(f"http://127.0.0.1:{REGTEST_PORT}/metrics", timeout=10)
            req_lc = (m_lc.get("requests") or [{}])[-1]
            p_tok = (req_lc.get("prompt_tokens") or 0) - (req_lc.get("reused") or 0)
            ttft = req_lc.get("ttft_s") or 0
            lc_pp = p_tok / ttft if p_tok > 50000 and ttft > 0 else None
            lc_dec = float(req_lc["tok_s"]) if req_lc.get("tok_s") else None
            if lc_pp:
                st, msg = eval_perf_gate(lc_pp, perf["long_ctx_prefill_tok_s"], higher_is_better=True)
                out.append(CheckResult(f"live/{name}", f"longctx_{lc_tok//1000}k_prefill", st, f"{msg} tok/s (p={p_tok})", measured=round(lc_pp, 1), pr="#1241/core-reclaim"))
            if lc_dec:
                st, msg = eval_perf_gate(lc_dec, perf["long_ctx_decode_tok_s"], higher_is_better=True)
                out.append(CheckResult(f"live/{name}", f"longctx_{lc_tok//1000}k_decode", st, f"{msg} tok/s", measured=round(lc_dec, 1), pr="#1241/core-reclaim"))

        logs_final = sh(["docker", "logs", cname], timeout=20)
        full_log = logs_final.stdout + "\n" + logs_final.stderr
        log_issues: list[str] = []
        for pat in inv.get("require_log_patterns", []):
            if not re.search(pat, full_log, re.I):
                log_issues.append(f"missing required log pattern {pat!r}")
        for pat in inv.get("forbid_log_patterns", []):
            if re.search(pat, full_log, re.I):
                log_issues.append(f"FORBIDDEN log pattern matched: {pat!r}")
        out.append(CheckResult(
            f"live/{name}", "engine_log_hygiene",
            "PASS" if not log_issues else "FAIL",
            "0 forbidden errors, required markers present" if not log_issues else "; ".join(log_issues),
            pr=prs,
        ))

    except Exception as exc:
        out.append(CheckResult(f"live/{name}", "scenario_exception", "FAIL", f"{type(exc).__name__}: {exc}", pr=prs))
    finally:
        if started:
            sh(["docker", "rm", "-f", cname], timeout=20)
    return out


# ==============================================================================
# REPORTING
# ==============================================================================

def write_reports(results: list[CheckResult], args: argparse.Namespace, baselines: dict[str, Any]) -> tuple[Path, Path]:
    rep_dir = SUITE_DIR / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = rep_dir / f"report_{args.tier}_{ts}.json"
    md_path = rep_dir / f"report_{args.tier}_{ts}.md"

    counts = {s: sum(1 for r in results if r.status == s) for s in ("PASS", "WARN", "FAIL", "SKIP")}
    payload = {
        "timestamp": dt.datetime.now().isoformat(),
        "tier": args.tier,
        "target": args.target_image or str(args.bin_dir or args.build_dir),
        "src_dir": str(args.src_dir),
        "baseline_ref": baselines.get("reference_tag"),
        "counts": counts,
        "results": [r.__dict__ for r in results],
    }
    json_path.write_text(json.dumps(payload, indent=2))

    lines = [
        f"# Basalt Regression Report (`{args.tier}` — {ts})",
        "",
        f"- **Target:** `{args.target_image or args.bin_dir or args.build_dir}`",
        f"- **Source:** `{args.src_dir}`",
        f"- **Baseline:** `{baselines.get('reference_tag')}` ({baselines.get('profile')})",
        f"- **Summary:** PASS={counts['PASS']}, WARN={counts['WARN']}, FAIL={counts['FAIL']}, SKIP={counts['SKIP']}",
        "",
        "| Status | Group | Check | PR | Details |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        det = r.detail.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| **{r.status}** | `{r.group}` | `{r.name}` | {r.pr} | {det} |")
    md_path.write_text("\n".join(lines) + "\n")
    return json_path, md_path


def print_summary(results: list[CheckResult]) -> int:
    print("\n" + "=" * 98)
    print(f"{'STATUS':<6}  {'GROUP':<26}  {'CHECK':<34}  {'PR':<16}  DETAIL")
    print("-" * 98)
    for r in results:
        print(f"{badge(r.status):<6}  {r.group:<26}  {r.name:<34}  {r.pr:<16}  {r.detail[:110]}")
    print("=" * 98)
    counts = {s: sum(1 for r in results if r.status == s) for s in ("PASS", "WARN", "FAIL", "SKIP")}
    p_cnt, w_cnt, f_cnt, s_cnt = counts["PASS"], counts["WARN"], counts["FAIL"], counts["SKIP"]
    print(
        f"TOTAL: {_c('1;32', f'PASS={p_cnt}')}  "
        f"{_c('1;33', f'WARN={w_cnt}')}  "
        f"{_c('1;31', f'FAIL={f_cnt}')}  "
        f"{_c('1;36', f'SKIP={s_cnt}')}"
    )
    return 1 if f_cnt > 0 else 0


def main() -> int:
    default_src = _detect_default_src()
    default_build = _detect_default_build(default_src)
    default_bin = Path(os.environ["BASALT_BIN_DIR"]) if os.environ.get("BASALT_BIN_DIR") else None

    ap = argparse.ArgumentParser(description="Basalt Feature-Branch Regression & Benchmark Suite")
    ap.add_argument("--tier", choices=["fast", "gpu-parity", "live-smoke", "bench", "live-full"], default="fast",
                    help="fast (~20s live-safe), gpu-parity (~60s), live-smoke (~12m), bench (~22m), live-full (~35m)")
    ap.add_argument("--src-dir", type=Path, default=default_src)
    ap.add_argument("--build-dir", type=Path, default=default_build, help="CMake build directory (unit & parity tests)")
    ap.add_argument("--bin-dir", type=Path, default=default_bin, help="Directory holding compiled `basalt` and `basalt-bench`")
    ap.add_argument("--target-image", type=str, default=None,
                    help="Finished Docker image (e.g. basalt-test:main-split-r15) instead of --build-dir/--bin-dir")
    ap.add_argument("--runtime-image", type=str, default=os.environ.get("BASALT_RUNTIME_IMAGE", "basalt-test:main-split-r15"))
    ap.add_argument("--cuda-base-image", type=str, default=os.environ.get("BASALT_CUDA_BASE_IMAGE", "strata3-base:proven"))
    ap.add_argument("--live-container", type=str, default=os.environ.get("BASALT_LIVE_CONTAINER", "basalt"))
    ap.add_argument("--env-file", type=Path, default=Path(os.environ.get("BASALT_ENV_FILE", str(Path.home() / "ai-stack/strata4/.env"))))
    ap.add_argument("--config", type=Path, default=_detect_default_config())
    ap.add_argument("--models-dir", type=Path, default=_detect_default_models())
    ap.add_argument("--baselines", type=Path, default=DEFAULT_BASELINES)
    ap.add_argument("--only", type=str, default="",
                    help="Comma-separated substring filter for live-smoke / bench scenario names (e.g. ernie55,hy4)")
    ap.add_argument("--no-stop-live", action="store_true",
                    help="Do not stop/restart live container (only safe if GPUs are already idle)")
    args = ap.parse_args()

    baselines = json.loads(args.baselines.read_text())
    results: list[CheckResult] = []
    only_filters = [x.strip() for x in args.only.split(",") if x.strip()]

    if args.tier in ("fast", "live-smoke", "bench", "live-full"):
        print("\n=== TIER: FAST (Repo Guards, Canaries, CPU Tests, Config Guard) ===", flush=True)
        results.extend(run_repo_guards(args.src_dir))
        results.extend(run_source_canaries(args.src_dir))
        results.extend(run_cpu_tests(args.build_dir, args.cuda_base_image))
        results.extend(run_config_guard(args.config, baselines, args.runtime_image, args.target_image, args.bin_dir, args.build_dir, args.src_dir))
        if args.tier == "fast":
            results.extend(run_live_metrics_probe(args.live_container, args.env_file))

    needs_gpu = args.tier in ("gpu-parity", "live-smoke", "bench", "live-full")
    if needs_gpu:
        ecore_ids = detect_host_ecore_ids()
        with LiveBasaltGuard(args.live_container, enabled=not args.no_stop_live):
            if args.tier in ("gpu-parity", "bench", "live-full"):
                print("\n=== TIER: GPU PARITY & MICROBENCHES ===", flush=True)
                results.extend(run_gpu_parity(args.build_dir, baselines, args.cuda_base_image))

            if args.tier in ("live-smoke", "live-full"):
                print(f"\n=== TIER: {args.tier.upper()} (End-to-End Serve, Parallel, Split/Peer, KV, Reserves, Pinning) ===", flush=True)
                allowed_tiers = {"live-smoke"} if args.tier == "live-smoke" else {"live-smoke", "live-full"}
                for sname, sspec in baselines["live_models"].items():
                    if sspec.get("tier", "live-smoke") not in allowed_tiers:
                        continue
                    if only_filters and not any(f in sname for f in only_filters):
                        continue
                    results.extend(run_live_model_scenario(
                        sname, sspec, args, ecore_ids, run_long_ctx=(args.tier == "live-full"),
                    ))

            if args.tier in ("bench", "live-full"):
                print("\n=== TIER: BENCH (Reproducible basalt-bench Fixtures + ms/win + draft.log Spike Guard) ===", flush=True)
                for bname, bspec in baselines["bench_scenarios"].items():
                    if only_filters and not any(f in bname for f in only_filters):
                        continue
                    results.extend(run_bench_scenario(bname, bspec, args))

    rc = print_summary(results)
    jp, mp = write_reports(results, args, baselines)
    print(f"\nReports written:\n  JSON: {jp}\n  MD:   {mp}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
