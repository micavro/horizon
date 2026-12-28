#!/usr/bin/env python3
"""Extract single-source-of-truth paper metrics from frozen real-GPU logs.

Reads ONLY from:
  - D:/cs研究/outputs/v10_results
  - D:/cs研究/outputs/v10_extra_results
  - D:/cs研究/outputs/standalone6_results

Writes:
  - D:/cs研究/submissions/iwqos2027/paper_metrics.json

Never modifies any raw result directory.
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import statistics
from typing import Any

import numpy as np
from scipy import stats as scipy_stats

ROOT = pathlib.Path(r"D:\cs研究\outputs")
V10_DIR = ROOT / "v10_results"
EXTRA_DIR = ROOT / "v10_extra_results"
S6_DIR = ROOT / "standalone6_results"
OUT_PATH = pathlib.Path(r"D:\cs研究\submissions\iwqos2027\paper_metrics.json")

MAIN_POLICIES = ["fcfs", "autellix_nopreempt", "mars", "concur", "thunderagent", "v8"]
ALL_MAIN_REF = MAIN_POLICIES + ["req_sjf", "v8_ord", "mars_engine_only"]
ABL_ARMS = [
    "fcfs",
    "v8",
    "req_gate_ord_resid",
    "v8_ord",
    "v8_sprint2",
    "v8_point",
    "v8_nocensor",
    "v8_flatkm",
]
SWEEP_ARMS = ["fcfs", "mars", "thunderagent", "v8"]

MAIN_CELLS = [
    ("llama70b_all6", "llama70b", "all6_uniform", V10_DIR / "v10_a800_llama70b_all6_uniform_s61"),
    ("llama70b_suite", "llama70b", "suite_mixed", V10_DIR / "v10_a800_llama70b_suite_mixed_s61"),
    ("llama70b_swe", "llama70b", "swebench_verified", V10_DIR / "v10_a800_llama70b_swebench_s61"),
    ("moe_all6", "qwen3-30b-a3b", "all6_uniform", V10_DIR / "v10_moe_all6_uniform_s61"),
    ("moe_suite", "qwen3-30b-a3b", "suite_mixed", V10_DIR / "v10_moe_suite_mixed_s62_all8"),
    ("moe_swe", "qwen3-30b-a3b", "swebench_verified", V10_DIR / "v10_moe_swebench_verified_s61"),
    ("llama8b_all6", "llama8b", "all6_uniform", V10_DIR / "v10_llama8b_all6_uniform_s61"),
    ("llama8b_suite", "llama8b", "suite_mixed", V10_DIR / "v10_llama8b_suite_mixed_s61_all8"),
    ("llama8b_swe", "llama8b", "swebench_verified", V10_DIR / "v10_llama8b_swebench_verified_s61"),
]

GLM_LARGEN_CELLS = [
    ("glm_all6_n180", "all6_uniform", 180, 0.80, EXTRA_DIR / "glm45air_largen" / "v10_a800_glm45air_all6_n180_r080_s61"),
    ("glm_suite_n240", "suite_mixed", 240, 1.00, EXTRA_DIR / "glm45air_largen" / "v10_a800_glm45air_suite_n240_r100_s61"),
    ("glm_swe_n120", "swebench_verified", 120, 0.50, EXTRA_DIR / "glm45air_largen" / "v10_a800_glm45air_swe_n120_r050_s61"),
]

SWEEP_GROUPS = {
    "llama8b_suite": [
        (0.03, EXTRA_DIR / "ab_sweep" / "8b_suite_rates_s61" / "r003"),
        (0.05, EXTRA_DIR / "ab_sweep" / "8b_suite_rates_s61" / "r005"),
        (0.08, EXTRA_DIR / "ab_sweep" / "8b_suite_rates_s61" / "r008"),
        (0.10, V10_DIR / "v10_llama8b_suite_mixed_s61_all8"),
        (0.14, EXTRA_DIR / "ab_sweep" / "8b_suite_rates_s61" / "r014"),
    ],
    "moe_suite": [
        (0.10, EXTRA_DIR / "ab_sweep" / "moe_suite_rates_s62" / "r010"),
        (0.20, EXTRA_DIR / "ab_sweep" / "moe_suite_rates_s62" / "r020"),
        (0.30, V10_DIR / "v10_moe_suite_mixed_s62_all8"),
        (0.45, EXTRA_DIR / "ab_sweep" / "moe_suite_rates_s62" / "r045"),
        (0.60, EXTRA_DIR / "ab_sweep" / "moe_suite_rates_s62" / "r060"),
    ],
}

STANDALONE6_CELLS = [
    ("moe_tree_search", "qwen3-30b-a3b", "tree_search", 96, 0.65, S6_DIR / "moe_tree_search_n96_r065_s61"),
    ("moe_deep_research", "qwen3-30b-a3b", "deep_research", 64, 0.22, S6_DIR / "moe_deep_research_n64_r022_s61"),
    ("moe_dr_multiwave", "qwen3-30b-a3b", "dr_multiwave", 48, 0.11, S6_DIR / "moe_dr_multiwave_n48_r011_s61"),
    ("moe_pipeline", "qwen3-30b-a3b", "pipeline", 56, 0.16, S6_DIR / "moe_pipeline_n56_r016_s61"),
    ("moe_swe_loop", "qwen3-30b-a3b", "swe_loop", 48, 0.13, S6_DIR / "moe_swe_loop_n48_r013_s61"),
    ("moe_api_agent", "qwen3-30b-a3b", "api_agent", 120, 1.50, S6_DIR / "moe_api_agent_n120_r150_s61"),
    ("8b_tree_search", "llama8b", "tree_search", 80, 0.28, S6_DIR / "8b_tree_search_n80_r028_s61"),
    ("8b_deep_research", "llama8b", "deep_research", 50, 0.08, S6_DIR / "8b_deep_research_n50_r008_s61"),
    ("8b_dr_multiwave", "llama8b", "dr_multiwave", 40, 0.04, S6_DIR / "8b_dr_multiwave_n40_r004_s61"),
    ("8b_pipeline", "llama8b", "pipeline", 48, 0.055, S6_DIR / "8b_pipeline_n48_r0055_s61"),
    ("8b_swe_loop", "llama8b", "swe_loop", 20, 0.015, S6_DIR / "8b_swe_loop_n20_r0015_s61"),
    ("8b_api_agent", "llama8b", "api_agent", 100, 0.80, S6_DIR / "8b_api_agent_n100_r080_s61"),
]

PROM_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eE]+)")


def parse_prom(path: pathlib.Path) -> dict[str, float]:
    """Parse Prometheus text format into summed scalar metrics + transfer_type keys."""
    out: dict[str, float] = {}
    if not path.exists() or path.stat().st_size == 0:
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("vllm:"):
            continue
        m = PROM_LINE_RE.match(line.strip())
        if not m:
            continue
        name, labels, val_s = m.group(1), m.group(2) or "", m.group(3)
        if name.endswith("_created") or name.endswith("_bucket"):
            continue
        try:
            val = float(val_s)
        except ValueError:
            continue
        if math.isnan(val) or math.isinf(val):
            continue
        out[name] = out.get(name, 0.0) + val
        if labels and "transfer_type=" in labels:
            tm = re.search(r'transfer_type="([^"]+)"', labels)
            if tm:
                k = f"{name}[{tm.group(1)}]"
                out[k] = out.get(k, 0.0) + val
    return out


def prom_delta(before_path: pathlib.Path, after_path: pathlib.Path) -> dict[str, Any]:
    if not after_path.exists() or after_path.stat().st_size == 0:
        return {}
    pb = parse_prom(before_path) if before_path.exists() else {}
    pa = parse_prom(after_path)
    if not pa:
        return {}

    def dd(k: str) -> float:
        return pa.get(k, 0.0) - pb.get(k, 0.0)

    pq = dd("vllm:prefix_cache_queries_total")
    ph = dd("vllm:prefix_cache_hits_total")
    eq = dd("vllm:external_prefix_cache_queries_total")
    eh = dd("vllm:external_prefix_cache_hits_total")
    q_cnt = dd("vllm:request_queue_time_seconds_count")
    itl_cnt = dd("vllm:inter_token_latency_seconds_count")
    pcie_load_bytes = dd("vllm:kv_offload_load_bytes_total")
    if pcie_load_bytes <= 0:
        pcie_load_bytes = dd("vllm:kv_offload_total_bytes_total[CPU_to_GPU]")
    pcie_store_bytes = dd("vllm:kv_offload_store_bytes_total")
    if pcie_store_bytes <= 0:
        pcie_store_bytes = dd("vllm:kv_offload_total_bytes_total[GPU_to_CPU]")

    return {
        "preemptions": int(round(dd("vllm:num_preemptions_total"))),
        "hbm_hit_pct": round(100.0 * ph / pq, 2) if pq > 0 else None,
        "prefix_queries_m": round(pq / 1e6, 3),
        "prefix_hits_m": round(ph / 1e6, 3),
        "ext_hit_pct": round(100.0 * eh / eq, 2) if eq > 0 else None,
        "ext_hits_m": round(eh / 1e6, 3),
        "pcie_load_tb": round(pcie_load_bytes / 1e12, 3),
        "pcie_store_tb": round(pcie_store_bytes / 1e12, 3),
        "async_stall_s": round(dd("vllm:kv_offload_lookup_async_delay_seconds_sum"), 1),
        "computed_prefill_tokens": int(round(dd("vllm:request_prefill_kv_computed_tokens_sum"))),
        "mean_queue_s": round(dd("vllm:request_queue_time_seconds_sum") / q_cnt, 3) if q_cnt > 0 else None,
        "mean_itl_ms": round(1000.0 * dd("vllm:inter_token_latency_seconds_sum") / itl_cnt, 2) if itl_cnt > 0 else None,
        "gen_tokens": int(round(dd("vllm:generation_tokens_total"))),
        "prompt_tokens": int(round(dd("vllm:prompt_tokens_total"))),
        "iter_count": int(round(dd("vllm:iteration_tokens_total_count"))),
        "mean_iter_tokens": round(
            dd("vllm:iteration_tokens_total_sum") / max(1.0, dd("vllm:iteration_tokens_total_count")), 1
        ),
    }


def pct(arr: list[float], q: float) -> float | None:
    if not arr:
        return None
    return round(float(np.percentile(arr, q)), 2)


def get_jct(rec: dict[str, Any]) -> float | None:
    v = rec.get("jct_s")
    if v is None:
        v = rec.get("end_s")
    if v is None:
        return None
    return float(v)


def load_arm_records(run_dir: pathlib.Path, arm: str) -> dict[str, Any] | None:
    jf = run_dir / f"{arm}.jsonl"
    if not jf.exists():
        return None
    recs = []
    for ln in jf.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            recs.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    if not recs:
        return None
    by_pid: dict[str, dict[str, Any]] = {}
    ok_recs = []
    fail_recs = []
    for r in recs:
        pid = r.get("program_id")
        jct = get_jct(r)
        if r.get("status") == "ok" and jct is not None:
            ok_recs.append(r)
            if pid is not None:
                by_pid[pid] = r
        else:
            fail_recs.append(r)

    jcts = sorted(get_jct(r) for r in ok_recs)  # type: ignore[misc]
    out_toks = 0
    capped_calls = 0
    capped_progs = 0
    longest_calls = []
    first_call_waits = []
    call_lats_warm = []
    call_lats_cold = []
    makespan = 0.0

    for r in ok_recs:
        arr_abs = float(r.get("arrival_abs_s") or r.get("arrival_s") or 0.0)
        end_rel = get_jct(r) or 0.0
        makespan = max(makespan, arr_abs + end_rel)
        llm = [n for n in r.get("nodes", []) if n.get("kind") == "llm"]
        r_capped = False
        r_max_lat = 0.0
        first_node = None
        for n in llm:
            ot = int(n.get("output_tokens") or 0)
            out_toks += ot
            if ot >= 4096:
                capped_calls += 1
                r_capped = True
            lat = float(n.get("latency_s") or 0.0)
            if lat > r_max_lat:
                r_max_lat = lat
            if first_node is None or float(n.get("start_s") or 0.0) < float(first_node.get("start_s") or 0.0):
                first_node = n
            pt = int(n.get("prompt_tokens") or 0)
            ct = int(n.get("cached_tokens") or 0)
            uncached = max(0, pt - ct)
            if uncached >= 1024 and (ct / max(1, pt)) < 0.7:
                call_lats_cold.append(lat)
            else:
                call_lats_warm.append(lat)
        if r_capped:
            capped_progs += 1
        if llm:
            longest_calls.append(r_max_lat)
        if first_node is not None:
            first_call_waits.append(float(first_node.get("latency_s") or 0.0))

    af = run_dir / f"metrics-{arm}-after.prom"
    ff = run_dir / f"metrics-{arm}-failed.prom"
    bf = run_dir / f"metrics-{arm}-before.prom"
    prom = prom_delta(bf, af if af.exists() and af.stat().st_size > 0 else ff)

    # Check if failed programs had L0 timeout
    l0_failures = 0
    for r in fail_recs:
        llm = [n for n in r.get("nodes", []) if n.get("kind") == "llm"]
        if len(llm) <= 1 and (not llm or llm[0].get("status") != "ok"):
            l0_failures += 1

    return {
        "arm": arm,
        "ok": len(ok_recs),
        "total": len(recs),
        "failed": len(fail_recs),
        "l0_failures": l0_failures,
        "complete": af.exists() and af.stat().st_size > 0 and len(fail_recs) == 0,
        "mean": round(statistics.mean(jcts), 2) if jcts else None,
        "p50": pct(jcts, 50),
        "p90": pct(jcts, 90),
        "p95": pct(jcts, 95),
        "p99": pct(jcts, 99),
        "max_jct": round(max(jcts), 2) if jcts else None,
        "makespan_s": round(makespan, 1),
        "total_output_tokens": out_toks,
        "capped_calls": capped_calls,
        "capped_programs": capped_progs,
        "longest_call_mean_s": round(statistics.mean(longest_calls), 2) if longest_calls else None,
        "longest_call_p90_s": pct(longest_calls, 90),
        "longest_call_max_s": round(max(longest_calls), 2) if longest_calls else None,
        "first_call_mean_s": round(statistics.mean(first_call_waits), 2) if first_call_waits else None,
        "first_call_max_s": round(max(first_call_waits), 2) if first_call_waits else None,
        "cold_call_mean_s": round(statistics.mean(call_lats_cold), 2) if call_lats_cold else None,
        "cold_call_count": len(call_lats_cold),
        "warm_call_mean_s": round(statistics.mean(call_lats_warm), 2) if call_lats_warm else None,
        "warm_call_count": len(call_lats_warm),
        "prom": prom,
        "_jcts": jcts,
        "_by_pid": by_pid,
    }


def prog_out_tokens(rec: dict[str, Any]) -> int:
    return sum(int(n.get("output_tokens") or 0) for n in rec.get("nodes", []) if n.get("kind") == "llm")


def paired_delta_ci(arm_rec: dict[str, Any], base_rec: dict[str, Any], n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    pids = sorted(set(arm_rec["_by_pid"].keys()) & set(base_rec["_by_pid"].keys()))
    if not pids:
        return {}
    a = np.array([get_jct(arm_rec["_by_pid"][p]) for p in pids], dtype=float)
    b = np.array([get_jct(base_rec["_by_pid"][p]) for p in pids], dtype=float)
    mean_a = float(a.mean())
    mean_b = float(b.mean())
    delta_pct = (mean_a - mean_b) / mean_b * 100.0 if mean_b > 0 else 0.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pids), size=(n_boot, len(pids)))
    ba = a[idx].mean(axis=1)
    bb = b[idx].mean(axis=1)
    bd = (ba - bb) / np.where(bb > 0, bb, 1.0) * 100.0
    lo, hi = np.percentile(bd, [2.5, 97.5])
    return {
        "n_paired": len(pids),
        "delta_pct": round(delta_pct, 2),
        "ci_lo": round(float(lo), 2),
        "ci_hi": round(float(hi), 2),
    }


def output_adjusted_vs_v8(arm_rec: dict[str, Any], v8_rec: dict[str, Any], n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    """Fit ΔJCT = α + β·Δout across common programs (arm - v8).

    Positive alpha_pct means v8 is faster at equal output tokens.
    """
    pids = sorted(set(arm_rec["_by_pid"].keys()) & set(v8_rec["_by_pid"].keys()))
    if len(pids) < 5:
        return {}
    dj = np.array([get_jct(arm_rec["_by_pid"][p]) - get_jct(v8_rec["_by_pid"][p]) for p in pids], dtype=float)
    dout = np.array([prog_out_tokens(arm_rec["_by_pid"][p]) - prog_out_tokens(v8_rec["_by_pid"][p]) for p in pids], dtype=float)
    v8_mean = float(np.mean([get_jct(v8_rec["_by_pid"][p]) for p in pids]))
    raw_pct = float(dj.mean() / v8_mean * 100.0) if v8_mean > 0 else 0.0

    def fit_alpha(y: np.ndarray, x: np.ndarray) -> float:
        xc = x - x.mean()
        denom = float(np.dot(xc, xc))
        if denom < 1e-9:
            return float(y.mean())
        beta = float(np.dot(xc, y - y.mean())) / denom
        return float(y.mean() - beta * x.mean())

    alpha = fit_alpha(dj, dout)
    rng = np.random.default_rng(seed)
    boot_a = np.empty(n_boot, dtype=float)
    n = len(pids)
    for i in range(n_boot):
        ii = rng.integers(0, n, size=n)
        boot_a[i] = fit_alpha(dj[ii], dout[ii]) / v8_mean * 100.0
    lo, hi = np.percentile(boot_a, [2.5, 97.5])
    alpha_pct = alpha / v8_mean * 100.0 if v8_mean > 0 else 0.0
    sig = bool(lo > 0 or hi < 0)

    # Wilcoxon signed-rank test on raw paired differences
    diffs_nz = dj[np.abs(dj) > 1e-9]
    if len(diffs_nz) >= 5:
        try:
            w_p = float(scipy_stats.wilcoxon(diffs_nz).pvalue)
        except Exception:
            w_p = 1.0
    else:
        w_p = 1.0
    v8_wins = int(np.sum(dj > 0))
    sign_p = float(scipy_stats.binomtest(v8_wins, len(pids), 0.5).pvalue) if len(pids) > 0 else 1.0

    # Share of summed ΔJCT carried by top 10% of programs (sorted by dj descending when v8 wins overall)
    top_k = max(1, int(math.ceil(0.10 * len(pids))))
    total_d = float(dj.sum())
    if abs(total_d) > 1e-6:
        top_share = float(np.sort(dj)[::-1][:top_k].sum() / total_d * 100.0) if total_d > 0 else float(np.sort(dj)[:top_k].sum() / total_d * 100.0)
    else:
        top_share = 0.0

    # Cap-free subset (neither arm hit 4096 cap)
    cf_pids = []
    for p in pids:
        ra = arm_rec["_by_pid"][p]
        rv = v8_rec["_by_pid"][p]
        a_cap = any(int(n.get("output_tokens") or 0) >= 4096 for n in ra.get("nodes", []) if n.get("kind") == "llm")
        v_cap = any(int(n.get("output_tokens") or 0) >= 4096 for n in rv.get("nodes", []) if n.get("kind") == "llm")
        if not a_cap and not v_cap:
            cf_pids.append(p)
    cf_pct = None
    if len(cf_pids) >= 5:
        cf_a = np.mean([get_jct(arm_rec["_by_pid"][p]) for p in cf_pids])
        cf_v = np.mean([get_jct(v8_rec["_by_pid"][p]) for p in cf_pids])
        cf_pct = round(float((cf_a - cf_v) / cf_v * 100.0), 2)

    return {
        "n_paired": len(pids),
        "raw_pct": round(raw_pct, 2),
        "alpha_pct": round(alpha_pct, 2),
        "ci_lo": round(float(lo), 2),
        "ci_hi": round(float(hi), 2),
        "sig": sig,
        "wilcoxon_p": float(f"{w_p:.4g}"),
        "v8_wins": v8_wins,
        "sign_p": float(f"{sign_p:.4g}"),
        "top10_share_pct": round(top_share, 1),
        "capfree_n": len(cf_pids),
        "capfree_pct": cf_pct,
    }


def strip_private(rec: dict[str, Any], keep_jcts: bool = False) -> dict[str, Any]:
    out = {k: v for k, v in rec.items() if not k.startswith("_")}
    if keep_jcts:
        out["jcts_sorted"] = [round(x, 2) for x in rec["_jcts"]]
    return out


def extract_cell(run_dir: pathlib.Path, arm_list: list[str], keep_jcts_arms: set[str] | None = None) -> dict[str, Any]:
    raw: dict[str, dict[str, Any]] = {}
    for arm in arm_list:
        r = load_arm_records(run_dir, arm)
        if r is not None:
            raw[arm] = r
    fcfs = raw.get("fcfs")
    v8 = raw.get("v8")
    arms_out: dict[str, Any] = {}
    for arm, r in raw.items():
        keep = bool(keep_jcts_arms and arm in keep_jcts_arms)
        d = strip_private(r, keep_jcts=keep)
        if fcfs is not None and arm != "fcfs":
            ci = paired_delta_ci(r, fcfs)
            d["vs_fcfs"] = ci
            if r["mean"] is not None and fcfs["mean"]:
                d["delta_vs_fcfs_pct"] = round((r["mean"] - fcfs["mean"]) / fcfs["mean"] * 100.0, 2)
        elif arm == "fcfs":
            d["delta_vs_fcfs_pct"] = 0.0
        if v8 is not None and arm != "v8":
            d["adj_vs_v8"] = output_adjusted_vs_v8(r, v8)
        arms_out[arm] = d

    # Imputation bounds if an arm has failures relative to v8
    imputation = {}
    if v8 is not None:
        for arm, r in raw.items():
            if arm == "v8" or r["failed"] == 0:
                continue
            ok_jcts = r["_jcts"]
            n_tot = r["total"]
            fail_pids = [
                json.loads(ln).get("program_id")
                for ln in (run_dir / f"{arm}.jsonl").read_text(encoding="utf-8", errors="replace").splitlines()
                if ln.strip() and json.loads(ln).get("status") != "ok"
            ]
            lo_sum = sum(ok_jcts) + 3600.0 * r["failed"]
            hi_extra = sum(get_jct(v8["_by_pid"][p]) if p in v8["_by_pid"] else 0.0 for p in fail_pids)
            hi_sum = sum(ok_jcts) + 3600.0 * r["failed"] + hi_extra
            imputation[arm] = {
                "failed": r["failed"],
                "total": n_tot,
                "bound_lo_s": round(lo_sum / n_tot, 1),
                "bound_hi_s": round(hi_sum / n_tot, 1),
                "v8_mean_s": v8["mean"],
            }

    return {"dir": run_dir.name, "arms": arms_out, "imputation": imputation}


def main() -> None:
    metrics: dict[str, Any] = {
        "main_matrix": {},
        "glm_largen": {},
        "sweeps": {},
        "standalone6": {},
        "mixed_ablations": {},
        "hardware_step_probe": {
            # Direct measured step latencies on 48 GB RTX A6000 (chunk_budget=8192, 12 active decodes)
            "moe_30b_tp2": {"pure_decode_ms": 31.9, "mixed_8k_ms": 713.9, "ratio": 22.4},
            "dense_8b_tp1": {"pure_decode_ms": 28.7, "mixed_8k_ms": 1272.0, "ratio": 44.3},
            "async_sched_gap_probe": {
                "model": "Qwen3-30B-A3B (TP2, 2x A6000)",
                "host_intercall_ms": 0.6,
                "actual_step_ms_range": [16.0, 23.0],
            },
        },
        "calibration": {
            "llama8b": {
                "model": "Llama-3.1-8B-Instruct",
                "arch": "Dense 8B (BF16)",
                "hw": "1x RTX A6000 48 GB (TP1)",
                "s_tok": 1.517e-4,
                "t_base_ms": 22.61,
                "t_seq_ms": 0.507,
                "t_kv": 1.70e-7,
                "max_model_len": 131072,
                "offload_gb": 50,
            },
            "qwen3-30b-a3b": {
                "model": "Qwen3-30B-A3B",
                "arch": "MoE 30B-A3B (BF16)",
                "hw": "2x RTX A6000 48 GB (TP2)",
                "s_tok": 8.33e-5,
                "t_base_ms": 7.90,
                "t_seq_ms": 0.93,
                "t_kv": 1.07e-7,
                "max_model_len": 65536,
                "offload_gb": 100,
            },
            "llama70b": {
                "model": "Llama-3.3-70B-Instruct",
                "arch": "Dense 70B (BF16)",
                "hw": "8x A800-SXM4-40 GB (TP8)",
                "s_tok": 1.25e-4,
                "t_base_ms": 23.5,
                "t_seq_ms": 0.0,
                "t_kv": 4.2e-8,
                "max_model_len": 65536,
                "offload_gb": 200,
            },
            "glm45air": {
                "model": "GLM-4.5-Air",
                "arch": "MoE 106B-A12B (BF16)",
                "hw": "8x A800-SXM4-40 GB (TP8)",
                "s_tok": 6.1454e-5,
                "t_base_ms": 9.11,
                "t_seq_ms": 0.715,
                "t_kv": 1.88e-8,
                "t_kv_note": "launcher default",
                "max_model_len": 65536,
                "offload_gb": 200,
            },
        },
    }

    # 1. Main 3x3 matrix (keep JCT arrays for CDF on llama70b_all6 & moe_suite)
    for key, model_key, wl, path in MAIN_CELLS:
        keep = set(MAIN_POLICIES) if key in ("llama70b_all6", "moe_suite", "llama8b_suite") else None
        cell = extract_cell(path, ALL_MAIN_REF, keep_jcts_arms=keep)
        cell["model_key"] = model_key
        cell["workload"] = wl
        metrics["main_matrix"][key] = cell

        # Also extract mixed ablation view from the same directory
        abl_arms_present = [a for a in ABL_ARMS if (path / f"{a}.jsonl").exists()]
        if len(abl_arms_present) >= 4:
            ac = extract_cell(path, abl_arms_present)
            ac["model_key"] = model_key
            ac["workload"] = wl
            metrics["mixed_ablations"][key] = ac

    # 2. GLM-4.5-Air large-N
    for key, wl, n_prog, rate, path in GLM_LARGEN_CELLS:
        cell = extract_cell(path, ["fcfs", "v8"])
        cell["workload"] = wl
        cell["n_programs"] = n_prog
        cell["rate"] = rate
        metrics["glm_largen"][key] = cell

    # 3. 5-point arrival sweeps
    for gname, pts in SWEEP_GROUPS.items():
        grp = []
        for rate, path in pts:
            if not path.exists():
                raise FileNotFoundError(f"Missing sweep dir: {path}")
            c = extract_cell(path, SWEEP_ARMS)
            c["rate"] = rate
            grp.append(c)
        metrics["sweeps"][gname] = grp

    # 4. Standalone 6-class ablations (12 valid configs x 8 arms)
    for key, model_key, wl, n_prog, rate, path in STANDALONE6_CELLS:
        c = extract_cell(path, ABL_ARMS)
        c["model_key"] = model_key
        c["workload"] = wl
        c["n_programs"] = n_prog
        c["rate"] = rate
        metrics["standalone6"][key] = c

    # Also record dropped 8b_swe_loop_n40 disclosure stats
    n40 = S6_DIR / "8b_swe_loop_n40_r004_s61"
    if n40.exists():
        metrics["dropped_disclosure"] = {
            "8b_swe_loop_n40": extract_cell(n40, ["fcfs", "v8"])
        }

    # Diagnostics: matched seed-0 check, 70B SWE pause-budget run, and first-call breakdown
    diagnostics: dict[str, Any] = {}
    s0_dir = EXTRA_DIR / "ab_diag" / "diag_wp_8b_all6"
    if s0_dir.exists():
        s0_res: dict[str, Any] = {}
        fcfs_s0_mean = None
        for arm, fn in [
            ("fcfs", "fcfs_seed0.jsonl"),
            ("thunderagent", "thunderagent_seed0.jsonl"),
            ("v8", "v8_seed0.jsonl"),
        ]:
            fp = s0_dir / fn
            if not fp.exists():
                continue
            rows = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
            jcts = [r["end_s"] - r["arrival_s"] for r in rows]
            mean_jct = float(sum(jcts) / len(jcts))
            if arm == "fcfs":
                fcfs_s0_mean = mean_jct
            s0_res[arm] = {
                "n": len(rows),
                "ok": sum(1 for r in rows if r.get("status") == "ok"),
                "mean_jct_s": round(mean_jct, 2),
                "delta_vs_fcfs_pct": round((mean_jct - fcfs_s0_mean) / fcfs_s0_mean * 100.0, 2) if fcfs_s0_mean else 0.0,
            }
        diagnostics["seed0_check_8b_all6"] = s0_res

    bud_fp = EXTRA_DIR / "ab_diag" / "diag_a800_llama70b_swebench_s61" / "v8_budget.jsonl"
    v8_swe_fp = V10_DIR / "v10_a800_llama70b_swebench_s61" / "v8.jsonl"
    if bud_fp.exists() and v8_swe_fp.exists():
        def _swe_stats(fp: Path) -> dict[str, Any]:
            rows = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
            jcts = [r["end_s"] - r["arrival_s"] for r in rows]
            total_out = sum(
                sum((n.get("output_tokens") or 0) for n in (r["nodes"].values() if isinstance(r["nodes"], dict) else r["nodes"]))
                for r in rows
            )
            return {
                "n": len(rows),
                "ok": sum(1 for r in rows if r.get("status") == "ok"),
                "mean_jct_s": round(float(sum(jcts) / len(jcts)), 2),
                "total_output_tokens": int(total_out),
            }
        bs = _swe_stats(bud_fp)
        vs = _swe_stats(v8_swe_fp)
        diagnostics["v8_budget_70b_swe"] = {
            "v8": vs,
            "v8_budget": bs,
            "jct_delta_pct": round((bs["mean_jct_s"] - vs["mean_jct_s"]) / vs["mean_jct_s"] * 100.0, 2),
            "output_delta_pct": round((bs["total_output_tokens"] - vs["total_output_tokens"]) / vs["total_output_tokens"] * 100.0, 2),
        }

    swe70_dir = V10_DIR / "v10_a800_llama70b_swebench_s61"
    if swe70_dir.exists():
        fc_bd: dict[str, Any] = {}
        for arm in ["fcfs", "thunderagent", "concur", "mars", "v8"]:
            fp = swe70_dir / f"{arm}.jsonl"
            if not fp.exists():
                continue
            rows = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
            cw, ew, tot = [], [], []
            for r in rows:
                ns = list(r["nodes"].values()) if isinstance(r["nodes"], dict) else r["nodes"]
                if not ns:
                    continue
                n0 = min(ns, key=lambda x: x.get("start_s", 0.0))
                c_w = float(n0.get("start_s", 0.0))
                e_w = float(n0.get("latency_s", 0.0))
                cw.append(c_w)
                ew.append(e_w)
                tot.append(c_w + e_w)
            fc_bd[arm] = {
                "n": len(tot),
                "client_wait_mean_s": round(sum(cw) / len(cw), 2),
                "client_wait_max_s": round(max(cw), 2),
                "engine_first_call_mean_s": round(sum(ew) / len(ew), 2),
                "engine_first_call_max_s": round(max(ew), 2),
                "total_first_call_mean_s": round(sum(tot) / len(tot), 2),
                "total_first_call_max_s": round(max(tot), 2),
            }
        diagnostics["llama70b_swe_first_call_breakdown"] = fc_bd
    metrics["diagnostics"] = diagnostics

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"WROTE {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")

    # Anchor assertions & concise verification printout
    m = metrics["main_matrix"]
    print("\n=== MAIN 3x3 ANCHOR CHECK ===")
    for k, _, _, _ in MAIN_CELLS:
        arms = m[k]["arms"]
        line = []
        for p in MAIN_POLICIES:
            a = arms[p]
            line.append(f"{p}={a['mean']:.1f}({a['delta_vs_fcfs_pct']:+.1f}%)")
        print(f"  {k:15s} | " + " | ".join(line))

    print("\n=== GLM-4.5-AIR 106B LARGE-N ===")
    for k, c in metrics["glm_largen"].items():
        f = c["arms"]["fcfs"]
        v = c["arms"]["v8"]
        print(f"  {k:16s} | fcfs={f['mean']:.1f}s | v8={v['mean']:.1f}s ({v['delta_vs_fcfs_pct']:+.1f}%) ok={v['ok']}/{v['total']}")

    print("\n=== STANDALONE6 OUTPUT-ADJUSTED alpha% (positive = Horizon faster) ===")
    for k, c in metrics["standalone6"].items():
        parts = []
        for arm in ["req_gate_ord_resid", "v8_ord", "v8_sprint2", "v8_point", "v8_nocensor", "v8_flatkm"]:
            adj = c["arms"][arm].get("adj_vs_v8", {})
            ap = adj.get("alpha_pct")
            st = "*" if adj.get("sig") else ""
            parts.append(f"{arm[:6]}={ap:+.1f}%{st}" if ap is not None else f"{arm[:6]}=NA")
        print(f"  {k:20s} | " + " | ".join(parts))

    print("\n=== W_P MICROSCOPE: Mean Longest Single-Call Latency (v8 -> req_gate) ===")
    for k in ["moe_tree_search", "moe_deep_research", "moe_dr_multiwave", "moe_pipeline", "8b_tree_search", "8b_deep_research", "8b_dr_multiwave", "8b_pipeline"]:
        a = metrics["standalone6"][k]["arms"]
        print(f"  {k:20s} | v8={a['v8']['longest_call_mean_s']:5.1f}s -> rg={a['req_gate_ord_resid']['longest_call_mean_s']:5.1f}s | ITL: {a['v8']['prom'].get('mean_itl_ms')} -> {a['req_gate_ord_resid']['prom'].get('mean_itl_ms')} ms")

    print("\n=== HBM / PCIe TELEMETRY (Main Matrix) ===")
    for k in ["llama70b_all6", "llama70b_suite", "moe_all6", "moe_suite", "llama8b_all6", "llama8b_suite"]:
        f = m[k]["arms"]["fcfs"]["prom"]
        v = m[k]["arms"]["v8"]["prom"]
        print(f"  {k:16s} | HBM hit: {f.get('hbm_hit_pct')}% -> {v.get('hbm_hit_pct')}% | PCIe load: {f.get('pcie_load_tb')} -> {v.get('pcie_load_tb')} TB | pre: {f.get('preemptions')} -> {v.get('preemptions')}")

    # Strict anchor assertions
    assert abs(m["llama70b_all6"]["arms"]["v8"]["mean"] - 558.6) < 0.2
    assert abs(m["moe_suite"]["arms"]["v8"]["mean"] - 416.5) < 0.2
    assert abs(m["llama8b_swe"]["arms"]["v8"]["mean"] - 1082.6) < 0.2
    assert abs(metrics["glm_largen"]["glm_suite_n240"]["arms"]["v8"]["mean"] - 572.6) < 0.2
    assert abs(metrics["standalone6"]["8b_swe_loop"]["arms"]["v8"]["mean"] - 1306.4) < 0.2
    print("\nALL ANCHOR ASSERTIONS PASSED!")


if __name__ == "__main__":
    main()
