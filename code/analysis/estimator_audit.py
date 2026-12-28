# -*- coding: utf-8 -*-
"""Module 4 Estimator Calibration & Error Audit (offline chronological replay over real GPU *.jsonl traces).

Replays real LLM calls from a recorded JSONL trace in wall-clock completion order through all four online
residual estimators:
  - km        : 4-level hierarchical backoff + right-censored Kaplan-Meier + Pareto(alpha=2) tail (Horizon)
  - nocensor  : 4-level backoff KM WITHOUT right-censoring (isolates survivorship bias)
  - flatkm    : single global right-censored KM bucket (isolates 4-level feature bucketing)
  - point     : 4-level backoff rolling median clamp max(1, Y_hat - a) (isolates heavy-tail overrun clamping)

At every sampled live decode age a in AGES (strictly a < actual output Y), measures:
  - MAE(|pred - true_rem|)
  - Signed bias (pred - true_rem; negative = systematic underestimation)
  - Severe overrun-clamp rate: pred <= 2 tokens while true_rem >= 50 tokens (causes runaway false-hold deadlock)
  - Heavy-tail (a >= 128) MAE & bias

Usage:
  python estimator_audit.py <trace.jsonl> [<trace2.jsonl> ...] [--out summary.json]
"""
from __future__ import annotations

import argparse
import heapq
import json
import sys
from pathlib import Path

HOOK_DIR = Path(__file__).resolve().parents[1] / "engine_hook"
sys.path.insert(0, str(HOOK_DIR))
import v8_core  # noqa: E402

AGES = (0, 16, 32, 64, 128, 256, 512, 1024)
MODES = [
    ("km", dict(estimator="km", flat=False)),
    ("nocensor", dict(estimator="nocensor", flat=False)),
    ("flatkm", dict(estimator="km", flat=True)),
    ("point", dict(estimator="point", flat=False)),
]


def load_calls(jsonl_path: Path) -> list[dict]:
    calls = []
    for ln in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        p = json.loads(ln)
        pid = str(p.get("program_id", ""))
        for n in p.get("nodes", []):
            if n.get("kind") != "llm" or n.get("status") != "ok":
                continue
            out_tok = int(n.get("output_tokens") or 0)
            s_t = n.get("start_s")
            e_t = n.get("end_s")
            if out_tok <= 0 or s_t is None or e_t is None or e_t <= s_t:
                continue
            x = n.get("xargs") or {}
            new_tok = int(x.get("aiolos_new_tokens") or n.get("new_tokens") or n.get("prompt_tokens") or 1)
            structured = bool(x.get("aiolos_structured", n.get("structured", False)))
            calls.append({
                "pid": pid,
                "start_s": float(s_t),
                "end_s": float(e_t),
                "out": out_tok,
                "new_tok": max(1, new_tok),
                "structured": structured,
            })
    calls.sort(key=lambda c: (c["start_s"], c["end_s"]))
    return calls


def replay_trace(calls: list[dict], warmup_frac: float = 0.1) -> dict:
    # Build chronological event queue: (time, kind, call_idx, extra)
    # kind: 0=start, 1=probe_age, 2=end
    events = []
    for idx, c in enumerate(calls):
        events.append((c["start_s"], 0, idx, 0))
        dur = c["end_s"] - c["start_s"]
        for a in AGES:
            if a < c["out"]:
                t_a = c["start_s"] + dur * (a / max(1, c["out"]))
                events.append((t_a, 1, idx, a))
        events.append((c["end_s"], 2, idx, c["out"]))
    events.sort(key=lambda x: (x[0], x[1]))

    warmup_n = max(20, int(len(calls) * warmup_frac))
    out = {}

    for name, kw in MODES:
        pools = v8_core.ResidualPools(n_min=5, window=4096, tail_alpha=2.0, **kw)
        last_out: dict[str, int] = {}
        call_keys: dict[int, list] = {}
        active: dict[int, tuple[float, float, int]] = {}  # idx -> (start_s, end_s, out)
        last_refit = -1e9
        completed = 0

        err_all = []
        bias_all = []
        err_tail = []
        bias_tail = []
        severe_clamp = 0
        tail_n = 0
        by_age = {a: {"mae": [], "bias": [], "clamp": 0, "n": 0} for a in AGES}

        for t, kind, idx, extra in events:
            c = calls[idx]
            if kind == 0:
                call_keys[idx] = v8_core.out_keys(c["structured"], c["new_tok"], last_out.get(c["pid"]))
                active[idx] = (c["start_s"], c["end_s"], c["out"])
            elif kind == 2:
                active.pop(idx, None)
                k = call_keys.pop(idx, None)
                if k is not None:
                    pools.observe(k, c["out"])
                    last_out[c["pid"]] = c["out"]
                    completed += 1
            else:
                if completed < warmup_n:
                    continue
                if t - last_refit >= 1.0:
                    inflight = []
                    for aidx, (st, et, y) in active.items():
                        if et > st and t > st:
                            est_age = int(min(y - 1, max(0, (t - st) / (et - st) * y)))
                            if est_age > 0 and aidx in call_keys:
                                inflight.append((call_keys[aidx], est_age))
                    pools.set_inflight(inflight)
                    pools.fit()
                    last_refit = t
                a = extra
                true_rem = c["out"] - a
                pred = pools.mean_residual(call_keys[idx], a)
                diff = pred - true_rem
                err_all.append(abs(diff))
                bias_all.append(diff)
                by_age[a]["mae"].append(abs(diff))
                by_age[a]["bias"].append(diff)
                by_age[a]["n"] += 1
                if pred <= 2.0 and true_rem >= 50:
                    severe_clamp += 1
                    by_age[a]["clamp"] += 1
                if a >= 128:
                    err_tail.append(abs(diff))
                    bias_tail.append(diff)
                    tail_n += 1

        n_tot = max(1, len(err_all))
        out[name] = {
            "probes": len(err_all),
            "mae": round(sum(err_all) / n_tot, 1),
            "bias": round(sum(bias_all) / n_tot, 1),
            "tail128_mae": round(sum(err_tail) / max(1, len(err_tail)), 1),
            "tail128_bias": round(sum(bias_tail) / max(1, len(bias_tail)), 1),
            "severe_clamp_pct": round(100.0 * severe_clamp / n_tot, 2),
            "by_age": {
                str(a): {
                    "n": v["n"],
                    "mae": round(sum(v["mae"]) / max(1, v["n"]), 1),
                    "bias": round(sum(v["bias"]) / max(1, v["n"]), 1),
                    "clamp_pct": round(100.0 * v["clamp"] / max(1, v["n"]), 2),
                }
                for a, v in by_age.items() if v["n"] > 0
            },
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    results = {}
    for tp in args.traces:
        p = Path(tp)
        calls = load_calls(p)
        res = replay_trace(calls)
        results[p.parent.name + "/" + p.name] = {"calls": len(calls), "estimators": res}
        print(f"\n=== {p.parent.name}/{p.name} ({len(calls)} LLM calls) ===")
        print(f"{'Estimator':10s} | {'MAE':>7s} | {'Bias':>8s} | {'Tail(a>=128) MAE':>16s} | {'Tail Bias':>10s} | {'Clamp<=2 (rem>=50)':>18s}")
        print("-" * 82)
        for name, _ in MODES:
            r = res[name]
            print(f"{name:10s} | {r['mae']:7.1f} | {r['bias']:+8.1f} | {r['tail128_mae']:16.1f} | {r['tail128_bias']:+10.1f} | {r['severe_clamp_pct']:17.2f}%")

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
