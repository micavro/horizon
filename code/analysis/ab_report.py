"""Summarize an ab_gate.sh run directory: per arm and per program class, JCT (mean / p95), per-program GPU-side time
(sum of LLM call latencies; tool waits are identical across arms by construction), per-call latency (= tool-launch
latency of the step), gate activation counters (last AIOLOS_GATE_STATS line in the engine log) and vLLM metric
deltas (mean ITL, TTFT, prompt / generation tokens).
Usage: python ab_report.py <ab_dir> [--json out.json]
"""
import argparse
import json
import re
from pathlib import Path


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float('nan')


def mean(xs):
    return sum(xs) / len(xs) if xs else float('nan')


def prom(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith('vllm:') and not line.split('{')[0].endswith('_created'):
            k, v = line.rsplit(' ', 1)
            name = k.split('{')[0]
            out[name] = out.get(name, 0.0) + float(v)
    return out


def arm_summary(d: Path, arm: str, common: set | None = None) -> dict:
    progs = [json.loads(l) for l in open(d / f'{arm}.jsonl') if l.strip()]
    res = {'programs': len(progs), 'failed': sum(p['status'] != 'ok' for p in progs)}
    if common is not None:
        progs = [p for p in progs if p['program_id'] in common]     # same programs in every arm
    for cls in ('all', 'tool_caller', 'ingest', 'deep_research', 'tree_search'):
        sel = [p for p in progs if p['status'] == 'ok' and (cls == 'all' or p['workload'] == cls)]
        if not sel:
            continue
        jct = [p['end_s'] for p in sel]
        gpu = [sum(n.get('latency_s', 0.0) for n in p['nodes'] if n['kind'] == 'llm') for p in sel]
        calls = [n['latency_s'] for p in sel for n in p['nodes'] if n['kind'] == 'llm' and 'latency_s' in n]
        res[cls] = {'n': len(sel), 'jct_mean': mean(jct), 'jct_p95': q(jct, .95), 'gpu_side_mean': mean(gpu),
                    'gpu_side_p95': q(gpu, .95), 'call_lat_mean': mean(calls), 'call_lat_p90': q(calls, .9)}
    log = (d / f'engine-{arm}.log')
    stats = [l for l in log.read_text(errors='replace').splitlines() if 'AIOLOS_GATE_STATS' in l] if log.exists() else []
    res['gate_stats'] = json.loads(stats[-1].split('AIOLOS_GATE_STATS ', 1)[1]) if stats else None
    a, b = d / f'metrics-{arm}-before.prom', d / f'metrics-{arm}-after.prom'
    if a.exists() and b.exists():
        pa, pb = prom(a), prom(b)
        dd = lambda k: pb.get(k, 0) - pa.get(k, 0)
        res['itl_ms'] = 1000 * dd('vllm:inter_token_latency_seconds_sum') / max(1, dd('vllm:inter_token_latency_seconds_count'))
        res['ttft_s'] = dd('vllm:time_to_first_token_seconds_sum') / max(1, dd('vllm:time_to_first_token_seconds_count'))
        res['prompt_tokens'] = dd('vllm:prompt_tokens_total')
        res['generation_tokens'] = dd('vllm:generation_tokens_total')
        res['preemptions'] = dd('vllm:num_preemptions_total')
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('ab_dir')
    ap.add_argument('--json', default='')
    a = ap.parse_args()
    d = Path(a.ab_dir)
    arms = [p.stem for p in sorted(d.glob('*.jsonl'))]
    ok = [{json.loads(l)['program_id'] for l in open(d / f'{a_}.jsonl') if l.strip() and json.loads(l)['status'] == 'ok'}
          for a_ in arms]
    common = set.intersection(*ok) if ok else set()
    print(f'comparing {len(common)} programs that succeeded in all {len(arms)} arms')
    out = {arm: arm_summary(d, arm, common) for arm in arms}
    base = out.get('fcfs')
    for arm, r in out.items():
        print(f'== {arm}: programs={r["programs"]} failed={r["failed"]} itl={r.get("itl_ms", 0):.1f}ms '
              f'ttft={r.get("ttft_s", 0):.2f}s preempt={r.get("preemptions", 0):.0f} gate={r["gate_stats"]}')
        for cls in ('all', 'tool_caller', 'ingest', 'deep_research', 'tree_search'):
            if cls in r:
                c = r[cls]
                rel = ''
                if base and cls in base and arm != 'fcfs':
                    b = base[cls]
                    rel = (f' | vs fcfs: jct {1 - c["jct_mean"] / b["jct_mean"]:+.1%} p95 {1 - c["jct_p95"] / b["jct_p95"]:+.1%}'
                           f' gpu-side {1 - c["gpu_side_mean"] / b["gpu_side_mean"]:+.1%} call {1 - c["call_lat_mean"] / b["call_lat_mean"]:+.1%}')
                print(f'   {cls:13s} n={c["n"]:3d} jct {c["jct_mean"]:7.1f}s p95 {c["jct_p95"]:7.1f}s  gpu-side {c["gpu_side_mean"]:6.2f}s '
                      f'p95 {c["gpu_side_p95"]:6.2f}s  call {c["call_lat_mean"]:.2f}s p90 {c["call_lat_p90"]:.2f}s{rel}')
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1)
