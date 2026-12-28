"""Per-trial forensics for online-session result folders (run on the GPU host, read-only).

For each finished trial: mean/p95 JCT, external wait share, GPU busy time (union of in-service intervals per
replica), computed vs cached prompt tokens, prompt tokens by source from vLLM Prometheus deltas (local compute,
local GPU prefix-cache hit, external = CPU-tier load), offload counters, preemptions and mean ITL.
Usage: python trial_forensics.py <results_dir> [<results_dir> ...]
"""
import json, re, sys
from collections import defaultdict
from pathlib import Path


def prom(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith('vllm:'):
            k, v = line.rsplit(' ', 1)
            out[k] = float(v)
    return out


def delta(folder):
    agg = defaultdict(float)
    for e in range(4):
        a, b = folder / f'engine-{e}-before.prom', folder / f'engine-{e}-after.prom'
        if not (a.exists() and b.exists()):
            continue
        pa, pb = prom(a), prom(b)
        for k, v in pb.items():
            name = k.split('{')[0]
            lab = k[len(name):]
            if name.endswith(('_total', '_sum', '_count')) and not name.endswith('_created'):
                key = name + (('{' + ','.join(re.findall(r'source="[^"]+"', lab)) + '}') if 'source=' in lab else '')
                agg[key] += v - pa.get(k, 0.0)
    return agg


def union(iv):
    iv.sort(); tot = 0.0; cs = ce = None
    for s, e in iv:
        if cs is None: cs, ce = s, e
        elif s <= ce: ce = max(ce, e)
        else: tot += ce - cs; cs, ce = s, e
    return tot + (ce - cs if cs is not None else 0.0)


for root in sys.argv[1:]:
    for folder in sorted(Path(root).iterdir()):
        rj = folder / 'result.json'
        if not rj.exists():
            continue
        r = json.loads(rj.read_text())
        if not r.get('valid'):
            print(folder.name, 'INVALID'); continue
        calls = r['call_records']
        per = defaultdict(list)
        for c in calls:
            per[c['replica']].append((c['dispatch'], c['finish']))
        busy = sum(union(v) for v in per.values())
        ctx = sum(c['ctx'] for c in calls); cached = sum(c.get('cached_tokens') or 0 for c in calls)
        jsum = sum(j['jct'] for j in r['job_records'])
        wait = sum(c['dispatch'] - c['ready'] for c in calls)
        d = delta(folder)
        src = {k.split('source="')[1].rstrip('"}'): v for k, v in d.items() if k.startswith('vllm:prompt_tokens_by_source_total')}
        off = {k: v for k, v in d.items() if 'offload' in k or 'external' in k or 'kv_transfer' in k}
        itl = d.get('vllm:inter_token_latency_seconds_sum', 0) / max(1, d.get('vllm:inter_token_latency_seconds_count', 1))
        print(json.dumps({'trial': folder.name, 'mean_jct': round(r['mean_jct'], 1), 'p95': round(r['p95_jct'], 1),
                          'wall': round(r['wall_seconds']), 'busy_gpu_s': round(busy), 'ext_wait_share': round(wait / jsum, 3),
                          'prompt_M': round(ctx / 1e6, 2), 'computed_M': round((ctx - cached) / 1e6, 2),
                          'cached_share': round(cached / ctx, 3),
                          'by_source_M': {k: round(v / 1e6, 2) for k, v in src.items()},
                          'offload_counters': {k.replace('vllm:', ''): round(v, 1) for k, v in off.items()},
                          'preempt': d.get('vllm:num_preemptions_total', 0), 'itl_ms': round(1000 * itl, 1)}))
