"""One-table report for an ab_gate run directory: program JCT (mean / P50 / P95 / P99, per workload), engine TTFT and
TPOT (inter-token latency) from vLLM's Prometheus histograms (mean and P95 by bucket interpolation, before/after
deltas), prefix-cache hit tokens (GPU-local + CPU tier), computed prompt tokens, makespan, and a paired bootstrap 95% CI
of each arm's mean-JCT change vs the baseline arm. Programs are those that succeeded in every arm.
Usage: python full_report.py <dir> <baseline_arm> <arm> ... [--json out.json] [--md]
"""
import argparse
import gzip
import json
import random
import re
from pathlib import Path


def load(d, arm):
    f = d / f'{arm}.jsonl'
    with (open(f) if f.exists() else gzip.open(d / f'{arm}.jsonl.gz', 'rt')) as fh:
        return {p['program_id']: p for p in map(json.loads, fh)}


def prom(path):
    out = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if not line.startswith('vllm:') or '_created' in line.split('{')[0]:
            continue
        k, v = line.rsplit(' ', 1)
        name = k.split('{')[0]
        lab = dict(re.findall(r'(\w+)="([^"]*)"', k))
        key = (name, lab.get('le'), lab.get('source'))
        out[key] = out.get(key, 0.0) + float(v)
    return out


def hist(before, after, name):
    """Delta histogram -> (mean, p95) with linear interpolation inside the bucket."""
    s = after.get((f'{name}_sum', None, None), 0) - before.get((f'{name}_sum', None, None), 0)
    n = after.get((f'{name}_count', None, None), 0) - before.get((f'{name}_count', None, None), 0)
    buckets = sorted(((float('inf') if le == '+Inf' else float(le)),
                      after.get((f'{name}_bucket', le, None), 0) - before.get((f'{name}_bucket', le, None), 0))
                     for (nm, le, _) in after if nm == f'{name}_bucket')
    p95, prev_le, prev_c = float('nan'), 0.0, 0.0
    for le, c in buckets:
        if n and c >= 0.95 * n:
            p95 = prev_le if le == float('inf') else prev_le + (le - prev_le) * (0.95 * n - prev_c) / max(c - prev_c, 1e-9)
            break
        prev_le, prev_c = le, c
    return (s / n if n else float('nan')), p95


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir')
    ap.add_argument('arms', nargs='+')
    ap.add_argument('--json', default='')
    ap.add_argument('--boot', type=int, default=2000)
    a = ap.parse_args()
    d = Path(a.dir)
    data = {arm: load(d, arm) for arm in a.arms}
    common = sorted(set.intersection(*({k for k, p in v.items() if p['status'] == 'ok'} for v in data.values())))
    classes = sorted({data[a.arms[0]][k]['workload'] for k in common})
    base = a.arms[0]
    rng = random.Random(0)
    rows = {}
    for arm in a.arms:
        P = data[arm]
        jct = {k: P[k]['end_s'] - P[k]['arrival_s'] for k in common}
        before, after = prom(d / f'metrics-{arm}-before.prom'), prom(d / f'metrics-{arm}-after.prom')
        ttft = hist(before, after, 'vllm:time_to_first_token_seconds')
        itl = hist(before, after, 'vllm:inter_token_latency_seconds')
        src = {s: after.get(('vllm:prompt_tokens_by_source_total', None, s), 0) -
               before.get(('vllm:prompt_tokens_by_source_total', None, s), 0)
               for s in ('local_compute', 'local_cache_hit', 'external_kv_transfer')}
        arr = [P[k].get('arrival_abs_s', 0.0) for k in P]
        ends = [P[k].get('arrival_abs_s', 0.0) + P[k]['end_s'] for k in P]
        r = {'n': len(common), 'mean': sum(jct.values()) / len(jct), 'p50': q(jct.values(), .5),
             'p95': q(jct.values(), .95), 'p99': q(jct.values(), .99),
             'by_class': {c: sum(jct[k] for k in common if P[k]['workload'] == c) /
                          max(1, sum(1 for k in common if P[k]['workload'] == c)) for c in classes},
             'ttft_mean_s': ttft[0], 'ttft_p95_s': ttft[1], 'tpot_mean_ms': 1000 * itl[0], 'tpot_p95_ms': 1000 * itl[1],
             'cache_hit_tokens_M': (src['local_cache_hit'] + src['external_kv_transfer']) / 1e6,
             'gpu_hit_M': src['local_cache_hit'] / 1e6, 'cpu_hit_M': src['external_kv_transfer'] / 1e6,
             'computed_M': src['local_compute'] / 1e6, 'makespan_s': max(ends) - min(arr)}
        if arm != base:
            b = {k: data[base][k]['end_s'] - data[base][k]['arrival_s'] for k in common}
            boots = []
            for _ in range(a.boot):
                s = [rng.choice(common) for _ in common]
                boots.append(sum(jct[k] for k in s) / sum(b[k] for k in s) - 1)
            boots.sort()
            r['ci_mean'] = (boots[int(.025 * a.boot)], boots[int(.975 * a.boot) - 1])
        rows[arm] = r
    B = rows[base]
    pct = lambda x, y: f'{100 * (x / y - 1):+.1f}%' if y else 'n/a'
    print(f'{d.name}: {len(common)} programs succeeded in all {len(a.arms)} arms; baseline {base}')
    hdr = ['arm', 'mean JCT', '95% CI', 'P50', 'P95', 'P99'] + [f'{c}' for c in classes] + \
          ['TTFT mean', 'TTFT P95', 'TPOT mean', 'TPOT P95', 'cache-hit tok', 'computed tok', 'makespan']
    print('| ' + ' | '.join(hdr) + ' |')
    print('|' + '---|' * len(hdr))
    for arm, r in rows.items():
        if arm == base:
            cells = [arm, f"{r['mean']:.1f} s", '', f"{r['p50']:.0f} s", f"{r['p95']:.0f} s", f"{r['p99']:.0f} s"] + \
                    [f"{r['by_class'][c]:.1f} s" for c in classes] + \
                    [f"{r['ttft_mean_s']:.2f} s", f"{r['ttft_p95_s']:.2f} s", f"{r['tpot_mean_ms']:.1f} ms",
                     f"{r['tpot_p95_ms']:.0f} ms", f"{r['cache_hit_tokens_M']:.2f} M", f"{r['computed_M']:.2f} M",
                     f"{r['makespan_s']:.0f} s"]
        else:
            lo, hi = r['ci_mean']
            cells = [arm, pct(r['mean'], B['mean']), f'[{100 * lo:+.1f}, {100 * hi:+.1f}]', pct(r['p50'], B['p50']),
                     pct(r['p95'], B['p95']), pct(r['p99'], B['p99'])] + \
                    [pct(r['by_class'][c], B['by_class'][c]) for c in classes] + \
                    [pct(r['ttft_mean_s'], B['ttft_mean_s']), pct(r['ttft_p95_s'], B['ttft_p95_s']),
                     pct(r['tpot_mean_ms'], B['tpot_mean_ms']), pct(r['tpot_p95_ms'], B['tpot_p95_ms']),
                     pct(r['cache_hit_tokens_M'], B['cache_hit_tokens_M']), pct(r['computed_M'], B['computed_M']),
                     pct(r['makespan_s'], B['makespan_s'])]
        print('| ' + ' | '.join(cells) + ' |')
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
