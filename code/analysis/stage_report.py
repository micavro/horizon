"""Per-stage and residency breakdown of an ab_gate.sh run directory (complements ab_report.py).

For programs that succeeded in every arm:
  * JCT mean / p95 per class and overall, and relative delta vs the first arm given (baseline);
  * heavy-prefill calls (engine-observed uncached prompt tokens >= --heavy, default 8000; under GPU-cache misses
    this counts recompute too, so the split is by what the engine actually prefilled) split into
        early : not the program's last heavy call (deep_research branch notes, early ingest steps)
        final : the program's last heavy call (deep_research evidence synthesis, last ingest step)
    -> mean / p50 / p95 call latency, and the rank the client sent with it (pred_rank, if any);
  * prompt-token sources from vLLM metric deltas: computed on GPU, GPU prefix-cache hit, loaded from the CPU tier
    (OffloadingConnector), plus offload bytes per direction;
  * last AIOLOS_GATE_STATS line (steps, gated steps, distinct gated requests, paused seconds).
Usage: python stage_report.py <ab_dir> <baseline_arm> <arm> [<arm> ...] [--heavy 8000] [--json out.json]
"""
import argparse
import gzip
import json
import re
from pathlib import Path


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float('nan')


def mean(xs):
    return sum(xs) / len(xs) if xs else float('nan')


def load(d: Path, arm: str):
    f = d / f'{arm}.jsonl'
    with (open(f) if f.exists() else gzip.open(d / f'{arm}.jsonl.gz', 'rt')) as fh:
        return {p['program_id']: p for p in map(json.loads, fh)}


def prom_by_label(path: Path):
    out = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if not line.startswith('vllm:') or '_created' in line.split('{')[0]:
            continue
        k, v = line.rsplit(' ', 1)
        name = k.split('{')[0]
        lab = dict(re.findall(r'(\w+)="([^"]*)"', k))
        key = name + ''.join(f'|{lab[x]}' for x in ('source', 'transfer_type') if x in lab)
        out[key] = out.get(key, 0.0) + float(v)
    return out


def gate_stats(path: Path):
    last = None
    if path.exists():
        for line in path.read_text(errors='replace').splitlines():
            if 'AIOLOS_GATE_STATS' in line:
                last = line
    if last is None:
        return None
    try:
        return json.loads(last[last.index('{'):])
    except ValueError:
        return None


def uncached(n):
    """Engine-observed uncached prompt tokens (prompt - GPU prefix-cache hit). The recorded new_tokens field is
    prompt - prefix_of's prompt, which is 0 when an agent dropped documents from its context."""
    if n.get('prompt_tokens') is not None:
        return n['prompt_tokens'] - (n.get('cached_tokens') or 0)
    return n.get('new_tokens') or 0


def heavy_calls(p, thr):
    llm = [n for n in p['nodes'] if n['kind'] == 'llm' and n.get('status', 'ok') == 'ok' and n.get('end_s') is not None]
    heavy = sorted([n for n in llm if uncached(n) >= thr], key=lambda n: n['start_s'])
    return [(('final' if i == len(heavy) - 1 else 'early'), n) for i, n in enumerate(heavy)]


def summarize(d: Path, arm: str, progs: dict, common: set, thr: int):
    sel = [progs[i] for i in common]
    jct = {}
    for p in sel:
        jct.setdefault(p['workload'], []).append(p['end_s'] - p['arrival_s'])
        jct.setdefault('all', []).append(p['end_s'] - p['arrival_s'])
    stages = {}
    for p in sel:
        for st, n in heavy_calls(p, thr):
            key = f"{p['workload']}:{st}"
            s = stages.setdefault(key, {'lat': [], 'rank': [], 'new': []})
            s['lat'].append(n['end_s'] - n['start_s'])
            s['new'].append(uncached(n))
            if n.get('pred_rank') is not None:
                s['rank'].append(n['pred_rank'])
    before, after = prom_by_label(d / f'metrics-{arm}-before.prom'), prom_by_label(d / f'metrics-{arm}-after.prom')
    delta = {k: after[k] - before.get(k, 0.0) for k in after}
    src = {k.split('|')[1]: v for k, v in delta.items() if k.startswith('vllm:prompt_tokens_by_source_total|')}
    tot = sum(src.values()) or float('nan')
    return {
        'jct': {k: {'n': len(v), 'mean': round(mean(v), 2), 'p95': round(q(v, 0.95), 2)} for k, v in jct.items()},
        'heavy_stages': {k: {'n': len(v['lat']), 'mean_new': round(mean(v['new'])), 'lat_mean': round(mean(v['lat']), 2),
                             'lat_p50': round(q(v['lat'], 0.5), 2), 'lat_p95': round(q(v['lat'], 0.95), 2),
                             'rank_p50': round(q(v['rank'], 0.5), 3) if v['rank'] else None}
                         for k, v in sorted(stages.items())},
        'prompt_sources_M': {k: round(v / 1e6, 3) for k, v in src.items()},
        'prompt_source_share': {k: round(v / tot, 3) for k, v in src.items()},
        'offload_GB': {k.split('|')[1]: round(v / 1e9, 1) for k, v in delta.items()
                       if k.startswith('vllm:kv_offload_total_bytes_total|')},
        'gate': gate_stats(d / f'engine-{arm}.log'),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ab_dir')
    ap.add_argument('arms', nargs='+')
    ap.add_argument('--heavy', type=int, default=8000)
    ap.add_argument('--json', default='')
    a = ap.parse_args()
    d = Path(a.ab_dir)
    data = {arm: load(d, arm) for arm in a.arms}
    common = set.intersection(*({i for i, p in v.items() if p['status'] == 'ok'} for v in data.values()))
    print(f'{len(common)} programs succeeded in all arms ({", ".join(f"{k}:{len(v)}" for k, v in data.items())})')
    out = {arm: summarize(d, arm, data[arm], common, a.heavy) for arm in a.arms}
    base = out[a.arms[0]]
    for arm in a.arms:
        r = out[arm]
        print(f'\n== {arm}')
        for k, v in r['jct'].items():
            b = base['jct'][k]['mean']
            print(f"  JCT {k:14s} n={v['n']:4d} mean={v['mean']:8.2f} ({100 * (v['mean'] - b) / b:+6.1f}%)  p95={v['p95']:8.2f}"
                  f" ({100 * (v['p95'] - base['jct'][k]['p95']) / base['jct'][k]['p95']:+6.1f}%)")
        for k, v in r['heavy_stages'].items():
            b = base['heavy_stages'].get(k, {}).get('lat_mean', float('nan'))
            print(f"  heavy {k:26s} n={v['n']:4d} new~{v['mean_new']:6d} lat mean={v['lat_mean']:7.2f} "
                  f"({100 * (v['lat_mean'] - b) / b:+6.1f}%) p50={v['lat_p50']:6.2f} p95={v['lat_p95']:7.2f} rank50={v['rank_p50']}")
        print(f"  prompt tokens (M) {r['prompt_sources_M']}  share {r['prompt_source_share']}")
        print(f"  offload GB {r['offload_GB']}")
        if r['gate']:
            g = r['gate']
            print('  gate ' + ' '.join(f'{k}={g[k]}' for k in ('steps', 'gated_steps', 'gated_request_steps',
                                                               'distinct_gated', 'paused_s_total') if k in g))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
