"""Multi-replica run report (cluster/ab_multi_a800.sh).

  python mr_report.py merge --out metrics-<arm>-after.prom metrics-<arm>-r0-after.prom ... metrics-<arm>-rN-after.prom
      Sum per-replica Prometheus text into one file that the single-replica tools (full_report.py, stage_report.py,
      v8_telemetry.py) read unchanged: counters, histograms and summaries are summed; gauges are summed except
      fractions (names containing 'perc' / 'usage' -> mean), info series and *_created timestamps (-> max).
  python mr_report.py report <session_dir> <arm> [--baseline <arm>]
      JSON: per-replica load share and imbalance (computed prompt tokens, generation tokens, preemptions), cluster
      prefix-hit ratio, computed (recomputed) prompt tokens, router audit (migrations, spills, ping-pong, hit-prediction
      MAE, overhead) and program JCT summary (+ paired mean ratio vs --baseline if given).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

SAMPLE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+(\S+)(?:\s+\d+)?$')


def parse_prom(text: str):
    """-> (ordered list of (name, labels, value), {family: type}, header lines per family)."""
    samples, types, headers = [], {}, {}
    for line in text.splitlines():
        if line.startswith('#'):
            parts = line.split(None, 3)
            if len(parts) >= 3 and parts[1] in ('HELP', 'TYPE'):
                headers.setdefault(parts[2], []).append(line)
                if parts[1] == 'TYPE' and len(parts) == 4:
                    types[parts[2]] = parts[3].strip()
            continue
        m = SAMPLE.match(line.strip())
        if not m:
            continue
        try:
            v = float(m.group(3))
        except ValueError:
            continue
        samples.append((m.group(1), m.group(2) or '', v))
    return samples, types, headers


def _family(name: str, types: dict) -> str:
    if name in types:
        return name
    for suf in ('_bucket', '_sum', '_count', '_total', '_created'):
        if name.endswith(suf) and name[: -len(suf)] in types:
            return name[: -len(suf)]
    return name


def combine_mode(name: str, types: dict) -> str:
    fam = _family(name, types)
    t = types.get(fam, 'untyped')
    if name.endswith('_created') or name.endswith('_info') or fam.endswith('_info'):
        return 'max'
    if t == 'gauge' and ('perc' in name or 'usage' in name):
        return 'mean'
    return 'sum'


def merge_prom(texts: list[str]) -> str:
    order, vals, types, headers = [], {}, {}, {}
    for text in texts:
        samples, t, h = parse_prom(text)
        for k, v in t.items():
            types.setdefault(k, v)
        for k, v in h.items():
            headers.setdefault(k, v)
        for name, labels, v in samples:
            key = (name, labels)
            if key not in vals:
                order.append(key)
                vals[key] = []
            vals[key].append(v)
    out, emitted = [], set()
    for name, labels in order:
        fam = _family(name, types)
        if fam not in emitted:
            out.extend(headers.get(fam, []))
            emitted.add(fam)
        vs = vals[(name, labels)]
        mode = combine_mode(name, types)
        v = max(vs) if mode == 'max' else (sum(vs) / len(vs) if mode == 'mean' else sum(vs))
        out.append(f'{name}{labels} {v!r}')
    return '\n'.join(out) + '\n'


def prom_values(path: Path) -> dict:
    """name{labels} -> value, plus name -> sum over label sets."""
    samples, _, _ = parse_prom(path.read_text(encoding='utf-8'))
    d: dict = {}
    for name, labels, v in samples:
        d[name + labels] = v
        d[name] = d.get(name, 0.0) + v
    return d


def delta(after: dict, before: dict, name: str) -> float:
    return after.get(name, 0.0) - before.get(name, 0.0)


def load_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open(encoding='utf-8') if l.strip()]


def program_jct(rows: list) -> dict:
    out = {}
    for r in rows:
        if r.get('status') != 'ok':
            continue
        if r.get('end_s') is not None:        # dag_record.py: times are seconds since the program's arrival
            out[r['program_id']] = float(r['end_s']) - float(r.get('arrival_s') or 0.0)
    return out


def jct_summary(j: dict) -> dict:
    if not j:
        return {'n': 0}
    xs = sorted(j.values())

    def q(p):
        return xs[min(len(xs) - 1, int(math.ceil(p * len(xs))) - 1)]
    return {'n': len(xs), 'mean': round(statistics.fmean(xs), 2), 'p50': round(q(0.5), 2), 'p95': round(q(0.95), 2),
            'p99': round(q(0.99), 2)}


def call_tokens(rows: list) -> dict:
    prompt = cached = calls = 0
    for r in rows:
        for n in r.get('nodes', []):
            if n.get('kind') == 'llm' and n.get('prompt_tokens'):
                calls += 1
                prompt += int(n.get('prompt_tokens') or 0)
                cached += int(n.get('cached_tokens') or 0)
    return {'calls': calls, 'prompt_tokens': prompt, 'cached_tokens': cached, 'computed_tokens': prompt - cached,
            'hit_ratio': round(cached / prompt, 4) if prompt else None}


def imbalance(xs: list) -> float | None:
    m = statistics.fmean(xs) if xs else 0.0
    return round(max(xs) / m, 4) if m > 0 else None


def router_audit(stats: dict, decisions: list) -> dict:
    kinds: dict = {}
    for d in decisions:
        kinds[d.get('kind') or ''] = kinds.get(d.get('kind') or '', 0) + 1
    err = [abs((d.get('hhat') or [0])[d['r']] - (d.get('cached') or 0)) for d in decisions
           if d.get('status') == 200 and d.get('r') is not None and d.get('prompt_tokens')]
    keys = ('calls', 'completed', 'errors', 'cancelled', 'cold', 'stay', 'migrations', 'spills', 'colocated_branches',
            'pingpong', 'new_tokens_dropped', 'per_replica', 'hit_mae_tokens', 'hit_mae_ratio', 'overhead_ms_p50',
            'overhead_ms_p99', 'tokens_per_char')
    out = {k: stats.get(k) for k in keys if k in stats}
    out['decision_kinds'] = kinds
    out['hit_mae_tokens_from_log'] = round(statistics.fmean(err), 2) if err else None
    calls = max(1, stats.get('calls') or 0)
    out['migration_rate'] = round((stats.get('migrations') or 0) / calls, 4)
    out['pingpong_per_migration'] = round((stats.get('pingpong') or 0) / max(1, stats.get('migrations') or 0), 4)
    out['policy'] = stats.get('policy')
    return out


def _source_deltas(after_path: Path, before_path: Path | None) -> dict[str, float]:
    """Extract vllm:prompt_tokens_by_source_total deltas matching full_report.py."""
    def by_src(path: Path) -> dict[str, float]:
        out: dict[str, float] = {}
        for name, labels, v in parse_prom(path.read_text(encoding='utf-8'))[0]:
            if name != 'vllm:prompt_tokens_by_source_total':
                continue
            m = re.search(r'source="([^"]+)"', labels)
            if m:
                out[m.group(1)] = out.get(m.group(1), 0.0) + v
        return out
    a = by_src(after_path)
    b = by_src(before_path) if (before_path and before_path.exists()) else {}
    return {s: a.get(s, 0.0) - b.get(s, 0.0) for s in ('local_compute', 'local_cache_hit', 'external_kv_transfer')}


def report(session: Path, arm: str, baseline: str | None = None) -> dict:
    reps = []
    i = 0
    while (session / f'metrics-{arm}-r{i}-after.prom').exists():
        apath = session / f'metrics-{arm}-r{i}-after.prom'
        bpath = session / f'metrics-{arm}-r{i}-before.prom'
        a = prom_values(apath)
        b = prom_values(bpath) if bpath.exists() else {}
        pt = delta(a, b, 'vllm:prompt_tokens_total')
        hits = delta(a, b, 'vllm:prefix_cache_hits_total')
        src = _source_deltas(apath, bpath if bpath.exists() else None)
        src_tot = src['local_compute'] + src['local_cache_hit'] + src['external_kv_transfer']
        computed = src['local_compute'] if src_tot > 0 else max(0.0, pt - hits)
        reps.append({'replica': i, 'prompt_tokens': pt, 'prefix_hits': hits,
                     'local_compute': src['local_compute'], 'gpu_hit': src['local_cache_hit'],
                     'cpu_hit': src['external_kv_transfer'], 'computed': computed,
                     'generation_tokens': delta(a, b, 'vllm:generation_tokens_total'),
                     'preemptions': delta(a, b, 'vllm:num_preemptions_total'),
                     'queries': delta(a, b, 'vllm:prefix_cache_queries_total')})
        i += 1
    rows = load_jsonl(session / f'{arm}.jsonl')
    j = program_jct(rows)
    stats_path = session / f'router-stats-{arm}.json'
    stats = json.loads(stats_path.read_text(encoding='utf-8')) if stats_path.exists() else {}
    tot = {k: sum(r[k] for r in reps) for k in ('prompt_tokens', 'prefix_hits', 'local_compute', 'gpu_hit', 'cpu_hit',
                                                  'computed', 'generation_tokens', 'preemptions', 'queries')} if reps else {}
    src_sum = tot.get('local_compute', 0.0) + tot.get('gpu_hit', 0.0) + tot.get('cpu_hit', 0.0)
    eff_hit = round((tot['gpu_hit'] + tot['cpu_hit']) / src_sum, 4) if src_sum > 0 else (
        round(tot['prefix_hits'] / tot['queries'], 4) if tot.get('queries') else None)
    out = {
        'arm': arm, 'replicas': reps,
        'cluster': {**tot, 'hit_ratio': eff_hit,
                    'prefix_query_hit_ratio': round(tot['prefix_hits'] / tot['queries'], 4) if tot.get('queries') else None},
        'load_balance': {'computed_share': [round(r['computed'] / tot['computed'], 4) if tot.get('computed') else None
                                            for r in reps],
                         'computed_max_over_mean': imbalance([r['computed'] for r in reps]),
                         'generation_max_over_mean': imbalance([r['generation_tokens'] for r in reps])},
        'client_tokens': call_tokens(rows),
        'jct': jct_summary(j),
        'router': router_audit(stats, load_jsonl(session / f'router-{arm}.jsonl')),
    }
    if baseline:
        jb = program_jct(load_jsonl(session / f'{baseline}.jsonl'))
        common = sorted(set(j) & set(jb))
        if common:
            ratio = statistics.fmean(j[p] for p in common) / statistics.fmean(jb[p] for p in common)
            out['vs_baseline'] = {'baseline': baseline, 'paired_programs': len(common),
                                  'mean_jct_change_pct': round(100 * (ratio - 1), 2)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('merge')
    m.add_argument('--out', required=True)
    m.add_argument('files', nargs='+')
    r = sub.add_parser('report')
    r.add_argument('session')
    r.add_argument('arm')
    r.add_argument('--baseline')
    a = ap.parse_args(argv)
    if a.cmd == 'merge':
        text = merge_prom([Path(f).read_text(encoding='utf-8') for f in a.files])
        tmp = Path(a.out + '.tmp')
        tmp.write_text(text, encoding='utf-8')
        tmp.replace(a.out)
        return 0
    json.dump(report(Path(a.session), a.arm, a.baseline), sys.stdout, indent=1)
    print()
    return 0


if __name__ == '__main__':
    sys.exit(main())
