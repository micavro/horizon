"""Characterize live-recorded branching DAG JSONL files (workloads/dag_record.py schema).

Per file: programs / ok / failed / invalid, fork widths, AND-joins, OR-collapses with cancelled (pruned) LLM calls,
uncacheable new-token and decode-length distributions, prompt length vs the context limit, output truncation
(output == max_tokens), tool observation sizes and injected latencies, per-call service latency, error messages.
Usage: python characterize_recordings.py <file.jsonl> [...] [--ctx-limit 40960] [--json out.json]
"""
import argparse
import json
from collections import Counter


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


def dist(xs):
    return {'n': len(xs), 'p50': q(xs, .5), 'p90': q(xs, .9), 'p99': q(xs, .99), 'max': max(xs) if xs else None}


def characterize(path, ctx_limit):
    progs = [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]
    st = Counter(p['status'] for p in progs)
    invalid = sum(any(e['type'] == 'invalid' for e in p['events']) for p in progs)
    errors = Counter(e['detail'].get('message', '')[:120] for p in progs for e in p['events'] if e['type'] == 'error')
    llm = [n for p in progs for n in p['nodes'] if n['kind'] == 'llm']
    ok = [n for n in llm if n['status'] == 'ok' and 'prompt_tokens' in n]
    cancelled = [n for n in llm if n['status'] in ('pruned', 'cancelled')]
    tools = [n for p in progs for n in p['nodes'] if n['kind'] in ('tool', 'verify') and n.get('tool') not in ('root', 'finish')]
    forks = [len(e['nodes']) for p in progs for e in p['events'] if e['type'] == 'fork']
    joins = sum(e['type'] == 'join' for p in progs for e in p['events'])
    collapses = [e for p in progs for e in p['events'] if e['type'] == 'collapse']
    retries = sum(e['type'] == 'retry' for p in progs for e in p['events'])
    trunc = [n for n in ok if n.get('max_tokens') and n.get('output_tokens', 0) >= n['max_tokens']]
    big = [n for n in ok if n['prompt_tokens'] + n.get('max_tokens', 0) > 0.9 * ctx_limit]
    lat = [n['latency_s'] for n in ok if 'latency_s' in n]
    jct = [p['end_s'] for p in progs if p['status'] == 'ok']
    per_prog_calls = [sum(1 for n in p['nodes'] if n['kind'] == 'llm') for p in progs]
    return {
        'file': path.split('/')[-1], 'programs': len(progs), 'status': dict(st), 'invalid_dags': invalid,
        'errors': dict(errors.most_common(5)),
        'llm_calls': len(llm), 'llm_calls_per_program': dist(per_prog_calls), 'fork_width': dist(forks),
        'forks': len(forks), 'and_joins': joins, 'or_collapses': len(collapses), 'reflect_retries': retries,
        'cancelled_llm_calls': len(cancelled),
        'cancelled_llm_calls_started': sum(1 for n in cancelled if n.get('start_s') is not None),
        'new_tokens': dist([n.get('new_tokens', 0) for n in ok]),
        'prompt_tokens': dist([n['prompt_tokens'] for n in ok]),
        'output_tokens': dist([n.get('output_tokens', 0) for n in ok]),
        'cached_share': round(sum(n.get('cached_tokens', 0) for n in ok) / max(1, sum(n['prompt_tokens'] for n in ok)), 3),
        'truncated_outputs': len(trunc), 'truncated_by_max_tokens': dict(Counter(n['max_tokens'] for n in trunc)),
        'near_ctx_limit_calls': len(big),
        'tool_obs_words': {t: dist([n.get('obs_words', 0) for n in tools if n.get('tool') == t])
                           for t in sorted({n.get('tool') for n in tools})},
        'tool_injected_s': dist([n.get('injected_s', 0.0) for n in tools]),
        'llm_call_latency_s': dist(lat), 'program_jct_s': dist(jct),
    }


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('--ctx-limit', type=int, default=40960)
    ap.add_argument('--json', default='')
    a = ap.parse_args()
    out = [characterize(f, a.ctx_limit) for f in a.files]
    for r in out:
        print(json.dumps(r))
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1)
