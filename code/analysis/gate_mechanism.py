"""Why does the prefill gate speed up even the paused (ingest) programs? Per A/B directory and arm:
vLLM metric deltas (computed vs cached prompt tokens, preemptions, queue / prefill / decode time, ITL, TTFT,
tokens per engine step) and, from the DAG records, per class: cache hit share, per-call latency split by
call position, and ingest-on-ingest overlap (how many other ingest calls were in flight during an ingest call).
Usage: python gate_mechanism.py <ab_dir> [<ab_dir> ...]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path


def prom(path):
    out = defaultdict(float)
    for line in Path(path).read_text().splitlines():
        if line.startswith('vllm:'):
            k, v = line.rsplit(' ', 1)
            name = k.split('{')[0]
            if not name.endswith('_created'):
                out[name] += float(v)
    return out


def mean(xs):
    return sum(xs) / len(xs) if xs else float('nan')


def arm(d: Path, a: str, common: set) -> dict:
    pa, pb = prom(d / f'metrics-{a}-before.prom'), prom(d / f'metrics-{a}-after.prom')
    dd = lambda k: pb[k] - pa[k]
    r = {
        'prompt_M': dd('vllm:prompt_tokens_total') / 1e6,
        'cached_M': dd('vllm:prompt_tokens_cached_total') / 1e6,
        'computed_prefill_M': dd('vllm:request_prefill_kv_computed_tokens_sum') / 1e6,
        'gen_M': dd('vllm:generation_tokens_total') / 1e6,
        'preemptions': dd('vllm:num_preemptions_total'),
        'queue_s': dd('vllm:request_queue_time_seconds_sum') / max(1, dd('vllm:request_queue_time_seconds_count')),
        'prefill_s': dd('vllm:request_prefill_time_seconds_sum') / max(1, dd('vllm:request_prefill_time_seconds_count')),
        'decode_s': dd('vllm:request_decode_time_seconds_sum') / max(1, dd('vllm:request_decode_time_seconds_count')),
        'itl_ms': 1000 * dd('vllm:inter_token_latency_seconds_sum') / max(1, dd('vllm:inter_token_latency_seconds_count')),
        'ttft_s': dd('vllm:time_to_first_token_seconds_sum') / max(1, dd('vllm:time_to_first_token_seconds_count')),
        'steps': dd('vllm:iteration_tokens_total_count'),
        'tokens_per_step': dd('vllm:iteration_tokens_total_sum') / max(1, dd('vllm:iteration_tokens_total_count')),
    }
    progs = [json.loads(l) for l in open(d / f'{a}.jsonl') if l.strip()]
    progs = [p for p in progs if p['program_id'] in common]
    for cls in ('tool_caller', 'ingest'):
        nodes = [n for p in progs if p['workload'] == cls for n in p['nodes'] if n['kind'] == 'llm' and 'latency_s' in n]
        r[f'{cls}_cache_share'] = sum(n.get('cached_tokens', 0) for n in nodes) / max(1, sum(n['prompt_tokens'] for n in nodes))
        r[f'{cls}_call_s'] = mean([n['latency_s'] for n in nodes])
        r[f'{cls}_new_tok'] = mean([n.get('new_tokens', 0) for n in nodes])
    # ingest-on-ingest overlap: absolute call intervals (arrival_abs_s + node start/end)
    iv = defaultdict(list)
    for p in progs:
        base = p.get('arrival_abs_s', 0.0)
        for n in p['nodes']:
            if n['kind'] == 'llm' and n.get('end_s') is not None and n.get('start_s') is not None:
                iv[p['workload']].append((base + n['start_s'], base + n['end_s'], n.get('new_tokens', 0)))
    ing = iv['ingest']
    big = [x for x in ing if x[2] >= 4000]
    ov = [sum(1 for y in big if y is not x and y[0] < x[1] and y[1] > x[0]) for x in big]
    r['big_ingest_calls'] = len(big)
    r['big_ingest_overlap_mean'] = mean(ov)
    r['big_ingest_call_s'] = mean([x[1] - x[0] for x in big])
    tc = iv['tool_caller']
    r['tc_calls_overlapping_big_ingest_share'] = mean([1.0 if any(y[0] < x[1] and y[1] > x[0] for y in big) else 0.0 for x in tc])
    return r


for root in sys.argv[1:]:
    d = Path(root)
    arms = [a for a in ('fcfs', 'gate') if (d / f'{a}.jsonl').exists()]
    ok = [{json.loads(l)['program_id'] for l in open(d / f'{a}.jsonl') if l.strip() and json.loads(l)['status'] == 'ok'} for a in arms]
    common = set.intersection(*ok)
    res = {a: arm(d, a, common) for a in arms}
    print(f'===== {d.name} (common programs {len(common)})')
    for k in res['fcfs']:
        f, g = res['fcfs'][k], res['gate'][k]
        rel = f'{(g - f) / f:+.1%}' if isinstance(f, float) and f not in (0.0,) and f == f else ''
        print(f'  {k:40s} fcfs {f:10.3f}   gate {g:10.3f}   {rel}')
