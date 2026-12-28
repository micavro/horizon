"""Offline replay of recorded DAG JSONL files through workloads/online_predictor.py in real arrival order.

Scores at every LLM call start (before the call's outcome is known):
  output length   median |log(pred/true)|, share within 2x: online vs hardcoded 0.6*max_tokens (as recorded and with
                  uniform max_tokens=4096)
  remaining work  pairwise concordance between predicted rank and true remaining GPU work, over pairs of calls from
                  different programs submitted within 30 s of each other (the decisions a gate actually makes):
                  online vs label-based priors (the old run_workload hack) vs LAS (attained work)
`structured` is reconstructed from the recorded call type (48-token JSON actions and the JSON planner); new runs
record it directly.
Usage: python predictor_eval.py <file.jsonl> [...]
"""
import bisect
import heapq
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'workloads'))
from online_predictor import OnlinePredictor  # noqa: E402

SPT, DEC = 1 / 12000, 0.02
PRIOR_CALLS = {'tool_caller': 9, 'ingest': 4, 'deep_research': 20, 'tree_search': 12}
PRIOR_NEW = {'tool_caller': 800, 'ingest': 20000, 'deep_research': 12000, 'tree_search': 5000}


def structured(n, p, idx):
    if 'structured' in n:
        return n['structured']
    return n.get('max_tokens') == 48 or (p['workload'] == 'deep_research' and idx == 0)


def main(files):
    progs = []
    for f in files:
        progs += [json.loads(l) for l in open(f, encoding='utf-8') if l.strip()]
    events = []          # (time, order, kind, payload)
    truth = {}
    k = 0
    for p in progs:
        base = p.get('arrival_abs_s', 0.0)
        llm = [n for n in p['nodes'] if n['kind'] == 'llm' and n['status'] == 'ok' and 'prompt_tokens' in n]
        work = [n.get('new_tokens', 0) * SPT + n.get('output_tokens', 0) * DEC for n in llm]
        total = sum(work)
        done = 0.0
        for i, (n, w) in enumerate(zip(llm, work)):
            truth[(p['program_id'], i)] = total - done
            done += w
            events.append((base + n['start_s'], k, 0, (p, i, n))); k += 1
            events.append((base + (n.get('end_s') or n['start_s']), k, 1, (p, i, n))); k += 1
        events.append((base + p['end_s'] + 1e-3, k, 2, (p, None, None))); k += 1
    events.sort()
    pr = OnlinePredictor(SPT, DEC)
    out_err, out_err_hc, out_err_uni, within2 = [], [], [], []
    calls = []           # (t, program_id, rank_online, rank_prior, rank_las, true_remaining)
    attained = {}
    for t, _, kind, (p, i, n) in events:
        pid = p['program_id']
        if kind == 0:
            rank, pred = pr.predict(pid, structured(n, p, i), n.get('new_tokens', 0))
            true = max(1, n.get('output_tokens', 1))
            out_err.append(abs(math.log(pred / true)))
            within2.append(1.0 if 0.5 <= pred / true <= 2 else 0.0)
            out_err_hc.append(abs(math.log(max(1, 0.6 * n.get('max_tokens', 64)) / true)))
            out_err_uni.append(abs(math.log(0.6 * 4096 / true)))
            left = max(1, PRIOR_CALLS[p['workload']] - i)
            prior = left * PRIOR_NEW[p['workload']] / 1000.0
            calls.append((t, pid, rank, prior, attained.get(pid, 0.0), truth[(pid, i)]))
        elif kind == 1:
            pr.observe_call(pid, n.get('output_tokens', 0))
            attained[pid] = attained.get(pid, 0.0) + n.get('new_tokens', 0) * SPT + n.get('output_tokens', 0) * DEC
        else:
            pr.observe_program_end(pid)
    med = lambda xs: sorted(xs)[len(xs) // 2]
    # pairwise concordance within 30 s windows, sampled
    rng = random.Random(1)
    times = [c[0] for c in calls]
    conc = {'online': [0, 0], 'prior_labels': [0, 0], 'las': [0, 0]}
    for a in range(len(calls)):
        j0 = bisect.bisect_left(times, calls[a][0] - 30)
        cand = [b for b in range(j0, a) if calls[b][1] != calls[a][1] and calls[b][5] != calls[a][5]]
        for b in rng.sample(cand, min(5, len(cand))):
            x, y = calls[a], calls[b]
            sign = (x[5] < y[5])
            for name, idx in (('online', 2), ('prior_labels', 3), ('las', 4)):
                if x[idx] == y[idx]:
                    conc[name][0] += 0.5
                else:
                    conc[name][0] += 1.0 if (x[idx] < y[idx]) == sign else 0.0
                conc[name][1] += 1
    print(json.dumps({
        'files': [Path(f).name for f in files], 'calls': len(out_err), 'programs': len(progs),
        'out_len_median_abs_log_err': {'online': round(med(out_err), 3), 'hardcoded_0.6max': round(med(out_err_hc), 3),
                                       'hardcoded_uniform4096': round(med(out_err_uni), 3)},
        'out_len_within_2x_online': round(sum(within2) / len(within2), 3),
        'remaining_work_pair_concordance': {k: round(v[0] / v[1], 3) for k, v in conc.items()},
        'pairs': conc['online'][1]}, indent=1))


if __name__ == '__main__':
    main(sys.argv[1:])
