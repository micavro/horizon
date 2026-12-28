"""Round-19 residency forensics: where returning swe_loop prefixes are lost (tool gap vs admission wait).

For every returning swe call (prompt > 4k, paired with the call whose context it extends via `prefix_of`, tool gap
< 1 s), read the engine's 10 s logger tick at its arrival (running, waiting, active KV, prompt / generation
throughput) and classify it: warm (>= 80% cached at admission), lost during the tool gap (LRU lifetime at release
= free tokens / allocation rate < gap), or lost while waiting for admission.
Usage: python residency_forensics.py   (paths below are the round-15 / round-18 tight-KV sessions)
"""
import datetime
import json
import re
import statistics as st
HBM = {'llama': 209488, 'moe': 264368}
def ticks(log):
    T = []
    for l in open(log, errors='replace'):
        m = re.search(r'(\d\d-\d\d \d\d:\d\d:\d\d) \[loggers.py.*prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%', l)
        if m:
            t = datetime.datetime.strptime('2026-' + m[1], '%Y-%m-%d %H:%M:%S').timestamp()
            T.append((t, float(m[2]), float(m[3]), int(m[4]), int(m[5]), float(m[6])))
    act = [x for x in T if x[3] + x[4] > 0]
    t0 = act[0][0] - 10
    T = [x for x in T if x[0] >= t0 and x[0] <= act[-1][0] + 10]
    return t0, T
def at(T, t0, t):                 # tick covering absolute client time t (tick at time x covers (x-10, x])
    for x in T:
        if x[0] - t0 >= t: return x
    return T[-1]
def run(d, arm, hbm):
    t0, T = ticks(f'{d}/engine-{arm}.log')
    act = [x for x in T if x[3] + x[4] > 0]
    kv = [x[5] for x in act]
    tau = []; rows = []
    for p in map(json.loads, open(f'{d}/{arm}.jsonl')):
        if p['workload'] != 'swe_loop': continue
        N = {n['node_id']: n for n in p['nodes']}
        for n in p['nodes']:
            if n['kind'] != 'llm' or not n.get('prompt_tokens') or n['prompt_tokens'] < 4000 or not n.get('prefix_of'): continue
            q = N.get(n['prefix_of'])
            if not q or q.get('end_s') is None or n.get('start_s') is None: continue
            gap = n['start_s'] - q['end_s']
            if gap >= 1: continue
            x = at(T, t0, p['arrival_abs_s'] + n['start_s'])
            rate = x[1] + x[2]
            free = (1 - x[5] / 100) * hbm
            rows.append(dict(warm=(n.get('cached_tokens') or 0) / n['prompt_tokens'] >= 0.8, kv=x[5], wait=x[4], run=x[3],
                             tau=free / rate if rate > 0 else float('inf'), lat=n['latency_s'], pt=x[1], gt=x[2]))
    return act, rows
def summary(label, d, arms, hbm):
    print(f'=== {label}')
    print(f'{"arm":20s} {"run":>5s} {"kv mean":>7s} {"kv>=80":>6s} {"kv>=95":>6s} {"pref tok/s":>10s} {"gen tok/s":>9s} | swe returns (<1 s gap): n, warm%, kv@return mean, %kv>=80, waiting@ret, tau p50 s, warm% by kv band <50/50-80/80-95/>=95')
    for a in arms:
        try: act, R = run(d, a, hbm)
        except FileNotFoundError: continue
        kv = [x[5] for x in act]
        band = lambda lo, hi: [r for r in R if lo <= r['kv'] < hi]
        bs = []
        for lo, hi in [(0, 50), (50, 80), (80, 95), (95, 101)]:
            B = band(lo, hi); bs.append(f"{100*sum(r['warm'] for r in B)/len(B):3.0f}({len(B)})" if B else '  -')
        taus = sorted(r['tau'] for r in R)
        print(f'{a:20s} {st.mean(x[3] for x in act):5.1f} {st.mean(kv):6.0f}% {100*sum(k>=80 for k in kv)/len(kv):5.0f}% {100*sum(k>=95 for k in kv)/len(kv):5.0f}% {st.mean(x[1] for x in act):10.0f} {st.mean(x[2] for x in act):9.0f} | '
              f"{len(R):4d} {100*sum(r['warm'] for r in R)/len(R):3.0f}% {st.mean(r['kv'] for r in R):5.0f}% {100*sum(r['kv']>=80 for r in R)/len(R):4.0f}% {st.mean(r['wait'] for r in R):5.1f} {taus[len(taus)//2]:6.1f} | " + ' / '.join(bs))
def split(d, arm, hbm):
    t0, T = ticks(f'{d}/engine-{arm}.log')
    gapdie = waitdie = warm = 0; lat_w = []; lat_c = []
    for p in map(json.loads, open(f'{d}/{arm}.jsonl')):
        if p['workload'] != 'swe_loop': continue
        N = {n['node_id']: n for n in p['nodes']}
        for n in p['nodes']:
            if n['kind'] != 'llm' or not n.get('prompt_tokens') or n['prompt_tokens'] < 4000 or not n.get('prefix_of'): continue
            q = N.get(n['prefix_of'])
            if not q or q.get('end_s') is None or n.get('start_s') is None: continue
            gap = n['start_s'] - q['end_s']
            if gap >= 1: continue
            x = at(T, t0, p['arrival_abs_s'] + q['end_s'])            # state when the prefix was released
            rate = x[1] + x[2]; tau = (1 - x[5] / 100) * hbm / rate if rate > 0 else 1e9
            if (n.get('cached_tokens') or 0) / n['prompt_tokens'] >= 0.8: warm += 1; lat_w.append(n['latency_s'])
            elif tau < gap: gapdie += 1; lat_c.append(n['latency_s'])
            else: waitdie += 1; lat_c.append(n['latency_s'])
    tot = warm + gapdie + waitdie
    return tot, warm, gapdie, waitdie, st.median(lat_w) if lat_w else 0, st.median(lat_c) if lat_c else 0


B = '/mnt/hgfs/cs-research/outputs/branching-workloads-20261210/'
SESSIONS = [('MoE tight-KV suite s62', 'round15/v8h_suite_mixed_s62_nooff',
             ['fcfs', 'v8_ord', 'req_gate_ord_resid', 'v8', 'pr65283_n16', 'mars_engine_only'], HBM['moe']),
            ('Dense tight-KV suite s61 r0.10', 'round15/v8h_llama8b_suite_mixed_s61_nooff',
             ['fcfs', 'v8_ord', 'req_gate_ord_resid', 'v8', 'pr65283_n16'], HBM['llama']),
            ('Dense tight-KV suite s61 r0.06 (v8c)', 'round18/v8c_llama8b_suite_mixed_s61_nooff_r006',
             ['fcfs', 'v8', 'v8_kv'], HBM['llama'])]

if __name__ == '__main__':
    for label, d, arms, h in SESSIONS:
        summary(label, B + d, arms, h)
        print('  where prefixes died: warm | lost in tool gap | lost while waiting | turn latency p50 warm / cold')
        for a in arms:
            try:
                tot, w, g, wd, lw, lc = split(B + d, a, h)
            except FileNotFoundError:
                continue
            print(f'  {a:20s} n {tot:4d}  {100*w/tot:3.0f}% | {100*g/tot:3.0f}% | {100*wd/tot:3.0f}% | {lw:5.1f} / {lc:5.1f} s')
