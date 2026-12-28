"""Offline single-replica replay of recorded program DAGs: which program index should order the waiting queue, and
does a single-currency hold rule add anything?

Replays live_mixed_150 + live_deep_research_60 (real new/output tokens, tool delays, fork-join shapes) with the
probe-calibrated iteration model (step = 7.9 ms + 0.93 ms x decoders + chunk / 12k tok/s, 8192-token chunk budget,
<= 64 seqs, a request starts only if its whole context + output fits in the 264k-token GPU KV; no CPU tier), Poisson program arrivals, steady-state window (as placement/placement_headroom.py).

Waiting-queue order (lower key first; programs grouped, FCFS inside a program):
  fcfs        arrival order
  sjf_req     the call's own work (request-level SJF; uses true own work = optimistic for it)
  plas        program attained service (Autellix PLAS/ATLAS-style, completed calls)
  srpt_oracle true remaining program work
  er          E[R | state bucket], learned online from completed programs (zero prior; bucket backoff)
  gittins     Gittins index over the same bucket's empirical remaining-work samples:
              G^-1 = min_D E[min(R, D)] / P(R <= D)
  er_fp / gittins_fp   as above with the agent-type fingerprint as the top pooling level (what a prefix-hash
              cluster of system-prompt + task-template blocks recovers; here the recorded workload label -- an upper
              bound on fingerprint quality)
State bucket: (log2 completed calls, log2 completed new tokens) -- the features of workloads/online_predictor.py.
Hold rules (applied to waiting prefills, on top of an ordering):
  none        never hold
  rate        run chunk c of Q iff g_Q * s_c >= nu_t * Delta_c, g = 1 / index (completions per GPU-second),
              nu_t = sum_{P in decode batch} g_P u_P / t_d with u_P = t_d / b (equal GPU share)
  telescope   hold Q iff N_escape * delta > t_d (one-step telescoping exchange; N_escape = decoders that finish
              within Q's m remaining chunks, delta = the chunk's added step time, t_d = decode-only step time)
  telescope_k multi-step form: hold Q iff max_k [delta * sum_d (steps of d inflated if Q starts now - if Q starts
              k steps later)] > k * t_d, k in {1,2,4,..,64} (request units, no slack)
  telescope_prog  same, program-critical units (2026-12-12, B3): a program counts once, through its longest-running
              decoder, and only if it has no call waiting to prefill (otherwise the decoder's finish does not advance
              it); Q's own program never counts; the cost is t_d * max(0, k - slack_Q), slack_Q = steps by which a
              running sibling of Q outlasts Q's m chunks + its decode (pausing a non-critical branch is free)
  sprint2     hold Q iff some decoder of a different program with index * 2 <= Q's index finishes within Q's
              prefill time (the round-1..4 gate, approximated with true remaining decode tokens)
Prefill admission (--prefill-mode): ranked = every prefill, started or not, competes for the step budget in
queue order each step (a rank-ordered budget); vllm = started prefills keep the budget first in start order (vLLM
schedules RUNNING partial prefills before WAITING). --cap N caps each request's chunk per step
(long_prefill_token_threshold).
Usage: python index_sim.py <recordings_dir> [--loads 0.5,0.65,0.8] [--seeds 1,2,3] [--json out]
"""
from __future__ import annotations

import argparse
import bisect
import heapq
import itertools
import json
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'placement'))
from placement_headroom import load_templates, node_work  # noqa: E402

BASE, PER_SEQ, SPT, BUDGET, MAX_SEQS = 0.0079, 0.00093, 1 / 12000, 8192, 64
KV_CAP = 264368          # GPU KV tokens of Qwen3-30B-A3B TP2 at 0.88 utilisation (engine log)


def b2(x):
    return int(math.log2(x + 1))


class Learner:
    """Zero-prior online remaining-work model: samples of remaining work per state bucket, with backoff."""

    def __init__(self, use_fp: bool, min_n: int = 5):
        self.use_fp, self.min_n = use_fp, min_n
        self.samples: dict = {}
        self.cache: dict = {}

    def keys(self, fp, calls, cum_new):
        ks = [(b2(calls), b2(cum_new)), (b2(calls),), ()]
        return [(fp,) + k for k in ks] + ks if self.use_fp else ks

    def observe(self, fp, trajectory):
        """trajectory: list of (calls_done, cum_new, remaining_work) states of a finished program."""
        for calls, cum, rem in trajectory:
            for k in self.keys(fp, calls, cum):
                bisect.insort(self.samples.setdefault(k, []), rem)
                self.cache.pop(k, None)

    def _bucket(self, fp, calls, cum):
        for k in self.keys(fp, calls, cum):
            s = self.samples.get(k)
            if s is not None and len(s) >= self.min_n:
                return k, s
        return None, None

    def mean(self, fp, calls, cum, fallback):
        k, s = self._bucket(fp, calls, cum)
        return statistics.fmean(s) if s else fallback

    def gittins(self, fp, calls, cum, fallback):
        k, s = self._bucket(fp, calls, cum)
        if not s:
            return fallback
        if k in self.cache:
            return self.cache[k]
        n, best, prefix = len(s), float('inf'), 0.0
        for i, d in enumerate(s):            # D = each sample value: E[min(R,D)] / P(R <= D)
            prefix += d
            e_min = (prefix + d * (n - i - 1)) / n
            best = min(best, e_min / ((i + 1) / n))
        self.cache[k] = best
        return best


def simulate(templates, mix, rate, span, policy, hold, seed, learner=None, prefill_mode='ranked', cap=0):
    rng = random.Random(seed)
    classes, weights = zip(*mix.items())
    n_progs = int(rate * span)
    progs, t = [], 0.0
    for pid in range(n_progs):
        t += rng.expovariate(rate)
        cls = rng.choices(classes, weights)[0]
        tpl = rng.choice(templates[cls])
        nodes = {n['id']: n for n in tpl}
        kids = {n['id']: [] for n in tpl}
        for n in tpl:
            for p in n['parents']:
                kids[p].append(n['id'])
        progs.append({'pid': pid, 'cls': cls, 'arr': t, 'nodes': nodes, 'kids': kids,
                      'npar': {n['id']: len(n['parents']) for n in tpl}, 'left': len(tpl), 'done': -1.0,
                      'total': sum(node_work(n) for n in tpl), 'attained': 0.0, 'calls': 0, 'cum_new': 0,
                      'traj': []})
    last_arr = progs[-1]['arr']
    win = (last_arr / 4, 3 * last_arr / 4)
    ev, seq = [], itertools.count()
    for p in progs:
        heapq.heappush(ev, (p['arr'], next(seq), 'arr', p, None))
    waiting, running = [], []          # running: [req, remaining_decode]; waiting: req dicts
    now, busy_until = 0.0, None
    kv_used = [0]                      # tokens reserved by started requests (whole context + output)

    def remaining(p):
        return max(0.0, p['total'] - p['attained'])

    def index(p):
        if policy == 'srpt_oracle':
            return remaining(p)
        if policy == 'plas':
            return p['attained']
        if policy in ('er', 'er_fp'):
            return learner.mean(p['cls'], p['calls'], p['cum_new'], p['attained'])
        if policy in ('gittins', 'gittins_fp'):
            return learner.gittins(p['cls'], p['calls'], p['cum_new'], p['attained'])
        return 0.0

    def ready(p, nid):
        n = p['nodes'][nid]
        if n['kind'] == 'tool':
            heapq.heappush(ev, (now + n['tool_s'], next(seq), 'done', p, n))
        else:
            waiting.append({'p': p, 'n': n, 'p_rem': max(1, n['new']), 'arr': now, 'started': False,
                            'kv': max(n.get('prompt', 0), n['new']) + n['out']})

    def finish(p, n):
        p['left'] -= 1
        if n['kind'] == 'llm':
            p['traj'].append((p['calls'], p['cum_new'], remaining(p)))
            p['attained'] += node_work(n)
            p['calls'] += 1
            p['cum_new'] += n['new']
        for c in p['kids'][n['id']]:
            p['npar'][c] -= 1
            if p['npar'][c] == 0:
                ready(p, c)
        if p['left'] == 0:
            p['done'] = now
            if learner is not None:
                learner.observe(p['cls'], p['traj'])

    def order_key(r):
        if policy == 'fcfs':
            return (r['arr'],)
        if policy == 'sjf_req':
            return (node_work(r['n']), r['arr'])
        return (index(r['p']), r['p']['arr'], r['arr'])

    def step():
        """Form one batch: all decoders + prefill chunks in queue order (subject to hold), return duration."""
        nonlocal waiting
        if policy != 'fcfs':
            keys = {}
            for r in waiting:                       # program-grouped: a program's best key for all its calls
                k = order_key(r)
                pid = r['p']['pid']
                keys[pid] = min(keys.get(pid, k), k)
            waiting.sort(key=lambda r: (keys[r['p']['pid']], r['arr']))
        if prefill_mode == 'vllm':                  # running partial prefills first (stable: queue order kept)
            waiting.sort(key=lambda r: (0, r['t_start']) if r['started'] else (1, 0.0))
        crit = {}
        if hold == 'telescope_prog' and running:
            pending = {r['p']['pid'] for r in waiting}
            for x in running:
                pid = x[0]['p']['pid']
                crit[pid] = max(crit.get(pid, 0), x[1])
            crit_ok = {pid for pid in crit if pid not in pending}
        b = len(running)
        t_d = BASE + PER_SEQ * max(1, b)
        nu = 0.0
        if hold == 'rate' and b:
            nu = sum(1.0 / max(index(x[0]['p']), 1e-3) * (t_d / b) for x in running) / t_d
        budget, chunks, nseq = BUDGET, [], b
        for r in waiting:
            if budget <= 0 or nseq >= MAX_SEQS:
                break
            c = min(budget, r['p_rem'], cap or BUDGET)
            if not r['started'] and kv_used[0] + r['kv'] > KV_CAP:
                continue                            # does not fit in GPU KV yet
            if hold == 'rate' and b:
                g_q = 1.0 / max(index(r['p']), 1e-3)
                s_c = c * SPT
                if g_q * s_c < nu * s_c:            # Delta_c = s_c in this step model
                    continue
            if hold == 'telescope' and b:
                # one-step exchange under fixed decode trajectories (equal-delta form):
                # pause iff N_escape * delta > t_d, N_escape = decoders finishing within Q's m remaining chunks
                m = math.ceil(r['p_rem'] / BUDGET)
                n_escape = sum(1 for x in running if x[1] <= m)
                if n_escape * (c * SPT) > t_d:
                    continue
            if hold in ('telescope_k', 'telescope_prog') and b:
                m = math.ceil(r['p_rem'] / (min(cap, BUDGET) if cap else BUDGET))
                delta = c * SPT
                if hold == 'telescope_k':
                    rem = [x[1] for x in running]
                    slack = 0
                else:
                    own = r['p']['pid']
                    rem = [v for pid, v in crit.items() if pid in crit_ok and pid != own]
                    slack = max(0, crit.get(own, 0) - (m + r['n']['out']))
                base = sum(min(m, v) for v in rem)
                if any(delta * (base - sum(max(0, min(v - k, m)) for v in rem)) > t_d * max(0, k - slack)
                       for k in (1, 2, 4, 8, 16, 32, 64)):
                    continue
            if hold == 'sprint2' and b:
                tp = r['p_rem'] * SPT
                iq = index(r['p'])
                if any(x[0]['p'] is not r['p'] and index(x[0]['p']) * 2 <= iq and x[1] * t_d < tp
                       for x in running):
                    continue
            chunks.append((r, c)); budget -= c; nseq += 1
        if not running and not chunks:
            fit = [r for r in waiting if r['started'] or kv_used[0] + r['kv'] <= KV_CAP]
            if fit:                                  # everything held with no decoders: run the head anyway
                r = fit[0]; c = min(BUDGET, r['p_rem']); chunks = [(r, c)]
            elif waiting and kv_used[0] == 0:        # a single request larger than KV: let it run alone
                r = waiting[0]; c = min(BUDGET, r['p_rem']); chunks = [(r, c)]
            else:
                return None
        for r, c in chunks:
            if not r['started']:
                r['started'] = True
                r['t_start'] = now
                kv_used[0] += r['kv']
        dt = BASE + PER_SEQ * b + (BUDGET - budget if chunks else 0) * SPT
        if len(chunks) == 1 and budget == BUDGET:
            dt = BASE + PER_SEQ * b + chunks[0][1] * SPT
        return dt, chunks

    plan = None
    while ev or waiting or running:
        if busy_until is None:
            out = step()
            if out is None:
                now, _, kind, p, n = heapq.heappop(ev)
                if kind == 'arr':
                    for nid, nn in p['nodes'].items():
                        if not nn['parents']:
                            ready(p, nid)
                else:
                    finish(p, n)
                continue
            dt, plan = out
            busy_until = now + dt
        if ev and ev[0][0] <= busy_until:
            now, _, kind, p, n = heapq.heappop(ev)
            if kind == 'arr':
                for nid, nn in p['nodes'].items():
                    if not nn['parents']:
                        ready(p, nid)
            else:
                finish(p, n)
            continue
        now = busy_until
        busy_until = None
        dec = running[:]
        for r, c in plan:
            r['p_rem'] -= c
            if r['p_rem'] <= 0:
                waiting.remove(r)
                if r['n']['out'] <= 1:
                    kv_used[0] -= r['kv']
                    finish(r['p'], r['n'])
                else:
                    running.append([r, r['n']['out'] - 1])
        for x in dec:
            x[1] -= 1
            if x[1] <= 0:
                running.remove(x)
                kv_used[0] -= x[0]['kv']
                finish(x[0]['p'], x[0]['n'])
    sel = [p for p in progs if win[0] <= p['arr'] < win[1]]
    jct = sorted(p['done'] - p['arr'] for p in sel)
    res = {'mean': statistics.fmean(jct), 'p95': jct[int(.95 * len(jct))], 'p99': jct[int(.99 * len(jct))],
           'n': len(sel)}
    for c in classes:
        xs = [p['done'] - p['arr'] for p in sel if p['cls'] == c]
        res[c] = statistics.fmean(xs) if xs else float('nan')
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rec_dir')
    ap.add_argument('--loads', default='0.45,0.6,0.75')
    ap.add_argument('--seeds', default='1,2,3')
    ap.add_argument('--span', type=float, default=2400.0)
    ap.add_argument('--arms', default='', help='comma list pol+hold (default: all)')
    ap.add_argument('--mixes', default='mixed,dr_mixed')
    ap.add_argument('--json', default='')
    ap.add_argument('--prefill-mode', default='ranked', choices=('ranked', 'vllm'))
    ap.add_argument('--caps', default='0', help='comma list of per-request chunk caps (0 = none)')
    a = ap.parse_args()
    tpl = load_templates(Path(a.rec_dir))
    mixes = {'mixed': {'tool_caller': 0.7, 'ingest': 0.3}, 'dr_mixed': {'tool_caller': 0.8, 'deep_research': 0.2}}
    arms = [('fcfs', 'none'), ('sjf_req', 'none'), ('plas', 'none'), ('er', 'none'), ('gittins', 'none'),
            ('er_fp', 'none'), ('gittins_fp', 'none'), ('srpt_oracle', 'none'),
            ('er_fp', 'sprint2'), ('er_fp', 'rate'), ('gittins_fp', 'rate')]
    if a.arms:
        arms = [tuple(x.split('+')) for x in a.arms.split(',')]
    mixes = {k: v for k, v in mixes.items() if k in a.mixes.split(',')}
    out = {}
    for mname, mix in mixes.items():
        mean_w = sum(w * statistics.fmean(sum(node_work(n) for n in t) for t in tpl[c]) for c, w in mix.items())
        for load in (float(x) for x in a.loads.split(',')):
            rate = load / mean_w
            row = {}
            for cap in (int(x) for x in a.caps.split(',')):
                for pol, hold in arms:
                    rs = []
                    for s in (int(x) for x in a.seeds.split(',')):
                        learner = Learner(use_fp=pol.endswith('_fp')) if pol.startswith(('er', 'gittins')) else None
                        rs.append(simulate(tpl, mix, rate, a.span, pol, hold, s, learner, a.prefill_mode, cap))
                    row[f'{pol}+{hold}' + (f'+cap{cap}' if cap else '')] = {
                        k: statistics.fmean(r[k] for r in rs) for k in rs[0]}
            base = row['fcfs+none']['mean']
            out[f'{mname}@{load}'] = row
            print(f'{mname} load {load}: ' + '  '.join(f'{k} {v["mean"]:.1f}s({100 * (v["mean"] / base - 1):+.1f}%)'
                                                      for k, v in row.items()), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
