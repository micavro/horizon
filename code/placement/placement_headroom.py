"""Offline Layer-3 headroom check (I62): does placing NEW programs by the sum of the bound programs' predicted
remaining GPU work beat request-level load balancing across replicas?

Replay of recorded Qwen3-30B-A3B program DAGs (live_mixed_150 + live_deep_research_60: real new/output token counts,
real tool delays, real fork-join shapes) on R independent replicas with the probe-calibrated iteration model
(step = 7.9 ms + 0.93 ms x decode batch + prefill chunk / 12k tok/s, 8192-token chunk budget, FCFS, <= 64 seqs).
Every program is bound to one replica at arrival (prefix-cache locality; all its calls run there).

Placement policies (decided at program arrival, from that instant's replica state):
  rr           round robin
  least_req    fewest in-flight requests (running + waiting)                     [request-level]
  least_work   least in-flight request work: remaining prefill + predicted remaining decode of
               requests currently queued/running (decode predicted with the class-free mean output)  [request-level]
  prog_count   fewest bound, unfinished programs                                 [program-aware, no sizes]
  i62_oracle   least sum of bound programs' TRUE remaining GPU work               [upper bound]
  i62_s<sig>   same with multiplicative lognormal error exp(N(0, sig)) per program (fixed per program)
Usage: python placement_headroom.py <recordings_dir> [--replicas 4] [--seeds 1,2,3]
"""
from __future__ import annotations

import argparse
import gzip
import heapq
import itertools
import json
import math
import random
import statistics
from pathlib import Path

BASE, PER_SEQ, SPT, BUDGET, MAX_SEQS = 0.0079, 0.00093, 1 / 12000, 8192, 64
DEC_COST = 0.002          # nominal GPU-seconds per decoded token in a busy batch (work accounting only)


def load_templates(rec_dir: Path):
    out = {}
    for f in ('live_mixed_150.jsonl.gz', 'live_deep_research_60.jsonl.gz'):
        for line in gzip.open(rec_dir / f, 'rt'):
            p = json.loads(line)
            if p['status'] != 'ok':
                continue
            nodes = []
            for n in p['nodes']:
                if n.get('end_s') is None:
                    continue
                nodes.append({'id': n['node_id'], 'kind': n['kind'], 'parents': n['parents'],
                              'new': int(n.get('new_tokens', 0) or 0), 'out': max(1, int(n.get('output_tokens', 1) or 1)),
                              'prompt': int(n.get('prompt_tokens', 0) or 0),
                              'tool_s': max(0.0, n['end_s'] - n['start_s']) if n['kind'] == 'tool' else 0.0})
            ids = {n['id'] for n in nodes}
            for n in nodes:
                n['parents'] = [x for x in n['parents'] if x in ids]
            out.setdefault(p['workload'], []).append(nodes)
    return out


def node_work(n):
    return n['new'] * SPT + n['out'] * DEC_COST if n['kind'] == 'llm' else 0.0


class Prog:
    __slots__ = ('pid', 'cls', 'arr', 'nodes', 'children', 'ndone', 'npar', 'done', 'rep', 'total', 'attained', 'err')

    def __init__(self, pid, cls, arr, template, err):
        self.pid, self.cls, self.arr, self.nodes, self.err = pid, cls, arr, template, err
        self.children = {n['id']: [] for n in template}
        for n in template:
            for p in n['parents']:
                self.children[p].append(n['id'])
        self.npar = {n['id']: len(n['parents']) for n in template}
        self.ndone, self.done, self.rep = 0, -1.0, None
        self.total = sum(node_work(n) for n in template)
        self.attained = 0.0


class Req:
    __slots__ = ('prog', 'node', 'p_rem', 'n_rem')

    def __init__(self, prog, node):
        self.prog, self.node, self.p_rem, self.n_rem = prog, node, max(1, node['new']), node['out']


class Replica:
    def __init__(self, i):
        self.i, self.waiting, self.running, self.t_end, self.plan = i, [], [], None, None
        self.bound = set()
        self.busy = 0.0


def simulate(templates, mix, rate, n_progs, n_rep, policy, seed, sigma=0.0, mean_out=None, span=None):
    """span (s): if given, n_progs = rate * span; utilization is measured over [span/4, span] and JCT over programs
    arriving in [span/4, 3*span/4] (steady state: excludes ramp-up and drain)."""
    if span:
        n_progs = int(rate * span)
    rng = random.Random(seed)
    erng = random.Random(seed * 31 + 7)
    classes, weights = zip(*mix.items())
    progs, t = [], 0.0
    for pid in range(n_progs):
        t += rng.expovariate(rate)
        cls = rng.choices(classes, weights)[0]
        tpl = rng.choice(templates[cls])
        progs.append(Prog(pid, cls, t, tpl, math.exp(erng.gauss(0, sigma)) if sigma else 1.0))
    reps = [Replica(i) for i in range(n_rep)]
    last_arr = progs[-1].arr
    win = (last_arr / 4, last_arr) if span else (0.0, float('inf'))
    jwin = (last_arr / 4, 3 * last_arr / 4) if span else (-1.0, float('inf'))
    ev, seq = [], itertools.count()
    for p in progs:
        heapq.heappush(ev, (p.arr, next(seq), 'arr', p, None))
    rr = itertools.count()
    nid = {}

    def ready(p, nodeid, now):
        n = nid[p.pid][nodeid]
        if n['kind'] == 'tool':
            heapq.heappush(ev, (now + n['tool_s'], next(seq), 'done', p, n))
        else:
            r = reps[p.rep]
            r.waiting.append(Req(p, n))
            if r.t_end is None:
                start_step(r, now)

    def finish(p, n, now):
        p.ndone += 1
        p.attained += node_work(n)
        for c in p.children[n['id']]:
            p.npar[c] -= 1
            if p.npar[c] == 0:
                ready(p, c, now)
        if p.ndone == len(p.nodes):
            p.done = now
            reps[p.rep].bound.discard(p.pid)

    def start_step(r, now):
        dec = r.running[:]
        budget, chunks, nseq = BUDGET, [], len(dec)
        for q in r.waiting:
            if budget <= 0 or nseq >= MAX_SEQS:
                break
            c = min(budget, q.p_rem)
            chunks.append((q, c)); budget -= c; nseq += 1
        if not dec and not chunks:
            r.t_end, r.plan = None, None
            return
        dt = BASE + PER_SEQ * len(dec) + (BUDGET - budget) * SPT
        r.t_end, r.plan = now + dt, (dec, chunks)
        if win[0] <= now < win[1]:
            r.busy += dt

    def end_step(r):
        now = r.t_end
        dec, chunks = r.plan
        for q, c in chunks:
            q.p_rem -= c
            if q.p_rem == 0:
                r.waiting.remove(q)
                q.n_rem -= 1                       # first token comes with the last prefill chunk
                if q.n_rem <= 0:
                    finish(q.prog, q.node, now)
                else:
                    r.running.append(q)
        for q in dec:
            q.n_rem -= 1
            if q.n_rem <= 0:
                r.running.remove(q)
                finish(q.prog, q.node, now)
        start_step(r, now)

    def place(p):
        if policy == 'rr':
            return next(rr) % n_rep
        if policy == 'least_req':
            key = lambda r: len(r.waiting) + len(r.running)
        elif policy == 'least_work':
            # request-level information only: queued prefill tokens + a class-free mean decode per request
            key = lambda r: sum(q.p_rem * SPT + mean_out * DEC_COST for q in r.waiting) + \
                len(r.running) * mean_out * DEC_COST
        elif policy == 'prog_count':
            key = lambda r: len(r.bound)
        else:                                       # i62: sum of bound programs' predicted remaining work
            key = lambda r: sum(max(0.0, progs[i].total * progs[i].err - progs[i].attained) for i in r.bound)
        return min(reps, key=lambda r: (key(r), r.i)).i

    while ev or any(r.t_end is not None for r in reps):
        busy = [r for r in reps if r.t_end is not None]
        rmin = min(busy, key=lambda r: r.t_end) if busy else None
        if ev and (rmin is None or ev[0][0] <= rmin.t_end):
            now, _, kind, p, n = heapq.heappop(ev)
            if kind == 'arr':
                p.rep = place(p)
                reps[p.rep].bound.add(p.pid)
                nid[p.pid] = {x['id']: x for x in p.nodes}
                for x in p.nodes:
                    if not x['parents']:
                        ready(p, x['id'], now)
            else:
                finish(p, n, now)
        else:
            end_step(rmin)
    sel = [p for p in progs if jwin[0] <= p.arr < jwin[1]]
    jct = [p.done - p.arr for p in sel]
    horizon = (win[1] - win[0]) if span else max(p.done for p in progs)
    res = {'all': statistics.mean(jct), 'p95': sorted(jct)[int(0.95 * len(jct))],
           'util': statistics.mean(r.busy for r in reps) / horizon,
           'util_max_rep': max(r.busy for r in reps) / horizon, 'n': len(sel)}
    for c in classes:
        res[c] = statistics.mean([p.done - p.arr for p in sel if p.cls == c] or [float('nan')])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rec_dir')
    ap.add_argument('--replicas', type=int, default=4)
    ap.add_argument('--seeds', default='1,2,3')
    ap.add_argument('--n-progs', type=int, default=1200)
    ap.add_argument('--span', type=float, default=2400.0, help='arrival window (s); 0 = use --n-progs')
    ap.add_argument('--loads', default='0.6,0.8,0.9',
                    help='nominal offered work per replica-second; report the MEASURED busy fraction ("util")')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    tpl = load_templates(Path(a.rec_dir))
    outs = [n['out'] for v in tpl.values() for t in v for n in t if n['kind'] == 'llm']
    mean_out = statistics.mean(outs)
    mixes = {'mixed': {'tool_caller': 0.7, 'ingest': 0.3}, 'dr_mixed': {'tool_caller': 0.8, 'deep_research': 0.2}}
    policies = ['rr', 'least_req', 'least_work', 'prog_count', 'i62_oracle', 'i62_s0.5', 'i62_s1.0']
    seeds = [int(s) for s in a.seeds.split(',')]
    report = {}
    for mname, mix in mixes.items():
        mean_w = sum(w * statistics.mean(sum(node_work(n) for n in t) for t in tpl[c]) for c, w in mix.items())
        for load in (float(x) for x in a.loads.split(',')):
            # offered nominal GPU work per replica-second = load (nominal work is an approximation of busy time)
            rate = load * a.replicas / mean_w
            row = {}
            for pol in policies:
                sig = float(pol.split('_s')[1]) if pol.startswith('i62_s') else 0.0
                rs = [simulate(tpl, mix, rate, a.n_progs, a.replicas, pol if not pol.startswith('i62') else 'i62',
                               s, sig, mean_out, a.span or None) for s in seeds]
                row[pol] = {k: round(statistics.mean(r[k] for r in rs), 3) for k in rs[0]}
            best_req = min(row[p]['all'] for p in ('rr', 'least_req', 'least_work'))
            for pol in policies:
                row[pol]['gain_vs_best_request_level_%'] = round(100 * (best_req - row[pol]['all']) / best_req, 1)
            report[f'{mname}@{load}'] = row
            print(mname, load, json.dumps({p: (row[p]['all'], row[p]['p95'], row[p]['util'],
                                               row[p]['gain_vs_best_request_level_%']) for p in policies}), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
