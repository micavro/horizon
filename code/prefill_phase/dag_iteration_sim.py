"""Iteration-level replica model with DAG programs, non-oracle estimates and an anti-starvation guard.

Extends iteration_sim.py (same step-time model and constants) with:
  * programs as DAGs of LLM calls; a call becomes ready when all parents finished and their tool delays elapsed;
  * three program classes:
      hp   serial short tool-callers (n_out 10-300, small tool outputs)
      lp   serial uncacheable-ingest programs (pages / file dumps of P tokens per step)
      dag  fork-join deep research: planner -> B parallel researchers (1-4 rounds of: short query decode ->
           search tool -> ingest an uncacheable observation of ~P_obs tokens) -> AND-join synthesizer
  * estimates instead of oracle values: each program's remaining work is seen through a fixed multiplicative
    error exp(N(0, sigma)); decode lengths are predicted from the class mean (also with the program's error);
  * priority modes: 'prog' (every call carries its program's remaining-work key) and 'cp' (key + slack, where
    slack = critical remaining path length - remaining path length through this call, both estimated);
  * gate variants: 'gate' pauses prefill v while |H| * Tp(v) > Td(H);
    'gate_guard' pauses while |H| * Tp(v) > Td(H) + paused(v), i.e. time already spent paused counts as cost,
    which bounds v's total pause by |H| * Tp(v) and removes starvation.
"""
from __future__ import annotations

import dataclasses
import bisect
import heapq
import itertools
import math
import random

from iteration_sim import MODELS, BUDGET, moe_weight_time

MEAN_N = {'hp': None, 'lp': None, 'dag': None}  # filled per workload
# fork-join shape: 'sym' = 3-6 i.i.d. branches (1-4 rounds, 1-4 s tools);
# 'asym' = 1 heavy branch (3-4 rounds, 10-20 s tools) + 3-4 light single-call branches
DAG_SHAPE = {'kind': 'sym'}


@dataclasses.dataclass
class Task:
    tid: int
    prog: 'Prog'
    deps: list
    P: int
    n: int
    tool: float          # off-GPU delay after this task before children are ready
    prefix: int          # cached context before this task's new tokens
    children: list = dataclasses.field(default_factory=list)
    p_rem: int = 0
    n_rem: int = 0
    gen: int = 0
    ready: float = -1.0
    done: float = -1.0
    seq: int = 0
    paused: float = 0.0
    tail: float = 0.0    # remaining critical path length from this task's start (oracle, seconds of work+tool)
    wtail: float = 0.0   # GPU work along that critical path


@dataclasses.dataclass
class Prog:
    pid: int
    cls: str
    arrival: float
    err: float
    tasks: list = dataclasses.field(default_factory=list)
    done: float = -1.0


def work(m, P, n, prefix):
    return P * (m['a'] + m['b'] * (prefix + P / 2)) + n * (m['kv'] * (prefix + P) + 0.004)


def add_chain(prog, m, steps, deps, prefix, tid):
    """steps: list of (P, n, tool). Returns (last task, final prefix)."""
    last = None
    for P, n, tool in steps:
        t = Task(next(tid), prog, list(deps), P, n, tool, prefix)
        for d in deps:
            d.children.append(t)
        prog.tasks.append(t)
        prefix += P + n
        deps = [t]
        last = t
    return last, prefix


def gen_workload(rng, horizon, rates, P, n_hp, P_obs, sigma, m):
    progs = []
    pid = itertools.count()
    tid = itertools.count()
    for cls, rate in rates.items():
        t = 0.0
        while rate > 0:
            t += rng.expovariate(rate)
            if t > horizon:
                break
            p = Prog(next(pid), cls, t, math.exp(rng.gauss(0, sigma)))
            if cls == 'hp':
                steps = [(rng.randint(300, 2000), max(1, int(rng.uniform(0.6, 1.4) * n_hp)), rng.uniform(0.5, 3.0))
                         for _ in range(rng.randint(6, 12))]
                steps[0] = (steps[0][0] + 2000, steps[0][1], steps[0][2])
                add_chain(p, m, steps, [], 0, tid)
            elif cls == 'lp':
                steps = [(int(rng.uniform(0.75, 1.25) * P), int(rng.uniform(120, 280)), rng.uniform(2, 10))
                         for _ in range(rng.randint(3, 5))]
                steps[0] = (steps[0][0] + 2000, steps[0][1], steps[0][2])
                add_chain(p, m, steps, [], 0, tid)
            else:   # fork-join deep research
                planner, pre = add_chain(p, m, [(3000, 150, 0.2)], [], 0, tid)
                ends = []
                asym = DAG_SHAPE['kind'] == 'asym'
                width = 1 + rng.randint(3, 4) if asym else rng.randint(3, 6)
                for b in range(width):
                    if asym:
                        rounds, tool = (rng.randint(3, 4), (10, 20)) if b == 0 else (1, (1, 3))
                    else:
                        rounds, tool = rng.randint(1, 4), (1, 4)
                    steps = [(400, 30, rng.uniform(*tool))]                    # first query
                    for r in range(rounds):
                        obs = int(rng.uniform(0.5, 1.5) * P_obs)
                        steps.append((obs, 30 if r < rounds - 1 else 200, rng.uniform(*tool) if r < rounds - 1 else 0.1))
                    last, _ = add_chain(p, m, steps, [planner], pre, tid)
                    ends.append(last)
                add_chain(p, m, [(1000 + 200 * len(ends), 600, 0.0)], ends, pre, tid)
            p.tasks[-1].tool = 0.0
            # oracle tails (longest remaining path incl. tools), computed backwards
            for task in reversed(p.tasks):
                own = work(m, task.P, task.n, task.prefix)
                task.tail = own + (task.tool + max(c.tail for c in task.children) if task.children else 0.0)
                task.wtail = own + (max(task.children, key=lambda c: c.tail).wtail if task.children else 0.0)
            progs.append(p)
    return progs


def simulate(model, policy, progs, prio_mode='prog', guard=False, oracle=False):
    m = MODELS[model]
    # reset
    for p in progs:
        p.done = -1.0
        for t in p.tasks:
            t.p_rem, t.n_rem, t.gen, t.ready, t.done, t.paused = t.P, t.n, 0, -1.0, -1.0, 0.0
    mean_n = {}
    for cls in ('hp', 'lp', 'dag'):
        ns = [t.n for p in progs if p.cls == cls for t in p.tasks]
        mean_n[cls] = sum(ns) / len(ns) if ns else 1
    events = []
    seq = itertools.count()
    for p in progs:
        for t in p.tasks:
            if not t.deps:
                heapq.heappush(events, (p.arrival, next(seq), t))
    rem_work = {p.pid: sum(work(m, t.P, t.n, t.prefix) for t in p.tasks) for p in progs}
    crit = {}                         # current estimated critical remaining length per program

    def key(t):
        e = 1.0 if oracle else t.prog.err
        k = rem_work[t.prog.pid] * e
        if prio_mode in ('cp', 'cp2'):
            ready = [x for x in t.prog.tasks if x.ready >= 0 and x.done < 0]
            c = max(x.tail for x in ready) if ready else t.tail
            if prio_mode == 'cp2':
                # critical calls compete with their remaining critical-path work (slack branches will be served
                # inside that slack); slack calls are pushed back by their slack (cross-program slack sleep)
                crit = max(ready, key=lambda x: x.tail) if ready else t
                k = crit.wtail * e
            k += (c - t.tail) * e
        return k

    def est_nrem(d):
        if oracle:
            return d.n_rem
        return max(1.0, mean_n[d.prog.cls] * d.prog.err - d.gen)

    waiting, running = [], []
    t_now = 0.0
    pending = {}            # task -> time its program entered the tool wait before it (for the gap-aware gate)
    tool_obs = []           # observed tool durations so far (sorted), the online hazard estimate

    def p_return(elapsed, window):
        n = len(tool_obs)
        if n < 5:
            return 0.0
        le_e = bisect.bisect_right(tool_obs, elapsed)
        if le_e >= n:
            return 1.0
        return (bisect.bisect_right(tool_obs, elapsed + window) - le_e) / (n - le_e)
    while events or waiting or running:
        if not waiting and not running:
            t_now = max(t_now, events[0][0])
        while events and events[0][0] <= t_now:
            _, _, task = heapq.heappop(events)
            if id(task) in pending:
                bisect.insort(tool_obs, t_now - pending.pop(id(task))[1])
            task.ready = t_now if task.ready < 0 else task.ready
            task.seq = next(seq)
            waiting.append(task)
        used = sum(x.prefix + (x.P - x.p_rem) + x.gen for x in running)
        order = sorted(waiting, key=(lambda x: x.seq) if policy == 'fcfs' else key)
        for x in order:
            need = x.prefix + x.P + x.n
            if used + need <= m['kv_cap'] or not running:
                running.append(x); waiting.remove(x); used += need
            elif policy == 'fcfs':
                break
        decoders = [x for x in running if x.p_rem == 0]
        prefills = [x for x in running if x.p_rem > 0]
        prefills.sort(key=(lambda x: x.seq) if policy in ('fcfs', 'proxy_prio') else key)
        base = (moe_weight_time(len(decoders)) if m['moe'] else m['w']) + sum(m['kv'] * (d.prefix + d.P) for d in decoders)
        paused = []
        if policy == 'gate' and prefills:
            keep = []
            dk = {id(d): key(d) for d in decoders}
            for v in prefills:
                kv_ = key(v)
                H = [d for d in decoders if dk[id(d)] < kv_]
                Tp = v.p_rem * (m['a'] + m['b'] * (v.prefix + (v.P - v.p_rem) + v.p_rem / 2))
                Td = max((est_nrem(d) * base for d in H), default=0.0)
                if guard == 'gap':           # sprint2 + expected higher-priority arrivals during the pause
                    Hs = [est_nrem(d) * base for d in H if est_nrem(d) * base < Tp]
                    if Hs:
                        td = max(Hs)
                        queued = sum(1 for w in waiting if key(w) < kv_)
                        incoming = sum(p_return(t_now - t0, td) for x, t0 in pending.values() if key(x) < kv_)
                        allow = Tp * (len(Hs) - queued - incoming) > td
                    else:
                        allow = False
                elif guard == 'sprint2':     # count only decoders that finish before this prefill would
                    Hs = [est_nrem(d) * base for d in H if est_nrem(d) * base < Tp]
                    allow = bool(Hs) and len(Hs) * Tp > max(Hs)
                elif guard == 'sprint':      # pause only for decodes that finish before this prefill would
                    allow = len(H) * Tp > Td and Td < Tp
                elif guard is True:          # cumulative: time already paused counts as cost
                    allow = len(H) * Tp > Td + v.paused
                elif guard:                  # budget: total pause <= guard * (v's full prefill time)
                    Tp0 = v.P * (m['a'] + m['b'] * (v.prefix + v.P / 2))
                    allow = len(H) * Tp > Td and v.paused < guard * Tp0
                else:
                    allow = len(H) * Tp > Td
                if H and allow:
                    paused.append(v); continue
                keep.append(v)
            prefills = keep
        budget = BUDGET - len(decoders)
        chunks = []
        for v in prefills:
            if budget <= 0:
                break
            c = min(v.p_rem, budget)
            chunks.append((v, c)); budget -= c
        if not decoders and not chunks:
            if events:
                t_now = max(t_now, events[0][0]); continue
            v = paused[0] if paused else [x for x in running if x.p_rem > 0][0]
            chunks = [(v, min(v.p_rem, BUDGET))]
            paused = [x for x in paused if x is not v]
        step = base
        for v, c in chunks:
            step += c * (m['a'] + m['b'] * (v.prefix + (v.P - v.p_rem) + c / 2))
        t_now += step
        for v in paused:
            v.paused += step
        for v, c in chunks:
            v.p_rem -= c
        for d in decoders:
            d.n_rem -= 1; d.gen += 1
            if d.n_rem == 0:
                running.remove(d)
                d.done = t_now
                rem_work[d.prog.pid] -= work(m, d.P, d.n, d.prefix)
                for ch in d.children:
                    if all(x.done >= 0 for x in ch.deps):
                        r = max(x.done + x.tool for x in ch.deps)
                        if r > t_now:
                            pending[id(ch)] = (ch, t_now)
                        heapq.heappush(events, (r, next(seq), ch))
                if all(x.done >= 0 for x in d.prog.tasks):
                    d.prog.done = t_now
    out = {}
    for cls in ('hp', 'lp', 'dag', 'all'):
        sel = [p for p in progs if cls == 'all' or p.cls == cls]
        if sel:
            out[cls] = sum(p.done - p.arrival for p in sel) / len(sel)
    return out


def offered(model, rates, P, n_hp, P_obs, horizon, scale, seed=1):
    m = MODELS[model]
    progs = gen_workload(random.Random(seed), horizon, {k: v * scale for k, v in rates.items()}, P, n_hp, P_obs, 0.0, m)
    return sum(work(m, t.P, t.n, t.prefix) for p in progs for t in p.tasks) / horizon


def run(model, rates, P, n_hp, P_obs, load, variants, sigma=0.4, horizon=600, seeds=(1, 2, 3)):
    """guard: False | True (cumulative) | float alpha (pause budget = alpha x own prefill time)."""
    lo, hi = 0.01, 50.0
    for _ in range(30):
        mid = (lo * hi) ** 0.5
        if offered(model, rates, P, n_hp, P_obs, horizon, mid) < load:
            lo = mid
        else:
            hi = mid
    agg = {}
    for s in seeds:
        progs = gen_workload(random.Random(s), horizon, {k: v * lo for k, v in rates.items()}, P, n_hp, P_obs,
                             sigma, MODELS[model])
        for name, kw in variants.items():
            r = simulate(model, progs=progs, **kw)
            for k, v in r.items():
                agg.setdefault(name, {}).setdefault(k, 0.0)
                agg[name][k] += v / len(seeds)
    return agg
