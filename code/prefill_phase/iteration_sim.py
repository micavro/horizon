"""Iteration-level model of one continuous-batching replica (vLLM V1 style chunked prefill) to find where
program-priority prefill scheduling inside the engine pays off.

Premise: a perfect KV tier (no recomputation). Every prefill is *brand-new, uncacheable* tokens: tool outputs,
fetched pages, file dumps, map-reduce chunks.

Step-time model per iteration (calibrated on our A6000 b8 logs for Llama-3.1-8B):
  t = w + sum_decoders kv * ctx_d + sum_chunks c * (a + b * (prefix + c/2))
  - w: weight-read time of a decode step (MoE: grows with the number of distinct experts the batch touches)
  - kv: KV read time per context token per decoding sequence
  - a, b: prefill cost per token, with b the attention term growing with position
  Llama-8B: w=21 ms, kv=0.17 ms/1k tok, a=1/6500 s, b=2.5e-9 s/tok^2 -> 5.6k tok/s at 9.5k position,
  4.6k tok/s at 25k (matches the b8 busy-time regressions: 5.8k Copilot, 4.6k TraceLab).

Policies (all decode-first, budget 8192 tokens per iteration, like vLLM V1):
  fcfs        prefill chunks in arrival order (vLLM default)
  proxy_prio  admission into the engine in program-priority order under the KV budget; inside the engine FCFS
              (this is what an external proxy such as Aiolos can do)
  prio_chunk  the iteration's prefill budget goes to prefills in program-priority order
  prio_gate   prio_chunk + pause a prefill v while the higher-priority decoders H would lose more than v loses:
              |H| * T_p(v) > max_{h in H} T_d(h)   (T_p: v's remaining prefill time, T_d: h's remaining decode time)
Priority = least remaining program GPU work (oracle; Stage SJP approximates it).
"""
from __future__ import annotations

import dataclasses
import heapq
import itertools
import random

MODELS = {
    # w_ms(batch) handled in step_time; kv in s per token per sequence; a, b prefill coefficients
    'llama8b': dict(w=0.021, kv=0.17e-6, a=1 / 6500, b=2.5e-9, kv_cap=131072, moe=False),
    # Qwen3-30B-A3B TP2: expert-weight reads grow with batch; prefill ~1.3x 8B at short context (3.3B active,
    # 2 GPUs, MoE kernel efficiency ~0.5); attention 0.8x (48 layers x 32 heads, split over TP2).
    'qwen30b_a3b_tp2': dict(w=None, kv=0.064e-6, a=1 / 8500, b=2.0e-9, kv_cap=270000, moe=True),
}
BUDGET = 8192


def moe_weight_time(batch: int) -> float:
    distinct = 128 * (1 - (120 / 128) ** max(batch, 1))
    params = 1.3e9 + 29e9 * distinct / 128
    return params * 2 / (2 * 768e9)


@dataclasses.dataclass
class Call:
    prog: 'Prog'
    p_rem: int
    prefix: int
    n_rem: int
    arrival: float
    admitted: bool = False
    seq: int = 0


@dataclasses.dataclass
class Prog:
    pid: int
    cls: str
    steps: list            # list of (P_new, n_out, tool_after)
    arrival: float
    i: int = 0
    ctx: int = 0
    done: float = -1.0
    tool_launch_lat: list = dataclasses.field(default_factory=list)

    def remaining_work(self, m) -> float:
        w = 0.0
        ctx = self.ctx
        for P, n, _ in self.steps[self.i:]:
            w += P * (m['a'] + m['b'] * (ctx + P / 2)) + n * (m['kv'] * ctx + 0.004)
            ctx += P + n
        return w


def make_programs(rng, horizon, rate_hp, rate_lp, P, n_hp, n_lp, steps_hp=(6, 12), steps_lp=(3, 5),
                  p_hp=(300, 2000), tool_hp=(0.5, 3.0), tool_lp=(2.0, 10.0)):
    progs = []
    pid = itertools.count()
    for cls, rate in (('hp', rate_hp), ('lp', rate_lp)):
        t = 0.0
        while True:
            t += rng.expovariate(rate)
            if t > horizon:
                break
            if cls == 'hp':
                k = rng.randint(*steps_hp)
                steps = [(rng.randint(*p_hp), max(1, int(rng.uniform(0.6, 1.4) * n_hp)), rng.uniform(*tool_hp))
                         for _ in range(k)]
            else:
                k = rng.randint(*steps_lp)
                steps = [(int(rng.uniform(0.75, 1.25) * P), max(1, int(rng.uniform(0.6, 1.4) * n_lp)),
                          rng.uniform(*tool_lp)) for _ in range(k)]
            steps[0] = (steps[0][0] + 2000, steps[0][1], steps[0][2])      # system + task prompt
            steps[-1] = (steps[-1][0], steps[-1][1], 0.0)
            progs.append(Prog(next(pid), cls, steps, t))
    return progs


def simulate(model: str, policy: str, progs: list[Prog]) -> dict:
    m = MODELS[model]
    progs = [dataclasses.replace(p, i=0, ctx=0, done=-1.0, tool_launch_lat=[]) for p in progs]
    events = [(p.arrival, 0, p.pid) for p in progs]          # (time, kind, pid): program's next call ready
    heapq.heapify(events)
    byid = {p.pid: p for p in progs}
    waiting: list[Call] = []
    running: list[Call] = []
    seq = itertools.count()
    t = 0.0
    ready_time = {}
    k_sum = 0.0
    k_n = 0
    busy = 0.0
    while events or waiting or running:
        if not waiting and not running:
            t = max(t, events[0][0])
        while events and events[0][0] <= t:
            tt, _, pid = heapq.heappop(events)
            p = byid[pid]
            P, n, _ = p.steps[p.i]
            waiting.append(Call(p, P, p.ctx, n, tt, seq=next(seq)))
            ready_time[pid] = tt
        prio = lambda c: c.prog.remaining_work(m)
        # admission under the KV budget
        used = sum(c.prefix + (c.prog.steps[c.prog.i][0] - c.p_rem) + (c.prog.steps[c.prog.i][1] - c.n_rem)
                   for c in running)
        order = sorted(waiting, key=prio) if policy != 'fcfs' else sorted(waiting, key=lambda c: c.seq)
        for c in order:
            need = c.prefix + c.p_rem + c.n_rem
            if used + need <= m['kv_cap'] or not running:
                running.append(c)
                waiting.remove(c)
                used += need
            elif policy == 'fcfs':
                break
        decoders = [c for c in running if c.p_rem == 0]
        prefills = [c for c in running if c.p_rem > 0]
        if policy in ('fcfs', 'proxy_prio'):
            prefills.sort(key=lambda c: c.seq)
        else:
            prefills.sort(key=prio)
        if policy == 'prio_gate' and prefills:
            # per-decoder remaining decode time at a decode-only step; per-prefill remaining prefill time
            base = (moe_weight_time(len(decoders)) if m['moe'] else m['w']) + sum(m['kv'] * (d.prefix + d.prog.steps[d.prog.i][0]) for d in decoders)
            keep = []
            for v in prefills:
                pv = prio(v)
                H = [d for d in decoders if prio(d) < pv]
                Tp = v.p_rem * (m['a'] + m['b'] * (v.prefix + v.p_rem / 2))
                Td = max((d.n_rem * base for d in H), default=0.0)
                if H and len(H) * Tp > Td:
                    continue                      # paused this iteration (zero waste: done chunks stay)
                keep.append(v)
            prefills = keep
        budget = BUDGET - len(decoders)
        chunks = []
        for v in prefills:
            if budget <= 0:
                break
            c = min(v.p_rem, budget)
            chunks.append((v, c))
            budget -= c
        if not decoders and not chunks:
            # everything paused or nothing runnable: advance to next event
            if events:
                t = max(t, events[0][0])
                continue
            # pathological: force the first prefill
            v = prefills[0] if prefills else [c for c in running if c.p_rem > 0][0]
            chunks = [(v, min(v.p_rem, BUDGET))]
        w = moe_weight_time(len(decoders)) if m['moe'] else m['w']
        step = w + sum(m['kv'] * (d.prefix + d.prog.steps[d.prog.i][0]) for d in decoders)
        for v, c in chunks:
            done_before = v.prog.steps[v.prog.i][0] - v.p_rem
            step += c * (m['a'] + m['b'] * (v.prefix + done_before + c / 2))
        if any(v.prog.cls == 'lp' for v, _ in chunks):
            k_sum += sum(1 for d in decoders if d.prog.cls == 'hp')
            k_n += 1
        busy += step
        t += step
        for v, c in chunks:
            v.p_rem -= c
        finished = []
        for d in decoders:
            d.n_rem -= 1
            if d.n_rem == 0:
                finished.append(d)
        for d in finished:
            running.remove(d)
            p = d.prog
            P, n, tool = p.steps[p.i]
            p.ctx += P + n
            p.tool_launch_lat.append(t - ready_time[p.pid])
            p.i += 1
            if p.i == len(p.steps):
                p.done = t
            else:
                heapq.heappush(events, (t + tool, 0, p.pid))
    out = {}
    for cls in ('hp', 'lp', 'all'):
        sel = [p for p in progs if cls == 'all' or p.cls == cls]
        if sel:
            out[cls] = sum(p.done - p.arrival for p in sel) / len(sel)
    lat = [x for p in progs if p.cls == 'hp' for x in p.tool_launch_lat]
    out['hp_step_latency'] = sum(lat) / len(lat) if lat else 0.0
    out['k_mean'] = k_sum / k_n if k_n else 0.0
    out['util'] = busy / max(p.done for p in progs)
    return out


def run_point(model, P, n_hp, n_lp, rate_hp, rate_lp, horizon=600, seeds=(1, 2)):
    res = {pol: {'all': 0, 'hp': 0, 'lp': 0, 'hp_step_latency': 0, 'k_mean': 0, 'util': 0} for pol in ('fcfs', 'proxy_prio', 'prio_chunk', 'prio_gate')}
    for s in seeds:
        progs = make_programs(random.Random(s), horizon, rate_hp, rate_lp, P, n_hp, n_lp)
        for pol in res:
            r = simulate(model, pol, progs)
            for k in res[pol]:
                res[pol][k] += r.get(k, 0) / len(seeds)
    return res


if __name__ == '__main__':
    import json
    import sys
    model = sys.argv[1] if len(sys.argv) > 1 else 'llama8b'
    print(json.dumps(run_point(model, 32000, 30, 200, 0.10, 0.02), indent=1))
