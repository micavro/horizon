"""Block-level simulator of vLLM 0.30's KV path, for the Price 2' (resident-first) mechanism check (round 19).

Models exactly the mechanics the round-19 forensics identified, nothing else:
  * a block pool with an LRU free queue; freed blocks keep their prefix hash and stay reusable until a new
    allocation pops them from the queue head (BlockPool.get_new_blocks); a request frees its blocks tail-first;
  * RUNNING requests are scheduled before WAITING; a running prefill is chunked under the per-step token budget and
    allocates blocks per chunk (allocate_slots); a decode allocates one block every block_size tokens;
  * when a running request cannot get a block, the last running request is preempted (recompute preemption:
    its blocks are freed with their hashes, it re-enters WAITING at the front) and WAITING is skipped that step;
  * a waiting request is admitted only if its whole uncached prompt fits (scheduler_reserve_full_isl) and the
    waiting loop stops at the first request that does not fit; admission touches its cached prefix (pins it);
  * the step time follows the asus04 Llama-3.1-8B calibration (calibration_llama8b.env).
Workload: swe-style loops (a growing context, a few hundred new tokens per turn, short tool gaps) plus a Poisson
stream of cold requests. Policies share the waiting order (ascending uncached prefill, as v8's phase index does for
single-call programs); 'kv2' adds v8_core.resident_first_holds. Price 1 is not modelled (isolates Price 2').

This is a mechanism check, not a JCT predictor (program_sim.py is the end-to-end simulator; round 9/10 showed
simulators misjudge hold-intensive policies).
"""
from __future__ import annotations

import random
import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine_hook'))
import v8_core  # noqa: E402

BLOCK = 16


@dataclass
class Call:
    rid: str
    prog: str | None           # swe program id, None for cold requests
    hashes: list               # prefix hashes of the prompt's full blocks
    prompt: int
    out: int
    arrival: float
    blocks: list = field(default_factory=list)
    computed: int = 0
    generated: int = 0
    hit: int = -1              # cached tokens at admission
    hit_at_arrival: int = 0
    admitted: float = -1.0
    held_since: float | None = None
    held_s: float = 0.0        # time actually held by Price 2' (sum of held steps)
    done: float = -1.0


class Pool:
    def __init__(self, n_blocks: int):
        self.free = OrderedDict((i, None) for i in range(n_blocks))   # LRU: first = next to be reused
        self.hash_of: dict[int, object] = {}
        self.block_of: dict[object, int] = {}
        self.ref = [0] * n_blocks

    def cached_prefix(self, hashes: list) -> list:
        out = []
        for h in hashes:
            b = self.block_of.get(h)
            if b is None:
                break
            out.append(b)
        return out

    def at_risk(self, hashes: list) -> int:
        return BLOCK * sum(1 for b in self.cached_prefix(hashes) if self.ref[b] == 0)

    def touch(self, blocks: list) -> None:
        for b in blocks:
            if self.ref[b] == 0:
                self.free.pop(b, None)
            self.ref[b] += 1

    def take(self, n: int) -> list:
        out = []
        for _ in range(n):
            b, _ = self.free.popitem(last=False)
            h = self.hash_of.pop(b, None)
            if h is not None:
                self.block_of.pop(h, None)          # eviction of a cached prefix block
            self.ref[b] = 1
            out.append(b)
        return out

    def release(self, blocks: list, hashes: list) -> None:
        for i, b in enumerate(blocks):              # register hashes of full prompt/context blocks
            if i < len(hashes) and hashes[i] not in self.block_of:
                self.hash_of[b] = hashes[i]
                self.block_of[hashes[i]] = b
        for b in reversed(blocks):                  # tail-first: the last blocks are evicted first
            self.ref[b] -= 1
            if self.ref[b] == 0:
                self.free[b] = None


def simulate(policy: str, seed: int = 0, horizon_s: float = 600.0, hbm_tokens: int = 209488, n_swe: int = 14,
             cold_rate: float = 0.25, cold_prompt=(2000, 16000), cold_out: int = 150, swe_ctx0: int = 12000,
             swe_new: int = 600, swe_out: int = 70, swe_turns: int = 40, tool_gap: float = 0.5,
             budget: int = 8192, s_per_tok: float = 0.000151699, step_base: float = 0.02261,
             step_per_seq: float = 0.000507, max_seqs: int = 256) -> dict:
    rnd = random.Random(seed)
    pool = Pool(hbm_tokens // BLOCK)
    n_blocks = hbm_tokens // BLOCK
    kv_at_arrival: list = []           # active-KV fraction (vLLM kv_cache_usage) when a swe turn arrives
    waiting: list[Call] = []
    running: list[Call] = []
    finished: list[Call] = []
    swe_state = {f'S{i}': {'ctx': swe_ctx0 + rnd.randint(0, 8000), 'turn': 0, 'next': rnd.uniform(0, 20.0)}
                 for i in range(n_swe)}
    next_cold = rnd.expovariate(cold_rate)
    t, n_cold, max_hold = 0.0, 0, 0.0
    stats = {'holds': 0, 'protect_steps': 0, 'preemptions': 0, 'preempted_tokens': 0}
    computed_total = 0

    def swe_call(p: str) -> Call:
        st = swe_state[p]
        st['turn'] += 1
        prompt = st['ctx'] + swe_new
        hashes = [(p, i) for i in range(prompt // BLOCK)]
        return Call(f"{p}t{st['turn']}", p, hashes, prompt, swe_out, t)

    while t < horizon_s or waiting or running:
        # arrivals
        if t < horizon_s:
            while next_cold <= t:
                n_cold += 1
                prompt = rnd.randint(*cold_prompt)
                waiting.append(Call(f'c{n_cold}', None, [(f'c{n_cold}', i) for i in range(prompt // BLOCK)], prompt,
                                    cold_out, t))
                next_cold += rnd.expovariate(cold_rate)
            for p, st in swe_state.items():
                if st['next'] is not None and st['next'] <= t and st['turn'] < swe_turns:
                    c = swe_call(p)
                    c.hit_at_arrival = BLOCK * len(pool.cached_prefix(c.hashes))
                    kv_at_arrival.append(1 - len(pool.free) / n_blocks)
                    waiting.append(c)
                    st['next'] = None
        # order: ascending uncached prefill (v8 phase index for single-call programs)
        def need(c: Call) -> int:
            return c.prompt - BLOCK * len(pool.cached_prefix(c.hashes))
        waiting.sort(key=lambda c: (need(c), c.arrival))
        held: set = set()
        if policy in ('kv2', 'kv2_wait_only', 'kv2_run_only'):
            decoders = [c for c in running if c.computed >= c.prompt]
            W = [(c.rid, pool.at_risk(c.hashes), need(c)) for c in waiting]
            rent = {c.rid: (t - c.held_since) for c in waiting + running if c.held_since is not None}
            step_s = step_base + step_per_seq * max(1, len(decoders))
            prot, held, _ = v8_core.resident_first_holds(
                W, [c.rid for c in running if c.computed < c.prompt], len(decoders), len(pool.free) * BLOCK,
                s_per_tok, step_s, rent, False)
            run_ids = {c.rid for c in running}
            if policy == 'kv2_wait_only':            # structural ablation: never pause in-flight prefills
                held = held - run_ids
            elif policy == 'kv2_run_only':           # structural ablation: never delay waiting admissions
                held = held & run_ids
            if prot:
                stats['protect_steps'] += 1
            stats['holds'] += len(held)
            for c in waiting + running:
                if c.rid in held and c.held_since is None:
                    c.held_since = t
        # schedule RUNNING first
        tok_budget, prefill_tok, preempted = budget, 0, False

        def make_room(c: Call, n_blocks: int) -> bool:
            nonlocal preempted
            while n_blocks > len(pool.free):
                victim = running[-1]
                running.remove(victim)
                pool.release(victim.blocks, victim.hashes)     # freed with hashes: its prefix stays cached
                stats['preempted_tokens'] += victim.computed + victim.generated
                victim.blocks, victim.computed, victim.generated = [], 0, 0
                stats['preemptions'] += 1
                waiting.insert(0, victim)
                preempted = True
                if victim is c:
                    return False
            return True
        for c in list(running):
            if c not in running or c.rid in held or tok_budget <= 0:
                continue
            if c.computed < c.prompt:
                n = min(c.prompt - c.computed, tok_budget)
                need_blocks = max(0, -(-(c.computed + n) // BLOCK) - len(c.blocks))
                if not make_room(c, need_blocks):
                    continue
                c.blocks += pool.take(need_blocks)
                c.computed += n
                tok_budget -= n
                prefill_tok += n
                computed_total += n
                if c.computed >= c.prompt:
                    c.held_since = None
            else:
                tok_budget -= 1
                if (c.prompt + c.generated) % BLOCK == 0:
                    if not make_room(c, 1):
                        continue
                    c.blocks += pool.take(1)
                c.generated += 1
        # then WAITING (vLLM skips it in a step that preempted)
        for c in ([] if preempted else list(waiting)):
            if c.rid in held:
                continue
            if tok_budget <= 0 or len(running) >= max_seqs:
                break
            cached = pool.cached_prefix(c.hashes)
            uncached_blocks = -(-c.prompt // BLOCK) - len(cached)
            free_after_touch = len(pool.free) - sum(1 for b in cached if pool.ref[b] == 0)
            if uncached_blocks > free_after_touch:
                break                                # full-ISL check fails: the waiting loop stops here
            pool.touch(cached)
            c.blocks = list(cached)
            c.hit = BLOCK * len(cached)
            c.computed = c.hit
            c.admitted = t
            c.held_since = None
            waiting.remove(c)
            running.append(c)
            n = min(c.prompt - c.computed, tok_budget)
            if n > 0:
                need_blocks = -(-(c.computed + n) // BLOCK) - len(c.blocks)
                c.blocks += pool.take(max(0, need_blocks))
                c.computed += n
                tok_budget -= n
                prefill_tok += n
                computed_total += n
        # finish
        for c in list(running):
            if c.computed >= c.prompt and c.generated >= c.out:
                running.remove(c)
                pool.release(c.blocks, c.hashes + ([(c.prog, i) for i in range(len(c.hashes),
                                                                                 (c.prompt + c.out) // BLOCK)]
                                                    if c.prog else []))
                c.done = t
                finished.append(c)
                if c.prog:
                    st = swe_state[c.prog]
                    st['ctx'] = c.prompt + c.out
                    st['next'] = t + tool_gap
        n_dec = sum(1 for c in running if c.computed >= c.prompt)
        dt = step_base + step_per_seq * max(1, n_dec) + s_per_tok * prefill_tok
        for c in waiting + running:
            if c.rid in held:
                c.held_s += dt
                max_hold = max(max_hold, c.held_s)
        t += dt
        if t > 20 * horizon_s:
            break                                    # deadlock guard for the test (never reached)
    swe = [c for c in finished if c.prog and c.hit_at_arrival >= 0.8 * (c.prompt - swe_new)]
    cold = [c for c in finished if not c.prog]
    lat = lambda cs: sum(c.done - c.arrival for c in cs) / max(1, len(cs))
    return {
        'retention': sum(c.hit >= 0.8 * (c.prompt - swe_new) for c in swe) / max(1, len(swe)),
        'lost_while_waiting': sum(c.hit < 0.8 * (c.prompt - swe_new) for c in swe) / max(1, len(swe)),
        'swe_calls': len(swe), 'swe_latency_s': lat([c for c in finished if c.prog]), 'cold_latency_s': lat(cold),
        'cold_done': len(cold), 'cold_arrived': n_cold, 'unfinished': len(waiting) + len(running),
        'recompute_tokens': sum(max(0, (c.prompt - swe_new) - c.hit) for c in finished if c.prog),
        'max_hold_s': max_hold, 'computed_tokens': computed_total,
        'kv_at_swe_arrival_mean': sum(kv_at_arrival) / max(1, len(kv_at_arrival)),
        'kv_at_swe_arrival_ge80': sum(k >= 0.8 for k in kv_at_arrival) / max(1, len(kv_at_arrival)), 'hold_bound_s': s_per_tok * hbm_tokens, 'end_s': t, **stats}


if __name__ == '__main__':
    for rate in (0.15, 0.25, 0.35):
        for pol in ('v8', 'kv2', 'kv2_wait_only', 'kv2_run_only'):
            r = simulate(pol, cold_rate=rate)
            print(f"cold rate {rate:.2f} {pol:4s} retention {r['retention']:.2f} lost-while-waiting "
                  f"{r['lost_while_waiting']:.2f} swe lat {r['swe_latency_s']:6.1f}s cold lat {r['cold_latency_s']:6.1f}s "
                  f"kv@swe {r['kv_at_swe_arrival_mean']:.2f} (>=0.8: {r['kv_at_swe_arrival_ge80']:.2f}) "
                  f"recompute {r['recompute_tokens']/1e6:5.2f}M computed {r['computed_tokens']/1e6:5.2f}M preempt {r['preemptions']} unfinished {r['unfinished']} max hold "
                  f"{r['max_hold_s']:.1f}s (bound {r['hold_bound_s']:.1f}s) end {r['end_s']:.0f}s")
