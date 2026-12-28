"""Offline phase diagram of KV reuse vs cache capacity, from recorded program DAGs (one ab_gate arm's JSONL).

Object model (token granularity, whole-object eviction):
  * when call p ends, its prompt+output (P_p + O_p tokens) is stored: a KEEP object of size K_p = the largest
    prefix any child c (prefix_of == p) reuses, R_c = prompt_c - aiolos_new_tokens hint_c (clamped to P_p + O_p),
    and a TAIL object (the rest: fetched documents, dropped scratch context) that is never read again;
  * when child c starts it reads R_c tokens of KEEP(p): a hit if KEEP(p) is resident, else R_c is recomputed;
    once every child of p has started, KEEP(p) is subsumed by the children's own objects and dropped;
  * one cache of capacity G+C tokens stands for GPU prefix cache + CPU tier (inclusive, as vLLM writes every
    computed block through to the tier).
W = time-averaged sum of live KEEP objects (the reuse working set that must survive tool waits / branch gaps).
Policies:
  lru        recency (vLLM native CPU tier default)
  dead_lru   finished programs first, then LRU (prog_cpu_policy.py AIOLOS_CPU_POLICY_ORDER=dead_lru)
  superseded finished programs AND context a live program has moved past (its next request on that branch no
             longer contains it: fetched documents, compacted scratch), then LRU
  prog       engine_hook/prog_cpu_policy.py dead_rank order: finished programs first, then live programs by largest
             remaining work (pred_rank sent with the program's latest call), LRU within a program
  hazard     the proposed w_P = P(return < H | idle age) * rebuild_s * max(nu, g_P) / B_P (H = 30 s; return-gap
             distribution learned online from observed reuses; g_P = 1 / predicted remaining work; nu = running mean
             of g); finished programs score 0. hazard_sup: also superseded context scores 0
  oracle     evict objects never read again first (TAILs, KEEPs of finished programs), then farthest next use
Usage: python cpu_tier_phase.py <arm.jsonl> [<arm.jsonl> ...] [--gpu-tokens 264368] [--json out.json]
"""
import argparse
import bisect
import heapq
import itertools
import json
from pathlib import Path


def build_events(path):
    progs = [json.loads(l) for l in open(path)]
    ev = []                       # (time, order, kind, payload)
    seq = itertools.count()
    w_intervals = []
    for p in progs:
        if p['status'] != 'ok':
            continue
        t0 = p.get('arrival_abs_s', 0.0)
        llm = {n['node_id']: n for n in p['nodes'] if n['kind'] == 'llm' and n.get('end_s') is not None
               and n.get('prompt_tokens')}
        kids = {}
        for n in llm.values():
            par = n.get('prefix_of')
            if par in llm:
                hint = (n.get('xargs') or {}).get('aiolos_new_tokens', n.get('new_tokens', 0)) or 0
                cap = llm[par]['prompt_tokens'] + llm[par].get('output_tokens', 0)
                kids.setdefault(par, []).append((n['node_id'], max(0, min(cap, n['prompt_tokens'] - hint))))
        end = t0 + p['end_s']
        for nid, n in llm.items():
            size = n['prompt_tokens'] + n.get('output_tokens', 0)
            k = max((r for _, r in kids.get(nid, [])), default=0)
            rank = (n.get('xargs') or {}).get('aiolos_rank', n.get('pred_rank', 0.0)) or 0.0
            next_use = min((t0 + llm[c]['start_s'] for c, _ in kids.get(nid, [])), default=None)
            heapq.heappush(ev, (t0 + n['end_s'], next(seq), 'store',
                                (p['program_id'], nid, k, size - k, len(kids.get(nid, [])), rank, next_use,
                                 [t0 + llm[c]['start_s'] for c, _ in kids.get(nid, [])])))
            for c, r in kids.get(nid, []):
                heapq.heappush(ev, (t0 + llm[c]['start_s'], next(seq), 'read', (p['program_id'], nid, r)))
                w_intervals.append((t0 + n['end_s'], t0 + llm[c]['start_s'], k))
        heapq.heappush(ev, (end, next(seq), 'end', p['program_id']))
    events = [heapq.heappop(ev) for _ in range(len(ev))]
    # time-averaged reuse working set (KEEP objects between store and their last child's read)
    span = (events[-1][0] - events[0][0]) or 1.0
    by_obj = {}
    for t, _, kind, pl in events:
        if kind == 'store' and pl[2] > 0:
            by_obj[(pl[0], pl[1])] = [t, max(pl[7]), pl[2]]
    w = sum((e - s) * k for s, e, k in by_obj.values()) / span
    active = 0.0
    for p in progs:
        if p['status'] != 'ok':
            continue
        for n in p['nodes']:
            if n['kind'] == 'llm' and n.get('end_s') is not None and n.get('prompt_tokens'):
                active += (n['end_s'] - n['start_s']) * (n['prompt_tokens'] + n.get('output_tokens', 0))
    return events, w, active / span


def simulate(events, cap, policy):
    objs = {}                     # oid -> [size, last_touch, prog, rank, next_use_list(sorted), is_tail]
    used = 0
    done = {}
    stats = {'read': 0, 'hit': 0}
    remaining_kids = {}
    superseded = set()
    nokid_tails = {}
    gaps = []                     # observed reuse gaps (read time - store time), learned online
    nu_rate = [0.0]               # running mean of g = 1 / predicted remaining work over stores
    nu_n = [0]
    t_now = [0.0]
    H = 30.0

    def p_return(age):
        # empirical P(gap <= age + H | gap > age); zero prior -> treat as likely (1.0) until 20 gaps are seen
        if len(gaps) < 20:
            return 1.0
        i = bisect.bisect_right(gaps, age)
        j = bisect.bisect_right(gaps, age + H)
        surv = len(gaps) - i
        return (j - i) / surv if surv else 0.0

    def victim():
        if policy == 'lru':
            return min(objs, key=lambda o: objs[o][1])
        if policy in ('hazard', 'hazard_sup'):
            # w_P = P(return < H | idle age) * rebuild_s * max(nu, g_P) / B_P; rebuild_s / B_P is constant here,
            # finished programs (and, for hazard_sup, superseded context) score 0; lowest score evicted first
            def score(o):
                prog = objs[o][2]
                if prog in done or (policy == 'hazard_sup' and o in superseded):
                    return (0.0, objs[o][1])
                g = 1.0 / max(objs[o][3], 1e-3)
                return (p_return(t_now[0] - objs[o][1]) * max(nu_rate[0], g), objs[o][1])
            return min(objs, key=score)
        if policy == 'superseded':        # dead programs, then context the program has moved past, then LRU
            dead = [o for o in objs if objs[o][2] in done or o in superseded]
            if dead:
                return min(dead, key=lambda o: objs[o][1])
            return min(objs, key=lambda o: objs[o][1])
        if policy == 'dead_lru':
            dead = [o for o in objs if objs[o][2] in done]
            if dead:
                return min(dead, key=lambda o: (done[objs[o][2]], objs[o][1]))
            return min(objs, key=lambda o: objs[o][1])
        if policy == 'prog':
            dead = [o for o in objs if objs[o][2] in done]
            if dead:
                return min(dead, key=lambda o: (done[objs[o][2]], objs[o][1]))
            return min(objs, key=lambda o: (-objs[o][3], objs[o][1]))
        # oracle: never-read-again first, else farthest next use
        return max(objs, key=lambda o: (objs[o][4][0] if objs[o][4] else float('inf'), -objs[o][1]))

    def make_room(size, now):
        nonlocal used
        while used + size > cap and objs:
            v = victim()
            used -= objs.pop(v)[0]

    for t, _, kind, pl in events:
        t_now[0] = t
        if kind == 'store':
            prog, nid, k, tail, nkids, rank, _, uses = pl
            nu_n[0] += 1
            nu_rate[0] += (1.0 / max(rank, 1e-3) - nu_rate[0]) / nu_n[0]
            for o, size, nu, is_tail in (((prog, nid, 'T'), tail, [], True), ((prog, nid, 'K'), k, sorted(uses), False)):
                if size <= 0 or size > cap:
                    continue
                make_room(size, t)
                objs[o] = [size, t - (1e-6 if is_tail else 0.0), prog, rank, nu, is_tail]
                used += size
            remaining_kids[(prog, nid)] = nkids
            if nkids == 0:
                nokid_tails.setdefault(prog, []).append((prog, nid, 'T'))
            for o in list(objs):          # the program's rank changes with every call: update its objects
                if objs[o][2] == prog:
                    objs[o][3] = rank
        elif kind == 'read':
            prog, nid, r = pl
            stats['read'] += r
            superseded.add((prog, nid, 'T'))  # the child's request does not contain p's tail: dropped context
            o = (prog, nid, 'K')
            if o in objs:
                bisect.insort(gaps, t - objs[o][1])
                stats['hit'] += r
                objs[o][1] = t
                if objs[o][4]:
                    objs[o][4].pop(0)
            remaining_kids[(prog, nid)] -= 1
            if remaining_kids[(prog, nid)] == 0 and o in objs:
                used -= objs.pop(o)[0]    # subsumed by the children's own context objects
        else:
            done[pl] = t
            superseded.update(nokid_tails.pop(pl, []))
    return stats['hit'] / max(1, stats['read']), stats['read']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('arms', nargs='+')
    ap.add_argument('--gpu-tokens', type=int, default=264368)
    ap.add_argument('--tier-gib', default='0,5,10,20,40,100,200')
    ap.add_argument('--effective', action='store_true',
                    help='GPU capacity for cached prefixes = gpu_tokens - time-averaged KV of in-flight calls')
    ap.add_argument('--json', default='')
    a = ap.parse_args()
    out = {}
    for path in a.arms:
        events, w, active = build_events(path)
        g_free = max(0, a.gpu_tokens - int(active)) if a.effective else a.gpu_tokens
        print(Path(path).parent.name, Path(path).stem, f'W={w:.0f} tokens, running-request KV={active:.0f} '
              f'tokens (time avg; in-flight calls incl. queued ones), GPU left for cache={g_free}', flush=True)
        rows = []
        for gib in (float(x) for x in a.tier_gib.split(',')):
            cap = g_free + int(gib * (1 << 30) / 98304)                  # Qwen3-30B-A3B: 98,304 B / token
            res = {pol: simulate(events, cap, pol) for pol in ('lru', 'dead_lru', 'superseded', 'hazard', 'hazard_sup', 'prog', 'oracle')}
            rows.append({'tier_gib': gib, 'cap_tokens': cap, 'W_over_cap': round(w / max(1, cap), 2),
                         **{f'hit_{p}': round(h, 3) for p, (h, _) in res.items()},
                         'reuse_tokens_M': round(res['lru'][1] / 1e6, 2)})
            print(Path(path).parent.name, Path(path).stem, rows[-1], flush=True)
        out[path] = {'W_tokens': round(w), 'active_tokens': round(active), 'gpu_free_tokens': g_free, 'rows': rows}
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
