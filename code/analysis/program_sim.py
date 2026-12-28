"""Trace-driven single-engine simulator for program-aware scheduling (round 7, v8 design).

Replays the program DAGs of a recorded run (default: its fcfs arm) at their recorded arrival times through a model
of one vLLM engine, running the DEPLOYED decision code:
  v7 ranks      workloads/online_predictor.py (OnlinePredictor / RequestPredictor), learned online in sim time
  v7 gates      engine_hook/prio_gate.py gate_decision + order_waiting, views built as PrioGateMixin._view does
                (rem_out = max(1, pred_out - generated))
  v8            engine_hook/v8_core.py (censoring-aware residual pools, phase index, one-step hold, KV admission)
Engine model (per iteration): running requests first (decodes 1 token, partial prefills continue), then waiting
requests in queue order (admitted only if the whole uncached prompt fits in free + evictable KV, vLLM 0.30's
scheduler_reserve_full_isl; no admissions in a step that preempted); token budget 8192, <= 64 sequences; step = base + per_seq * decodes + s_per_tok * prefill
tokens (+ CPU->GPU load time). KV: a GPU token pool (engine-log size) holding running contexts and an LRU prefix
cache of finished calls' contexts (a call whose prompt extends `prefix_of` hits it); admission evicts LRU unpinned
entries, decode growth that does not fit preempts the most recently admitted request (vLLM FCFS victim; recompute
with prefix-cache reuse of its freed blocks). OFFLOAD: evicted entries go to a CPU LRU tier and are re-loaded at PCIe
cost instead of recomputed.
Usage: python program_sim.py <run_dir> [--model qwen|llama8b] [--offload GB] [--arms a,b,...] [--json out]
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import statistics
import sys
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'engine_hook'))
sys.path.insert(0, str(HERE.parent / 'workloads'))
import prio_gate  # noqa: E402
import v8_core  # noqa: E402
from online_predictor import OnlinePredictor, RequestPredictor  # noqa: E402

# Engine step model: step = base + per_seq * decodes + per_kv * context tokens of the running batch
#                          + sum over prefill chunks (c tokens at context position pos) of pf_a * c + pf_q * c * (pos + c/2)
# pf_a / pf_q: least squares on the idle probe's 2k-32k prefill times (attention makes later chunks costlier:
# Qwen 13.5k tok/s at 2k but 8.0k at 32k). spt (linear) is kept for the work estimates of oracle arms / v8 index.
# base / per_seq / spt: idle-engine probe calibration (ab/calibration*.env, also what the deployed v7 gate uses).
# per_kv: decode attention streams every running context's KV from HBM each step, which the 512-token probe never
# sees: kv_bytes / (eff x 768 GB/s x GPUs) -- Qwen3-30B-A3B TP2 1.07e-7 s/token (eff 0.6), Llama-3.1-8B TP1
# 1.7e-7 s/token (eff 1.0; 1.0e-7 / 1.7e-7 / 2.84e-7 swept against the five real Llama fcfs runs, 1.7e-7 gives a
# mean log error ~0). Validated sim-vs-real fcfs mean JCT: -33%..+43% per run. `cal` = the deployed gate constants.
MODELS = {
    'qwen': dict(base=0.0079, per_seq=0.00093, per_kv=1.07e-07, spt=0.0000833, pf_a=5.204e-05, pf_q=4.419e-09,
                 kv=264368, kv_bytes=98304, out_reuse=False,
                 cal=dict(base=0.0079, per_seq=0.00093, spt=0.0000833)),
    'llama8b': dict(base=0.02261, per_seq=0.000507, per_kv=1.7e-07, spt=0.000151699, pf_a=1.273e-04,
                    pf_q=6.513e-09, kv=209488, kv_bytes=131072, out_reuse=True,
                    cal=dict(base=0.02261, per_seq=0.000507, spt=0.000151699)),
}
BUDGET, MAX_SEQS, PCIE_BPS = 8192, 64, 20e9
ORACLE_DEC_S = 0.001         # oracle arms only: server time charged per output token

# name -> (order, gate, program-level units, kv guard, v8 residuals feed the v7 gate)
ARMS = {
    'fcfs': ('fcfs', 'none', True, False, False),
    'prog_ord_only': ('v7prog', 'none', True, False, False),
    'prog_gate_ord': ('v7prog', 'horizon', True, False, False),
    'prog_ord_tele': ('v7prog', 'telescope', True, False, False),
    'req_gate_ord': ('v7req', 'sprint2', False, False, False),
    'req_ord_only': ('v7req', 'none', False, False, False),
    'prog_gate_ord_resid': ('v7prog', 'horizon', True, False, True),      # Bug-1 fix only
    'prog_ord_tele_resid': ('v7prog', 'telescope', True, False, True),
    'v8_ord': ('phase', 'none', True, False, False),
    'v8': ('phase', 'v8', True, False, False),
    'v8_kv': ('phase', 'v8', True, True, False),
    'v8_prog7_ord': ('v7prog', 'v8', True, False, False),
    'v8h': ('phase', 'horizon_v8', True, False, False),     # horizon exchange on v8 inputs, margin 1
    'v8h_kv': ('phase', 'horizon_v8', True, True, False),
    'v8s': ('phase', 'sprint2_v8', True, False, False),
    'req_gate_ord_resid': ('v7req', 'sprint2', False, False, True),
    'v8s_fut': ('phase_fut', 'sprint2_v8', True, False, False),
    'v8s_kvp': ('phase', 'sprint2_v8', True, 'growth', False),     # + expected-growth KV admission
    'v8h_m2': ('phase', 'horizon_v8_m2', True, False, False),       # horizon on W with v7's 2x priority margin
    'v8sW': ('phaseW', 'sprint2_v8', True, False, False),           # waiting order by the full W_P (= gate index)
    'v8_ordW': ('phaseW', 'none', True, False, False),
    'v8sWr': ('phaseWr', 'sprint2_v8', True, False, False),         # per-request W (no program grouping) in order
    'v8sGr': ('phase', 'sprint2_v8r', True, False, False),          # gate priority per request (own W), units = requests
    'v8sM': ('phaseM', 'sprint2_v8', True, False, False),           # order by marginal server time (prefill + decode)
    'v8_ordM': ('phaseM', 'none', True, False, False),
    'v8_ord_kvp': ('phase', 'none', True, 'growth', False),   # + censoring-aware future program work
    'v8_ord_fut': ('phase_fut', 'none', True, False, False),
    # Autellix (engine_hook/baselines.py AutellixMixin semantics; K=8, beta=10): Q0 and displacement in AX_VARIANTS
    'autellix': ('autellix', 'none', True, False, False),
    'autellix_q4': ('autellix', 'none', True, False, False),
    'autellix_q16': ('autellix', 'none', True, False, False),
    'autellix_nopreempt': ('autellix', 'none', True, False, False),
    'autellix_q16_nopreempt': ('autellix', 'none', True, False, False),
    # vLLM PR #65283 (--priority-prefill-budget-cap): hold strictly lower-priority prefills while a higher-priority
    # request awaits its first N output tokens; no preemption. External priority feed in PR_VARIANTS.
    'pr65283_req_n16': ('v7req', 'pr65283', False, False, False),
    'pr65283_req_n64': ('v7req', 'pr65283', False, False, False),
    'pr65283_req_inf': ('v7req', 'pr65283', False, False, False),
    'pr65283_plas_n16': ('autellix', 'pr65283', True, False, False),
    'srpt_oracle': ('srpt', 'none', True, False, False),
    'phase_oracle': ('phase_true', 'none', True, False, False),
}


AX_VARIANTS = {'autellix': (1.0, True), 'autellix_q4': (4.0, True), 'autellix_q16': (16.0, True),
               'autellix_nopreempt': (1.0, False), 'autellix_q16_nopreempt': (16.0, False)}
AX_VARIANTS['pr65283_plas_n16'] = (1.0, False)        # PLAS priority feed, no slot displacement
AX_K, AX_BETA = 8, 10.0
PR_QUANTIZE = True        # faithful to the deployed client; False reproduces the pre-round-9 sim (float ranks)
PR_VARIANTS = {'pr65283_req_n16': ('req', 16), 'pr65283_req_n64': ('req', 64), 'pr65283_req_inf': ('req', math.inf),
               'pr65283_plas_n16': ('plas', 16)}


def ax_queue(service, q0):
    i, hi = 1, q0
    while i < AX_K and service >= hi:
        i += 1
        hi *= 2
    return i


def load_programs(path: Path) -> list[dict]:
    progs = []
    with open(path) as fh:
        lines = fh.readlines()
    for line in lines:
        p = json.loads(line)
        if p.get('status') != 'ok':
            continue
        ok = {n['node_id'] for n in p['nodes'] if n.get('status', 'ok') == 'ok' and n.get('end_s') is not None
              and (n['kind'] != 'llm' or n.get('prompt_tokens'))}
        nodes = {}
        for n in p['nodes']:
            if n['node_id'] not in ok:
                continue
            d = {'id': n['node_id'], 'kind': n['kind'], 'parents': [x for x in n['parents'] if x in ok]}
            if n['kind'] == 'llm':
                nt = n.get('new_tokens')            # 0 is a real value (prompt extends a cached prefix), not "unknown"
                d.update(prompt=int(n['prompt_tokens']),
                         new=min(int(n['prompt_tokens']), int(nt if nt is not None else n['prompt_tokens'])),
                         out=max(1, int(n.get('output_tokens') or 1)), structured=bool(n.get('structured')),
                         prefix_of=n.get('prefix_of') if n.get('prefix_of') in ok else None)
            else:
                d['dur'] = max(0.0, float(n['end_s']) - float(n['start_s']))
            nodes[d['id']] = d
        progs.append({'pid': p['program_id'], 'cls': p['workload'], 'arr': float(p.get('arrival_abs_s', 0.0)),
                      'nodes': nodes})
    progs.sort(key=lambda q: q['arr'])
    return progs


class PrefixCache:
    """vLLM-like content-addressed prefix cache, modelled as chains: an entry holds only the tokens it adds to its
    parent's context. `defs` remembers every entry ever created (its content identity), so recomputing an evicted
    prefix recreates the SAME entries (vLLM block hashes deduplicate) instead of a second copy. A lookup matches from
    the root and stops at the first missing entry (longest-prefix match). GPU entries are LRU-evictable when unpinned;
    with a CPU tier they move there instead of being dropped."""

    def __init__(self, cpu_cap):
        self.ent = {}                      # present: key -> [tok, tot, parent, pins, tier, out]
        self.defs = {}                     # ever created: key -> (tok, tot, parent, out)
        self.gpu = OrderedDict()           # LRU order of GPU-resident keys
        self.cpu = OrderedDict()
        self.gpu_tok = 0
        self.cpu_tok = 0
        self.cpu_cap = cpu_cap

    def chain(self, key):
        """Root-first list of keys whose contents precede and include `key` (from the registry)."""
        out = []
        while key is not None and key in self.defs:
            out.append(key)
            key = self.defs[key][2]
        return out[::-1]

    def match(self, key, cap):
        """(tokens, cpu tokens, used keys) of the present prefix along key's chain, from the root, cut at cap."""
        used, tok, cpu = [], 0, 0
        if cap <= 0:
            return 0, 0, []
        for k in self.chain(key):
            e = self.ent.get(k)
            if e is None or tok >= cap:
                break
            take = min(e[0], cap - tok)
            used.append(k)
            tok += take
            if e[4] == 'cpu':
                cpu += take
        return tok, cpu, used

    def restore(self, key, upto):
        """Recreate (as GPU entries) the missing entries of key's chain that start before `upto` tokens: the request
        recomputed that content. Returns the tokens recreated."""
        made, pos = 0, 0
        for k in self.chain(key):
            if pos >= upto:
                break
            tok, tot, parent, out = self.defs[k]
            if k not in self.ent:
                self.ent[k] = [tok, tot, parent, 0, 'gpu', out]
                self.gpu[k] = None
                self.gpu_tok += tok
                made += tok
            pos += tok
        return made

    def put(self, key, tot, parent, base_tok, out=0):
        """Cache a finished (or preempted) request's own blocks: `base_tok` tokens of its content belong to the parent
        chain (the reusable prefix), the rest is new."""
        if key in self.ent:
            self.drop(key)
        if parent not in self.defs:
            parent, base_tok = None, 0
        tok = max(0, tot - base_tok)
        self.defs[key] = (tok, tot, parent, out)
        self.ent[key] = [tok, tot, parent, 0, 'gpu', out]
        self.gpu[key] = None
        self.gpu_tok += tok

    def drop(self, key):
        e = self.ent.pop(key)
        if e[4] == 'gpu':
            self.gpu.pop(key, None)
            self.gpu_tok -= e[0]
        else:
            self.cpu.pop(key, None)
            self.cpu_tok -= e[0]

    def pin(self, pth, d):
        for k in pth:
            if k in self.ent:
                self.ent[k][3] += d

    def touch(self, pth):
        for k in reversed(pth):
            if k in self.gpu:
                self.gpu.move_to_end(k)

    def evict_one(self):
        for k in self.gpu:
            e = self.ent[k]
            if e[3] == 0:
                del self.gpu[k]
                self.gpu_tok -= e[0]
                if self.cpu_cap:
                    e[4] = 'cpu'
                    self.cpu[k] = None
                    self.cpu_tok += e[0]
                    while self.cpu_tok > self.cpu_cap:
                        old = next((x for x in self.cpu if self.ent[x][3] == 0), None)
                        if old is None:
                            break
                        del self.cpu[old]
                        self.cpu_tok -= self.ent.pop(old)[0]
                else:
                    del self.ent[k]
                return True
        return False

    def load(self, pth):
        """Move the CPU-resident entries of a path back to GPU (caller made room); returns tokens moved."""
        moved = 0
        for k in pth:
            e = self.ent[k]
            if e[4] == 'cpu':
                self.cpu.pop(k)
                self.cpu_tok -= e[0]
                e[4] = 'gpu'
                self.gpu[k] = None
                self.gpu_tok += e[0]
                moved += e[0]
        return moved

    def unpinned_gpu(self):
        return sum(self.ent[k][0] for k in self.gpu if self.ent[k][3] == 0)


class Req:
    __slots__ = ('p', 'n', 'rid', 'p_rem', 'gen', 'kv', 'hit_key', 'hit_tok', 'path', 'started', 't_ready',
                 'rank', 'pred_out', 'keys', 'prompt_now', 'cap', 'ax')

    def __init__(self, p, n, rid, t):
        self.p, self.n, self.rid, self.t_ready = p, n, rid, t
        self.p_rem, self.gen, self.kv, self.hit_key, self.hit_tok, self.path, self.started = 0, 0, 0, None, 0, [], False
        self.rank, self.pred_out, self.keys = None, 64.0, []
        self.prompt_now = n['prompt']
        self.cap = 0                       # reusable prefix length of its parent chain (content identity)
        self.ax = None                     # Autellix call state [service at arrival, queue, quanta, model_time, wait]


class Sim:
    def __init__(self, progs, model, arm, offload_gb=0.0):
        self.m = MODELS[model]
        self.order, self.gate, self.prog_units, self.kv_guard, self.resid_v7 = ARMS[arm]
        self.arm = arm
        self.progs = [dict(p, left=len(p['nodes']), done=None, npar={k: len(v['parents']) for k, v in p['nodes'].items()},
                           kids={k: [] for k in p['nodes']}, work_true=0.0, att_true=0.0, last_out=None)
                      for p in progs]
        for p in self.progs:
            for k, v in p['nodes'].items():
                for par in v['parents']:
                    p['kids'][par].append(k)
            p['work_true'] = sum(n['new'] * self.m['spt'] + n['out'] * ORACLE_DEC_S
                                 for n in p['nodes'].values() if n['kind'] == 'llm')
        self.cache = PrefixCache(offload_gb * 1e9 / self.m['kv_bytes'] if offload_gb else 0)
        self.used_run = 0                 # tokens owned by running requests beyond their pinned prefix chain
        self.waiting: list[Req] = []
        self.running: list[Req] = []
        self.ev = []
        self.now = 0.0
        self.seq = 0
        self.rid = 0
        self.pred = OnlinePredictor() if self.order == 'v7prog' else None
        self.rpred = RequestPredictor() if self.order == 'v7req' else None
        self.pools = v8_core.ResidualPools()
        self.ppools = v8_core.ResidualPools(default=0.0)   # program total work (ms), censored at attained work
        self.last_fit = -1.0
        self.stats = dict(steps=0, held_steps=0, preempt=0, computed=0, hit=0, cpu_hit=0, kv_waits=0,
                          displacements=0, demotions=0, promotions=0)
        if self.order == 'autellix':
            self.ax_q0, self.ax_disp = AX_VARIANTS[arm]
            self.ax_pt = {}
        if self.gate == 'pr65283':
            self.pr_feed, self.pr_n = PR_VARIANTS[arm]
            self.pr_wait_hold = {}            # rid -> steps the waiting holder was not admitted
        self.arr_hist = []
        self.call_lat = []                # (new tokens, output tokens, ready -> done seconds) per LLM call                # programs entering decode per step (last 256 steps): lambda of the hold rule

    # ---------------- DAG -----------------
    def push(self, t, kind, obj):
        self.seq += 1
        heapq.heappush(self.ev, (t, self.seq, kind, obj))

    def ready(self, p, nid):
        n = p['nodes'][nid]
        if n['kind'] != 'llm':
            self.push(self.now + n['dur'], 'tool', (p, nid))
            return
        self.rid += 1
        r = Req(p, n, f'{p["pid"]}/{nid}/{self.rid}', self.now)
        if self.pred is not None:
            r.rank, r.pred_out = self.pred.predict(p['pid'], n['structured'], n['new'], call_id=nid)
        elif self.rpred is not None:
            r.rank, r.pred_out = self.rpred.predict(n['structured'], n['new'])
        r.keys = v8_core.out_keys(n['structured'], n['new'], p['last_out'])
        if self.order == 'autellix':
            pd = self.ax_pt.setdefault(p['pid'], {'service': 0.0, 'wait': 0.0})
            q = ax_queue(pd['service'], self.ax_q0)
            r.ax = [pd['service'], q, self.ax_q0 * 2 ** (q - 1), 0.0, 0.0]
        self.waiting.append(r)

    def node_done(self, p, nid):
        p['left'] -= 1
        for c in p['kids'][nid]:
            p['npar'][c] -= 1
            if p['npar'][c] == 0:
                self.ready(p, c)
        if p['left'] == 0:
            p['done'] = self.now
            self.ppools.observe([], 1000 * p['att_true'])
            if self.pred is not None:
                self.pred.observe_program_end(p['pid'])

    def call_done(self, r: Req):
        p, n = r.p, r.n
        if self.pred is not None:
            self.pred.observe_call(p['pid'], n['out'], call_id=n['id'])
        elif self.rpred is not None:
            self.rpred.observe(n['structured'], n['new'], n['out'])
        self.pools.observe(r.keys, n['out'])
        self.call_lat.append((n['new'], n['out'], self.now - r.t_ready))
        if r.ax is not None:                                # Alg. 1 line 4 (+ wait for anti-starvation)
            pd = self.ax_pt[p['pid']]
            pd['service'] = max(pd['service'], r.ax[0] + r.ax[3])
            pd['wait'] += r.ax[4]
        p['last_out'] = n['out']
        p['att_true'] += n['new'] * self.m['spt'] + n['out'] * ORACLE_DEC_S
        self.release(r)
        k, cap = self.reuse(r)
        if k is not None:
            self.cache.restore(k, cap)                  # recomputed ancestors become cached again (same content)
        self.cache.put((p['pid'], n['id']), n['prompt'] + n['out'], k, cap, n['out'])
        self.make_room(0)
        self.node_done(p, n['id'])

    # ---------------- KV -----------------
    def free(self):
        return self.m['kv'] - self.used_run - self.cache.gpu_tok

    def make_room(self, need):
        while self.free() < need:
            if not self.cache.evict_one():
                return False
        return True

    def release(self, r):
        self.used_run -= r.kv
        self.cache.pin(r.path, -1)
        r.kv, r.path = 0, []

    def reuse(self, r):
        """(parent key, reusable prefix length) of a call: its prefix_of chain, cut at the message-level common
        prefix (client hint); with a template that rewrites the previous turn, reuse ends at that turn's prompt."""
        x = r.n['prefix_of']
        k = (r.p['pid'], x) if x is not None else None
        if k is None or k not in self.cache.defs:
            return None, 0
        cap = r.prompt_now - r.n['new']
        if not self.m['out_reuse']:
            d = self.cache.defs[k]
            cap = min(cap, d[1] - d[3])
        return k, max(0, min(cap, r.prompt_now - 1))

    def lookup(self, r):
        """(hit tokens, cpu tokens, key, path) for a request about to be (re)admitted."""
        own = (r.p['pid'], r.n['id'], 'pre')
        if own in self.cache.defs:                      # its own blocks freed by a preemption (recompute reuses them)
            tok, cpu, used = self.cache.match(own, r.prompt_now + r.gen - 1)
            if tok > 0:
                return tok, cpu, own, used
        k, cap = self.reuse(r)
        if k is not None:
            tok, cpu, used = self.cache.match(k, cap)
            if tok > 0:
                return tok, cpu, k, used
        return 0, 0, None, []

    def potential_prefill(self, r):
        if r.started:
            return r.p_rem
        return r.prompt_now + r.gen - self.lookup(r)[0]

    # ---------------- decisions -----------------
    def ax_tick(self):
        """Demotion, anti-starvation, queue-ordered running set and displacement (AutellixMixin._ax_tick/_reorder)."""
        for r in self.running + self.waiting:
            c = r.ax
            if c[2] <= 0 and c[1] < AX_K:
                c[1] += 1
                c[2] = self.ax_q0 * 2 ** (c[1] - 1)
                self.stats['demotions'] += 1
            pd = self.ax_pt[r.p['pid']]
            svc = pd['service'] + c[3]
            if svc > 0 and (pd['wait'] + c[4]) / svc >= AX_BETA and c[1] > 1:
                c[1], c[2], c[3], c[4] = 1, self.ax_q0, 0.0, 0.0
                self.stats['promotions'] += 1
        self.waiting.sort(key=lambda r: (r.ax[1], r.t_ready))
        self.running.sort(key=lambda r: (r.ax[1], r.t_ready))           # running[-1] = vLLM priority victim
        if not self.ax_disp or not self.waiting:
            return
        better = [r.ax[1] for r in self.waiting]
        i = 0
        while i < len(better) and self.running:
            if MAX_SEQS - len(self.running) > i:
                i += 1
                continue
            if self.running[-1].ax[1] <= better[i]:
                break
            self.preempt(self.running[-1])
            self.waiting.sort(key=lambda r: (r.ax[1], r.t_ready))
            self.stats['displacements'] += 1

    def ax_after(self, dt, decoders, chunks):
        sched = {id(r) for r in decoders} | {id(r) for r, _ in chunks}
        for r in self.running + self.waiting:
            if r.ax is None:
                continue
            if id(r) in sched:
                r.ax[3] += dt
                r.ax[2] -= dt
            else:
                r.ax[4] += dt
        for r in decoders + [r for r, _ in chunks]:          # calls that finished this step were charged too
            if r.ax is not None and id(r) in sched and r not in self.running and r not in self.waiting:
                pass

    def order_waiting(self):
        if self.order == 'autellix':
            self.ax_tick()
            return
        if self.order == 'fcfs' or len(self.waiting) < 2:
            return
        if self.order in ('v7prog', 'v7req'):
            self.waiting = prio_gate.order_waiting(self.waiting, lambda r: r.rank,
                                                   lambda r: r.p['pid'] if self.prog_units else None)
            return
        key = {}
        if self.order == 'phaseM':
            self.refit()
            ks = {}
            for r in self.running + self.waiting:
                pid = r.p['pid']
                ctx = r.prompt_now + r.gen
                ks[pid] = ks.get(pid, 0.0) + (self.potential_prefill(r) * self.m['spt']
                                              + self.pools.mean_residual(r.keys, r.gen)
                                              * (self.m['per_seq'] + self.m['per_kv'] * ctx))
            self.waiting.sort(key=lambda r: (ks[r.p['pid']], r.t_ready))
            return
        if self.order in ('phaseW', 'phaseWr'):
            self.refit()
            decs = [r for r in self.running if r.p_rem == 0]
            st = self.step_s(len(decs))
            if self.order == 'phaseW':
                pr = v8_core.phase_remaining([self.v8view(r) for r in self.running + self.waiting], self.pools,
                                             self.m['spt'], st)
                kf = lambda r: pr[r.p['pid']]
            else:
                kf = lambda r: (self.potential_prefill(r) * self.m['spt']
                                + self.pools.mean_residual(r.keys, r.gen) * st)
            ks = {id(r): kf(r) for r in self.waiting}
            self.waiting.sort(key=lambda r: (ks[id(r)], r.t_ready))
            return
        if self.order == 'srpt':
            for r in self.waiting:
                key[r.p['pid']] = r.p['work_true'] - r.p['att_true']
        else:
            if self.order == 'phase_fut':
                self.refit()
            for r in self.running + self.waiting:
                pid = r.p['pid']
                if pid not in key and self.order == 'phase_fut':
                    key[pid] = self.future(r.p)
                key[pid] = key.get(pid, 0.0) + self.potential_prefill(r) * self.m['spt']
                if self.order == 'phase_true':
                    key[pid] += (r.n['out'] - r.gen) * ORACLE_DEC_S
        self.waiting.sort(key=lambda r: (key.get(r.p['pid'], 0.0), r.t_ready))

    def step_s(self, b):
        """Decode-step estimate used by v8 decisions: calibrated base/per-seq plus the KV term on the live batch."""
        ctx = sum(r.prompt_now + r.gen - r.p_rem for r in self.running)
        return self.m['base'] + self.m['per_seq'] * max(1, b) + self.m['per_kv'] * ctx

    def step_s_v7(self, b):
        c = self.m['cal']
        return c['base'] + c['per_seq'] * max(1, b)

    def prio(self, r):
        """External vLLM priority. The real client sends int(round(rank * 1000)) (--native-priority-scale 1000):
        calls whose predicted work differs by < 1 ms share a priority and never hold each other."""
        if self.pr_feed == 'plas':
            return r.ax[1]
        return int(round(r.rank * 1000)) if PR_QUANTIZE else r.rank

    def held_pr65283(self, prefill_reqs):
        """PR #65283: holders = running requests with < N output tokens, plus the highest-priority waiting request
        that fits (free slot + KV for its whole sequence) for at most N steps without admission. Strictly
        lower-priority prefills (running chunks and waiting admissions) are withheld; decodes never."""
        hp = [self.prio(r) for r in self.running if r.gen < self.pr_n]
        if self.waiting and len(self.running) < MAX_SEQS:
            w = min(self.waiting, key=lambda r: (self.prio(r), r.t_ready))
            hit = self.lookup(w)[0]
            if w.prompt_now + w.gen - hit <= self.free() + self.cache.unpinned_gpu():
                k = self.pr_wait_hold.get(w.rid, 0)
                if k < self.pr_n:
                    self.pr_wait_hold[w.rid] = k + 1
                    hp.append(self.prio(w))
        if not hp:
            return set()
        fp = min(hp)
        out = set()
        for r in prefill_reqs:
            if self.prio(r) > fp and (r.started or r.prompt_now + r.gen - self.lookup(r)[0] > 1):
                out.add(r.rid)
        return out

    def held(self, decoders, prefill_reqs):
        if self.gate == 'pr65283':
            return self.held_pr65283(prefill_reqs)
        if self.gate == 'none' or not decoders:
            return set()
        st = self.step_s(len(decoders))
        if self.gate not in ('v8', 'horizon_v8', 'sprint2_v8', 'horizon_v8_m2', 'sprint2_v8r'):
            st = self.step_s_v7(len(decoders))
        if self.gate == 'v8':
            self.refit()
            lam = sum(self.arr_hist) / len(self.arr_hist) if self.arr_hist else 0.0
            return v8_core.hold_decision([self.v8view(r) for r in prefill_reqs], [self.v8view(r) for r in decoders],
                                         self.pools, st, self.m['spt'], BUDGET, lam)
        if self.gate == 'sprint2_v8r':
            self.refit()

            def rv(r, is_dec):
                pf = 0 if is_dec else self.potential_prefill(r)
                rem = self.pools.mean_residual(r.keys, r.gen)
                return prio_gate.View(r.rid, pf * self.m['spt'] + rem * st, pf, rem, None, None)
            return prio_gate.gate_decision([rv(r, False) for r in prefill_reqs], [rv(r, True) for r in decoders],
                                           st, self.m['spt'], 1.0, 0.0, 1.0, 'sprint2', None, False, BUDGET)
        if self.gate in ('horizon_v8', 'sprint2_v8', 'horizon_v8_m2'):
            self.refit()
            allv = [self.v8view(r) for r in decoders] + [self.v8view(r) for r in prefill_reqs]
            pr = v8_core.phase_remaining(allv, self.pools, self.m['spt'], st)
            if self.order == 'phase_fut':
                byp = {r.p['pid']: r.p for r in decoders + prefill_reqs}
                pr = {u: w + self.future(byp[u]) for u, w in pr.items()}

            def v8v(r, is_dec):
                u = r.p['pid'] if self.prog_units else 'r:' + r.rid
                rem = self.pools.mean_residual(r.keys, r.gen)
                return prio_gate.View(r.rid, pr[u], 0 if is_dec else self.potential_prefill(r), rem,
                                      r.p['pid'] if self.prog_units else None, None)
            return prio_gate.gate_decision([v8v(r, False) for r in prefill_reqs], [v8v(r, True) for r in decoders],
                                           st, self.m['spt'], 1.0, 0.0, 2.0 if self.gate.endswith('_m2') else 1.0,
                                           self.gate.split('_')[0], None, False, BUDGET)
        if self.resid_v7:
            self.refit()

        def view(r, is_dec):
            if is_dec:
                rem = self.pools.mean_residual(r.keys, r.gen) if self.resid_v7 else \
                    max(1.0, float(int(max(1, r.pred_out))) - r.gen)
                pf = 0
            else:
                rem, pf = max(1.0, float(int(max(1, r.pred_out)))), self.potential_prefill(r)
                if not r.started and r.n['new']:
                    pf = min(pf, r.n['new'])                # engine bounds it by the client's new-token hint
            return prio_gate.View(r.rid, r.rank, pf, rem, r.p['pid'] if self.prog_units else None, None)
        return prio_gate.gate_decision([view(r, False) for r in prefill_reqs], [view(r, True) for r in decoders],
                                       st, self.m['cal']['spt'], 1.0, 0.0, 2.0, self.gate, None, False, BUDGET)

    def v8view(self, r):
        return v8_core.V8View(r.rid, r.p['pid'] if self.prog_units else None,
                              self.potential_prefill(r) if (r.p_rem > 0 or not r.started) else 0,
                              r.gen, r.keys, r.started, r.prompt_now + r.gen)

    def refit(self):
        if self.now - self.last_fit >= 1.0:
            self.pools.set_inflight((r.keys, r.gen) for r in self.running if r.p_rem == 0)
            self.pools.fit()
            if self.order == 'phase_fut':
                live = {id(r.p): r.p for r in self.running + self.waiting}
                self.ppools.set_inflight(([], 1000 * p['att_true']) for p in live.values())
                self.ppools.fit()
            self.last_fit = self.now

    def future(self, p):
        """E[remaining program work beyond what is in flight | attained], seconds (0 until a program completes)."""
        if self.ppools.pick([], 1000 * p['att_true']) is None:
            return 0.0
        return self.ppools.mean_residual([], 1000 * p['att_true']) / 1000.0

    # ---------------- engine iteration -----------------
    def iterate(self):
        self.order_waiting()
        decoders = [r for r in self.running if r.p_rem == 0]
        run_pf = [r for r in self.running if r.p_rem > 0]
        held = self.held(decoders, run_pf + self.waiting)
        if held:
            self.stats['held_steps'] += 1
        preempted = False
        if self.gate == 'pr65283' and self.pr_feed == 'req':
            self.running.sort(key=lambda r: (r.rank, r.t_ready))     # --scheduling-policy priority victim order
        while decoders and not self.make_room(len(decoders)):       # decode growth: preempt newest on shortage
            self.preempt(self.running[-1])
            preempted = True
            decoders = [r for r in self.running if r.p_rem == 0]
        budget, chunks, load_s = BUDGET, [], 0.0
        for r in self.running:
            if r.p_rem > 0 and r.rid not in held and budget > 0:
                c = min(r.p_rem, budget)
                if not self.make_room(c):
                    break
                chunks.append((r, c))
                budget -= c
        if self.kv_guard:
            self.refit()
        nseq = len(self.running)
        admitted = []
        for r in ([] if preempted else list(self.waiting)):          # vLLM V1: no admissions in a preempting step
            if budget <= 0 or nseq >= MAX_SEQS:
                break
            if r.rid in held:
                continue
            hit, cpu, key, pth = self.lookup(r)
            total = r.prompt_now + r.gen
            p_rem = total - hit
            c = min(p_rem, budget)
            if self.kv_guard == 'growth' and decoders and not r.started:
                self.refit()
                run = [(x.prompt_now + x.gen - x.p_rem,
                        (x.p_rem + self.pools.mean_residual(x.keys, 0)) if x.p_rem > 0
                        else self.pools.mean_residual(x.keys, x.gen)) for x in self.running + admitted]
                budget_tok = self.free() + self.cache.unpinned_gpu() - sum(c for _, c in chunks)
                if not v8_core.kv_growth_admits(total - hit + cpu, self.pools.mean_residual(r.keys, 0), run,
                                                budget_tok):
                    self.stats['kv_waits'] += 1
                    continue
            elif self.kv_guard and decoders:
                if v8_core.kv_admit_wait(total - hit + cpu, self.free(), self.cache.unpinned_gpu(),
                                         [self.v8view(d) for d in decoders], {d.rid: d.kv for d in decoders},
                                         self.pools, self.step_s(len(decoders)), self.m['spt'],
                                         len({w.p['pid'] for w in self.waiting})):
                    self.stats['kv_waits'] += 1
                    continue
            self.cache.pin(pth, +1)                         # pinned chain cannot be evicted while making room
            # vLLM 0.30 scheduler_reserve_full_isl (default True): admit only if the WHOLE uncached sequence fits in
            # free + evictable blocks, not just the first chunk (prevents over-admission and thrashing)
            if total - hit + cpu > self.free() + self.cache.unpinned_gpu():
                self.cache.pin(pth, -1)
                break
            if not self.make_room(c + cpu):
                self.cache.pin(pth, -1)
                break                                       # vLLM stops admitting on allocation failure
            if cpu:
                self.cache.load(pth)
                load_s += cpu * self.m['kv_bytes'] / PCIE_BPS
                self.stats['cpu_hit'] += cpu
            self.cache.touch(pth)
            r.path, r.hit_key, r.hit_tok, r.kv = pth, key, hit, 0
            self.stats['hit'] += hit
            r.p_rem, r.started = p_rem, True
            admitted.append(r)
            if p_rem > 0:
                chunks.append((r, c))
                budget -= c
            nseq += 1
        for r in admitted:
            self.waiting.remove(r)
            self.running.append(r)
        if not decoders and not chunks:
            return None
        ctx = sum(r.prompt_now + r.gen - r.p_rem for r in self.running)
        pf = sum(self.m['pf_a'] * c + self.m['pf_q'] * c * (r.prompt_now + r.gen - r.p_rem + c / 2) for r, c in chunks)
        dt = self.m['base'] + self.m['per_seq'] * len(decoders) + self.m['per_kv'] * ctx + pf + load_s
        return dt, decoders, chunks

    def preempt(self, r):
        self.stats['preempt'] += 1
        self.running.remove(r)
        computed = r.prompt_now + r.gen - r.p_rem
        self.release(r)
        k, cap = self.reuse(r)
        if computed > 0:                                    # its freed blocks stay cached (recompute reuses them)
            if k is not None:
                self.cache.restore(k, min(cap, computed))
            self.cache.put((r.p['pid'], r.n['id'], 'pre'), computed, k, min(cap, computed))
        r.started, r.p_rem = False, 0
        self.waiting.insert(0, r)

    def apply(self, decoders, chunks):
        for r, c in chunks:
            r.p_rem -= c
            r.kv += c
            self.used_run += c
            self.stats['computed'] += c
        finished = []
        for r in decoders:
            r.gen += 1
            r.kv += 1
            self.used_run += 1
            if r.gen >= r.n['out']:
                finished.append(r)
        self.arr_hist.append(len({r.p['pid'] for r, c in chunks if r.p_rem == 0 and r.n['out'] > 1}))
        if len(self.arr_hist) > 256:
            self.arr_hist.pop(0)
        for r, c in chunks:
            if r.p_rem == 0:                                # the last chunk samples the first token
                r.gen += 1
                r.kv += 1
                self.used_run += 1
                if r.gen >= r.n['out']:
                    finished.append(r)
        for r in finished:
            if r in self.running:
                self.running.remove(r)
                self.call_done(r)

    def run(self):
        for p in self.progs:
            self.push(p['arr'], 'arr', p)
        busy_until, plan = None, None
        while self.ev or self.waiting or self.running:
            if busy_until is None:
                out = self.iterate()
                if out is None:
                    if self.ev:
                        t, _, kind, obj = heapq.heappop(self.ev)
                        self.now = max(self.now, t)
                        self.handle(kind, obj)
                        continue
                    g, kv = self.gate, self.kv_guard            # idle engine, nothing pending: run the head anyway
                    self.gate, self.kv_guard = 'none', False
                    out = self.iterate()
                    self.gate, self.kv_guard = g, kv
                    if out is None:
                        raise RuntimeError(f'deadlock at {self.now}: {len(self.waiting)} waiting')
                dt, decs, chunks = out
                self.stats['steps'] += 1
                busy_until, plan = self.now + dt, (decs, chunks, dt)
            if self.ev and self.ev[0][0] <= busy_until:
                t, _, kind, obj = heapq.heappop(self.ev)
                self.now = max(self.now, t)
                self.handle(kind, obj)
                continue
            self.now = busy_until
            busy_until = None
            if self.order == 'autellix':
                self.ax_after(plan[2], plan[0], plan[1])
            self.apply(plan[0], plan[1])
        return self.result()

    def handle(self, kind, obj):
        if kind == 'arr':
            for nid, n in obj['nodes'].items():
                if not n['parents']:
                    self.ready(obj, nid)
        else:
            p, nid = obj
            self.node_done(p, nid)

    def result(self):
        jct = [p['done'] - p['arr'] for p in self.progs]
        by = {}
        for p in self.progs:
            by.setdefault(p['cls'], []).append(p['done'] - p['arr'])
        s = sorted(jct)
        return {'mean': statistics.fmean(jct), 'p50': s[len(s) // 2], 'p95': s[int(.95 * (len(s) - 1))],
                'p99': s[int(.99 * (len(s) - 1))], 'makespan': max(p['done'] for p in self.progs),
                'by_class': {c: statistics.fmean(v) for c, v in by.items()},
                'jct': {p['pid']: p['done'] - p['arr'] for p in self.progs}, **self.stats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--trace-arm', default='fcfs')
    ap.add_argument('--model', default='qwen', choices=list(MODELS))
    ap.add_argument('--offload', type=float, default=0.0, help='CPU KV tier in GB (0 = none)')
    ap.add_argument('--arms', default='fcfs,prog_ord_only,prog_gate_ord,prog_ord_tele,req_gate_ord,v8_ord,v8')
    ap.add_argument('--json', default='')
    a = ap.parse_args()
    progs = load_programs(Path(a.run_dir) / f'{a.trace_arm}.jsonl')
    res = {}
    for arm in a.arms.split(','):
        res[arm] = Sim(progs, a.model, arm, a.offload).run()
        base = res.get('fcfs', res[arm])['mean']
        r = res[arm]
        print(f'{Path(a.run_dir).name} {arm:22s} mean {r["mean"]:8.1f}s ({100 * (r["mean"] / base - 1):+6.1f}%) '
              f'p50 {r["p50"]:7.1f} p95 {r["p95"]:7.1f} held {r["held_steps"] / max(1, r["steps"]):.2f} '
              f'preempt {r["preempt"]} computedM {r["computed"] / 1e6:.2f} kvwait {r["kv_waits"]}', flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
