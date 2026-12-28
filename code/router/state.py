"""ClusterState: everything the router knows, built only from requests, responses (usage) and /metrics.

No aiohttp here: policies and tests drive it directly. One ClusterState per router process; all mutation happens on
the event loop thread (no locks).

Chains ('tips'). A tip is the newest prefix of a (program, branch) chain: where it lives, its tokens, when it went
idle. A new call of the same chain measures the tool gap (liveness learner) and counts a migration if it moves.
Audit counters (router-stats.json): migrations, spills (a new branch of a program placed away from the replica that
holds its parent prefix), ping-pong (a chain going A -> B -> A on consecutive calls), hit-prediction error."""
from __future__ import annotations

import itertools
import time
from collections import deque
from dataclasses import dataclass, field

from cost_model import Calib, CallView, CostModel, Inflight, Replica
from prefix_index import Liveness, PrefixIndex, ResidencyModel, chain_hashes, extend_hash
import v8_core

_ids = itertools.count()


@dataclass
class CallInfo:
    cid: str
    prog: str | None
    branch: str
    messages: list
    structured: bool
    t_arrival: float
    hashes: list = field(default_factory=list)
    cum_chars: list = field(default_factory=list)
    L: float = 0.0                    # prompt tokens (estimate until the response)
    match_msgs: list = field(default_factory=list)
    match_tok: list = field(default_factory=list)
    match_t: list = field(default_factory=list)
    hhat: list = field(default_factory=list)       # expected cached tokens per replica (rho-discounted)
    best: int | None = None           # replica holding the longest match (None: no match anywhere)
    new_tokens: int = 0               # tokens appended since the longest known prefix (replica-independent)
    keys: list = field(default_factory=list)
    m: float = 0.0
    # filled at dispatch
    replica: int | None = None
    u: float = 0.0
    pf: float = 0.0
    kind: str = ''                    # cold | stay | migrate | spill | colocate | new
    info: dict = field(default_factory=dict)
    _had_tip: bool = False
    _prev_tip_idle: float | None = None
    _t_dispatch: float = 0.0

    @property
    def unit(self) -> str:
        return self.prog if self.prog is not None else 'r:' + self.cid

    @property
    def tip_key(self):
        return (self.prog, self.branch) if self.prog is not None else None

    def view(self) -> CallView:
        return CallView(unit=self.unit, L=self.L, keys=self.keys, m=self.m)


@dataclass
class Tip:
    replica: int
    tokens: int
    t_idle: float | None              # None while a call of the chain is in flight
    history: deque = field(default_factory=lambda: deque(maxlen=3))
    inflight: int = 0
    growth: int = 0                   # v12 E3: tokens the chain added on its last call (new prompt tokens + reply)
    w: float = float('inf')           # v12 E3: phase index W of its last call (priority of its next one)


class ClusterState:
    def __init__(self, n_replicas: int, calib: Calib | None = None, discipline: str = 'srpt',
                 max_index_entries: int = 1 << 18, clock=time.monotonic, unified: bool = False):
        self.R = int(n_replicas)
        self.clock = clock
        self.calib = calib or Calib()
        self.replicas = [Replica(i) for i in range(self.R)]
        self.index = PrefixIndex(self.R, max_index_entries)
        self.rho = ResidencyModel(self.R)
        self.live = Liveness()
        self.model = CostModel(self.calib, discipline, unified=unified)
        # v12 (policy horizon_mr_u): the engine's E3 inputs, learned from router observations with the same primitive
        self.unified = bool(unified)
        self.gap_res = v8_core.Residual()                  # tool gaps (ms) of chain continuations
        self.prog_done: set = set()                        # finish notices (client --send-finished)
        self._arrivals: deque = deque(maxlen=64)           # recent call arrival timestamps (for lambda_r)
        self._e3_key = None
        self._e3: list = []
        self.tips: dict = {}
        self.prog_last_out: dict = {}
        self._chars = 0.0
        self._toks = 0.0
        self.counters = {'calls': 0, 'completed': 0, 'errors': 0, 'cancelled': 0, 'cold': 0, 'stay': 0,
                         'migrations': 0, 'spills': 0, 'colocated_branches': 0, 'pingpong': 0,
                         'new_tokens_dropped': 0, 'per_replica': [0] * self.R}
        self.hit_abs_err = 0.0
        self.hit_rel_err = 0.0
        self.hit_n = 0
        self.overhead_ms: deque = deque(maxlen=20000)
        self._version = 0                 # bumped on every state change (memo key for warm_at_risk)
        self._warm_key = None
        self._warm: list = []
        self._units_cache: dict = {}

    # --- estimates ----------------------------------------------------------------------------------------------
    def tokens_per_char(self) -> float:
        return self._toks / self._chars if self._chars > 0 else 0.3    # prior only until the first response

    def new_call(self, body: dict, prog: str | None, branch: str = '', now: float | None = None) -> CallInfo:
        now = self.clock() if now is None else now
        msgs = body.get('messages') or []
        c = CallInfo(cid=f'c{next(_ids)}', prog=prog, branch=branch or '', messages=msgs,
                     structured=body.get('response_format') is not None, t_arrival=now)
        c.hashes, c.cum_chars = chain_hashes(msgs)
        tpc = self.tokens_per_char()
        c.L = max(1.0, (c.cum_chars[-1] if c.cum_chars else 0) * tpc)
        c.match_msgs, c.match_tok, c.match_t, c.hhat = [], [], [], []
        for r in range(self.R):
            n, tok, t_last = self.index.match(r, c.hashes)
            c.match_msgs.append(n)
            c.match_tok.append(min(tok, c.L))
            c.match_t.append(t_last)
            gap = (now - t_last) if t_last is not None else 0.0
            c.hhat.append(c.match_tok[-1] * (self.rho.rho(r, gap) if tok > 0 else 0.0))
        mx = max(c.match_msgs) if c.match_msgs else 0
        if mx > 0:
            cands = [r for r in range(self.R) if c.match_msgs[r] == mx]
            c.best = max(cands, key=lambda r: (c.match_t[r] or 0.0))
            c.new_tokens = int(max(0.0, c.L - c.match_tok[c.best]))
        else:
            c.best, c.new_tokens = None, int(c.L)
        c.keys = v8_core.out_keys(c.structured, max(1, c.new_tokens), self.prog_last_out.get(prog))
        c.m = self.model.pools.mean_residual(c.keys, 0.0)
        if self.unified:
            self._arrivals.append(now)
            self._note_programs(body, prog, c.L)
        return c

    def replica_arrival_rate(self, now: float) -> float:
        """Online per-replica call arrival rate lambda_r (calls/s) from the recent arrival window (0 on cold start)."""
        n = len(self._arrivals)
        if n < 4:
            return 0.0
        span = now - self._arrivals[0]
        if span <= 0.1:
            return 0.0
        return (n - 1) / (span * self.R)

    def _note_programs(self, body: dict, prog: str | None, L: float) -> None:
        """v12: finish notices (client --send-finished: vllm_xargs.aiolos_finished_progs) end a program's residency
        claim on every replica."""
        xargs = body.get('vllm_xargs') if isinstance(body, dict) else None
        for p in ((xargs or {}).get('aiolos_finished_progs') or ()) if isinstance(xargs, dict) else ():
            p = str(p)
            if p not in self.prog_done:
                self.prog_done.add(p)
                self._version += 1
        if prog is not None:
            self.prog_done.discard(prog)

    def _e3_split(self, now: float) -> tuple[list, list]:
        """v12 E3 per replica, the engine's concurrent-residency model (memoised until the next state change / tick):
        D_act[r] = footprints (prompt + expected reply, fork prefix shared) of the calls in flight on r;
        idle[r]  = (idle age g, tokens L, residency weight w, last growth d, continuation l) of each idle program's
                   largest chain tip on r. The resident part of an idle program is w L; within a horizon H it returns
                   with probability l(g) P(G <= g + H | G > g) and then reloads (1 - w) L and grows by d."""
        key = (now, self._version)
        if self._e3_key == key:
            return self._e3
        pools, n_min = self.model.pools, 5
        D_act = [0.0] * self.R
        idle = [[] for _ in range(self.R)]
        busy: set = set()
        for r, rep in enumerate(self.replicas):
            groups: dict = {}
            for x in rep.calls.values():
                groups.setdefault(x.unit, []).append(x)
            for unit, xs in groups.items():
                D_act[r] += v8_core.program_footprint([(x.L, x.u, 0.0, pools.mean_residual(x.keys, 0.0)) for x in xs])
                busy.add((unit, r))
        best: dict = {}
        for (prog, _br), t in self.tips.items():
            if t.t_idle is None or prog is None or (prog, t.replica) in busy or prog in self.prog_done:
                continue
            kk = (prog, t.replica)
            if t.tokens > best.get(kk, (0, 0.0, 0, 0.0))[0]:
                best[kk] = (t.tokens, now - t.t_idle, t.growth, t.w)
        ages = sorted(v[1] for v in best.values())
        for (prog, r), (tok, g, d, wq) in best.items():
            w = v8_core.residency_weight(self.gap_res, g, self.calib.restore * tok, n_min)
            idle[r].append((g, float(tok), w, float(d), self.live.prob(g, ages), wq, prog))
        self._e3_key, self._e3 = key, (D_act, idle)
        return D_act, idle

    def e3_demand(self, now: float) -> list:
        """Resident E3 demand per replica now: in-flight footprints + residency-weighted idle prefixes."""
        D_act, idle = self._e3_split(now)
        return [d + sum(it_[2] * it_[1] for it_ in it) for d, it in zip(D_act, idle)]

    def e3_inputs(self, c: CallInfo, r: int, now: float) -> tuple:
        """(D_r(H_c), need_r(c), K_r) with the engine's E3: resident demand on r plus the idle programs expected back
        within c's own horizon H_c = p_r(c) + m_c t_d (its call duration on r). need: c's new tokens + reply when its
        program is already in flight on r, else its prompt + reply minus its own resident idle prefix there."""
        rep = self.replicas[r]
        D_act, idle = self._e3_split(now)
        u = self.uncached(c, r)
        H = self.calib.prefill(u, c.L) + c.m * self.units(r, now)[1]     # c's horizon = its phase index W on r
        gap = self.gap_res
        D = D_act[r]
        for g, L, w, d, l, wq, prog_q in idle[r]:
            D += w * L
            if prog_q != c.prog and wq < H and l > 0.0 and gap.n > 0 and gap._t:  # only other chains served before c compete for KV
                D += l * v8_core.cond_done(gap, g * v8_core.MS, (g + H) * v8_core.MS) * ((1.0 - w) * L + d)
        if any(x.unit == c.unit for x in rep.calls.values()):
            need = u + c.m
        else:
            need = c.L + c.m
            tip = self.tips.get(c.tip_key) if c.tip_key is not None else None
            if tip is not None and tip.replica == r and tip.t_idle is not None:
                need -= v8_core.residency_weight(gap, now - tip.t_idle, self.calib.restore * tip.tokens, 5) \
                    * tip.tokens
            need = max(u + c.m, need)
        return D, max(0.0, need), float(rep.capacity_tokens or 0.0)

    def uncached(self, c: CallInfo, r: int) -> float:
        return max(0.0, c.L - c.hhat[r])

    def warm_at_risk(self, r: int, now: float) -> float:
        """A_r: tokens of idle chains on r, weighted by residency survival and by the chance they are continued.
        Computed for all replicas at once and memoised until the next state change or clock tick."""
        key = (now, self._version)
        if self._warm_key != key:
            idle = sorted(now - t.t_idle for t in self.tips.values() if t.t_idle is not None)
            tot = [0.0] * self.R
            if idle:
                for t in self.tips.values():
                    if t.t_idle is not None:
                        g = now - t.t_idle
                        tot[t.replica] += t.tokens * self.rho.rho(t.replica, g) * self.live.prob(g, idle)
            self._warm_key, self._warm = key, tot
        return self._warm[r]

    def units(self, r: int, now: float) -> tuple:
        """model.units(replica r, now), memoised until the next state change or clock tick."""
        key = (now, self._version)
        hit = self._units_cache.get(r)
        if hit is None or hit[0] != key:
            hit = self._units_cache[r] = (key, self.model.units(self.replicas[r], now))
        return hit[1]

    def own_work(self, c: CallInfo, now: float) -> list:
        """Phase work W of c's program on every replica (0 where it has nothing in flight)."""
        out = []
        for r, rep in enumerate(self.replicas):
            if any(x.unit == c.unit for x in rep.calls.values()):
                out.append(self.units(r, now)[0][c.unit].W)
            else:
                out.append(0.0)
        return out

    def delta_j(self, c: CallInfo, r: int, now: float, own_work: list | None = None) -> tuple[float, dict]:
        ow = own_work if own_work is not None else self.own_work(c, now)
        elsewhere = max([w for i, w in enumerate(ow) if i != r], default=0.0)
        if self.unified:
            return self.model.delta_j(self.replicas[r], c.view(), self.uncached(c, r), now, 0.0, elsewhere,
                                      self.units(r, now), self.e3_inputs(c, r, now),
                                      arrival_rate=self.replica_arrival_rate(now))
        return self.model.delta_j(self.replicas[r], c.view(), self.uncached(c, r), now, self.warm_at_risk(r, now),
                                  elsewhere, self.units(r, now))

    def inflight_count(self, r: int) -> int:
        return len(self.replicas[r].calls)

    # --- lifecycle ----------------------------------------------------------------------------------------------
    def keep_new_tokens_hint(self, c: CallInfo, r: int) -> bool:
        """The client's aiolos_new_tokens hint is 'tokens since this chain's previous call': valid only where that
        prefix lives (the longest-match replica, or any replica tied with it)."""
        mx = max(c.match_msgs) if c.match_msgs else 0
        return mx > 0 and c.match_msgs[r] == mx

    def dispatch(self, c: CallInfo, r: int, now: float | None = None) -> None:
        now = self.clock() if now is None else now
        self._version += 1
        c.replica = r
        c.u = self.uncached(c, r)
        c.pf = self.calib.prefill(c.u, c.L)
        c._t_dispatch = now
        if self.unified:                                  # its phase index W on r: the priority of the chain's next call
            c._w = c.pf + c.m * self.units(r, now)[1]
        self.replicas[r].add(Inflight(cid=c.cid, unit=c.unit, L=c.L, u=c.u, pf=c.pf, t0=now, keys=c.keys), now)
        self.counters['calls'] += 1
        self.counters['per_replica'][r] += 1
        key = c.tip_key
        tip = self.tips.get(key) if key is not None else None
        if tip is not None:
            c._had_tip = True
            c._prev_tip_idle = tip.t_idle
            tip.t_idle = None
            tip.inflight += 1
            c.kind = 'migrate' if r != tip.replica else 'stay'
        else:
            c._had_tip = False
            c._prev_tip_idle = None
            siblings = c.prog is not None and any(k[0] == c.prog for k in self.tips)
            if c.best is None:
                c.kind = 'cold'
            elif siblings and r != c.best:
                c.kind = 'spill'
            elif siblings:
                c.kind = 'colocate'
            else:
                c.kind = 'new'

    def complete(self, c: CallInfo, usage: dict | None, reply: str | None, now: float | None = None) -> None:
        now = self.clock() if now is None else now
        self._version += 1
        r = c.replica
        usage = usage or {}
        pt = int(usage.get('prompt_tokens') or 0)
        out = int(usage.get('completion_tokens') or 0)
        cached = int(((usage.get('prompt_tokens_details') or {}).get('cached_tokens')) or 0)
        actual_pf = self.calib.prefill(max(0, pt - cached), pt) if pt > 0 else None
        self.replicas[r].remove(c.cid, now, actual_pf)
        self.counters['completed'] += 1
        # Commit tip, migration history, and decision-kind counters ONLY on successful backend completion (P0-2)
        key = c.tip_key
        tip = self.tips.get(key) if key is not None else None
        if tip is not None:
            if c._had_tip and c._prev_tip_idle is not None:
                self.live.add_gap(max(0.0, c._t_dispatch - c._prev_tip_idle))
                if self.unified:
                    self.gap_res.add(max(0.0, c._t_dispatch - c._prev_tip_idle) * v8_core.MS)
            if r != tip.replica:
                self.counters['migrations'] += 1
                if len(tip.history) >= 2 and tip.history[-2] == r and tip.history[-1] != r:
                    self.counters['pingpong'] += 1
            else:
                self.counters['stay'] += 1
            tip.replica = r
            tip.history.append(r)
            if c._had_tip:
                tip.inflight = max(0, tip.inflight - 1)
            if pt:
                tip.growth = max(0, int(pt + out) - int(tip.tokens))
                tip.tokens = int(pt + out)
            tip.w = getattr(c, '_w', tip.w)
            if tip.inflight == 0:
                tip.t_idle = now
        else:
            if c.kind == 'cold':
                self.counters['cold'] += 1
            elif c.kind == 'spill':
                self.counters['spills'] += 1
            elif c.kind == 'colocate':
                self.counters['colocated_branches'] += 1
            if key is not None:
                t = self.tips[key] = Tip(replica=r, tokens=int(pt + out if pt else c.L), t_idle=now)
                t.w = getattr(c, '_w', t.w)
                t.history.append(r)
                t.inflight = 0
        if pt > 0:
            chars = c.cum_chars[-1] if c.cum_chars else 0
            if chars > 0:
                self._chars += chars
                self._toks += pt
            # hit prediction audit and residency learning (only where something was matched)
            self.hit_abs_err += abs(c.hhat[r] - cached)
            self.hit_rel_err += abs(c.hhat[r] - cached) / pt
            self.hit_n += 1
            if c.match_tok[r] > 0 and c.match_t[r] is not None:
                self.rho.observe(r, c.t_arrival - c.match_t[r], cached / max(1.0, min(c.match_tok[r], pt)))
            # exact token counts for this prompt's prefixes and for prompt + reply
            chars = c.cum_chars[-1] if c.cum_chars else 1
            toks = [pt * cc / max(1, chars) for cc in c.cum_chars]
            exact = [False] * len(toks)
            if toks:
                toks[-1], exact[-1] = pt, True
            self.index.insert(r, c.hashes, toks, now, exact)
            if reply is not None and c.hashes:
                rh = extend_hash(c.hashes[-1], {'role': 'assistant', 'content': reply})
                self.index.insert(r, [rh], [pt + out], now, [True])
        if out > 0 or pt > 0:
            self.model.pools.observe(c.keys, out)
            if c.prog is not None:
                self.prog_last_out[c.prog] = out

    def abort(self, c: CallInfo, now: float | None = None, error: bool = False) -> None:
        now = self.clock() if now is None else now
        self._version += 1
        if c.replica is not None:
            self.replicas[c.replica].remove(c.cid, now, None)
        self.counters['errors' if error else 'cancelled'] += 1
        # Roll back tip inflight only if this call incremented an already-existing tip (zero phantom cache/tips)
        if c._had_tip and c.tip_key is not None:
            tip = self.tips.get(c.tip_key)
            if tip is not None:
                tip.inflight = max(0, tip.inflight - 1)
                if tip.inflight == 0:
                    tip.t_idle = c._prev_tip_idle if c._prev_tip_idle is not None else now

    def _tip_idle(self, c: CallInfo, now: float, tokens: int | None) -> None:
        key = c.tip_key
        tip = self.tips.get(key) if key is not None else None
        if tip is None:
            return
        tip.inflight = max(0, tip.inflight - 1)
        if tokens:
            tip.tokens = int(tokens)
        if tip.inflight == 0:
            tip.t_idle = now

    def refit(self, now: float | None = None) -> None:
        """Censored in-flight decodes into the residual pools, then refit (the engine does the same every ~1 s)."""
        now = self.clock() if now is None else now
        items = []
        for rep in self.replicas:
            items += self.model.ages(rep, now)
        self.model.pools.set_inflight(items)
        self.model.pools.fit()
        if self.unified:
            self.gap_res.set_censored([(now - t.t_idle) * v8_core.MS for t in self.tips.values()
                                       if t.t_idle is not None])
            self.gap_res.fit()
        self._version += 1

    def apply_metrics(self, r: int, m: dict) -> None:
        rep = self.replicas[r]
        changed = False
        if m.get('capacity_tokens') and rep.capacity_tokens != float(m['capacity_tokens']):
            rep.capacity_tokens = float(m['capacity_tokens'])
            changed = True
        for k in ('kv_usage', 'num_running', 'num_waiting'):
            if k in m and getattr(rep, k) != m[k]:
                setattr(rep, k, m[k])
                changed = True
        if changed:
            self._version += 1

    def stats(self) -> dict:
        oh = sorted(self.overhead_ms)

        def q(p):
            return round(oh[min(len(oh) - 1, int(p * len(oh)))], 3) if oh else None
        n = max(1, self.hit_n)
        return {**self.counters, 'R': self.R, 'discipline': self.model.discipline,
                'hit_mae_tokens': round(self.hit_abs_err / n, 2), 'hit_mae_ratio': round(self.hit_rel_err / n, 4),
                'hit_n': self.hit_n, 'tokens_per_char': round(self.tokens_per_char(), 4),
                'overhead_ms_p50': q(0.5), 'overhead_ms_p99': q(0.99),
                'inflight': [len(r.calls) for r in self.replicas],
                'capacity_tokens': [r.capacity_tokens for r in self.replicas],
                'tips': len(self.tips)}


def parse_metrics(text: str) -> dict:
    """The few vLLM 0.30 Prometheus series the router uses (first sample of each)."""
    import re
    out = {}
    for key, name in (('kv_usage', 'vllm:kv_cache_usage_perc'), ('num_running', 'vllm:num_requests_running'),
                      ('num_waiting', 'vllm:num_requests_waiting')):
        m = re.search(r'^' + re.escape(name) + r'(?:\{[^}]*\})?\s+([0-9.eE+-]+)', text, re.M)
        if m:
            out[key] = float(m.group(1))
    m = re.search(r'^vllm:cache_config_info\{([^}]*)\}', text, re.M)
    if m:
        labels = dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))
        cap = labels.get('kv_cache_size_tokens')
        if cap and cap.isdigit():
            out['capacity_tokens'] = int(cap)
        elif labels.get('num_gpu_blocks', '').isdigit() and labels.get('block_size', '').isdigit():
            out['capacity_tokens'] = int(labels['num_gpu_blocks']) * int(labels['block_size'])
        if labels.get('kv_offloading_size') not in (None, 'None'):
            out['kv_offloading_size'] = labels['kv_offloading_size']
    return out
