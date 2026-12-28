"""Aiolos v8 core (pure Python; imported by the vLLM scheduler hook and by analysis/program_sim.py).

Principle: ONE index -- the expected remaining time of each program's current GPU phase, W_P -- drives both the
waiting order and the in-batch prefill/decode exchange (SRPT on program phases), and every uncertain quantity in it
is a conditional residual given what has been observed, learned online with right-censoring (zero prior).

  Residual        survival of a decode length Y learned from completed requests (events) and in-flight requests
                  (right-censored at their age a):  m(a) = E[Y - a | Y > a],  q(a, h) = P(Y <= a + h | Y > a).
                  Product-limit with one pseudo-observation at +infinity (never certain a decode stops) and a
                  Pareto(alpha = 2) tail past the largest observation (scale-free, finite mean): m(a) = a beyond all
                  evidence. Replaces v7's rem_out = max(1, pred_out - a) (= 1 for every overrun decode: Bug 1).
  ResidualPools   pools keyed (structured, log2 new tokens, log2 program's previous output) -> coarser -> global;
                  a query at age a uses the finest pool with >= n_min samples still AT RISK at a.
  phase index     order key: sum of the in-flight calls' remaining prefill work (the server time a program's phase
                  takes from everyone else's shared prefill budget).
  phase_remaining W_P = sum_r remaining_prefill_r * s_per_tok + max_r m(a_r) * t_d   (critical-path decode)
                  t_d = base + per_seq * decodes + per_kv * running context tokens (decode reads every KV).
  gate (default)  prio_gate.gate_decision rule 'horizon' on W (round 11, real GPU 7/7 vs sprint2): hold prefill v iff
                  for some k, units(Td <= Td_k) * Tp_v > Td_k over decodes of OTHER programs with W_Q < W_v -- the
                  cumulative exchange: holding v costs v about Td_k, running it now inflates every such program by
                  about Tp_v. Margin 1. Conservative variant 'sprint2' (only k with Td_k < Tp_v).
  hold_decision   one-step exchange with the arrival correction (kept, REJECTED offline: no gain over ordering alone,
                  because under sustained light arrivals it cannot see that postponing a heavy prefill to the end of
                  a busy period trades one program's delay for many programs' inflation).
  kv_admit_wait   KV-pressure admission (optional; mixed offline: +/-7 pts per trace, no net gain).
  kv_growth_admits expected-growth admission: admit v only if the batch's expected final KV (residuals) fits.
  kv_residency_holds  Price 2 (opt-in AIOLOS_V8_KV=1): HBM working-set admission as online ski rental (round 16).
                  vLLM's usage counts only blocks of running requests; tool-waiting programs' warm prefixes sit in the
                  free LRU queue. A cold request that needs more than the truly free HBM evicts warm prefixes E; the
                  recompute R = s_per_tok * sum_E warm delays every active program: buy = R * (1 + n_active). Holding
                  it delays only its own program: rent. Hold while accrued hold < buy, then admit. Dormant with a CPU
                  tier, when it fits, and when nothing runs.
  resident_first_holds  Price 2' (opt-in AIOLOS_V8_KV=2, round 19). Real-GPU forensics (round 19): 31-73% of
                  returning swe turns lose their prefix WHILE WAITING for admission, 0-11% during the tool gap. vLLM
                  pins a prefix only at admission and schedules RUNNING (incl. in-flight cold prefill chunks, 97-98% of
                  block allocations) before WAITING, so reordering the waiting queue cannot protect it. At-risk tokens
                  a_w = resident prefix blocks of a waiting request with ref_cnt 0 (in the LRU free queue). Protect
                  P = {w : s_per_tok * a_w > one step} (ski rental with a one-step rent): P is exempt from Price-1
                  holds, and every other prefill -- waiting or running chunked -- is held while its accrued hold <
                  buy = s_per_tok * sum_P a_w (the recompute it would put at risk). Clock resets only on admission /
                  prefill completion. Dormant with a CPU tier and when nothing can make progress.
  v12 (AIOLOS_V8_UNIFIED=1, arm v12_unified): one objective, one survival primitive, three statements E1 (critical
                  path), E2 (renewal-aware exchange, Theorem 1; reduces to the horizon gate with no renewal evidence) and
                  E3 (working-set knee for new programs, Theorem 2) -- see the section at the end of this file. It
                  replaces Fix 3, Price 2 / 2' and the rho switch for that arm only; every earlier arm is unchanged."""
from __future__ import annotations

import bisect
import math
from collections import deque
from dataclasses import dataclass, field


class Residual:
    __slots__ = ('ev', '_cens', '_dirty', '_t', '_S', '_I', '_evs', '_ces', 'tail_alpha', 'estimator', '_median', '_mean')

    def __init__(self, window: int = 4096, tail_alpha: float = 2.0, estimator: str = 'km'):
        if tail_alpha <= 1.0:
            raise ValueError(f'tail_alpha must be > 1.0 for finite mean, got {tail_alpha}')
        if estimator not in ('km', 'point', 'nocensor', 'mean'):
            raise ValueError(f'unknown estimator {estimator!r}')
        self.ev: deque[int] = deque(maxlen=window)    # completed lengths (sliding window: adapts to drift)
        self._cens: list[int] = []
        self._dirty = True
        self._t: list[float] = []                       # distinct event times
        self._S: list[float] = []                       # S(t) on [t_j, t_{j+1})
        self._I: list[float] = []                       # integral of S from t_j to infinity
        self._evs: list[int] = []
        self._ces: list[int] = []
        self.tail_alpha: float = float(tail_alpha)
        self.estimator: str = estimator
        self._median: float = float('nan')
        self._mean: float = float('nan')

    def add(self, y: float) -> None:
        self.ev.append(max(0, int(y)))
        self._dirty = True

    def set_censored(self, ages) -> None:
        if self.estimator in ('nocensor', 'point', 'mean'):
            if self._cens:
                self._cens = []
                self._dirty = True
            return
        self._cens = sorted(max(0, int(a)) for a in ages)
        self._dirty = True

    @property
    def n(self) -> int:
        return len(self.ev)

    def fit(self) -> None:
        if not self._dirty:
            return
        evs = sorted(self.ev)
        ces = [] if self.estimator in ('nocensor', 'point', 'mean') else self._cens
        self._evs, self._ces = evs, ces
        ne = len(evs)
        if ne > 0:
            mid = ne // 2
            self._median = float(evs[mid]) if ne % 2 == 1 else 0.5 * (evs[mid - 1] + evs[mid])
            self._mean = float(sum(evs)) / float(ne)
        else:
            self._median = float('nan')
            self._mean = float('nan')
        t, S = [0.0], [1.0]
        s, i = 1.0, 0
        while i < ne:
            y = evs[i]
            d = 0
            while i < ne and evs[i] == y:
                d += 1
                i += 1
            at_risk = (ne - i + d) + (len(ces) - bisect.bisect_left(ces, y)) + 1     # +1: pseudo-obs at +inf
            s *= 1.0 - d / at_risk
            if y == t[-1]:
                S[-1] = s
            else:
                t.append(float(y))
                S.append(s)
        if ces and ces[-1] > t[-1]:            # survivors beyond the last completion: S stays flat up to them
            t.append(float(ces[-1]))
            S.append(s)
        # integral from t_j to infinity: segments [t_j, t_{j+1}) plus Pareto(alpha) tail S_L * t_L / (alpha - 1)
        alpha = self.tail_alpha
        tail = S[-1] * max(t[-1], 1.0) / (alpha - 1.0)
        I = [0.0] * len(t)
        acc = tail
        for j in range(len(t) - 1, -1, -1):
            if j < len(t) - 1:
                acc += S[j] * (t[j + 1] - t[j])
            I[j] = acc
        self._t, self._S, self._I = t, S, I
        self._dirty = False

    def at_risk(self, a: float) -> int:
        """Samples known to exceed a (completed beyond a + in-flight older than a)."""
        return (len(self._evs) - bisect.bisect_right(self._evs, a)) + (len(self._ces) - bisect.bisect_right(self._ces, a))

    def survival(self, a: float) -> float:
        t = self._t
        if not t:
            return 1.0
        tl = max(t[-1], 1.0)
        if a >= tl:
            return self._S[-1] * (tl / max(a, 1e-9)) ** self.tail_alpha
        return self._S[bisect.bisect_right(t, a) - 1]

    def _tail_integral(self, a: float) -> float:
        t = self._t
        tl = max(t[-1], 1.0)
        alpha = self.tail_alpha
        if a >= tl:
            return self._S[-1] * (tl ** alpha) / ((alpha - 1.0) * (max(a, 1e-9) ** (alpha - 1.0)))
        j = bisect.bisect_right(t, a) - 1
        nxt = self._I[j + 1] if j + 1 < len(t) else self._S[-1] * tl / (alpha - 1.0)
        end = t[j + 1] if j + 1 < len(t) else tl
        return nxt + self._S[j] * (end - a)

    def mean_residual(self, a: float) -> float:
        if self.estimator == 'mean':
            if not self._evs or math.isnan(self._mean):
                return float('nan')
            return max(1.0, self._mean)
        if self.estimator == 'point':
            if not self._evs or math.isnan(self._median):
                return float('nan')
            return max(1.0, self._median - a)
        if not self._t:
            return float('nan')
        s = self.survival(a)
        return self._tail_integral(a) / s if s > 0 else max(a / (self.tail_alpha - 1.0), 1.0)

    def p_done_within(self, a: float, h: float) -> float:
        s = self.survival(a)
        return 0.0 if s <= 0 else max(0.0, 1.0 - self.survival(a + h) / s)


class ResidualPools:
    """keys: list of hashable pool keys from finest to coarsest; () is the global pool and is always appended."""

    def __init__(self, n_min: int = 5, window: int = 4096, default: float = 64.0,
                 tail_alpha: float = 2.0, estimator: str = 'km', flat: bool = False):
        self.pools: dict = {}
        self.n_min, self.window, self.default = n_min, window, default
        self.tail_alpha = float(tail_alpha)
        self.estimator = estimator
        self.flat = bool(flat)

    def _pool(self, k) -> Residual:
        p = self.pools.get(k)
        if p is None:
            p = self.pools[k] = Residual(self.window, tail_alpha=self.tail_alpha, estimator=self.estimator)
        return p

    def _chain(self, keys):
        if self.flat:
            return [()]
        return list(keys) + ([()] if not keys or keys[-1] != () else [])

    def observe(self, keys, y: float) -> None:
        for k in self._chain(keys):
            self._pool(k).add(y)

    def set_inflight(self, items) -> None:
        """items: iterable of (keys, age) for every in-flight decode (right-censored observations)."""
        if self.estimator in ('nocensor', 'point', 'mean'):
            for p in self.pools.values():
                p.set_censored(())
            return
        ages: dict = {}
        for keys, a in items:
            for k in self._chain(keys):
                ages.setdefault(k, []).append(a)
        for k, p in self.pools.items():
            p.set_censored(ages.get(k, ()))

    def fit(self) -> None:
        for p in self.pools.values():
            p.fit()

    def pick(self, keys, a: float) -> Residual | None:
        chain = self._chain(keys)
        for k in chain:
            p = self.pools.get(k)
            if p is None or p.n <= 0:
                continue
            if not p._t:  # first completion can arrive between periodic refits, including in the global pool
                p.fit()
            if self.estimator in ('point', 'mean'):
                if p.n >= self.n_min:
                    return p
            elif p.at_risk(a) >= self.n_min:
                return p
        g = self.pools.get(())
        return g if g is not None and g.n > 0 else None

    def mean_residual(self, keys, a: float) -> float:
        p = self.pick(keys, a)
        val = p.mean_residual(a) if p is not None else math.nan
        if math.isnan(val):
            if self.estimator == 'mean':
                return max(self.default, 1.0)
            if self.estimator == 'point':
                return max(self.default - a, 1.0)
            return max(self.default - a, a, 1.0)            # nothing observed yet anywhere (first seconds only)
        return max(1.0, val)

    def p_done_within(self, keys, a: float, h: float) -> float:
        p = self.pick(keys, a)
        if p is None:
            return 0.0
        return p.p_done_within(a, h)


def out_keys(structured: bool, new_tokens: int, last_out: int | None) -> list:
    """Output-length pools: (structured, log2 new tokens, log2 previous output of the same program) -> ... -> ()."""
    s = int(bool(structured))
    nb = int(math.log2(max(1, new_tokens)))
    keys = []
    if last_out is not None:
        keys.append((s, nb, int(math.log2(max(1, last_out)))))
    keys += [(s, nb), (s,)]
    return keys


@dataclass
class V8View:
    rid: str
    prog: str | None              # None: program-blind request (its own unit)
    remaining_prefill: int        # uncached prompt tokens still to prefill (0: decoding)
    age: int                      # output tokens generated so far
    keys: list = field(default_factory=list)
    started: bool = True          # False: waiting, never admitted (no KV yet)
    kv_need: int = 0              # tokens this request will hold once admitted (prompt + expected output)


def unit(v: V8View) -> str:
    return v.prog if v.prog is not None else 'r:' + v.rid


def phase_index(views: list[V8View], s_per_tok: float, agg: str = 'sum') -> dict:
    """Program -> remaining prefill work (s) of its in-flight calls.
    agg='sum' (legacy): sum across sibling branches.
    agg='max' (Fix 2): critical-path max remaining prefill across sibling branches (identical for single-call
    programs; avoids penalizing k-branch fork-join programs k-fold against serial loops)."""
    out: dict = {}
    for v in views:
        u = unit(v)
        pf = v.remaining_prefill * s_per_tok
        if agg == 'max':
            out[u] = max(out.get(u, 0.0), pf)
        else:
            out[u] = out.get(u, 0.0) + pf
    return out


def phase_remaining(views: list[V8View], pools: ResidualPools, s_per_tok: float, step_s: float,
                    agg: str = 'sum') -> dict:
    """Program -> expected remaining time of its current GPU phase, in seconds.
    agg='sum' (legacy): sum_r remaining_prefill_r * s_per_tok + max_r m(a_r) * t_d.
    agg='max' (Fix 2): critical-path max_r (remaining_prefill_r * s_per_tok + m(a_r) * t_d), so fork-join
    branches are not double-counted against serial loops (identical to 'sum' for single-call programs)."""
    if agg == 'max':
        out: dict = {}
        for v in views:
            u = unit(v)
            w = v.remaining_prefill * s_per_tok + pools.mean_residual(v.keys, v.age) * step_s
            out[u] = max(out.get(u, 0.0), w)
        return out
    pf: dict = {}
    dec: dict = {}
    for v in views:
        u = unit(v)
        pf[u] = pf.get(u, 0.0) + v.remaining_prefill * s_per_tok
        r = pools.mean_residual(v.keys, v.age) * step_s
        dec[u] = max(dec.get(u, 0.0), r)
    return {u: pf[u] + dec[u] for u in pf}


def cold_candidates(run, wait, decoders, gated, warm, pools, cap):
    """Fix 3: yield cold-start waiting candidates eligible for bounded pause-credit release.
    Requires minimal-context comparability (L_v <= min_d L_d) and natural growth reservation ((n+1)*L* <= cap)."""
    live = run + [v for v in wait if v.rid not in gated]
    busy = {v.prog for v in live}
    running = {v.prog for v in run}

    def need(v):
        return v.kv_need + math.ceil(pools.mean_residual(v.keys, v.age))

    sizes = [need(v) for v in live] + [n for u, n in warm.items() if u not in busy]
    floor = min(d.kv_need for d in decoders)
    high = max(sizes)
    for v in wait:
        if v.rid not in gated or v.prog is None or v.prog in warm or v.prog in running or v.age:
            continue
        if 0 < v.kv_need <= floor and (len(sizes) + 1) * max(high, need(v)) <= cap:
            yield v


def critical(v: V8View, members: list[V8View], pools: ResidualPools, chunk_tokens: int, slack_steps: float = 1.0) -> float:
    """1 if delaying v by one step can delay its program (no sibling expected to outlast v by > 1 step), else 0."""
    mine = math.ceil(v.remaining_prefill / chunk_tokens) + pools.mean_residual(v.keys, v.age)
    for w in members:
        if w.rid == v.rid:
            continue
        other = math.ceil(w.remaining_prefill / chunk_tokens) + pools.mean_residual(w.keys, w.age)
        if other > mine + slack_steps:
            return 0.0
    return 1.0


def hold_decision(prefills: list[V8View], decoders: list[V8View], pools: ResidualPools, step_s: float,
                  s_per_tok: float, chunk_tokens: int = 8192, arrivals_per_step: float = 0.0) -> set:
    """One-step exchange hold rule (see module doc). Returns rids to withhold this step."""
    by_unit: dict = {}
    for v in prefills + decoders:
        by_unit.setdefault(unit(v), []).append(v)
    pending = {unit(v) for v in prefills}               # programs whose phase still waits on a prefill
    dec_units = {}
    for d in decoders:
        u = unit(d)
        if u not in pending:
            dec_units.setdefault(u, []).append(d)
    cache: dict = {}

    def p_phase_done(u, m):
        k = (u, m)
        if k not in cache:
            p = 1.0
            for d in dec_units[u]:
                p *= pools.p_done_within(d.keys, d.age, m)
            cache[k] = p
        return cache[k]

    out = set()
    for v in prefills:
        if v.remaining_prefill <= 0:
            continue
        m = math.ceil(v.remaining_prefill / chunk_tokens)
        delta = min(v.remaining_prefill, chunk_tokens) * s_per_tok
        uv = unit(v)
        gain = delta * (sum(p_phase_done(u, m) for u in dec_units if u != uv) - arrivals_per_step * m)
        if gain <= 0:
            continue
        cost = step_s * critical(v, by_unit[uv], pools, chunk_tokens)
        if gain > cost:
            out.add(v.rid)
    return out


def kv_admit_wait(need: int, free_tokens: int, evictable_live: int, decoders: list[V8View], kv_of: dict,
                  pools: ResidualPools, step_s: float, s_per_tok: float, n_queued_units: int, crit: float = 1.0) -> bool:
    """True = do not admit v now. Pressure is real only if admitting v must evict live cached prefixes."""
    short = need - free_tokens
    if short <= 0:
        return False
    evicted = min(short, evictable_live)
    if evicted <= 0:
        return False                                   # nothing live to protect: engine decides as usual
    times = sorted((pools.mean_residual(d.keys, d.age) * step_s, kv_of.get(d.rid, 0)) for d in decoders)
    freed, t_free = 0, math.inf
    for t, kv in times:
        freed += kv
        if freed >= short:
            t_free = t
            break
    return t_free * crit < evicted * s_per_tok * (1 + n_queued_units)


def kv_growth_admits(need_tokens: int, expected_out_v: float, running: list, budget_tokens: int) -> bool:
    """Expected-growth admission: True iff the batch's expected FINAL KV, including v, fits.
    running: (current context tokens, expected remaining tokens) per running request (m(a) for decodes,
    remaining prefill + m(0) for prefills); budget_tokens: KV not referenced by running requests' blocks
    (free + evictable cached). vLLM 0.30 checks only that v's prompt fits now; the decodes' growth then forces
    preemptions (recompute) of running requests -- the externality this check prices with the residuals."""
    growth = sum(rem for _, rem in running)
    return need_tokens + expected_out_v + growth <= budget_tokens


@dataclass
class WarmProg:
    """A live program with no running request: its last context (max over fork siblings) is cached in HBM."""
    prog: str
    warm_tokens: int            # prefix footprint in tokens (latest finished context, max over siblings)


def kv_residency_holds(cands: list, warm: list, free_tokens: int, s_per_tok: float, running_nonempty: bool,
                       offload: bool, n_active_units: int = 0) -> tuple[set, list]:
    """Price 2 -- HBM working-set admission as online ski rental (round 16).

    cands: [(rid, prog, need_tokens, accrued_hold_s)] in ADMISSION order (need = uncached prompt + expected output;
    accrued_hold_s = how long this request has already been held by this rule); warm: [WarmProg] in eviction order
    (oldest idle first); free_tokens: free HBM blocks x block size, INCLUDING warm prefixes (vLLM's free queue keeps
    released blocks with their hash); n_active_units: distinct programs with a running or waiting request.

    Physics. Space for a cold request appears only when a program ENDS or a warm prefix is evicted: a finishing call
    of a loop program turns its blocks into that program's warm prefix, and a returning program pins its prefix.
    Admitting w when need > truly_free therefore evicts warm prefixes E (oldest idle first); each victim recomputes
    its prefix when it returns, R = s_per_tok * sum_E warm_P GPU-seconds, which delays the victim and every other
    active program: buy cost L = R * (1 + n_active_units). Holding w delays only w's program (the GPU stays busy):
    rent. Whether space frees in time (some program ends) is unknown online -> ski rental: hold while
    accrued_hold_s < L, then admit (2-competitive, no tuned constant). Returning requests (their program is warm) pin
    their prefix: the program leaves the victim pool and truly_free changes only by their own need.
    Invariants: no hold without running requests (deadlock-free); every hold ends after L seconds (starvation-free,
    L <= s_per_tok * free_tokens * (1 + n_active_units)); fork siblings are never victims of their own program;
    dormant with a CPU tier and whenever need fits in truly free HBM.
    Returns (held rids, programs whose prefixes the admitted requests evict)."""
    if offload or not running_nonempty or not cands:
        return set(), []
    pool = [w for w in warm if w.warm_tokens > 0]
    truly_free = free_tokens - sum(w.warm_tokens for w in pool)
    while truly_free < 0 and pool:              # more warm than free blocks: the oldest were already overwritten
        truly_free += pool.pop(0).warm_tokens
    held, evicted = set(), []
    for rid, prog, need, accrued in cands:
        if any(w.prog == prog for w in pool):   # returning program: its warm prefix gets pinned, not evicted
            pool = [w for w in pool if w.prog != prog]
        if need <= truly_free:
            truly_free -= need
            continue
        short = need - truly_free
        victims, got = [], 0
        for w in pool:
            if got >= short:
                break
            victims.append(w)
            got += w.warm_tokens
        if got < short:                         # does not fit even after evicting every warm prefix: vLLM decides
            continue
        buy = s_per_tok * sum(w.warm_tokens for w in victims) * (1 + max(0, n_active_units))
        if accrued < buy:                       # rent: keep holding
            held.add(rid)
            continue
        names = {w.prog for w in victims}
        pool = [w for w in pool if w.prog not in names]
        evicted.extend(sorted(names))
        truly_free = truly_free + got - need
    return held, evicted



def resident_first_holds(wait: list, run_prefill: list, n_decoders: int, free_tokens: int, s_per_tok: float,
                         step_s: float, rent: dict, offload: bool) -> tuple[set, set, float]:
    """Price 2' (AIOLOS_V8_KV=2): protect waiting requests whose prefix is still resident but unpinned.

    wait: [(rid, at_risk_tokens, need_tokens)] -- waiting requests; at_risk = resident prefix tokens whose blocks
          have ref_cnt 0 (evictable), need = uncached prompt tokens (what admission must allocate).
    run_prefill: [rid] -- running requests still in (chunked) prefill: each step they allocate fresh blocks from the
          head of the LRU free queue, i.e. they are what evicts a waiting request's prefix.
    rent: {rid: accrued Price-2' hold (s)} since the request was first held; reset only on admission.
    Returns (protected rids, held rids, buy). Zero constants: the only quantities are the calibrated prefill cost
    s_per_tok and the current decode step."""
    if offload:
        return set(), set(), 0.0
    P = [(rid, a, need) for rid, a, need in wait if s_per_tok * a > step_s]
    if not P:
        return set(), set(), 0.0
    pids = {rid for rid, _, _ in P}
    admissible = any(need <= free_tokens - a for _, a, need in P)
    if n_decoders == 0 and not admissible:      # nothing would free blocks or be admitted: holding cannot help
        return pids, set(), 0.0
    buy = s_per_tok * sum(a for _, a, _ in P)
    cold = [rid for rid, _, _ in wait if rid not in pids] + [rid for rid in run_prefill if rid not in pids]
    held = {rid for rid in cold if rent.get(rid, 0.0) < buy}
    return pids, held, buy


# =====================================================================================================================
# v12 unified theory (AIOLOS_V8_UNIFIED=1; arm v12_unified). One objective -- the sum of program JCTs -- priced by the
# first-order effect of every decision; one statistical primitive -- the right-censored product-limit survival with a
# Pareto(alpha) tail (Residual) -- applied at the call scale (decode residual m(a), capped at the request's
# max_tokens) and the program scale (tool gap G, inter-arrival, continuation p_cont). Nothing here changes any
# earlier arm.
#
#   E1  critical path.  W_P = max_{r in P} (Tp(r) + m(a_r) t_d) is the phase index (priority) of every call of P.
#       v12.4: the finite-slack discount (cost max(0, H - s_v), s_v = W_P - W_v) is retired from the default: it
#       assumes a released branch is served instantly, which is false under queueing (AIOLOS_V12_CV=1 = diagnostic).
#   E2  renewal-aware exchange (Theorem 1').  Deferring v for H changes total JCT by
#           dJ(v, H) = H - Tp(v) (N_hi(t) - E[N_hi(t + H)]),
#       N_hi = higher-priority decoding units. With H on the departure grid Td_k and the deterministic departures of
#       Eq. 9, E[N_hi(t + Td_k)] = N_hi(t) - U_k + E_k (E_k = expected higher-priority entries, RenewalForecast).
#       Theorem 1 credits E_k in full; that is exact only if v's later service is SPARE capacity (infinite-server).
#       In a work-conserving fixed-rate engine v's service is a transfer from whoever is decoding, SRPT order is
#       pathwise optimal for ANY future arrival/return sequence (Schrage 1968), so future entries cannot justify
#       serving the larger phase first: Eq. 9. The engine's own step model s = b + a n + c K measures where it is:
#       phi_v = min(1, n (a + c L_v) / s) is the share of v's decode taken from the n running decoders. Theorem 1'
#       credits the renewal only for the spare share:  hold v iff exists k: (U_k - (1 - phi_v) E_k) Tp(v) > Td_k.
#       phi = 0 is Theorem 1 (exact), phi = 1 is Eq. 9 (exact); in between the credit is first-order linear.
#   E3  concurrent-residency knee (Theorem 2).  Preemption and live-prefix eviction happen when what is resident AT ONE
#       INSTANT exceeds K_HBM. A call that adds a NEW program P (first-call footprint need_P, horizon H_P = W_P) is
#       admitted iff
#           sum_{running calls} L^call + sum_{warm waiting calls served before P} L^call + sum_{idle Q} w_Q L_Q
#             + E[higher-priority idle programs returning within H_P] ((1 - w_Q) L_Q + d_Q)  +  need_P  <=  K_HBM,
#       L^call = prompt + output + capped m(a) of the calls in the engine (fork prefix shared), w_Q = ski-rental
#       residency weight on the tool-gap curve (R_Q = PCIe reload with a CPU tier, recompute without one), d_Q = Q's
#       last per-turn growth. (v12.4 GPU check: pricing R_Q as the recompute externality Tp (1 + n_decoders) raised w
#       0 -> 0.68 on pure-HBM but did not cut recompute or concurrency -- E3 gates only new programs, while evictions
#       come from admitted programs' growth -- so it was reverted.)
#       Future multi-turn growth is NOT reserved: it enters through returning calls when it happens.
# =====================================================================================================================

MS = 1000.0      # duration curves (tool gaps, inter-arrivals) are kept in integer milliseconds (Residual stores ints)


def cond_done(res: Residual | None, a: float, b: float) -> float:
    """P(X <= b | X > a) on a fitted Residual (same units as a, b); 0 without a completed observation or if b <= a."""
    if res is None or res.n <= 0 or not res._t or b <= a:
        return 0.0
    s = res.survival(a)
    if s <= 0.0:
        return 0.0
    return min(1.0, max(0.0, 1.0 - res.survival(b) / s))


class RenewalForecast:
    """E2's renewal term: expected number of higher-priority units that ENTER decode within H.

    Three sources, all read off the same survival primitive:
      - idle (tool-waiting) admitted programs whose next phase index w_next < W_v:  P(G <= g + H | G > g);
      - higher-priority decoders that depart at Td_j <= H and come back before H:   P(G <= H - Td_j);
        both multiplied by p_cont = P(an idle program issues another call) (returns / (returns + finishes));
      - new programs: P(next arrival within H | time since the last arrival) x F(W_v), F = empirical share of new
        programs whose first phase index is below W_v (first-arrival bound: at most one arrival per horizon).
    With no completed tool gap and no completed inter-arrival the forecast is identically 0 (inactive), so E2 reduces
    algebraically to Eq. 9."""

    __slots__ = ('gap', 'p_cont', '_idle_age', '_idle_w', 'arrival', 'since', 'new_w', '_gap_on', '_arr_on',
                 '_ret', '_back', '_arr', '_idle_s')

    def __init__(self, gap: Residual | None, p_cont: float, idle, arrival: Residual | None = None,
                 since_arrival_s: float = 0.0, new_w_sorted=()):
        self.gap = gap
        self.p_cont = min(1.0, max(0.0, float(p_cont)))
        idle = sorted(((max(0.0, float(g)), float(w)) for g, w in idle), key=lambda x: x[1])
        self._idle_age = [g for g, _ in idle]
        self._idle_w = [w for _, w in idle]
        self.arrival = arrival
        self.since = max(0.0, float(since_arrival_s))
        self.new_w = list(new_w_sorted)
        self._gap_on = gap is not None and gap.n > 0 and bool(gap._t) and self.p_cont > 0.0
        self._arr_on = arrival is not None and arrival.n > 0 and bool(arrival._t) and bool(self.new_w)
        self._ret: dict = {}          # H -> prefix sums of idle returns (idle sorted by w_next)
        self._back: dict = {}         # rounded ms -> P(G <= x)
        self._arr: dict = {}          # H -> P(next arrival within H | time since the last one)
        self._idle_s = [gap.survival(g * MS) for g in self._idle_age] if self._gap_on else []

    @property
    def active(self) -> bool:
        return self._gap_on or self._arr_on

    def _gap_cdf(self, x_s: float) -> float:
        if x_s <= 0.0:
            return 0.0
        k = int(x_s * MS)
        v = self._back.get(k)
        if v is None:          # unconditional P(G <= x) = 1 - S(x)  (Residual.survival(a < 0) is not S(0-))
            v = self._back[k] = min(1.0, max(0.0, 1.0 - self.gap.survival(float(k))))
        return v

    def base_entries(self, H: float, w_v: float) -> float:
        """Idle-program returns + new arrivals (O(log n) with per-horizon caches)."""
        if H <= 0.0:
            return 0.0
        e = 0.0
        if self._gap_on:
            n = bisect.bisect_left(self._idle_w, w_v)
            if n:
                pref = self._ret.get(H)
                if pref is None:
                    pref = self._ret[H] = []
                if len(pref) < n:         # lazy: extend the priority-ordered prefix only as far as this query needs
                    acc = pref[-1] if pref else 0.0
                    surv, ages, ss = self.gap.survival, self._idle_age, self._idle_s
                    for i in range(len(pref), n):      # P(G <= g + H | G > g) = 1 - S(g + H) / S(g)
                        sg = ss[i]
                        if sg > 0.0:
                            acc += min(1.0, max(0.0, 1.0 - surv((ages[i] + H) * MS) / sg))
                        pref.append(acc)
                e += self.p_cont * pref[n - 1]
        if self._arr_on:
            share = bisect.bisect_left(self.new_w, w_v) / len(self.new_w)
            if share > 0.0:
                pa = self._arr.get(H)
                if pa is None:
                    pa = self._arr[H] = cond_done(self.arrival, self.since * MS, (self.since + H) * MS)
                e += pa * share
        return e

    def base_bound(self, w_v: float) -> float:
        """Upper bound of base_entries(H, w_v) for every H: every higher-priority idle program back, one arrival."""
        e = 0.0
        if self._gap_on:
            e += self.p_cont * bisect.bisect_left(self._idle_w, w_v)
        if self._arr_on:
            e += bisect.bisect_left(self.new_w, w_v) / len(self.new_w)
        return e

    def self_returns(self, H: float, dep_tds) -> float:
        """Higher-priority decoders departing at Td_j < H that are back before H (O(len(dep_tds)))."""
        if not self._gap_on or H <= 0.0:
            return 0.0
        return self.p_cont * sum(self._gap_cdf(H - td) for td in dep_tds if td < H)

    def entries(self, H: float, w_v: float, dep_tds=()) -> float:
        return self.base_entries(H, w_v) + self.self_returns(H, dep_tds)


def service_transfer(n_decoders: int, step_s: float, per_seq_s: float, per_kvtok_s: float,
                     ctx_tokens: float) -> float:
    """phi_v (Theorem 1'): the share of v's decode service that the engine takes FROM the n decoders already running.

    With the calibrated step model s = b + a n + c K (K = KV tokens read per step), adding v (context L_v) lengthens
    every step by d_v = a + c L_v: v gains 1 token per step while the others lose n d_v / s tokens per step, so
        phi_v = min(1, n (a + c L_v) / s).
    phi -> 0: base(weight)-bound step, v's service is spare capacity (infinite-server regime).
    phi -> 1: KV-bandwidth/sequence-bound step, v's service is a pure transfer (work-conserving fixed-rate regime)."""
    if n_decoders <= 0 or step_s <= 0.0:
        return 0.0
    d = max(0.0, float(per_seq_s)) + max(0.0, float(per_kvtok_s)) * max(0.0, float(ctx_tokens))
    return min(1.0, max(0.0, n_decoders * d / step_s))


def _e2_check(v, n, td, tp, cost, e_base, self_fn, diag, state, credit: float = 1.0) -> bool:
    """One candidate k of E2 for prefill v (reference path). credit = 1 - phi_v weighs the renewal entries."""
    if n * tp > td:
        state[0] = True                                  # Eq. 9 would hold at some k
    if not n * tp > cost:                                # necessary: E_k >= 0
        return False
    if e_base is None or credit <= 0.0:
        return True                                      # no renewal credit: Eq. 9 (finite-slack cost)
    e = e_base(td)
    if (n - credit * e) * tp > cost:                     # only then can the O(k) self-return term matter
        e += self_fn()
    diag['entries_sum'] += e
    diag['entries_n'] += 1
    return (n - credit * e) * tp > cost


def _e2_record(v, held: bool, eq9: bool, out: set, diag: dict) -> None:
    if held:
        out.add(v.rid)
        if not eq9:
            diag['noncritical'] += 1
    if eq9:
        diag['eq9'] += 1
        if not held:
            diag['released'] += 1


def renewal_exchange_holds(prefills, decoders, step_s: float, s_per_tok: float, crit: dict | None = None,
                           forecast: RenewalForecast | None = None, slack: dict | None = None,
                           credit: dict | None = None) -> tuple[set, dict]:
    """E2 (Theorem 1') on prio_gate.View-like objects (rid, rank = W, remaining_prefill, remaining_out, prog).

    hold v iff exists k: (U_k - (1 - phi_v) E_k) * Tp(v) > cost(v, Td_k) over decoders of OTHER units with W < W_v,
    sorted by (Td, unit) exactly as prio_gate.gate_decision(rule='horizon', margin 1, no budget).
      - credit[rid] = 1 - phi_v (service_transfer); missing = 1 (Theorem 1, v12.3). E_k = expected higher-priority
        entries within Td_k (RenewalForecast). credit = 0 or no forecast is exactly Eq. 9.
      - cost(v, Td_k) = Td_k (slack None, crit None); max(0, Td_k - s_v) with finite branch slack (diagnostic
        AIOLOS_V12_CV=1); c_v * Td_k in the legacy binary crit mode.
    Returns (held rids, diag): eq9 = Eq. 9 would hold, released = Eq. 9 holds that renewal releases, noncritical =
    holds that exist only because slack > 0 (or c_v < 1), entries_* = E_k where evaluated.

    Cost. With one rank per unit (always true in the engine: rank = W of the unit) prefills are visited in rank order
    over the globally (Td, unit)-sorted decoders; per prefill only the first decoder of each eligible unit is a
    candidate k, and the self-return sum S_k is evaluated lazily (memoised) only where it can flip the decision:
    O(D log D + P U) per step plus the entries actually evaluated, with or without a forecast."""
    ranked = [d for d in decoders if d.rank is not None]
    diag = {'eq9': 0, 'released': 0, 'noncritical': 0, 'entries_sum': 0.0, 'entries_n': 0}
    use_f = forecast is not None and forecast.active
    if use_f and credit is not None and prefills and all(credit.get(v.rid, 1.0) <= 0.0 for v in prefills):
        use_f = False                                    # every prefill is a pure transfer: renewal cannot matter
    urank: dict = {}
    for d in ranked:
        u = d.prog if d.prog is not None else 'r:' + d.rid
        if urank.setdefault(u, d.rank) != d.rank:
            return _renewal_reference(prefills, ranked, step_s, s_per_tok, crit, forecast if use_f else None, diag,
                                      slack, credit)
    return _renewal_incremental(prefills, ranked, urank, step_s, s_per_tok, crit, forecast if use_f else None, diag,
                                slack, credit)


def _renewal_reference(prefills, ranked, step_s, s_per_tok, crit, forecast, diag, slack=None, credit=None):
    out: set = set()
    for v in prefills:
        if v.rank is None or v.remaining_prefill <= 0:
            continue
        tp = v.remaining_prefill * s_per_tok
        use_slack = slack is not None
        sv = max(0.0, float(slack.get(v.rid, 0.0))) if use_slack else 0.0
        c = 1.0 if (use_slack or crit is None) else float(crit.get(v.rid, 1.0))
        cr = 1.0 if credit is None else min(1.0, max(0.0, float(credit.get(v.rid, 1.0))))
        hs = sorted((d.remaining_out * step_s, d.prog if d.prog is not None else 'r:' + d.rid) for d in ranked
                    if d.rank < v.rank and (v.prog is None or d.prog != v.prog))
        units: set = set()
        dep: list = []
        state = [False]
        held = False
        n_all = len({u for _, u in hs})
        for td, u in hs:
            if u not in units:
                units.add(u)
                dep.append(td)
            cost = (td - sv if td > sv else 0.0) if use_slack else c * td
            if n_all * tp <= cost and n_all * tp <= td:     # no later k can hold (n <= n_all, Td/cost increasing)
                break
            e_base = (lambda h, w=v.rank: forecast.base_entries(h, w)) if forecast is not None else None
            if _e2_check(v, len(units), td, tp, cost, e_base,
                         (lambda h=td, dp=tuple(dep): forecast.self_returns(h, dp)), diag, state, cr):
                held = True
                break
        _e2_record(v, held, state[0], out, diag)
    return out, diag


def _renewal_incremental(prefills, ranked, urank, step_s, s_per_tok, crit, forecast, diag, slack=None, credit=None):
    out: set = set()
    G = sorted((d.remaining_out * step_s, d.prog if d.prog is not None else 'r:' + d.rid) for d in ranked)
    tds = [g[0] for g in G]
    first: dict = {}
    for i, (_, u) in enumerate(G):
        first.setdefault(u, i)
    order = sorted(urank, key=lambda u: urank[u])
    firsts: list = []        # sorted first-decoder indices of the eligible units (= the candidate k's)
    ui = 0
    on = forecast is not None
    cdf = forecast._gap_cdf if (on and forecast._gap_on) else None
    p_cont = forecast.p_cont if on else 0.0
    base_fn = forecast.base_entries if on else None
    s_memo: dict = {}        # (k, n_elig) -> sum over eligible units first at <= k of P(G <= Td_k - Td_first(u))
    use_slack = slack is not None
    entries_sum = diag['entries_sum']
    entries_n = diag['entries_n']
    for v in sorted((v for v in prefills if v.rank is not None and v.remaining_prefill > 0), key=lambda v: v.rank):
        vrank = v.rank
        while ui < len(order) and urank[order[ui]] < vrank:
            bisect.insort(firsts, first[order[ui]])
            ui += 1
        if v.prog is not None and v.prog in urank and urank[v.prog] < vrank:
            # own-program decoders with a smaller rank cannot occur in the engine (one W per unit); stay exact
            diag['entries_sum'], diag['entries_n'] = entries_sum, entries_n
            sub, _ = _renewal_reference([v], ranked, step_s, s_per_tok, crit, forecast, diag, slack, credit)
            entries_sum, entries_n = diag['entries_sum'], diag['entries_n']
            out |= sub
            continue
        tp = v.remaining_prefill * s_per_tok
        sv = max(0.0, float(slack.get(v.rid, 0.0))) if use_slack else 0.0
        c = 1.0 if (use_slack or crit is None) else float(crit.get(v.rid, 1.0))
        cr = 1.0 if credit is None else min(1.0, max(0.0, float(credit.get(v.rid, 1.0))))
        renew = on and cr > 0.0
        e_bound = forecast.base_bound(vrank) if renew else 0.0
        eq9 = False
        held = False
        n_elig = len(firsts)
        n_elig_tp = n_elig * tp
        for j, k in enumerate(firsts):
            nk = j + 1
            td = tds[k]
            cost = (td - sv if td > sv else 0.0) if use_slack else c * td
            if n_elig_tp <= cost and n_elig_tp <= td:
                break
            ntp = nk * tp
            if ntp > td:
                eq9 = True
            if ntp <= cost:
                continue
            if not renew or (nk - cr * (e_bound + p_cont * (nk - 1))) * tp > cost:
                held = True               # no renewal, or entries cannot cancel enough even at their upper bound
                break
            e = base_fn(td, vrank)
            if (nk - cr * e) * tp > cost and cdf is not None:
                key = (k, n_elig)
                s = s_memo.get(key)
                if s is None:
                    s = 0.0
                    for f in firsts[:nk]:
                        dt = td - tds[f]
                        if dt > 0.0:
                            s += cdf(dt)
                    s_memo[key] = s
                e += p_cont * s
            entries_sum += e
            entries_n += 1
            if (nk - cr * e) * tp > cost:
                held = True
                break
        _e2_record(v, held, eq9, out, diag)
    diag['entries_sum'] = entries_sum
    diag['entries_n'] = entries_n
    return out, diag


def capped_residual(m: float, max_tokens, age: float) -> float:
    """E[Y - a | Y > a] on the bounded support Y <= max_tokens (the request's own sampling parameter): the Pareto tail
    of the residual estimator is cut where the engine will stop the decode anyway."""
    if max_tokens:
        room = float(max_tokens) - float(age)
        if room < m:
            return max(1.0, room)
    return m


def residency_weight(gap: Residual | None, idle_age_s: float, restore_s: float, n_min: int = 5) -> float:
    """w_Q = P(G <= R | G > g): the probability that ski-rental residency (keep an idle prefix while its idle time is
    below its restore cost R; 2-competitive) still holds Q's prefix when Q returns. Without tool-gap evidence
    (fewer than n_min completed gaps) the prefix counts fully (w = 1, conservative). R is the full recompute without
    a CPU tier and the PCIe reload with one, so w is near 1 on tight no-offload HBM and near 0 with offload."""
    if gap is None or gap.n < n_min or not gap._t:
        return 1.0
    if idle_age_s >= restore_s:
        return 0.0
    return cond_done(gap, idle_age_s * MS, restore_s * MS)


def program_footprint(parts) -> float:
    """parts: [(prompt_tokens, new_tokens_hint | None, output_tokens, expected_more)] of one program's calls in the
    engine. Fork siblings share their parent's prefix: L = max_r (prompt_r - new_r) + sum_r (new_r + out_r + more_r)
    (exactly prompt + out + more for a single call; no hint = no sharing assumed)."""
    shared = 0.0
    uniq = 0.0
    for prompt, new, out, more in parts:
        prompt = max(0.0, float(prompt))
        new = prompt if new is None else min(prompt, max(0.0, float(new)))
        shared = max(shared, prompt - new)
        uniq += new + max(0.0, float(out)) + max(0.0, float(more))
    return shared + uniq


class ResidencyForecast:
    """E3 (Theorem 2): expected CONCURRENT HBM occupancy of the admitted programs that have no call in the engine.

    An idle program Q (context L_Q, idle for g_Q, residency weight w_Q, last busy-period growth d_Q, next-phase
    priority W_Q) occupies
      now:          w_Q L_Q                                       (its prefix is still resident; evicting it costs Q
                                                                   a restore -- regardless of priority)
      within H:     + P(return by H) ((1 - w_Q) L_Q + d_Q)        only if W_Q < W_P: a returning call competes with P
                                                                   for KV only when it is served before P (vLLM
                                                                   admits waiting calls in priority order; lower-
                                                                   priority returners queue behind P anyway)
    with P(return by H) = p_cont P(G <= g + H | G > g) -- the same tool-gap survival, continuation probability and
    higher-priority filter as E2's RenewalForecast. Nothing is reserved for a program's FUTURE multi-turn growth: HBM
    only ever holds what is resident at one instant (a reservation of every program's final context never
    materialises simultaneously, and with a CPU tier an idle prefix is not in HBM at all). upper() bounds
    returning(H, W) for every H and W (P(return) = 1, every priority)."""

    __slots__ = ('gap', 'p_cont', 'items', '_w', '_res', '_up', '_cache', '_wmean', '_on', '_bpref', '_sg',
                 '_ams', '_mass')

    def __init__(self, gap: Residual | None, p_cont: float, idle_items):
        """idle_items: (idle age g [s], tokens L, residency weight w, growth d [, next-phase priority W_Q])."""
        self.gap = gap
        self.p_cont = min(1.0, max(0.0, float(p_cont)))
        items = []
        for it in idle_items:
            g, L, w, d = it[0], it[1], it[2], it[3]
            wq = float(it[4]) if len(it) > 4 and it[4] is not None else -math.inf
            items.append((max(0.0, float(g)), max(0.0, float(L)), min(1.0, max(0.0, float(w))), max(0.0, float(d)),
                          wq))
        items.sort(key=lambda x: x[4])
        self.items = items
        self._w = [x[4] for x in items]
        self._res = sum(w * L for _, L, w, _, _ in items)
        self._up = self._res + self.p_cont * sum((1.0 - w) * L + d for _, L, w, d, _ in items)
        self._wmean = (sum(x[2] for x in items) / len(items)) if items else None
        self._on = bool(items) and self.p_cont > 0.0 and gap is not None and gap.n > 0 and bool(gap._t)
        self._cache: dict = {}
        acc, self._bpref = 0.0, []                     # prefix sums of (1 - w) L + d in priority order (bounds)
        for _, L, w, d, _ in items:
            acc += (1.0 - w) * L + d
            self._bpref.append(acc)
        self._sg = [gap.survival(a * MS) for a, _, _, _, _ in items] if self._on else []
        self._ams = [a * MS for a, _, _, _, _ in items]
        self._mass = [(1.0 - w) * L + d for _, L, w, d, _ in items]

    def resident(self) -> float:
        return self._res

    def upper(self) -> float:
        return self._up

    def omega_mean(self):
        return self._wmean

    def bound(self, w_p: float = math.inf) -> float:
        """Upper bound of returning(H, w_p) for every H: every higher-priority idle program back at once."""
        if not self._on:
            return 0.0
        n = bisect.bisect_left(self._w, w_p)
        return self.p_cont * self._bpref[n - 1] if n else 0.0

    def returning(self, H: float, w_p: float = math.inf) -> float:
        """Expected tokens of HIGHER-priority (W_Q < w_p) idle programs that come back into HBM within H seconds;
        0 without completed tool-gap observations."""
        if H <= 0.0 or not self._on:
            return 0.0
        n = bisect.bisect_left(self._w, w_p)
        if n == 0:
            return 0.0
        k = int(H * MS)
        pref = self._extend(k, n, math.inf)
        return self.p_cont * pref[n - 1]

    def _extend(self, k: int, n: int, stop: float) -> list:
        """Prefix sums (unscaled by p_cont) of the return mass at horizon k ms, in priority order, extended up to
        n items or until the partial sum exceeds `stop` (every term is >= 0, so the sum only grows)."""
        pref = self._cache.get(k)
        if pref is None:
            pref = self._cache[k] = []
        if len(pref) < n:
            surv, sg, ams, mass = self.gap.survival, self._sg, self._ams, self._mass
            acc = pref[-1] if pref else 0.0
            for i in range(len(pref), n):
                s0 = sg[i]
                if s0 > 0.0:                   # S is non-increasing: 0 <= 1 - S(a + H) / S(a) <= 1, no clamp needed
                    acc += (1.0 - surv(ams[i] + k) / s0) * mass[i]
                pref.append(acc)
                if acc > stop:
                    break
        return pref

    def fits(self, H: float, w_p: float, slack: float) -> bool:
        """Exact test returning(H, w_p) <= slack with early exit: stop once the partial sum exceeds the slack (no),
        or once partial sum + the remaining items' full mass fits (yes)."""
        if slack < 0.0:
            return False
        if H <= 0.0 or not self._on:
            return True
        n = bisect.bisect_left(self._w, w_p)
        if n == 0:
            return True
        lim = slack / self.p_cont
        if self._bpref[n - 1] <= lim:
            return True
        k = int(H * MS)
        pref = self._cache.get(k) or []
        j = len(pref)
        while True:
            if j:
                part = pref[min(j, n) - 1]
                if part > lim:
                    return False
                if j >= n:
                    return True
                if part + (self._bpref[n - 1] - self._bpref[j - 1]) <= lim:
                    return True
            j_new = min(n, j + max(1, n // 8))          # extend in small chunks so either exit can fire early
            pref = self._extend(k, j_new, lim)
            j = len(pref)


def working_set_admits(cands, base_demand: float, capacity: float, running_nonempty: bool) -> tuple[set, set, float]:
    """E3 knee in priority order without head-of-line blocking. cands: [(unit, need, extra[, bound])] of NEW programs,
    highest priority first: need = its calls' footprint (prompt + expected output); extra = expected competing
    occupancy within its own horizon (a number, or a callable slack -> bool answering 'extra <= slack' exactly and
    lazily); bound = an upper bound of extra (optional). P is admitted iff
        base + extra_P + need_P <= K,        base = resident demand now (+ the needs of programs admitted before it).
    Exact laziness: need_P > K - base already holds P (extra >= 0); base + bound + need_P <= K already admits it.
    Unknown capacity (<= 0) admits everything (dormant). If nothing is running the first candidate is always admitted
    (deadlock freedom). Returns (admitted units, held units, final base demand)."""
    admitted: set = set()
    held: list = []
    demand = float(base_demand)
    for item in cands:
        u, need = item[0], max(0.0, float(item[1]))
        if capacity <= 0:
            admitted.add(u)
            demand += need
            continue
        slack = capacity - demand - need
        if slack < 0.0:
            held.append(item)
            continue
        if len(item) > 3 and item[3] is not None and float(item[3]) <= slack:
            admitted.add(u)
            demand += need
            continue
        x = item[2] if len(item) > 2 else 0.0
        if callable(x):
            ok = bool(x(slack))                        # exact lazy test: extra <= slack
        else:
            ok = max(0.0, float(x)) <= slack
        if ok:
            admitted.add(u)
            demand += need
        else:
            held.append(item)
    if held and not admitted and not running_nonempty:
        u0, need0 = cands[0][0], max(0.0, float(cands[0][1]))
        admitted.add(u0)
        held = [it for it in held if it[0] != u0]
        demand += need0
    return admitted, {it[0] for it in held}, demand


@dataclass
class UnifiedProg:
    """Engine-side state of one program for v12 (first sight -> finished)."""
    peak: float = 0.0             # largest observed context (tokens, no expected growth)
    admitted: bool = False        # some call of the program has been running
    idle_since: float | None = None   # wall time the program last had no call in the engine (tool gap start)
    w_next: float | None = None   # latest phase index W of the program (priority of its next call)
    seen_w: bool = False          # first-phase W recorded for the arrival priority distribution
    cur_growth: float = 0.0       # tokens added in the current busy period (new prompt tokens + outputs)
    last_growth: float = 0.0      # growth of the last completed busy period (E3's d_Q)
