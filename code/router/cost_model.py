"""Marginal completion time Delta J_r(c) of placing call c on replica r (design doc Section 2.2).

  Delta J_r(c) = sum_{Q <_r c} p_Q                    wait ahead (remaining prefill of units served first)
               + p_r(c) * (1 + N_r(c))                 own prefill + the units it delays
               + m_c * t_d+                            own decode
               + delta_c * sum_{Q decoding} min(m_Q, m_c)   decode interference
               + s_restore * E_r(c) * (1 + N_r(c))     warm tokens its allocation evicts (Price 2 at cluster scope)

  p_r(c) = a*u + b*u*(L - u/2),  u = L - hhat_r(c)    (b = 0 -> linear, AIOLOS_PREFILL_S_PER_TOK)
  t_d    = beta0 + beta1*|D_r| + beta2*sum_D L         (AIOLOS_STEP_BASE_S / _PER_SEQ_S / _PER_KVTOK_S)
  m      = E[Y - a | Y > a] from v8_core.ResidualPools (the engine's own estimator, fed with router observations)
  engine discipline:
    srpt (Horizon engine): Q <_r c iff W_Q <= W_c;  N_r(c) = #{Q : W_Q > W_c}  (holds protect smaller phases)
    fcfs:                  every in-flight Q is ahead; N_r(c) = #decoding units (chunked P/D co-batching
                           stretches every running decode)
Units are programs (sibling branches are one unit), as in Horizon's unit counting; a call without a program id is
its own unit. For c's OWN program the term is the change of its phase end, max over replicas of its work there
(a fork-join phase ends with its slowest branch): with nothing of the program in flight it is exactly
'wait ahead + p_c + own decode'; for fork siblings it serialises the siblings already on r (so co-location stops
paying once their queued prefill exceeds the shared-prefix recompute elsewhere -- design Prop. 2) and charges a
spill only for what it adds beyond the program's remaining phase on its other replicas. In-flight accounting is a work-conserving fluid (Lindley recursion), so the prefill backlog V_r does not
depend on the engine's order; the order enters only through <_r and N_r."""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

_HOOK = Path(__file__).resolve().parents[1] / 'engine_hook'
if str(_HOOK) not in sys.path:
    sys.path.insert(0, str(_HOOK))
import v8_core  # noqa: E402  (pure Python; the engine's estimator, imported unchanged)


@dataclass
class Calib:
    a: float = 1 / 12000          # prefill s/token
    b: float = 0.0                # attention term (s/token^2); 0 = linear model
    beta0: float = 0.0079         # decode step base (s)
    beta1: float = 0.00093        # per decoding sequence (s)
    beta2: float = 1.07e-7        # per context token read (s)
    s_restore: float | None = None    # per-token cost of restoring an evicted warm token; None = recompute (a)

    @classmethod
    def from_env(cls, env=None, **over) -> 'Calib':
        env = os.environ if env is None else env
        c = cls(a=float(env.get('AIOLOS_PREFILL_S_PER_TOK', cls.a)),
                b=float(env.get('ROUTER_PREFILL_B', cls.b)),
                beta0=float(env.get('AIOLOS_STEP_BASE_S', cls.beta0)),
                beta1=float(env.get('AIOLOS_STEP_PER_SEQ_S', cls.beta1)),
                beta2=float(env.get('AIOLOS_STEP_PER_KVTOK_S', cls.beta2)))
        if env.get('ROUTER_RESTORE_S_PER_TOK'):
            c.s_restore = float(env['ROUTER_RESTORE_S_PER_TOK'])
        for k, v in over.items():
            if v is not None:
                setattr(c, k, v)
        return c

    @property
    def restore(self) -> float:
        return self.a if self.s_restore is None else self.s_restore

    def prefill(self, u: float, L: float) -> float:
        u = max(0.0, float(u))
        L = max(float(L), u)
        return self.a * u + self.b * u * (L - u / 2.0)

    def step(self, n_dec: int, ctx_tokens: float) -> float:
        return self.beta0 + self.beta1 * n_dec + self.beta2 * ctx_tokens


def fit_prefill(probe: dict) -> tuple[float, float]:
    """(a, b) from a qwen_probe.py JSON: prefill of n tokens from an empty cache takes a*n + b*n^2/2 seconds.
    Least squares through the origin; b < 0 (no measurable attention term) falls back to the linear fit."""
    pts = [(float(p['tokens']), float(p['tokens']) / float(p['tok_per_s'])) for p in probe.get('prefill', [])
           if p.get('tok_per_s')]
    if not pts:
        raise ValueError('probe has no prefill points')
    s11 = sum(n * n for n, _ in pts)
    s12 = sum(n ** 3 / 2 for n, _ in pts)
    s22 = sum(n ** 4 / 4 for n, _ in pts)
    t1 = sum(n * t for n, t in pts)
    t2 = sum(n * n / 2 * t for n, t in pts)
    det = s11 * s22 - s12 * s12
    if len(pts) >= 2 and det > 0:
        a = (t1 * s22 - t2 * s12) / det
        b = (s11 * t2 - s12 * t1) / det
        if a > 0 and b >= 0:
            return a, b
    return t1 / s11, 0.0


@dataclass
class Inflight:
    cid: str
    unit: str
    L: float                      # prompt tokens (estimate)
    u: float                      # expected uncached tokens on this replica
    pf: float                     # prefill seconds (estimate)
    t0: float                     # dispatch time
    pi: float = 0.0               # estimated prefill-done time (FCFS fluid)
    keys: list = field(default_factory=list)


class Replica:
    def __init__(self, idx: int):
        self.idx = idx
        self.calls: dict[str, Inflight] = {}
        self._V = 0.0             # prefill backlog (s) at time _tV
        self._tV = 0.0
        self.capacity_tokens: float | None = None     # from /metrics cache_config_info
        self.kv_usage = 0.0                            # vllm:kv_cache_usage_perc (running blocks only)
        self.num_running = 0
        self.num_waiting = 0
        self.healthy = True

    def backlog(self, now: float) -> float:
        return max(0.0, self._V - max(0.0, now - self._tV))

    def add(self, call: Inflight, now: float) -> None:
        v = self.backlog(now)
        call.pi = now + v + call.pf
        self._V, self._tV = v + call.pf, now
        self.calls[call.cid] = call

    def remove(self, cid: str, now: float, actual_pf: float | None = None) -> Inflight | None:
        call = self.calls.pop(cid, None)
        if call is None:
            return None
        v = self.backlog(now)
        rem = max(0.0, min(call.pf, call.pi - now))     # its own prefill still in the backlog (if any)
        over = call.pf - actual_pf if actual_pf is not None else call.pf
        drop = min(rem, max(0.0, over))
        if drop > 0.0:
            for other in self.calls.values():
                if other.pi > call.pi:
                    other.pi = max(now, other.pi - drop)
        self._V, self._tV = max(0.0, v - drop), now      # drop over-estimated or aborted work
        return call

    def active_tokens(self) -> float:
        return sum(c.L for c in self.calls.values())

    def free_tokens(self) -> float:
        if not self.capacity_tokens:
            return math.inf
        used = max(self.kv_usage * self.capacity_tokens, self.active_tokens())
        return max(0.0, self.capacity_tokens - used)


@dataclass
class UnitView:
    prefill: float = 0.0          # remaining prefill seconds of its in-flight calls
    m: float = 0.0                # max expected remaining decode tokens over its decoding calls
    decoding: bool = False
    waiting: bool = False
    W: float = 0.0
    Wmax: float = 0.0             # v12 E1: critical-path index max_c (pf_c + m_c t_d) (engine agg='max' parity)
    held: bool = False            # v12: some call of the unit is held WAITING by the engine (SRPT reconstruction)


@dataclass
class CallView:
    unit: str
    L: float
    keys: list
    m: float                      # expected output tokens of c (age 0)


class CostModel:
    def __init__(self, calib: Calib, discipline: str = 'srpt', pools=None, unified: bool = False):
        if discipline not in ('srpt', 'fcfs'):
            raise ValueError(f'engine discipline must be srpt or fcfs, got {discipline!r}')
        self.calib = calib
        self.discipline = discipline
        self.pools = pools if pools is not None else v8_core.ResidualPools()
        self.unified = bool(unified)      # v12 (policy horizon_mr_u): delta_j -> _delta_j_unified

    # --- per-replica view -------------------------------------------------------------------------------------
    def _base_decode_state(self, rep: Replica, now: float) -> tuple[float, list]:
        dec = [c for c in rep.calls.values() if now >= c.pi]
        return self.calib.step(len(dec), sum(c.L for c in dec)), dec

    def _srpt_waiting_ids(self, rep: Replica, now: float, td: float, dec: list) -> set[str]:
        """Reconstruct engine-held WAITING requests from scraped rep.num_waiting under SRPT.
        Fluid waiters (now < c.pi) are already waiting; any remaining k - |fluid| slots come from the
        largest initial-phase calls (Fix 2 critical-path max per unit) that Horizon's gate holds back."""
        if self.discipline != 'srpt':
            return set()
        k = min(max(0, int(rep.num_waiting or 0)), len(rep.calls))
        if k == 0:
            return set()
        fluid_ids = {c.cid for c in rep.calls.values() if now < c.pi}
        extra = k - len(fluid_ids)
        if extra <= 0:
            return set()
        # Rank candidate calls in dec by Horizon's initial phase index (max_r (pf_r + m(0)*td) per unit)
        unit_w: dict[str, float] = {}
        for c in dec:
            w = c.pf + self.pools.mean_residual(c.keys, 0.0) * td
            if w > unit_w.get(c.unit, -1.0):
                unit_w[c.unit] = w
        rows = [(unit_w.get(c.unit, 0.0), c.pf, c.t0, c.cid) for c in dec]
        rows.sort(key=lambda x: (-x[0], -x[1], x[2], x[3]))
        return {cid for _, _, _, cid in rows[:extra]}

    def _decode_view(self, rep: Replica, now: float) -> tuple[float, list, set[str]]:
        td0, dec0 = self._base_decode_state(rep, now)
        waiting_ids = self._srpt_waiting_ids(rep, now, td0, dec0)
        if not waiting_ids:
            return td0, dec0, waiting_ids
        dec = [c for c in dec0 if c.cid not in waiting_ids]
        td = self.calib.step(len(dec), sum(c.L for c in dec))
        return td, dec, waiting_ids

    def decode_state(self, rep: Replica, now: float) -> tuple[float, list]:
        td, dec, _ = self._decode_view(rep, now)
        return td, dec

    def ages(self, rep: Replica, now: float) -> list:
        """(keys, age in tokens) of every decoding call: censored observations for the residual pools."""
        td, dec, _ = self._decode_view(rep, now)
        return [(c.keys, (now - c.pi) / td) for c in dec]

    def units(self, rep: Replica, now: float) -> tuple[dict, float]:
        td, _, waiting_ids = self._decode_view(rep, now)
        out: dict[str, UnitView] = {}
        for c in rep.calls.values():
            uv = out.setdefault(c.unit, UnitView())
            if c.cid in waiting_ids:
                uv.waiting = True
                uv.held = True
                pf = c.pf
                uv.prefill += pf
                m = self.pools.mean_residual(c.keys, 0.0)
            elif now < c.pi:
                uv.waiting = True
                pf = max(0.0, min(c.pf, c.pi - now))
                uv.prefill += pf
                m = self.pools.mean_residual(c.keys, 0.0)
            else:
                uv.decoding = True
                pf = 0.0
                m = self.pools.mean_residual(c.keys, (now - c.pi) / td)
            uv.m = max(uv.m, m)
            uv.Wmax = max(uv.Wmax, pf + m * td)
        for uv in out.values():
            uv.W = uv.prefill + uv.m * td
        return out, td

    # --- Delta J ----------------------------------------------------------------------------------------------
    def future_step(self, rep: Replica, now: float) -> float:
        """v12: the decode step c will actually see -- every call in flight on r that the engine is not holding
        (decoding now or queued ahead in the fluid) decodes alongside it."""
        td0, dec0 = self._base_decode_state(rep, now)
        held = self._srpt_waiting_ids(rep, now, td0, dec0)
        live = [x for x in rep.calls.values() if x.cid not in held]
        return self.calib.step(len(live), sum(x.L for x in live))

    def delta_j(self, rep: Replica, c: CallView, u: float, now: float, warm_at_risk: float = 0.0,
                own_elsewhere: float = 0.0, units_td: tuple | None = None, e3: tuple | None = None,
                arrival_rate: float = 0.0) -> tuple[float, dict]:
        """own_elsewhere: max phase work W of c's program on the OTHER replicas (0 if none in flight);
        units_td: a precomputed self.units(rep, now) (not modified); e3: (demand_r, need_c, capacity_r) for the
        unified model (ignored by the legacy one); arrival_rate: per-replica call arrival rate lambda_r (calls/s)."""
        if self.unified:
            return self._delta_j_unified(rep, c, u, now, own_elsewhere, units_td, e3, arrival_rate)
        cal = self.calib
        units, td = units_td if units_td is not None else self.units(rep, now)
        units = dict(units)
        own = units.pop(c.unit, None)
        own_pf = own.prefill if own is not None else 0.0
        own_W = own.W if own is not None else 0.0
        p_c = cal.prefill(u, c.L)
        delta_c = cal.beta1 + cal.beta2 * (c.L + c.m / 2.0)
        td_plus = td + delta_c
        m_unit = max(c.m, own.m if own is not None else 0.0)
        W_c = own_pf + p_c + m_unit * td_plus
        if self.discipline == 'srpt':
            ahead = sum(q.prefill for q in units.values() if q.W <= W_c)
            behind = [q for q in units.values() if q.W > W_c]
            n_behind_wait = sum(1 for q in behind if q.waiting and not q.decoding)
            n_behind_dec = sum(1 for q in behind if q.decoding)
        else:
            ahead = sum(q.prefill for q in units.values())
            n_behind_wait = 0
            n_behind_dec = sum(1 for q in units.values() if q.decoding)
        n_behind = n_behind_wait + n_behind_dec
        t_after = ahead + W_c                         # c's program finishes its work on r
        own_term = max(t_after, own_elsewhere) - max(own_W, own_elsewhere)
        interference = delta_c * sum(min(q.m, c.m) for q in units.values() if q.decoding)
        prior_own_decode = own.m * td if own is not None else 0.0
        phase_add = max(0.0, m_unit * td_plus - prior_own_decode)
        wait_delay = p_c + phase_add
        evict = min(max(0.0, warm_at_risk), max(0.0, u + c.m - rep.free_tokens()))
        kv = cal.restore * evict * (1 + n_behind)
        dj = own_term + p_c * n_behind_dec + wait_delay * n_behind_wait + interference + kv
        return dj, {'ahead': ahead, 'p': p_c, 'N': n_behind, 'N_dec': n_behind_dec, 'N_wait': n_behind_wait,
                    'own': own_term, 'decode': c.m * td_plus, 'phase_add': phase_add, 'wait_delay': wait_delay,
                    'interf': interference, 'evict_tok': evict, 'kv': kv, 'W': W_c}

    def _delta_j_unified(self, rep: Replica, c: CallView, u: float, now: float, own_elsewhere: float,
                         units_td: tuple | None, e3: tuple | None, arrival_rate: float = 0.0) -> tuple[float, dict]:
        """v12/v12.1 Delta J_r(c): the engine's E1/E2/E3 terms with the replica as the decision variable:
          (1) E1 critical-path index W = max_c (pf_c + m_c t_d) (engine agg='max' parity);
          (2) c decodes at the step of every in-flight call not held by the engine, interfering with all of them;
          (3) marginal waiter shift <= p_c for existing units on r, PLUS first-order arrival externality
              0.5 * lambda_r * p_c^2 for calls arriving on r during c's prefill (prevents $0 cold-GPU recompute of
              long warm prefixes behind own_elsewhere while letting short calls load-balance freely);
          (4) E3 working-set knee: restore cost of the marginal overflow max(0, D + need - K) - max(0, D - K)."""
        cal = self.calib
        units, td = units_td if units_td is not None else self.units(rep, now)
        units = dict(units)
        own = units.pop(c.unit, None)
        own_pf = own.prefill if own is not None else 0.0
        own_W = own.W if own is not None else 0.0          # time to finish its own (serialised) work on r
        p_c = cal.prefill(u, c.L)
        td_f = self.future_step(rep, now)
        delta_c = cal.beta1 + cal.beta2 * (c.L + c.m / 2.0)
        td_plus = td_f + delta_c
        m_unit = max(c.m, own.m if own is not None else 0.0)
        W_idx = max(own.Wmax if own is not None else 0.0, p_c + c.m * td_plus)
        if self.discipline == 'srpt':
            ahead = sum(q.prefill for q in units.values() if q.Wmax <= W_idx)
            behind = [q for q in units.values() if q.Wmax > W_idx]
            n_wait = sum(1 for q in behind if q.waiting and not q.decoding)
            n_dec = sum(1 for q in behind if q.decoding)
        else:
            ahead = sum(q.prefill for q in units.values())
            n_wait = 0
            n_dec = sum(1 for q in units.values() if q.decoding)
        t_after = ahead + own_pf + p_c + m_unit * td_plus  # own siblings' prefill still serialises on one GPU
        own_term = max(t_after, own_elsewhere) - max(own_W, own_elsewhere)
        interference = delta_c * sum(min(q.m, c.m) for q in units.values()
                                     if q.decoding or (q.waiting and not q.held))
        ext = p_c * (n_dec + n_wait)
        arr_ext = 0.5 * arrival_rate * p_c * p_c if arrival_rate > 0.0 else 0.0
        over = 0.0
        if e3 is not None:
            demand, need, cap = e3
            if cap and cap > 0:
                over = max(0.0, demand + need - cap) - max(0.0, demand - cap)
        kv = cal.restore * over * (1 + n_dec + n_wait)
        dj = own_term + ext + arr_ext + interference + kv
        return dj, {'ahead': ahead, 'p': p_c, 'N': n_dec + n_wait, 'N_dec': n_dec, 'N_wait': n_wait,
                    'own': own_term, 'decode': c.m * td_plus, 'td_future': td_f, 'interf': interference,
                    'arr_ext': arr_ext, 'overflow_tok': over, 'kv': kv, 'W': W_idx}
