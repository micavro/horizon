"""Routing policies (design doc Section 3.3). Interface:

  policy.route(call, cluster) -> (replica, info)     coroutine; may wait (thunder_mr pause / admission)
  policy.adjust_xargs(call, r, xargs)                 optional vllm_xargs edits (autellix_mr: global attained service)
  policy.on_complete(call, usage, now) / on_abort(call, now)
  policy.tick(cluster, now)                           every policy.tick_s seconds (thunder_mr only)
  policy.manifest()                                   constants and their provenance (written to router-stats.json)

Engine arms are chosen by the runner (cluster/ab_multi_a800.sh); a policy only picks replicas."""
from __future__ import annotations

import asyncio
import hashlib
import sys
import time
from pathlib import Path

_WL = Path(__file__).resolve().parents[1] / 'workloads'
if str(_WL) not in sys.path:
    sys.path.insert(0, str(_WL))
import thunder_admission as thunder  # noqa: E402  (ThunderAgent primitives, reused unchanged)

# sglang-router 0.3.2 (PyPI wheel sglang_router-0.3.2-cp38-abi3-manylinux_2_17_x86_64, sha256 ba5a24951e5e0357fe39078
# 2fcd1abd861448a87216832dbf2e501a1dd1548eb), sglang_router/router_args.py lines 33-37 = the effective CLI defaults.
# Note: the RouterArgs docstring in sglang_router/router.py of the same wheel still says 0.5 / 32 / 1.0001 / 2^24
# (stale); the dataclass defaults below are what `python -m sglang_router.launch_router` actually uses.
SGLANG_CACHE_AWARE_DEFAULTS = {
    'cache_threshold': 0.3,
    'balance_abs_threshold': 64,
    'balance_rel_threshold': 1.5,
    'eviction_interval_secs': 60,
    'max_tree_size': 2 ** 26,
    'source': 'sglang-router 0.3.2 router_args.py (pinned wheel sha256 ba5a2495...1548eb)',
    'algorithm': 'imbalanced iff (max_load - min_load) > abs AND max_load > min_load * rel -> shortest queue; '
                 'else match_rate > cache_threshold -> best-match worker; else worker with the smallest tree',
}
AUTELLIX_LONG_TOKENS = 2048          # Agentix / Autellix Alg. 2 (paper constant)


def stable_hash(s: str) -> int:
    """Process-independent hash (Python's hash() is salted per process)."""
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), 'big')


class Policy:
    name = 'base'
    tick_s: float | None = None

    def __init__(self, n_replicas: int):
        self.R = n_replicas
        self._rot = 0
        self.cl = None

    async def route(self, call, cl) -> tuple[int, dict]:
        self.cl = cl
        return self.choose(call, cl)

    def choose(self, call, cl) -> tuple[int, dict]:
        raise NotImplementedError

    def adjust_xargs(self, call, r: int, xargs: dict) -> bool:
        return False

    def on_complete(self, call, usage: dict | None, now: float) -> None:
        pass

    def on_abort(self, call, now: float) -> None:
        pass

    def tick(self, cl, now: float) -> None:
        pass

    def manifest(self) -> dict:
        return {'policy': self.name}

    def least_loaded(self, cl, cands=None) -> int:
        """Fewest in-flight calls; ties rotate (the replica rule of global_queue_20261117)."""
        cands = list(range(self.R)) if cands is None else list(cands)
        lo = min(cl.inflight_count(r) for r in cands)
        ties = [r for r in cands if cl.inflight_count(r) == lo]
        self._rot += 1
        return ties[self._rot % len(ties)]


class RoundRobin(Policy):
    name = 'rr'

    def choose(self, call, cl):
        r = self._rot % self.R
        self._rot += 1
        return r, {}


class JSQ(Policy):
    name = 'jsq'

    def choose(self, call, cl):
        return self.least_loaded(cl), {}


class Sticky(Policy):
    """Program-id hash mod R (vLLM production-stack 'session' routing semantics); no id -> first-message hash."""
    name = 'sticky'

    def choose(self, call, cl):
        key = call.prog if call.prog is not None else (call.hashes[0].hex() if call.hashes else call.cid)
        return stable_hash(key) % self.R, {}


class CacheAware(Policy):
    """SGLang router cache-aware policy over the router's chain index (load = in-flight calls tracked by the router,
    match rate = matched prompt tokens / prompt tokens, tree size = index entries on the worker)."""
    name = 'cache_aware'

    def __init__(self, n_replicas: int, **over):
        super().__init__(n_replicas)
        self.cfg = {**SGLANG_CACHE_AWARE_DEFAULTS, **over}

    def choose(self, call, cl):
        loads = [cl.inflight_count(r) for r in range(self.R)]
        mx, mn = max(loads), min(loads)
        if (mx - mn) > self.cfg['balance_abs_threshold'] and mx > mn * self.cfg['balance_rel_threshold']:
            return self.least_loaded(cl), {'mode': 'balance'}
        rates = [call.match_tok[r] / max(1.0, call.L) for r in range(self.R)]
        best = max(range(self.R), key=lambda r: (rates[r], -loads[r]))
        if rates[best] > self.cfg['cache_threshold']:
            return best, {'mode': 'cache', 'rate': round(rates[best], 3)}
        small = min(cl.index.size(r) for r in range(self.R))
        return self.least_loaded(cl, [r for r in range(self.R) if cl.index.size(r) == small]), {'mode': 'tree'}

    def manifest(self):
        return {'policy': self.name, **self.cfg}


class AutellixMR(Policy):
    """Agentix (Autellix) Alg. 2: prompt <= 2048 tokens -> least-used engine; longer -> the program's engine from the
    process table (assigned least-used on its first long call). The process table is global: the router keeps
    Alg. 1 line 4 (service = max(service, c.service + c.model_time)) over every replica and sends it as
    vllm_xargs.aiolos_attained (engine_hook/baselines.py AutellixMixin takes it as a floor). model_time is the
    router's calibrated estimate (prefill of the uncached tokens + output tokens x decode step at dispatch)."""
    name = 'autellix_mr'

    def __init__(self, n_replicas: int, long_tokens: int = AUTELLIX_LONG_TOKENS):
        super().__init__(n_replicas)
        self.long_tokens = long_tokens
        self.table: dict = {}
        self.service: dict = {}
        self._arr: dict = {}          # cid -> (program service at arrival, decode step at dispatch)

    def choose(self, call, cl):
        if call.L <= self.long_tokens or call.prog is None:
            return self.least_loaded(cl), {'mode': 'short'}
        r = self.table.get(call.prog)
        if r is None:
            r = self.table[call.prog] = self.least_loaded(cl)
            return r, {'mode': 'long_new'}
        return r, {'mode': 'long_table'}

    def adjust_xargs(self, call, r, xargs):
        if call.prog is None:
            return False
        svc = self.service.get(call.prog, 0.0)
        td = self.cl.model.decode_state(self.cl.replicas[r], self.cl.clock())[0] if self.cl is not None else 0.0
        self._arr[call.cid] = (svc, td)
        xargs['aiolos_attained'] = round(svc, 4)
        return True

    def on_complete(self, call, usage, now):
        svc0, td = self._arr.pop(call.cid, (None, 0.0))
        if svc0 is None or call.prog is None:
            return
        usage = usage or {}
        pt = int(usage.get('prompt_tokens') or 0)
        cached = int(((usage.get('prompt_tokens_details') or {}).get('cached_tokens')) or 0)
        out = int(usage.get('completion_tokens') or 0)
        mt = (self.cl.calib.prefill(max(0, pt - cached), pt) if self.cl is not None else 0.0) + out * td
        self.service[call.prog] = max(self.service.get(call.prog, 0.0), svc0 + mt)

    def on_abort(self, call, now):
        self._arr.pop(call.cid, None)

    def manifest(self):
        return {'policy': self.name, 'long_tokens': self.long_tokens, 'source': 'Agentix NSDI26 Alg. 2'}


class HorizonMR(Policy):
    """argmin_r Delta J_r(c) (router/cost_model.py). Ties: the longest-match replica, then the lowest index."""
    name = 'horizon_mr'

    def choose(self, call, cl):
        now = cl.clock()
        best_r, best_v, per = None, None, []
        own = cl.own_work(call, now)
        for r in range(self.R):
            if not cl.replicas[r].healthy:
                per.append(None)
                continue
            v, br = cl.delta_j(call, r, now, own)
            per.append(round(v, 4))
            key = (v, 0 if r == call.best else 1, r)
            if best_v is None or key < best_v:
                best_r, best_v = r, key
        if best_r is None:                            # every replica marked unhealthy by the poller: do not stall
            best_r = call.best if call.best is not None else self.least_loaded(cl)
        return best_r, {'dj': per, 'hhat': [round(h) for h in call.hhat]}

    def manifest(self):
        return {'policy': self.name, 'constants': 'none (calibration + online learners)'}


class HorizonMRUnified(HorizonMR):
    """v12: argmin_r of the UNIFIED Delta J_r(c) (cost_model._delta_j_unified: the engine's E1 critical-path index,
    queued calls' decode, marginal waiter shift <= p_c, E3 working-set overflow). The router turns the unified model
    on for this policy only, so horizon_mr stays the v11 baseline."""
    name = 'horizon_mr_u'
    unified = True

    def manifest(self):
        return {'policy': self.name, 'constants': 'none (calibration + online learners)',
                'model': 'v12 unified E1+E3 (engine_hook/v8_core.py)'}


class _TProg:
    __slots__ = ('st', 'r')

    def __init__(self, st, r):
        self.st, self.r = st, r


class ThunderMR(Policy):
    """ThunderAgent Sec. 4 across DP replicas, inside the router (calls are held at generate<->tool boundaries).
    Reused from workloads/thunder_admission.py: ProgState, DEFAULTS (delta_t = 5 s, poll 0.5 s, watermarks, min/max
    active), the 2^-t acting decay (_effective_tokens) and the pause order (Eq. 10, _pause_key).
      - active programs are sticky to their backend; per replica, a high-watermark check every delta_t pauses whole
        programs on that replica (tool-waiting first, shortest context first) down to the high watermark;
      - paused programs and new programs wait in ONE global queue; restore goes to ANY replica below the low
        watermark (the paper treats a paused program's KV as gone, so restore is locality-free);
      - new programs are admitted to the replica with the most free capacity while it stays under the high mark.
    Deviation (declared): an HTTP proxy sees no program termination; a program with no call in flight whose decayed
    footprint is below one token is treated as terminated (slot released). If it returns it is re-admitted,
    preferring its old backend."""
    name = 'thunder_mr'

    def __init__(self, n_replicas: int, **over):
        super().__init__(n_replicas)
        self.cfg = {**thunder.DEFAULTS, **over}
        self.tick_s = float(self.cfg['poll_s'])
        self.progs: dict[str, _TProg] = {}
        self.last_backend: dict[str, int] = {}
        self.wait_admit: list = []                 # (pid, init_tok, future, preferred replica)
        self.wait_resume: dict[str, list] = {}
        self._last_check = [0.0] * n_replicas
        self.stats = {'pause_checks': 0, 'pauses': 0, 'restores': 0, 'admitted': 0, 'expired': 0,
                      'restored_elsewhere': 0}

    # footprint accounting (thunder_admission semantics, per replica)
    def _eff(self, p: _TProg, now: float) -> float:
        return thunder.ThunderAgentController._effective_tokens(p.st, now)

    def _cap(self, r) -> float:
        return float(self.cl.replicas[r].capacity_tokens or 0) if self.cl is not None else 0.0

    def _usage(self, r) -> float:
        return float(self.cl.replicas[r].kv_usage) if self.cl is not None else 0.0

    def _on(self, r):
        return [p for p in self.progs.values() if p.r == r and not p.st.paused]

    def _occupied(self, r, now) -> float:
        return max(self._usage(r) * self._cap(r), sum(self._eff(p, now) for p in self._on(r)))

    def _expired(self, p: _TProg, now: float) -> bool:
        return p.st.in_flight_calls == 0 and not p.st.call_contexts and self._eff(p, now) < 1.0

    def _fits(self, r, tok, now) -> bool:
        cap = self._cap(r)
        if cap <= 0:
            return self._usage(r) < float(self.cfg['high_wm'])
        return self._occupied(r, now) + tok <= float(self.cfg['high_wm']) * cap

    def _restore_score(self, p: _TProg) -> float:
        reasoning = p.st.in_flight_calls > 0 or bool(self.wait_resume.get(p.st.pid))
        return 1.0 / max(1, p.st.context_tokens) + (1.0 if reasoning else 0.0)

    def _admit_target(self, tok, now, prefer=None):
        c = self.cfg
        open_r = [r for r in range(self.R) if len(self._on(r)) < int(c['max_active'])]
        floor = [r for r in open_r if len(self._on(r)) < int(c['min_active'])]
        if prefer is not None and prefer in open_r and (prefer in floor or self._fits(prefer, tok, now)):
            return prefer
        if floor:
            return min(floor, key=lambda r: (len(self._on(r)), r))
        fit = [r for r in open_r if self._fits(r, tok, now)]
        if not fit:
            return None
        return min(fit, key=lambda r: (self._occupied(r, now) / self._cap(r) if self._cap(r) > 0 else self._usage(r), r))

    def _new(self, pid, tok, r, now):
        self.progs[pid] = _TProg(thunder.ProgState(pid=pid, context_tokens=tok, acting_since=now, admitted_at=now), r)
        self.last_backend[pid] = r
        self.stats['admitted'] += 1

    async def route(self, call, cl):
        self.cl = cl
        now = cl.clock()
        pid = call.prog if call.prog is not None else 'r:' + call.cid
        p = self.progs.get(pid)
        if p is None:
            tok = max(256, int(call.L))
            prefer = self.last_backend.get(pid)
            r = None
            if not self.wait_admit and not any(q.st.paused for q in self.progs.values()):
                r = self._admit_target(tok, now, prefer)
            if r is not None:
                self._new(pid, tok, r, now)
            else:
                fut = asyncio.get_running_loop().create_future()
                self.wait_admit.append((pid, tok, fut, prefer))
                self._try_restore_and_admit(now)
                try:
                    await fut
                except asyncio.CancelledError:
                    self.wait_admit = [w for w in self.wait_admit if w[2] is not fut]
                    raise
            p = self.progs[pid]
        while p.st.paused:
            fut = asyncio.get_running_loop().create_future()
            self.wait_resume.setdefault(pid, []).append(fut)
            try:
                await fut
            except asyncio.CancelledError:
                lst = self.wait_resume.get(pid)
                if lst and fut in lst:
                    lst.remove(fut)
                raise
        p.st.call_contexts[call.cid] = int(call.L)
        p.st.update_context()
        p.st.in_flight_calls += 1
        return p.r, {'paused_before': False}

    def _done(self, call, ctx: int | None, now: float):
        pid = call.prog if call.prog is not None else 'r:' + call.cid
        p = self.progs.get(pid)
        if p is None:
            return
        p.st.call_contexts.pop(call.cid, None)
        p.st.in_flight_calls = max(0, p.st.in_flight_calls - 1)
        p.st.update_context(ctx or 0)
        if p.st.in_flight_calls == 0:
            p.st.acting_since = now
            self._try_restore_and_admit(now)

    def on_complete(self, call, usage, now):
        u = usage or {}
        self._done(call, int(u.get('prompt_tokens') or 0) + int(u.get('completion_tokens') or 0), now)

    def on_abort(self, call, now):
        self._done(call, None, now)

    def tick(self, cl, now):
        self.cl = cl
        c = self.cfg
        for pid in [k for k, p in self.progs.items()
                    if self._expired(p, now) and not self.wait_resume.get(k)]:
            del self.progs[pid]
            self.stats['expired'] += 1
        hw = float(c['high_wm'])
        for r in range(self.R):
            cap = self._cap(r)
            cur = sum(self._eff(p, now) for p in self._on(r))
            target = int(hw * cap)
            high = self._usage(r) >= hw or (cap > 0 and cur > target)
            if not high or now - self._last_check[r] < float(c['check_interval_s']):
                continue
            self._last_check[r] = now
            self.stats['pause_checks'] += 1
            active = sorted(self._on(r), key=lambda p: thunder.ThunderAgentController._pause_key(p.st), reverse=True)
            paused = 0
            for v in active:
                if len(active) - paused <= int(c['min_active']):
                    break
                if paused > 0 and (target == 0 or cur <= target):
                    break
                v.st.paused = True
                paused += 1
                cur = max(0.0, cur - self._eff(v, now))
                self.stats['pauses'] += 1
        self._try_restore_and_admit(now)

    def _try_restore_and_admit(self, now):
        c = self.cfg
        low = float(c['low_wm'])
        while True:
            open_r = [r for r in range(self.R) if len(self._on(r)) < int(c['max_active'])]
            below = []
            for r in open_r:
                cap = self._cap(r)
                eff = self._occupied(r, now) / cap if cap > 0 else self._usage(r)
                if len(self._on(r)) < int(c['min_active']) or eff < low:
                    below.append((eff, r))
            if not below:
                return
            below.sort()
            done = False
            for _, r in below:
                cand = [p for p in self.progs.values() if p.st.paused and p.st.in_flight_calls == 0 and
                        (len(self._on(r)) == 0 or self._cap(r) <= 0 or self._fits(r, p.st.context_tokens, now))]
                p = max(cand, key=self._restore_score, default=None)
                if p is not None:
                    if p.r != r:
                        self.stats['restored_elsewhere'] += 1
                    p.st.paused, p.r, p.st.acting_since = False, r, now
                    self.last_backend[p.st.pid] = r
                    self.stats['restores'] += 1
                    for fut in self.wait_resume.pop(p.st.pid, []):
                        if not fut.done():
                            fut.set_result(None)
                    done = True
                    break
                while self.wait_admit and self.wait_admit[0][2].done():
                    self.wait_admit.pop(0)
                if self.wait_admit:
                    pid, tok, fut, prefer = self.wait_admit[0]
                    if pid in self.progs:
                        self.wait_admit.pop(0)
                        fut.set_result(None)
                        done = True
                        break
                    below_r = {x for _, x in below}
                    tgt = prefer if (prefer in below_r and self._fits(prefer, tok, now)) else r
                    if len(self._on(tgt)) < int(c['min_active']) or self._fits(tgt, tok, now):
                        self.wait_admit.pop(0)
                        self._new(pid, tok, tgt, now)
                        fut.set_result(None)
                        done = True
                        break
            if not done:
                return

    def manifest(self):
        return {'policy': self.name, **{k: self.cfg[k] for k in ('check_interval_s', 'poll_s', 'high_wm', 'low_wm',
                                                                  'min_active', 'max_active')},
                'decay': '2^-t (thunder_admission._effective_tokens)', 'stats': self.stats}


POLICIES = {p.name: p for p in (RoundRobin, JSQ, Sticky, CacheAware, AutellixMR, HorizonMR, HorizonMRUnified,
                                 ThunderMR)}


def make_policy(name: str, n_replicas: int, **kw) -> Policy:
    if name not in POLICIES:
        raise ValueError(f'unknown policy {name!r}; choose from {sorted(POLICIES)}')
    return POLICIES[name](n_replicas, **kw)
