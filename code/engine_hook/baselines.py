"""Zero-fork re-implementations of external baselines as vLLM 0.30 AsyncScheduler subclasses.

Fairness rule: each baseline implements only what its source specifies; unspecified details take the plainest
default, listed in DEFAULTS below. No baseline uses any of our mechanisms (remaining-work estimates, tool-gap
models, prefill gating, program-grouped ordering).

vllm_cadence  (`CadenceScheduler`)  -- upstream vLLM PR #54627 lineage: defer new prefills to every N-th executed
    engine step while a request can decode instead. In vLLM 0.30 the cadence lives only in the data-parallel engine
    core (PR #66224 moved it there: fixed grid `num_executed_steps % N`, empty schedule calls do not advance it, a
    capacity escape releases prefills when the queue is capacity-bound); the single-replica EngineCore always passes
    throttle_prefills=False, so `--prefill-schedule-interval` is a no-op for us. CadenceScheduler computes the same
    fixed-grid flag and passes it to vLLM's unmodified Scheduler.schedule(), which already implements the deferral
    (`defer_prefills`) and the capacity escape (`prefill_capacity_bound`).

autellix      (`AutellixScheduler`) -- Autellix (arXiv 2502.13965) Algorithm 1, single engine. Program-level
    attained service from a process table: on call completion
        pt[pid].service = max(pt[pid].service, c.service + c.model_time)       (Alg. 1 line 4)
    which is the sum of completed calls' execution time for single-threaded programs (PLAS, Eq. 1) and the longest
    observed critical path for multi-threaded ones (ATLAS, Eq. 2) -- the paper's own rule for which applies.
    A call enters queue i with Q_i^lo <= c.service < Q_i^hi (c.service = its program's service at arrival), gets the
    queue's quantum, is demoted one queue when the quantum is used up, and is promoted to Q1 (its wait and model time
    reset) when (W_p + W_c) / (T_p + T_c) >= beta. Batches are formed in queue order (FCFS within a queue) while calls
    fit: implemented with vLLM's priority policy (request.priority = queue index; vLLM preempts the lowest priority
    on KV shortage) plus displacement of the lowest-priority running call when the running set is full and a
    higher-priority call waits (Alg. 1 rebuilds the batch from queue order every round).
    "model_time" = cumulative feedforward (step) time of the call: each completed step's wall time, measured between
    consecutive update_from_output() calls, is charged to every call scheduled in it. Program identity: the session
    id the client sends (`aiolos_prog_id`; Autellix's frontend attaches a session id to every call).
    Requires `--scheduling-policy priority`.

pr65283       (`Pr65283Scheduler`)  -- vLLM PR #65283 "Priority scheduling: hold lower-priority prefill for first tokens"
    (`--priority-prefill-budget-cap`, open as of 2026-12-13; single replica). Requires --scheduling-policy priority and
    an external request.priority (lower = first). Holders: running requests with fewer than N output tokens (an
    in-flight async step counts as one), plus the highest-priority waiting request that fits (free running slot and
    KV room for its whole sequence) for at most N steps in which it is not admitted. While a holder of priority p
    exists, prefills of strictly lower priority (> p) get no tokens: running prefill chunks are skipped and those
    waiting requests are not admitted. Decodes are never held, a request with one token left (full prefix-cache hit)
    is never held, nothing is preempted. N = PR65283_CAP_TOKENS (PR default 16). Priority feed (not part of the PR):
    the client's request-level predicted work in ms (--native-priority --native-priority-scale 1000), the strongest
    external feed offline (analysis/program_sim.py).
    Not re-implemented: PR #66927 (--enable-prefill-hold): its docs state "non-DP EngineCore is untouched" and config
    validation requires --data-parallel-size > 1 on a MoE model; it is also priority-blind.
"""
from __future__ import annotations

import os
import time

DEFAULTS = {
    # vllm_cadence: tuned over {4, 8, 16, 32} once, then fixed (the PR has no default other than 1 = off)
    'AIOLOS_CADENCE_N': 8,
    # Autellix: the paper does not give K, the queue ranges, quanta, beta or the scheduling interval N
    'AUTELLIX_K': 8,             # number of queues
    'AUTELLIX_Q0_S': 1.0,        # Q1 = [0, Q0); Q_i = [Q0*2^(i-2), Q0*2^(i-1)) for 2 <= i < K; Q_K open-ended
    'AUTELLIX_BETA': 10.0,       # anti-starvation threshold on wait / service
    # fairness audit (round 7): 0 = no slot displacement (priority waiting order + vLLM's KV-shortage preemption only)
    'AUTELLIX_DISPLACE': 1,
    # PR #65283: --priority-prefill-budget-cap-tokens (PR default 16)
    'PR65283_CAP_TOKENS': 16,
    # quantum of queue i = Q0 * 2^(i-1) seconds of model time; scheduling interval N = 1 (every engine step)
}


def _env(name: str) -> float:
    return float(os.environ.get(name, DEFAULTS[name]))


# ----------------------------------------------------------------------------------------------- vllm_cadence ---
class CadenceMixin:
    def _init_cadence(self) -> None:
        self._cad_n = int(_env('AIOLOS_CADENCE_N'))
        self._cad_steps = 0          # executed (non-empty) steps on the fixed grid

    def schedule(self, throttle_prefills: bool = False):
        throttle = throttle_prefills or (self._cad_n > 1 and self._cad_steps % self._cad_n != 0)
        out = super().schedule(throttle)
        if getattr(out, 'total_num_scheduled_tokens', 0) > 0:
            self._cad_steps += 1
        return out


# --------------------------------------------------------------------------------------------------- autellix ---
def autellix_queue(service: float, k: int, q0: float) -> int:
    """1-based queue index for a program service value (Q1 = [0, q0), doubling ranges, Q_K open-ended)."""
    i, hi = 1, q0
    while i < k and service >= hi:
        i += 1
        hi *= 2
    return i


def autellix_quantum(q: int, q0: float) -> float:
    return q0 * 2 ** (q - 1)


class AutellixMixin:
    def _init_autellix(self) -> None:
        self._ax_k, self._ax_q0, self._ax_beta = int(_env('AUTELLIX_K')), _env('AUTELLIX_Q0_S'), _env('AUTELLIX_BETA')
        self._ax_pt: dict = {}       # program id -> {'service': s, 'wait': s}
        self._ax_c: dict = {}        # request id -> call state
        self._ax_last_out = None
        self._ax_last_sched = time.monotonic()
        self._ax_prev_sched: set = set()
        self._ax_stats = {'demotions': 0, 'promotions': 0, 'displacements': 0}
        self._ax_sched_t: dict = {}  # id(scheduler_output) -> schedule time
        self._ax_displace = int(_env('AUTELLIX_DISPLACE')) == 1
        self._ax_stats_last = time.monotonic()

    @staticmethod
    def _ax_pid(req) -> str:
        sp = getattr(req, 'sampling_params', None)
        x = (getattr(sp, 'extra_args', None) or {}) if sp is not None else {}
        pid = x.get('aiolos_prog_id')
        return str(pid) if pid is not None else 'r:' + req.request_id

    def _ax_call(self, req) -> dict:
        c = self._ax_c.get(req.request_id)
        if c is None:                                        # arrival (Alg. 1 lines 9-14)
            pid = self._ax_pid(req)
            pd = self._ax_pt.setdefault(pid, {'service': 0.0, 'wait': 0.0})
            sp = getattr(req, 'sampling_params', None)
            att = ((getattr(sp, 'extra_args', None) or {}) if sp is not None else {}).get('aiolos_attained')
            if att is not None:   # multi-replica: Autellix's process table is global; router sends cluster service
                pd['service'] = max(pd['service'], float(att))
            q = autellix_queue(pd['service'], self._ax_k, self._ax_q0)
            c = self._ax_c[req.request_id] = {'pid': pid, 'service': pd['service'], 'q': q,
                                              'quanta': autellix_quantum(q, self._ax_q0), 'model_time': 0.0,
                                              'wait': 0.0}
        return c

    def _ax_tick(self, now: float) -> None:
        """Waiting time, demotion and anti-starvation for every live call (Alg. 1 lines 15-31)."""
        dt = min(max(0.0, now - self._ax_last_sched), 1.0)
        self._ax_last_sched = now
        for req in list(self.running) + list(self.waiting) + list(getattr(self, 'skipped_waiting', [])):
            c = self._ax_call(req)
            if req.request_id not in self._ax_prev_sched:
                c['wait'] += dt
            if c['quanta'] <= 0 and c['q'] < self._ax_k:               # demotion
                c['q'] += 1
                c['quanta'] = autellix_quantum(c['q'], self._ax_q0)
                self._ax_stats['demotions'] += 1
            pd = self._ax_pt[c['pid']]
            service = pd['service'] + c['model_time']
            if service > 0 and (pd['wait'] + c['wait']) / service >= self._ax_beta and c['q'] > 1:   # anti-starvation
                c['q'] = 1
                c['quanta'] = autellix_quantum(1, self._ax_q0)
                c['wait'] = c['model_time'] = 0.0
                self._ax_stats['promotions'] += 1
            req.priority = c['q']

    def _ax_reorder(self, now: float) -> None:
        for qname in ('waiting', 'skipped_waiting'):
            q = getattr(self, qname, None)
            if q is not None and hasattr(q, '_heap'):
                import heapq
                heapq.heapify(q._heap)
        self.running.sort(key=lambda r: (r.priority, r.arrival_time))
        cap = getattr(self, 'max_num_running_reqs', None)
        if cap is None or not self.waiting or not self._ax_displace:
            return
        # Alg. 1 rebuilds the batch in queue order: every waiting call that outranks a running call displaces one
        better = sorted(r.priority for r in self.waiting)
        i = 0
        while i < len(better) and self.running:
            if cap - len(self.running) > i:                           # a free slot already exists for better[i]
                i += 1
                continue
            if self.running[-1].priority <= better[i]:                # running calls all outrank the rest
                break
            victim = self.running.pop()                               # lowest-priority running call
            self._preempt_request(victim, now)
            self._ax_stats['displacements'] += 1

    def schedule(self, throttle_prefills: bool = False):
        now = time.monotonic()
        self._ax_tick(now)
        self._ax_reorder(now)
        out = super().schedule(throttle_prefills)
        self._ax_prev_sched = set((getattr(out, 'num_scheduled_tokens', None) or {}).keys())
        if now - self._ax_stats_last >= 30:                          # diagnostics only (no effect on decisions)
            import json
            print('AUTELLIX_STATS ' + json.dumps(self._ax_stats), flush=True)
            self._ax_stats_last = now
        self._ax_sched_t[id(out)] = now
        if len(self._ax_sched_t) > 64:
            self._ax_sched_t.pop(next(iter(self._ax_sched_t)))
        return out

    def update_from_output(self, scheduler_output, model_runner_output):
        now = time.monotonic()
        # this step's feedforward time: from when it could start (its own schedule time, or the previous step's
        # output if the engine was busy) to its output -- idle gaps before an arrival are not charged
        sched_t = self._ax_sched_t.pop(id(scheduler_output), None)
        cands = [x for x in (self._ax_last_out, sched_t) if x is not None]
        start = max(cands) if cands else None
        if start is not None:
            dur = min(max(0.0, now - start), 2.0)
            for rid in (getattr(scheduler_output, 'num_scheduled_tokens', None) or {}):
                c = self._ax_c.get(rid)
                if c is not None:
                    c['model_time'] += dur
                    c['quanta'] -= dur
        self._ax_last_out = now
        return super().update_from_output(scheduler_output, model_runner_output)

    def _ax_finish(self, request_id: str) -> None:
        c = self._ax_c.pop(request_id, None)
        if c is not None:                                             # Alg. 1 line 4 (+ wait for anti-starvation)
            pd = self._ax_pt.setdefault(c['pid'], {'service': 0.0, 'wait': 0.0})
            pd['service'] = max(pd['service'], c['service'] + c['model_time'])
            pd['wait'] += c['wait']

    def _free_request(self, request, *args, **kwargs):
        self._ax_finish(request.request_id)
        return super()._free_request(request, *args, **kwargs)


# --------------------------------------------------------------------------------------------------- pr65283 ---
class Pr65283Mixin:
    def _init_pr65283(self) -> None:
        self._pr_n = int(_env('PR65283_CAP_TOKENS'))
        self._pr_wait_steps: dict = {}      # rid of a waiting holder -> steps it was not admitted
        self._pr_stats = {'held_steps': 0, 'held_requests': 0}
        self._pr_stats_last = time.monotonic()

    def _pr_free_kv_tokens(self) -> int:
        try:
            m = self.kv_cache_manager
            return int(m.block_pool.get_num_free_blocks()) * int(getattr(self, 'block_size', 16) or 16)
        except Exception:
            return 1 << 30

    @staticmethod
    def _pr_prefilling(req) -> bool:
        return req.num_computed_tokens < req.num_tokens - 1

    def _pr_holders_priority(self):
        n = self._pr_n
        ps = [r.priority for r in self.running
              if r.num_output_tokens + (1 if getattr(r, 'num_output_placeholders', 0) else 0) < n]
        cap = getattr(self, 'max_num_running_reqs', None)
        if self.waiting and (cap is None or len(self.running) < cap):
            w = self.waiting.peek_request() if hasattr(self.waiting, 'peek_request') else next(iter(self.waiting))
            if w.num_tokens <= self._pr_free_kv_tokens():
                k = self._pr_wait_steps.get(w.request_id, 0)
                if k < n:
                    self._pr_wait_steps[w.request_id] = k + 1
                    ps.append(w.priority)
        return min(ps) if ps else None

    def schedule(self, throttle_prefills: bool = False):
        fp = self._pr_holders_priority()
        held_running, held_waiting = [], []
        if fp is not None:
            held_running = [r for r in self.running if r.priority > fp and self._pr_prefilling(r)
                            and r.num_tokens - r.num_computed_tokens > 1]
            held_waiting = [r for r in self.waiting if r.priority > fp]
        if held_running or held_waiting:
            self._pr_stats['held_steps'] += 1
            self._pr_stats['held_requests'] += len(held_running) + len(held_waiting)
            order = {r.request_id: i for i, r in enumerate(self.running)}
            hr = {r.request_id for r in held_running}
            self.running = [r for r in self.running if r.request_id not in hr]
            if held_waiting:
                self.waiting.remove_requests(held_waiting)
        cap_cut = len(held_running) if held_running and hasattr(self, 'max_num_running_reqs') else 0
        if cap_cut:                       # held running requests keep their slots (see prio_gate.py)
            self.max_num_running_reqs -= cap_cut
        try:
            out = super().schedule(throttle_prefills)
        finally:
            if cap_cut:
                self.max_num_running_reqs += cap_cut
            if held_running:
                merged = self.running + held_running
                merged.sort(key=lambda r: order.get(r.request_id, len(order)))
                self.running = merged
            for r in held_waiting:
                self.waiting.add_request(r) if hasattr(self.waiting, 'add_request') else self.waiting.prepend_request(r)
        now = time.monotonic()
        if now - self._pr_stats_last >= 30:
            import json
            print('PR65283_STATS ' + json.dumps(self._pr_stats), flush=True)
            self._pr_stats_last = now
        return out

    def _free_request(self, request, *args, **kwargs):
        self._pr_wait_steps.pop(request.request_id, None)
        return super()._free_request(request, *args, **kwargs)


try:
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler

    class CadenceScheduler(CadenceMixin, AsyncScheduler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._init_cadence()

    class AutellixScheduler(AutellixMixin, AsyncScheduler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._init_autellix()

    class Pr65283Scheduler(Pr65283Mixin, AsyncScheduler):
        """Requires --scheduling-policy priority."""
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._init_pr65283()
except ImportError:
    CadenceScheduler = AutellixScheduler = Pr65283Scheduler = None
