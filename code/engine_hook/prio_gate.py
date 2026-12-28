"""Program-priority prefill gate for vLLM 0.30 V1, loaded without forking vLLM:

  PYTHONPATH=<this dir> vllm serve <model> --scheduler-cls prio_gate.PrioGateScheduler ...

Per-request metadata from the proxy (OpenAI API field `vllm_xargs` -> SamplingParams.extra_args):
  aiolos_rank        float, lower = more urgent (the program's remaining-work key, e.g. Stage SJP index)
  aiolos_pred_out    int, predicted output tokens of this call
  aiolos_new_tokens  int, optional: tokens appended since the program's previous call (upper bound on genuinely
                     new prefill; covers CPU-tier hits that the local GPU prefix lookup cannot see)
Requests without aiolos_rank are never gated and never count as higher priority (plain vLLM behaviour).

Rule ('sprint2'), every engine step, for each request whose prompt is not fully prefilled (running chunk or waiting):
  Tp   = remaining uncached prefill tokens * AIOLOS_PREFILL_S_PER_TOK
  H_s  = decoding requests with a strictly smaller rank whose predicted remaining decode time Td < Tp
         (they would finish before this prefill would)
  pause iff H_s non-empty and |H_s| * Tp > max_{h in H_s} Td(h)
Td(h) = predicted remaining output tokens * decode step time. The decode step time comes from a calibrated batch
model step(b) = AIOLOS_STEP_BASE_S + AIOLOS_STEP_PER_SEQ_S * b (b = running decodes; fit from an idle-engine probe).
Measuring gaps between schedule() calls is NOT a step time in vLLM 0.30: the engine core schedules ahead while the
previous batch executes (measured gaps of 0.6 ms vs 16-23 ms real steps on Qwen3-30B-A3B TP2). StepTimer (EMA over
decode-only gaps) is kept only as a diagnostic.
Pausing withholds the request from this step (vLLM's own skip semantics: computed chunks stay in KV, nothing lost).
AIOLOS_V8_UNIFIED=1 (arm v12_unified): _v12_horizon applies the unified E1 + E2 + E3 rule of v8_core (diagnostics:
u_* fields of AIOLOS_GATE_STATS). v12.4 diagnostics (never on by default): AIOLOS_V12_CV=1 restores E1's finite-slack
discount (arm v12_unified_slack), AIOLOS_V12_E2_PHI=0 credits the renewal in full (Theorem 1 = v12.3, arm
v12_unified_phi0), AIOLOS_V12_E2_RENEWAL=0 drops it (Eq. 9, arm v12_unified_noren), AIOLOS_V12_E3=0 disables E3
(arm v12_unified_noe3), AIOLOS_V12_E1_AGG=sum replaces E1's critical-path max by the legacy sum (arm v12_unified_e1sum).
"""
from __future__ import annotations

import bisect
import collections
import json
import math
import os
import time
from dataclasses import dataclass

try:                                    # v8 (AIOLOS_V8=1): shared with analysis/program_sim.py
    import v8_core
except ImportError:                     # pragma: no cover - engine_hook is always on PYTHONPATH with this file
    v8_core = None


@dataclass
class View:
    rid: str
    rank: float | None
    remaining_prefill: int      # uncached prompt tokens still to prefill (0 for decoding requests)
    remaining_out: float        # predicted remaining output tokens (decoders)
    prog: str | None = None     # program id (aiolos_prog_id); None for program-blind requests
    attained: float | None = None   # program's completed GPU work (aiolos_attained); None if program-blind


def unit_of(v: 'View') -> str:
    """Accounting unit: the program when the client sent aiolos_prog_id, else the single request."""
    return v.prog if v.prog is not None else 'r:' + v.rid


def order_waiting(reqs: list, rank_of, prog_of, holds_kv=None) -> list:
    """Program-grouped waiting order (pure function). Each program's waiting requests form one group keyed by the
    program's best (lowest) remaining-work rank -- the client's rank already includes expected work of sibling branches
    still out at tools -- so the engine admits whole programs in program-SRPT order instead of interleaving branches of
    different programs; FCFS inside a group and among equal keys. Requests without a rank keep FCFS order at the end;
    requests without a program id are their own group. Apply this order separately within the KV-holding
    and unallocated requests: a new sibling must not jump ahead with its KV-holding program mate."""
    key, first = {}, {}
    for i, r in enumerate(reqs):
        g = prog_of(r) or ('r:', i)
        rk = rank_of(r)
        first.setdefault(g, i)
        if rk is not None:
            key[g] = min(key.get(g, rk), rk)
    def k(ir):
        i, r = ir
        g = prog_of(r) or ('r:', i)
        unallocated = holds_kv is not None and not holds_kv(r)
        return (unallocated, g not in key, key.get(g, 0.0), first[g], i)
    return [r for _, r in sorted(enumerate(reqs), key=k)]


def gate_decision(prefills: list[View], decoders: list[View], step_s: float, s_per_tok: float,
                  kv_usage: float = 1.0, kv_min: float = 0.0, rank_margin: float = 1.0,
                  rule: str = 'sprint2', budget: dict | None = None, protect_progress: bool = False,
                  chunk_tokens: int = 8192) -> set[str]:
    """Pure function: ids of prefilling requests to withhold this step.

    Exchange argument. Running prefill v now delays every higher-priority decoder by ~Tp; withholding v until the
    k-th such decoder (sorted by Td) finishes delays v by Td_k. Pause iff for some k:
        units(Td <= Td_k) * Tp > Td_k
    where a *unit* is whatever completes when a decode finishes:
      - request-level (no aiolos_prog_id): each request is a unit;
      - program-level (aiolos_prog_id): each DISTINCT program is a unit (8 sibling branch decodes of one fork-join
        program finish one program, not eight jobs), and v's own program's decoders never pause v.
    rule='sprint2'  : only k with Td_k < Tp (the validated gate). Here units >= 1 already implies the inequality,
                      so sprint2 == "some protected higher-priority decoder finishes within Tp"; unit counting is
                      vacuous under sprint2.
    rule='horizon'  : all k (decoders with Td >= Tp count once enough units finish by Td_k). This is where
                      request- vs program-level counting differ.
    Do-no-harm guard (real-GPU lesson): act only when KV usage >= kv_min, and only protect decoders whose
    rank * rank_margin <= v.rank (near-equal noisy ranks never trigger a pause).
    budget (pause accounting): {unit: wall-clock seconds this unit has already been paused}; the cost of pausing v
    becomes Td_k + budget[unit(v)]. Each step re-decides with a fresh H_s (new short decoders keep arriving), so a
    pause meant to last Td_k chains into a much longer one; charging the time already paused bounds it. With a program
    id the unit is the PROGRAM (pauses of all its steps and branches add up, as they do in its JCT); without one it is
    the request (a single-request engine restarts the account at every new call of the same program).
    protect_progress: never pause a prefill whose program is past its midpoint (attained work >= predicted remaining
    work v.rank). Needs program state (aiolos_attained); a request without it is never protected."""
    if kv_usage < kv_min:
        return set()
    if rule == 'telescope':
        # One-step exchange under fixed decode trajectories (2026-12-12 derivation): mixing chunk c now inflates every
        # current decoder's step by delta; pausing it one step relocates it m steps later, where only the decoders
        # still running then pay. Pause iff N_escape * delta > t_d, N_escape = decoders whose predicted remaining
        # output fits within the prefill's m remaining chunks. Priority-agnostic; ranks only order the queue.
        out = set()
        for v in prefills:
            if v.remaining_prefill <= 0:
                continue
            m = math.ceil(v.remaining_prefill / chunk_tokens)
            delta = min(v.remaining_prefill, chunk_tokens) * s_per_tok
            n_escape = sum(1 for d in decoders if d.remaining_out <= m)
            if n_escape * delta > step_s:
                out.add(v.rid)
        return out
    ranked = [d for d in decoders if d.rank is not None]
    out = set()
    for v in prefills:
        if v.rank is None or v.remaining_prefill <= 0:
            continue
        if protect_progress and v.attained is not None and v.attained >= v.rank:
            continue
        tp = v.remaining_prefill * s_per_tok
        hs = sorted((d.remaining_out * step_s, d.prog if d.prog is not None else 'r:' + d.rid) for d in ranked
                    if d.rank * rank_margin <= v.rank and d.rank < v.rank
                    and (v.prog is None or d.prog != v.prog))
        paid = budget.get(unit_of(v), 0.0) if budget is not None else 0.0
        units = set()
        for td, u in hs:
            if rule == 'sprint2' and td >= tp:
                break
            units.add(u)
            if len(units) * tp > td + paid:
                out.add(v.rid)
                break
    return out


class StepTimer:
    """EMA of the decode-only step time; a gap is used only if the step that preceded it carried no prefill."""

    def __init__(self, init_s: float, cap_s: float, alpha: float = 0.2):
        self.step_s, self.cap, self.alpha = init_s, cap_s, alpha
        self._last: float | None = None
        self._last_decode_only = False

    def tick(self, now: float) -> None:
        if self._last is not None and self._last_decode_only:
            gap = now - self._last
            if 0 < gap <= self.cap:
                self.step_s = (1 - self.alpha) * self.step_s + self.alpha * gap
        self._last = now

    def record(self, num_scheduled_tokens: dict) -> None:
        """Called with SchedulerOutput.num_scheduled_tokens: decode-only iff every request got <= 1 token."""
        self._last_decode_only = bool(num_scheduled_tokens) and max(num_scheduled_tokens.values()) <= 1


def remaining_prefill(num_prompt: int, num_computed: int, cached_hit: int, new_tokens_hint: int | None) -> int:
    """Uncached prompt tokens still to prefill. For waiting requests num_computed is 0 before the prefix lookup, so
    the local cache hit is subtracted; the proxy hint bounds it further (CPU-tier hits are invisible locally)."""
    rem = max(0, num_prompt - max(num_computed, cached_hit))
    if new_tokens_hint is not None:
        rem = min(rem, max(0, int(new_tokens_hint)))
    return rem


class PrioGateMixin:
    """All gate logic; combined with vLLM's Scheduler below (tests combine it with a dummy base)."""

    def _init_gate(self) -> None:
        self._s_per_tok = float(os.environ.get('AIOLOS_PREFILL_S_PER_TOK', 1 / 6000))
        self._timer = StepTimer(float(os.environ.get('AIOLOS_DECODE_STEP_S', 0.03)),
                                float(os.environ.get('AIOLOS_STEP_CAP_S', 0.2)))      # diagnostic only
        self._kv_min = float(os.environ.get('AIOLOS_KV_MIN_USAGE', 0.0))   # usage counts referenced blocks only; cached prefixes are evicted from the LRU free queue at any usage -> off by default
        self._rank_margin = float(os.environ.get('AIOLOS_RANK_MARGIN', 2.0))
        self._rule = os.environ.get('AIOLOS_GATE_RULE', 'sprint2')
        assert self._rule in ('sprint2', 'horizon', 'telescope'), self._rule
        self._step_base = float(os.environ.get('AIOLOS_STEP_BASE_S', 0.0079))
        self._step_per_seq = float(os.environ.get('AIOLOS_STEP_PER_SEQ_S', 0.00093))
        self._paused_s: dict[str, float] = {}       # diagnostics: cumulative paused time per live request
        # activation counters, printed to the engine log every AIOLOS_STATS_EVERY_S seconds
        self._stats = {'steps': 0, 'gated_steps': 0, 'gated_request_steps': 0, 'distinct_gated': 0,
                       'paused_s_total': 0.0}
        self._seen_gated: set[str] = set()
        # wall-clock pause accounting per unit (program if aiolos_prog_id, else request); used by the budget rule
        self._budget_on = os.environ.get('AIOLOS_PAUSE_BUDGET', '0') == '1'
        self._protect_progress = os.environ.get('AIOLOS_PROTECT_PROGRESS', '0') == '1'
        self._order_waiting = os.environ.get('AIOLOS_ORDER_WAITING', '0') == '1'
        self._gate_off = os.environ.get('AIOLOS_GATE_OFF', '0') == '1'     # ordering only, never hold
        # AIOLOS_ALL_WAITING=1 (round 21, opt-in): govern vLLM 0.30's second waiting queue too. Structured-output calls
        # (and other blocked statuses) are enqueued in self.skipped_waiting, which the FCFS policy drains BEFORE
        # self.waiting; without this flag the hook never sees ~85% of our calls. Each step, every request in
        # skipped_waiting that vLLM could admit now is moved into self.waiting, so ordering, holds, Price 2' and the
        # KV diagnostics act on ONE queue (see _merge_skipped_waiting for the vLLM invariants kept).
        self._all_waiting = os.environ.get('AIOLOS_ALL_WAITING', '0') == '1'
        self._unit_paused: dict[str, float] = {}
        self._last_gated_units: set[str] = set()
        self._last_gated_n = 0
        self._last_t = time.monotonic()
        self._stats.update(paused_wall_s_total=0.0, unit_paused_wall_s_total=0.0)
        if self._all_waiting:
            self._stats.update(aw_moved=0, aw_blocked_steps=0, aw_blocked_req_steps=0)
        self._stats_every = float(os.environ.get('AIOLOS_STATS_EVERY_S', 30))
        self._stats_last = time.monotonic()
        # v8: engine-side online residuals (no client prediction); see engine_hook/v8_core.py
        self._v8 = os.environ.get('AIOLOS_V8', '0') == '1'
        # AIOLOS_V7_RESID=1: v7 rules (any AIOLOS_GATE_RULE) with rem_out = engine-side residual m(a) instead of the
        # max(1, pred_out - a) clamp (round-7 Bug-1 fix; e.g. the req_gate_ord_resid baseline)
        self._v7_resid = os.environ.get('AIOLOS_V7_RESID', '0') == '1' and not self._v8
        if self._v8 or self._v7_resid:
            est_mode = os.environ.get('AIOLOS_V8_ESTIMATOR', 'km').strip().lower()
            assert est_mode in ('km', 'point', 'nocensor', 'flatkm', 'mean', 'flatmean'), est_mode
            est_core = 'km' if est_mode == 'flatkm' else ('mean' if est_mode == 'flatmean' else est_mode)
            est_flat = est_mode in ('flatkm', 'flatmean')
            self._v8_agg = os.environ.get('AIOLOS_V8_AGG', 'sum').strip().lower()
            assert self._v8_agg in ('sum', 'max'), self._v8_agg
            self._v8_units = os.environ.get('AIOLOS_V8_UNITS', 'program').strip().lower()
            assert self._v8_units in ('program', 'request'), self._v8_units
            n_min = int(os.environ.get('AIOLOS_V8_N_MIN', '5'))
            window = int(os.environ.get('AIOLOS_V8_WINDOW', '4096'))
            tail_alpha = float(os.environ.get('AIOLOS_V8_ALPHA', '2.0'))
            self._v8_refit_s = float(os.environ.get('AIOLOS_V8_REFIT_S', '1.0'))
            self._v8_pools = v8_core.ResidualPools(
                n_min=n_min, window=window, tail_alpha=tail_alpha, estimator=est_core, flat=est_flat)
            self._v8_keys: dict[str, list] = {}         # rid -> output-length pool keys (fixed at first sight)
            self._v8_last_out: dict[str, int] = {}      # program -> its previous output length
            self._v8_arr = collections.deque(maxlen=256)   # programs entering decode per step (lambda)
            self._v8_prev_pf: set[str] = set()
            self._v8_fit_t = 0.0
            self._v8_m0_cache: dict = {}      # per-refit cache for age==0 mean_residual(keys, 0)
            self._v8_cpu_us = collections.deque(maxlen=4096)  # per-step hook CPU overhead (us) for ICML overhead table
            # decode attention streams every running context's KV each step (kv_bytes / HBM bandwidth per token):
            # Qwen3-30B-A3B TP2 ~1.07e-7 s, Llama-3.1-8B TP1 ~1.7e-7 s; validated in analysis/program_sim.py
            self._step_per_kv = float(os.environ.get('AIOLOS_STEP_PER_KVTOK_S', 1.07e-7))
            # horizon (default since round 11: wins 7/7 real-GPU A/Bs vs sprint2 on MoE + dense, offload + tight KV)
            # | sprint2 (conservative ablation: holds only for decodes that end before the prefill would)
            # | onestep (rejected offline)
            self._v8_rule = os.environ.get('AIOLOS_V8_RULE', 'horizon')
            assert self._v8_rule in ('sprint2', 'horizon', 'onestep'), self._v8_rule
            self._stats.update(v8_lambda=0.0, v8_observed=0)
            # Price 2 (round 15, opt-in): HBM prefix residency of tool-waiting programs (v8_core.kv_residency_holds)
            self._v8_kv = os.environ.get('AIOLOS_V8_KV', '0') == '1'
            if self._v8_kv:
                self._kv_warm: dict[str, int] = {}          # program -> warm prefix tokens (latest context, max sibling)
                self._kv_period: dict[str, int] = {}        # program -> max finished context in its current busy period
                self._kv_idle_since: dict[str, float] = {}  # program -> time it last had no running request
                self._kv_dead: set[str] = set()             # programs the client reported finished
                self._kv_hold_since: dict[str, float] = {}  # rid -> when Price 2 started holding it (ski rental)
                self._stats.update(kv_holds=0, kv_hold_steps=0, kv_evicted_progs=0, kv_dormant_offload=0)
            # Price 2' (round 19, opt-in AIOLOS_V8_KV=2, arm v8_kv2): protect waiting requests whose prefix is resident
            # but unpinned (v8_core.resident_first_holds). AIOLOS_KV_DIAG=1 records the same residency counters on any
            # v8 arm without changing a decision (cached tokens lost between arrival and admission).
            self._v8_kv2 = os.environ.get('AIOLOS_V8_KV', '0') == '2'
            # v12 unified theory (AIOLOS_V8_UNIFIED=1, arm v12_unified): E1 critical path + E2 renewal exchange + E3
            # working-set knee (v8_core, section 'v12'). Replaces Fix 3's cold guard, Price 2 / 2' and the rho switch:
            # those stay available to the other arms but are forced off here.
            self._v12 = self._v8 and os.environ.get('AIOLOS_V8_UNIFIED', '0') == '1'
            if self._v12:
                # E1 is the critical-path definition of W_P; AIOLOS_V12_E1_AGG=sum = diagnostic ablation (legacy sum)
                self._v8_agg = 'sum' if os.environ.get('AIOLOS_V12_E1_AGG', 'max').strip().lower() == 'sum' else 'max'
                self._v8_kv = self._v8_kv2 = False
                self._u_restore = float(os.environ.get('AIOLOS_RESTORE_S_PER_TOK', 6.5e-6))   # PCIe reload s/token
                self._u_cv = os.environ.get('AIOLOS_V12_CV', '0') == '1'     # 1 = diagnostic: E1 finite slack (v12.1-3)
                self._u_e2_ren = os.environ.get('AIOLOS_V12_E2_RENEWAL', '1') == '1'  # 0 = diagnostic: Eq. 9 (no renewal)
                self._u_phi = os.environ.get('AIOLOS_V12_E2_PHI', '1') == '1'  # 0 = diagnostic: full credit (Theorem 1)
                self._u_e3_on = os.environ.get('AIOLOS_V12_E3', '1') == '1'           # 0 = diagnostic: E3 disabled
                self._u_n_min = n_min
                self._u_gap = v8_core.Residual(window, tail_alpha=tail_alpha)      # tool gaps (ms)
                self._u_ia = v8_core.Residual(window, tail_alpha=tail_alpha)       # new-program inter-arrivals (ms)
                self._u_prog: dict[str, v8_core.UnifiedProg] = {}    # live programs
                self._u_dormant: dict[str, v8_core.UnifiedProg] = {} # idle beyond every observed gap (no notice yet)
                self._u_done: set[str] = set()                       # finished (client notice)
                self._u_new_w = collections.deque(maxlen=window)     # first-phase W of new programs
                self._u_new_w_sorted: list[float] = []
                self._u_last_arrival: float | None = None
                self._u_returns = 0
                self._u_finishes = 0
                self._stats.update(u_e2_holds=0, u_e2_eq9_would_hold=0, u_e2_renewal_releases=0,
                                   u_e1_noncritical_holds=0, u_e2_entries_mean=0.0, u_e3_holds=0,
                                   u_e3_admits=0, u_e3_ws_ratio=0.0, u_e3_ws_ratio_max=0.0, u_e3_omega_mean=0.0,
                                   u_e3_fast_steps=0, u_e3_steps=0, u_gap_n=0, u_p_cont=1.0, u_new_programs=0,
                                   u_idle_progs=0, u_dormant=0, u_resurrected=0, u_deadlock_releases=0,
                                   u_forecast_active_steps=0, u_e2_credit_mean=1.0)
                self._u_entries_acc = [0.0, 0]
                self._u_credit_acc = [0.0, 0]
            self._cold_warm: dict[str, int] = {}
            self._cold_guard = (not self._v12 and os.environ.get('AIOLOS_V8_COLD') == '1' and self._v8_agg == 'max'
                                and self._v8_units == 'program' and self._v8_rule == 'horizon'
                                and not self._budget_on and not (self._v8_kv or self._v8_kv2))
            if self._cold_guard:
                self._stats['v8_cold_released'] = 0
                self._stats['v8_cold_suppressed_steps'] = 0
                self._stats['v8_cold_rho'] = 0.0
            self._kv_diag = self._v8_kv2 or os.environ.get('AIOLOS_KV_DIAG', '0') == '1'
            if self._v8_kv2:
                self._kv2_since: dict[str, float] = {}      # rid -> first Price-2' hold (reset only on admission)
                self._stats.update(kv2_protect_steps=0, kv2_protected=0, kv2_unheld_from_p1=0, kv2_holds_waiting=0,
                                   kv2_holds_running_prefill=0, kv2_dormant_offload=0, kv2_buy_max_s=0.0)
            if self._kv_diag:
                self._diag_arrival: dict[str, tuple] = {}  # rid -> (cached tokens, at-risk tokens) at first sight
                self._stats.update(kv_wait_resident=0, kv_diag_admitted=0, kv_diag_cached_at_arrival=0,
                                   cached_lost_while_waiting=0, kv_diag_lost_admissions=0,
                                   kv_diag_admitted_kv_ge80=0, kv_diag_lost_kv_ge80=0)
        else:
            self._v8_kv = False
            self._v8_kv2 = False
            self._kv_diag = False
            self._v12 = False

    def _kv_usage(self) -> float:
        try:
            return float(self.kv_cache_manager.usage)
        except Exception:
            return 1.0

    def step_model(self, n_decoders: int) -> float:
        return self._step_base + self._step_per_seq * max(1, n_decoders)

    def _cached_tokens(self, req) -> int:
        try:
            _, n, _ = self.kv_cache_manager.coordinator.find_longest_cache_hit(req.block_hashes, req.num_tokens - 1)
            return int(n)
        except Exception:
            return 0

    def _resident(self, req) -> tuple[int, int]:
        """(cached prefix tokens, at-risk tokens): at-risk = cached blocks with ref_cnt 0, i.e. sitting in the LRU free
        queue where the next allocation can evict them (blocks pinned by running requests are safe)."""
        try:
            blocks, n, _ = self.kv_cache_manager.coordinator.find_longest_cache_hit(req.block_hashes, req.num_tokens - 1)
            g = blocks[0] if blocks else []
            return int(n), int(self.block_size) * sum(1 for b in g if b.ref_cnt == 0 and not getattr(b, 'is_null', False))
        except Exception:
            return 0, 0

    @staticmethod
    def _xargs(req):
        sp = getattr(req, 'sampling_params', None)
        return (getattr(sp, 'extra_args', None) or {}) if sp is not None else {}

    def _remaining_prefill(self, req, waiting: bool, xargs) -> int:
        # A preemption also evicts generated tokens. Only offloaded, uninterrupted calls can use a suffix hint.
        preempted = getattr(req, 'num_preemptions', 0) > 0
        total = int(getattr(req, 'num_tokens', req.num_prompt_tokens)) if preempted else req.num_prompt_tokens
        if not waiting:
            return max(0, total - req.num_computed_tokens)
        cached = self._cached_tokens(req)
        hint = None
        if not preempted and getattr(self, 'connector', None) is not None:
            hint = xargs.get('aiolos_new_tokens')
        return remaining_prefill(total, req.num_computed_tokens, cached, hint)

    def _view(self, req, waiting: bool) -> View:
        x = self._xargs(req)
        rank = x.get('aiolos_rank')
        rem_pf = self._remaining_prefill(req, waiting, x)
        if self._v7_resid:
            rem_out = self._v8_pools.mean_residual(self._v8_keys_of(req), req.num_output_tokens)
        else:
            rem_out = max(1.0, float(x.get('aiolos_pred_out', 64)) - req.num_output_tokens)
        prog = x.get('aiolos_prog_id')
        att = x.get('aiolos_attained')
        return View(req.request_id, None if rank is None else float(rank), rem_pf, rem_out,
                    None if prog is None else str(prog), None if att is None else float(att))

    def _account(self, now: float) -> None:
        dt = min(max(0.0, now - self._last_t), 1.0)       # cap: an idle engine between calls is not a pause
        for u in self._last_gated_units:                 # a program with 8 paused branches is delayed once
            self._unit_paused[u] = self._unit_paused.get(u, 0.0) + dt
        self._stats['paused_wall_s_total'] += dt * self._last_gated_n
        self._stats['unit_paused_wall_s_total'] += dt * len(self._last_gated_units)
        self._last_t = now

    def schedule(self, throttle_prefills: bool = False):
        now0 = time.monotonic()
        self._timer.tick(now0)
        self._account(now0)
        promoted = self._merge_skipped_waiting() if self._all_waiting else ()
        pre_wait = ({r.request_id: r for r in self._all_waiting_reqs()} if self._kv_diag and (self._v8 or self._all_waiting)
                    else None)
        if self._order_waiting and not self._v8 and len(self.waiting) > 1 and isinstance(self.waiting, collections.deque):
            def rank_of(r):
                v = self._xargs(r).get('aiolos_rank')
                return None if v is None else float(v)
            new = order_waiting(list(self.waiting), rank_of, lambda r: self._xargs(r).get('aiolos_prog_id'),
                                lambda r: self._holds_waiting_kv(r, promoted))
            self.waiting.clear()
            self.waiting.extend(new)
        if self._v8:
            gated, unit_by_rid = self._v8_prepare(now0, promoted)
            if self._gate_off:
                return self._schedule_ungated(throttle_prefills, pre_wait)
        else:
            if self._gate_off:                    # ordering only: no views, no gate work
                return self._schedule_ungated(throttle_prefills)
            if self._v7_resid and now0 - self._v8_fit_t >= self._v8_refit_s:
                self._v8_pools.set_inflight((self._v8_keys_of(r), int(r.num_output_tokens)) for r in self.running
                                            if r.num_output_tokens > 0)
                self._v8_pools.fit()
                self._v8_fit_t = now0
            views = [self._view(r, False) for r in self.running]
            decoders = [v for v in views if v.remaining_prefill == 0]
            prefills = [v for v in views if v.remaining_prefill > 0]
            prefills += [self._view(r, True) for r in self.waiting]
            self._step_s = self.step_model(len(decoders))
            if self._kv_diag and self._all_waiting:
                self._kv_diag_waiting()
            gated = gate_decision(prefills, decoders, self._step_s, self._s_per_tok, self._kv_usage(),
                                  self._kv_min, self._rank_margin, self._rule,
                                  self._unit_paused if self._budget_on else None, self._protect_progress,
                                  int(getattr(self, 'max_num_scheduled_tokens', 8192) or 8192))
            unit_by_rid = {v.rid: unit_of(v) for v in prefills}
        self._last_gated_units = {unit_by_rid[r] for r in gated if r in unit_by_rid}
        self._last_gated_n = len(gated)
        held_running = [r for r in self.running if r.request_id in gated]
        held_waiting = [r for r in self.waiting if r.request_id in gated]
        if gated:
            order = {r.request_id: i for i, r in enumerate(self.running)}
            self.running = [r for r in self.running if r.request_id not in gated]
            if held_waiting:
                self.waiting.remove_requests(held_waiting)
        # Held RUNNING requests keep their model-runner state slot. Hiding them from self.running would let vLLM
        # admit new requests into those slots (worker asserts "No free indices" once running+held+new exceeds
        # max_num_seqs; seen 2026-12-11 under program-grouped ordering at saturation). Lower the admission cap by
        # the number held for the duration of the call: identical admission whenever running+held <= max_num_seqs.
        cap_cut = len(held_running) if gated and hasattr(self, 'max_num_running_reqs') else 0
        if cap_cut:
            self.max_num_running_reqs -= cap_cut
        try:
            out = super().schedule(throttle_prefills)
        finally:
            if cap_cut:
                self.max_num_running_reqs += cap_cut
            if gated:
                merged = self.running + held_running
                merged.sort(key=lambda r: order.get(r.request_id, len(order)))
                self.running = merged
                for r in reversed(held_waiting):
                    self.waiting.prepend_request(r)
                for rid in gated:
                    self._paused_s[rid] = self._paused_s.get(rid, 0.0) + self._step_s
        self._timer.record(getattr(out, 'num_scheduled_tokens', {}) or {})
        if pre_wait is not None:
            self._kv_after_schedule(pre_wait, getattr(out, 'num_scheduled_tokens', {}) or {})
        st = self._stats
        st['steps'] += 1
        if gated:
            st['gated_steps'] += 1
            st['gated_request_steps'] += len(gated)
            st['paused_s_total'] += len(gated) * self._step_s
            new_ids = gated - self._seen_gated
            st['distinct_gated'] += len(new_ids)
            self._seen_gated |= new_ids
        self._emit_stats()
        return out

    def _emit_stats(self) -> None:
        """Print AIOLOS_GATE_STATS every AIOLOS_STATS_EVERY_S (cumulative counters)."""
        st = self._stats
        now = time.monotonic()
        if now - self._stats_last >= self._stats_every:
            st['decode_step_ms_model'] = round(1000 * getattr(self, '_step_s', 0.0), 2)
            st['kv_usage'] = round(self._kv_usage(), 3)
            st['schedule_gap_ms_ema'] = round(1000 * self._timer.step_s, 2)
            up = sorted(v for k, v in self._unit_paused.items() if not k.startswith('r:'))
            if up:
                st['prog_paused_s'] = {'n': len(up), 'p50': round(up[len(up) // 2], 2),
                                       'p95': round(up[int(0.95 * (len(up) - 1))], 2), 'max': round(up[-1], 2)}
            cpu_us = getattr(self, '_v8_cpu_us', None)
            if cpu_us:
                cu = sorted(cpu_us)
                st['hook_cpu_us'] = {'p50': round(cu[len(cu) // 2], 1),
                                     'p95': round(cu[int(0.95 * (len(cu) - 1))], 1),
                                     'p99': round(cu[int(0.99 * (len(cu) - 1))], 1)}
            print('AIOLOS_GATE_STATS ' + json.dumps(st), flush=True)
            self._stats_last = now

    # ---------------- v8 -----------------
    def _v8_keys_of(self, req) -> list:
        k = self._v8_keys.get(req.request_id)
        if k is None:
            x = self._xargs(req)
            if self._cold_guard:
                for p in x.get('aiolos_finished_progs') or ():
                    self._cold_warm.pop(str(p), None)
            if self._v12:
                self._u_first_sight(req, x)
            prog = x.get('aiolos_prog_id')
            new = x.get('aiolos_new_tokens')
            k = v8_core.out_keys(bool(x.get('aiolos_structured', False)),
                                 int(new if new is not None else req.num_prompt_tokens),
                                 self._v8_last_out.get(str(prog)) if prog is not None else None)
            self._v8_keys[req.request_id] = k
        return k

    def _v8_view(self, req, waiting: bool):
        x = self._xargs(req)
        # Clean Component 2 ablation (AIOLOS_V8_UNITS=request): drop program unit aggregation while keeping
        # aiolos_prog_id flowing into _v8_keys_of (Component 1 last_out bucket stays 100% intact).
        prog = None if getattr(self, '_v8_units', 'program') == 'request' else x.get('aiolos_prog_id')
        rem_pf = self._remaining_prefill(req, waiting, x)
        return v8_core.V8View(req.request_id, None if prog is None else str(prog), rem_pf,
                              int(req.num_output_tokens), self._v8_keys_of(req), not waiting,
                              int(req.num_prompt_tokens) + int(req.num_output_tokens))

    def _v8_prepare(self, now: float, promoted=()):
        """Phase-index waiting order, residual refit, lambda, one-step hold. Returns (gated rids, unit by rid)."""
        t_hook0 = time.perf_counter()
        run = [self._v8_view(r, False) for r in self.running]
        wait = [self._v8_view(r, True) for r in self.waiting]
        decoders = [v for v in run if v.remaining_prefill == 0]
        prefills = [v for v in run if v.remaining_prefill > 0] + wait
        self._v8_arr.append(len({v8_core.unit(v) for v in decoders if v.rid in self._v8_prev_pf}))
        self._v8_prev_pf = {v.rid for v in run if v.remaining_prefill > 0}
        if self._order_waiting and len(self.waiting) > 1 and isinstance(self.waiting, collections.deque):
            idx = v8_core.phase_index(run + wait, self._s_per_tok, agg=self._v8_agg)
            unit_of_rid = {v.rid: v8_core.unit(v) for v in wait}
            new = order_waiting(list(self.waiting), lambda r: idx.get(unit_of_rid[r.request_id], 0.0),
                                lambda r: unit_of_rid[r.request_id], lambda r: self._holds_waiting_kv(r, promoted))
            self.waiting.clear()
            self.waiting.extend(new)
        if now - self._v8_fit_t >= self._v8_refit_s:
            self._v8_pools.set_inflight((v.keys, v.age) for v in decoders)
            self._v8_pools.fit()
            self._v8_m0_cache.clear()
            if self._v12:
                self._u_refit(now)
            self._v8_fit_t = now
        lam = sum(self._v8_arr) / len(self._v8_arr)
        self._stats['v8_lambda'] = round(lam, 3)
        ctx = sum(int(getattr(r, 'num_computed_tokens', 0) or 0) for r in self.running)
        self._step_s = self.step_model(len(decoders)) + self._step_per_kv * ctx
        if self._kv_diag:
            self._kv_diag_waiting()
        if self._v12 and not self._gate_off:
            res = self._v12_horizon(now, run, wait, decoders, prefills)
            self._v8_cpu_us.append((time.perf_counter() - t_hook0) * 1e6)
            return res
        if self._v8_kv2 and not self._gate_off:
            gated, units = self._v8_horizon(now, run, wait, decoders, prefills, lam)
            pos = {r.request_id: i for i, r in enumerate(self.waiting)}      # ADMISSION order (post-sort)
            protect, held = self._kv2_price(now, run, sorted(wait, key=lambda v: pos.get(v.rid, len(pos))), decoders)
            self._stats['kv2_unheld_from_p1'] += len(gated & protect)
            if held:
                units.update({v.rid: v8_core.unit(v) for v in run + wait if v.rid in held})
            self._v8_cpu_us.append((time.perf_counter() - t_hook0) * 1e6)
            return (gated - protect) | held, units
        if self._v8_kv and not self._gate_off:
            gated, units = self._v8_horizon(now, run, wait, decoders, prefills, lam)
            pos = {r.request_id: i for i, r in enumerate(self.waiting)}      # ADMISSION order (post-sort)
            held = self._kv_price(now, run, sorted(wait, key=lambda v: pos.get(v.rid, len(pos))), gated)
            if held:
                units.update({v.rid: v8_core.unit(v) for v in wait if v.rid in held})
            self._v8_cpu_us.append((time.perf_counter() - t_hook0) * 1e6)
            return gated | held, units
        res = self._v8_horizon(now, run, wait, decoders, prefills, lam)
        self._v8_cpu_us.append((time.perf_counter() - t_hook0) * 1e6)
        return res

    def _v8_horizon(self, now, run, wait, decoders, prefills, lam):
        """Price 1: the horizon (default) / sprint2 / onestep prefill hold on the phase index."""
        if self._gate_off or not decoders:
            return set(), {}
        chunk = int(getattr(self, 'max_num_scheduled_tokens', 8192) or 8192)
        units = {v.rid: v8_core.unit(v) for v in prefills}
        if self._v8_rule == 'onestep':
            return v8_core.hold_decision(prefills, decoders, self._v8_pools, self._step_s, self._s_per_tok, chunk,
                                         lam), units
        # SRPT exchange on one index: priority = expected remaining time of each program's current GPU phase
        pr = v8_core.phase_remaining(decoders + prefills, self._v8_pools, self._s_per_tok, self._step_s,
                                     agg=self._v8_agg)

        def view(v):
            return View(v.rid, pr[v8_core.unit(v)], v.remaining_prefill, self._v8_pools.mean_residual(v.keys, v.age),
                        v.prog, None)
        # AIOLOS_PAUSE_BUDGET=1: charge each program's accumulated wall-clock pause into the cost of holding it again
        # (hold iff units * Tp > Td_k + paused_P) -- a parameter-free bound on repeated holds (round-12 fairness
        # ablation; off by default, so the default horizon rule is unchanged)
        gated = gate_decision([view(v) for v in prefills], [view(v) for v in decoders], self._step_s,
                              self._s_per_tok, 1.0, 0.0, 1.0, self._v8_rule,
                              self._unit_paused if self._budget_on else None, False, chunk)
        if gated and self._cold_guard:
            try:
                cap = int(self.kv_cache_manager.block_pool.num_gpu_blocks) * int(self.block_size)
            except Exception:
                cap = 0
            if cap > 0 and self._step_per_kv > 0:
                rho = (cap * self._step_per_kv) / max(self._step_base, 1e-9)
                self._stats['v8_cold_rho'] = round(rho, 3)
                if cap * self._step_per_kv <= self._step_base:
                    by_id = {v.rid: v for v in wait}
                    ordered = [by_id[r.request_id] for r in self.waiting if r.request_id in by_id]
                    ds = [view(d) for d in decoders]
                    for v in v8_core.cold_candidates(run, ordered, decoders, gated, self._cold_warm,
                                                     self._v8_pools, cap):
                        if not gate_decision([view(v)], ds, self._step_s, self._s_per_tok,
                                             rule='horizon', budget=self._unit_paused):
                            gated.remove(v.rid)
                            self._stats['v8_cold_released'] = self._stats.get('v8_cold_released', 0) + 1
                            break
                else:
                    self._stats['v8_cold_suppressed_steps'] = self._stats.get('v8_cold_suppressed_steps', 0) + 1
        return gated, units

    # ---------------- v12 unified theory: E1 + E2 + E3 (v8_core 'v12' section) -----------------
    def _u_pid(self, req) -> str | None:
        p = self._xargs(req).get('aiolos_prog_id')
        return None if p is None else str(p)

    def _u_first_sight(self, req, x) -> None:
        """First time a request is visible: finish notices, tool-gap ends (uncensored gaps), new programs
        (inter-arrival samples), and the busy-period growth d_Q (new prompt tokens) that E3 charges on a return."""
        now = time.monotonic()
        for p in x.get('aiolos_finished_progs') or ():
            p = str(p)
            if p in self._u_done:
                continue
            st = self._u_prog.pop(p, None) or self._u_dormant.pop(p, None)
            if st is None:                    # never seen by this engine (e.g. served by another replica)
                continue
            self._u_done.add(p)
            self._u_finishes += 1
        prog = x.get('aiolos_prog_id')
        if prog is None:
            return
        prog = str(prog)
        prompt = float(max(1, int(req.num_prompt_tokens or 1)))
        st = self._u_prog.get(prog)
        if st is None and prog in self._u_dormant:
            st = self._u_prog[prog] = self._u_dormant.pop(prog)
            self._stats['u_resurrected'] += 1
        if st is not None:
            if st.idle_since is not None:     # a tool gap ended: uncensored observation
                self._u_gap.add((now - st.idle_since) * v8_core.MS)
                self._u_returns += 1
                st.idle_since = None
            new = x.get('aiolos_new_tokens')
            st.cur_growth += float(new) if new is not None else max(0.0, prompt - st.peak)
            return
        self._u_done.discard(prog)
        self._u_prog[prog] = v8_core.UnifiedProg(cur_growth=prompt)
        if self._u_last_arrival is not None:
            self._u_ia.add((now - self._u_last_arrival) * v8_core.MS)
        self._u_last_arrival = now
        self._stats['u_new_programs'] += 1

    def _u_on_free(self, request) -> None:
        """A call left the engine: update the program's context and busy-period growth; if no other call of it is in
        the engine, a tool gap (or the program's end) starts now."""
        prog = self._u_pid(request)
        st = self._u_prog.get(prog) if prog is not None else None
        if st is None:
            return
        out = float(int(request.num_output_tokens or 0))
        st.peak = max(st.peak, float(int(request.num_prompt_tokens)) + out)
        st.cur_growth += out
        rid = request.request_id
        sk = getattr(self, 'skipped_waiting', None) or ()
        for queue in (self.running, self.waiting, sk):
            for r in queue:
                if r.request_id != rid and self._u_pid(r) == prog:
                    return
        st.idle_since = time.monotonic()
        st.last_growth, st.cur_growth = st.cur_growth, 0.0

    def _u_refit(self, now: float) -> None:
        """Same 1 s cadence as the call-level pools: censor idle gaps and the open inter-arrival."""
        live = list(self._u_prog.values())
        self._u_gap.set_censored([(now - st.idle_since) * v8_core.MS for st in live if st.idle_since is not None])
        self._u_gap.fit()
        self._u_ia.set_censored([(now - self._u_last_arrival) * v8_core.MS] if self._u_last_arrival is not None
                                else [])
        self._u_ia.fit()
        self._u_new_w_sorted = sorted(self._u_new_w)
        # Dormant: idle longer than every completed gap ever observed (beyond the empirical support), no finish
        # notice yet. Dropped from E2 returns / E3 demand; resurrected on return.
        if self._u_gap.n >= self._u_n_min:
            g_max = max(self._u_gap.ev) / v8_core.MS
            for p in [p for p, st in self._u_prog.items() if st.idle_since is not None and now - st.idle_since > g_max]:
                self._u_dormant[p] = self._u_prog.pop(p)
        st = self._stats
        st['u_gap_n'] = self._u_gap.n
        st['u_p_cont'] = round(self._u_p_cont(), 4)
        st['u_idle_progs'] = sum(1 for s in self._u_prog.values() if s.idle_since is not None and s.admitted)
        st['u_dormant'] = len(self._u_dormant)

    def _u_p_cont(self) -> float:
        n = self._u_returns + self._u_finishes
        return self._u_returns / n if n else 1.0

    def _u_capacity(self) -> int:
        try:
            return int(self.kv_cache_manager.block_pool.num_gpu_blocks) * int(self.block_size)
        except Exception:
            return 0

    def _u_restore_s(self, tokens: float) -> float:
        """Time to restore an evicted prefix: PCIe reload with a CPU tier, full recompute without one."""
        per = self._u_restore if getattr(self, 'connector', None) is not None else self._s_per_tok
        return per * max(0.0, float(tokens))

    @staticmethod
    def _u_max_tokens(req):
        sp = getattr(req, 'sampling_params', None)
        mt = getattr(sp, 'max_tokens', None) if sp is not None else None
        return int(mt) if isinstance(mt, (int, float)) and mt > 0 else None

    def _v12_horizon(self, now, run, wait, decoders, prefills):
        """E1 + E2 + E3. Returns (gated rids, unit by rid). Invariants: E3 holds only WAITING calls of programs that
        were never admitted; E2 needs a decoder to hold anything; with nothing running at least one waiting call is
        always released."""
        stt = self._stats
        pools = self._v8_pools
        step = self._step_s
        spt = self._s_per_tok
        units = {v.rid: v8_core.unit(v) for v in prefills}
        req_of = {r.request_id: r for r in self.running}
        req_of.update((r.request_id, r) for r in self.waiting)
        # one residual per call per step, on the bounded support Y <= max_tokens (age==0 cached per refit epoch)
        m0_cache = self._v8_m0_cache
        m_of: dict = {}
        for v in run + wait:
            if v.age == 0:
                ck = v.keys[0] if v.keys else ()
                mv = m0_cache.get(ck)
                if mv is None:
                    mv = m0_cache[ck] = pools.mean_residual(v.keys, 0)
            else:
                mv = pools.mean_residual(v.keys, v.age)
            r = req_of.get(v.rid)
            m_of[v.rid] = v8_core.capped_residual(mv, self._u_max_tokens(r) if r is not None else None, v.age)
        # ---- E1: critical-path phase index W_P = max_r (Tp(r) + m(a_r) t_d) and exact branch slack s_v = W_P - W_v
        pr: dict = {}
        w_of: dict = {}
        if self._v8_agg == 'max':
            for v in decoders + prefills:
                u = v8_core.unit(v)
                w = v.remaining_prefill * spt + m_of[v.rid] * step
                w_of[v.rid] = w
                if w > pr.get(u, -1.0):
                    pr[u] = w
        else:                     # ablation: legacy sum_r Tp(r) + max_r m(a_r) t_d (v8_core.phase_remaining 'sum')
            pf: dict = {}
            dec: dict = {}
            for v in decoders + prefills:
                u = v8_core.unit(v)
                w_of[v.rid] = v.remaining_prefill * spt + m_of[v.rid] * step
                pf[u] = pf.get(u, 0.0) + v.remaining_prefill * spt
                dec[u] = max(dec.get(u, 0.0), m_of[v.rid] * step)
            pr = {u: pf[u] + dec[u] for u in pf}
        slack = None
        if self._u_cv:
            slack = {v.rid: max(0.0, pr[v8_core.unit(v)] - w_of[v.rid]) for v in prefills if v.remaining_prefill > 0}
        # ---- program table (raw program ids: independent of the AIOLOS_V8_UNITS view)
        view_of = {v.rid: v for v in run + wait}
        parts: dict = {}          # admitted prog -> footprint parts of all its calls in the engine
        run_parts: dict = {}      # admitted prog -> parts of its RUNNING calls
        warm_w: dict = {}         # admitted prog -> phase index W of its waiting calls (when they are served)
        cold: dict = {}           # unit -> [parts, rids, first position, best W]
        blind = 0.0               # calls without a program id that are running
        pos = 0
        for queue in (self.running, self.waiting):
            for r in queue:
                v = view_of.get(r.request_id)
                if v is None:
                    continue
                pos += 1
                x = self._xargs(r)
                p = x.get('aiolos_prog_id')
                p = None if p is None else str(p)
                part = (int(r.num_prompt_tokens), x.get('aiolos_new_tokens'), int(r.num_output_tokens or 0),
                        m_of[v.rid])
                stp = self._u_prog.get(p) if p is not None else None
                if v.started:
                    if stp is not None:
                        stp.admitted = True
                        stp.idle_since = None
                    elif p is None:
                        blind += v8_core.program_footprint([part])
                if stp is not None and (v.remaining_prefill > 0 or v.age == 0):
                    w = pr.get(v8_core.unit(v))
                    if w is not None:
                        stp.w_next = w        # latest phase index: the priority its next call is expected at
                if not v.started and (stp is None or not stp.admitted):
                    key = p if p is not None else 'r:' + r.request_id
                    c = cold.setdefault(key, [[], [], pos, math.inf])
                    c[0].append(part)
                    c[1].append(r.request_id)
                    c[3] = min(c[3], pr.get(v8_core.unit(v), math.inf))
                    if stp is not None and not stp.seen_w and v.remaining_prefill > 0:
                        stp.seen_w = True
                        self._u_new_w.append(pr.get(v8_core.unit(v), 0.0))
                elif p is not None:
                    parts.setdefault(p, []).append(part)
                    if v.started:
                        run_parts.setdefault(p, []).append(part)
                    else:
                        w = pr.get(v8_core.unit(v), math.inf)
                        warm_w[p] = min(warm_w.get(p, math.inf), w)
        for p, ps in parts.items():
            stp = self._u_prog.get(p)
            if stp is not None:
                stp.peak = max(stp.peak, v8_core.program_footprint([(a, b, c, 0.0) for a, b, c, _ in ps]))
        # ---- E3: concurrent-residency knee for NEW programs
        cap = self._u_capacity()
        e3_held: set = set()
        admitted: set = set()
        if cold and self._u_e3_on:
            d_run = blind                 # running calls: resident during P's horizon, whatever their priority
            warm = []                     # (W, extra footprint) of warm waiting calls: compete only if served first
            for p, ps in parts.items():
                l_run = v8_core.program_footprint(run_parts[p]) if p in run_parts else 0.0
                d_run += l_run
                if p in warm_w:
                    inc = v8_core.program_footprint(ps) - l_run
                    if inc > 0.0:
                        warm.append((warm_w[p], inc))
            warm.sort()
            warm_keys = [w for w, _ in warm]
            warm_pref, acc = [], 0.0
            for _, inc in warm:
                acc += inc
                warm_pref.append(acc)
            idle = []
            for s_ in self._u_prog.values():
                if s_.admitted and s_.idle_since is not None and s_.peak > 0:
                    g = now - s_.idle_since
                    idle.append((g, s_.peak, v8_core.residency_weight(self._u_gap, g, self._u_restore_s(s_.peak),
                                                                      self._u_n_min), s_.last_growth, s_.w_next))
            rf = v8_core.ResidencyForecast(self._u_gap, self._u_p_cont(), idle)
            base = d_run + rf.resident()
            order = sorted(cold.items(), key=lambda kv: (kv[1][3], kv[1][2]))
            needs = [(key, v8_core.program_footprint(ps), w) for key, (ps, rids, first, w) in order]
            stt['u_e3_steps'] += 1
            if cap <= 0 or d_run + acc + rf.upper() + sum(n for _, n, _ in needs) <= cap:
                admitted = {key for key, _, _ in needs}      # fits even if every idle program returned now
                stt['u_e3_fast_steps'] += 1
            else:
                cands = []
                for key, need, w in needs:
                    k = bisect.bisect_left(warm_keys, w)
                    ahead = warm_pref[k - 1] if k else 0.0
                    h = w if math.isfinite(w) else 0.0
                    cands.append((key, need, (lambda slack, a=ahead, h=h, w=w: rf.fits(h, w, slack - a)),
                                  ahead + rf.bound(w)))
                admitted, held_units, _ = v8_core.working_set_admits(cands, base, cap, bool(self.running))
                e3_held = {rid for u in held_units for rid in cold[u][1]}
            if cap > 0:
                ratio = (base + acc) / cap
                stt['u_e3_ws_ratio'] = round(ratio, 4)
                stt['u_e3_ws_ratio_max'] = round(max(stt['u_e3_ws_ratio_max'], ratio), 4)
            wm = rf.omega_mean()
            if wm is not None:
                stt['u_e3_omega_mean'] = round(wm, 4)
        # ---- E2: renewal-aware exchange (prefills already held by E3 are held anyway: not evaluated)
        e2_held, diag = set(), None
        if decoders:
            e2_pfs = [v for v in prefills if v.rid not in e3_held]
            if e2_pfs:
                idle_w = [(now - s.idle_since, s.w_next) for s in self._u_prog.values()
                          if s.admitted and s.idle_since is not None and s.w_next is not None]
                since = (now - self._u_last_arrival) if self._u_last_arrival is not None else 0.0
                fc = (v8_core.RenewalForecast(self._u_gap, self._u_p_cont(), idle_w, self._u_ia, since,
                                              self._u_new_w_sorted)
                      if self._u_e2_ren else None)
                credit = None
                if fc is not None and fc.active and self._u_phi:
                    # Theorem 1': renewal credit 1 - phi_v, phi_v = share of v's decode taken from the running decoders
                    n_d = len(decoders)
                    credit = {}
                    for v in e2_pfs:
                        r = req_of.get(v.rid)
                        ctx = (int(r.num_prompt_tokens) if r is not None else v.remaining_prefill) + m_of[v.rid]
                        credit[v.rid] = 1.0 - v8_core.service_transfer(n_d, step, self._step_per_seq,
                                                                       self._step_per_kv, ctx)

                def view(v):
                    return View(v.rid, pr[v8_core.unit(v)], v.remaining_prefill, m_of[v.rid], v.prog, None)
                e2_held, diag = v8_core.renewal_exchange_holds([view(v) for v in e2_pfs],
                                                               [view(d) for d in decoders],
                                                               step, spt, None, fc, slack=slack, credit=credit)
                if fc is not None and fc.active:
                    stt['u_forecast_active_steps'] += 1
        gated = e2_held | e3_held
        # ---- deadlock freedom: nothing running -> never hold every waiting call
        if gated and not self.running:
            head = next(iter(self.waiting), None)
            if head is not None and all(r.request_id in gated for r in self.waiting):
                gated.discard(head.request_id)
                stt['u_deadlock_releases'] += 1
        # ---- diagnostics (AIOLOS_GATE_STATS)
        stt['u_e2_holds'] += len(e2_held)
        stt['u_e3_holds'] += len(e3_held)
        stt['u_e3_admits'] += len(admitted)
        if diag is not None:
            stt['u_e2_eq9_would_hold'] += diag['eq9']
            stt['u_e2_renewal_releases'] += diag['released']
            stt['u_e1_noncritical_holds'] += diag['noncritical']
            self._u_entries_acc[0] += diag['entries_sum']
            self._u_entries_acc[1] += diag['entries_n']
            if self._u_entries_acc[1]:
                stt['u_e2_entries_mean'] = round(self._u_entries_acc[0] / self._u_entries_acc[1], 3)
            if credit:
                self._u_credit_acc[0] += sum(credit.values())
                self._u_credit_acc[1] += len(credit)
            if self._u_credit_acc[1]:
                stt['u_e2_credit_mean'] = round(self._u_credit_acc[0] / self._u_credit_acc[1], 4)
        return gated, units

    def _kv_price(self, now: float, run: list, wait: list, gated: set) -> set:
        """Price 2: program table update + kv_residency_holds over the waiting requests not already held."""
        for r in list(self.running) + list(self.waiting):
            for p in (self._xargs(r).get('aiolos_finished_progs') or ()):
                self._kv_dead.add(str(p))
        for p in [p for p in self._kv_warm if p in self._kv_dead]:
            for d in (self._kv_warm, self._kv_period, self._kv_idle_since):
                d.pop(p, None)
        running = {v.prog for v in run if v.prog is not None}
        waiting = {v.prog for v in wait if v.prog is not None}
        for p in list(self._kv_warm):
            if p in running:
                if self._kv_idle_since.pop(p, None) is not None:   # back from its tool call: new busy period
                    self._kv_period[p] = 0
            elif p not in self._kv_idle_since:
                self._kv_idle_since[p] = now
        if getattr(self, 'connector', None) is not None:   # CPU tier: eviction is a cheap reload -> dormant
            self._stats['kv_dormant_offload'] += 1
            return set()
        try:
            free_tokens = int(self.kv_cache_manager.block_pool.get_num_free_blocks()) * int(self.block_size)
        except Exception:
            return set()
        # eviction order: oldest idle first; programs that already have a waiting request (returning) last
        warm = [v8_core.WarmProg(p, int(self._kv_warm.get(p, 0)))
                for p, _ in sorted(self._kv_idle_since.items(), key=lambda kv: (kv[0] in waiting, kv[1]))]
        cands = [(v.rid, v8_core.unit(v), v.remaining_prefill + int(self._v8_pools.mean_residual(v.keys, 0)),
                  now - self._kv_hold_since.get(v.rid, now))
                 for v in wait if v.rid not in gated]
        n_active = len({v8_core.unit(v) for v in run} | {v8_core.unit(v) for v in wait})
        held, evicted = v8_core.kv_residency_holds(cands, warm, free_tokens, self._s_per_tok, bool(self.running),
                                                   False, n_active)
        for rid, *_ in cands:                              # ski-rental clocks: start on first hold, stop on admit
            if rid in held:
                self._kv_hold_since.setdefault(rid, now)
            else:
                self._kv_hold_since.pop(rid, None)
        for p in evicted:                                  # their prefixes are overwritten by this admission
            self._kv_warm.pop(p, None)
            self._kv_idle_since.pop(p, None)
        if held:
            self._stats['kv_hold_steps'] += 1
            self._stats['kv_holds'] += len(held)
        self._stats['kv_evicted_progs'] += len(evicted)
        return held

    def _kv2_price(self, now: float, run: list, wait: list, decoders: list) -> tuple[set, set]:
        """Price 2': protect resident waiters, hold the cold prefills that would evict them (ski rental)."""
        if getattr(self, 'connector', None) is not None:    # CPU tier: eviction is a reload, not a recompute
            self._stats['kv2_dormant_offload'] += 1
            return set(), set()
        try:
            free_tokens = int(self.kv_cache_manager.block_pool.get_num_free_blocks()) * int(self.block_size)
        except Exception:
            return set(), set()
        req_of = {r.request_id: r for r in self.waiting}
        W = []
        for v in wait:                  # need = blocks admission must allocate: prompt minus the LOCAL hit (no client
            r = req_of.get(v.rid)       # hint: a returning call whose prefix was evicted needs its whole prompt)
            if r is not None:
                hit, a = self._resident(r)
                W.append((v.rid, a, max(0, int(r.num_prompt_tokens) - hit)))
        rent = {rid: now - t for rid, t in self._kv2_since.items()}
        protect, held, buy = v8_core.resident_first_holds(
            W, [v.rid for v in run if v.remaining_prefill > 0], len(decoders), free_tokens, self._s_per_tok,
            self._step_s, rent, False)
        for rid in held:
            self._kv2_since.setdefault(rid, now)
        st = self._stats
        if protect:
            st['kv2_protect_steps'] += 1
            st['kv2_protected'] += len(protect)
            st['kv2_buy_max_s'] = round(max(st['kv2_buy_max_s'], buy), 3)
        run_ids = {v.rid for v in run}
        st['kv2_holds_running_prefill'] += len(held & run_ids)
        st['kv2_holds_waiting'] += len(held - run_ids)
        return protect, held

    def _kv_diag_waiting(self) -> None:
        """Residency at first sight of every waiting request; count resident waiters per step."""
        n_res = 0
        for r in self._all_waiting_reqs():
            res = self._resident(r)
            self._diag_arrival.setdefault(r.request_id, res)
            n_res += self._s_per_tok * res[1] > self._step_s
        self._stats['kv_wait_resident'] += n_res

    def _kv_after_schedule(self, pre_wait: dict, scheduled: dict) -> None:
        """Requests that left WAITING this step were admitted. vLLM sets num_computed_tokens to the prefix hit when it
        schedules a waiting request and then advances it by this step's scheduled tokens (_update_after_schedule),
        so cached at admission = num_computed_tokens - scheduled[rid]. Rent clocks stop only here (admission) or when
        a running prefill completes."""
        now_wait = {r.request_id for r in self._all_waiting_reqs()}
        kv_hi = self._kv_usage() >= 0.8
        st = self._stats
        for rid, req in pre_wait.items():
            if rid in now_wait:
                continue
            arr = self._diag_arrival.pop(rid, None)
            if self._v8_kv2:
                self._kv2_since.pop(rid, None)
            if arr is None:
                continue
            hit = int(getattr(req, 'num_computed_tokens', 0) or 0) - int(scheduled.get(rid, 0) or 0)
            lost = max(0, arr[0] - max(0, hit))
            st['kv_diag_admitted'] += 1
            st['kv_diag_cached_at_arrival'] += arr[0]
            st['cached_lost_while_waiting'] += lost
            st['kv_diag_lost_admissions'] += lost > 0
            st['kv_diag_admitted_kv_ge80'] += kv_hi
            st['kv_diag_lost_kv_ge80'] += kv_hi and lost > 0
        if self._v8_kv2:
            for r in self.running:
                if r.request_id in self._kv2_since and r.num_computed_tokens >= r.num_prompt_tokens:
                    self._kv2_since.pop(r.request_id, None)

    def _kv_finish(self, request) -> None:
        """Record a finished request's context as its program's warm prefix (max over fork siblings)."""
        prog = self._xargs(request).get('aiolos_prog_id')
        status = getattr(getattr(request, 'status', None), 'name', str(getattr(request, 'status', '')))
        if prog is None or 'ABORT' in status:
            return
        p = str(prog)
        if p in self._kv_dead:
            return
        n = int(getattr(request, 'num_tokens', 0) or 0)
        self._kv_period[p] = max(self._kv_period.get(p, 0), n)
        self._kv_warm[p] = self._kv_period[p]

    def _v8_observe(self, request) -> None:
        keys = self._v8_keys.pop(request.request_id, None)
        status = getattr(getattr(request, 'status', None), 'name', str(getattr(request, 'status', '')))
        n = int(getattr(request, 'num_output_tokens', 0) or 0)
        if keys is None or 'ABORT' in status or n <= 0:
            return
        self._v8_pools.observe(keys, n)
        prog = self._xargs(request).get('aiolos_prog_id')
        if prog is not None:
            self._v8_last_out[str(prog)] = n
            if self._cold_guard:
                self._cold_warm[str(prog)] = int(request.num_prompt_tokens) + n
        self._stats['v8_observed'] += 1

    def _schedule_ungated(self, throttle_prefills, pre_wait=None):
        self._last_gated_units, self._last_gated_n = set(), 0
        out = super().schedule(throttle_prefills)
        if pre_wait is not None:
            self._kv_after_schedule(pre_wait, getattr(out, 'num_scheduled_tokens', {}) or {})
        self._stats['steps'] += 1
        if self._all_waiting or self._kv_diag:   # round 21: ordering-only arms (v8_ord_all) report their counters;
            self._emit_stats()                   # legacy v8_ord (both flags off) keeps its silent log
        return out

    # ---------------- AIOLOS_ALL_WAITING: one governed waiting queue -----------------
    def _all_waiting_reqs(self) -> list:
        """Every waiting request the hook accounts for: self.waiting, plus self.skipped_waiting in ALL_WAITING mode."""
        sk = getattr(self, 'skipped_waiting', None) if self._all_waiting else None
        return list(self.waiting) + (list(sk) if sk else [])

    def _aw_movable(self, req) -> bool:
        """May this skipped_waiting request join self.waiting? (vLLM 0.30 scheduler.py, read-only audit, round 21)
        - WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR: only once its grammar future has completed without error. vLLM still
          promotes it (_try_promote_blocked_waiting_request flips the status) when it pops it from self.waiting: the
          blocked-status check runs on whichever queue the request comes from. Pending / failed grammars stay put.
        - WAITING_FOR_REMOTE_KVS: only after the connector signals completion. Keep pending loads
          visible to _handle_invalid_blocks in skipped_waiting.
        - WAITING_FOR_STREAMING_REQ: never (not promotable; num_waiting_for_streaming_input accounting).
        - any other status (skipped for LoRA / stale output / encoder / connector reasons): movable; vLLM re-checks
          the same condition and re-skips it if it still holds."""
        name = getattr(getattr(req, 'status', None), 'name', str(getattr(req, 'status', '')))
        if name == 'WAITING_FOR_REMOTE_KVS':
            return req.request_id in getattr(self, 'finished_recving_kv_req_ids', ())
        if name == 'WAITING_FOR_STREAMING_REQ':
            return False
        if name == 'WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR':
            so = getattr(req, 'structured_output_request', None)
            try:
                return (so is not None and bool(so.is_grammar_ready)
                        and so.grammar is not None and not isinstance(so.grammar, Exception))
            except Exception:
                return False
        return True

    def _try_promote_blocked_waiting_request(self, request) -> bool:
        # vLLM 0.30 checks the FCFS queue head before popping it. A grammar can finish
        # after our snapshot. Run native promotion (including error reporting), but
        # have vLLM re-skip a late success until it has passed through the next gate.
        promoted = super()._try_promote_blocked_waiting_request(request)
        sk = getattr(self, 'skipped_waiting', None)
        if self._all_waiting and isinstance(sk, collections.deque) and sk and sk[0] is request:
            return False
        return promoted

    def _holds_waiting_kv(self, req, promoted) -> bool:
        # vLLM breaks on a failed head allocation. Drain owners before new requests,
        # even if the latter have a long, evictable prefix hit.
        rid = req.request_id
        manager = getattr(self, 'kv_cache_manager', None)
        if hasattr(manager, 'get_blocks'):
            return any(manager.get_blocks(rid).blocks)
        if hasattr(manager, 'get_block_ids'):
            return any(manager.get_block_ids(rid))
        # Without a block table, a preemption invalidates the old computed count.
        preempted = getattr(req, 'num_preemptions', 0) > 0
        if rid in promoted or rid in getattr(self, 'finished_recving_kv_req_ids', ()):
            return not preempted or getattr(self, 'connector', None) is not None
        return not preempted and getattr(req, 'num_computed_tokens', 0) > 0

    def _merge_skipped_waiting(self) -> set[str]:
        """Move admissible requests from skipped_waiting to the tail of self.waiting (FCFS deques only; arrival order
        kept), so the unified order / holds of this step see them. Finish / abort / stopped-preempted paths remove
        from both queues, so a request's queue never matters to vLLM's bookkeeping."""
        promoted = set()
        sk = getattr(self, 'skipped_waiting', None)
        if not sk or not isinstance(self.waiting, collections.deque) or not isinstance(sk, collections.deque):
            return promoted
        movable = []
        for r in sk:
            if not self._aw_movable(r):
                continue
            if getattr(getattr(r, 'status', None), 'name', None) == 'WAITING_FOR_REMOTE_KVS':
                # Consume the completion exactly once, including failed-load recovery and the
                # full-hit last-token correction, before Horizon observes or holds this request.
                if not super()._try_promote_blocked_waiting_request(r):
                    continue
                promoted.add(r.request_id)
            movable.append(r)
        if movable:
            sk.remove_requests(movable)
            for r in movable:
                self.waiting.add_request(r)
            self._stats['aw_moved'] += len(movable)
        if sk:
            self._stats['aw_blocked_steps'] += 1
            self._stats['aw_blocked_req_steps'] += len(sk)
        return promoted

    def _free_request(self, request, *args, **kwargs):
        if self._v12:
            self._u_on_free(request)
        if self._v8 or self._v7_resid:
            self._v8_observe(request)
        if self._v8 and self._v8_kv:
            self._kv_finish(request)
            self._kv_hold_since.pop(request.request_id, None)
        if self._kv_diag:
            self._diag_arrival.pop(request.request_id, None)
            if self._v8_kv2:
                self._kv2_since.pop(request.request_id, None)
        self._paused_s.pop(request.request_id, None)
        self._unit_paused.pop('r:' + request.request_id, None)   # program units persist across the program's calls
        self._seen_gated.discard(request.request_id)
        return super()._free_request(request, *args, **kwargs)


try:
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler

    class PrioGateScheduler(PrioGateMixin, AsyncScheduler):
        """Default. vLLM >= 0.14 enables async scheduling by default and keeps it enabled with --scheduler-cls; only an
        AsyncScheduler subclass maintains the output placeholders that let a decode request be scheduled into the next
        batch while its previous token is still in flight (stock FCFS runs AsyncScheduler)."""
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._init_gate()

    class PrioGateSchedulerSync(PrioGateMixin, Scheduler):
        """Pre-2026-12-11 base class (plain Scheduler), kept only to reproduce / quantify earlier runs."""
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._init_gate()
except ImportError:          # unit tests run without vLLM; they compose PrioGateMixin with a dummy base
    PrioGateScheduler = PrioGateSchedulerSync = None
