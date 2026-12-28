"""L0 unit / invariant tests for the v12 unified theory (AIOLOS_V8_UNIFIED=1, arm v12_unified; router horizon_mr_u).

  E1  critical path   W_P = max_r (Tp(r) + m(a_r) t_d);  c_v = critical(v, ...)
  E2  renewal-aware exchange   hold v iff exists k: (U_k - E_k) Tp(v) > c_v Td_k   (E_k = 0, c_v = 1  ->  Eq. 9)
  E3  working-set knee for NEW programs   sum E[L_fin | L] (+ w-weighted idle) + E[L_fin | L_new] <= K

Run: python -m pytest tests/branching_workloads_20261210/test_v12_unified.py
"""
from __future__ import annotations

import collections
import math
import os
import random
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2] / 'experiments' / 'branching_workloads_20261210'
for sub in ('engine_hook', 'router'):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import cost_model as cm  # noqa: E402
import policies as pol  # noqa: E402
import prio_gate  # noqa: E402
import state as st  # noqa: E402
import v8_core  # noqa: E402

MS = v8_core.MS


# ----------------------------------------------------------------------------------------------------------------------
# engine fixture: PrioGateMixin on a dummy vLLM base (same pattern as test_branching_workloads.TestV8Engine)
# ----------------------------------------------------------------------------------------------------------------------
class Queue(collections.deque):
    def remove_requests(self, rs):
        for r in rs:
            self.remove(r)

    def prepend_request(self, r):
        self.appendleft(r)

    def add_request(self, r):
        self.append(r)


class Req:
    def __init__(self, rid, prog, prompt, computed=0, out=0, new=None, structured=False, finished=()):
        self.request_id, self.num_prompt_tokens, self.num_computed_tokens = rid, prompt, computed
        self.num_output_tokens, self.num_tokens, self.block_hashes = out, prompt + out, []
        self.num_preemptions = 0
        self.status = type('S', (), {'name': 'FINISHED_STOPPED'})()
        x = {'aiolos_structured': structured}
        if prog is not None:
            x['aiolos_prog_id'] = prog
        if new is not None:
            x['aiolos_new_tokens'] = new
        if finished:
            x['aiolos_finished_progs'] = list(finished)
        self.sampling_params = type('SP', (), {'extra_args': x})()


class Out:
    def __init__(self, n):
        self.num_scheduled_tokens = n


class Base:
    def __init__(self):
        self.running = []
        self.waiting = Queue()
        self.skipped_waiting = Queue()
        self.max_num_scheduled_tokens = 8192
        self.max_num_running_reqs = 64
        self.block_size = 16
        self.seen = {}
        self.cap_during = None

    def schedule(self, throttle_prefills=False):
        self.seen['running'] = [r.request_id for r in self.running]
        self.seen['waiting'] = [r.request_id for r in self.waiting]
        self.cap_during = self.max_num_running_reqs
        return Out({r.request_id: 1 for r in self.running})

    def _free_request(self, request, *a, **kw):
        return None


class Gate(prio_gate.PrioGateMixin, Base):
    pass


V12_ENV = {'AIOLOS_V8': '1', 'AIOLOS_V8_UNIFIED': '1', 'AIOLOS_ORDER_WAITING': '1', 'AIOLOS_ALL_WAITING': '1',
           'AIOLOS_V8_AGG': 'max', 'AIOLOS_PREFILL_S_PER_TOK': str(1e-4), 'AIOLOS_STEP_BASE_S': '0.02',
           'AIOLOS_STEP_PER_SEQ_S': '0.0', 'AIOLOS_STEP_PER_KVTOK_S': '0.0'}
FIX2_ENV = {k: v for k, v in V12_ENV.items() if k != 'AIOLOS_V8_UNIFIED'}


def make_gate(env=V12_ENV, blocks=0, connector=False):
    with mock.patch.dict(os.environ, env, clear=True):
        g = Gate()
        Base.__init__(g)
        g._init_gate()
    g._cached_tokens = lambda req: 0
    if blocks:
        g.kv_cache_manager = type('M', (), {'block_pool': type('B', (), {'num_gpu_blocks': blocks})()})()
    if connector:
        g.connector = object()
    return g


def teach_decodes(g, n=40, length=100):
    """Completed decodes of `length` tokens in every pool (deterministic residuals: m(a) = length - a)."""
    for i in range(n):
        g._v8_pools.observe([(0,)], length)
        g._v8_pools.observe([(0, 0)], length)
    for keys in list(g._v8_pools.pools):
        pass
    g._v8_pools.fit()


def View(rid, rank, pf, rem_out, prog):
    return prio_gate.View(rid, rank, pf, rem_out, prog, None)


# ----------------------------------------------------------------------------------------------------------------------
# L0-1  E2 with zero renewal == Eq. 9 bit for bit
# ----------------------------------------------------------------------------------------------------------------------
class TestL01Eq9Equivalence(unittest.TestCase):
    def _random_case(self, rng):
        progs = [f'P{i}' for i in range(rng.randint(1, 6))] + [None]
        decs = [View(f'd{i}', rng.choice([None, rng.uniform(0, 5), round(rng.uniform(0, 5), 1)]), 0,
                     rng.choice([1.0, rng.uniform(1, 400)]), rng.choice(progs)) for i in range(rng.randint(0, 25))]
        pfs = [View(f'v{i}', rng.choice([None, rng.uniform(0, 6), round(rng.uniform(0, 6), 1)]),
                    rng.choice([0, rng.randint(1, 40000)]), 1.0, rng.choice(progs)) for i in range(rng.randint(0, 15))]
        return pfs, decs, rng.uniform(0.005, 0.06), rng.choice([1e-4, 1.25e-4, 8.33e-5, 1.5e-4])

    def test_bit_identical_on_random_instances(self):
        rng = random.Random(7)
        inactive = v8_core.RenewalForecast(v8_core.Residual(), 1.0, [(1.0, 0.0)], v8_core.Residual(), 3.0, [0.1])
        self.assertFalse(inactive.active)
        for _ in range(3000):
            pfs, decs, step, spt = self._random_case(rng)
            eq9 = prio_gate.gate_decision(pfs, decs, step, spt, 1.0, 0.0, 1.0, 'horizon', None, False, 8192)
            e2a, _ = v8_core.renewal_exchange_holds(pfs, decs, step, spt, None, None)
            e2b, _ = v8_core.renewal_exchange_holds(pfs, decs, step, spt, {v.rid: 1.0 for v in pfs}, inactive)
            self.assertEqual(eq9, e2a)
            self.assertEqual(eq9, e2b)

    def test_engine_v12_equals_fix2_without_observations(self):
        """Single-call programs, no tool gaps / arrivals learned, unknown capacity: v12 holds exactly what Fix 2
        (v8 + agg=max) holds."""
        for env in (V12_ENV, FIX2_ENV):
            g = make_gate(env)
            teach_decodes(g)
            g.running = [Req(f'd{i}', f'D{i}', 1000, computed=1000, out=95) for i in range(6)]
            g.waiting = Queue([Req('cold', 'C', 12000), Req('warm', 'W', 3000, new=200)])
            g.schedule()
            if env is V12_ENV:
                seen_v12 = list(g.seen['waiting'])
            else:
                seen_fix2 = list(g.seen['waiting'])
        self.assertEqual(seen_v12, seen_fix2)
        self.assertNotIn('cold', seen_v12)                 # Eq. 9 holds the 1.2 s cold prefill behind 6 short decodes


# ----------------------------------------------------------------------------------------------------------------------
# L0-2  E2 under stationary renewal releases Call-1; under drain it holds (Eq. 9)
# ----------------------------------------------------------------------------------------------------------------------
def gap_curve(gaps_s, censored_s=()):
    r = v8_core.Residual()
    for x in gaps_s:
        r.add(x * MS)
    r.set_censored([x * MS for x in censored_s])
    r.fit()
    return r


class TestL02Renewal(unittest.TestCase):
    def setUp(self):
        # 10 higher-priority decoders of 10 serial-loop programs finishing within 0.2 .. 2.0 s; one cold 12k prefill
        self.decs = [View(f'd{i}', 1.0, 0, 10.0 * (i + 1), f'S{i}') for i in range(10)]   # Td = 0.2 i s (step .02)
        self.v = View('cold', 50.0, 12000, 1.0, 'C')                                       # Tp = 1.2 s
        self.step, self.spt = 0.02, 1e-4

    def test_drain_holds_like_eq9(self):
        held, diag = v8_core.renewal_exchange_holds([self.v], self.decs, self.step, self.spt, None, None)
        self.assertEqual(held, {'cold'})
        self.assertEqual(diag['eq9'], 1)

    def test_stationary_renewal_releases_cold_start(self):
        # 15 idle SWE programs (higher priority) with short tool gaps (~0.3-0.8 s): they re-enter decode within
        # every horizon at the rate the decoders leave -> E[N_hi(t+H)] ~ N_hi(t) -> deferral buys nothing.
        gap = gap_curve([0.3, 0.4, 0.5, 0.6, 0.7, 0.8] * 10)
        idle = [(0.05 * i, 1.0) for i in range(15)]
        fc = v8_core.RenewalForecast(gap, 1.0, idle)
        self.assertTrue(fc.active)
        held, diag = v8_core.renewal_exchange_holds([self.v], self.decs, self.step, self.spt, None, fc)
        self.assertEqual(held, set())
        self.assertEqual(diag['released'], 1)
        self.assertGreater(diag['entries_sum'], 0.0)

    def test_lower_priority_idle_programs_do_not_count(self):
        gap = gap_curve([0.3, 0.4, 0.5, 0.6, 0.7, 0.8] * 10)
        idle = [(0.05 * i, 99.0) for i in range(15)]        # their next phase is LOWER priority than v (W 99 > 50)
        fc = v8_core.RenewalForecast(gap, 1.0, idle)
        held, _ = v8_core.renewal_exchange_holds([self.v], self.decs, self.step, self.spt, None, fc)
        self.assertEqual(held, {'cold'})

    def test_finishing_programs_are_departures(self):
        gap = gap_curve([0.3, 0.4, 0.5, 0.6, 0.7, 0.8] * 10)
        idle = [(0.05 * i, 1.0) for i in range(15)]
        fc = v8_core.RenewalForecast(gap, 0.0, idle)        # p_cont = 0: nobody ever comes back
        self.assertFalse(fc.active)
        held, _ = v8_core.renewal_exchange_holds([self.v], self.decs, self.step, self.spt, None, fc)
        self.assertEqual(held, {'cold'})

    def test_arrivals_count_only_while_they_keep_coming(self):
        ia = gap_curve([1.0] * 30)                         # new programs every 1 s, all higher priority
        fc_live = v8_core.RenewalForecast(v8_core.Residual(), 1.0, [], ia, 0.5, [0.0] * 10)
        fc_dead = v8_core.RenewalForecast(v8_core.Residual(), 1.0, [], ia, 600.0, [0.0] * 10)
        e_live = fc_live.entries(1.0, 50.0)
        e_dead = fc_dead.entries(1.0, 50.0)
        self.assertGreater(e_live, 0.9)                    # next arrival is due within the horizon
        self.assertLess(e_dead, 0.01)                      # arrivals stopped 10 min ago: draining, Pareto tail -> 0

    def test_decoder_self_return_within_horizon(self):
        gap = gap_curve([0.1] * 20)
        fc = v8_core.RenewalForecast(gap, 1.0, [])
        # both back within 1 s (up to the pseudo-observation at +inf: the estimator is never certain)
        self.assertGreater(fc.entries(1.0, 50.0, [0.2, 0.5]), 1.99)
        self.assertLessEqual(fc.entries(1.0, 50.0, [0.2, 0.5]), 2.0)
        self.assertEqual(fc.entries(1.0, 50.0, [0.95]), 0.0)               # 0.05 s left < every gap

    def test_incremental_path_equals_reference_loop(self):
        """The O(U D) incremental evaluation (one rank per unit, as in the engine) decides exactly like the
        per-prefill reference loop, with an active forecast (idle returns, self-returns and arrivals)."""
        rng = random.Random(11)
        gap = gap_curve([rng.uniform(0.05, 4.0) for _ in range(60)], [rng.uniform(0.1, 3.0) for _ in range(8)])
        ia = gap_curve([rng.uniform(0.2, 3.0) for _ in range(30)])
        for trial in range(400):
            n_units = rng.randint(1, 12)
            urank = {f'U{i}': rng.choice([rng.uniform(0, 8), round(rng.uniform(0, 8), 0)]) for i in range(n_units)}
            decs = []
            for u, w in urank.items():
                for j in range(rng.randint(1, 4)):
                    decs.append(View(f'{u}d{j}', w, 0, rng.uniform(1, 300), u))
            pfs = []
            for i in range(rng.randint(1, 10)):
                u = rng.choice(list(urank) + [f'N{i}'])
                w = urank.get(u, rng.uniform(0, 10))
                pfs.append(View(f'v{i}', w, rng.randint(1, 30000), 1.0, u))
            idle = [(rng.uniform(0, 3), rng.uniform(0, 10)) for _ in range(rng.randint(0, 15))]
            fc = v8_core.RenewalForecast(gap, rng.uniform(0.2, 1.0), idle, ia, rng.uniform(0, 5),
                                         sorted(rng.uniform(0, 10) for _ in range(20)))
            crit = {v.rid: rng.choice([1.0, 1.0, 0.0]) for v in pfs}
            step, spt = rng.uniform(0.01, 0.05), rng.choice([1e-4, 1.5e-4])
            fast, _ = v8_core.renewal_exchange_holds(pfs, decs, step, spt, crit, fc)
            ref, _ = v8_core._renewal_reference(pfs, decs, step, spt, crit, fc,
                                                {'eq9': 0, 'released': 0, 'noncritical': 0,
                                                 'entries_sum': 0.0, 'entries_n': 0})
            self.assertEqual(fast, ref, trial)

    def test_engine_releases_cold_start_once_renewal_is_learned(self):
        g = make_gate()
        teach_decodes(g)
        now = time.monotonic()
        for x in [0.3, 0.4, 0.5, 0.6, 0.7] * 8:
            g._u_gap.add(x * MS)
        g._u_gap.fit()
        g._u_returns = 40
        for i in range(15):                               # idle admitted SWE programs, higher priority next phase
            g._u_prog[f'I{i}'] = v8_core.UnifiedProg(peak=8000.0,
                                                    admitted=True, idle_since=now - 0.05 * i, w_next=0.5)
        g.running = [Req(f'd{i}', f'D{i}', 1000, computed=1000, out=100 - 10 * (i + 1)) for i in range(8)]
        g.waiting = Queue([Req('cold', 'C', 12000)])
        g.schedule()
        self.assertIn('cold', g.seen['waiting'])
        self.assertGreaterEqual(g._stats['u_e2_renewal_releases'], 1)


# ----------------------------------------------------------------------------------------------------------------------
# L0-3  E1: single call == sum; fork-join uses the critical-path max; c_v
# ----------------------------------------------------------------------------------------------------------------------
class TestL03CriticalPath(unittest.TestCase):
    def test_single_call_programs_identical_to_sum(self):
        pools = v8_core.ResidualPools(default=100.0)
        rng = random.Random(3)
        views = [v8_core.V8View(f'r{i}', f'p{i}', rng.randint(0, 9000), rng.randint(0, 50), [(0, 11)])
                 for i in range(30)]
        self.assertEqual(v8_core.phase_remaining(views, pools, 1e-4, 0.02, 'sum'),
                         v8_core.phase_remaining(views, pools, 1e-4, 0.02, 'max'))

    def test_fork_join_is_max_not_sum(self):
        pools = v8_core.ResidualPools(default=100.0)
        fork = [v8_core.V8View(f'f{i}', 'F', 2000, 0, [(0, 11)]) for i in range(6)]
        w = v8_core.phase_remaining(fork, pools, 1e-4, 0.02, 'max')['F']
        self.assertAlmostEqual(w, 2000 * 1e-4 + 100 * 0.02)
        self.assertAlmostEqual(v8_core.phase_remaining(fork, pools, 1e-4, 0.02, 'sum')['F'],
                               6 * 2000 * 1e-4 + 100 * 0.02)

    def test_cv_marks_only_the_critical_branch(self):
        pools = v8_core.ResidualPools(default=100.0)
        short = v8_core.V8View('s', 'F', 100, 0, [(0,)])
        long_ = v8_core.V8View('l', 'F', 40000, 0, [(0,)])
        self.assertEqual(v8_core.critical(short, [short, long_], pools, 8192), 0.0)
        self.assertEqual(v8_core.critical(long_, [short, long_], pools, 8192), 1.0)
        solo = v8_core.V8View('x', 'S', 100, 0, [(0,)])
        self.assertEqual(v8_core.critical(solo, [solo], pools, 8192), 1.0)

    def test_noncritical_branch_may_wait_for_free(self):
        decs = [View('d', 1.0, 0, 100.0, 'D')]
        v = View('s', 5.0, 100, 1.0, 'F')                  # Tp = 0.01 s < Td = 2 s: Eq. 9 would not hold
        self.assertEqual(v8_core.renewal_exchange_holds([v], decs, 0.02, 1e-4, {'s': 1.0})[0], set())
        held, diag = v8_core.renewal_exchange_holds([v], decs, 0.02, 1e-4, {'s': 0.0})
        self.assertEqual(held, {'s'})                       # c_v = 0: deferring it does not delay F
        self.assertEqual(diag['noncritical'], 1)

    def test_cv_ablation_switch(self):
        """v12.4: finite slack is retired from the default; AIOLOS_V12_CV=1 is the diagnostic arm v12_unified_slack."""
        self.assertFalse(make_gate()._u_cv)
        self.assertFalse(make_gate({**V12_ENV, 'AIOLOS_V12_CV': '0'})._u_cv)
        self.assertTrue(make_gate({**V12_ENV, 'AIOLOS_V12_CV': '1'})._u_cv)

    def test_default_engine_makes_no_noncritical_holds(self):
        """Without slack a fork sibling is held only by Eq. 9 / Theorem 1' itself: e1nc stays 0."""
        g = make_gate()
        teach_decodes(g)
        g.running = [Req('d0', 'D', 1000, computed=1000, out=10)]
        g.waiting = Queue([Req('s', 'F', 300, new=100), Req('l', 'F', 30000, new=100)])   # short + long sibling
        for _ in range(3):
            g.schedule()
        self.assertEqual(g._stats['u_e1_noncritical_holds'], 0)

    def test_finite_slack_only_yields_within_slack_not_infinity(self):
        """v12.1 E1 exact slack: cost = max(0, Td - s_v). A 0.04 s slack yields for Td=0.02 s, NOT for Td=10 s."""
        v = View('s', 5.0, 100, 1.0, 'F')                      # Tp = 0.01 s
        d_short = View('ds', 1.0, 0, 1.0, 'DS')                # Td = 0.02 s <= slack 0.04 s -> cost = 0 -> held
        d_long = View('dl', 1.0, 0, 500.0, 'DL')               # Td = 10.0 s >> slack 0.04 s -> cost = 9.96 s -> NOT held
        h_short, diag_s = v8_core.renewal_exchange_holds([v], [d_short], 0.02, 1e-4, slack={'s': 0.04})
        h_long, _ = v8_core.renewal_exchange_holds([v], [d_long], 0.02, 1e-4, slack={'s': 0.04})
        self.assertEqual(h_short, {'s'})
        self.assertEqual(diag_s['noncritical'], 1)
        self.assertEqual(h_long, set())                        # legacy c_v=0 falsely held this!

    def test_incremental_path_equals_reference_loop_with_slack(self):
        rng = random.Random(29)
        gap = gap_curve([rng.uniform(0.05, 4.0) for _ in range(60)], [rng.uniform(0.1, 3.0) for _ in range(8)])
        ia = gap_curve([rng.uniform(0.2, 3.0) for _ in range(30)])
        for trial in range(250):
            n_units = rng.randint(1, 10)
            urank = {f'U{i}': rng.uniform(0, 8) for i in range(n_units)}
            decs = [View(f'{u}d{j}', w, 0, rng.uniform(1, 200), u)
                    for u, w in urank.items() for j in range(rng.randint(1, 3))]
            pfs = [View(f'v{i}', rng.uniform(0, 10), rng.randint(1, 20000), 1.0, f'N{i}')
                   for i in range(rng.randint(1, 8))]
            idle = [(rng.uniform(0, 3), rng.uniform(0, 10)) for _ in range(rng.randint(0, 12))]
            fc = v8_core.RenewalForecast(gap, rng.uniform(0.2, 1.0), idle, ia, rng.uniform(0, 5),
                                         sorted(rng.uniform(0, 10) for _ in range(15)))
            slk = {v.rid: rng.choice([0.0, 0.0, rng.uniform(0.01, 4.0)]) for v in pfs}
            step, spt = rng.uniform(0.01, 0.05), 1.5e-4
            fast, df = v8_core.renewal_exchange_holds(pfs, decs, step, spt, None, fc, slack=slk)
            ref, dr = v8_core._renewal_reference(pfs, decs, step, spt, None, fc,
                                                 {'eq9': 0, 'released': 0, 'noncritical': 0,
                                                  'entries_sum': 0.0, 'entries_n': 0}, slack=slk)
            self.assertEqual(fast, ref, trial)
            self.assertEqual((df['eq9'], df['released'], df['noncritical']),
                             (dr['eq9'], dr['released'], dr['noncritical']), trial)


# ----------------------------------------------------------------------------------------------------------------------
# L0-4  E3 working-set knee
# ----------------------------------------------------------------------------------------------------------------------
class TestL04WorkingSet(unittest.TestCase):
    """E3 (Theorem 2): admit a NEW program iff what is resident AT ONE INSTANT over its own horizon fits in HBM."""

    def test_offloaded_idle_programs_do_not_block_a_tiny_new_program(self):
        """The v12.x pathology: 40 idle SWE programs of 30K each with a CPU tier (w ~ 0) blocked every api_agent
        Call-1 behind their reserved final contexts. Concurrent residency: they are not in HBM -> admit."""
        K = 264064
        gap = gap_curve([0.5, 1.0, 2.0, 4.0, 6.0] * 10)
        w = v8_core.residency_weight(gap, 0.2, 2.5e-6 * 30000)                # 0.075 s PCIe reload
        self.assertEqual(w, 0.0)
        rf = v8_core.ResidencyForecast(gap, 0.95, [(0.2 + 0.01 * i, 30000, w, 600, 9.0) for i in range(40)])
        running = 6 * 12000                                                    # 6 running calls
        base = running + rf.resident()
        self.assertEqual(rf.resident(), 0.0)
        w_api = 0.5                                                            # its phase index = horizon
        adm, held, _ = v8_core.working_set_admits([('api', 900.0, rf.returning(w_api, w_api))], base, K, True)
        self.assertEqual((adm, held), ({'api'}, set()))
        # the SWE returners (W = 9 > 0.5) queue behind it in vLLM's priority order; a call that ranks BELOW them
        # (W = 12) does face their expected reload within its horizon
        self.assertEqual(rf.returning(w_api, w_api), 0.0)
        self.assertGreater(rf.returning(12.0, 12.0), K)
        self.assertGreater(40 * 2 * 30000, K)          # the old Sum E[L_fin] reservation (2L each) was 4.5 K

    def test_no_offload_resident_prefixes_bind_at_the_knee(self):
        """Without a CPU tier an idle prefix stays in HBM (w ~ 1): the same 40 programs fill K and a big new program
        waits, while a tiny one still fits (no head-of-line blocking)."""
        K = 209488
        gap = gap_curve([0.5, 1.0, 2.0, 4.0, 6.0] * 10)
        w = v8_core.residency_weight(gap, 0.2, 1.5e-4 * 4500)                  # 0.7 s recompute
        self.assertGreater(w, 0.1)
        idle = [(0.2, 4500, 1.0, 300, 0.1)] * 40                               # 180K resident
        rf = v8_core.ResidencyForecast(gap, 0.95, idle)
        base = 20000 + rf.resident()
        cands = [('big', 30000.0, rf.returning(3.0, 3.0)), ('tiny', 900.0, rf.returning(0.1, 0.1))]
        adm, held, _ = v8_core.working_set_admits(cands, base, K, True)
        self.assertEqual((adm, held), ({'tiny'}, {'big'}))

    def test_returning_mass_grows_with_the_candidates_horizon(self):
        gap = gap_curve([0.5, 1.0, 2.0, 4.0, 6.0] * 10)
        rf = v8_core.ResidencyForecast(gap, 1.0, [(0.0, 10000, 0.0, 500, 1.0)] * 10)
        self.assertEqual(rf.returning(0.0), 0.0)
        self.assertLess(rf.returning(0.3), rf.returning(1.5))
        self.assertLess(rf.returning(1.5), rf.returning(10.0))
        self.assertLessEqual(rf.returning(1e6), rf.upper() + 1e-6)
        self.assertEqual(rf.returning(10.0, 1.0), 0.0)                          # equal priority is not served first
        self.assertEqual(rf.returning(10.0, 1.5), rf.returning(10.0))
        self.assertAlmostEqual(rf.upper(), 10 * 10500)
        self.assertEqual(v8_core.ResidencyForecast(v8_core.Residual(), 1.0, [(0.0, 10000, 0.0, 0)]).returning(5.0),
                         0.0)                                                  # no gap evidence: nothing forecast
        self.assertEqual(v8_core.ResidencyForecast(gap, 0.0, [(0.0, 10000, 0.0, 0)]).returning(5.0), 0.0)

    def test_early_exit_fits_is_exact(self):
        """rf.fits(H, W, slack) == (rf.returning(H, W) <= slack) on random instances (early exit both ways)."""
        rng = random.Random(4)
        gap = gap_curve([rng.uniform(0.05, 5.0) for _ in range(80)], [rng.uniform(0.1, 3.0) for _ in range(10)])
        for trial in range(300):
            items = [(rng.uniform(0, 4), rng.uniform(100, 30000), rng.random(), rng.uniform(0, 2000),
                      rng.uniform(0, 10)) for _ in range(rng.randint(0, 40))]
            rf = v8_core.ResidencyForecast(gap, rng.uniform(0.1, 1.0), items)
            rf_ref = v8_core.ResidencyForecast(gap, rf.p_cont, items)
            for _ in range(5):
                H, w = rng.uniform(0.01, 8.0), rng.uniform(0, 12)
                slack = rng.uniform(-1000, 1.2 * max(1.0, rf_ref.bound(w)))
                self.assertEqual(rf.fits(H, w, slack), rf_ref.returning(H, w) <= slack, trial)
                self.assertLessEqual(rf_ref.returning(H, w), rf_ref.bound(w) + 1e-6)

    def test_tight_kv_binds_at_knee_without_head_of_line_blocking(self):
        K = 209488
        adm, held, demand = v8_core.working_set_admits([('big', 60000.0, 0.0), ('small', 8000.0, 0.0)], 180000.0,
                                                       K, True)
        self.assertEqual(held, {'big'})
        self.assertEqual(adm, {'small'})
        self.assertEqual(demand, 188000.0)

    def test_extra_is_not_committed(self):
        """Returning mass is a forecast for P's horizon, not a reservation: it does not accumulate across P's."""
        adm, held, demand = v8_core.working_set_admits([('a', 10.0, 50.0), ('b', 10.0, 50.0)], 0.0, 100.0, True)
        self.assertEqual((adm, held, demand), ({'a', 'b'}, set(), 20.0))

    def test_capped_residual_bounded_support(self):
        self.assertEqual(v8_core.capped_residual(3000.0, 4096, 3500), 596.0)
        self.assertEqual(v8_core.capped_residual(80.0, 4096, 10), 80.0)
        self.assertEqual(v8_core.capped_residual(80.0, None, 10), 80.0)
        self.assertEqual(v8_core.capped_residual(80.0, 4096, 4096), 1.0)

    def test_omega_offload_vs_no_offload(self):
        gap = gap_curve([0.5, 1.0, 2.0, 3.0, 4.0, 6.0] * 5)
        self.assertAlmostEqual(v8_core.residency_weight(gap, 0.0, 6.5e-6 * 20000), 0.0)   # 0.13 s PCIe reload
        w_rec = v8_core.residency_weight(gap, 0.0, 1.75e-4 * 20000)                        # 3.5 s recompute
        self.assertGreater(w_rec, 0.6)
        self.assertEqual(v8_core.residency_weight(gap, 5.0, 3.0), 0.0)                     # idle beyond break-even
        self.assertEqual(v8_core.residency_weight(v8_core.Residual(), 0.0, 3.0), 1.0)       # no evidence: count it

    def test_program_footprint_shares_fork_prefix(self):
        self.assertEqual(v8_core.program_footprint([(5000, None, 100, 50.0)]), 5150.0)
        fork = [(10000 + 3000, 3000, 0, 100.0)] * 6         # 10k shared prefix + 3k per branch
        self.assertEqual(v8_core.program_footprint(fork), 10000 + 6 * 3100)
        self.assertEqual(v8_core.program_footprint([]), 0.0)

    def _idle_engine(self, connector):
        g = make_gate(blocks=13000, connector=connector)    # K = 208000 tokens
        teach_decodes(g)
        now = time.monotonic()
        for x in [0.2, 0.3, 0.5, 0.8] * 10:                # tool gaps well below the 0.9 s recompute of 9k tokens
            g._u_gap.add(x * MS)
        g._u_gap.fit()
        g._u_returns = 50
        for i in range(21):                                 # 21 x 9k = 189k of warm prefixes
            g._u_prog[f'I{i}'] = v8_core.UnifiedProg(peak=9000.0, admitted=True, idle_since=now - 0.05,
                                                    w_next=99.0, last_growth=300.0)
        return g

    def test_engine_offload_never_starves_new_programs_behind_idle_ones(self):
        g = self._idle_engine(connector=True)
        g.running = [Req('d', 'D', 2000, computed=2000, out=5)]
        g.waiting = Queue([Req('api', 'API', 900), Req('big', 'BIG', 30000)])
        g.schedule()
        self.assertEqual(g._stats['u_e3_holds'], 0)          # nothing idle is resident in HBM
        self.assertIn('api', g.seen['waiting'])

    def test_engine_no_offload_protects_resident_prefixes(self):
        g = self._idle_engine(connector=False)
        g.running = [Req('d', 'D', 2000, computed=2000, out=5)]
        g.waiting = Queue([Req('api', 'API', 900), Req('big', 'BIG', 30000)])
        g.schedule()
        self.assertGreaterEqual(g._stats['u_e3_holds'], 1)   # BIG would evict resident warm prefixes
        self.assertIn('api', g.seen['waiting'])              # the tiny one still fits
        self.assertNotIn('big', g.seen['waiting'])
        self.assertGreater(g._stats['u_e3_ws_ratio'], 0.8)

    def test_engine_e3_holds_new_programs_only_and_stats(self):
        g = make_gate(blocks=1000)                          # K = 16000 tokens
        teach_decodes(g)
        g.running = [Req('a1', 'A', 4000, computed=4000, out=10)]
        g.waiting = Queue([Req('a2', 'A', 4100, new=100), Req('n1', 'N', 14000)])
        g.schedule()
        # A is admitted (running) -> its returning sibling a2 is never E3-held; N needs 14000 + m > 16000 - demand(A)
        self.assertIn('a2', g.seen['waiting'])
        self.assertNotIn('n1', g.seen['waiting'])
        self.assertGreaterEqual(g._stats['u_e3_holds'], 1)
        self.assertGreater(g._stats['u_e3_ws_ratio'], 0.0)
        self.assertGreaterEqual(g._stats['u_e3_ws_ratio_max'], g._stats['u_e3_ws_ratio'])

    def test_engine_fast_path_when_everything_fits(self):
        g = make_gate(blocks=100000)
        teach_decodes(g)
        g.running = [Req('a1', 'A', 4000, computed=4000, out=10)]
        g.waiting = Queue([Req('n1', 'N', 6000), Req('n2', 'M', 6000)])
        g.schedule()
        self.assertEqual(g._stats['u_e3_fast_steps'], g._stats['u_e3_steps'])
        self.assertEqual(g._stats['u_e3_holds'], 0)


# ----------------------------------------------------------------------------------------------------------------------
# L0-5  deadlock / starvation safety and degenerate states
# ----------------------------------------------------------------------------------------------------------------------
class TestL05Safety(unittest.TestCase):
    def test_empty_running_always_admits_head(self):
        g = make_gate(blocks=10)                            # K = 160 tokens: every program "overflows"
        g.running = []
        g.waiting = Queue([Req('n1', 'N1', 6000), Req('n2', 'N2', 9000)])
        g.schedule()
        self.assertTrue(g.seen['waiting'])                  # at least one call offered to vLLM
        self.assertIn('n1', g.seen['waiting'])

    def test_returning_warm_turn_never_e3_held_even_over_capacity(self):
        g = make_gate(blocks=10)
        teach_decodes(g)
        g._u_prog['W'] = v8_core.UnifiedProg(peak=50000.0, admitted=True,
                                            idle_since=time.monotonic() - 1.0)
        g.running = [Req('x', 'X', 5000, computed=5000, out=99)]
        g.waiting = Queue([Req('w', 'W', 50100, new=100)])
        g.schedule()
        # x's decode ends within one step and w's 5 s prefill would stall it: E2 (= Eq. 9 here) may hold w, but E3
        # never does -- W is an admitted program; its returning turn is part of the working set already
        self.assertEqual(g._stats['u_e3_holds'], 0)
        g.running = []                                      # nothing to exchange with: offered to vLLM
        g.schedule()
        self.assertIn('w', g.seen['waiting'])

    def test_running_requests_never_e3_held_and_cap_cut_restored(self):
        g = make_gate(blocks=10)
        teach_decodes(g)
        # running chunked prefill of an admitted program behind short decoders: E2 (= Eq. 9 here) may hold it,
        # E3 never does; the admission cap is lowered during schedule() and restored after
        g.running = [Req(f'd{i}', f'D{i}', 500, computed=500, out=99) for i in range(8)] + \
                    [Req('pf', 'P', 30000, computed=8192)]
        g.schedule()
        self.assertEqual(g.max_num_running_reqs, 64)
        if 'pf' not in g.seen['running']:
            self.assertEqual(g.cap_during, 63)
        self.assertEqual(g._stats['u_e3_holds'], 0)

    def test_degenerate_states_no_nan_no_crash(self):
        g = make_gate()
        g.running, g.waiting = [], Queue()
        for _ in range(3):
            g.schedule()
        g._u_refit(time.monotonic())
        for k, v in g._stats.items():
            if isinstance(v, float):
                self.assertFalse(math.isnan(v), k)
        self.assertEqual(v8_core.working_set_admits([], 0.0, 0.0, False), (set(), set(), 0.0))
        self.assertEqual(v8_core.working_set_admits([('a', 5.0)], 1e9, 0.0, True)[0], {'a'})   # unknown K: dormant
        fc = v8_core.RenewalForecast(None, 1.0, [], None, 0.0, [])
        self.assertEqual(fc.entries(1.0, 1.0, [0.5]), 0.0)
        self.assertEqual(v8_core.cond_done(None, 0, 1), 0.0)
        self.assertEqual(v8_core.cond_done(gap_curve([1.0] * 3), 2.0, 1.0), 0.0)
        self.assertEqual(v8_core.renewal_exchange_holds([], [], 0.02, 1e-4)[0], set())

    def test_lifecycle_gap_finish_dormant_resurrect(self):
        g = make_gate()
        g._step_s = 0.02                                    # set by _v8_prepare in a real step
        r1 = Req('a1', 'A', 1000, computed=1000, out=20)
        g._v8_keys_of(r1)                                   # first sight: new program A
        self.assertIn('A', g._u_prog)
        self.assertEqual(g._stats['u_new_programs'], 1)
        g.running = [r1]
        g._v12_horizon(time.monotonic(), [g._v8_view(r1, False)], [], [g._v8_view(r1, False)], [])
        self.assertTrue(g._u_prog['A'].admitted)
        g.running = []
        g._free_request(r1)                                 # tool gap starts
        self.assertIsNotNone(g._u_prog['A'].idle_since)
        self.assertEqual(g._u_prog['A'].peak, 1020.0)
        self.assertEqual(g._u_prog['A'].last_growth, 1020.0)     # first busy period: prompt + reply
        self.assertEqual(g._u_prog['A'].cur_growth, 0.0)
        g._u_prog['A'].idle_since -= 0.25
        g._v8_keys_of(Req('a2', 'A', 1100, new=80))         # returns: one uncensored gap ~0.25 s
        self.assertEqual(g._u_gap.n, 1)
        self.assertEqual(g._u_returns, 1)
        self.assertIsNone(g._u_prog['A'].idle_since)
        self.assertEqual(g._u_prog['A'].cur_growth, 80.0)        # the returning call's new tokens (client hint)
        # finish notice (repeated in every later request for 120 s): counted once, final sample recorded
        for i in range(3):
            g._v8_keys_of(Req(f'b{i}', 'B', 100, finished=['A']))
        self.assertNotIn('A', g._u_prog)
        self.assertEqual(g._u_finishes, 1)
        # dormant: idle longer than every observed gap -> dropped from E2 / E3, resurrected on return
        for _ in range(6):
            g._u_gap.add(0.5 * MS)
        g._u_prog['C'] = v8_core.UnifiedProg(peak=10.0, admitted=True,
                                            idle_since=time.monotonic() - 30.0)
        g._u_refit(time.monotonic())
        self.assertIn('C', g._u_dormant)
        g._v8_keys_of(Req('c2', 'C', 100))
        self.assertIn('C', g._u_prog)
        self.assertEqual(g._stats['u_resurrected'], 1)

    def test_legacy_patches_off_in_v12(self):
        env = {**V12_ENV, 'AIOLOS_V8_COLD': '1', 'AIOLOS_V8_KV': '2', 'AIOLOS_V8_AGG': 'sum'}
        g = make_gate(env)
        self.assertTrue(g._v12)
        self.assertFalse(g._cold_guard)
        self.assertFalse(g._v8_kv2)
        self.assertFalse(g._v8_kv)
        self.assertEqual(g._v8_agg, 'max')

    def test_other_arms_untouched(self):
        g = make_gate(FIX2_ENV)
        self.assertFalse(g._v12)
        self.assertFalse(hasattr(g, '_u_prog'))
        with mock.patch.dict(os.environ, {}, clear=True):
            g0 = Gate()
            Base.__init__(g0)
            g0._init_gate()
        self.assertFalse(g0._v12)

    def test_hook_cost_bounded(self):
        """64 decoders, 30 waiting prefills, 40 idle programs with learned renewal: one hook call stays cheap."""
        g = make_gate(blocks=30000)
        teach_decodes(g)
        now = time.monotonic()
        for x in [0.3, 0.5, 0.8, 1.2, 2.0] * 10:
            g._u_gap.add(x * MS)
        g._u_gap.fit()
        g._u_returns = 50
        for i in range(40):
            g._u_prog[f'I{i}'] = v8_core.UnifiedProg(peak=9000.0, admitted=True,
                                                    idle_since=now - 0.03 * i, w_next=0.5 + 0.01 * i)
        g.running = [Req(f'd{i}', f'D{i}', 2000 + 10 * i, computed=2000 + 10 * i, out=i % 99) for i in range(64)]
        g.waiting = Queue([Req(f'w{i}', f'W{i}', 4000 + 300 * i) for i in range(30)])
        g.schedule()
        t0 = time.perf_counter()
        for _ in range(20):
            g.schedule()
        per_call_ms = (time.perf_counter() - t0) / 20 * 1000
        print(f'\n[v12 hook] {per_call_ms:.2f} ms per schedule() with 64 decoders / 30 waiting / 40 idle')
        self.assertLess(per_call_ms, 25.0)


# ----------------------------------------------------------------------------------------------------------------------
# L0-6  router + engine parity (horizon_mr_u)
# ----------------------------------------------------------------------------------------------------------------------
A = 1 / 12000


def pools_with(short=10, long_=200, longer=260):
    p = cm.v8_core.ResidualPools(n_min=1)
    for _ in range(20):
        p.observe([(0,)], short)
        p.observe([(1,)], long_)
        p.observe([(2,)], longer)
    p.fit()
    return p


class TestL06RouterParity(unittest.TestCase):
    def _home(self, k_siblings, other_keys=(0,)):
        """Home replica: 4 decoding units of other programs + k queued sibling branches of fork program F."""
        rep = cm.Replica(0)
        for i in range(4):
            rep.add(cm.Inflight(f's{i}', f'S{i}', 500, 0, 0.0, -1e-4, keys=[other_keys]), -1e-4)
        for b in range(k_siblings):
            rep.add(cm.Inflight(f'f{b}', 'F', 14000, 6000, 0.5, 0.0, keys=[(1,)]), 0.0)
        return rep

    def test_e1_parity_removes_colocation_pull(self):
        pools = pools_with()
        cal = cm.Calib(a=A, beta0=0.02, beta1=0.0, beta2=0.0)
        legacy = cm.CostModel(cal, 'srpt', pools)
        uni = cm.CostModel(cal, 'srpt', pools, unified=True)
        c = cm.CallView(unit='F', L=14000, keys=[(1,)], m=200.0)
        n_leg, n_uni = [], []
        for k in range(0, 7):
            rep = self._home(k, other_keys=(2,))     # other phases W = 260 x 0.02 = 5.2 s > c alone (4.5 s)
            n_leg.append(legacy.delta_j(rep, c, 6000, 0.0)[1]['N'])
            n_uni.append(uni.delta_j(rep, c, 6000, 0.0, e3=(0.0, 0.0, 0.0))[1]['N'])
        # legacy: W_c = own_pf + p_c grows with every co-located sibling -> fewer units 'behind' -> cheaper home
        self.assertGreater(n_leg[0], n_leg[-1])
        # unified (engine agg='max'): the fork's index does not grow with its width
        self.assertEqual(len(set(n_uni)), 1)

    def test_queued_siblings_raise_the_future_step(self):
        pools = pools_with()
        cal = cm.Calib(a=A, beta0=0.02, beta1=0.001, beta2=1e-7)
        uni = cm.CostModel(cal, 'srpt', pools, unified=True)
        leg = cm.CostModel(cal, 'srpt', pools)
        self.assertGreater(uni.future_step(self._home(6), 0.0), uni.future_step(self._home(0), 0.0))
        c = cm.CallView(unit='F', L=14000, keys=[(1,)], m=200.0)
        # c's own decode now runs at the step it will share with its 6 queued siblings (legacy: today's step)
        d0 = uni.delta_j(self._home(0), c, 6000, 0.0, e3=(0.0, 0.0, 0.0))[1]['decode']
        d6 = uni.delta_j(self._home(6), c, 6000, 0.0, e3=(0.0, 0.0, 0.0))[1]['decode']
        self.assertGreater(d6, d0)
        self.assertEqual(leg.delta_j(self._home(0), c, 6000, 0.0)[1]['decode'],
                         leg.delta_j(self._home(6), c, 6000, 0.0)[1]['decode'])
        # queued calls of OTHER programs (not held) are interfered with too
        rep = self._home(0)
        i0 = uni.delta_j(rep, c, 6000, 0.0, e3=(0.0, 0.0, 0.0))[1]['interf']
        rep.add(cm.Inflight('q0', 'Q', 3000, 3000, 0.25, 0.0, keys=[(1,)]), 0.0)
        i1 = uni.delta_j(rep, c, 6000, 0.0, e3=(0.0, 0.0, 0.0))[1]['interf']
        self.assertGreater(i1, i0)

    def test_marginal_waiter_shift_not_full_phase(self):
        pools = pools_with(short=30, long_=150)
        cal = cm.Calib(a=A, beta0=0.015, beta1=0.0, beta2=0.0)
        rep = cm.Replica(0)
        rep.add(cm.Inflight('d0', 'DEC', 500, 0, 0.0, 199.8, keys=[(0,)]), 199.8)
        for i in range(5):                                  # 5 held waiting deep-research prefills
            rep.add(cm.Inflight(f'w{i}', f'WAIT{i}', 18000, 18000, 1.5, 0.0, keys=[(1,)]), 0.0)
        rep.num_waiting = 5
        c = cm.CallView(unit='API', L=1000, keys=[(0,)], m=30.0)
        _, leg = cm.CostModel(cal, 'srpt', pools).delta_j(rep, c, 100.0, 200.0)
        dj_u, uni = cm.CostModel(cal, 'srpt', pools, unified=True).delta_j(rep, c, 100.0, 200.0, e3=(0, 0, 0))
        self.assertEqual(uni['N_wait'], leg['N_wait'])
        ext_leg = leg['wait_delay'] * leg['N_wait']
        ext_uni = uni['p'] * (uni['N_wait'] + uni['N_dec'])
        self.assertAlmostEqual(dj_u - uni['own'] - uni['interf'] - uni['kv'], ext_uni)
        self.assertLess(ext_uni, ext_leg / 10)              # a short call no longer looks like 5 full phases

    def test_e3_overflow_is_marginal(self):
        pools = pools_with()
        uni = cm.CostModel(cm.Calib(a=A, s_restore=1e-5), 'fcfs', pools, unified=True)
        rep = cm.Replica(0)
        c = cm.CallView(unit='P', L=10000, keys=[(1,)], m=100.0)
        self.assertEqual(uni.delta_j(rep, c, 10000, 0.0, e3=(50000.0, 20000.0, 0.0))[1]['kv'], 0.0)   # unknown K
        self.assertEqual(uni.delta_j(rep, c, 10000, 0.0, e3=(50000.0, 20000.0, 100000.0))[1]['kv'], 0.0)
        b = uni.delta_j(rep, c, 10000, 0.0, e3=(90000.0, 20000.0, 100000.0))[1]
        self.assertAlmostEqual(b['overflow_tok'], 10000.0)
        self.assertAlmostEqual(b['kv'], 1e-5 * 10000.0)
        b2 = uni.delta_j(rep, c, 10000, 0.0, e3=(150000.0, 20000.0, 100000.0))[1]
        self.assertAlmostEqual(b2['overflow_tok'], 20000.0)  # only what c ADDS, not the existing overflow

    def _cluster(self, policy):
        clk = [1000.0]
        cal = cm.Calib(a=A, b=0.0, beta0=0.008, beta1=0.001, beta2=1e-7)
        p = pol.make_policy(policy, 2)
        cl = st.ClusterState(2, cal, 'srpt', clock=lambda: clk[0], unified=bool(getattr(p, 'unified', False)))
        cl._chars, cl._toks = 4.0, 1.0
        return cl, p, clk

    def test_policy_registration_and_flag(self):
        self.assertIn('horizon_mr_u', pol.POLICIES)
        cl, p, _ = self._cluster('horizon_mr_u')
        self.assertTrue(cl.unified and cl.model.unified)
        cl2, p2, _ = self._cluster('horizon_mr')
        self.assertFalse(cl2.unified or cl2.model.unified)

    def test_router_e3_concurrent_residency(self):
        cl, p, clk = self._cluster('horizon_mr_u')
        for rep in cl.replicas:
            rep.capacity_tokens = 200000
        sys_msg = [{'role': 'system', 'content': 'agent'}]
        c1 = cl.new_call({'messages': sys_msg + [{'role': 'user', 'content': 'x' * 4000}]}, 'P', '')
        r, info = p.choose(c1, cl)
        cl.dispatch(c1, r)
        self.assertGreater(cl.e3_demand(clk[0])[r], 0.0)    # in-flight footprint
        clk[0] += 1.0
        cl.complete(c1, {'prompt_tokens': 1000, 'completion_tokens': 50}, 'ok')
        D = cl.e3_demand(clk[0])
        self.assertAlmostEqual(D[r], 1050.0)                # idle prefix, no gap evidence yet: w = 1
        self.assertEqual(D[1 - r], 0.0)
        c2 = cl.new_call({'messages': sys_msg + [{'role': 'user', 'content': 'x' * 4000},
                                                 {'role': 'assistant', 'content': 'ok'},
                                                 {'role': 'user', 'content': 'more ' * 50}]}, 'P', '')
        Dr, need_r, K = cl.e3_inputs(c2, r, clk[0])
        Do, need_o, _ = cl.e3_inputs(c2, 1 - r, clk[0])
        self.assertEqual(K, 200000.0)
        self.assertLess(need_r, need_o)                      # its own resident prefix lives on r
        cl.new_call({'messages': sys_msg, 'vllm_xargs': {'aiolos_finished_progs': ['P', 'P']}}, 'Q', '')
        self.assertIn('P', cl.prog_done)
        clk[0] += 0.5
        self.assertEqual(cl.e3_demand(clk[0])[r], 0.0)      # finished programs no longer occupy HBM
        cl.refit()
        c3 = cl.new_call({'messages': sys_msg + [{'role': 'user', 'content': 'y' * 400}]}, 'Q', '')
        r3, info3 = p.choose(c3, cl)
        self.assertEqual(len(info3['dj']), 2)
        self.assertTrue(all(v is not None and math.isfinite(v) for v in info3['dj']))

    def test_router_tip_growth_recorded(self):
        cl, p, clk = self._cluster('horizon_mr_u')
        sys_msg = [{'role': 'system', 'content': 'agent'}]
        c1 = cl.new_call({'messages': sys_msg + [{'role': 'user', 'content': 'x' * 400}]}, 'P', '')
        cl.dispatch(c1, 0)
        cl.complete(c1, {'prompt_tokens': 1000, 'completion_tokens': 50}, 'ok')
        c2 = cl.new_call({'messages': sys_msg + [{'role': 'user', 'content': 'x' * 400}]}, 'P', '')
        cl.dispatch(c2, 0)
        cl.complete(c2, {'prompt_tokens': 1300, 'completion_tokens': 70}, 'ok')
        self.assertEqual(cl.tips[('P', '')].growth, 1370 - 1050)

    def test_router_arrival_externality_stops_cold_recompute_of_long_warm_prefix(self):
        """v12.1 regression: 14K warm swe_loop with sibling on r0 must NOT migrate to idle cold r1 for $0."""
        pools = pools_with(short=30, long_=100)
        cal = cm.Calib(a=1 / 6600, beta0=0.02, beta1=0.0005, beta2=1e-7)
        uni = cm.CostModel(cal, 'srpt', pools, unified=True)
        r_home = cm.Replica(0)
        r_home.add(cm.Inflight('sib', 'SWE0', 14000, 700, 0.11, 0.0, keys=[(1,)]), 0.0)
        r_cold = cm.Replica(1)                                 # empty cold replica
        c = cm.CallView(unit='SWE0', L=14776, keys=[(1,)], m=100.0)
        ow_home = uni.units(r_home, 0.2)[0]['SWE0'].W
        dj_home, _ = uni.delta_j(r_home, c, 735.0, 0.2, own_elsewhere=0.0, arrival_rate=1.8)
        dj_cold, br_cold = uni.delta_j(r_cold, c, 14776.0, 0.2, own_elsewhere=ow_home, arrival_rate=1.8)
        self.assertGreater(br_cold['arr_ext'], 3.0)            # 0.5 * 1.8 * 2.24^2 ~ 4.5 s
        self.assertLess(dj_home, dj_cold)                      # stays home instead of 14K cold recompute!
        # Meanwhile a short 500-tok api_agent call has negligible arr_ext (~0.005 s) and still balances to r_cold
        c_api = cm.CallView(unit='API0', L=500, keys=[(0,)], m=30.0)
        _, br_api = uni.delta_j(r_cold, c_api, 500.0, 0.2, arrival_rate=1.8)
        self.assertLess(br_api['arr_ext'], 0.02)


# ----------------------------------------------------------------------------------------------------------------------
# L0-7  launcher wiring (static) + bash syntax
# ----------------------------------------------------------------------------------------------------------------------
class TestL07Launchers(unittest.TestCase):
    SINGLE = ('ab_gate_v9.sh', 'ab_gate_v9_a800.sh', 'ab_gate_v9_norevive.sh', 'ab_gate_v9_backoff.sh')

    def _arm(self, src, name):
        import re
        m = re.search(r'^\s{4}' + re.escape(name) + r'\)\s*(.*?);;', src, re.M | re.S)
        self.assertIsNotNone(m, name)
        return m.group(1)

    def test_v12_arms_in_every_launcher(self):
        for fn in self.SINGLE + ('ab_multi_a800.sh',):
            src = (ROOT / 'cluster' / fn).read_text()
            for arm, cv in (('v12_unified', None), ('v12_unified_cv1', 'V12CV=0')):
                spec = self._arm(src, arm)
                for tok in ('V8UNIFIED=1', 'V8AGG=max', 'ALLW=1', 'V8=1', 'ORDER=1', 'V8COLD=0', '--send-finished',
                            '--send-rank', 'V8RULE=horizon'):
                    self.assertIn(tok, spec, f'{fn}:{arm}:{tok}')
                if cv:
                    self.assertIn(cv, spec)
            self.assertIn('V8UNIFIED=0; V12CV=${AIOLOS_V12_CV:-0}; V12PHI=${AIOLOS_V12_E2_PHI:-1}; '
                          'V12REN=${AIOLOS_V12_E2_RENEWAL:-1}; V12E3=${AIOLOS_V12_E3:-1}; V12AGG=${AIOLOS_V12_E1_AGG:-max}', src, fn)   # v12.4 defaults
            self.assertIn('AIOLOS_V12_CV=$V12CV AIOLOS_V12_E2_PHI=$V12PHI AIOLOS_V12_E2_RENEWAL=$V12REN '
                          'AIOLOS_V12_E3=$V12E3 AIOLOS_V12_E1_AGG=$V12AGG', src, fn)
            for arm, tok in (('v12_unified_slack', 'V12CV=1'), ('v12_unified_phi0', 'V12PHI=0'),
                             ('v12_unified_noren', 'V12REN=0'), ('v12_unified_noe3', 'V12E3=0'),
                             ('v12_unified_e1sum', 'V12AGG=sum')):
                spec = self._arm(src, arm)                                   # diagnostic arms: one toggle each
                self.assertIn('V8UNIFIED=1', spec, f'{fn}:{arm}')
                self.assertIn(tok, spec, f'{fn}:{arm}')
            self.assertIn('AIOLOS_V8_UNIFIED=$V8UNIFIED AIOLOS_V12_CV=$V12CV', src, fn)
        multi = (ROOT / 'cluster' / 'ab_multi_a800.sh').read_text()
        self.assertIn('if [ "$RPOL" = horizon_mr_u ]; then', multi)
        self.assertIn('AIOLOS_RESTORE_S_PER_TOK="$RESTORE_S"', multi)
        for fn in self.SINGLE:
            self.assertIn('AIOLOS_RESTORE_S_PER_TOK=${AIOLOS_RESTORE_S_PER_TOK:-', (ROOT / 'cluster' / fn).read_text())

    def test_bash_syntax(self):
        import subprocess
        for fn in self.SINGLE + ('ab_multi_a800.sh',):
            r = subprocess.run(['bash', '-n', str(ROOT / 'cluster' / fn)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, fn + r.stderr)


if __name__ == '__main__':
    unittest.main()


# ----------------------------------------------------------------------------------------------------------------------
# L0-8  v12.4 Theorem 1': renewal credit 1 - phi_v (phi = share of v's service transferred from running decoders)
# ----------------------------------------------------------------------------------------------------------------------
A6000_ENV = {**V12_ENV, 'AIOLOS_STEP_BASE_S': '0.0079', 'AIOLOS_STEP_PER_SEQ_S': '0.00093',
             'AIOLOS_STEP_PER_KVTOK_S': '1.07e-7'}                 # MoE TP2 calibration: KV/sequence-bound step
A800_ENV = {**V12_ENV, 'AIOLOS_STEP_BASE_S': '0.035', 'AIOLOS_STEP_PER_SEQ_S': '0.0003',
            'AIOLOS_STEP_PER_KVTOK_S': '3.28e-8'}                  # 70B TP8: weight(base)-bound step


def _rand_e2_case(rng, gap, ia):
    n_units = rng.randint(1, 12)
    urank = {f'U{i}': rng.choice([rng.uniform(0, 8), round(rng.uniform(0, 8), 0)]) for i in range(n_units)}
    decs = [View(f'{u}d{j}', w, 0, rng.uniform(1, 300), u) for u, w in urank.items() for j in range(rng.randint(1, 4))]
    pfs = []
    for i in range(rng.randint(1, 10)):
        u = rng.choice(list(urank) + [f'N{i}'])
        pfs.append(View(f'v{i}', urank.get(u, rng.uniform(0, 10)), rng.randint(1, 30000), 1.0, u))
    idle = [(rng.uniform(0, 3), rng.uniform(0, 10)) for _ in range(rng.randint(0, 15))]
    fc = v8_core.RenewalForecast(gap, rng.uniform(0.2, 1.0), idle, ia, rng.uniform(0, 5),
                                 sorted(rng.uniform(0, 10) for _ in range(20)))
    return pfs, decs, fc, rng.uniform(0.01, 0.05), rng.choice([1e-4, 1.5e-4])


def _fresh_diag():
    return {'eq9': 0, 'released': 0, 'noncritical': 0, 'entries_sum': 0.0, 'entries_n': 0}


class TestL08TransferCredit(unittest.TestCase):
    def setUp(self):
        rng = random.Random(41)
        self.gap = gap_curve([rng.uniform(0.05, 4.0) for _ in range(60)], [rng.uniform(0.1, 3.0) for _ in range(8)])
        self.ia = gap_curve([rng.uniform(0.2, 3.0) for _ in range(30)])

    def test_service_transfer_endpoints(self):
        st = v8_core.service_transfer
        self.assertEqual(st(0, 0.03, 1e-3, 1e-7, 12000), 0.0)          # nothing running: all spare capacity
        self.assertEqual(st(8, 0.0, 1e-3, 1e-7, 12000), 0.0)           # no step model
        self.assertEqual(st(8, 0.03, 0.0, 0.0, 12000), 0.0)            # flat step: pure spare capacity
        self.assertEqual(st(30, 0.03, 1e-3, 1e-7, 12000), 1.0)         # clipped at a pure transfer
        self.assertAlmostEqual(st(10, 0.04, 3e-4, 3.28e-8, 12000), 10 * (3e-4 + 3.28e-8 * 12000) / 0.04)
        self.assertLess(st(10, 0.04, 3e-4, 3.28e-8, 1000), st(10, 0.04, 3e-4, 3.28e-8, 30000))   # monotone in L_v

    def test_full_transfer_is_eq9_bit_identical(self):
        """phi = 1 (credit 0) with an ACTIVE forecast decides exactly like Eq. 9 (gate_decision rule 'horizon')."""
        rng = random.Random(5)
        for trial in range(600):
            pfs, decs, fc, step, spt = _rand_e2_case(rng, self.gap, self.ia)
            eq9 = prio_gate.gate_decision(pfs, decs, step, spt, 1.0, 0.0, 1.0, 'horizon', None, False, 8192)
            held, diag = v8_core.renewal_exchange_holds(pfs, decs, step, spt, None, fc,
                                                        credit={v.rid: 0.0 for v in pfs})
            self.assertEqual(held, eq9, trial)
            self.assertEqual(diag['released'], 0)
            self.assertEqual(diag['entries_n'], 0)                    # the forecast is never even evaluated

    def test_zero_transfer_is_theorem1(self):
        """phi = 0 (credit 1) is the v12.3 Theorem 1 exactly."""
        rng = random.Random(6)
        for trial in range(600):
            pfs, decs, fc, step, spt = _rand_e2_case(rng, self.gap, self.ia)
            a, _ = v8_core.renewal_exchange_holds(pfs, decs, step, spt, None, fc)
            b, _ = v8_core.renewal_exchange_holds(pfs, decs, step, spt, None, fc, credit={v.rid: 1.0 for v in pfs})
            self.assertEqual(a, b, trial)

    def test_credit_is_monotone(self):
        """Less renewal credit (a more saturated engine) never releases more: holds grow as credit falls."""
        rng = random.Random(8)
        for trial in range(300):
            pfs, decs, fc, step, spt = _rand_e2_case(rng, self.gap, self.ia)
            prev = None
            for c in (1.0, 0.75, 0.5, 0.25, 0.0):
                held, _ = v8_core.renewal_exchange_holds(pfs, decs, step, spt, None, fc,
                                                         credit={v.rid: c for v in pfs})
                if prev is not None:
                    self.assertTrue(prev <= held, (trial, c))
                prev = held

    def test_incremental_equals_reference_with_random_credit(self):
        rng = random.Random(13)
        for trial in range(500):
            pfs, decs, fc, step, spt = _rand_e2_case(rng, self.gap, self.ia)
            cr = {v.rid: rng.choice([0.0, 1.0, rng.random()]) for v in pfs}
            crit = rng.choice([None, {v.rid: rng.choice([1.0, 1.0, 0.0]) for v in pfs}])
            fast, df = v8_core.renewal_exchange_holds(pfs, decs, step, spt, crit, fc, credit=cr)
            ref, dr = v8_core._renewal_reference(pfs, decs, step, spt, crit, fc, _fresh_diag(), credit=cr)
            self.assertEqual(fast, ref, trial)
            self.assertEqual((df['eq9'], df['released']), (dr['eq9'], dr['released']), trial)

    def test_incremental_without_forecast_equals_reference(self):
        """The O(D log D + P U) path now also serves Eq. 9 (no forecast): same holds as the per-prefill loop."""
        rng = random.Random(17)
        for trial in range(500):
            pfs, decs, _, step, spt = _rand_e2_case(rng, self.gap, self.ia)
            slk = rng.choice([None, {v.rid: rng.choice([0.0, rng.uniform(0.01, 3.0)]) for v in pfs}])
            fast, df = v8_core.renewal_exchange_holds(pfs, decs, step, spt, None, None, slack=slk)
            ref, dr = v8_core._renewal_reference(pfs, decs, step, spt, None, None, _fresh_diag(), slack=slk)
            self.assertEqual(fast, ref, trial)
            self.assertEqual((df['eq9'], df['noncritical']), (dr['eq9'], dr['noncritical']), trial)

    def _renewal_engine(self, env):
        g = make_gate(env, blocks=0)
        teach_decodes(g)
        now = time.monotonic()
        for x in [0.3, 0.4, 0.5, 0.6, 0.7] * 8:
            g._u_gap.add(x * MS)
        g._u_gap.fit()
        g._u_returns = 40
        for i in range(15):                               # idle admitted programs, higher priority next phase
            g._u_prog[f'I{i}'] = v8_core.UnifiedProg(peak=8000.0, admitted=True, idle_since=now - 0.05 * i,
                                                    w_next=0.5)
        g.running = [Req(f'd{i}', f'D{i}', 1000, computed=1000, out=100 - 10 * (i + 1)) for i in range(8)]
        g.waiting = Queue([Req('cold', 'C', 12000)])
        g.schedule()
        return g

    def test_saturated_engine_keeps_heavy_cold_start_behind_short_jobs(self):
        """KV/sequence-bound step (A6000): the same renewal that releases on a flat step is a pure transfer here."""
        g = self._renewal_engine(A6000_ENV)
        self.assertNotIn('cold', g.seen['waiting'])
        self.assertEqual(g._stats['u_e2_renewal_releases'], 0)
        self.assertLess(g._stats['u_e2_credit_mean'], 0.05)

    def test_weight_bound_engine_still_releases_starved_cold_start(self):
        """Base(weight)-bound step (70B TP8): spare capacity, Theorem 1 credit almost in full -> released."""
        g = self._renewal_engine(A800_ENV)
        self.assertIn('cold', g.seen['waiting'])
        self.assertGreaterEqual(g._stats['u_e2_renewal_releases'], 1)
        self.assertGreater(g._stats['u_e2_credit_mean'], 0.7)

    def test_phi_ablation_restores_v123(self):
        g = self._renewal_engine({**A6000_ENV, 'AIOLOS_V12_E2_PHI': '0'})
        self.assertIn('cold', g.seen['waiting'])               # v12.3: Theorem 1 credit in full
        self.assertEqual(g._stats['u_e2_credit_mean'], 1.0)

    def test_renewal_ablation_is_eq9(self):
        g = self._renewal_engine({**A800_ENV, 'AIOLOS_V12_E2_RENEWAL': '0'})
        self.assertNotIn('cold', g.seen['waiting'])

    def test_restore_cost_is_recompute_or_reload(self):
        """R_Q: recompute without a CPU tier, PCIe reload with one (the v12.4 (1 + n) externality was reverted)."""
        g = make_gate(V12_ENV, connector=False)
        self.assertAlmostEqual(g._u_restore_s(10000), 1e-4 * 10000)
        g2 = make_gate(V12_ENV, connector=True)
        self.assertAlmostEqual(g2._u_restore_s(10000), g2._u_restore * 10000)

    def test_e1_sum_ablation_switch(self):
        """AIOLOS_V12_E1_AGG=sum: W = sum_r Tp(r) + max_r m(a_r) t_d (legacy) -- a fork outranks a serial call."""
        self.assertEqual(make_gate()._v8_agg, 'max')
        self.assertEqual(make_gate({**V12_ENV, 'AIOLOS_V12_E1_AGG': 'sum'})._v8_agg, 'sum')
        seen = {}
        for agg in ('max', 'sum'):
            g = make_gate({**V12_ENV, 'AIOLOS_V12_E1_AGG': agg})
            teach_decodes(g)
            g.running = [Req('d0', 'D', 1000, computed=1000, out=0)]             # Td = 2 s: nothing is held
            # fork F: 4 branches of 3000 new tokens (Tp 0.3 s each); serial S: one 9000-token call (Tp 0.9 s)
            g.waiting = Queue([Req('s', 'S', 9000)] + [Req(f'f{i}', 'F', 3000) for i in range(4)])
            g.schedule()
            seen[agg] = list(g.seen['waiting'])
        self.assertEqual(seen['max'], ['f0', 'f1', 'f2', 'f3', 's'])        # W_F = 0.3 + 2.0 < W_S = 0.9 + 2.0
        self.assertEqual(seen['sum'], ['s', 'f0', 'f1', 'f2', 'f3'])        # W_F = 1.2 + 2.0 > W_S
