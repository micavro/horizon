"""Multi-replica router (experiments/branching_workloads_20261210/router/), its harness edits and the runner script.

Run: python -m pytest tests/branching_workloads_20261210/test_replica_router.py   (aiohttp needed for the HTTP tests)
"""
from __future__ import annotations

import asyncio
import json
import math
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2] / 'experiments' / 'branching_workloads_20261210'
for sub in ('router', 'engine_hook', 'workloads', 'analysis'):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import cost_model as cm  # noqa: E402
import mr_report  # noqa: E402
import policies as pol  # noqa: E402
import prefix_index as pi  # noqa: E402
import state as st  # noqa: E402

try:
    import aiohttp
    from aiohttp import web
except ImportError:                     # pragma: no cover
    aiohttp = None

A = 1 / 12000                           # s/token prefill used throughout


def msgs(*contents):
    out = [{'role': 'system', 'content': 'You are an agent.'}]
    for i, c in enumerate(contents):
        out.append({'role': 'user' if i % 2 == 0 else 'assistant', 'content': c})
    return out


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def cluster(R=2, discipline='fcfs', **calib):
    clk = Clock()
    cal = cm.Calib(a=A, b=0.0, beta0=0.008, beta1=0.001, beta2=1e-7, **calib)
    cl = st.ClusterState(R, cal, discipline, clock=clk)
    cl._chars, cl._toks = 4.0, 1.0       # 0.25 tokens/char, as if learned
    return cl, clk


def serve_call(cl, body, prog, branch, r, prompt_tokens, cached, out, reply='ok'):
    c = cl.new_call(body, prog, branch)
    cl.dispatch(c, r)
    cl.complete(c, {'prompt_tokens': prompt_tokens, 'completion_tokens': out,
                    'prompt_tokens_details': {'cached_tokens': cached}}, reply)
    return c


# ------------------------------------------------------------------------------------------------ prefix index ---
class TestPrefixIndex(unittest.TestCase):
    def test_chain_hashes_share_prefix_and_extend_matches_reply(self):
        a, ca = pi.chain_hashes(msgs('q1', 'r1', 'q2'))
        b, _ = pi.chain_hashes(msgs('q1', 'r1', 'other'))
        self.assertEqual(a[:3], b[:3])
        self.assertNotEqual(a[3], b[3])
        self.assertEqual(ca[-1], len('You are an agent.') + 2 + 2 + 2)
        prompt = msgs('q1')
        h, _ = pi.chain_hashes(prompt)
        self.assertEqual(pi.extend_hash(h[-1], {'role': 'assistant', 'content': 'r1'}),
                         pi.chain_hashes(prompt + [{'role': 'assistant', 'content': 'r1'}])[0][-1])

    def test_extra_fields_and_role_change_the_hash(self):
        m1 = [{'role': 'user', 'content': 'x'}]
        m2 = [{'role': 'assistant', 'content': 'x'}]
        m3 = [{'role': 'user', 'content': 'x', 'name': 'n'}]
        hs = {pi.chain_hashes(m)[0][0] for m in (m1, m2, m3)}
        self.assertEqual(len(hs), 3)

    def test_longest_match_exact_not_overwritten_and_lru_bound(self):
        idx = pi.PrefixIndex(2, max_entries=3)
        h, _ = pi.chain_hashes(msgs('a', 'b', 'c'))
        idx.insert(0, h[:2], [10, 20], 1.0, [False, True])
        self.assertEqual(idx.match(0, h), (2, 20, 1.0))
        self.assertEqual(idx.match(1, h), (0, 0, None))
        idx.insert(0, h[:2], [11, 99], 2.0)               # estimates: touch, never overwrite exact
        self.assertEqual(idx.match(0, h)[1:], (20, 2.0))
        idx.insert(0, h, [1, 2, 3, 4], 3.0)
        self.assertEqual(idx.size(0), 3)                 # oldest entry evicted

    def test_residency_curve_is_isotonic_and_recovers_eviction(self):
        c = pi.ResidencyCurve()
        for g in range(0, 10):
            c.add(g, 1.0)
        for g in range(30, 60):
            c.add(g, 0.25)
        c.add(5, 0.0)                                    # noise inside the warm region
        self.assertGreater(c(2), 0.85)
        self.assertAlmostEqual(c(45), 0.25, places=6)
        vals = [c(g) for g in range(0, 70, 3)]
        self.assertEqual(vals, sorted(vals, reverse=True))

    def test_residency_model_fallbacks(self):
        m = pi.ResidencyModel(2, n_min=3)
        self.assertEqual(m.rho(0, 100), 1.0)             # no evidence
        m.observe(1, 10, 0.0)
        self.assertEqual(m.rho(0, 10), 0.0)              # pooled until replica 0 has its own n_min
        for _ in range(3):
            m.observe(0, 10, 1.0)
        self.assertEqual(m.rho(0, 10), 1.0)

    def test_liveness_fades_long_idle_chains(self):
        lv = pi.Liveness()
        self.assertEqual(lv.prob(5, []), 1.0)
        for g in (1, 2, 3, 4, 5, 6, 7, 8):
            lv.add_gap(g)
        idle = sorted([100.0, 200.0, 300.0])            # chains of programs that never came back
        self.assertGreater(lv.prob(0.5, idle), 0.7)
        self.assertEqual(lv.prob(50, idle), 0.0)


# --------------------------------------------------------------------------------------------------- cost model ---
class TestCostModel(unittest.TestCase):
    def test_prefill_linear_and_quadratic(self):
        c = cm.Calib(a=1e-4, b=0.0)
        self.assertAlmostEqual(c.prefill(1000, 5000), 0.1)
        q = cm.Calib(a=1e-4, b=1e-9)
        self.assertAlmostEqual(q.prefill(1000, 5000), 0.1 + 1e-9 * 1000 * (5000 - 500))
        self.assertEqual(c.prefill(-5, 0), 0.0)

    def test_fit_prefill_recovers_a_b_and_falls_back(self):
        a, b = 6e-5, 2e-10
        probe = {'prefill': [{'tokens': n, 'tok_per_s': n / (a * n + b * n * n / 2)} for n in (2048, 8192, 16384, 32768)]}
        fa, fb = cm.fit_prefill(probe)
        self.assertAlmostEqual(fa / a, 1.0, places=4)
        self.assertAlmostEqual(fb / b, 1.0, places=4)
        flat = {'prefill': [{'tokens': n, 'tok_per_s': 12000.0} for n in (2048, 8192, 32768)]}
        fa, fb = cm.fit_prefill(flat)
        self.assertAlmostEqual(fa, 1 / 12000, places=9)
        self.assertLess(fb, 1e-15)

    def test_calib_from_env(self):
        c = cm.Calib.from_env({'AIOLOS_PREFILL_S_PER_TOK': '0.0001', 'AIOLOS_STEP_BASE_S': '0.01',
                               'AIOLOS_STEP_PER_SEQ_S': '0.002', 'AIOLOS_STEP_PER_KVTOK_S': '1e-7',
                               'ROUTER_PREFILL_B': '1e-10'})
        self.assertEqual((c.a, c.b, c.beta0, c.beta1, c.beta2), (1e-4, 1e-10, 0.01, 0.002, 1e-7))
        self.assertEqual(c.restore, 1e-4)
        self.assertEqual(cm.Calib.from_env({}, s_restore=6e-6).restore, 6e-6)

    def test_lindley_backlog_and_correction(self):
        rep = cm.Replica(0)
        rep.add(cm.Inflight('a', 'P', 1000, 1000, 2.0, 0.0), 0.0)
        rep.add(cm.Inflight('b', 'Q', 1000, 1000, 1.0, 0.0), 0.5)
        self.assertAlmostEqual(rep.backlog(0.5), 2.5)
        self.assertAlmostEqual(rep.calls['b'].pi, 0.5 + 1.5 + 1.0)
        rep.remove('b', 1.0, actual_pf=0.25)             # over-estimated by 0.75 s, still queued
        self.assertAlmostEqual(rep.backlog(1.0), 2.0 - 0.75)
        rep.remove('a', 10.0, None)
        self.assertEqual(rep.backlog(10.0), 0.0)

    def test_prop1_reduces_to_naive_rule_without_externality(self):
        """FCFS, no decoders, no KV pressure: stay on h iff T_wait(h) <= T_wait(r') + a * C_P."""
        model = cm.CostModel(cm.Calib(a=A, beta1=0.0, beta2=0.0), 'fcfs')
        C_P, L = 24000, 25000                            # recompute on r' = 2.0 s
        for wait_h, naive_stays in ((3.0, False), (1.5, True)):
            h, alt = cm.Replica(0), cm.Replica(1)
            h.add(cm.Inflight('x', 'OTHER', 1, 1, wait_h, 0.0), 0.0)
            c = cm.CallView(unit='P', L=L, keys=[(1,)], m=10.0)
            dj_h, _ = model.delta_j(h, c, L - C_P, 0.0)
            dj_alt, _ = model.delta_j(alt, c, L, 0.0)
            self.assertEqual(dj_h <= dj_alt, naive_stays)
            self.assertEqual(wait_h <= 0.0 + A * C_P, naive_stays)

    def test_prop1_recompute_externality_keeps_call_home(self):
        """r' has idle queue but 3 decoding programs: the naive rule migrates, Delta J stays (1 + N_r' factor)."""
        model = cm.CostModel(cm.Calib(a=A, beta1=0.0, beta2=0.0), 'fcfs')
        h, alt = cm.Replica(0), cm.Replica(1)
        h.add(cm.Inflight('x', 'OTHER', 1, 1, 3.0, 0.0), 0.0)
        for i in range(3):
            alt.add(cm.Inflight(f'd{i}', f'D{i}', 100, 0, 0.0, -1.0), -1.0)   # decoding
        c = cm.CallView(unit='P', L=25000, keys=[(1,)], m=10.0)
        dj_h, bh = model.delta_j(h, c, 1000, 0.0)
        dj_alt, ba = model.delta_j(alt, c, 25000, 0.0)
        self.assertEqual(ba['N'], 3)
        self.assertGreater(3.0, A * 24000)               # naive rule would migrate
        self.assertLess(dj_h, dj_alt)                    # Delta J keeps it home

    def test_srpt_confines_externality_to_larger_phases(self):
        pools = cm.v8_core.ResidualPools(n_min=1)
        for _ in range(20):
            pools.observe([(0,)], 10)        # short decodes (api-like)
            pools.observe([(1,)], 2000)      # long decodes
        pools.fit()
        rep = cm.Replica(0)
        for i in range(4):          # decoding since just now (age ~0 tokens)
            rep.add(cm.Inflight(f's{i}', f'S{i}', 500, 0, 0.0, -1e-4, keys=[(0,)]), -1e-4)
        rep.add(cm.Inflight('l0', 'LONG', 500, 0, 0.0, -1e-4, keys=[(1,)]), -1e-4)
        c = cm.CallView(unit='NEW', L=16000, keys=[(1,)], m=500.0)
        _, b_srpt = cm.CostModel(cm.Calib(a=A), 'srpt', pools).delta_j(rep, c, 16000, 0.0)
        _, b_fcfs = cm.CostModel(cm.Calib(a=A), 'fcfs', pools).delta_j(rep, c, 16000, 0.0)
        self.assertEqual(b_fcfs['N'], 5)
        self.assertEqual(b_srpt['N'], 1)                 # only the long-phase program is delayed

    def test_srpt_waiting_reconstruction_and_full_phase_externality(self):
        """A large prefill held in waiting for 200s must NOT be treated as a 200s-old decoder, and an incoming
        short api-like call must pay its full decode phase against gated waiting units behind it."""
        pools = cm.v8_core.ResidualPools(n_min=1)
        for _ in range(20):
            pools.observe([(0,)], 30)        # short api call
            pools.observe([(1,)], 150)       # deep_research call
        pools.fit()
        model = cm.CostModel(cm.Calib(a=A, beta0=0.015, beta1=0.0, beta2=0.0), 'srpt', pools)
        rep = cm.Replica(0)
        # Short active decoder (age ~13 < 30) + large 18k prefill dispatched 200s ago (pi already passed!)
        rep.add(cm.Inflight('d0', 'DEC', 500, 0, 0.0, 199.8, keys=[(0,)]), 199.8)
        rep.add(cm.Inflight('w0', 'WAIT_DR', 18000, 18000, 1.5, 0.0, keys=[(1,)]), 0.0)
        rep.num_waiting = 1
        # Must exclude w0 from decode_state and ages(), and keep w0 as waiting with full pf=1.5s
        _, dec = model.decode_state(rep, 200.0)
        self.assertEqual([c.cid for c in dec], ['d0'])
        self.assertEqual(len(model.ages(rep, 200.0)), 1)
        units, _ = model.units(rep, 200.0)
        self.assertTrue(units['WAIT_DR'].waiting and not units['WAIT_DR'].decoding)
        self.assertAlmostEqual(units['WAIT_DR'].prefill, 1.5)
        # Incoming cached short api call (u=100, p_c~0.008s, m=30 -> decode~0.45s): must pay full wait_delay!
        short_c = cm.CallView(unit='API', L=1000, keys=[(0,)], m=30.0)
        dj_busy, b_busy = model.delta_j(rep, short_c, 100.0, 200.0)
        self.assertEqual(b_busy['N_wait'], 1)
        self.assertEqual(b_busy['N_dec'], 0)
        self.assertGreater(b_busy['wait_delay'], 0.45)
        # Compared to an empty cold replica (u=1000 -> p_c~0.083s), router MUST prefer empty replica!
        empty = cm.Replica(1)
        dj_empty, _ = model.delta_j(empty, short_c, 1000.0, 200.0)
        self.assertLess(dj_empty, dj_busy)

    def test_kv_eviction_term(self):
        model = cm.CostModel(cm.Calib(a=A, s_restore=1e-5), 'fcfs')
        rep = cm.Replica(0)
        c = cm.CallView(unit='P', L=10000, keys=[(1,)], m=100.0)
        dj0, b0 = model.delta_j(rep, c, 10000, 0.0, warm_at_risk=50000)
        self.assertEqual(b0['kv'], 0.0)                  # unknown capacity -> no eviction
        rep.capacity_tokens, rep.kv_usage = 20000, 0.75  # 5000 free
        _, b1 = model.delta_j(rep, c, 10000, 0.0, warm_at_risk=50000)
        self.assertAlmostEqual(b1['evict_tok'], 10000 + 100 - 5000)
        self.assertAlmostEqual(b1['kv'], 1e-5 * 5100)
        _, b2 = model.delta_j(rep, c, 10000, 0.0, warm_at_risk=1000)
        self.assertEqual(b2['evict_tok'], 1000)          # cannot evict more than is warm

    def test_bad_discipline(self):
        with self.assertRaises(ValueError):
            cm.CostModel(cm.Calib(), 'lifo')


# -------------------------------------------------------------------------------------------------- cluster state ---
class TestClusterState(unittest.TestCase):
    def test_tips_migration_pingpong_and_spill(self):
        cl, clk = cluster(R=3)
        b1 = {'messages': msgs('task')}
        serve_call(cl, b1, 'P', '', 0, 100, 0, 10, 'plan')
        self.assertEqual(cl.counters['cold'], 1)
        b2 = {'messages': msgs('task', 'plan', 'go on')}
        c2 = serve_call(cl, b2, 'P', '', 1, 120, 0, 10, 'r2')       # moved: 0 -> 1
        self.assertEqual(c2.kind, 'migrate')
        b3 = {'messages': msgs('task', 'plan', 'go on', 'r2', 'more')}
        serve_call(cl, b3, 'P', '', 0, 140, 0, 10, 'r3')             # 1 -> 0: A -> B -> A
        self.assertEqual(cl.counters['migrations'], 2)
        self.assertEqual(cl.counters['pingpong'], 1)
        # fork: two new branches of P whose parent prefix lives on replica 0
        fb = {'messages': msgs('task', 'plan', 'go on', 'r3', 'branch')}
        s1 = cl.new_call(fb, 'P', 'G/b0')
        self.assertEqual(s1.best, 0)
        cl.dispatch(s1, 0)
        cl.complete(s1, {'prompt_tokens': 160, 'completion_tokens': 10}, 'ok0')
        s2 = cl.new_call(fb, 'P', 'G/b1')
        cl.dispatch(s2, 2)
        cl.complete(s2, {'prompt_tokens': 160, 'completion_tokens': 10}, 'ok1')
        self.assertEqual((s1.kind, s2.kind), ('colocate', 'spill'))
        self.assertEqual(cl.counters['spills'], 1)

    def test_new_tokens_hint_kept_only_where_prefix_lives(self):
        cl, _ = cluster(R=2)
        serve_call(cl, {'messages': msgs('t')}, 'P', '', 1, 100, 0, 5, 'a')
        c = cl.new_call({'messages': msgs('t', 'a', 'next')}, 'P', '')
        self.assertTrue(cl.keep_new_tokens_hint(c, 1))
        self.assertFalse(cl.keep_new_tokens_hint(c, 0))
        cold = cl.new_call({'messages': [{'role': 'user', 'content': 'unseen'}]}, 'Q', '')
        self.assertFalse(cl.keep_new_tokens_hint(cold, 0))

    def test_completion_learns_tokens_rho_and_residuals(self):
        cl, clk = cluster(R=2)
        cl._chars = cl._toks = 0.0
        self.assertEqual(cl.tokens_per_char(), 0.3)       # prior only
        b = {'messages': msgs('x' * 400)}
        c = serve_call(cl, b, 'P', '', 0, 120, 0, 33, 'y')
        self.assertAlmostEqual(cl.tokens_per_char(), 120 / c.cum_chars[-1])
        self.assertEqual(cl.prog_last_out['P'], 33)
        self.assertEqual(cl.model.pools._pool(()).n, 1)
        clk.t += 30
        c2 = cl.new_call({'messages': msgs('x' * 400, 'y', 'z')}, 'P', '')
        self.assertEqual(cl.index.match(0, c2.hashes)[1], 120 + 33)   # exact prompt + reply tokens
        self.assertEqual(c2.match_tok[0], min(153, c2.L))  # a hit can never exceed the prompt
        cl.dispatch(c2, 0)
        cl.complete(c2, {'prompt_tokens': 160, 'completion_tokens': 5,
                         'prompt_tokens_details': {'cached_tokens': 0}}, 'w')
        self.assertEqual(cl.rho.per[0].n, 1)              # evicted after 30 s idle
        self.assertEqual(cl.hit_n, 2)
        self.assertGreater(cl.stats()['hit_mae_tokens'], 0)

    def test_abort_releases_inflight(self):
        cl, _ = cluster(R=2)
        c = cl.new_call({'messages': msgs('q')}, 'P', '')
        cl.dispatch(c, 1)
        self.assertEqual(cl.inflight_count(1), 1)
        cl.abort(c)
        self.assertEqual(cl.inflight_count(1), 0)
        self.assertEqual(cl.counters['cancelled'], 1)
        self.assertNotIn(('P', ''), cl.tips)                  # P0-2: aborted call creates no phantom tip
        self.assertEqual(cl.index.size(1), 0)                 # P0-2: aborted call creates no phantom cache entry

    def test_parse_metrics_vllm030_sample(self):
        text = ('# TYPE vllm:kv_cache_usage_perc gauge\n'
                'vllm:num_requests_running{engine="0",model_name="m"} 3.0\n'
                'vllm:num_requests_waiting{engine="0",model_name="m"} 1.0\n'
                'vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.42\n'
                'vllm:cache_config_info{block_size="16",kv_cache_size_tokens="209488",kv_offloading_size="50.0",'
                'num_gpu_blocks="13093"} 1.0\n')
        m = st.parse_metrics(text)
        self.assertEqual(m, {'kv_usage': 0.42, 'num_running': 3.0, 'num_waiting': 1.0, 'capacity_tokens': 209488,
                             'kv_offloading_size': '50.0'})
        m2 = st.parse_metrics('vllm:cache_config_info{block_size="16",num_gpu_blocks="100"} 1.0\n')
        self.assertEqual(m2['capacity_tokens'], 1600)

    def test_warm_at_risk_counts_idle_chains_on_replica(self):
        cl, clk = cluster(R=2)
        serve_call(cl, {'messages': msgs('a' * 40)}, 'P', '', 0, 1000, 0, 10, 'r')
        serve_call(cl, {'messages': msgs('b' * 40)}, 'Q', '', 1, 500, 0, 10, 'r')
        clk.t += 1
        self.assertAlmostEqual(cl.warm_at_risk(0, clk()), 1010)
        self.assertAlmostEqual(cl.warm_at_risk(1, clk()), 510)


# ------------------------------------------------------------------------------------------------------ policies ---
def route(p, c, cl):
    return asyncio.run(p.route(c, cl))


class TestPolicies(unittest.TestCase):
    def test_rr_jsq_sticky(self):
        cl, _ = cluster(R=3)
        rr = pol.make_policy('rr', 3)
        self.assertEqual([route(rr, cl.new_call({'messages': msgs('x')}, None), cl)[0] for _ in range(4)], [0, 1, 2, 0])
        jsq = pol.make_policy('jsq', 3)
        for i in range(6):
            c = cl.new_call({'messages': msgs(f'j{i}')}, f'J{i}')
            cl.dispatch(c, route(jsq, c, cl)[0])
        self.assertEqual([cl.inflight_count(r) for r in range(3)], [2, 2, 2])
        sticky = pol.make_policy('sticky', 3)
        rs = {route(sticky, cl.new_call({'messages': msgs(f'm{i}')}, 'PROG-7'), cl)[0] for i in range(5)}
        self.assertEqual(len(rs), 1)
        self.assertEqual(pol.stable_hash('PROG-7'), pol.stable_hash('PROG-7'))
        out = subprocess.run([sys.executable, '-c', f'import sys; sys.path.insert(0, {str(ROOT / "router")!r}); '
                              f'sys.path.insert(0, {str(ROOT / "workloads")!r}); import policies; '
                              f'print(policies.stable_hash("PROG-7"))'], capture_output=True, text=True, check=True)
        self.assertEqual(int(out.stdout), pol.stable_hash('PROG-7'))   # process-independent (no PYTHONHASHSEED)

    def test_cache_aware_pinned_defaults_and_modes(self):
        d = pol.SGLANG_CACHE_AWARE_DEFAULTS
        self.assertEqual((d['cache_threshold'], d['balance_abs_threshold'], d['balance_rel_threshold'],
                          d['eviction_interval_secs'], d['max_tree_size']), (0.3, 64, 1.5, 60, 2 ** 26))
        cl, _ = cluster(R=2)
        ca = pol.make_policy('cache_aware', 2)
        serve_call(cl, {'messages': msgs('long context ' * 50)}, 'P', '', 1, 200, 0, 5, 'ok')
        c = cl.new_call({'messages': msgs('long context ' * 50, 'ok', 'q')}, 'P', '')
        r, info = route(ca, c, cl)
        self.assertEqual((r, info['mode']), (1, 'cache'))
        cold = cl.new_call({'messages': [{'role': 'user', 'content': 'brand new'}]}, 'Z', '')
        r, info = route(ca, cold, cl)
        self.assertEqual((r, info['mode']), (0, 'tree'))  # replica 0 has the smaller tree
        for i in range(70):                              # imbalance: 70 vs 0 in flight
            x = cl.new_call({'messages': msgs(f'load{i}')}, f'L{i}')
            cl.dispatch(x, 1)
        r, info = route(ca, c, cl)
        self.assertEqual((r, info['mode']), (0, 'balance'))

    def test_autellix_mr_routing_and_global_attained(self):
        cl, _ = cluster(R=2)
        ax = pol.make_policy('autellix_mr', 2)
        short = cl.new_call({'messages': msgs('s')}, 'P', '')
        self.assertEqual(route(ax, short, cl)[1]['mode'], 'short')
        big = 'w' * (4 * 3000)                            # 3000 tokens at 0.25 tok/char
        c1 = cl.new_call({'messages': msgs(big)}, 'P', '')
        r1, info = route(ax, c1, cl)
        self.assertEqual(info['mode'], 'long_new')
        cl.dispatch(c1, r1)
        x = {'aiolos_prog_id': 'P'}
        self.assertTrue(ax.adjust_xargs(c1, r1, x))
        self.assertEqual(x['aiolos_attained'], 0.0)
        usage = {'prompt_tokens': 3000, 'completion_tokens': 100, 'prompt_tokens_details': {'cached_tokens': 0}}
        cl.complete(c1, usage, 'r')
        ax.on_complete(c1, usage, cl.clock())
        self.assertGreater(ax.service['P'], A * 3000)
        for _ in range(3):                                # load the program's engine; long calls still go there
            y = cl.new_call({'messages': msgs('other')}, 'Y')
            cl.dispatch(y, r1)
        c2 = cl.new_call({'messages': msgs(big, 'r', 'more')}, 'P', '')
        r2, info = route(ax, c2, cl)
        self.assertEqual((r2, info['mode']), (r1, 'long_table'))
        x2 = {}
        ax.adjust_xargs(c2, r2, x2)
        self.assertEqual(x2['aiolos_attained'], round(ax.service['P'], 4))

    def test_horizon_mr_stays_then_migrates_when_home_backlog_exceeds_recompute(self):
        cl, clk = cluster(R=2, discipline='fcfs')
        hp = pol.make_policy('horizon_mr', 2)
        ctx = 'c' * (4 * 6000)                            # 6000-token context -> 0.5 s recompute
        serve_call(cl, {'messages': msgs(ctx)}, 'P', '', 0, 6000, 0, 20, 'r1')
        nxt = {'messages': msgs(ctx, 'r1', 'next step')}
        self.assertEqual(route(hp, cl.new_call(nxt, 'P', ''), cl)[0], 0)       # idle cluster: stay home
        hog = cl.new_call({'messages': [{'role': 'user', 'content': 'h' * (4 * 36000)}]}, 'HOG', '')
        cl.dispatch(hog, 0)                               # 3 s of cold prefill queued on the home
        r, info = route(hp, cl.new_call(nxt, 'P', ''), cl)
        self.assertEqual(r, 1)
        self.assertEqual(len(info['dj']), 2)

    def test_horizon_mr_fork_colocates_then_spills_under_kv_pressure(self):
        cl, clk = cluster(R=2, discipline='srpt')
        for rep in cl.replicas:
            rep.capacity_tokens = 60000
        hp = pol.make_policy('horizon_mr', 2)
        repo = 'r' * (4 * 8000)                           # shared 8k-token repo context S
        serve_call(cl, {'messages': msgs(repo)}, 'P', '', 0, 8000, 0, 50, 'plan')
        placed = []
        dispatched = []
        for b in range(8):                                # K = 8 rollouts, each 6k new tokens
            c = cl.new_call({'messages': msgs(repo, 'plan', f'rollout {b} ' + 'x' * (4 * 6000))}, 'P', f'RO/b{b}')
            r, _ = route(hp, c, cl)
            cl.dispatch(c, r)
            placed.append(r)
            dispatched.append(c)
        for c in dispatched:
            cl.complete(c, {'prompt_tokens': 14000, 'completion_tokens': 20}, 'ok')
        self.assertEqual(placed[0], 0)                    # first sibling co-locates with the shared prefix
        self.assertIn(1, placed)                          # home congestion + KV pressure -> spill
        self.assertGreaterEqual(cl.counters['colocated_branches'], 1)
        self.assertGreaterEqual(cl.counters['spills'], 1)

    def test_horizon_mr_no_pingpong_under_symmetric_alternating_load(self):
        cl, clk = cluster(R=2, discipline='fcfs')
        hp = pol.make_policy('horizon_mr', 2)
        ctx = 'k' * (4 * 20000)
        serve_call(cl, {'messages': msgs(ctx)}, 'P', '', 0, 20000, 0, 10, 'a0')
        hist = [ctx, 'a0']
        for turn in range(12):
            other = cl.new_call({'messages': [{'role': 'user', 'content': f'n{turn}' * 2000}]}, f'N{turn}', '')
            cl.dispatch(other, turn % 2)                  # alternating moderate cold load
            body = {'messages': msgs(*hist, f'step {turn}')}
            c = cl.new_call(body, 'P', '')
            r, _ = route(hp, c, cl)
            cl.dispatch(c, r)
            pt = int(c.L)
            cl.complete(c, {'prompt_tokens': pt, 'completion_tokens': 10,
                            'prompt_tokens_details': {'cached_tokens': int(c.match_tok[r])}}, f'a{turn + 1}')
            cl.complete(other, {'prompt_tokens': 1000, 'completion_tokens': 5}, 'x')
            hist += [f'step {turn}', f'a{turn + 1}']
            clk.t += 2
        self.assertEqual(cl.counters['pingpong'], 0)
        self.assertEqual(cl.counters['migrations'], 0)

    def test_thunder_mr_pause_restore_elsewhere_and_admission_wait(self):
        async def run():
            cl, clk = cluster(R=2)
            for rep in cl.replicas:
                rep.capacity_tokens = 10000
            th = pol.make_policy('thunder_mr', 2, min_active=1)
            calls = {}
            for i, r_tok in enumerate((3000, 3000, 2500)):
                c = cl.new_call({'messages': [{'role': 'user', 'content': 'p' * (4 * r_tok)}]}, f'P{i}', '')
                r, _ = await th.route(c, cl)
                calls[f'P{i}'] = (c, r)
            self.assertEqual(sorted(r for _, r in calls.values()), [0, 0, 1])   # most-free placement
            hot = [p for p, (_, r) in calls.items() if r == 0]
            for p in hot:                                 # those programs go tool-waiting, then grow on replica 0
                c, _ = calls[p]
                th.on_complete(c, {'prompt_tokens': 4500, 'completion_tokens': 0}, clk())
            # both replicas hot: replica 0 (2 programs) pauses one; nowhere to restore it -> its next call waits
            cl.replicas[0].kv_usage = cl.replicas[1].kv_usage = 0.95
            th.tick(cl, clk() + 10)
            self.assertEqual(th.stats['pauses'], 1)
            paused = [p for p in hot if th.progs[p].st.paused]
            self.assertEqual(len(paused), 1)
            nxt = cl.new_call({'messages': [{'role': 'user', 'content': 'resume'}]}, paused[0], '')
            waiter = asyncio.ensure_future(th.route(nxt, cl))
            await asyncio.sleep(0.01)
            self.assertFalse(waiter.done())               # held at the generate<->tool boundary
            cl.replicas[1].kv_usage = 0.1                 # replica 1 frees up; replica 0 stays hot
            th.tick(cl, clk() + 20)
            r_resumed, _ = await asyncio.wait_for(waiter, 1.0)
            self.assertEqual(r_resumed, 1)                # locality-free restore onto the replica with room
            self.assertEqual(th.progs[paused[0]].r, 1)
            self.assertEqual(th.stats['restored_elsewhere'], 1)
            th.on_complete(nxt, {'prompt_tokens': 10, 'completion_tokens': 1}, clk() + 20)
            # admission waits when every replica is above its high watermark
            for rep in cl.replicas:
                rep.kv_usage = 0.99
            self.assertEqual(th.stats['expired'], 1)      # replica 0's idle program decayed below one token
            filler = cl.new_call({'messages': [{'role': 'user', 'content': 'fill'}]}, 'FILL', '')
            self.assertEqual((await th.route(filler, cl))[0], 0)   # anti-deadlock floor (min_active) admits
            late = cl.new_call({'messages': [{'role': 'user', 'content': 'late'}]}, 'LATE', '')
            t = asyncio.ensure_future(th.route(late, cl))
            await asyncio.sleep(0.01)
            self.assertFalse(t.done())
            t.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await t
            self.assertEqual(th.wait_admit, [])           # cancelled waiter cleaned up
            self.assertIn('high_wm', th.manifest())
        asyncio.run(run())

    def test_unknown_policy(self):
        with self.assertRaises(ValueError):
            pol.make_policy('nope', 2)


# ---------------------------------------------------------------------------------------------- HTTP (aiohttp) ---
class FakeVllm:
    """Minimal vLLM: per-replica content-addressed prefix cache at message granularity, 4 chars per token."""

    def __init__(self, idx, slow_s=0.0):
        self.idx, self.slow_s = idx, slow_s
        self.seen: dict = {}
        self.bodies: list = []
        self.headers: list = []
        self.cancelled = 0
        self.mode = 'ok'

    @staticmethod
    def tok(m):
        return math.ceil(pi.message_chars(m) / 4) + 4

    async def chat(self, request):
        raw = await request.read()
        self.bodies.append(raw)
        self.headers.append(dict(request.headers))
        if self.mode == '400':
            return web.Response(status=400, text='{"error": "This model\'s maximum context length is 1000 tokens. '
                                                 'However, your prompt contains 900 input tokens and requested 4096 '
                                                 'output tokens"}', content_type='application/json')
        body = json.loads(raw)
        if body.get('max_tokens', 0) > 1000:
            return web.Response(status=400, text='maximum context length is 1000 tokens. your prompt contains '
                                                 '900 input tokens', content_type='application/json')
        if self.slow_s:
            try:
                await asyncio.sleep(self.slow_s)
            except asyncio.CancelledError:
                self.cancelled += 1
                raise
        m = body['messages']
        hs, _ = pi.chain_hashes(m)
        toks = [self.tok(x) for x in m]
        cum = [sum(toks[:i + 1]) for i in range(len(toks))]
        cached = 0
        for i in range(len(hs) - 1, -1, -1):
            if hs[i] in self.seen:
                cached = cum[i]
                break
        reply = f'reply-{self.idx}-{len(self.bodies)}'
        for h, c in zip(hs, cum):
            self.seen[h] = c
        self.seen[pi.extend_hash(hs[-1], {'role': 'assistant', 'content': reply})] = cum[-1] + 3
        out = {'id': 'x', 'choices': [{'message': {'role': 'assistant', 'content': reply}}],
               'usage': {'prompt_tokens': cum[-1], 'completion_tokens': 3,
                         'prompt_tokens_details': {'cached_tokens': cached}}}
        return web.Response(body=json.dumps(out).encode(), content_type='application/json',
                            headers={'X-Backend': str(self.idx)})

    async def health(self, request):
        return web.Response(text='', status=200 if self.mode != 'down' else 500)

    async def metrics(self, request):
        return web.Response(text='vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.1\n'
                                 'vllm:cache_config_info{block_size="16",kv_cache_size_tokens="100000"} 1.0\n')

    async def models(self, request):
        return web.json_response({'data': [{'id': 'm'}]})

    def app(self):
        app = web.Application(client_max_size=64 * 1024 * 1024)
        app.router.add_post('/v1/chat/completions', self.chat)
        app.router.add_get('/health', self.health)
        app.router.add_get('/metrics', self.metrics)
        app.router.add_get('/v1/models', self.models)
        return app


async def start_app(app):
    import replica_router as rr_mod
    runner = rr_mod.make_runner(app)
    await runner.setup()
    site = web.TCPSite(runner, '127.0.0.1', 0)
    await site.start()
    port = runner.addresses[0][1]
    return runner, f'http://127.0.0.1:{port}'


class RouterHarness:
    def __init__(self, n=2, policy='horizon_mr', discipline='fcfs', slow_s=0.0, tmp=None):
        self.fakes = [FakeVllm(i, slow_s) for i in range(n)]
        self.policy, self.discipline, self.tmp = policy, discipline, tmp

    async def __aenter__(self):
        import replica_router as rr_mod
        self.runners, urls = [], []
        for f in self.fakes:
            r, u = await start_app(f.app())
            self.runners.append(r)
            urls.append(u)
        dec = str(Path(self.tmp) / 'dec.jsonl') if self.tmp else None
        stats = str(Path(self.tmp) / 'stats.json') if self.tmp else None
        self.router = rr_mod.Router(urls, self.policy, self.discipline, cm.Calib(a=A), dec, stats, poll_s=0.05)
        r, self.url = await start_app(self.router.app())
        self.runners.append(r)
        self.session = aiohttp.ClientSession()
        self.direct = urls
        await asyncio.sleep(0.15)                         # first /metrics poll
        return self

    async def __aexit__(self, *exc):
        await self.session.close()
        for r in reversed(self.runners):
            await r.cleanup()


@unittest.skipIf(aiohttp is None, 'aiohttp not installed')
class TestRouterHttp(unittest.TestCase):
    def test_passthrough_byte_identical_and_headers_stripped(self):
        async def run():
            async with RouterHarness(policy='sticky') as h:
                body = {'model': 'm', 'messages': msgs('hello'), 'max_tokens': 16, 'seed': 3}
                raw = json.dumps(body, separators=(',', ':')).encode()
                async with h.session.post(h.url + '/v1/chat/completions', data=raw,
                                          headers={'Content-Type': 'application/json', 'X-Aiolos-Program': 'P1',
                                                   'X-Aiolos-Branch': 'G/b0'}) as r:
                    via = (r.status, await r.read(), r.headers.get('X-Backend'), r.headers.get('Content-Type'))
                f = h.fakes[int(via[2])]
                self.assertEqual(f.bodies[-1], raw)       # request bytes unchanged
                self.assertNotIn('X-Aiolos-Program', f.headers[-1])
                self.assertNotIn('X-Aiolos-Branch', f.headers[-1])
                # same request directly against a fresh fake gives the same body bytes (modulo reply counter)
                self.assertEqual(via[0], 200)
                d = json.loads(via[1])
                self.assertTrue(d['choices'][0]['message']['content'].startswith(f'reply-{via[2]}-'))
                async with h.session.post(h.direct[int(via[2])] + '/v1/chat/completions', data=raw,
                                          headers={'Content-Type': 'application/json'}) as r:
                    direct_ct, direct_hdrs = r.headers.get('Content-Type'), set(r.headers)
                    await r.read()
                self.assertEqual(via[3], direct_ct)
                skip = {'Date', 'Server', 'Content-Length'}
                self.assertEqual(set(r.headers) - skip, direct_hdrs - skip)
                self.assertEqual(h.router.cl.counters['completed'], 1)
                self.assertEqual(int(via[2]), pol.stable_hash('P1') % 2)
        asyncio.run(run())

    def test_400_passthrough_and_client_clamp_through_router(self):
        import clients
        from dag_record import ProgramRecord

        async def run():
            async with RouterHarness(policy='jsq') as h:
                for f in h.fakes:
                    f.mode = '400'
                async with h.session.post(h.url + '/v1/chat/completions',
                                          json={'model': 'm', 'messages': msgs('x'), 'max_tokens': 5}) as r:
                    self.assertEqual(r.status, 400)
                    self.assertIn('maximum context length is 1000', await r.text())
                for f in h.fakes:
                    f.mode = 'ok'
                rec = ProgramRecord('prog-1', 'api_agent')
                llm = clients.LLMClient(h.url, 'm', h.session, router_headers=True)
                text, node = await llm.chat(rec, msgs('clamp me'), 4096, [])
                self.assertTrue(text.startswith('reply-'))
                self.assertEqual(node['clamped'], 1)      # 400 -> clamp -> retry, all through the router
                self.assertLessEqual(node['sent_max_tokens'], 1000)
                hdrs = [hh for f in h.fakes for hh in f.headers]
                self.assertFalse(any('X-Aiolos-Program' in hh for hh in hdrs))
        asyncio.run(run())

    def test_new_tokens_hint_dropped_off_chain_kept_on_chain(self):
        async def run():
            async with RouterHarness(policy='rr') as h:
                base = msgs('ctx ' * 100)
                async with h.session.post(h.url + '/v1/chat/completions', json={'model': 'm', 'messages': base},
                                          headers={'X-Aiolos-Program': 'P'}) as r:
                    d = await r.json()
                    first = int(r.headers['X-Backend'])
                nxt = base + [{'role': 'assistant', 'content': d['choices'][0]['message']['content']},
                              {'role': 'user', 'content': 'next'}]
                body = {'model': 'm', 'messages': nxt, 'vllm_xargs': {'aiolos_new_tokens': 7, 'aiolos_prog_id': 'P'}}
                async with h.session.post(h.url + '/v1/chat/completions', json=body,
                                          headers={'X-Aiolos-Program': 'P'}) as r:
                    second = int(r.headers['X-Backend'])
                self.assertNotEqual(first, second)        # rr moved it off the chain's replica
                sent = json.loads(h.fakes[second].bodies[-1])
                self.assertNotIn('aiolos_new_tokens', sent['vllm_xargs'])
                self.assertEqual(sent['vllm_xargs']['aiolos_prog_id'], 'P')
                self.assertEqual(h.router.cl.counters['new_tokens_dropped'], 1)
                h.router.policy._rot = second             # next rr pick = second, where the chain now lives
                body2 = {'model': 'm', 'messages': nxt[:-1] + [{'role': 'user', 'content': 'next'}],
                         'vllm_xargs': {'aiolos_new_tokens': 3}}
                async with h.session.post(h.url + '/v1/chat/completions', json=body2,
                                          headers={'X-Aiolos-Program': 'P'}) as r:
                    third = int(r.headers['X-Backend'])
                self.assertEqual(third, second)
                raw = h.fakes[third].bodies[-1]
                self.assertEqual(json.loads(raw)['vllm_xargs'], {'aiolos_new_tokens': 3})   # kept on-chain
        asyncio.run(run())

    def test_health_models_stats_and_metrics_404(self):
        async def run():
            with tempfile.TemporaryDirectory() as tmp:
                async with RouterHarness(tmp=tmp) as h:
                    async with h.session.get(h.url + '/health') as r:
                        self.assertEqual(r.status, 200)
                    async with h.session.get(h.url + '/metrics') as r:
                        self.assertEqual(r.status, 404)
                    async with h.session.get(h.url + '/v1/models') as r:
                        self.assertEqual((await r.json())['data'][0]['id'], 'm')
                    h.fakes[1].mode = 'down'
                    async with h.session.get(h.url + '/health') as r:
                        self.assertEqual(r.status, 503)
                    async with h.session.get(h.url + '/router/stats') as r:
                        s = await r.json()
                    self.assertEqual(s['R'], 2)
                    self.assertEqual(s['capacity_tokens'], [100000.0, 100000.0])   # learned from /metrics
                    self.assertEqual(s['policy']['policy'], 'horizon_mr')
                self.assertTrue((Path(tmp) / 'stats.json').exists())             # written at shutdown
        asyncio.run(run())

    def test_client_disconnect_cancels_upstream(self):
        async def run():
            async with RouterHarness(policy='jsq', slow_s=5.0) as h:
                t0 = time.monotonic()
                with self.assertRaises(asyncio.TimeoutError):
                    async with h.session.post(h.url + '/v1/chat/completions', json={'model': 'm', 'messages': msgs('s')},
                                              timeout=aiohttp.ClientTimeout(total=0.3)) as r:
                        await r.read()
                for _ in range(40):
                    if sum(f.cancelled for f in h.fakes):
                        break
                    await asyncio.sleep(0.05)
                self.assertEqual(sum(f.cancelled for f in h.fakes), 1)
                self.assertLess(time.monotonic() - t0, 3.0)
                self.assertEqual(h.router.cl.counters['cancelled'], 1)
                self.assertEqual(sum(h.router.cl.inflight_count(r) for r in range(2)), 0)
        asyncio.run(run())

    def test_end_to_end_multiturn_sticks_and_learns(self):
        import clients
        from dag_record import ProgramRecord

        async def run():
            with tempfile.TemporaryDirectory() as tmp:
                async with RouterHarness(n=3, policy='horizon_mr', discipline='srpt', tmp=tmp) as h:
                    llm = clients.LLMClient(h.url, 'm', h.session, router_headers=True)

                    async def program(pid):
                        rec = ProgramRecord(pid, 'api_agent')
                        m = msgs(f'task of {pid} ' + 'z' * 800)
                        for turn in range(6):
                            out, _ = await llm.chat(rec, m, 16, [])
                            m = m + [{'role': 'assistant', 'content': out}, {'role': 'user', 'content': f't{turn}'}]
                        return rec
                    recs = await asyncio.gather(*(program(f'P{i}') for i in range(6)))
                    cached = sum(n.get('cached_tokens', 0) for r in recs for n in r.nodes)
                    prompt = sum(n.get('prompt_tokens', 0) for r in recs for n in r.nodes)
                    self.assertGreater(cached / prompt, 0.6)       # returning turns stay on their replica
                    s = h.router.cl.stats()
                    self.assertEqual(s['completed'], 36)
                    self.assertGreater(s['stay'], 25)
                    self.assertLess(abs(s['tokens_per_char'] - 0.25), 0.05)
                lines = [json.loads(l) for l in open(Path(tmp) / 'dec.jsonl')]
                self.assertEqual(len(lines), 36)
                self.assertTrue(all(l['status'] == 200 and l['prog'].startswith('P') for l in lines))
                self.assertIn('dj', lines[-1]['info'])
        asyncio.run(run())


# ----------------------------------------------------------------------------------------------- harness edits ---
    def test_stale_keepalive_retry_recovers_before_502(self):
        async def run():
            async with RouterHarness(n=1, policy='rr') as h:
                orig_post = h.router.session.post
                calls = {'n': 0}

                def flaky_post(*args, **kwargs):
                    calls['n'] += 1
                    if calls['n'] == 1:
                        raise aiohttp.ClientOSError(None, 'Can not write request body')
                    return orig_post(*args, **kwargs)

                h.router.session.post = flaky_post
                body = {'model': 'm', 'messages': msgs('retry-me'), 'max_tokens': 16}
                async with h.session.post(h.url + '/v1/chat/completions', json=body) as r:
                    self.assertEqual(r.status, 200)
                self.assertEqual(calls['n'], 2)
                self.assertEqual(h.router.cl.counters.get('stale_conn_retries'), 1)
        asyncio.run(run())


class TestHarnessEdits(unittest.TestCase):
    def test_llmclient_headers_off_by_default_on_with_flag(self):
        import clients
        from dag_record import ProgramRecord
        seen = []

        class Resp:
            status = 200

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            def raise_for_status(self):
                pass

            async def json(self):
                return {'choices': [{'message': {'content': 'ok'}}], 'usage': {}}

        def post(url, json=None, **kw):
            seen.append(kw)
            return Resp()
        sess = SimpleNamespace(post=post)
        asyncio.run(clients.LLMClient('u', 'm', sess).chat(ProgramRecord('p', 'w'), msgs('a'), 8, []))
        self.assertEqual(seen[-1], {})                    # identical call shape to before the change
        asyncio.run(clients.LLMClient('u', 'm', sess, router_headers=True).chat(
            ProgramRecord('p2', 'w'), msgs('a'), 8, [], branch='b3', group='G'))
        self.assertEqual(seen[-1]['headers'], {'X-Aiolos-Program': 'p2', 'X-Aiolos-Branch': 'G/b3'})
        asyncio.run(clients.LLMClient('u', 'm', sess, router_headers=True).chat(
            ProgramRecord('p3', 'w'), msgs('a'), 8, []))
        self.assertEqual(seen[-1]['headers']['X-Aiolos-Branch'], '')

    def test_run_workload_flag(self):
        src = (ROOT / 'workloads' / 'run_workload.py').read_text(encoding='utf-8')
        self.assertIn("ap.add_argument('--router-headers', action='store_true'", src)
        self.assertIn('router_headers=a.router_headers', src)

    def test_autellix_takes_router_attained_as_floor(self):
        import baselines

        class T(baselines.AutellixMixin):
            pass

        def req(rid, x):
            return SimpleNamespace(request_id=rid, sampling_params=SimpleNamespace(extra_args=x))
        t = T()
        t._init_autellix()
        c = t._ax_call(req('a', {'aiolos_prog_id': 'P'}))            # absent: local table (unchanged)
        self.assertEqual((c['service'], c['q']), (0.0, 1))
        c = t._ax_call(req('b', {'aiolos_prog_id': 'Q', 'aiolos_attained': 5.0}))
        self.assertEqual(c['service'], 5.0)
        self.assertEqual(c['q'], baselines.autellix_queue(5.0, t._ax_k, t._ax_q0))
        t._ax_pt['R'] = {'service': 9.0, 'wait': 0.0}
        c = t._ax_call(req('c', {'aiolos_prog_id': 'R', 'aiolos_attained': 2.0}))
        self.assertEqual(c['service'], 9.0)              # a floor, never lowers the local value


class TestMrReport(unittest.TestCase):
    PROM = ('# HELP vllm:prompt_tokens_total p\n# TYPE vllm:prompt_tokens_total counter\n'
            'vllm:prompt_tokens_total{{engine="0",model_name="m"}} {pt}\n'
            'vllm:prompt_tokens_created{{engine="0",model_name="m"}} {cr}\n'
            '# TYPE vllm:prefix_cache_hits_total counter\nvllm:prefix_cache_hits_total{{engine="0"}} {hit}\n'
            '# TYPE vllm:prefix_cache_queries_total counter\nvllm:prefix_cache_queries_total{{engine="0"}} {pt}\n'
            '# TYPE vllm:generation_tokens_total counter\nvllm:generation_tokens_total{{engine="0"}} {gen}\n'
            '# TYPE vllm:kv_cache_usage_perc gauge\nvllm:kv_cache_usage_perc{{engine="0"}} {kv}\n'
            '# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running{{engine="0"}} {run}\n'
            '# TYPE vllm:cache_config_info gauge\nvllm:cache_config_info{{block_size="16"}} 1.0\n'
            '# TYPE vllm:time_to_first_token_seconds histogram\n'
            'vllm:time_to_first_token_seconds_bucket{{le="1.0"}} {run}\n'
            'vllm:time_to_first_token_seconds_count{{}} {run}\n')

    def test_merge_semantics(self):
        a = self.PROM.format(pt=100, cr=5, hit=40, gen=10, kv=0.2, run=3)
        b = self.PROM.format(pt=300, cr=9, hit=60, gen=30, kv=0.6, run=1)
        merged, _, _ = mr_report.parse_prom(mr_report.merge_prom([a, b]))
        d = {n + l: v for n, l, v in merged}
        self.assertEqual(d['vllm:prompt_tokens_total{engine="0",model_name="m"}'], 400)
        self.assertEqual(d['vllm:prompt_tokens_created{engine="0",model_name="m"}'], 9)
        self.assertAlmostEqual(d['vllm:kv_cache_usage_perc{engine="0"}'], 0.4)
        self.assertEqual(d['vllm:num_requests_running{engine="0"}'], 4)
        self.assertEqual(d['vllm:cache_config_info{block_size="16"}'], 1.0)
        self.assertEqual(d['vllm:time_to_first_token_seconds_bucket{le="1.0"}'], 4)
        self.assertIn('# TYPE vllm:prompt_tokens_total counter', mr_report.merge_prom([a, b]))

    def test_report_on_synthetic_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = Path(tmp)
            arm = 'horizon_mr+v8'
            for i, (pt, hit, gen) in enumerate(((1000, 600, 100), (3000, 600, 300))):
                (s / f'metrics-{arm}-r{i}-before.prom').write_text(self.PROM.format(pt=0, cr=1, hit=0, gen=0, kv=0, run=0))
                (s / f'metrics-{arm}-r{i}-after.prom').write_text(self.PROM.format(pt=pt, cr=1, hit=hit, gen=gen, kv=0, run=0))
            rows = [{'program_id': f'p{i}', 'workload': 'w', 'arrival_s': 0.0, 'end_s': 10.0 * (i + 1), 'status': 'ok',
                     'nodes': [{'kind': 'llm', 'prompt_tokens': 100, 'cached_tokens': 25}]} for i in range(4)]
            (s / f'{arm}.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
            base = [dict(r, end_s=r['end_s'] * 2) for r in rows]
            (s / 'cache_aware+v8.jsonl').write_text('\n'.join(json.dumps(r) for r in base) + '\n')
            (s / f'router-stats-{arm}.json').write_text(json.dumps({'calls': 10, 'migrations': 2, 'pingpong': 1,
                                                                    'spills': 1, 'policy': {'policy': 'horizon_mr'}}))
            (s / f'router-{arm}.jsonl').write_text(json.dumps({'r': 0, 'status': 200, 'prompt_tokens': 100,
                                                               'hhat': [80, 0], 'cached': 60, 'kind': 'stay'}) + '\n')
            rep = mr_report.report(s, arm, 'cache_aware+v8')
            self.assertEqual(rep['cluster']['computed'], 2800)
            self.assertAlmostEqual(rep['cluster']['hit_ratio'], 0.3)
            self.assertEqual(rep['load_balance']['computed_share'], [0.1429, 0.8571])
            self.assertAlmostEqual(rep['load_balance']['computed_max_over_mean'], 2400 / 1400, places=3)
            self.assertEqual(rep['jct']['mean'], 25.0)
            self.assertEqual(rep['client_tokens']['computed_tokens'], 300)
            self.assertEqual(rep['router']['migration_rate'], 0.2)
            self.assertEqual(rep['router']['hit_mae_tokens_from_log'], 20.0)
            self.assertEqual(rep['vs_baseline']['mean_jct_change_pct'], -50.0)


class TestScripts(unittest.TestCase):
    def test_bash_syntax(self):
        for name in ('ab_multi_a800.sh', 'calibrate_a800.sh'):
            r = subprocess.run(['bash', '-n', str(ROOT / 'cluster' / name)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)

    def test_calibrate_has_llama8b(self):
        src = (ROOT / 'cluster' / 'calibrate_a800.sh').read_text()
        self.assertRegex(src, r'llama8b\)\s*\n\s*MPATH=\$LHY/models/llama-3.1-8b-instruct; MNAME=llama-3.1-8b-instruct')
        self.assertIn('TP=1; MLEN=131072; GPUS=${GPUS:-0}', src)

    def test_multi_runner_engine_table_matches_single_replica_runner(self):
        """Every engine arm of ab_gate_v9_a800.sh (except single-backend client admission arms) exists in the
        multi-replica runner with the same scheduler class and client flags."""
        def table(path):
            src = path.read_text()
            arms = {}
            for m in re.finditer(r'^\s{4}([a-z0-9_|*]+)\)\s*(.*?);;', src, re.M | re.S):
                arms[m.group(1)] = m.group(2)
            return arms
        single = table(ROOT / 'cluster' / 'ab_gate_v9_a800.sh')
        multi = table(ROOT / 'cluster' / 'ab_multi_a800.sh')
        skip = {'mars', 'concur', 'thunderagent', 'v8_nmin*', 'v8_alpha*', 'v8_win*', 'v8_refit*', '*'}
        for arm, spec in single.items():
            if arm in skip or arm.startswith(('llama70b', 'glm45air', 'qwen30b')):
                continue
            self.assertIn(arm, multi, arm)
            for token in re.findall(r'--[a-z-]+|baselines\.\w+|mars\.\w+|prio_gate|V8RULE=\w+|V8EST=\w+|GOFF=1|ALLW=1',
                                    spec):
                norm = 'prio_gate' if token == 'prio_gate' else token
                self.assertTrue(norm in multi[arm] or (norm in ('prio_gate', '--scheduler-cls') and 'PGS' in multi[arm]),
                                f'{arm}: {token}')

    def test_multi_runner_safety_is_pool_scoped(self):
        src = (ROOT / 'cluster' / 'ab_multi_a800.sh').read_text()
        self.assertIn('-i "${1:-$GPUS}"', src)            # only this pool's GPUs are inspected
        self.assertIn('for i in "${!ENGINE_PIDS[@]}"', src)  # descendant of ANY of our R engines
        self.assertIn('--router-headers', src)
        self.assertIn('HORIZON_EXTRA_ENV', src)
        self.assertNotRegex(src, r'pkill|killall')         # never pattern-kills (could hit the sibling pool)


if __name__ == '__main__':
    unittest.main()
