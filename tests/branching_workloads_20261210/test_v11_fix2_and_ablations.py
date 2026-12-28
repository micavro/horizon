"""Unit tests for Fix 2 (critical-path max aggregation) and clean orthogonal 3-component ablations."""
from __future__ import annotations

import collections
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

HOOK = Path(__file__).resolve().parents[2] / 'experiments' / 'branching_workloads_20261210' / 'engine_hook'
if str(HOOK) not in sys.path:
    sys.path.insert(0, str(HOOK))

import prio_gate  # noqa: E402
import v8_core  # noqa: E402


class FakeSP:
    def __init__(self, extra_args=None):
        self.extra_args = extra_args or {}


class FakeReq:
    def __init__(self, rid, prompt_tokens=1000, computed=0, out_tokens=0, xargs=None):
        self.request_id = rid
        self.num_prompt_tokens = prompt_tokens
        self.num_tokens = prompt_tokens + out_tokens
        self.num_computed_tokens = computed
        self.num_output_tokens = out_tokens
        self.num_preemptions = 0
        self.sampling_params = FakeSP(xargs)
        self.status = type('S', (), {'name': 'WAITING'})()


class DummyBase:
    def __init__(self):
        self.running = []
        self.waiting = collections.deque()
        self.skipped_waiting = collections.deque()
        self.max_num_scheduled_tokens = 8192
        self.max_num_running_reqs = 64
        self.block_size = 16

    def schedule(self, throttle_prefills=False):
        return type('O', (), {'num_scheduled_tokens': {}})()

    def _free_request(self, request, *a, **kw):
        return None


class DummySched(prio_gate.PrioGateMixin, DummyBase):
    def __init__(self):
        super().__init__()
        self._init_gate()


class TestFix2AndCleanAblations(unittest.TestCase):
    def test_fix2_single_call_identical_to_sum(self):
        pools = v8_core.ResidualPools(default=100.0)
        views = [
            v8_core.V8View('r1', 'p1', 2000, 0, [(0, 11)]),
            v8_core.V8View('r2', 'p2', 0, 40, [(0, 10)]),
        ]
        self.assertEqual(v8_core.phase_index(views, 1e-4, agg='sum'), v8_core.phase_index(views, 1e-4, agg='max'))
        self.assertEqual(
            v8_core.phase_remaining(views, pools, 1e-4, 0.02, agg='sum'),
            v8_core.phase_remaining(views, pools, 1e-4, 0.02, agg='max'),
        )

    def test_fix2_fork_uses_critical_path_max_not_k_sum(self):
        pools = v8_core.ResidualPools(default=100.0)
        # 4 parallel branches of program p_fork (each 2000 prefill, age 0) vs 1 serial call of p_ser (4000 prefill)
        views = [
            v8_core.V8View(f'f{i}', 'p_fork', 2000, 0, [(0, 11)]) for i in range(4)
        ] + [
            v8_core.V8View('s0', 'p_ser', 4000, 0, [(0, 12)]),
        ]
        idx_sum = v8_core.phase_index(views, 1e-4, agg='sum')
        idx_max = v8_core.phase_index(views, 1e-4, agg='max')
        self.assertGreater(idx_sum['p_fork'], idx_sum['p_ser'])    # legacy penalized 4-branch fork 4x
        self.assertLess(idx_max['p_fork'], idx_max['p_ser'])       # Fix 2 ranks by critical path

        pr_sum = v8_core.phase_remaining(views, pools, 1e-4, 0.02, agg='sum')
        pr_max = v8_core.phase_remaining(views, pools, 1e-4, 0.02, agg='max')
        self.assertGreater(pr_sum['p_fork'], pr_sum['p_ser'])
        self.assertLess(pr_max['p_fork'], pr_max['p_ser'])

    def test_mean_estimator_ignores_age_and_censoring(self):
        r = v8_core.Residual(estimator='mean')
        for y in (20, 40, 60, 80, 100):
            r.add(y)
        r.set_censored([500, 1000])
        r.fit()
        self.assertEqual(r.mean_residual(0), 60.0)
        self.assertEqual(r.mean_residual(50), 60.0)
        self.assertEqual(r.mean_residual(500), 60.0)   # never collapses to 1 like point estimator!

        p_flat = v8_core.ResidualPools(n_min=3, estimator='mean', flat=True)
        for y in (10, 20, 30):
            p_flat.observe([(1, 5), (1,)], y)
        for y in (100, 200, 300):
            p_flat.observe([(0, 10), (0,)], y)
        p_flat.fit()
        self.assertAlmostEqual(p_flat.mean_residual([(1, 5), (1,)], 1000), 110.0)

    def test_wo2_units_request_preserves_comp1_last_out_keys(self):
        env = {'AIOLOS_V8': '1', 'AIOLOS_ORDER_WAITING': '1', 'AIOLOS_ALL_WAITING': '1',
               'AIOLOS_V8_AGG': 'max', 'AIOLOS_V8_UNITS': 'request'}
        with mock.patch.dict(os.environ, env, clear=False):
            sc = DummySched()
            r1 = FakeReq('req1', prompt_tokens=1000, out_tokens=64,
                         xargs={'aiolos_prog_id': 'progA', 'aiolos_new_tokens': 512, 'aiolos_structured': True})
            v1 = sc._v8_view(r1, waiting=True)
            self.assertIsNone(v1.prog)                         # Component 2 ablated: request unit only
            self.assertEqual(v8_core.unit(v1), 'r:req1')
            sc._v8_observe(r1)                                 # records last_out=64 for progA!
            self.assertEqual(sc._v8_last_out.get('progA'), 64)
            r2 = FakeReq('req2', prompt_tokens=1500, out_tokens=0,
                         xargs={'aiolos_prog_id': 'progA', 'aiolos_new_tokens': 512, 'aiolos_structured': True})
            v2 = sc._v8_view(r2, waiting=True)
            self.assertIsNone(v2.prog)                         # still request unit
            # Component 1 Level-1 key (structured, log2(new), log2(last_out=64)=6) MUST be preserved!
            self.assertEqual(v2.keys[0], (1, 9, 6))


class TestFix3ColdStartGuard(unittest.TestCase):
    def setUp(self):
        env = {'AIOLOS_V8': '1', 'AIOLOS_V8_COLD': '1', 'AIOLOS_V8_AGG': 'max'}
        with mock.patch.dict(os.environ, env, clear=True):
            self.sc = DummySched()
        self.assertTrue(self.sc._cold_guard)
        self.sc._step_base = self.sc._step_s = 0.01
        self.sc._s_per_tok = 0.001
        self.sc._step_per_kv = 1e-8
        self.sc.block_size = 16
        self.sc.kv_cache_manager = type('M', (), {'block_pool': type('B', (), {'num_gpu_blocks': 1024})()})()
        self.d = v8_core.V8View('d', 'p', 0, 1, kv_need=2048)
        self.v = v8_core.V8View('v', 'a', 1024, 0, started=False, kv_need=1024)
        self.w = v8_core.V8View('w', 'b', 1024, 0, started=False, kv_need=1024)
        self.sc.waiting = collections.deque([FakeReq('v'), FakeReq('w')])
        self.sc._unit_paused = {'a': 2.0, 'b': 2.0}

    def _gate(self):
        return self.sc._v8_horizon(0, [self.d], [self.w, self.v], [self.d], [self.w, self.v], 0)[0]

    def test_fix3_postsort_and_one_release(self):
        self.assertEqual(self._gate(), {'w'})
        self.assertEqual(self.sc._stats.get('v8_cold_released'), 1)

    def test_fix3_zero_credit_stays_gated(self):
        self.sc._unit_paused.clear()
        self.assertEqual(self._gate(), {'w', 'v'})

    def test_fix3_small_decoder_protected(self):
        self.d.kv_need = 1023
        self.assertEqual(self._gate(), {'w', 'v'})

    def test_fix3_warm_prog_not_cold(self):
        self.sc._cold_warm['a'] = 4096
        self.assertEqual(self._gate(), {'v'})

    def test_fix3_growth_reservation_blocks_oversubscription(self):
        self.sc._cold_warm['other'] = 8192
        self.assertEqual(self._gate(), {'w', 'v'})

    def test_fix3_bandwidth_crossover_blocks_high_kv_slope(self):
        self.sc._step_per_kv = 1e-6
        self.assertEqual(self._gate(), {'w', 'v'})

    def test_fix3_opt_in_off_by_default(self):
        with mock.patch.dict(os.environ, {'AIOLOS_V8': '1', 'AIOLOS_V8_AGG': 'max'}, clear=True):
            sc = DummySched()
        self.assertFalse(sc._cold_guard)

    def test_fix3_finish_notice_clears_warm(self):
        req = FakeReq('q', prompt_tokens=256, computed=288, out_tokens=32, xargs={'aiolos_prog_id': 'unit'})
        self.assertEqual(self.sc._v8_view(req, False).kv_need, 288)
        self.sc._v8_observe(req)
        self.assertEqual(self.sc._cold_warm, {'unit': 288})
        req2 = FakeReq('r', prompt_tokens=256, xargs={'aiolos_prog_id': 'new', 'aiolos_finished_progs': ['unit']})
        self.sc._v8_keys_of(req2)
        self.assertFalse(self.sc._cold_warm)


if __name__ == '__main__':
    unittest.main()
