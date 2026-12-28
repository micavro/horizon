# -*- coding: utf-8 -*-
"""Focused unit tests for Module 4 estimator ablations and hyperparameter knobs in v8_core / prio_gate."""
from __future__ import annotations

import collections
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HOOK_DIR = Path(__file__).resolve().parents[2] / "experiments" / "branching_workloads_20261210" / "engine_hook"
sys.path.insert(0, str(HOOK_DIR))

import prio_gate  # noqa: E402
import v8_core  # noqa: E402


def test_pareto_alpha_closed_form_tail():
    for alpha in (1.5, 2.0, 3.0):
        r = v8_core.Residual(window=64, tail_alpha=alpha, estimator="km")
        for y in (20, 40, 60, 80, 100):
            r.add(y)
        r.fit()
        # For any a >= t_L = 100, Pareto(alpha) conditional mean residual is exact a / (alpha - 1)
        for a in (100.0, 250.0, 800.0):
            assert math.isclose(r.mean_residual(a), a / (alpha - 1.0), rel_tol=1e-9)


def test_pareto_alpha_invalid_raises():
    with pytest.raises(ValueError):
        v8_core.Residual(tail_alpha=1.0)
    with pytest.raises(ValueError):
        v8_core.Residual(estimator="bogus")


def test_point_estimator_clamps_on_overrun():
    p = v8_core.ResidualPools(n_min=3, estimator="point")
    keys = [(1, 7, 5), (1, 7), (1,)]
    for y in (40, 50, 60, 70, 80):
        p.observe(keys, y)
    p.fit()
    # Median is 60
    assert math.isclose(p.mean_residual(keys, 20), 40.0, rel_tol=1e-9)
    # Overrun past median clamps to 1.0 (illustrating Bug 1 vs KM)
    assert math.isclose(p.mean_residual(keys, 150), 1.0, rel_tol=1e-9)
    assert math.isclose(p.mean_residual(keys, 800), 1.0, rel_tol=1e-9)


def test_nocensor_ignores_inflight_survivors():
    km = v8_core.Residual(estimator="km")
    nc = v8_core.Residual(estimator="nocensor")
    for y in (20, 30, 40, 50, 60):
        km.add(y)
        nc.add(y)
    # 10 long in-flight requests already at age 300
    inflight = [300] * 10
    km.set_censored(inflight)
    nc.set_censored(inflight)
    km.fit()
    nc.fit()
    # KM sees heavy right-censored survivors -> much higher remaining expectation at age 30
    assert km.at_risk(100) == 10
    assert nc.at_risk(100) == 0
    assert km.mean_residual(30) > nc.mean_residual(30) * 2.0


def test_flatkm_collapses_buckets():
    hier = v8_core.ResidualPools(n_min=3, estimator="km", flat=False)
    flat = v8_core.ResidualPools(n_min=3, estimator="km", flat=True)
    short_k = v8_core.out_keys(True, 100, 30)
    long_k = v8_core.out_keys(False, 8000, 600)
    for _ in range(10):
        hier.observe(short_k, 30)
        flat.observe(short_k, 30)
        hier.observe(long_k, 800)
        flat.observe(long_k, 800)
    hier.fit()
    flat.fit()
    # Hierarchical cleanly separates short JSON from long prose; flat collapses them to one identical curve
    assert hier.mean_residual(short_k, 10) < 40
    assert hier.mean_residual(long_k, 10) > 600
    assert math.isclose(flat.mean_residual(short_k, 10), flat.mean_residual(long_k, 10), rel_tol=1e-9)


def test_priogate_env_switches(monkeypatch):
    class DummyBase:
        def __init__(self):
            self.running = []
            self.waiting = collections.deque()
            self.max_num_running_reqs = 64
            self.max_num_scheduled_tokens = 8192
            self.kv_cache_manager = SimpleNamespace(usage=0.2)

        def schedule(self, throttle_prefills=False):
            return SimpleNamespace(num_scheduled_tokens={})

        def _free_request(self, req, *a, **kw):
            pass

    class DummySched(prio_gate.PrioGateMixin, DummyBase):
        def __init__(self):
            super().__init__()
            self._init_gate()

    for mode, want_est, want_flat in [
        ("km", "km", False),
        ("point", "point", False),
        ("nocensor", "nocensor", False),
        ("flatkm", "km", True),
    ]:
        monkeypatch.setenv("AIOLOS_V8", "1")
        monkeypatch.setenv("AIOLOS_V8_ESTIMATOR", mode)
        monkeypatch.setenv("AIOLOS_V8_N_MIN", "10")
        monkeypatch.setenv("AIOLOS_V8_ALPHA", "3.0")
        monkeypatch.setenv("AIOLOS_V8_WINDOW", "1024")
        monkeypatch.setenv("AIOLOS_V8_REFIT_S", "2.5")
        s = DummySched()
        assert s._v8_pools.estimator == want_est
        assert s._v8_pools.flat is want_flat
        assert s._v8_pools.n_min == 10
        assert math.isclose(s._v8_pools.tail_alpha, 3.0)
        assert s._v8_pools.window == 1024
        assert math.isclose(s._v8_refit_s, 2.5)
        s.schedule()
        assert len(s._v8_cpu_us) == 1
