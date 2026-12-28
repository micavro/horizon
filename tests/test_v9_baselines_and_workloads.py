# -*- coding: utf-8 -*-
"""Unit tests for v9 baselines (Req-SJF, CONCUR, ThunderAgent) and workloads (SWE-bench Verified, All-6 Uniform Mix)."""
from __future__ import annotations

import asyncio
import json
import random
import sys
from pathlib import Path

ROOT = Path(r"D:\cs研究\experiments\branching_workloads_20261210")
sys.path.insert(0, str(ROOT / "workloads"))
sys.path.insert(0, str(ROOT / "engine_hook"))
sys.path.insert(0, str(ROOT / "search"))

import concur_admission
import thunder_admission
import v8_core
import prio_gate
import suite_agents
from dag_record import ProgramRecord


def test_req_sjf_orders_by_single_request_without_grouping_or_gating():
    # Program P1 has two branches: 100 tok and 5000 tok; Program P2 has one 500 tok call.
    # Under Prog-SJF (with prog_id), P1 total=5100 > P2=500 -> [P2, P1a, P1b].
    # Under Req-SJF (prog=None), individual requests sort ascending -> [P1a(100), P2(500), P1b(5000)].
    views_prog = [
        v8_core.V8View("r1", "P1", 100, 0, []),
        v8_core.V8View("r2", "P2", 500, 0, []),
        v8_core.V8View("r3", "P1", 5000, 0, []),
    ]
    views_req = [
        v8_core.V8View("r1", None, 100, 0, []),
        v8_core.V8View("r2", None, 500, 0, []),
        v8_core.V8View("r3", None, 5000, 0, []),
    ]
    idx_prog = v8_core.phase_index(views_prog, 1e-4)
    idx_req = v8_core.phase_index(views_req, 1e-4)

    class R:
        def __init__(self, rid, prog):
            self.request_id = rid
            self.prog = prog

    reqs_p = [R("r1", "P1"), R("r2", "P2"), R("r3", "P1")]
    ord_p = prio_gate.order_waiting(reqs_p, lambda r: idx_prog[r.prog], lambda r: r.prog)
    assert [r.request_id for r in ord_p] == ["r2", "r1", "r3"]

    reqs_r = [R("r1", None), R("r2", None), R("r3", None)]
    ord_r = prio_gate.order_waiting(reqs_r, lambda r: idx_req["r:" + r.request_id], lambda r: "r:" + r.request_id)
    assert [r.request_id for r in ord_r] == ["r1", "r2", "r3"]


def test_concur_aimd_and_boundary_pause_resume():
    async def run():
        ctl = concur_admission.ConcurController(None, "http://dummy", w_init=6, w_min=2, w_max=10, alpha=2, beta=0.5)
        for i in range(6):
            await ctl.acquire(f"p{i}", 500)
        assert len(ctl.active) == 6
        # Trigger multiplicative decrease: U > 0.5 and H < 0.2 -> W = floor(6 * 0.5) = 3
        ctl.usage = 0.72
        ctl.hit_rate = 0.10
        ctl._tick()
        assert ctl.W == 3
        assert ctl.paused == {"p3", "p4", "p5"}

        # p5 should pause at before_call boundary until resumed
        resumed = False
        async def waiter():
            nonlocal resumed
            await ctl.before_call("p5", 1000)
            resumed = True

        t = asyncio.create_task(waiter())
        await asyncio.sleep(0.01)
        assert not resumed

        # Release p0 -> oldest paused (p3) wakes; increase W back -> p4, p5 wake
        ctl.usage = 0.10
        ctl.hit_rate = 0.90
        ctl._tick()   # W = 5
        ctl._tick()   # W = 7
        await asyncio.wait_for(t, timeout=1.0)
        assert resumed
        for i in range(6):
            ctl.release(f"p{i}")
        assert len(ctl.active) == 0

    asyncio.run(run())


def test_thunderagent_high_wm_shortest_context_and_restore():
    async def run():
        ctl = thunder_admission.ThunderAgentController(
            None, "http://dummy", check_interval_s=0.0, high_wm=0.80, low_wm=0.50, min_active=1
        )
        await ctl.acquire("short_act", 1000)
        await ctl.acquire("long_act", 4000)
        await ctl.acquire("long_reason", 4000)
        # Capacity arrives in the next metrics poll. At t=100 the effective load is 500 + 4000 + 4000.
        ctl.kv_cap_tokens = 10000
        await ctl.before_call("long_reason", 4000)
        ctl.progs["short_act"].acting_since = 99.0
        ctl.progs["long_act"].acting_since = 100.0
        assert ctl._active_context_tokens(100.0) == 8500
        ctl.kv_usage = 0.90
        ctl._tick(now=100.0)
        # Stop exactly at high_wm, even though the remaining load exceeds low_wm.
        assert ctl.progs["short_act"].paused is True
        assert ctl.progs["long_act"].paused is False
        assert ctl.progs["long_reason"].paused is False
        assert ctl._active_context_tokens(100.0) == 8000
        assert ctl.stats["pauses"] == 1

        # Compaction frees enough capacity to resume short_act below low_wm.
        ctl.after_call("long_reason", 500)
        ctl.kv_usage = 0.20
        ctl._tick(now=100.0)
        assert ctl.progs["short_act"].paused is False
        assert ctl.stats["restores"] == 1

    asyncio.run(run())


def test_swebench_verified_prompts_and_agent_execution():
    p = ROOT / "workloads" / "swebench_verified_prompts.jsonl"
    assert p.exists()
    lines = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 500
    assert all(k in lines[0] for k in ("qid", "repo", "question"))

    class FakeLLM:
        async def chat(self, rec, messages, max_tokens, parents, prefix_of=None, branch=None, group=None, json_mode=False):
            n = rec.add_node(node_id=rec.new_id("L"), kind="llm", parents=parents, prefix_of=prefix_of,
                             branch=branch, group=group, max_tokens=max_tokens, structured=json_mode,
                             start_s=rec.now(), end_s=rec.now(), prompt_tokens=100, output_tokens=20)
            return ('{"cmd": "grep", "arg": "def"}' if json_mode else "ok"), n

    class FakeRepo:
        name = "demo_repo"

    class FakeSandbox:
        root = Path(".")
        def repo(self, r): return FakeRepo()
        def repo_context(self, repo, n): return "def foo(): pass"
        def locked_action(self, r, repo, pt): return {"cmd": "grep", "arg": "foo"}
        async def execute(self, act, repo, ow): return "match: foo"

    async def run():
        rec = ProgramRecord(program_id="swebench_verified-0-test", workload="swebench_verified")
        cfg = {'turns': (2, 2), 'k_choices': [1], 'k_weights': [1.0], 'repo_words': (50, 50),
               'obs_words': 50, 'action_tokens': 32, 'patch_tokens': 64, 'ctx_budget': 30000,
               'p_test': 0.2, 'p_heavy': 0.5, 'locked': True}
        rec.cfg = cfg
        orig_bl = suite_agents.bimodal_latency
        suite_agents.bimodal_latency = lambda *a, **kw: 0.001
        try:
            await suite_agents.swebench_verified(lines[0], FakeLLM(), FakeSandbox(), rec, random.Random(7), cfg)
        finally:
            suite_agents.bimodal_latency = orig_bl
        assert len(rec.nodes) >= 6

    asyncio.run(run())


def test_all6_uniform_stratification():
    all6 = ['api_agent', 'swe_loop', 'deep_research', 'dr_multiwave', 'tree_search', 'pipeline']
    for n in (60, 72, 90):
        kinds = (all6 * (n // len(all6))) + all6[:n % len(all6)]
        random.Random(61).shuffle(kinds)
        assert len(kinds) == n
        for k in all6:
            assert kinds.count(k) == n // 6
