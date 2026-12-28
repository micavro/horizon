"""Regression tests for the v9 workload client, admission policies and scheduling hooks."""

import asyncio
from collections import defaultdict, deque
import json
import math
import os
from pathlib import Path
import random
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1] / 'experiments' / 'branching_workloads_20261210'
for sub in ('workloads', 'engine_hook', 'search'):
    sys.path.insert(0, str(ROOT / sub))

import agents
import clients
from dag_record import ProgramRecord
import mars
import mars_admission
import prio_gate
import run_workload as rw
import suite_agents as suite
import thunder_admission as thunder
import v8_core

SWE = ('swe_loop', 'swebench_verified')
QUESTION = {'qid': 'abc', 'question': 'Why does foo fail?', 'repo': 'project'}
SCRIPTS = ('ab_gate_v9.sh', 'ab_gate_v9_backoff.sh', 'ab_gate_v9_norevive.sh', 'ab_gate_v9_a800.sh')


def record(kind, cfg):
    rec = ProgramRecord(f'{kind}-0-abc', kind)
    rec.cfg, rec.question = cfg, QUESTION['question']
    return rec


class Chat:
    def __init__(self, text='ok', prompt_tokens=0, output_tokens=1):
        self.text, self.prompt_tokens, self.output_tokens = text, prompt_tokens, output_tokens
        self.prompts = []

    async def chat(self, rec, messages, max_tokens, parents, **kw):
        self.prompts.append(messages)
        node = rec.add_node(node_id=rec.new_id('L'), kind='llm', parents=parents,
                            join='and' if len(parents) > 1 else None, start_s=rec.now(), end_s=rec.now(),
                            max_tokens=max_tokens, prompt_tokens=self.prompt_tokens, output_tokens=self.output_tokens, **kw)
        return self.text, node


class Repo:
    def __init__(self, obs='ok'):
        self.obs = obs
        self.sizes = []

    def repo(self, rng):
        return Path(rng.choice(['first', 'second']))

    def identifiers(self, repo):
        return ['foo', 'bar', 'baz']

    def repo_context(self, repo, size):
        self.sizes.append(size)
        return 'def f(): pass\n' * (size // 3)

    def locked_action(self, rng, repo, p_test):
        return {'cmd': 'ls'}

    async def execute(self, action, repo, words):
        return self.obs


class Search:
    def __init__(self):
        self.reads = defaultdict(list)

    async def search(self, rec, query, parents, **kw):
        results = [{'doc_id': 'd1'}, {'doc_id': 'd2'}]
        return results, 'hits', {'node_id': rec.new_id('S')}

    async def fetch(self, rec, ids, parents, n, branch=None, group=None):
        self.reads[group, branch].append((n, ids))
        return 'x ' * n, {'node_id': rec.new_id('F')}


@pytest.fixture
def fast_tools(monkeypatch):
    monkeypatch.setattr(suite, 'bimodal_latency', lambda *args: 0.0)


def swe_cfg(kind, **changes):
    return {**rw.CONFIGS[kind], 'turns': (1, 1), 'k_choices': [1], 'k_weights': [1],
            'locked': True, 'repo_words': (30, 30), **changes}


def compactions(kind, cfg, llm, tools):
    rec = record(kind, cfg)
    asyncio.run(getattr(suite, kind)(QUESTION, llm, tools, rec, random.Random(1), cfg))
    return [e['detail']['turn'] for e in rec.events if e['type'] == 'compaction']


@pytest.mark.parametrize('options,timeout,model_len', [
    ([], 3600, 0),
    (['--req-timeout', '12.5', '--model-max-len', '65536'], 12.5, 65536),
])
def test_client_session_and_swe_window(monkeypatch, options, timeout, model_len):
    import aiohttp
    import clients

    captured = []
    session = aiohttp.ClientSession

    def capture_session(**kwargs):
        captured.append(kwargs['timeout'].total)
        return session(**kwargs)

    monkeypatch.setattr(aiohttp, 'ClientSession', capture_session)
    monkeypatch.setattr(rw.LatencyModel, 'load', lambda *args, **kwargs: None)
    monkeypatch.setattr(rw, 'CONFIGS', rw.CONFIGS.copy())
    monkeypatch.setattr(clients, 'NATIVE_PRIORITY_SCALE', 1.0)
    monkeypatch.setattr(rw, 'open', lambda *a, **kw: [json.dumps(QUESTION)], raising=False)
    monkeypatch.setattr(rw, 'JsonlWriter', lambda _: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(sys, 'argv', ['run_workload.py', '--workload', 'deep_research', '--n-programs', '0',
                                     '--questions', 'unused', '--latency', 'unused', '--base-url', 'http://x',
                                     '--search-url', 'http://y', '--model', 'dummy', '--out', 'unused',
                                     *options])
    rw.main()
    assert captured == [timeout]
    assert all(rw.CONFIGS[k]['model_max_len'] == model_len for k in SWE)
    assert 'model_max_len' not in rw.CONFIGS['longctx']


@pytest.mark.parametrize('text,expected', [('', 0), ('a b c d', 5), ('{"abc":1234567890}', 6), ('X' * 9000, 3000)])
def test_est_tokens_dense_text(text, expected):
    assert suite.est_tokens(text) == expected


@pytest.mark.parametrize('kind', SWE)
@pytest.mark.parametrize('model_len,budget,limit', [(40960, 60000, 30720), (65536, 30000, 55296),
                                                   (131072, 30000, 120832)])
def test_swe_real_prompt_safety_threshold(fast_tools, kind, model_len, budget, limit):
    cfg = swe_cfg(kind, ctx_budget=budget, model_max_len=model_len)
    obs = 'x' * 300
    delta = cfg['action_tokens'] + suite.est_tokens('Observation:\n' + obs)
    assert compactions(kind, cfg, Chat(prompt_tokens=limit - delta), Repo(obs)) == []
    assert compactions(kind, cfg, Chat(prompt_tokens=limit - delta + 1), Repo(obs)) == [0]
    assert compactions(kind, cfg, Chat(prompt_tokens=limit + 1), Repo(obs)) == [0]
    assert compactions(kind, cfg, Chat(prompt_tokens=30001), Repo(obs)) == []
    cfg['model_max_len'] = 0
    assert compactions(kind, cfg, Chat(prompt_tokens=131072), Repo(obs)) == []


@pytest.mark.parametrize('kind', SWE)
def test_swe_missing_usage_and_large_uniform_max_tokens(fast_tools, kind):
    cfg = swe_cfg(kind, ctx_budget=60000, model_max_len=40960)
    assert compactions(kind, cfg, Chat(prompt_tokens=30000, output_tokens=96), Repo()) == []
    assert compactions(kind, cfg, Chat(prompt_tokens=30000, output_tokens=4096), Repo()) == [0]
    assert compactions(kind, cfg, Chat(prompt_tokens=None), Repo('x' * (32768 * 3))) == [0]


@pytest.mark.parametrize('kind', SWE)
def test_swe_dense_obs_and_seeded_compaction_turns(fast_tools, kind):
    obs = 'z' * 900
    cfg = swe_cfg(kind, turns=(8, 8))
    _, _, prompt = suite.prepare_swe_task(kind, QUESTION, Repo(), record(kind, cfg), random.Random(1), cfg)
    base = sum(suite.est_tokens(m['content']) for m in prompt) + 160
    added = suite.est_tokens('Observation:\n' + obs) + cfg['action_tokens']
    cfg['ctx_budget'] = base + 2 * added
    for text in ('ok', 'z ' * 3000):
        assert compactions(kind, cfg, Chat(text), Repo(obs)) == [2, 4, 6]
    # Unlocked estimates include the actual generated plan and action.
    cfg.update(locked=False, turns=(1, 1))
    assert compactions(kind, cfg, Chat('ok'), Repo(obs)) == []
    assert compactions(kind, cfg, Chat('z' * 3000), Repo(obs)) == [0]


def test_locked_longctx_summary_does_not_move_repeated_compactions():
    cfg = {**rw.CONFIGS['longctx'], 'turns': (12, 12), 'obs_words': (150, 150), 'ctx_budget': 1200,
           'locked': True, 'p_sub': 0}
    turns = compactions('longctx', cfg, Chat('short'), Search())
    assert len(turns) >= 2 and turns[1] > turns[0] + 1
    assert turns == compactions('longctx', cfg, Chat('long ' * 3000), Search())


@pytest.mark.parametrize('subs', [[], ['x'] * 50, None])
def test_locked_planner_and_each_researcher_have_independent_seeds(subs):
    cfg = {**rw.CONFIGS['deep_research'], 'locked': True, 'waves': (2, 2), 'wave_width': (2, 5),
           'obs_words': (10, 500)}
    rec = record('deep_research', cfg)
    search = Search()
    rng = random.Random(87)
    initial_state = rng.getstate()
    llm = Chat(json.dumps({'subquestions': subs}))
    asyncio.run(agents.deep_research(QUESTION, llm, search, rec, rng, cfg))
    assert rng.getstate() == initial_state
    for i, bounds in enumerate(((cfg['min_branches'], cfg['max_branches']), cfg['wave_width'])):
        width = random.Random(f'{rec.program_id}|wave{i}').randint(*bounds)
        group = f'G{i}'
        assert len([g for g, _ in search.reads if g == group]) == width
        for b in range(width):
            branch = f'b{b}'
            br = random.Random(f'{rec.program_id}|res|{group}|{branch}')
            rounds = br.randint(*cfg['rounds'])
            size = int(br.uniform(*cfg['obs_words']))
            assert [n for n, _ in search.reads[group, branch]] == [size] * rounds


@pytest.mark.parametrize('value,ids', [(None, ['d1', 'd2']), ('d2', ['d1', 'd2']), (42, ['d1', 'd2']),
                                      ({'d2': 1}, ['d1', 'd2']), (['d2', None], ['d2', 'd1'])])
def test_read_round_rejects_non_list(value, ids):
    rec, search = record('deep_research', {}), Search()
    llm = Chat(json.dumps({'read': value}))
    asyncio.run(agents._read_round(llm, search, rec, [], {'node_id': 'p'}, 'b', 'g', 'q', 10, 'p'))
    assert search.reads['g', 'b'] == [(10, ids)]


def test_gather_preserves_order_and_drains_parent_cancellation():
    async def run():
        assert await agents.gather_or_cancel() == []
        assert await agents.gather_or_cancel(asyncio.sleep(0.001, 1), asyncio.sleep(0, 2)) == [1, 2]
        started, cleaned = asyncio.Event(), []

        async def block(i):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                cleaned.append(i)

        task = asyncio.create_task(agents.gather_or_cancel(block(1), block(2)))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert sorted(cleaned) == [1, 2]

    asyncio.run(run())


@pytest.mark.parametrize('kind,group', [
    ('deep_research', 'G0'), ('tree_search', 'D0'), ('swe_loop', 'R'), ('swebench_verified', 'R'),
    ('pipeline', 'IV'), ('pipeline', 'SEC'), ('pipeline', 'REV'), ('longctx', 'SUB'),
])
def test_failing_branch_drains_siblings_before_reraising(fast_tools, kind, group):
    async def run():
        started, cleaned = asyncio.Event(), []
        failure = RuntimeError('branch failed')

        class FailingChat(Chat):
            async def chat(self, rec, messages, max_tokens, parents, **kw):
                if kw.get('group') != group:
                    return await super().chat(rec, messages, max_tokens, parents, **kw)
                if kw['branch'].endswith('0'):
                    await started.wait()
                    raise failure
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    await asyncio.sleep(0)
                    cleaned.append(kw['branch'])
                    raise ValueError('secondary cleanup error')

        cfg = {**rw.CONFIGS[kind], 'locked': True, 'min_branches': 2, 'max_branches': 2, 'width': (2, 2),
               'k_choices': [2], 'k_weights': [1], 'perspectives': (2, 2), 'sections': (2, 2), 'p_review': 1,
               'p_sub': 1, 'n_sub': 2, 'turns': (8, 8)}
        rec, llm = record(kind, cfg), FailingChat()
        if kind == 'tree_search':
            coro = agents.tree_search(QUESTION, llm, Search(), lambda *a: 0, rec, random.Random(7), cfg)
        else:
            fn = agents.deep_research if kind == 'deep_research' else getattr(suite, kind)
            coro = fn(QUESTION, llm, Repo() if kind in SWE else Search(), rec, random.Random(7), cfg)
        with pytest.raises(RuntimeError) as caught:
            await asyncio.wait_for(coro, timeout=2)
        assert caught.value is failure
        assert len(cleaned) == 1
        assert not [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]

    asyncio.run(run())


def test_thunder_weights_and_context_can_shrink():
    async def run():
        ctl = thunder.ThunderAgentController(None, 'local')
        await ctl.acquire('p', 5000)
        p = ctl.progs['p']
        p.acting_since = 50
        assert ctl._active_context_tokens(48) == 5000
        assert ctl._active_context_tokens(52) == 1250
        assert ctl._active_context_tokens(99) == 5000 * 2 ** -30
        await ctl.before_call('p', 2200)
        await ctl.before_call('p', 0)
        assert ctl._active_context_tokens(99) == 2200
        ctl.after_call('p', 400)
        assert ctl._active_context_tokens(99) == 400
        ctl.after_call('p', -1)
        assert p.context_tokens == 400
        p.paused = True
        assert ctl._active_context_tokens(99) == 0

    asyncio.run(run())


def test_thunder_restore_scores_and_capacity(monkeypatch):
    monkeypatch.delenv('THUNDER_HIGH_WM', raising=False)

    async def run():
        ctl = thunder.ThunderAgentController(None, 'local', min_active=1, max_active=2)
        ctl.kv_cap_tokens = 10000
        ctl.progs['base'] = thunder.ProgState('base', 6000, in_flight_calls=1)
        for pid, size, active in [('long', 2200, 0), ('short', 400, 0), ('reason', 2400, 1),
                                  ('too_big', 2501, 1), ('pending', 5000, 0)]:
            ctl.progs[pid] = thunder.ProgState(pid, size, in_flight_calls=active, paused=True)
        waiter = asyncio.create_task(ctl.before_call('pending', 1500))
        await asyncio.sleep(0)
        assert not waiter.done() and ctl.progs['pending'].context_tokens == 1500
        for pid in ('pending', 'reason', 'short', 'long'):
            ctl._try_restore_and_admit(50)
            assert {p.pid for p in ctl._active_unpaused()} == {'base', pid}
            if pid == 'pending':
                await asyncio.wait_for(waiter, 1)
            del ctl.progs[pid]
        ctl._try_restore_and_admit(50)
        assert ctl.progs['too_big'].paused
        ctl.progs['base'].context_tokens -= 1
        ctl._try_restore_and_admit(50)
        assert not ctl.progs['too_big'].paused
        assert ctl._active_context_tokens(50) == 8500

    asyncio.run(run())


def test_thunder_pause_subtracts_only_retained_cache(monkeypatch):
    monkeypatch.delenv('THUNDER_HIGH_WM', raising=False)
    monkeypatch.delenv('THUNDER_CHECK_S', raising=False)
    ctl = thunder.ThunderAgentController(None, 'local', min_active=1)
    ctl.kv_cap_tokens = 10000
    ctl.progs['cold'] = thunder.ProgState('cold', 10000, acting_since=95)
    ctl.progs['warm'] = thunder.ProgState('warm', 500, acting_since=100)
    ctl.progs['active'] = thunder.ProgState('active', 8200, in_flight_calls=1)
    assert ctl._active_context_tokens(100) == 9012.5
    ctl._tick(100)
    assert ctl.stats['pauses'] == 2
    assert ctl._active_context_tokens(100) == 8200


def test_thunder_fifo_and_floor_check_projected_occupancy(monkeypatch):
    monkeypatch.delenv('THUNDER_HIGH_WM', raising=False)

    async def run():
        ctl = thunder.ThunderAgentController(None, 'local', min_active=1)
        ctl.kv_cap_tokens = 10000
        await ctl.acquire('p', 6000)
        await ctl.before_call('p', 6000)
        blocked = asyncio.create_task(ctl.acquire('wait', 2600))
        await asyncio.sleep(0)
        assert not blocked.done() and len(ctl.wait_admit) == 1
        ctl._tick()
        assert not blocked.done()
        ctl.progs['p'].context_tokens = 5900
        ctl._tick()
        await asyncio.wait_for(blocked, 1)
        assert ctl.stats['admitted'] == 2
        # A full engine cannot deadlock the last waiting program.
        empty = thunder.ThunderAgentController(None, 'local', min_active=1)
        empty.kv_cap_tokens, empty.kv_usage = 10000, 1.0
        empty.progs['large'] = thunder.ProgState('large', 12000, paused=True)
        empty._try_restore_and_admit(1)
        assert not empty.progs['large'].paused

    asyncio.run(run())


@pytest.mark.parametrize('kind', SWE)
@pytest.mark.parametrize('fixed', [True, False])
def test_mars_charges_the_actual_seeded_swe_prompt_once(monkeypatch, fast_tools, kind, fixed):
    cfg = swe_cfg(kind, repo_words=(4000, 9000), locked=fixed)
    monkeypatch.setitem(rw.CONFIGS, kind, cfg)
    monkeypatch.setattr(rw, 'FINISHED', [])
    monkeypatch.setattr(rw, 'PREDICTOR', None)
    messages, sizes, admissions = [], [], []

    class Admission:
        async def acquire(self, initial):
            assert len(rw.SANDBOX.sizes) == 1
            admissions.append(initial)

        def release(self):
            admissions.append('released')

    for ctl in (None, Admission()):
        monkeypatch.setattr(rw, 'ADMISSION', ctl)
        monkeypatch.setattr(rw, 'SANDBOX', Repo())
        llm, records = Chat(), []
        writer = SimpleNamespace(write=lambda rec, arrival: records.append(rec))
        asyncio.run(rw.one(kind, QUESTION, llm, None, None, writer, random.Random(78), time.monotonic(), 0))
        assert records[0].status == 'ok'
        messages.append(llm.prompts)
        sizes.append(rw.SANDBOX.sizes)
    assert messages[0] == messages[1] and sizes[0] == sizes[1]
    assert len(sizes[1]) == 1 and 4000 <= sizes[1][0] <= 9000
    initial = messages[0][0]
    assert QUESTION['question'] in initial[1]['content']
    assert admissions == [sum(suite.est_tokens(m['content']) for m in initial), 'released']
    assert admissions[0] > 5000


def test_admission_and_mars_defaults_unchanged():
    assert thunder.DEFAULTS == dict(check_interval_s=5.0, poll_s=0.5, high_wm=0.85, low_wm=0.70, min_active=2,
                                    max_active=64)
    assert mars_admission.DEFAULTS == dict(window_init=30, window_min=4, window_inc=1, window_dec=0.7, control_s=0.2,
                                           kv_high=0.9, long_tokens=50000, block_size=16)
    assert mars.QUANTA == (2048, 1024, 512, 256)
    assert mars.LEVEL_THRESHOLDS == (2048, 8192, 32768)
    assert mars.AGING_S == 30.0


def test_mars_repo_error_does_not_consume_an_admission_slot(monkeypatch):
    class BrokenRepo(Repo):
        def repo_context(self, repo, size):
            raise OSError('unreadable repository')

    def unexpected(*args):
        pytest.fail('No acquisition or release before the first prompt is available')

    monkeypatch.setattr(rw, 'ADMISSION', SimpleNamespace(acquire=unexpected, release=unexpected))
    monkeypatch.setattr(rw, 'FINISHED', [])
    monkeypatch.setattr(rw, 'PREDICTOR', None)
    monkeypatch.setattr(rw, 'SANDBOX', BrokenRepo())
    records = []
    writer = SimpleNamespace(write=lambda rec, arrival: records.append(rec))
    asyncio.run(rw.one('swe_loop', QUESTION, Chat(), None, None, writer, random.Random(12), time.monotonic(), 0))
    assert records[0].status == 'failed'
    assert records[0].events[0]['detail']['type'] == 'OSError'


def test_mars_linear_cap_and_strict_overload_hysteresis(monkeypatch):
    monkeypatch.delenv('MARS_WINDOW_INIT', raising=False)
    ctl = mars_admission.MarsAdmission(None, 'local')
    for usage, expected, overloaded in [
        (0.85, 30, False), (0.875, 17, False), (0.89, 9, False), (0.90, 4, False),
        (0.91, 4, True), (0.90, 4, True), (0.86, 4, True), (0.85, 4, True),
        (0.8499, 5, False), (0.86, 5, False), (0.84, 6, False),
    ]:
        ctl.usage = usage
        ctl._tick()
        assert (ctl.W, ctl.overloaded) == (expected, overloaded)
    assert ctl.stats['window_min_seen'] == 4


def test_mars_linear_cap_limits_actual_admissions(monkeypatch):
    monkeypatch.delenv('MARS_WINDOW_INIT', raising=False)

    async def run():
        ctl = mars_admission.MarsAdmission(None, 'local')
        ctl.num_blocks, ctl.usage, ctl.active = 100000, 0.875, 16
        big, small = (asyncio.create_task(ctl.acquire(n)) for n in (500, 50))
        await asyncio.sleep(0)
        ctl._tick()
        await asyncio.sleep(0)
        assert ctl.active == 17 and small.done() and not big.done()
        ctl.usage = 0.8
        ctl._tick()
        await asyncio.gather(big, small)
        assert ctl.active == 18

    asyncio.run(run())


class MarsBase:
    def __init__(self, req):
        self.running = [req]
        self.waiting, self.skipped_waiting = [], []
        self.requests = {req.request_id: req}
        self.budget = 8192
        self._init_mars()

    def _mars_schedule(self, throttle_prefills=False):
        scheduled = {}
        for req in self.running:
            n = self._mars_cap(req, self.budget)
            req.num_computed_tokens += n
            scheduled[req.request_id] = n
        return SimpleNamespace(num_scheduled_tokens=scheduled)

    def _free_request(self, req):
        self.requests.pop(req.request_id)


class MarsTestScheduler(mars.MarsMixin, MarsBase):
    pass


def request(prompt=10000, computed=0, output=0, preemptions=0, rid='r', status='WAITING', **xargs):
    # Identity hashing matches vLLM Request for FCFSRequestQueue.remove_requests.
    class Request:
        pass

    r = Request()
    r.request_id, r.num_prompt_tokens, r.num_computed_tokens = rid, prompt, computed
    r.num_tokens, r.num_output_tokens, r.num_preemptions = prompt + output, output, preemptions
    r.arrival_time, r.priority = 1.0, 0
    r.status = SimpleNamespace(name=status)
    r.sampling_params = SimpleNamespace(extra_args=xargs)
    return r


@pytest.mark.parametrize('prompt,raw,elapsed,budget,scheduled,feedback,demotions', [
    (8400, 0, 1, 8192, 512, 1, 1),   # Crossing 8192 must not change the quantum used for feedback.
    (16000, 1, 1, 8192, 512, 2, 1),  # A level-2 remaining length cannot jump raw feedback from 1 to 3.
    (8400, 0, 1, 511, 511, 0, 0),
    (40000, 3, 61, 512, 512, 3, 0),  # Aging increases the quantum to 1024.
    (40000, 3, 61, 1024, 1024, 3, 1),
    (2048, 0, 1, 2048, 2048, 0, 0),  # Completed prefill.
])
def test_mars_feedback_uses_frozen_effective_level(monkeypatch, prompt, raw, elapsed, budget, scheduled,
                                                   feedback, demotions):
    scheduler = MarsTestScheduler(request(prompt))
    scheduler.budget = budget
    scheduler._mars_level['r'] = raw
    scheduler._mars_last['r'] = 100 - elapsed
    monkeypatch.setattr(mars, 'time', SimpleNamespace(monotonic=lambda: 100))
    assert scheduler.schedule().num_scheduled_tokens == {'r': scheduled}
    assert scheduler._mars_level['r'] == feedback
    assert scheduler._mars_stats['demotions'] == demotions
    assert scheduler._mars_step_levels == {}


def test_mars_preemption_survives_queue_changes_until_admission_or_free():
    r = request(40000, preemptions=1)
    s = MarsTestScheduler(r)
    s.waiting, s.running = s.running, []
    for _ in range(4):
        s.schedule()
        assert s._mars_boosted == {'r'} and r.priority == 0
        s.waiting, s.skipped_waiting = s.skipped_waiting, s.waiting
    assert s._mars_stats['preemptions'] == 1
    s.running, s.waiting = s.waiting, []
    s.schedule()
    assert not s._mars_boosted
    s.running, s.waiting = [], s.running
    s.schedule()
    assert r.priority == 3
    r.num_preemptions += 1
    s.schedule()
    assert r.priority == 0 and s._mars_stats['preemptions'] == 2
    s._free_request(r)
    assert not s._mars_boosted


@pytest.mark.parametrize('mode', ['km', 'point', 'nocensor'])
@pytest.mark.parametrize('n_min,expected_key', [(1, ('fine',)), (5, ())])
def test_residual_first_observation_fits_before_periodic_refit(mode, n_min, expected_key):
    pools = v8_core.ResidualPools(estimator=mode, n_min=n_min)
    keys = [('fine',)]
    pools.observe(keys, 20)
    chosen = pools.pick(keys, 0)
    assert chosen is pools.pools[expected_key] and chosen._t
    val = pools.mean_residual(keys, 0)
    assert math.isfinite(val) and val >= 1 and val != pools.default
    pools.observe(keys, 2000)
    assert pools.mean_residual(keys, 0) == val  # Do not replace the periodic refit of warm pools.


@pytest.mark.parametrize('mode,expected', [('km', 80), ('point', 1), ('nocensor', 80)])
def test_residual_nan_guard_and_positive_floor(monkeypatch, mode, expected):
    pools = v8_core.ResidualPools(estimator=mode)
    assert pools.mean_residual([], 80) == expected
    pools.observe([], 10)
    monkeypatch.setattr(v8_core.Residual, 'mean_residual', lambda self, a: math.nan)
    assert pools.mean_residual([], 80) == expected
    assert pools.mean_residual([], 10) == 54
    monkeypatch.setattr(v8_core.Residual, 'mean_residual', lambda self, a: -2.5)
    assert pools.mean_residual([], 80) == 1


@pytest.mark.parametrize('method', ['_view', '_v8_view'])
@pytest.mark.parametrize('offload,preemptions,waiting,hint,expected', [
    (False, 0, True, 0, 700), (False, 0, False, 10, 600),
    (True, 0, True, 0, 0), (True, 0, True, 42, 42), (True, 0, True, 999, 700),
    (True, 0, True, None, 700), (True, 0, False, 42, 600),
    (False, 1, True, 0, 800), (True, 1, True, 0, 800), (True, 2, False, 12, 700),
])
def test_prefill_hbm_offload_and_preemption(monkeypatch, method, offload, preemptions, waiting, hint, expected):
    monkeypatch.setenv('AIOLOS_V8', '1')
    gate = prio_gate.PrioGateMixin()
    gate._init_gate()
    gate.connector = object() if offload else None
    gate._cached_tokens = lambda req: 300
    req = request(1000, 0 if waiting else 400, 100, preemptions, aiolos_rank=2, aiolos_new_tokens=hint)
    view = getattr(gate, method)
    assert view(req, waiting).remaining_prefill == expected
    if preemptions:
        req.num_computed_tokens = 1050
        assert view(req, False).remaining_prefill == 50
        del req.num_tokens
        assert view(req, False).remaining_prefill == 0


def test_v8_prefix_hint_omits_roots_and_counts_only_the_new_suffix(monkeypatch):
    monkeypatch.setattr(rw, 'HINT_MODE', 'prefix')
    monkeypatch.setattr(rw, 'SEND_PROG_ID', False)
    rec = record('swe_loop', {})
    shared = {'role': 'system', 'content': 'x' * 9000}

    def call(parent, text):
        n = rec.add_node(node_id=rec.new_id('L'), kind='llm', prefix_of=parent)
        x = rw.v8_xargs(rec, n, [shared, {'role': 'user', 'content': text}], 30)
        assert 'aiolos_prog_id' not in x
        return n['node_id'], x.get('aiolos_new_tokens')

    root, hint = call(None, 'old document ' * 500)
    assert hint is None
    assert call('missing', 'foo')[1] is None
    follow, hint = call(root, '{"abc":1234567890}')
    assert hint == 6
    assert call(follow, '{"abc":1234567890}')[1] == 0
    assert call(follow, 'a b c d')[1] == 5
    assert call(root, 'A' * 3000)[1] == 1000
    monkeypatch.setenv('AIOLOS_V8', '1')
    gate = prio_gate.PrioGateMixin()
    gate._init_gate()
    assert gate._v8_keys_of(request(7500)) == v8_core.out_keys(False, 7500, None)


def run_bash(fragment):
    git_bash = Path(os.environ.get('ProgramFiles', 'C:/Program Files')) / 'Git/bin/bash.exe'
    bash = str(git_bash) if os.name == 'nt' and git_bash.is_file() else shutil.which('bash')
    if not bash:
        pytest.skip('Bash is unavailable')
    return subprocess.run([bash, '--noprofile', '--norc', '-s'], input='set -eu\n' + fragment + '\n',
                          text=True, capture_output=True, check=True, timeout=10).stdout.splitlines()


@pytest.mark.parametrize('filename', SCRIPTS[:3])
def test_qwen_yarn_argv_and_client_model_limit(filename):
    script = (ROOT / 'cluster' / filename).read_text(encoding='utf-8')
    # Execute just the two argument-building blocks, with no calibration, engine or process commands.
    models = script[script.index('case $MODEL in'):script.index('\nesac') + 5]
    start = script.index('BASE_ARGS=(')
    argv = script[start:script.index('\nfi', start) + 3]
    assert '--model-max-len "$MLEN"' in script.split('run_workload.py', 1)[1]
    setup = """B=/unused PORT=1234
for case_id in default short long twice custom llama; do
  MODEL=qwen
  unset MAXLEN ROPE_SCALING HF_OVERRIDES
  case $case_id in
    short) MAXLEN=20480 ;;
    long) MAXLEN=131072 ;;
    twice) MAXLEN=65536 ;;
    custom) MAXLEN=65536; ROPE_SCALING='{"rope_type": "yarn", "factor": 3.5}' ;;
    llama) MODEL=llama8b; MAXLEN=65536; ROPE_SCALING='{}' ;;
  esac
"""
    rows = run_bash(setup + models + '\n' + argv + '\n' + r'''
  (IFS='|'; echo "${BASE_ARGS[*]}")
done''')
    assert len(rows) == 6
    for row, expected, factor in zip(rows, [40960, 20480, 131072, 65536, 65536, 65536],
                                     [None, None, 4.0, 2.0, 3.5, None]):
        args = row.split('|')
        assert int(args[args.index('--max-model-len') + 1]) == expected
        if factor is None:
            assert '--hf-overrides' not in args
        else:
            assert args.count('--hf-overrides') == 1
            ov = json.loads(args[args.index('--hf-overrides') + 1])
            assert ov['max_position_embeddings'] == expected
            config = ov['rope_scaling']
            assert config['factor'] == factor and config['rope_type'] == 'yarn'
            if factor != 3.5:
                assert config['original_max_position_embeddings'] == 32768


@pytest.mark.parametrize('filename', SCRIPTS)
def test_runner_queue_coverage_and_single_variable_reqgate(filename):
    script = (ROOT / 'cluster' / filename).read_text(encoding='utf-8')
    start = script.index('EXTRA=(); CLIENT=()')
    cases = script[start:script.index('\n  esac', start) + 7]
    arms = ('v8 horizon req_gate_ord_resid v8_sprint2 v8_point v8_nocensor v8_flatkm v8_nmin9 '
            'v8_alpha3 v8_win32 v8_refit2 req_sjf v8_ord prog_sjf fcfs')
    rows = run_bash(f'AIOLOS_V8_RULE=sprint2\nfor ARM in {arms}; do\n' + cases + '\n' + r'''
  echo "$ARM|$ORDER $V8 $ALLW $GOFF $V7RESID|$V8RULE|$V8EST $V8NMIN $V8ALPHA $V8WIN $V8REFIT|$RULE $BUDGET $PROTECT $V8KV $KVDIAG|${EXTRA[*]}|${CLIENT[*]}"
done''')
    flags = {row.split('|')[0]: row.split('|')[1:] for row in rows}
    assert set(flags) == set(arms.split())
    assert flags['v8'] == flags['horizon']
    assert flags['req_gate_ord_resid'][:-1] == flags['v8'][:-1]
    assert flags['v8'][1] == 'horizon' and flags['v8_sprint2'][1] == 'sprint2'
    assert flags['v8'][-1] == '--send-rank --rank-mode v8'
    assert flags['req_gate_ord_resid'][-1] == flags['v8'][-1] + ' --no-prog-id'
    assert flags['fcfs'][0] == '0 0 0 0 0'
    for name, values in flags.items():
        if name != 'fcfs':
            goff = int(name in ('req_sjf', 'v8_ord', 'prog_sjf'))
            assert values[0] == f'1 1 1 {goff} 0'
            assert values[-2] == '--scheduler-cls prio_gate.PrioGateScheduler'
    for estimator in ('point', 'nocensor', 'flatkm'):
        assert flags['v8_' + estimator][1] == 'horizon'
        assert flags['v8_' + estimator][2].split()[0] == estimator
    for i, suffix in enumerate(('nmin9', 'alpha3', 'win32', 'refit2'), 1):
        assert flags['v8_' + suffix][1] == 'horizon'
        assert flags['v8_' + suffix][2].split()[i] == ('9', '3', '32', '2')[i - 1]
    assert 'AIOLOS_ALL_WAITING=$ALLW' in script and 'AIOLOS_V8_RULE=$V8RULE' in script
    assert 'AIOLOS_V8_ESTIMATOR=$V8EST' in script and 'AIOLOS_V8_REFIT_S=$V8REFIT' in script


class FCFS(deque):
    add_request = deque.append
    prepend_request = deque.appendleft

    def remove_requests(self, requests):
        remove = set(requests)
        keep = [r for r in self if r not in remove]
        self.clear()
        self.extend(keep)


class SchedulerBase:
    def schedule(self, throttle_prefills=False):
        self.seen = [r.request_id for r in self.waiting]
        self.throttled = throttle_prefills
        if self.fail:
            raise RuntimeError('scheduler failed')
        scheduled = {}
        if self.waiting:
            req = self.waiting.popleft()
            scheduled[req.request_id] = min(512, req.num_prompt_tokens)
            req.num_computed_tokens = self._cached_tokens(req) + scheduled[req.request_id]
            self.running.append(req)
        return SimpleNamespace(num_scheduled_tokens=scheduled)


class QueueGate(prio_gate.PrioGateMixin, SchedulerBase):
    def __init__(self, monkeypatch):
        for key in ('V8', 'ORDER_WAITING', 'ALL_WAITING', 'KV_DIAG'):
            monkeypatch.setenv(f'AIOLOS_{key}', '1')
        monkeypatch.setenv('AIOLOS_V8_RULE', 'horizon')
        monkeypatch.setenv('AIOLOS_GATE_OFF', '0')
        monkeypatch.setenv('AIOLOS_PREFILL_S_PER_TOK', '0.000151699')
        self._init_gate()
        self.cache = {}
        self.running, self.waiting, self.skipped_waiting = [], FCFS(), FCFS()
        self.connector, self.fail, self.max_num_running_reqs = None, False, 8

    def _cached_tokens(self, req):
        return self.cache.get(req.request_id, 0)

    def _resident(self, req):
        return self._cached_tokens(req), 0


def structured(rid, prompt, ready=True, grammar='ok', **kw):
    req = request(prompt, rid=rid, status='WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR', **kw)
    req.structured_output_request = SimpleNamespace(is_grammar_ready=ready, grammar=grammar)
    return req


def test_all_waiting_excludes_remote_streaming_and_unready_grammar(monkeypatch):
    gate = QueueGate(monkeypatch)
    stuck = [request(rid='remote', status='WAITING_FOR_REMOTE_KVS'),
             request(rid='stream', status='WAITING_FOR_STREAMING_REQ'),
             structured('pending', 1, ready=False), structured('bad', 1, grammar=Exception('grammar')),
             structured('empty', 1, grammar=None)]
    ready = structured('ready', 500)
    gate.skipped_waiting.extend([stuck[0], ready, *stuck[1:]])
    gate.waiting.append(request(5000, rid='large'))
    gate.schedule(throttle_prefills=True)
    assert gate.seen == ['ready', 'large'] and gate.throttled
    assert gate.running == [ready]
    assert list(gate.skipped_waiting) == stuck
    assert gate._stats['aw_moved'] == 1 and gate._stats['aw_blocked_req_steps'] == len(stuck)
    gate._merge_skipped_waiting()
    assert list(gate.skipped_waiting) == stuck and len(gate.waiting) == 1


def test_all_waiting_reinserts_held_requests_once_even_on_scheduler_error(monkeypatch):
    gate = QueueGate(monkeypatch)
    gate.fail = True
    decoder = request(100, 100, rid='decoder')
    prefill = request(40000, 500, rid='running')
    gate.running = [decoder, prefill]
    gate.waiting.append(request(35000, rid='ordinary'))
    gate.skipped_waiting.extend([structured('long', 30000), structured('short', 15000)])
    with pytest.raises(RuntimeError, match='scheduler failed'):
        gate.schedule()
    assert not gate.seen and not gate.skipped_waiting
    assert [r.request_id for r in gate.waiting] == ['short', 'long', 'ordinary']
    assert gate.running == [decoder, prefill] and gate.max_num_running_reqs == 8


def test_evicted_structured_prefix_is_held_then_charged_on_admission(monkeypatch):
    gate = QueueGate(monkeypatch)
    req = structured('swe', 15600, aiolos_new_tokens=600, aiolos_prog_id='S')
    gate.cache['swe'] = 15008
    gate.waiting.append(request(300, rid='small', aiolos_prog_id='A'))
    gate.skipped_waiting.append(req)
    gate.schedule()
    assert gate.seen == ['small', 'swe'] and list(gate.waiting) == [req]
    gate.cache.clear()
    assert gate._v8_view(req, True).remaining_prefill == 15600
    gate.schedule()
    assert gate.seen == [] and list(gate.waiting) == [req]
    assert gate._stats['cached_lost_while_waiting'] == 0
    gate.running.clear()  # the small request finished
    gate.schedule()
    assert gate.running == [req] and not gate.waiting
    assert gate._stats['cached_lost_while_waiting'] == 15008


def test_safe_summary_msgs_trims_only_when_exceeding_model_window():
    base = [{'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': 'repo ' * 1000}]
    tail = [
        {'role': 'assistant', 'content': 'a1 ' * 2000},
        {'role': 'user', 'content': 'Observation:\n' + ('x' * 6000)},
        {'role': 'assistant', 'content': 'a2 ' * 2000},
        {'role': 'user', 'content': 'Observation:\n' + ('y' * 12000)},
    ]
    msgs = base + tail
    # Under budget -> untouched object
    kept, intact = suite._safe_summary_msgs(base, msgs, 65536, 20000, 500)
    assert intact is True and kept is msgs
    # Approaching 40960 ceiling -> trimmed safely under 40960 - 4608
    trimmed, intact = suite._safe_summary_msgs(base, msgs, 40960, 34000, 4096)
    assert intact is False
    assert trimmed[:len(base)] == base
    hi = lambda c: max(suite.est_tokens(c), len(c) // 2)
    assert sum(hi(m['content']) for m in trimmed) <= 40960 - 4608


def test_clients_clamp_to_16_backoff_retries_and_400_body(monkeypatch):
    import clients as cl
    from dag_record import ProgramRecord

    class FakeResp:
        def __init__(self, status, text='', payload=None):
            self.status, self._text, self._payload = status, text, payload or {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def text(self):
            return self._text

        async def json(self):
            return self._payload

        def raise_for_status(self):
            if self.status >= 400:
                raise RuntimeError(f'status {self.status}')

    # 1. Halve 4096 -> 2048 -> ... -> 16 (8 clamps, previously stopped at 64)
    seen_max = []

    class ClampSession:
        def post(self, url, json):
            seen_max.append(json['max_tokens'])
            if json['max_tokens'] > 16:
                return FakeResp(400, "maximum context length is 40960 tokens. your prompt contains at least 40900 input tokens")
            return FakeResp(200, payload={'choices': [{'message': {'content': 'ok'}}],
                                          'usage': {'prompt_tokens': 40900, 'completion_tokens': 8}})

    rec = ProgramRecord('p1', 'swe_loop')
    text, node = asyncio.run(cl.LLMClient('http://local', 'm', ClampSession()).chat(rec, [{'role': 'user', 'content': 'hi'}], 4096, []))
    assert text == 'ok' and seen_max == [4096, 2048, 1024, 512, 256, 128, 64, 32, 16] and node['clamped'] == 8

    # 2. Unclampable 400 preserves body snippet on node and raised error
    class Fail400Session:
        def post(self, url, json):
            return FakeResp(400, "maximum context length is 40960 tokens. your prompt contains 41200 input tokens")

    rec2 = ProgramRecord('p2', 'swe_loop')
    with pytest.raises(RuntimeError, match='41200 input tokens'):
        asyncio.run(cl.LLMClient('http://local', 'm', Fail400Session()).chat(rec2, [{'role': 'user', 'content': 'hi'}], 4096, []))
    assert '41200 input tokens' in rec2.nodes[0]['http_error']

    # 3. Transient ServerDisconnectedError retries 5 times with exponential backoff on both LLM & Search
    class FakeDisc(Exception):
        pass

    monkeypatch.setattr(cl, 'aiohttp', SimpleNamespace(ServerDisconnectedError=FakeDisc, ClientOSError=OSError))
    sleeps = []

    async def fake_sleep(dt):
        sleeps.append(dt)

    monkeypatch.setattr(cl.asyncio, 'sleep', fake_sleep)

    class FlakySession:
        def __init__(self, fail_times):
            self.left = fail_times

        def post(self, url, json):
            if self.left > 0:
                self.left -= 1
                raise FakeDisc('keepalive drop')
            return FakeResp(200, payload={'choices': [{'message': {'content': 'recovered'}}],
                                          'usage': {'prompt_tokens': 10, 'completion_tokens': 4},
                                          'results': [], 'injected_s': 0.0})

    rec3 = ProgramRecord('p3', 'api_agent')
    out, node3 = asyncio.run(cl.LLMClient('http://local', 'm', FlakySession(4)).chat(rec3, [{'role': 'user', 'content': 'hi'}], 64, []))
    assert out == 'recovered' and node3['retries'] == 4 and sleeps == [0.1, 0.2, 0.4, 0.8]
    sleeps.clear()
    res = asyncio.run(cl.SearchClient('http://search', FlakySession(3))._post('/search', {}))
    assert res['results'] == [] and sleeps == [0.1, 0.2, 0.4]


def test_a800_script_passes_model_max_len():
    txt = (ROOT / 'cluster' / 'ab_gate_v9_a800.sh').read_text(encoding='utf-8')
    assert '--model-max-len "$MLEN"' in txt


@pytest.fixture
def arm_dir():
    with tempfile.TemporaryDirectory() as directory:
        yield Path(directory)


@pytest.mark.parametrize('concurrency', [0, 2])
@pytest.mark.parametrize('case,ok,failed,invalid,unique', [
    ('success', 2, 0, 0, 2), ('failure', 1, 1, 0, 2), ('invalid', 2, 0, 1, 2), ('duplicate', 2, 0, 0, 1),
])
def test_client_exit_requires_complete_unique_valid_dags(monkeypatch, arm_dir, capsys, concurrency, case,
                                                        ok, failed, invalid, unique):
    async def workload(q, llm, search, rec, rng, cfg):
        second = '-1-' in rec.program_id
        rec.add_node(node_id='L0', kind='llm', parents=['missing'] if second and case == 'invalid' else [])
        if second and case == 'failure':
            raise RuntimeError('partial DAG')
        if case == 'duplicate':
            rec.program_id = 'same'

    out = arm_dir / 'arm.jsonl'
    monkeypatch.setattr(rw, 'CONFIGS', rw.CONFIGS.copy())
    monkeypatch.setattr(rw, 'FINISHED', [])
    monkeypatch.setattr(rw, 'open', lambda *args, **kw: [json.dumps(QUESTION)], raising=False)
    monkeypatch.setattr(rw.LatencyModel, 'load', lambda *args, **kw: None)
    monkeypatch.setattr(agents, 'deep_research', workload)
    monkeypatch.setattr(sys, 'argv', ['run_workload.py', '--workload', 'deep_research', '--n-programs', '2',
                                     '--questions', 'unused', '--latency', 'unused', '--base-url', 'http://x',
                                     '--search-url', 'http://y', '--model', 'dummy', '--out', str(out),
                                     '--rate', '1e12', '--concurrency', str(concurrency)])
    if case == 'success':
        rw.main()
    else:
        with pytest.raises(SystemExit) as exc:
            rw.main()
        assert exc.value.code == 2
    summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    rows = [json.loads(line) for line in out.read_text(encoding='utf-8').splitlines()]
    assert summary['programs'] == summary['written'] == len(rows) == 2
    assert (summary['ok'], summary['failed'], summary['invalid'], summary['unique_programs']) == (
        ok, failed, invalid, unique)
    if case == 'failure':
        partial = next(row for row in rows if row['status'] == 'failed')
        assert partial['nodes'][0]['node_id'] == 'L0'
        assert partial['events'][-1]['detail']['message'] == 'partial DAG'
    if case == 'invalid':
        assert any(e['type'] == 'invalid' for row in rows for e in row['events'])


def test_client_argument_errors_are_not_incomplete_arms(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['run_workload.py'])
    with pytest.raises(SystemExit) as exc:
        rw.main()
    assert exc.value.code == 1


class Reply:
    status = 200

    def __init__(self, payload):
        self.payload = payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    def raise_for_status(self):
        pass

    async def json(self):
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


@pytest.mark.parametrize('kind', SWE)
@pytest.mark.parametrize('width', [1, 2])
def test_emergency_summary_has_own_seed_and_preserves_normal_turns_and_patch(fast_tools, kind, width):
    cfg = swe_cfg(kind, turns=(5, 5), model_max_len=65536, k_choices=[width])
    _, _, prompt = suite.prepare_swe_task(kind, QUESTION, Repo(), record(kind, cfg), random.Random(1), cfg)
    obs = 'z' * 900
    cfg['ctx_budget'] = sum(suite.est_tokens(m['content']) for m in prompt) + 160 + 2 * (
        cfg['action_tokens'] + suite.est_tokens('Observation:\n' + obs))

    def run(first_usage):
        rec, calls = record(kind, cfg), []

        def post(url, json):
            messages = json['messages']
            patch = 'Write the final patch' in messages[-1]['content']
            first_action = 'response_format' in json and len(messages) == 4
            calls.append((rec.nodes[-1]['seed_key'], json['seed'], messages[-1]['content']))
            return Reply({'choices': [{'message': {'content': 'X' * 50000 if patch else 'ok'}}],
                          'usage': {'prompt_tokens': first_usage if first_action else 100, 'completion_tokens': 96}})

        llm = clients.LLMClient('local', 'mock', SimpleNamespace(post=post), stable_keys=True)
        asyncio.run(getattr(suite, kind)(QUESTION, llm, Repo(obs), rec, random.Random(1), cfg))
        events = [e['detail'] for e in rec.events if e['type'] == 'compaction']
        return calls, events

    ordinary, events = run(30001)
    extra, emergency_events = run(56000)
    assert all(not e['emergency'] for e in events) and len(events) == 2 * width
    assert [e for e in emergency_events if not e['emergency']] == events
    assert sum(e['emergency'] for e in emergency_events) == width
    assert {k for k, _, _ in extra if '.emerg_summ.' in k} == (
        {'trunk.emerg_summ.0'} if width == 1 else {'r0.emerg_summ.0', 'r1.emerg_summ.0'})
    assert [(k, seed) for k, seed, _ in extra if '.emerg_summ.' not in k] == [(k, seed) for k, seed, _ in ordinary]
    if width > 1:
        assert extra[-1][2].count('X') == 2400 * width


@pytest.mark.parametrize('search', [False, True])
def test_payload_disconnect_retries_response_body(monkeypatch, search):
    sleeps = []

    async def sleep(dt):
        sleeps.append(dt)

    monkeypatch.setattr(clients.asyncio, 'sleep', sleep)
    payloads = iter([clients.aiohttp.ClientPayloadError('truncated'),
                     {'choices': [{'message': {'content': 'complete'}}], 'results': []}])
    session = SimpleNamespace(post=lambda *a, **kw: Reply(next(payloads)))
    if search:
        assert asyncio.run(clients.SearchClient('local', session)._post('/search', {}))['results'] == []
    else:
        text, node = asyncio.run(clients.LLMClient('local', 'm', session).chat(record('p', {}), [], 10, []))
        assert text == 'complete' and node['retries'] == 1
    assert sleeps == [0.1]


@pytest.mark.parametrize('kind', SWE)
@pytest.mark.parametrize('locked', [True, False])
def test_thunder_swe_admission_reuses_fcfs_prompt_and_rng(monkeypatch, fast_tools, kind, locked):
    cfg = swe_cfg(kind, locked=locked, turns=(2, 3), repo_words=(4000, 9000), k_choices=[2])
    monkeypatch.setitem(rw.CONFIGS, kind, cfg)
    monkeypatch.setattr(rw, 'FINISHED', [])
    monkeypatch.setattr(rw, 'PREDICTOR', None)
    charged = []

    class CaptureThunder(thunder.ThunderAgentController):
        async def acquire(self, pid, prompt_tokens):
            assert len(rw.SANDBOX.sizes) == 1
            charged.append((pid, prompt_tokens))
            await super().acquire(pid, prompt_tokens)

    traces = []
    ctl = CaptureThunder(None, 'local')
    for gate in (None, ctl):
        monkeypatch.setattr(rw, 'ADMISSION', gate)
        monkeypatch.setattr(rw, 'SANDBOX', Repo())
        rng, llm = random.Random(78), Chat()
        writer = SimpleNamespace(write=lambda *args: None)
        result = asyncio.run(rw.one(kind, QUESTION, llm, None, None, writer, rng, time.monotonic(), 0))
        assert result == ('ok', f'{kind}-0-abc', False)
        assert len(rw.SANDBOX.sizes) == 1
        traces.append((llm.prompts, rng.getstate()))
    assert traces[0] == traces[1]
    assert charged == [(f'{kind}-0-abc', sum(suite.est_tokens(m['content']) for m in traces[0][0][0]))]
    assert not ctl.progs


@pytest.mark.parametrize('cancel_long', [False, True])
def test_thunder_parallel_pending_calls_charge_longest_until_it_leaves(monkeypatch, cancel_long):
    monkeypatch.delenv('THUNDER_HIGH_WM', raising=False)

    async def run():
        ctl = thunder.ThunderAgentController(None, 'local')
        ctl.kv_cap_tokens = 100000
        ctl.progs['other'] = thunder.ProgState('other', 60000, in_flight_calls=1)
        p = ctl.progs['p'] = thunder.ProgState('p', 1000, paused=True)
        long = asyncio.create_task(ctl.before_call('p', 30000, call_id='long'))
        short = asyncio.create_task(ctl.before_call('p', 2000, call_id='short'))
        await asyncio.sleep(0)
        ctl._try_restore_and_admit(10)
        assert p.context_tokens == 30000 and p.paused and not long.done() and not short.done()
        if cancel_long:
            long.cancel()
            with pytest.raises(asyncio.CancelledError):
                await long
            assert p.context_tokens == 2000 and len(ctl.wait_resume['p']) == 1
        else:
            ctl.progs['other'].context_tokens = 55000
        ctl._try_restore_and_admit(11)
        await asyncio.wait_for(short, 1)
        if not cancel_long:
            await asyncio.wait_for(long, 1)
            assert ctl._active_context_tokens(11) == 85000
        ctl.after_call('p', 500, call_id='short')
        if not cancel_long:
            assert p.context_tokens == 30000 and p.in_flight_calls == 1
            ctl.after_call('p', 600, call_id='long')
        assert p.context_tokens == (500 if cancel_long else 600)
        assert not p.call_contexts and not p.in_flight_calls and not ctl.wait_resume
        await ctl.before_call('p', 300, call_id='compact')
        assert p.context_tokens == 300

    asyncio.run(run())


def test_llm_tracks_thunder_node_ids_without_changing_legacy_gate_interface():
    async def run():
        ctl = thunder.ThunderAgentController(None, 'local')
        await ctl.acquire('p', 10000)
        rec = ProgramRecord('p', 'swe_loop')
        p = ctl.progs['p']
        seen = []

        def post(url, json):
            seen.append(dict(p.call_contexts))
            return Reply({'choices': [{'message': {'content': 'ok'}}],
                          'usage': {'prompt_tokens': 3000, 'completion_tokens': 10}})

        llm = clients.LLMClient('local', 'm', SimpleNamespace(post=post), call_gate=ctl)
        _, node = await llm.chat(rec, [{'role': 'user', 'content': 'x' * 9000}], 16, [])
        assert seen == [{node['node_id']: 3000}]
        assert not p.call_contexts and p.context_tokens == 3010

        async def legacy_before(pid, tokens):
            assert pid == 'p' and tokens == 1

        llm.call_gate = SimpleNamespace(before_call=legacy_before, after_call=lambda pid, tokens: None)
        await llm.chat(rec, [{'role': 'user', 'content': 'x'}], 16, [])

    asyncio.run(run())


def test_thunder_pause_order_uses_raw_lengths_and_decay_only_for_capacity(monkeypatch):
    monkeypatch.delenv('THUNDER_HIGH_WM', raising=False)
    ctl = thunder.ThunderAgentController(None, 'local', min_active=1)
    ctl.kv_cap_tokens = 10000
    cold = ctl.progs['cold'] = thunder.ProgState('cold', 10000, acting_since=95)
    warm = ctl.progs['warm'] = thunder.ProgState('warm', 500, acting_since=100)
    ctl.progs['active'] = thunder.ProgState('active', 8000, in_flight_calls=1)
    assert ctl._effective_tokens(cold, 100) < ctl._effective_tokens(warm, 100)
    assert ctl._pause_key(warm) == 1 + 1 / 500
    assert ctl._pause_key(ctl.progs['active']) == 1 / 8000
    ctl._tick(100)
    assert warm.paused and not cold.paused and ctl._active_context_tokens(100) == 8312.5


@pytest.mark.parametrize('occupied,usage,selected', [(29, .60, [1]), (28, .60, [0, 1]), (29, .85, [1])])
def test_mars_fcfs_only_when_entire_low_pressure_backlog_fits(monkeypatch, occupied, usage, selected):
    monkeypatch.delenv('MARS_WINDOW_INIT', raising=False)

    async def run():
        ctl = mars_admission.MarsAdmission(None, 'local')
        ctl.active, ctl.usage, ctl.num_blocks = occupied, usage, 100000
        futures = [asyncio.get_running_loop().create_future() for _ in range(2)]
        admitted = []
        for i, fut in enumerate(futures):
            fut.add_done_callback(lambda _, index=i: admitted.append(index))
        ctl.queue = {i: (n, futures[i]) for i, n in enumerate((9000, 200))}
        ctl._tick()
        await asyncio.sleep(0)
        assert admitted == selected

    asyncio.run(run())

class WindowBase:
    """The registration, queue selection and deferred-free contracts of vLLM 0.30."""

    def __init__(self):
        self.running, self.waiting, self.skipped_waiting = [], FCFS(), FCFS()
        self.requests, self.registrations, self.finished_req_ids = {}, [], set()
        self.connector = object()
        self._pause_state = SimpleNamespace(name='UNPAUSED')
        self.num_waiting_for_streaming_input = 0
        self._init_mars()

    def add_request(self, req):
        if req.request_id in self.requests:
            self.requests[req.request_id].streaming_queue.append(req)
            return
        req.streaming_queue = deque()
        self._enqueue_waiting_request(req)
        self.requests[req.request_id] = req
        self.registrations.append(req.request_id)

    def _enqueue_waiting_request(self, req):
        q = self.skipped_waiting if req.status.name.startswith('WAITING_FOR_') else self.waiting
        q.add_request(req)

    def finish_requests(self, ids=None):
        if isinstance(ids, str):
            ids = [ids]
        for rid in list(self.requests if ids is None else ids):
            req = self.requests.get(rid)
            if req is None or req.status.name == 'FINISHED':
                continue
            if req in self.running:
                self.running.remove(req)
            self.waiting.remove_requests([req])
            self.skipped_waiting.remove_requests([req])
            delay = req.status.name == 'WAITING_FOR_REMOTE_KVS'
            req.status.name = 'FINISHED'
            self._free_request(req, delay_free_blocks=delay)

    def _free_request(self, req, delay_free_blocks=False):
        self.finished_req_ids.add(req.request_id)
        if not delay_free_blocks:
            del self.requests[req.request_id]

    def get_request_counts(self):
        return len(self.running), len(self.waiting) + len(self.skipped_waiting)

    def get_num_unfinished_requests(self):
        running, waiting = WindowBase.get_request_counts(self)
        if self._pause_state.name == 'PAUSED_ALL':
            return 0
        if self._pause_state.name == 'PAUSED_NEW':
            return running
        return running + waiting - self.num_waiting_for_streaming_input

    def has_finished_requests(self):
        return bool(self.finished_req_ids) or len(self.requests) > sum(WindowBase.get_request_counts(self))

    def has_requests(self):
        return self.get_num_unfinished_requests() > 0 or self.has_finished_requests()

    def make_stats(self):
        return SimpleNamespace(num_waiting_reqs=len(self.waiting))

    def _mars_schedule(self, throttle_prefills=False):
        self.finished_req_ids.clear()
        return SimpleNamespace(num_scheduled_tokens={})


class WindowScheduler(mars.MarsMixin, WindowBase):
    pass


def test_mars_request_window_fifo_abort_refill_and_streaming_registration():
    s = WindowScheduler()
    assert s._mars_active_window_size == 30
    blocked = {0: 'WAITING_FOR_REMOTE_KVS', 30: 'WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR'}
    for i in range(34):
        s.add_request(request(rid=str(i), status=blocked.get(i, 'WAITING')))
    s.running.append(s.waiting.popleft())
    assert s.get_request_counts() == (1, 33) and s._mars_active_count() == 30
    assert s.make_stats().num_waiting_reqs == 32
    assert list(s._mars_overflow) == ['30', '31', '32', '33']
    assert s.get_num_unfinished_requests() == 34 and not s.has_finished_requests()
    s.add_request(request(rid='32'))  # streaming update to overflow, no second registration
    assert len(s.requests['32'].streaming_queue) == 1
    s.finish_requests('31')
    s.finish_requests(['1', '2', 'unknown'])
    s.schedule()
    assert list(s._mars_overflow) == ['33']
    assert s.skipped_waiting[-1] is s.requests['30'] and s.waiting[-1] is s.requests['32']
    assert s._mars_active_count() == 30 and len(s.registrations) == 34
    s.finish_requests('3')
    s.add_request(request(rid='new'))
    assert s.waiting[-1].request_id == '33' and list(s._mars_overflow) == ['new']
    s._pause_state.name = 'PAUSED_ALL'
    assert s.get_num_unfinished_requests() == 0
    s.schedule()
    assert not s.has_requests()
    s._pause_state.name = 'UNPAUSED'
    s.finish_requests('0')  # delayed KV free must still keep EngineCore alive
    s.finished_req_ids.clear()
    assert s.has_finished_requests()
    del s.requests['0']
    assert not s.has_finished_requests()
    s.finish_requests()
    s.schedule()
    assert not s.has_requests() and not s.requests and not s._mars_overflow


def test_mars_only_overflow_keeps_engine_live_and_preemption_keeps_slot():
    s = WindowScheduler()
    for i in range(31):
        s.add_request(request(rid=str(i)))
    s.running.append(s.waiting.popleft())
    s._pause_state.name = 'PAUSED_NEW'
    assert s.get_num_unfinished_requests() == 1
    s._pause_state.name = 'UNPAUSED'
    req = s.running.pop()
    req.num_preemptions += 1
    s.waiting.prepend_request(req)
    s._mars_last['0'] = time.monotonic()
    s._mars_level['0'] = 3
    s.schedule()
    assert list(s._mars_overflow) == ['30'] and '0' not in s._mars_last
    assert req.priority == 0 and s._mars_cap(req, 8192) == 2048
    s.finish_requests(str(i) for i in range(30))
    s.finished_req_ids.clear()
    assert s.get_num_unfinished_requests() == 1 and s.has_requests() and not s.has_finished_requests()
    s.schedule()
    assert [r.request_id for r in s.waiting] == ['30'] and not s._mars_overflow
    assert not s._mars_last and not s._mars_boosted and not s._mars_preempts


def test_mars_ties_last_service_then_arrival_and_waiting_cache_hit(monkeypatch):
    monkeypatch.setattr(mars, 'time', SimpleNamespace(monotonic=lambda: 100))
    s = WindowScheduler()
    for rid in ('old', 'new', 'same', 'waiting'):
        s.add_request(request(prompt=16000, rid=rid))
        s._mars_last[rid] = 99 if rid == 'old' else 98
    for arrival in (1, 3, 2):
        req = s.waiting.popleft()
        req.arrival_time = arrival
        s.running.append(req)
    s.kv_cache_manager = SimpleNamespace(get_computed_blocks=lambda req: (None, 15000, 0))

    def schedule(throttle):
        assert s._mars_step_levels['waiting'] == 0 and s.waiting[0].priority == 0
        # Actual vLLM lookup saw an eviction between ordering and allocation.
        assert s._mars_cap(s.waiting[0], 8192, 0) == 512
        assert s._mars_step_levels['waiting'] == 2
        return SimpleNamespace(num_scheduled_tokens={})

    s._mars_schedule = schedule
    s.schedule()
    assert [r.request_id for r in s.running] == ['same', 'new', 'old']


@pytest.mark.parametrize('ungated', [False, True])
def test_allw_native_skipped_first_cannot_admit_a_late_grammar(monkeypatch, ungated):
    gate = QueueGate(monkeypatch)
    gate._gate_off = ungated
    gate.finished_recving_kv_req_ids = {'ready'}
    gate.grammar_compile_error_reqs = set()
    pending = request(rid='pending', status='WAITING_FOR_REMOTE_KVS')
    ready = request(32000, computed=16000, rid='ready', preemptions=1, status='WAITING_FOR_REMOTE_KVS')
    late = structured('late', 30000, ready=False, grammar=None)
    bad = structured('bad', 1, grammar=ValueError('bad grammar'))
    stream = request(rid='stream', status='WAITING_FOR_STREAMING_REQ')
    small = request(100, rid='small')
    gate.skipped_waiting.extend([ready, pending, late, bad, stream])
    gate.waiting.append(small)
    promoted, snapshots = [], []

    def promote(self, req):
        if req.status.name == 'WAITING_FOR_REMOTE_KVS':
            if req.request_id not in self.finished_recving_kv_req_ids:
                return False
            self.finished_recving_kv_req_ids.remove(req.request_id)
        elif req.status.name == 'WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR':
            grammar = req.structured_output_request.grammar
            if isinstance(grammar, Exception):
                self.grammar_compile_error_reqs.add(req.request_id)
                return False
            if grammar is None:
                return False
        else:
            return False
        promoted.append(req.request_id)
        req.status.name = 'PREEMPTED' if req.num_preemptions else 'WAITING'
        return True

    def native_schedule(self, throttle):
        snapshots.append([r.request_id for r in self.waiting])
        late.structured_output_request.is_grammar_ready = True
        late.structured_output_request.grammar = 'compiled'
        # Mirror vLLM 0.30 FCFS traversal and its per-step skipped queue.
        skipped, scheduled = [], {}
        while self.skipped_waiting or self.waiting:
            q = self.skipped_waiting or self.waiting
            req = q[0]
            if req.status.name.startswith('WAITING_FOR_') and not self._try_promote_blocked_waiting_request(req):
                skipped.append(q.popleft())
                continue
            self.running.append(q.popleft())
            scheduled[req.request_id] = 1
        self.skipped_waiting.extend(skipped)
        return SimpleNamespace(num_scheduled_tokens=scheduled)

    monkeypatch.setattr(SchedulerBase, '_try_promote_blocked_waiting_request', promote, raising=False)
    monkeypatch.setattr(SchedulerBase, 'schedule', native_schedule)
    gate.schedule()
    assert snapshots == [['small', 'ready']] and gate.running == [small, ready]
    assert gate.grammar_compile_error_reqs == {'bad'} and ready.status.name == 'PREEMPTED'
    assert not gate.finished_recving_kv_req_ids and list(gate.skipped_waiting) == [pending, late, bad, stream]
    gate.running.clear()
    gate.schedule()
    assert snapshots[-1] == ['late'] and gate.running == [late] and promoted == ['ready', 'late']
    assert list(gate.skipped_waiting) == [pending, bad, stream]


def test_allw_completed_kv_is_gated_before_first_admission(monkeypatch):
    gate = QueueGate(monkeypatch)
    gate.finished_recving_kv_req_ids = {'kv'}
    gate.running.append(request(100, 100, rid='decoder'))
    kv = request(40000, computed=8192, rid='kv', status='WAITING_FOR_REMOTE_KVS')
    gate.skipped_waiting.append(kv)

    def promote(self, req):
        self.finished_recving_kv_req_ids.remove(req.request_id)
        req.status.name = 'WAITING'
        return True

    monkeypatch.setattr(SchedulerBase, '_try_promote_blocked_waiting_request', promote, raising=False)
    gate.schedule()
    assert not gate.seen and not gate.skipped_waiting and list(gate.waiting) == [kv]
    gate.running.clear()
    gate.schedule()
    assert gate.running == [kv] and not gate.waiting and not gate.finished_recving_kv_req_ids


def test_waiting_kv_priority_is_per_request_and_preserves_phase_order(monkeypatch):
    gate = QueueGate(monkeypatch)
    short = request(2000, rid='short', aiolos_prog_id='p')
    long = request(4000, rid='long', aiolos_prog_id='q', preemptions=1)
    sibling = request(100, rid='sibling', aiolos_prog_id='p')
    gate.waiting.extend([sibling, long, short])
    gate.kv_cache_manager = SimpleNamespace(get_blocks=lambda rid: SimpleNamespace(
        blocks=([], [1] if rid in ('short', 'long') else [])))
    gate.schedule()
    assert gate.seen == ['short', 'long', 'sibling']


def test_waiting_kv_evidence_without_block_table(monkeypatch):
    gate = QueueGate(monkeypatch)
    gate.connector = object()
    kv = request(4000, rid='loaded', preemptions=1, status='WAITING_FOR_REMOTE_KVS')
    gate.finished_recving_kv_req_ids = {'loaded'}
    gate.skipped_waiting.append(kv)
    gate.waiting.extend([request(100, rid='new'), request(3000, computed=16, rid='held')])

    def promote(self, req):
        self.finished_recving_kv_req_ids.remove(req.request_id)
        req.status.name = 'PREEMPTED'
        return True

    monkeypatch.setattr(SchedulerBase, '_try_promote_blocked_waiting_request', promote, raising=False)
    gate.schedule()
    assert gate.seen == ['held', 'loaded', 'new'] and not gate.finished_recving_kv_req_ids


def test_mars_block_ownership_survives_promotion():
    s = WindowScheduler()
    held = request(40000, rid='held', preemptions=1)
    new = request(100, rid='new')
    s.add_request(held)
    s.add_request(new)
    s.kv_cache_manager = SimpleNamespace(get_blocks=lambda rid: SimpleNamespace(
        blocks=([], [1] if rid == 'held' else [])))
    s.schedule()
    assert held.priority == -1 and new.priority == 0
    s.kv_cache_manager = SimpleNamespace(get_blocks=lambda rid: SimpleNamespace(blocks=([], [])))
    s.schedule()
    assert held.priority == 0  # No stale -1 after eviction; preemption boost still applies.


class SaturatedKVBase:
    """vLLM 0.30 waiting admission with full-ISL reservation and a 16-token block pool."""
    max_num_scheduled_tokens = 8192
    block_size = 16
    connector = object()

    def __init__(self, arm):
        self.priority_queue = isinstance(self, mars.MarsMixin)
        if self.priority_queue:
            self._init_mars()
        else:
            self._init_gate()
        self.running, self.waiting, self.skipped_waiting = [], FCFS(), FCFS()
        self.requests, self.held = {}, {}
        for i in range(8):
            r = request(26144, 24064, rid=f'A{i}', status='WAITING_FOR_REMOTE_KVS')
            self.skipped_waiting.append(r)
            self.requests[r.request_id] = r
            self.held[r.request_id] = 1504
        self.finished_recving_kv_req_ids = set(self.requests)
        b = request(18112, rid='B')
        b.arrival_time = 2.0
        self.requests['B'] = b
        self.waiting.append(b)
        for rid, r in self.requests.items():
            r.block_hashes = rid
            if arm not in ('req_sjf', 'req_gate_ord_resid'):
                r.sampling_params.extra_args['aiolos_prog_id'] = rid
        # B hits 1024 evictable blocks (ref_cnt=0). Pinning them costs free capacity.
        self.prefix = 16384
        self.kv_cache_manager = SimpleNamespace(
            coordinator=SimpleNamespace(find_longest_cache_hit=self._lookup),
            get_blocks=lambda rid: SimpleNamespace(blocks=(range(self.held.get(rid, 0)),)),
            get_computed_blocks=lambda r: self._lookup(r.request_id, r.num_prompt_tokens - 1))

    def _lookup(self, rid, max_tokens):
        return None, self.prefix if rid == 'B' else 0, 0

    def _try_promote_blocked_waiting_request(self, r):
        self.finished_recving_kv_req_ids.remove(r.request_id)
        r.status.name = 'WAITING'
        return True

    def _free_request(self, r):
        del self.requests[r.request_id]
        del self.held[r.request_id]

    def schedule(self, throttle_prefills=False):
        scheduled, budget = {}, self.max_num_scheduled_tokens
        # Running chunks first, then FCFS skipped-first or PRIORITY across both queues.
        running = deque(self.running)
        while budget and (running or self.skipped_waiting or self.waiting):
            if running:
                q = running
            elif self.priority_queue and self.waiting and self.skipped_waiting:
                q = min((self.skipped_waiting, self.waiting), key=lambda q: (q[0].priority, q[0].arrival_time))
            else:
                q = self.skipped_waiting or self.waiting
            r = q[0]
            rid = r.request_id
            if r.status.name == 'WAITING_FOR_REMOTE_KVS':
                assert self._try_promote_blocked_waiting_request(r)
            computed = r.num_computed_tokens or self.kv_cache_manager.get_computed_blocks(r)[1]
            n = min(budget, r.num_prompt_tokens - computed)
            if self.priority_queue:
                n = self._mars_cap(r, n, None if q is running else computed)
            free = 13092 - sum(self.held.values())
            # Check the full prompt before admission, allocate just the scheduled chunk.
            needed = r.num_prompt_tokens if q is not running else computed + n
            if math.ceil(needed / self.block_size) - self.held.get(rid, 0) > free:
                break  # vLLM does not try the next waiting request on allocation failure.
            q.popleft()
            if q is not running:
                self.running.append(r)
            scheduled[rid] = n
            budget -= n
            r.num_computed_tokens = computed + n
            self.held[rid] = math.ceil(r.num_computed_tokens / self.block_size)
            if 13092 - sum(self.held.values()) < 1024:
                self.prefix = 0  # Evict the first block of B's cached prefix.
        return SimpleNamespace(num_scheduled_tokens=scheduled)

    _mars_schedule = schedule


class SaturatedGate(prio_gate.PrioGateMixin, SaturatedKVBase):
    pass


class SaturatedMars(mars.MarsMixin, SaturatedKVBase):
    pass


@pytest.mark.parametrize('arm', [
    'req_sjf', 'v8_ord', 'v8', 'req_gate_ord_resid', 'v8_sprint2', 'v8_point',
    'v8_nocensor', 'v8_flatkm', 'mars', 'mars_engine_only',
])
def test_offload_saturated_kv_makes_progress(monkeypatch, arm):
    for flag in ('V8', 'ALL_WAITING', 'ORDER_WAITING'):
        monkeypatch.setenv('AIOLOS_' + flag, '1')
    monkeypatch.setenv('AIOLOS_GATE_OFF', '1' if arm in ('req_sjf', 'v8_ord') else '0')
    monkeypatch.setenv('AIOLOS_V8_RULE', 'sprint2' if arm == 'v8_sprint2' else 'horizon')
    monkeypatch.setenv('AIOLOS_V8_ESTIMATOR', {'v8_point': 'point', 'v8_nocensor': 'nocensor',
                                               'v8_flatkm': 'flatkm'}.get(arm, 'km'))
    monkeypatch.setenv('AIOLOS_V8_KV', '0')
    monkeypatch.setenv('AIOLOS_KV_DIAG', '0')
    cls = SaturatedMars if arm.startswith('mars') else SaturatedGate
    # Control: old B-first order (1728 < 2080) stalls with 1060 free blocks, B needs 1132.
    control = cls(arm)
    if control.priority_queue:
        control._mars_holds_waiting_kv = lambda r: False
    else:
        control._holds_waiting_kv = lambda r, promoted: False
    for _ in range(2):
        assert not control.schedule().num_scheduled_tokens

    s = cls(arm)
    expected = set(s.requests)
    # Once B's prefix is evicted, even 256-token MARS quanta must drain it.
    for step in range(100):
        scheduled = s.schedule().num_scheduled_tokens
        if step == 0:
            assert sum(scheduled.values()) == 8192 and 'B' not in scheduled
            if s.priority_queue:
                assert all(s.requests[rid].priority == -1 for rid in scheduled)
                assert s.requests['B'].priority == 0
        assert sum(scheduled.values()) > 0, (arm, step, s.held)
        # One output token per request: finish as soon as prefill produces its sample.
        for r in list(s.running):
            if r.num_computed_tokens == r.num_prompt_tokens:
                expected.remove(r.request_id)
                s.running.remove(r)
                s._free_request(r)
        if not expected:
            break
    assert not expected and not s.requests and not s.held and not s.finished_recving_kv_req_ids
    assert not s.running and not s.waiting and not s.skipped_waiting


def test_running_chunk_uses_actual_remaining_after_offload_miss(monkeypatch):
    gate = QueueGate(monkeypatch)
    gate.connector = object()
    req = request(32000, computed=8192, aiolos_new_tokens=96)
    assert gate._v8_view(req, True).remaining_prefill == 96
    assert gate._v8_view(req, False).remaining_prefill == 23808
    req.num_computed_tokens = 32001
    assert gate._v8_view(req, False).remaining_prefill == 0


@pytest.mark.parametrize('filename', SCRIPTS)
def test_resume_check_rejects_partial_or_invalid_jsonl(filename, arm_dir):
    script = (ROOT / 'cluster' / filename).read_text(encoding='utf-8')
    validate = script[script.index('arm_complete()'):script.index('capture_metrics()')]
    first = {'program_id': 'one', 'status': 'ok', 'events': []}
    second = {**first, 'program_id': 'two'}
    rows = {
        'valid': [first, second], 'short': [first], 'dup': [first, first],
        'extra': [first, second, first], 'failed': [first, {**second, 'status': 'failed'}],
        'invalid': [first, {**second, 'events': [{'type': 'invalid'}]}],
        'missing': [first, {'status': 'ok'}], 'empty_metrics': [first, second], 'bad_json': [first, second],
    }
    for arm, records in rows.items():
        content = ''.join(json.dumps(row) + '\n' for row in records)
        (arm_dir / f'{arm}.jsonl').write_text(content + ('{' if arm == 'bad_json' else ''), encoding='utf-8')
        (arm_dir / f'metrics-{arm}-after.prom').write_text('' if arm == 'empty_metrics' else '1', encoding='utf-8')
    setup = f'OUT={shlex.quote(arm_dir.as_posix())} PY={shlex.quote(Path(sys.executable).as_posix())} N=2\n'
    passed = run_bash(setup + validate + '\nfor ARM in ' + ' '.join(rows) + ' absent; do\n'
                      '  if arm_complete; then echo "$ARM"; fi\ndone')
    assert passed == ['valid']


@pytest.mark.parametrize('filename', SCRIPTS)
def test_runner_client_exit_and_health_protocol(filename, arm_dir):
    script = (ROOT / 'cluster' / filename).read_text(encoding='utf-8')
    assert all('curl -sf -m 5 ' in line for line in script.splitlines() if 'curl ' in line)
    assert 'retrieval_server not running' in script and 'SEARCH_PORT' in script.split('--search-url', 1)[1].splitlines()[0]
    assert 'rm -f "$PIDFILE"' in script
    # Exercise the arm loop only. The fake engine never starts a process or contacts a server.
    setup = f'OUT={shlex.quote(arm_dir.as_posix())}\n' + r'''
B=/unused CODE=/unused TAG=trial WL=api_agent MODEL=qwen MNAME=qwen TP=2 GPUS=0,1 GPU_UTIL=.88
PORT=8000 SEARCH_PORT=8300 N=1 SEED=61 RATE=.1 SHARE=.2 MLEN=65536
PIDFILE="$OUT/test.pid" PY=fake_client VLLM=unused BASE_ARGS=(serve)
unset DEADLINE_EPOCH FORCE_RERUN CLIENT_EXTRA
stop_engine() { echo STOP; }
stop_lhy_engine() { echo STOP; }
stop_own_engine() { echo STOP; }
has_other_user_gpu() { return 1; }
has_foreign_gpu_process() { return 1; }
check_handover_ready() { return 1; }
list_target_gpu_pids() { :; }
nohup() { :; }
sleep() { :; }
kill() {
  [[ $1 == -0 && $2 == "$ENGINE_PID" ]] || return 1
  [[ $MODE != dead || ! -f "$OUT/$ARM.jsonl" ]]
}
curl() {
  [[ $1 == -sf && $2 == -m && $3 == 5 ]] || return 1
  if [[ $4 == */health ]]; then
    [[ $MODE != unhealthy || ! -f "$OUT/$ARM.jsonl" ]]
  else
    echo metric
    [[ $MODE != partial || ! -f "$OUT/$ARM.jsonl" ]]
  fi
}
fake_client() {
  [[ $1 != - && ! -f "$OUT/metrics-$ARM-failed.prom" && ! -f "$OUT/metrics-$ARM-after.prom" ]] || return 1
  echo record > "$OUT/$ARM.jsonl"
  if [[ $ARM == fcfs ]]; then return "$RC"; fi
  return 0
}
run_arms() (
''' + script[script.index('arm_complete()'):] + '\n)\n'
    # Force every simulated arm to start with corrupt checkpoints, including stale failure metrics.
    cases = r'''
for spec in healthy:2 error:1 unhealthy:2 dead:0 partial:0; do
  MODE=${spec%:*} RC=${spec#*:} ARMS=(fcfs v8)
  for ARM in fcfs v8; do
    echo bad > "$OUT/$ARM.jsonl"
    echo bad > "$OUT/metrics-$ARM-after.prom"
    echo bad > "$OUT/metrics-$ARM-failed.prom"
  done
  result=0
  run_arms 2>&1 || result=$?
  echo "RESULT $MODE $result"
  if [[ $MODE == healthy ]]; then
    [[ -s "$OUT/metrics-fcfs-failed.prom" && ! -e "$OUT/metrics-fcfs-after.prom" ]]
    [[ -s "$OUT/metrics-v8-after.prom" && ! -e "$OUT/metrics-v8-failed.prom" ]]
  else
    [[ ! -e "$OUT/metrics-fcfs-after.prom" && ! -e "$OUT/metrics-fcfs-failed.prom" ]]
  fi
done
'''
    output = run_bash(setup + cases)
    abort = 1 if filename == 'ab_gate_v9.sh' else 97
    assert [line for line in output if line.startswith('RESULT')] == [
        'RESULT healthy 0', f'RESULT error {abort}', f'RESULT unhealthy {abort}',
        f'RESULT dead {abort}', f'RESULT partial {abort}']
    assert sum('[ANOMALY] ARM fcfs INCOMPLETE (rc=2)' in line for line in output) == 1
    assert sum('ARM v8 done' in line for line in output) == 1
    assert output.count('STOP') == 11


def test_a800_retrieval_code_inherits_queue_or_defaults_to_v10():
    script = (ROOT / 'cluster' / 'start_retrieval_a800.sh').read_text(encoding='utf-8')
    assignment = next(line for line in script.splitlines() if line.startswith('CODE='))
    assert run_bash('B=/branching\nunset CODE\n' + assignment + '\necho "$CODE"\n'
                    'export CODE=/custom\n' + assignment + '\necho "$CODE"') == ['/branching/code_v10', '/custom']
    assert '"$CODE/search/retrieval_server.py"' in script and '"$CODE/search/latency_cdfs.json"' in script


def test_mars_waiting_priority_ages_above_32k_to_prevent_starvation(monkeypatch):
    t_now = [1000.0]
    monkeypatch.setattr(mars.time, 'monotonic', lambda: t_now[0])

    class DummyMars(mars.MarsMixin):
        def __init__(self):
            self._init_mars()
            self.running = []
            self.waiting = []
            self.skipped_waiting = []
            self.requests = {}

        def _mars_schedule(self, throttle_prefills=False):
            return SimpleNamespace(num_scheduled_tokens={})

    s = DummyMars()
    long_req = request(36000, rid='swe36k')
    s.waiting.append(long_req)
    s.requests['swe36k'] = long_req

    # Initial arrival: >32768 -> Q4 (priority 3)
    s.schedule()
    assert long_req.priority == 3
    # After 30s -> Q3 (2), 60s -> Q2 (1), 90s -> Q1 (0)
    for dt, expect in [(30.5, 2), (60.5, 1), (90.5, 0), (300.0, 0)]:
        t_now[0] = 1000.0 + dt
        s.schedule()
        assert long_req.priority == expect

