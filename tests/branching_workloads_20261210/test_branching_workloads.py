"""Unit tests for experiments/branching_workloads_20261210 (stdlib only: run locally or on a GPU host).

  python -m unittest discover -s tests/branching_workloads_20261210 -v
"""
import asyncio
import itertools
import importlib.util
import json
import math
import random
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / 'experiments' / 'branching_workloads_20261210'
for sub in ('search', 'workloads', 'builder', 'prefill_phase', 'engine_hook', 'placement', 'analysis'):
    sys.path.insert(0, str(ROOT / sub))

from bm25 import BM25Index  # noqa: E402
from latency import EmpiricalCDF, LatencyModel  # noqa: E402
from dag_record import ProgramRecord, validate, shape  # noqa: E402
import agents  # noqa: E402
import controlled_dag_builder as cb  # noqa: E402


class FakeLLM:
    """Same signature and recording as clients.LLMClient; deterministic replies keyed on the request."""

    def __init__(self, gold='Paris'):
        self.gold = gold

    async def chat(self, rec, messages, max_tokens, parents, prefix_of=None, branch=None, group=None,
                   kind='llm', node_id=None, json_mode=False, extra=None):
        node = rec.add_node(node_id=node_id or rec.new_id('L'), kind=kind, parents=parents,
                            join='and' if len(parents) > 1 else None, branch=branch, group=group,
                            prefix_of=prefix_of, max_tokens=max_tokens, start_s=rec.now())
        await asyncio.sleep(0)
        last = messages[-1]['content']
        if 'subquestions' in last:
            out = json.dumps({'subquestions': ['capital?', 'history?', 'population?', 'rivers?']})
        elif '"query"' in last:
            out = json.dumps({'query': 'france capital'})
        elif '"read"' in last:
            out = json.dumps({'read': ['d1']})
        elif 'next_query' in last:
            out = 'notes ' + json.dumps({'done': True})
        elif '"answer"' in last:
            out = json.dumps({'answer': self.gold if (branch or '').endswith('c1') else 'Lyon'})
        else:
            out = 'summary text'
        node.update(end_s=rec.now(), prompt_tokens=sum(len(m['content'].split()) for m in messages),
                    output_tokens=len(out.split()), cached_tokens=0)
        return out, node


class FakeSearch:
    async def search(self, rec, query, parents, k=5, branch=None, group=None):
        node = rec.add_node(node_id=rec.new_id('T'), kind='tool', tool='search', parents=parents, branch=branch,
                            group=group, start_s=rec.now())
        res = [{'doc_id': f'd{i}', 'title': f't{i}', 'snippet': 'paris is the capital'} for i in range(k)]
        node.update(end_s=rec.now(), injected_s=0.0, obs_words=10 * k)
        return res, 'results', node

    async def fetch(self, rec, doc_ids, parents, max_words, branch=None, group=None):
        node = rec.add_node(node_id=rec.new_id('T'), kind='tool', tool='fetch', parents=parents, branch=branch,
                            group=group, start_s=rec.now())
        node.update(end_s=rec.now(), injected_s=0.0, obs_words=max_words)
        return 'word ' * 50, node


class TestSearch(unittest.TestCase):
    def test_bm25_ranks_relevant_doc_first_and_roundtrips(self):
        docs = [{'id': 'a', 'title': 'Paris', 'text': 'Paris is the capital of France on the Seine river.'},
                {'id': 'b', 'title': 'Berlin', 'text': 'Berlin is the capital of Germany.'},
                {'id': 'c', 'title': 'Seine', 'text': 'The Seine flows through Paris.'}]
        idx = BM25Index().build(docs)
        self.assertEqual(idx.search('capital of France', 2)[0][0], 'a')
        self.assertEqual(idx.search('Germany', 1)[0][0], 'b')
        with tempfile.TemporaryDirectory() as d:
            idx.save(Path(d) / 'i.pkl')
            self.assertEqual(BM25Index.load(Path(d) / 'i.pkl').search('Seine river', 3), idx.search('Seine river', 3))

    def test_latency_is_deterministic_and_follows_cdf(self):
        m = LatencyModel({'fi_tool': EmpiricalCDF([1, 2, 3, 4, 100])}, {'search': 'fi_tool'}, seed=3)
        a = m.sample('search', 'p1', 'n1')
        self.assertEqual(a, m.sample('search', 'p1', 'n1'))
        xs = [m.sample('search', 'p', f'n{i}') for i in range(2000)]
        self.assertTrue(all(1 <= x <= 100 for x in xs))
        self.assertAlmostEqual(sorted(xs)[1000], 3.0, delta=0.6)

    def test_repository_cdfs_load(self):
        m = LatencyModel.load(ROOT / 'search' / 'latency_cdfs.json')
        s = m.cdfs['fi_tool'].summary()
        self.assertTrue(1.0 < s['p50'] < 3.0 and 10 < s['p90'] < 30)


class TestBuilder(unittest.TestCase):
    def setUp(self):
        self.lat = LatencyModel.load(ROOT / 'search' / 'latency_cdfs.json')

    def test_fork_join_has_and_join_over_all_branches(self):
        nodes, events = cb.fork_join('p', cb.Sampler(random.Random(1)), self.lat, cb.DEFAULTS)
        prog = {'nodes': nodes, 'events': events}
        self.assertEqual(validate(prog), [])
        synth = nodes[-1]
        width = len(events[0]['nodes'])
        self.assertEqual(synth['join'], 'and')
        self.assertEqual(len(synth['parents']), width)
        obs = [n['obs_tokens'] for n in nodes if n.get('tool') == 'fetch']
        self.assertTrue(all(4000 <= o <= 32000 for o in obs))

    def test_or_tree_collapses_and_prunes_losers(self):
        found = False
        for seed in range(20):
            rng = random.Random(seed)
            nodes, events = cb.or_tree('p', cb.Sampler(rng), self.lat, {**cb.DEFAULTS, 'pass_p': 0.5}, rng)
            self.assertEqual(validate({'nodes': nodes, 'events': events}), [])
            col = [e for e in events if e['type'] == 'collapse']
            if col:
                found = True
                g = col[0]['group']
                pruned = [n for n in nodes if n.get('group') == g and n['status'] == 'pruned']
                self.assertTrue(pruned)
        self.assertTrue(found)

    def test_build_mix_is_valid(self):
        progs = cb.build(30, {'fork_join': 1, 'or_tree': 1, 'tool_caller': 1}, 1, self.lat, cb.DEFAULTS)
        self.assertEqual(len(progs), 30)
        self.assertEqual({p['workload'] for p in progs}, {'fork_join', 'or_tree', 'tool_caller'})


class TestAgents(unittest.TestCase):
    def test_deep_research_records_fork_and_and_join(self):
        rec = ProgramRecord('dr', 'deep_research')
        q = {'qid': 'q', 'question': 'What is the capital of France?', 'answer': 'Paris'}
        asyncio.run(agents.deep_research(q, FakeLLM(), FakeSearch(), rec, random.Random(1),
                                         {'min_branches': 3, 'max_branches': 8, 'rounds': (1, 2),
                                          'obs_words': (3000, 4000)}))
        prog = rec.to_json()
        self.assertEqual(validate(prog), [])
        fork = [e for e in prog['events'] if e['type'] == 'fork'][0]
        self.assertEqual(len(fork['nodes']), 4)
        synth = prog['nodes'][-1]
        self.assertEqual((synth['join'], len(synth['parents'])), ('and', 4))
        self.assertTrue(all(n['new_tokens'] >= 0 for n in prog['nodes'] if n['kind'] == 'llm'))
        self.assertEqual(shape(prog)['max_width'], 4)

    def test_deep_research_large_fetch_and_evidence_synthesis(self):
        rec = ProgramRecord('dr', 'deep_research')
        cfg = {'min_branches': 8, 'max_branches': 8, 'rounds': (1, 1), 'obs_words': (16000, 24000),
               'search_k': 24, 'fetch_docs': 24, 'final_doc_words': (16000, 24000)}
        rec.cfg = cfg
        fetched = []

        class Spy(FakeSearch):
            async def fetch(self, rec, doc_ids, parents, max_words, branch=None, group=None):
                fetched.append((len(doc_ids), max_words, branch))
                return await super().fetch(rec, doc_ids, parents, max_words, branch, group)

        q = {'qid': 'q', 'question': 'What is the capital of France?', 'answer': 'Paris'}
        asyncio.run(agents.deep_research(q, FakeLLM(), Spy(), rec, random.Random(1), cfg))
        prog = rec.to_json()
        self.assertEqual(validate(prog), [])
        self.assertEqual(shape(prog)['max_width'], 8)
        self.assertEqual(len(fetched), 9)                    # 8 branch fetches + 1 final evidence re-read
        self.assertTrue(all(n == 24 and 16000 <= w <= 24000 for n, w, _ in fetched))   # no 8-doc truncation
        self.assertIsNone(fetched[-1][2])                    # final re-read is on the trunk, after the join
        join = [n for n in prog['nodes'] if len(n['parents']) == 8]
        self.assertEqual(len(join), 1)                       # AND-join over all 8 branches is kept

    def test_tree_search_or_collapse_on_first_pass(self):
        rec = ProgramRecord('ts', 'tree_search')
        q = {'qid': 'q', 'question': 'What is the capital of France?', 'answer': 'Paris'}
        ans = asyncio.run(agents.tree_search(q, FakeLLM(), FakeSearch(), lambda p, n: 0.0, rec, random.Random(2),
                                             {'width': (3, 3), 'max_depth': 2, 'obs_words': (100, 200), 'pass_f1': 0.5}))
        prog = rec.to_json()
        self.assertEqual(ans, 'Paris')
        self.assertEqual(validate(prog), [])
        self.assertEqual(sum(e['type'] == 'collapse' for e in prog['events']), 1)

    def test_f1(self):
        self.assertEqual(agents.f1('The Paris', 'paris'), 1.0)
        self.assertEqual(agents.f1('Lyon', 'Paris'), 0.0)


class TestDagSimulator(unittest.TestCase):
    def test_gate_variants_complete_all_programs(self):
        from dag_iteration_sim import gen_workload, simulate, MODELS
        progs = gen_workload(random.Random(1), 120, {'hp': 0.1, 'dag': 0.02, 'lp': 0.01}, 16000, 30, 8000, 0.4,
                             MODELS['qwen30b_a3b_tp2'])
        for kw in ({'policy': 'fcfs'}, {'policy': 'proxy_prio'}, {'policy': 'gate', 'guard': True, 'prio_mode': 'cp'}):
            r = simulate('qwen30b_a3b_tp2', progs=progs, **kw)
            self.assertTrue(all(p.done > 0 for p in progs), kw)
            self.assertGreater(r['all'], 0)



class TestPrioGate(unittest.TestCase):
    """engine_hook/prio_gate.py: sprint2 rule, decode-only step timing, cached-prefix accounting, cleanup."""

    def test_sprint2_rule(self):
        from prio_gate import View, gate_decision
        spt, step = 1 / 6000, 0.03
        big = View('v', 5.0, 32000, 0)                       # Tp = 5.33 s
        two_short = [View('h1', 1.0, 0, 20), View('h2', 2.0, 0, 30)]        # Td = 0.6, 0.9 s < Tp
        self.assertEqual(gate_decision([big], two_short, step, spt), {'v'})
        long_only = [View('h', 1.0, 0, 400)]                # Td = 12 s > Tp: not in H_s -> no pause
        self.assertEqual(gate_decision([big], long_only, step, spt), set())
        # a long higher-priority decoder must not mask the short ones (the 'sprint' bug)
        self.assertEqual(gate_decision([big], two_short + long_only, step, spt), {'v'})
        lower = [View('l', 9.0, 0, 20)]                      # lower priority decoder: never protects
        self.assertEqual(gate_decision([big], lower, step, spt), set())
        small = View('s', 5.0, 60, 0)                        # Tp = 10 ms < every Td -> H_s empty
        self.assertEqual(gate_decision([small], two_short, step, spt), set())
        self.assertEqual(gate_decision([View('u', None, 32000, 0)], two_short, step, spt), set())
        # |H_s| * Tp > max Td must hold: one decoder with Td just under Tp -> 1 * Tp > Td holds; check boundary
        edge = [View('h', 1.0, 0, 177)]                      # Td = 5.31 s < Tp = 5.33 s -> pause
        self.assertEqual(gate_decision([big], edge, step, spt), {'v'})

    def test_sprint2_unit_count_is_vacuous(self):
        from prio_gate import View, gate_decision
        spt, step = 1 / 6000, 0.03
        big = View('v', 5.0, 32000, 0, prog='P')               # Tp = 5.33 s
        one = [View('a', 1.0, 0, 170, prog='A')]                 # Td = 5.1 s < Tp
        sib = [View(f'b{i}', 1.0, 0, 170, prog='A') for i in range(8)]
        for dec in (one, sib, [View('a', 1.0, 0, 170)]):         # 1 unit already satisfies 1*Tp > Td < Tp
            self.assertEqual(gate_decision([big], dec, step, spt, rule='sprint2'), {'v'})

    def test_horizon_rule_counts_distinct_programs(self):
        from prio_gate import View, gate_decision
        spt, step = 1 / 6000, 0.03
        v_req = View('v', 5.0, 12000, 0)                         # Tp = 2.0 s, program-blind
        v_prog = View('v', 5.0, 12000, 0, prog='P')
        # 8 sibling branch decodes, Td = 6 s each (> Tp): sprint2 ignores them
        raw = [View(f'b{i}', 1.0, 0, 200) for i in range(8)]
        sib = [View(f'b{i}', 1.0, 0, 200, prog='A') for i in range(8)]
        self.assertEqual(gate_decision([v_req], raw, step, spt, rule='sprint2'), set())
        # request-level horizon: 8 requests * 2 s = 16 > 6 -> pause
        self.assertEqual(gate_decision([v_req], raw, step, spt, rule='horizon'), {'v'})
        # program-level horizon: they finish ONE program: 1 * 2 s < 6 s -> no pause
        self.assertEqual(gate_decision([v_prog], sib, step, spt, rule='horizon'), set())
        # 4 distinct programs finishing by 6 s: 4 * 2 > 6 -> pause
        four = [View(f'c{i}', 1.0, 0, 200, prog=f'A{i}') for i in range(4)]
        self.assertEqual(gate_decision([v_prog], four, step, spt, rule='horizon'), {'v'})
        three = four[:3]                                        # 3 * 2 = 6, not > 6
        self.assertEqual(gate_decision([v_prog], three, step, spt, rule='horizon'), set())
        # horizon picks the best k: one short decoder (Td < Tp) suffices regardless of long ones behind it
        mixed = [View('s', 1.0, 0, 20, prog='S')] + sib
        self.assertEqual(gate_decision([v_prog], mixed, step, spt, rule='horizon'), {'v'})
        # a program never pauses its own prefill for its own decoders (sprint2 and horizon)
        own = [View(f'o{i}', 1.0, 0, 20, prog='P') for i in range(8)]
        for rule in ('sprint2', 'horizon'):
            self.assertEqual(gate_decision([v_prog], own, step, spt, rule=rule), set())
        # program-blind views: no exclusion (request-level gate cannot know)
        self.assertEqual(gate_decision([v_req], [View('o', 1.0, 0, 20)], step, spt, rule='sprint2'), {'v'})

    def test_do_no_harm_guard(self):
        from prio_gate import View, gate_decision
        spt, step = 1 / 6000, 0.03
        big = View('v', 5.0, 32000, 0)
        dec = [View('h1', 1.0, 0, 20), View('h2', 2.0, 0, 30)]
        self.assertEqual(gate_decision([big], dec, step, spt, kv_usage=0.3, kv_min=0.5, rank_margin=2.0), set())
        self.assertEqual(gate_decision([big], dec, step, spt, kv_usage=0.8, kv_min=0.5, rank_margin=2.0), {'v'})
        near = [View('h', 4.0, 0, 20)]                   # 4.0 vs 5.0: within margin 2 -> treated as a peer
        self.assertEqual(gate_decision([big], near, step, spt, kv_usage=0.8, kv_min=0.5, rank_margin=2.0), set())

    def test_prefill_steps_do_not_poison_step_time(self):
        from prio_gate import StepTimer
        t = StepTimer(0.025, 0.2)
        now = 100.0
        for _ in range(20):                                   # decode-only steps of 25 ms
            t.tick(now); t.record({'a': 1, 'b': 1}); now += 0.025
        t.tick(now); t.record({'a': 1, 'p': 8000}); now += 1.5    # a 1.5 s prefill-chunk step
        t.tick(now); t.record({'a': 1}); now += 0.025
        t.tick(now)
        self.assertAlmostEqual(t.step_s, 0.025, places=3)
        t2 = StepTimer(0.025, 0.2)                            # a stalled gap above the cap is ignored too
        t2.tick(0.0); t2.record({'a': 1}); t2.tick(3.0)
        self.assertAlmostEqual(t2.step_s, 0.025, places=6)

    def test_cached_prefix_subtracted_for_waiting(self):
        from prio_gate import remaining_prefill
        self.assertEqual(remaining_prefill(40000, 0, 39500, None), 500)       # 95%-cached follow-up call
        self.assertEqual(remaining_prefill(40000, 0, 0, 600), 600)            # CPU-tier hit known only via hint
        self.assertEqual(remaining_prefill(40000, 32000, 0, None), 8000)      # running chunked prefill
        self.assertEqual(remaining_prefill(40000, 0, 0, None), 40000)         # genuinely new

    def _sched(self):
        import prio_gate

        class Req:
            def __init__(self, rid, prompt, computed, out, rank, pred, new=None):
                self.request_id, self.num_prompt_tokens, self.num_computed_tokens = rid, prompt, computed
                self.num_output_tokens, self.num_tokens, self.block_hashes = out, prompt + out, []
                x = {'aiolos_rank': rank, 'aiolos_pred_out': pred}
                if new is not None:
                    x['aiolos_new_tokens'] = new
                self.sampling_params = type('SP', (), {'extra_args': x})()

        class Queue(list):
            def remove_requests(self, rs):
                for r in rs:
                    self.remove(r)

            def prepend_request(self, r):
                self.insert(0, r)

        class Out:
            def __init__(self, n):
                self.num_scheduled_tokens = n

        seen = {}

        class DummyBase:                                    # stands in for vllm's Scheduler
            def schedule(self, throttle_prefills=False):
                seen['running'] = [r.request_id for r in self.running]
                seen['waiting'] = [r.request_id for r in self.waiting]
                return Out({r.request_id: 1 for r in self.running})

            def _free_request(self, request, delay_free_blocks=False):
                seen['freed'] = request.request_id
                return None, None

        class Gate(prio_gate.PrioGateMixin, DummyBase):
            pass

        s = Gate()
        s._init_gate()
        s._cached_tokens = lambda req: 39500 if req.request_id == 'cached' else 0
        return s, Req, Queue, seen

    def test_schedule_withholds_and_restores(self):
        s, Req, Queue, seen = self._sched()
        s.running = [Req('d1', 2000, 2000, 5, 1.0, 20), Req('pf', 40000, 8000, 0, 5.0, 100),
                     Req('d2', 2000, 2000, 5, 2.0, 25)]
        s.waiting = Queue([Req('cached', 40000, 0, 0, 6.0, 50), Req('new', 30000, 0, 0, 7.0, 50)])
        s.schedule()
        self.assertEqual(seen['running'], ['d1', 'd2'])            # big running prefill withheld
        self.assertEqual(seen['waiting'], ['cached'])              # 500-token cached call NOT gated; 'new' gated
        self.assertEqual([r.request_id for r in s.running], ['d1', 'pf', 'd2'])   # original order restored
        self.assertEqual([r.request_id for r in s.waiting], ['new', 'cached'])
        self.assertIn('pf', s._paused_s)

    def test_default_scheduler_is_async_when_vllm_present(self):
        try:
            from vllm.v1.core.sched.async_scheduler import AsyncScheduler
        except ImportError:
            self.skipTest('vLLM not installed')
        import prio_gate
        self.assertTrue(issubclass(prio_gate.PrioGateScheduler, AsyncScheduler))
        self.assertFalse(issubclass(prio_gate.PrioGateSchedulerSync, AsyncScheduler))

    def test_held_running_requests_keep_their_slots(self):
        s, Req, Queue, seen = self._sched()
        s.max_num_running_reqs = 4
        caps = []
        base_schedule = type(s).__mro__[2].schedule

        def spy(self_, throttle_prefills=False):
            caps.append(self_.max_num_running_reqs)
            return base_schedule(self_, throttle_prefills)
        type(s).__mro__[2].schedule = spy
        try:
            s.running = [Req('d1', 2000, 2000, 5, 1.0, 20), Req('pf', 40000, 8000, 0, 5.0, 100),
                         Req('d2', 2000, 2000, 5, 2.0, 25)]
            s.waiting = Queue([])
            s.schedule()
        finally:
            type(s).__mro__[2].schedule = base_schedule
        self.assertEqual(seen['running'], ['d1', 'd2'])       # pf held
        self.assertEqual(caps, [3])                            # admission cap lowered by the held request ...
        self.assertEqual(s.max_num_running_reqs, 4)            # ... and restored

    def test_pause_budget_rule(self):
        from prio_gate import View, gate_decision
        spt, step = 1 / 6000, 0.03
        v = View('v', 5.0, 12000, 0, prog='P')                  # Tp = 2 s
        dec = [View(f'd{i}', 1.0, 0, 20, prog=f'A{i}') for i in range(3)]   # Td = 0.6 s, 3 programs -> 6 > 0.6
        self.assertEqual(gate_decision([v], dec, step, spt, rule='horizon', budget={}), {'v'})
        self.assertEqual(gate_decision([v], dec, step, spt, rule='horizon', budget={'P': 5.0}), {'v'})  # 6 > 5.6
        self.assertEqual(gate_decision([v], dec, step, spt, rule='horizon', budget={'P': 5.5}), set())  # 6 < 6.1
        # under sprint2 the count is no longer vacuous once a budget is charged
        self.assertEqual(gate_decision([v], dec[:1], step, spt, rule='sprint2', budget={'P': 1.5}), set())  # 2 < 2.1
        self.assertEqual(gate_decision([v], dec, step, spt, rule='sprint2', budget={'P': 1.5}), {'v'})      # 6 > 2.1
        # program-blind: the account is per request, a new call of the same program starts at 0
        w = View('w2', 5.0, 12000, 0)
        self.assertEqual(gate_decision([w], dec, step, spt, rule='horizon', budget={'r:w1': 99.0}), {'w2'})

    def test_wall_clock_pause_is_charged_once_per_program(self):
        import prio_gate
        s, Req, Queue, seen = self._sched()
        s._budget_on = True
        clock = [100.0]
        prio_gate.time.monotonic, real = (lambda: clock[0]), prio_gate.time.monotonic
        try:
            s._last_t = clock[0]
            b1, b2 = Req('b1', 30000, 0, 0, 7.0, 50), Req('b2', 30000, 0, 0, 7.0, 50)
            for r in (b1, b2):
                r.sampling_params.extra_args['aiolos_prog_id'] = 'P'
            s.running = [Req('d1', 2000, 2000, 5, 1.0, 20)]
            s.waiting = Queue([b1, b2])
            s.schedule()
            self.assertEqual(s._last_gated_units, {'P'})
            clock[0] += 0.25
            s.schedule()
            self.assertAlmostEqual(s._unit_paused['P'], 0.25)      # two paused branches, one program: 0.25 not 0.5
            self.assertAlmostEqual(s._stats['paused_wall_s_total'], 0.5)
            clock[0] += 5.0                                         # long idle gap is capped at 1 s
            s.schedule()
            self.assertAlmostEqual(s._unit_paused['P'], 1.25)
        finally:
            prio_gate.time.monotonic = real

    def test_step_time_comes_from_batch_model_not_schedule_gaps(self):
        s, Req, Queue, seen = self._sched()
        self.assertAlmostEqual(s.step_model(1), 0.0079 + 0.00093, places=6)
        self.assertAlmostEqual(s.step_model(16), 0.0079 + 16 * 0.00093, places=6)    # ~22.8 ms (probe: 22.7 ms)
        s.running = [Req('d1', 2000, 2000, 5, 1.0, 20), Req('pf', 40000, 8000, 0, 5.0, 100)]
        s.waiting = Queue([])
        for _ in range(50):                       # back-to-back schedule() calls (sub-ms gaps) must not shrink Td
            s.schedule()
        self.assertAlmostEqual(s._step_s, s.step_model(1), places=9)

    def test_finished_requests_are_forgotten(self):
        s, Req, Queue, seen = self._sched()
        s.running = [Req('d1', 2000, 2000, 5, 1.0, 20), Req('pf', 40000, 8000, 0, 5.0, 100)]
        s.waiting = Queue([])
        s.schedule()
        self.assertIn('pf', s._paused_s)
        s._free_request(s.running[1])
        self.assertNotIn('pf', s._paused_s)
        self.assertEqual(seen['freed'], 'pf')                 # base _free_request still called


class TestOnlinePredictor(unittest.TestCase):
    def test_learns_output_length_by_structure_without_labels(self):
        from online_predictor import OnlinePredictor
        pr = OnlinePredictor(min_n=3)
        for i in range(30):                          # JSON actions ~20 tokens, free-form summaries ~200 tokens
            pid = f'p{i}'
            pr.predict(pid, True, 500); pr.observe_call(pid, 20)
            pr.predict(pid, False, 8000); pr.observe_call(pid, 200)
            pr.observe_program_end(pid)
        _, out_json = pr.predict('new1', True, 500)
        _, out_free = pr.predict('new2', False, 8000)
        self.assertTrue(15 <= out_json <= 40, out_json)
        self.assertTrue(150 <= out_free <= 400, out_free)

    def test_cold_start_rank_is_attained_work_then_learned_remaining(self):
        from online_predictor import OnlinePredictor
        pr = OnlinePredictor(s_per_tok=1e-4, decode_s=0.02, min_n=3)
        r0, _ = pr.predict('a', True, 1000)
        self.assertAlmostEqual(r0, 1000 * 1e-4 + 64 * 0.02, places=6)   # no history: own predicted work only
        for i in range(10):                              # programs of 4 identical calls
            pid = f'q{i}'
            for _ in range(4):
                pr.predict(pid, True, 1000); pr.observe_call(pid, 50)
            pr.observe_program_end(pid)
        young, _ = pr.predict('y', True, 1000)           # depth 0: 4 calls left
        old = 'o'
        for _ in range(3):
            pr.predict(old, True, 1000); pr.observe_call(old, 50)
        late, _ = pr.predict(old, True, 1000)            # depth 3: last call
        self.assertLess(late, young)
        self.assertAlmostEqual(late, 1000 * 1e-4 + 50 * 0.02, places=6)


class TestForkJoinPredictorState(unittest.TestCase):
    def test_parallel_branches_are_all_observed(self):
        from online_predictor import OnlinePredictor
        pr = OnlinePredictor(s_per_tok=1e-4, decode_s=0.02, min_n=3)
        for b in range(8):                                   # 8 branch calls in flight at once
            pr.predict('dr', False, 1000, call_id=f'L{b}')
        for b in range(8):
            pr.observe_call('dr', 50, call_id=f'L{b}')
        st = pr.prog['dr']
        self.assertEqual(st['depth'], 8)                     # old single-slot code: 1
        self.assertAlmostEqual(pr.attained('dr'), 8 * (1000 * 1e-4 + 50 * 0.02))
        pr.observe_call('dr', 50, call_id='never-sent')      # unknown call: ignored
        self.assertEqual(st['depth'], 8)

    def test_progress_protection_needs_program_state(self):
        from prio_gate import View, gate_decision
        spt, step = 1 / 6000, 0.03
        dec = [View('d', 1.0, 0, 20, prog='A')]
        early = View('v', 5.0, 12000, 0, prog='P', attained=1.0)     # 1 s done, 5 s left
        late = View('w', 5.0, 12000, 0, prog='Q', attained=6.0)      # past midpoint
        blind = View('u', 5.0, 12000, 0)                              # no program state
        got = gate_decision([early, late, blind], dec, step, spt, rule='horizon', protect_progress=True)
        self.assertEqual(got, {'v', 'u'})
        self.assertEqual(gate_decision([late], dec, step, spt, rule='horizon'), {'w'})   # off: paused


class TestRequestPredictor(unittest.TestCase):
    def test_program_blind(self):
        import inspect
        from online_predictor import RequestPredictor
        pr = RequestPredictor(s_per_tok=1e-4, decode_s=0.02, min_n=3)
        self.assertNotIn('program_id', inspect.signature(pr.predict).parameters)
        self.assertNotIn('program_id', inspect.signature(pr.observe).parameters)
        r0, o0 = pr.predict(True, 1000)
        self.assertAlmostEqual(r0, 1000 * 1e-4 + 64 * 0.02, places=6)
        for _ in range(5):
            pr.observe(True, 1000, 20); pr.observe(False, 8000, 300)
        _, oj = pr.predict(True, 1000)
        _, of = pr.predict(False, 8000)
        self.assertAlmostEqual(oj, 25.0, places=3)           # exp(log 20) * 1.25
        self.assertAlmostEqual(of, 375.0, places=3)
        # identical (structured, new_tokens) -> identical rank no matter which program or how deep it is
        self.assertEqual(pr.predict(True, 1000), pr.predict(True, 1000))
        self.assertFalse(any(hasattr(pr, a) for a in ('progs', 'depth', 'cum_new', 'last_out', 'work')))

    def test_request_xargs_carry_no_program_state(self):
        import run_workload as rw
        from online_predictor import RequestPredictor
        rw.REQ_PREDICTOR = RequestPredictor()
        rec = ProgramRecord('tool_caller-1-q', 'tool_caller')
        x = rw.request_xargs(rec, {'structured': True}, [{'role': 'user', 'content': 'hi'}], 64)
        # per-request observables only (structured = the call's own JSON-mode flag), no program id / history
        self.assertEqual(set(x), {'aiolos_rank', 'aiolos_pred_out', 'aiolos_new_tokens', 'aiolos_structured'})
        rw.PREDICTOR = __import__('online_predictor').OnlinePredictor()
        y = rw.online_xargs(rec, {'structured': True}, [{'role': 'user', 'content': 'hi'}], 64)
        self.assertEqual(y['aiolos_prog_id'], 'tool_caller-1-q')


class TestNewTokensHint(unittest.TestCase):
    def test_hint_counts_words_after_common_prefix_even_when_context_shrinks(self):
        import run_workload as rw
        rec = ProgramRecord('ingest-0-q', 'ingest')
        sys_m = {'role': 'system', 'content': 'sys ' * 10}
        task = {'role': 'user', 'content': 'task ' * 10}
        n1 = rec.add_node(node_id='L0', kind='llm', parents=[], start_s=0.0)
        h1 = rw._new_tokens(rec, n1, [sys_m, task, {'role': 'user', 'content': 'doc ' * 15000}])
        self.assertEqual(h1, int(1.33 * 15020))
        # step 2: docs of step 1 dropped, 10k new words of docs -> prompt is SHORTER than step 1's
        n2 = rec.add_node(node_id='L1', kind='llm', parents=['L0'], start_s=1.0, prefix_of='L0')
        msgs2 = [sys_m, task, {'role': 'user', 'content': '(documents read)'},
                 {'role': 'assistant', 'content': 'summary ' * 150}, {'role': 'user', 'content': 'doc2 ' * 10000}]
        h2 = rw._new_tokens(rec, n2, msgs2)
        self.assertEqual(h2, int(1.33 * (2 + 150 + 10000)))   # the old length-difference hint returned 0 here


class TestClampMaxTokens(unittest.TestCase):
    def test_parses_vllm_context_errors(self):
        from clients import clamp_max_tokens
        tok = ("This model's maximum context length is 40960 tokens. However, you requested 4096 output tokens and "
               "your prompt contains 37500 input tokens, for a total of 41596 tokens.")
        self.assertEqual(clamp_max_tokens(tok, 4096), 40960 - 37500 - 1)
        atl = tok.replace('contains 37500', 'contains at least 36865')
        self.assertEqual(clamp_max_tokens(atl, 4096), 2048)     # truncated count: halve (was -2 tokens per retry)
        chars = ("This model's maximum context length is 40960 tokens. However, you requested 4096 output tokens and "
                 "your prompt contains 200000 characters (more than ...)")
        self.assertEqual(clamp_max_tokens(chars, 4096), 2048)
        self.assertIsNone(clamp_max_tokens(tok.replace('37500', '40955'), 4096))   # prompt alone does not fit
        self.assertIsNone(clamp_max_tokens('{"error": "invalid json schema"}', 4096))


class TestPairedSeeds(unittest.TestCase):
    def test_pairs_by_program_and_skips_failures(self):
        import paired_seeds as ps
        with tempfile.TemporaryDirectory() as d:
            def w(arm, rows):
                with open(Path(d) / f'{arm}.jsonl', 'w') as f:
                    for pid, wl, end, st in rows:
                        f.write(json.dumps({'program_id': pid, 'workload': wl, 'arrival_s': 0.0, 'end_s': end,
                                            'status': st}) + '\n')
            w('a', [('p1', 'x', 10, 'ok'), ('p2', 'y', 20, 'ok'), ('p3', 'x', 30, 'ok')])
            w('b', [('p1', 'x', 9, 'ok'), ('p2', 'y', 18, 'ok'), ('p3', 'x', 1, 'failed')])
            rows = ps.paired(Path(d), 'a', 'b')
            self.assertEqual(len(rows), 2)
            self.assertAlmostEqual(ps.rel(rows), 27 / 30 - 1)


class TestProgCpuPolicy(unittest.TestCase):
    @staticmethod
    def _pol(now, order='superseded'):
        import os
        import prog_cpu_policy as pcp
        os.environ['AIOLOS_CPU_POLICY_ORDER'] = order
        pol = pcp.ProgLifecyclePolicy(100, ttl_s=50.0, clock=lambda: now[0])
        del os.environ['AIOLOS_CPU_POLICY_ORDER']
        rid = itertools.count()

        def ctx(prog, branch=None, finished=(), req=None):
            return type('Ctx', (), {'req_id': req if req is not None else f'r{next(rid)}', 'kv_transfer_params':
                                    {'aiolos_prog_id': prog, 'aiolos_branch': branch,
                                     'aiolos_finished_progs': list(finished)}})()

        def store(keys, c):
            for k in keys:
                ch = pcp.ChunkStatus(len(pol.chunks)); ch.ref_cnt = 0
                pol.insert(k, ch)
            pol.touch(keys, c)
        return pol, ctx, store

    def test_dead_then_superseded_then_lru(self):
        now = [0.0]
        pol, ctx, store = self._pol(now)
        store(['a_sys', 'a_doc1'], ctx('A'))                 # ingest step 1: prefix + document
        store(['b1', 'b2'], ctx('B'))
        store(['d1'], ctx('D'))
        c = ctx('A')                                         # step 2: same prefix, document dropped
        pol.touch(['a_sys'], c)
        store(['a_doc2'], c)                                 # store-time touch of the same request: no re-scan
        self.assertIn('a_doc1', pol.junk)
        self.assertNotIn('a_sys', pol.junk)
        pol.touch(['b1', 'b2'], ctx('B', finished=['D']))   # D finished -> its blocks are junk too
        out = [k for k, _ in pol.evict(3, protected=set())]
        self.assertEqual(out[:2], ['a_doc1', 'd1'])          # junk first, oldest first
        self.assertEqual(out[2], 'a_sys')  # then LRU among live (B's re-read made b1, b2 the most recent)
        self.assertEqual(list(pol.live), ['a_doc2', 'b2', 'b1'])   # vLLM convention: a request's tail is older
        pol.touch(['zz'], ctx('B'))                          # B's next request has none of b1, b2: superseded
        self.assertEqual(set(pol.junk), {'b1', 'b2'})
        self.assertIsNone(pol.evict(99, set()))              # atomic failure
        self.assertEqual(set(pol.chunks), {'b1', 'b2', 'a_doc2'})
        # a block present in the request but not resident in the tier does not supersede anything
        c2 = ctx('A'); pol.touch(['a_sys', 'a_doc2', 'not_in_tier'], c2)
        self.assertNotIn('a_doc2', pol.junk)

    def test_branches_do_not_supersede_each_other_and_rereads_revive(self):
        now = [0.0]
        pol, ctx, store = self._pol(now)
        store(['plan'], ctx('P'))
        store(['plan', 'x0'], ctx('P', 'b0'))
        store(['plan', 'x1'], ctx('P', 'b1'))                # b1 does not contain x0: x0 is NOT superseded
        self.assertNotIn('x0', pol.junk)
        pol.touch(['plan'], ctx('P', 'b0'))                  # b0 moved on without x0 -> x0 superseded
        self.assertIn('x0', pol.junk)
        pol.touch(['plan', 'x0'], ctx('P', 'b0'))            # read again -> alive
        self.assertNotIn('x0', pol.junk)
        pol.mark_non_evictable('x1')
        self.assertNotIn('x1', pol.live)
        pol.mark_evictable('x1')
        self.assertIn('x1', pol.live)

    def test_ttl_and_dead_lru_order(self):
        now = [0.0]
        pol, ctx, store = self._pol(now, order='dead_lru')
        store(['a', 'a_doc'], ctx('A'))
        pol.touch(['a'], ctx('A'))
        self.assertNotIn('a_doc', pol.junk)                  # dead_lru: no superseded rule
        now[0] = 100.0
        store(['z'], ctx('Z'))                               # A idle > ttl -> dead
        self.assertEqual(set(pol.junk), {'a', 'a_doc'})

    def test_loads_through_vllm_factory_when_available(self):
        try:
            from vllm.v1.kv_offload.cpu.policies.factory import CachePolicyFactory
            from vllm.v1.kv_offload.cpu.policies.base import CachePolicy
        except ImportError:
            self.skipTest('vLLM not installed')
        cls = CachePolicyFactory.get_cache_policy_cls('ProgLifecyclePolicy', 'prog_cpu_policy')
        self.assertTrue(issubclass(cls, CachePolicy))
        cls(1000)

    def test_client_hints_piggyback_recent_finishes(self):
        import run_workload as rw
        rw.FINISHED[:] = [(time.monotonic() - 500, 'old'), (time.monotonic(), 'p9')]
        rec = ProgramRecord('p1', 'tool_caller')
        kv = rw.cpu_hints(rec, {'branch': 'b3'}, {'aiolos_rank': 3.5})
        self.assertEqual(kv, {'aiolos_prog_id': 'p1', 'aiolos_finished_progs': ['p9'], 'aiolos_branch': 'b3',
                              'aiolos_rank': 3.5})


class TestTrajectoryLock(unittest.TestCase):
    class Chatty(FakeLLM):
        """Opposite behaviour to FakeLLM (never 'done', different queries/read choices, random completion order)."""
        def __init__(self, seed):
            super().__init__()
            self.rng = random.Random(seed)

        async def chat(self, rec, messages, max_tokens, parents, prefix_of=None, branch=None, group=None,
                       kind='llm', node_id=None, json_mode=False, extra=None):
            await asyncio.sleep(self.rng.random() * 0.002)
            out, node = await super().chat(rec, messages, max_tokens, parents, prefix_of, branch, group, kind,
                                           node_id, json_mode, extra)
            last = messages[-1]['content']
            if 'next_query' in last:
                out = 'notes ' + json.dumps({'next_query': f'q{self.rng.random()}'})
            elif '"read"' in last:
                out = json.dumps({'read': ['d7', 'd3']})
            elif '"search"' in last and '"answer"' in last:
                out = json.dumps({'search': f'x{self.rng.random()}'})
            return out, node

    @staticmethod
    def _run(agent, llm, cfg):
        fetched = []

        class Spy(FakeSearch):
            async def search(self, rec, query, parents, k=5, branch=None, group=None):
                fetched.append(('search', branch, query, k))
                return await super().search(rec, query, parents, k, branch, group)

            async def fetch(self, rec, doc_ids, parents, max_words, branch=None, group=None):
                fetched.append(('fetch', branch, tuple(doc_ids), max_words))
                return await super().fetch(rec, doc_ids, parents, max_words, branch, group)

        rec = ProgramRecord('deep_research-3-q', 'deep_research')
        rec.cfg, rec.question = cfg, 'What is the capital of France?'
        q = {'qid': 'q', 'question': rec.question, 'answer': 'Paris'}
        asyncio.run(getattr(agents, agent)(q, llm, Spy(), rec, random.Random(5), cfg))
        prog = rec.to_json()
        shape_sig = sorted((n.get('branch') or '', n['kind'], n.get('tool') or '') for n in prog['nodes'])
        per_branch = {}
        for e in fetched:
            per_branch.setdefault(e[1], []).append(e)
        return validate(prog), shape_sig, per_branch

    def test_deep_research_shape_and_documents_are_fixed_by_the_seed(self):
        cfg = {'min_branches': 4, 'max_branches': 4, 'rounds': (1, 3), 'obs_words': (1000, 2000), 'search_k': 6,
               'fetch_docs': 3, 'final_doc_words': (1000, 2000), 'locked': True}
        e1, s1, f1 = self._run('deep_research', FakeLLM(), cfg)
        e2, s2, f2 = self._run('deep_research', self.Chatty(1), cfg)
        self.assertEqual((e1, e2), ([], []))
        self.assertEqual(s1, s2)                                  # identical DAG shape
        self.assertEqual(f1, f2)                                  # identical queries, documents, sizes per branch
        self.assertTrue(any(len(v) > 2 for v in f1.values()))    # 'done' replies did not stop branches early
        unlocked = {**cfg, 'locked': False}
        _, s3, _ = self._run('deep_research', FakeLLM(), unlocked)
        _, s4, _ = self._run('deep_research', self.Chatty(1), unlocked)
        self.assertNotEqual(s3, s4)                               # without the lock the LLM changes the DAG

    def test_tool_caller_steps_fixed(self):
        cfg = {'steps': (3, 6), 'locked': True}
        _, s1, f1 = self._run('tool_caller', FakeLLM(), cfg)     # FakeLLM answers immediately
        _, s2, f2 = self._run('tool_caller', self.Chatty(2), cfg)
        self.assertEqual((s1, f1), (s2, f2))

    def test_stable_keys_count_calls_per_branch(self):
        from clients import stable_key
        rec = ProgramRecord('p', 'deep_research')
        keys = [stable_key(rec, b, 'fetch') for b in ('b1', 'b0', 'b1', None)]
        self.assertEqual(keys, ['b1.fetch1', 'b0.fetch1', 'b1.fetch2', 'trunk.fetch1'])


class TestWaitingOrder(unittest.TestCase):
    def test_program_grouped_srpt_order(self):
        from prio_gate import order_waiting
        R = lambda rid, prog, rank: type('R', (), {'rid': rid, 'prog': prog, 'rank': rank})()
        q = [R('a1', 'A', 5.0), R('b1', 'B', 2.0), R('u', None, None), R('a2', 'A', 4.0), R('c1', None, 1.0),
             R('b2', 'B', 3.0)]
        out = [r.rid for r in order_waiting(q, lambda r: r.rank, lambda r: r.prog)]
        self.assertEqual(out, ['c1', 'b1', 'b2', 'a1', 'a2', 'u'])   # groups by best rank, FCFS inside, unranked last

    def test_scheduler_reorders_deque_waiting_queue(self):
        import collections
        import prio_gate
        t = TestPrioGate()
        s, Req, Queue, seen = t._sched()
        s._order_waiting = True

        class DQ(collections.deque):
            def remove_requests(self, rs):
                for r in rs:
                    self.remove(r)

            def prepend_request(self, r):
                self.appendleft(r)
        reqs = [Req('a1', 300, 0, 0, 5.0, 10), Req('b1', 300, 0, 0, 2.0, 10), Req('a2', 300, 0, 0, 5.0, 10)]
        for r, p in zip(reqs, 'ABA'):
            r.sampling_params.extra_args['aiolos_prog_id'] = p
        s.running, s.waiting = [], DQ(reqs)
        s.schedule()
        self.assertEqual(seen['waiting'], ['b1', 'a1', 'a2'])


class TestBaselines(unittest.TestCase):
    """engine_hook/baselines.py: vllm_cadence and Autellix (PLAS/ATLAS) logic on a dummy scheduler base."""

    class Out:
        def __init__(self, ids):
            self.num_scheduled_tokens = {i: 1 for i in ids}
            self.total_num_scheduled_tokens = len(ids)

    def test_cadence_fixed_grid_counts_executed_steps_only(self):
        import baselines
        seen = []
        Out = self.Out

        class Base:
            def __init__(self):
                self.empty = False

            def schedule(self, throttle_prefills=False):
                seen.append(throttle_prefills)
                return Out([] if self.empty else ['a'])

        class S(baselines.CadenceMixin, Base):
            pass
        s = S(); s._cad_n, s._cad_steps = 4, 0
        for _ in range(8):
            s.schedule()
        self.assertEqual(seen, [False, True, True, True, False, True, True, True])
        s.empty = True
        s.schedule(); s.schedule()                     # empty schedules do not advance the grid
        self.assertEqual(s._cad_steps, 8)
        s.empty = False; seen.clear(); s.schedule(throttle_prefills=True)
        self.assertEqual(seen, [True])                 # an engine-provided throttle is kept

    def _autellix(self):
        import baselines
        Out = self.Out

        class Req:
            def __init__(self, rid, pid, t):
                self.request_id, self.arrival_time, self.priority = rid, t, 0
                self.sampling_params = type('SP', (), {'extra_args': {'aiolos_prog_id': pid}})()

        class Base:
            def __init__(self):
                self.running, self.waiting, self.preempted = [], [], []
                self.max_num_running_reqs = 2

            def schedule(self, throttle_prefills=False):
                return Out([r.request_id for r in self.running])

            def update_from_output(self, so, mro):
                return None

            def _free_request(self, request, *a, **k):
                return None

            def _preempt_request(self, request, ts):
                self.preempted.append(request.request_id)
                self.waiting.append(request)

        class S(baselines.AutellixMixin, Base):
            pass
        s = S(); s._init_autellix()
        s._ax_k, s._ax_q0, s._ax_beta = 4, 1.0, 10.0
        return s, Req, Out

    def test_queue_mapping(self):
        from baselines import autellix_queue, autellix_quantum
        self.assertEqual([autellix_queue(x, 4, 1.0) for x in (0, 0.9, 1.0, 1.9, 2.0, 3.9, 4.0, 99)],
                         [1, 1, 2, 2, 3, 3, 4, 4])
        self.assertEqual(autellix_quantum(3, 1.0), 4.0)

    def test_plas_sums_sequential_atlas_takes_critical_path(self):
        s, Req, Out = self._autellix()
        a1 = Req('a1', 'A', 0.0)
        s._ax_call(a1)['model_time'] = 3.0; s._ax_finish('a1')
        a2 = Req('a2', 'A', 1.0)
        self.assertEqual(s._ax_call(a2)['service'], 3.0)            # PLAS: arrives with prior completed service
        s._ax_c['a2']['model_time'] = 2.0; s._ax_finish('a2')
        self.assertEqual(s._ax_pt['A']['service'], 5.0)              # sequential: sum
        b1, b2 = Req('b1', 'B', 0.0), Req('b2', 'B', 0.0)            # two parallel calls of B
        s._ax_call(b1); s._ax_call(b2)
        s._ax_c['b1']['model_time'] = 3.0; s._ax_c['b2']['model_time'] = 5.0
        s._ax_finish('b1'); s._ax_finish('b2')
        self.assertEqual(s._ax_pt['B']['service'], 5.0)              # parallel: critical path, not 8

    def test_demotion_promotion_and_displacement(self):
        s, Req, Out = self._autellix()
        old, new1, new2 = Req('o', 'OLD', 0.0), Req('n1', 'N1', 1.0), Req('n2', 'N2', 2.0)
        s._ax_pt['OLD'] = {'service': 5.0, 'wait': 0.0}              # long-running program -> queue 4
        s.running = [old, new1]; s.waiting = [new2]
        s.schedule()
        self.assertEqual((old.priority, new1.priority, new2.priority), (4, 1, 1))
        self.assertEqual(s.preempted, ['o'])                          # full batch: lowest queue displaced
        self.assertEqual([r.request_id for r in s.running], ['n1'])
        s._ax_c['n1']['quanta'] = 0.0                                 # quantum used up -> demoted
        s.schedule()
        self.assertEqual(new1.priority, 2)
        s._ax_c['o']['wait'] = 60.0                                   # waited 60 s vs 5 s service -> Q1
        s.schedule()
        self.assertEqual(old.priority, 1)
        self.assertEqual(s._ax_stats['promotions'], 1)

    def test_model_time_charged_per_scheduled_step(self):
        s, Req, Out = self._autellix()
        r = Req('x', 'X', 0.0); s._ax_call(r)
        import baselines
        real, now = baselines.time.monotonic, time.monotonic()
        baselines.time.monotonic = lambda: now                      # frozen clock: no load-dependent drift
        try:
            s._ax_last_out = now - 0.5
            s.update_from_output(Out(['x']), None)
        finally:
            baselines.time.monotonic = real
        self.assertAlmostEqual(s._ax_c['x']['model_time'], 0.5, places=6)


class TestMars(unittest.TestCase):
    """engine_hook/mars.py and workloads/mars_admission.py (constants verbatim from MARS_preview)."""

    @staticmethod
    def _req(rid, prompt, computed, t=0.0):
        return type('R', (), {'request_id': rid, 'num_prompt_tokens': prompt, 'num_computed_tokens': computed,
                              'arrival_time': t, 'priority': 0, 'num_preemptions': 0})()

    def _sched(self):
        import mars
        test = self

        class Base:
            max_num_scheduled_tokens, block_size, max_model_len = 8192, 16, 40960

            def __init__(self):
                self.running, self.waiting, self.requests = [], [], {}

            def _mars_schedule(self, throttle_prefills=False):
                out = type('O', (), {})()
                out.num_scheduled_tokens = {}
                for r in self.running:                          # schedule each running call up to its cap
                    n = self._mars_cap(r, r.num_prompt_tokens - r.num_computed_tokens or 1)
                    r.num_computed_tokens += n
                    out.num_scheduled_tokens[r.request_id] = n
                return out

            def _free_request(self, request, *a, **k):
                return None

        class S(mars.MarsMixin, Base):
            pass
        s = S(); s._init_mars()
        return s

    def test_levels_quanta_and_aging(self):
        import mars
        self.assertEqual([mars.remaining_level(x, False) for x in (100, 2048, 2049, 8192, 9000, 40000)],
                         [0, 0, 1, 1, 2, 3])
        self.assertEqual(mars.remaining_level(99999, True), 0)
        s = self._sched()
        r = self._req('a', 20000, 4096)
        now = time.monotonic()
        self.assertEqual(s._mars_effective_level(r, now), 0)          # never scheduled: aged to level 0
        s._mars_last['a'] = now
        self.assertEqual(s._mars_effective_level(r, now), 2)          # 15904 left -> level 2
        self.assertEqual(s._mars_effective_level(r, now + 61), 0)     # 2 x 30 s aging
        s._mars_last['a'] = now - 61
        self.assertEqual(s._mars_cap(r, 8192), 2048)                  # aged to level 0 -> 2048-token quantum

    def test_quantum_cap_demotion_and_decode_promotion(self):
        s = self._sched()
        r = self._req('a', 20000, 0)
        s.running = [r]; s.requests = {'a': r}
        s.schedule()                                                  # level 0 quantum 2048, prompt left
        self.assertEqual(r.num_computed_tokens, 2048)
        self.assertEqual(s._mars_level['a'], 1)
        s.schedule()                                                  # effective max(1, rem level 2) = 2 -> 512
        self.assertEqual(r.num_computed_tokens, 2048 + 512)
        r.num_computed_tokens = 20000
        s.schedule()
        self.assertEqual(s._mars_level['a'], 0)                       # decoding -> Q1

    def test_victim_key_and_waiting_levels(self):
        s = self._sched()
        dec, small, big = self._req('d', 100, 100), self._req('s', 3000, 1000, 1.0), self._req('b', 40000, 8000, 2.0)
        victim = max([dec, small, big], key=s._mars_preempt_key)
        self.assertEqual(victim.request_id, 'b')                      # deepest level first; decodes last
        self.assertEqual(min([dec, small], key=s._mars_preempt_key).request_id, 'd')
        w1, w2 = self._req('w1', 30000, 0), self._req('w2', 500, 0)
        w2.num_preemptions = 1                                         # preempted call -> level 0
        s.waiting = [w1, w2]; s.running = []
        s.schedule()
        self.assertEqual((w1.priority, w2.priority), (2, 0))

    def test_admission_selection(self):
        import mars_admission as ma
        entries = [(0, 9000), (1, 200), (2, 4000), (3, 60000)]
        self.assertEqual(ma.select(entries, 2, 10 ** 6, True, 50000, 16), [0, 1])     # low pressure: FCFS
        self.assertEqual(ma.select(entries, 2, 10 ** 6, False, 50000, 16), [1, 2])    # contention: small first
        self.assertEqual(ma.select(entries, 3, 300, False, 50000, 16), [1, 2])        # 9000 tokens do not fit
        self.assertEqual(ma.select([(3, 60000)], 1, 10 ** 6, False, 50000, 16), [3])  # tail draining

    def test_patches_apply_to_vllm_source_when_available(self):
        try:
            import vllm  # noqa: F401
        except ImportError:
            self.skipTest('vLLM not installed')
        import mars
        self.assertTrue(issubclass(mars.MarsScheduler, __import__(
            'vllm.v1.core.sched.async_scheduler', fromlist=['AsyncScheduler']).AsyncScheduler))


class TestAuditFixes(unittest.TestCase):
    """Fixes from the 2026-12-12 code audit."""

    def test_sibling_finishing_first_does_not_change_training_keys(self):
        from online_predictor import OnlinePredictor
        pr = OnlinePredictor(min_n=1)
        pr.predict('p', False, 1000, call_id='A')
        pr.predict('p', False, 1000, call_id='B')                 # both predicted at depth 0, last_out 0
        keys_b = pr.prog['p']['_pending']['B'][2]
        pr.observe_call('p', 300, call_id='A')                     # A finishes first: depth 1, last_out 300
        pr.observe_call('p', 50, call_id='B')
        trained = [k for t in pr.out_stats for k, st in t.items() if st.n == 2]   # keys hit by both A and B
        self.assertEqual(set(trained), set(keys_b))                # B trained under its own predict-time keys

    def test_mars_admission_cancelled_waiter_takes_no_slot(self):
        import mars_admission as ma

        async def run():
            adm = ma.MarsAdmission(None, 'http://x')
            adm.num_blocks, adm.usage = 1000, 0.0
            t1 = asyncio.ensure_future(adm.acquire(100))
            t2 = asyncio.ensure_future(adm.acquire(100))
            await asyncio.sleep(0)
            t1.cancel()
            await asyncio.sleep(0)
            adm._tick()                                            # must not raise on the cancelled future
            await asyncio.wait_for(t2, 1.0)
            return adm.active, len(adm.queue)
        self.assertEqual(asyncio.run(run()), (1, 0))

    def test_autellix_idle_time_not_charged_and_multi_displacement(self):
        s, Req, Out = TestBaselines()._autellix()
        r = Req('x', 'X', 0.0); s._ax_call(r)
        import baselines
        real, now = baselines.time.monotonic, time.monotonic()
        baselines.time.monotonic = lambda: now
        try:
            s._ax_last_out = now - 5.0                              # engine idle for 5 s
            out = Out(['x'])
            s._ax_sched_t[id(out)] = now - 0.2                      # this batch was scheduled 0.2 s ago
            s.update_from_output(out, None)
        finally:
            baselines.time.monotonic = real
        self.assertAlmostEqual(s._ax_c['x']['model_time'], 0.2, places=6)
        s2, Req, Out = TestBaselines()._autellix()
        s2._ax_pt['OLD'] = {'service': 9.0, 'wait': 0.0}
        olds = [Req(f'o{i}', 'OLD', float(i)) for i in range(2)]
        news = [Req(f'n{i}', f'N{i}', 10.0 + i) for i in range(2)]
        s2.running, s2.waiting = list(olds), list(news)
        s2.schedule()
        self.assertEqual(sorted(s2.preempted), ['o0', 'o1'])        # two better waiters displace two

    def test_gate_off_skips_gate_work(self):
        s, Req, Queue, seen = TestPrioGate()._sched()
        s._gate_off = True
        s._view = lambda *a, **k: (_ for _ in ()).throw(AssertionError('views built with gate off'))
        s.running = [Req('d1', 2000, 2000, 5, 1.0, 20), Req('pf', 40000, 8000, 0, 5.0, 100)]
        s.waiting = Queue([])
        s.schedule()
        self.assertEqual(seen['running'], ['d1', 'pf'])           # nothing held


class TestTelescopeRule(unittest.TestCase):
    def test_pause_only_when_decoders_escape_before_the_prefill_lands(self):
        from prio_gate import View, gate_decision
        spt, step = 1 / 12000, 0.03
        v = View('v', 9.0, 16384, 0)                               # 2 chunks of 8192; delta = 0.68 s
        far = [View(f'd{i}', 1.0, 0, 1000) for i in range(32)]     # nobody escapes within 2 steps
        self.assertEqual(gate_decision([v], far, step, spt, rule='telescope'), set())
        near = far + [View('e', 1.0, 0, 2)]                        # one decoder finishes within 2 steps
        self.assertEqual(gate_decision([v], near, step, spt, rule='telescope'), {'v'})   # 1 * 0.68 > 0.03
        tiny = View('t', 9.0, 100, 0)                              # delta = 8 ms < 30 ms step
        self.assertEqual(gate_decision([tiny], near, step, spt, rule='telescope'), set())


class TestSuite(unittest.TestCase):
    """6-class suite: sandbox tools, the new agents, and trajectory locking (identical DAG shape and tool behaviour
    for two LLMs that answer differently)."""

    @classmethod
    def setUpClass(cls):
        import sandbox
        sandbox.LATENCY_SCALE = 0.0
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        for pkg in ('alpha', 'beta'):
            (root / pkg).mkdir()
            for i in range(3):
                (root / pkg / f'mod{i}.py').write_text('\n'.join(
                    [f'class Thing{i}:', '    pass', f'def func{i}(x):', '    return x + 1'] * 30))
        cls.root = root

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    class Odd(FakeLLM):
        """Answers differently from FakeLLM (other JSON, other lengths)."""
        async def chat(self, rec, messages, max_tokens, parents, prefix_of=None, branch=None, group=None,
                       kind='llm', node_id=None, json_mode=False, extra=None):
            out, node = await super().chat(rec, messages, max_tokens, parents, prefix_of, branch, group, kind,
                                           node_id, json_mode, extra)
            return json.dumps({'cmd': 'ls', 'call': 'get_user', 'arg': 'u1', 'next': 'more text ' * 5}), node

    def _run(self, fn, llm, cfg, kind, *args):
        rec = ProgramRecord(f'{kind}-1-q', kind)
        rec.cfg, rec.question = cfg, 'What is the capital of France?'
        q = {'qid': 'q', 'question': rec.question, 'answer': 'Paris'}
        asyncio.run(fn(q, llm, *args, rec, random.Random(3), cfg))
        prog = rec.to_json()
        self.assertEqual(validate(prog), [])
        sig = [(n['kind'], n.get('tool'), n.get('branch')) for n in prog['nodes']]
        return prog, sorted(sig, key=str)

    def test_sandboxes_are_real_and_deterministic(self):
        import sandbox
        sb = sandbox.CodeSandbox(self.root)
        repo = sb.root / 'alpha'
        a1 = sb.locked_action(sandbox.seeded('p', 'k'), repo)
        self.assertEqual(a1, sb.locked_action(sandbox.seeded('p', 'k'), repo))
        out = asyncio.run(sb.execute({'cmd': 'grep', 'arg': 'func1'}, repo, 400))
        self.assertIn('mod1.py', out)
        self.assertIn('compiled 3 files', asyncio.run(sb.execute({'cmd': 'test'}, repo, 400)))
        api1, api2 = sandbox.ApiSandbox('p1'), sandbox.ApiSandbox('p1')
        self.assertEqual(api1.call('get_order', 'o3'), api2.call('get_order', 'o3'))
        self.assertIn('booked', api1.call('book_flight', 'F2'))

    def test_swe_loop_fork_join_compaction_and_lock(self):
        import sandbox, suite_agents
        sb = sandbox.CodeSandbox(self.root)
        cfg = {'turns': (6, 8), 'k_choices': [4], 'k_weights': [1.0], 'repo_words': (300, 400), 'obs_words': 200,
               'action_tokens': 96, 'patch_tokens': 100, 'ctx_budget': 2500, 'p_test': 0.3, 'p_heavy': 0.7,
               'locked': True}
        p1, s1 = self._run(suite_agents.swe_loop, FakeLLM(), cfg, 'swe_loop', sb)
        p2, s2 = self._run(suite_agents.swe_loop, self.Odd(), cfg, 'swe_loop', sb)
        self.assertEqual(s1, s2)                                   # locked: same DAG whatever the LLM says
        tools = lambda p: [(n['tool'], n.get('branch')) for n in p['nodes'] if n['kind'] == 'tool']
        self.assertEqual(sorted(tools(p1), key=str), sorted(tools(p2), key=str))
        types = [e['type'] for e in p1['events']]
        self.assertIn('fork', types); self.assertIn('join', types); self.assertIn('compaction', types)

    def test_pipeline_stages_and_lock(self):
        import suite_agents
        cfg = {'perspectives': (4, 6), 'sections': (4, 6), 'p_review': 1.0, 'interview_rounds': (2, 3),
               'interview_words': (100, 200), 'section_words': (200, 300), 'section_tokens': 100, 'polish_tokens': 100,
               'locked': True}
        p1, s1 = self._run(suite_agents.pipeline, FakeLLM(), cfg, 'pipeline', FakeSearch())
        _, s2 = self._run(suite_agents.pipeline, self.Odd(), cfg, 'pipeline', FakeSearch())
        self.assertEqual(s1, s2)
        groups = [e['group'] for e in p1['events'] if e['type'] == 'fork']
        self.assertEqual(groups, ['IV', 'SEC', 'REV'])             # interview, write, review waves

    def test_longctx_subagents_compaction_and_lock(self):
        import suite_agents
        cfg = {'turns': (8, 10), 'obs_words': (300, 400), 'action_tokens': 96, 'ctx_budget': 800, 'p_sub': 1.0,
               'n_sub': 4, 'sub_turns': (2, 3), 'locked': True}
        p1, s1 = self._run(suite_agents.longctx, FakeLLM(), cfg, 'longctx', FakeSearch())
        _, s2 = self._run(suite_agents.longctx, self.Odd(), cfg, 'longctx', FakeSearch())
        self.assertEqual(s1, s2)
        types = [e['type'] for e in p1['events']]
        self.assertIn('fork', types); self.assertIn('compaction', types)
        self.assertEqual(len({n['branch'] for n in p1['nodes'] if n.get('group') == 'SUB'}), 4)   # 4 subagents

    def test_api_agent_locked(self):
        import suite_agents
        cfg = {'turns': (10, 30), 'action_tokens': 48, 'locked': True}
        p1, s1 = self._run(suite_agents.api_agent, FakeLLM(), cfg, 'api_agent')
        _, s2 = self._run(suite_agents.api_agent, self.Odd(), cfg, 'api_agent')
        self.assertEqual(s1, s2)
        n_tools = sum(1 for n in p1['nodes'] if n['kind'] == 'tool')
        self.assertTrue(10 <= n_tools <= 30)

    def test_deep_research_multi_wave_locked(self):
        cfg = {'min_branches': 4, 'max_branches': 4, 'rounds': (1, 2), 'obs_words': (100, 200), 'waves': (3, 3),
               'wave_width': (4, 16), 'locked': True}
        p1, s1 = self._run(agents.deep_research, FakeLLM(), cfg, 'deep_research', FakeSearch())
        _, s2 = self._run(agents.deep_research, self.Odd(), cfg, 'deep_research', FakeSearch())
        self.assertEqual(s1, s2)
        waves = [e['detail']['width'] for e in p1['events'] if e['type'] == 'fork']
        self.assertEqual(len(waves), 3)
        self.assertTrue(all(4 <= w <= 16 for w in waves[1:]))

    def test_tree_search_lock_fixes_collapse_depth(self):
        cfg = {'width': (3, 5), 'max_depth': 12, 'obs_words': (100, 200), 'pass_f1': 0.5, 'p_pass': 0.15,
               'locked': True}
        lat = lambda p, n: 0.0
        def run(llm):
            rec = ProgramRecord('tree_search-7-q', 'tree_search')
            rec.cfg, rec.question = cfg, 'What is the capital of France?'
            q = {'qid': 'q', 'question': rec.question, 'answer': 'Paris'}
            asyncio.run(agents.tree_search(q, llm, FakeSearch(), lat, rec, random.Random(3), cfg))
            return [e['detail'].get('depth', e['detail'].get('next_depth')) for e in rec.to_json()['events']
                    if e['type'] in ('fork', 'collapse')]
        self.assertEqual(run(FakeLLM()), run(self.Odd()))           # FakeLLM's answers pass f1; locked ignores it


class TestPlacementAndStages(unittest.TestCase):
    @staticmethod
    def _tpl():
        chain = [{'id': 'L0', 'kind': 'llm', 'parents': [], 'new': 500, 'out': 20, 'tool_s': 0.0},
                 {'id': 'T1', 'kind': 'tool', 'parents': ['L0'], 'new': 0, 'out': 1, 'tool_s': 1.0},
                 {'id': 'L2', 'kind': 'llm', 'parents': ['T1'], 'new': 8000, 'out': 50, 'tool_s': 0.0}]
        fork = [{'id': 'P', 'kind': 'llm', 'parents': [], 'new': 300, 'out': 30, 'tool_s': 0.0}] + \
               [{'id': f'B{i}', 'kind': 'llm', 'parents': ['P'], 'new': 4000, 'out': 40, 'tool_s': 0.0} for i in range(4)] + \
               [{'id': 'J', 'kind': 'llm', 'parents': [f'B{i}' for i in range(4)], 'new': 900, 'out': 60, 'tool_s': 0.0}]
        return {'a': [chain], 'b': [fork]}

    def test_all_programs_finish_and_isolated_latency_matches_step_model(self):
        import placement_headroom as ph
        tpl = self._tpl()
        r = ph.simulate({'a': tpl['a']}, {'a': 1}, 1e-6, 1, 1, 'rr', 1, 0.0, 30)
        # L0: one prefill step (500 tok) + 19 decode steps; tool 1 s; L2: one 8000-tok step + 49 decode steps
        exp = (0.0079 + 0.00093 * 0 + 500 / 12000) + 19 * (0.0079 + 0.00093) + 1.0 + \
              (0.0079 + 8000 / 12000) + 49 * (0.0079 + 0.00093)
        self.assertAlmostEqual(r['all'], exp, places=6)
        for pol in ('rr', 'least_req', 'least_work', 'prog_count', 'i62'):
            r = ph.simulate(tpl, {'a': 0.5, 'b': 0.5}, 2.0, 200, 3, pol, 3, 0.5 if pol == 'i62' else 0.0, 30)
            self.assertTrue(r['all'] > 0 and r['util'] <= 1.0 + 1e-9, (pol, r))

    def test_stage_split_marks_last_heavy_call_final(self):
        import stage_report as sr
        p = {'nodes': [{'kind': 'llm', 'new_tokens': 9000, 'start_s': 1, 'end_s': 2},
                       {'kind': 'tool', 'start_s': 2, 'end_s': 3},
                       {'kind': 'llm', 'new_tokens': 100, 'start_s': 3, 'end_s': 4},
                       {'kind': 'llm', 'new_tokens': 12000, 'start_s': 5, 'end_s': 9}]}
        self.assertEqual([s for s, _ in sr.heavy_calls(p, 8000)], ['early', 'final'])


class IndexSimPrefillModesTest(unittest.TestCase):
    """index_sim: vLLM-faithful prefill admission, per-request cap, multi-step telescope holds."""

    @staticmethod
    def _templates():
        def llm(i, parents, new, out):
            return {'id': i, 'kind': 'llm', 'parents': parents, 'new': new, 'out': out, 'prompt': new}
        fork = [llm('a', [], 2000, 50)] + [llm(f'b{k}', ['a'], 30000, 200) for k in range(4)] + \
               [llm('j', [f'b{k}' for k in range(4)], 3000, 100)]
        short = [llm('s0', [], 500, 20), {'id': 't', 'kind': 'tool', 'parents': ['s0'], 'tool_s': 0.5},
                 llm('s1', ['t'], 800, 20)]
        return {'tool_caller': [short], 'deep_research': [fork]}

    def test_modes_run_and_complete(self):
        sys.path.insert(0, str(ROOT / 'analysis'))
        import index_sim
        tpl = self._templates()
        mix = {'tool_caller': 0.8, 'deep_research': 0.2}
        for mode, cap, hold in [('ranked', 0, 'none'), ('vllm', 0, 'none'), ('vllm', 4096, 'none'),
                                ('vllm', 0, 'telescope'), ('vllm', 0, 'telescope_k'), ('ranked', 4096, 'telescope_prog')]:
            pol = 'srpt_oracle'
            r = index_sim.simulate(tpl, mix, 0.5, 120, pol, hold, 1, None, mode, cap)
            self.assertGreater(r['n'], 0, (mode, cap, hold))
            self.assertTrue(r['mean'] > 0 and math.isfinite(r['mean']), (mode, cap, hold))

    def test_vllm_mode_nearly_neutral_under_fcfs(self):
        sys.path.insert(0, str(ROOT / 'analysis'))
        import index_sim
        tpl = self._templates()
        mix = {'tool_caller': 0.8, 'deep_research': 0.2}
        a = index_sim.simulate(tpl, mix, 0.5, 200, 'fcfs', 'none', 3, None, 'ranked', 0)
        b = index_sim.simulate(tpl, mix, 0.5, 200, 'fcfs', 'none', 3, None, 'vllm', 0)
        # FCFS: started prefills are already first, except when an earlier request did not fit in KV and a later one
        # started past it (vllm mode then keeps the later one first) -- only a tiny difference.
        self.assertLess(abs(a['mean'] / b['mean'] - 1), 0.01)



class TestV8Core(unittest.TestCase):
    """engine_hook/v8_core.py: censoring-aware residuals, one-step hold, KV admission."""

    @staticmethod
    def _core():
        sys.path.insert(0, str(ROOT / 'engine_hook'))
        import v8_core
        return v8_core

    def test_residual_matches_empirical_and_grows_past_evidence(self):
        v8 = self._core()
        rng = random.Random(1)
        ys = [int(rng.lognormvariate(4, 1)) for _ in range(3000)]
        r = v8.Residual()
        for y in ys:
            r.add(y)
        r.fit()
        for a in (0, 50, 100):
            emp = sum(y - a for y in ys if y > a) / sum(1 for y in ys if y > a)
            self.assertAlmostEqual(r.mean_residual(a), emp, delta=0.1 * emp)
        top = max(ys)
        self.assertAlmostEqual(r.mean_residual(2 * top), 2 * top, delta=1)   # Lindy beyond all evidence
        self.assertGreater(r.mean_residual(10 * top), r.mean_residual(2 * top))

    def test_overrun_decode_never_reports_one_token(self):
        """v7: rem_out = max(1, pred_out - a) == 1 for every overrun; v8 residual grows with age instead."""
        v8 = self._core()
        pools = v8.ResidualPools()
        keys = v8.out_keys(False, 500, None)
        for y in [100] * 50:
            pools.observe(keys, y)
        pools.fit()
        self.assertGreater(pools.mean_residual(keys, 300), 100)
        self.assertLess(pools.p_done_within(keys, 300, 4), 0.1)

    def test_censoring_corrects_survivorship_bias(self):
        v8 = self._core()
        r = v8.Residual()
        for _ in range(20):
            r.add(10)
        r.fit()
        naive = r.mean_residual(0)
        r.set_censored([500] * 20)      # 20 still running at age 500
        r.fit()
        self.assertLess(naive, 20)
        self.assertGreater(r.mean_residual(0), 250)

    def test_backoff_uses_pool_with_survivors(self):
        v8 = self._core()
        pools = v8.ResidualPools(n_min=5)
        fine, coarse = [('fine',)], []
        for y in [20] * 30:
            pools.observe(fine, y)
        for y in [2000] * 30:
            pools.observe(coarse, y)
        pools.fit()
        self.assertLess(pools.mean_residual(fine, 5), 20)               # fine pool has survivors at 5
        self.assertGreater(pools.mean_residual(fine, 100), 1000)        # none at 100: global survivors decide

    def test_hold_counts_programs_and_respects_slack(self):
        v8 = self._core()
        pools = v8.ResidualPools(n_min=1)
        k = [('k',)]
        for y in [3] * 50:
            pools.observe(k, y)
        pools.fit()
        V = v8.V8View
        pre = V('p', 'A', 8192, 0, k)
        # 8 decoders of ONE program about to finish: counts once; 8 programs: counts 8
        one = [V(f'd{i}', 'B', 0, 2, k) for i in range(8)]
        many = [V(f'd{i}', f'B{i}', 0, 2, k) for i in range(8)]
        spt, step = 1 / 12000, 0.03
        self.assertEqual(v8.hold_decision([pre], one, pools, step, spt), {'p'})       # 0.68 s > 0.03 s
        self.assertEqual(v8.hold_decision([pre], many, pools, step, spt), {'p'})
        tiny = V('q', 'A', 100, 0, k)                                                # delta 8 ms < step
        self.assertEqual(v8.hold_decision([tiny], one, pools, step, spt), set())
        # own program's decoders never count
        self.assertEqual(v8.hold_decision([pre], [V('d', 'A', 0, 2, k)], pools, step, spt), set())
        # a program with a prefill still pending does not complete when its decoders do
        self.assertEqual(v8.hold_decision([pre, V('x', 'B', 5000, 0, k)], one, pools, step, 1e-9), set())

    def test_long_decoders_do_not_trigger_holds(self):
        v8 = self._core()
        pools = v8.ResidualPools(n_min=1)
        k = [('k',)]
        for y in [100] * 50:
            pools.observe(k, y)
        pools.fit()
        V = v8.V8View
        overrun = [V(f'd{i}', f'B{i}', 0, 400, k) for i in range(30)]   # all past every observed length
        p = [V('p', 'A', 8192, 0, k)]
        # hazard of an overrun decode is ~2/age per step (Pareto tail), not 'finishes next token' (v7 clamp)
        esc = sum(pools.p_done_within(d.keys, d.age, 1) for d in overrun)
        self.assertLess(esc, 0.2)
        # with decoders entering at the measured rate, holding cannot pay: the batch refills as fast as it drains
        self.assertEqual(v8.hold_decision(p, overrun, pools, 0.03, 1 / 12000, arrivals_per_step=0.2), set())
        # decoders that truly end next step (age 99 of 100) do escape: 30 programs >> 0.2 arrivals -> hold
        self.assertEqual(v8.hold_decision(p, [V(f'e{i}', f'B{i}', 0, 99, k) for i in range(30)], pools, 0.03,
                                          1 / 12000, arrivals_per_step=0.2), {'p'})

    def test_kv_admission_only_under_real_pressure(self):
        v8 = self._core()
        pools = v8.ResidualPools(n_min=1)
        k = [('k',)]
        for y in [5] * 20:
            pools.observe(k, y)
        pools.fit()
        dec = [v8.V8View('d', 'B', 0, 3, k)]
        kv = {'d': 50000}
        # enough free memory: never wait
        self.assertFalse(v8.kv_admit_wait(1000, 5000, 100000, dec, kv, pools, 0.03, 1 / 12000, 10))
        # must evict 40k live tokens while a decoder frees 50k in ~2 steps: wait
        self.assertTrue(v8.kv_admit_wait(45000, 5000, 100000, dec, kv, pools, 0.03, 1 / 12000, 10))
        # nothing live to evict: no opinion
        self.assertFalse(v8.kv_admit_wait(45000, 5000, 0, dec, kv, pools, 0.03, 1 / 12000, 10))


class TestProgramSim(unittest.TestCase):
    """analysis/program_sim.py on a synthetic trace: every arm completes every program; KV accounting balances."""

    def _trace(self, tmp):
        rng = random.Random(3)
        lines = []
        for i in range(30):
            nodes, prev = [], None
            for j in range(4):
                nid = f'L{2 * j}'
                prompt = 500 + 300 * j + rng.randrange(200)
                nodes.append({'node_id': nid, 'kind': 'llm', 'parents': [prev] if prev else [], 'status': 'ok',
                              'start_s': 0, 'end_s': 1, 'prompt_tokens': prompt, 'new_tokens': 300,
                              'output_tokens': rng.choice([20, 40, 400]), 'structured': j % 2 == 0,
                              'prefix_of': f'L{2 * j - 2}' if j else None})
                tid = f'T{2 * j + 1}'
                nodes.append({'node_id': tid, 'kind': 'tool', 'parents': [nid], 'status': 'ok',
                              'start_s': 1.0, 'end_s': 1.0 + rng.random()})
                prev = tid
            lines.append(json.dumps({'program_id': f'p{i}', 'workload': 'w' if i % 3 else 'v', 'status': 'ok',
                                     'arrival_abs_s': i * 0.5, 'arrival_s': 0, 'end_s': 1, 'nodes': nodes}))
        f = Path(tmp) / 'fcfs.jsonl'
        f.write_text('\n'.join(lines) + '\n')
        return f

    def test_zero_new_tokens_is_a_cached_extension_not_a_full_prefill(self):
        sys.path.insert(0, str(ROOT / 'analysis'))
        import program_sim as ps
        with tempfile.TemporaryDirectory() as tmp:
            nodes = [{'node_id': 'L0', 'kind': 'llm', 'parents': [], 'status': 'ok', 'start_s': 0, 'end_s': 1,
                      'prompt_tokens': 1000, 'new_tokens': 1000, 'output_tokens': 10, 'prefix_of': None},
                     {'node_id': 'L1', 'kind': 'llm', 'parents': ['L0'], 'status': 'ok', 'start_s': 1, 'end_s': 2,
                      'prompt_tokens': 1010, 'new_tokens': 0, 'output_tokens': 10, 'prefix_of': 'L0'}]
            f = Path(tmp) / 'fcfs.jsonl'
            f.write_text(json.dumps({'program_id': 'p', 'workload': 'w', 'status': 'ok', 'arrival_abs_s': 0,
                                     'nodes': nodes}) + '\n')
            progs = ps.load_programs(f)
            self.assertEqual(progs[0]['nodes']['L1']['new'], 0)          # was read as 1010 (falsy 0 -> prompt)
            r = ps.Sim(progs, 'llama8b', 'fcfs', 0.0).run()
            self.assertLess(r['computed'], 1100)                       # L1 reuses L0's 1010 cached tokens

    def test_all_arms_complete_and_balance(self):
        sys.path.insert(0, str(ROOT / 'analysis'))
        import program_sim as ps
        with tempfile.TemporaryDirectory() as tmp:
            progs = ps.load_programs(self._trace(tmp))
            for arm in ps.ARMS:
                for off in (0.0, 1.0):
                    s = ps.Sim(progs, 'qwen', arm, off)
                    r = s.run()
                    self.assertEqual(len(r['jct']), 30, arm)
                    self.assertTrue(all(v > 0 for v in r['jct'].values()), arm)
                    self.assertEqual(s.used_run, 0, arm)
                    self.assertGreaterEqual(s.free(), 0, arm)
                    self.assertTrue(all(e[3] == 0 for e in s.cache.ent.values()), arm)   # no leaked pins



class TestV8Engine(unittest.TestCase):
    """prio_gate.PrioGateMixin with AIOLOS_V8=1 on a dummy base: phase-index order, engine-side learning, holds."""

    def _sched(self, rule=None):
        import collections
        import os
        sys.path.insert(0, str(ROOT / 'engine_hook'))
        import prio_gate
        os.environ['AIOLOS_V8'] = '1'
        os.environ['AIOLOS_ORDER_WAITING'] = '1'
        os.environ['AIOLOS_PREFILL_S_PER_TOK'] = str(1 / 12000)
        if rule is not None:
            os.environ['AIOLOS_V8_RULE'] = rule
        try:
            seen = {}

            class Req:
                def __init__(self, rid, prog, prompt, computed, out, new, structured=False):
                    self.request_id, self.num_prompt_tokens, self.num_computed_tokens = rid, prompt, computed
                    self.num_output_tokens, self.num_tokens, self.block_hashes = out, prompt + out, []
                    self.status = type('S', (), {'name': 'FINISHED_STOPPED'})()
                    self.sampling_params = type('SP', (), {'extra_args': {
                        'aiolos_prog_id': prog, 'aiolos_new_tokens': new, 'aiolos_structured': structured}})()

            class Queue(collections.deque):
                def remove_requests(self, rs):
                    for r in rs:
                        self.remove(r)

                def prepend_request(self, r):
                    self.appendleft(r)

            class Out:
                def __init__(self, n):
                    self.num_scheduled_tokens = n

            class Base:
                def schedule(self, throttle_prefills=False):
                    seen['running'] = [r.request_id for r in self.running]
                    seen['waiting'] = [r.request_id for r in self.waiting]
                    return Out({r.request_id: 1 for r in self.running})

                def _free_request(self, request, delay_free_blocks=False):
                    return None, None

            class Gate(prio_gate.PrioGateMixin, Base):
                pass

            s = Gate()
            s._init_gate()
            s._cached_tokens = lambda req: 0
            return s, Req, Queue, seen
        finally:
            for k in ('AIOLOS_V8', 'AIOLOS_ORDER_WAITING', 'AIOLOS_PREFILL_S_PER_TOK', 'AIOLOS_V8_RULE'):
                os.environ.pop(k, None)

    def test_phase_order_groups_programs_by_remaining_prefill(self):
        s, Req, Queue, seen = self._sched()
        s.running = []
        s.waiting = Queue([Req('big', 'P', 30000, 0, 0, 30000), Req('s1', 'Q', 900, 0, 0, 400),
                           Req('s2', 'Q', 900, 0, 0, 400), Req('mid', 'R', 5000, 0, 0, 5000)])
        s.schedule()
        self.assertEqual(seen['waiting'], ['s1', 's2', 'mid', 'big'])   # Q's phase (800 tok) < R (5k) < P (30k)

    def test_learns_from_finished_requests_and_ignores_aborts(self):
        s, Req, Queue, seen = self._sched()
        for i in range(10):
            r = Req(f'r{i}', 'P', 100, 100, 37, 100)
            s._v8_keys_of(r)
            s._free_request(r)
        a = Req('ab', 'P', 100, 100, 999, 100)
        a.status = type('S', (), {'name': 'FINISHED_ABORTED'})()
        s._v8_keys_of(a)
        s._free_request(a)
        self.assertEqual(s._stats['v8_observed'], 10)
        self.assertEqual(s._v8_last_out['P'], 37)

    def test_default_rule_is_horizon(self):
        import os
        os.environ.pop('AIOLOS_V8_RULE', None)
        s, Req, Queue, seen = self._sched()
        self.assertEqual(s._v8_rule, 'horizon')

    def _backlog(self, rule):
        """10 programs each decoding a short call (~30 tokens left, Td ~0.5 s) vs one 2k-token prefill (Tp ~0.17 s):
        no single decode ends before the prefill would (sprint2 never fires), but running it inflates ten
        higher-priority programs by Tp each, 10 * 0.17 s > 0.5 s (horizon holds)."""
        s, Req, Queue, seen = self._sched(rule)
        for i in range(30):
            r = Req(f'h{i}', f'H{i}', 100, 100, 40, 100)
            s._v8_keys_of(r)
            s._free_request(r)
        s.running = [Req(f'd{i}', f'D{i}', 100, 109, 10, 100) for i in range(10)]
        s.waiting = Queue([Req('pf', 'A', 2000, 0, 0, 2000)])
        s.schedule()
        return seen['waiting']

    def test_pause_budget_releases_a_long_paused_program(self):
        import os
        os.environ['AIOLOS_PAUSE_BUDGET'] = '1'
        try:
            s, Req, Queue, seen = self._sched('horizon')
        finally:
            os.environ.pop('AIOLOS_PAUSE_BUDGET', None)
        for i in range(30):
            r = Req(f'h{i}', f'H{i}', 100, 100, 40, 100)
            s._v8_keys_of(r)
            s._free_request(r)
        dec = [Req(f'd{i}', f'D{i}', 100, 109, 10, 100) for i in range(10)]
        s.running, s.waiting = list(dec), Queue([Req('pf', 'A', 2000, 0, 0, 2000)])
        s.schedule()
        self.assertEqual(seen['waiting'], [])                 # same backlog as below: held while A has paused 0 s
        s._unit_paused['A'] = 60.0                             # A has already waited a minute in holds
        s.running, s.waiting = list(dec), Queue([Req('pf', 'A', 2000, 0, 0, 2000)])
        s.schedule()
        self.assertEqual(seen['waiting'], ['pf'])              # 10 x 0.17 s < Td + 60 s: released

    def test_horizon_holds_for_a_backlog_of_short_decodes(self):
        self.assertEqual(self._backlog('horizon'), [])

    def test_sprint2_does_not_hold_when_each_decode_outlasts_the_prefill(self):
        self.assertEqual(self._backlog('sprint2'), ['pf'])

    def test_sprint2_exchange_on_phase_priority(self):
        s, Req, Queue, seen = self._sched('sprint2')
        for i in range(30):                      # history: outputs of 40 tokens
            r = Req(f'h{i}', f'H{i}', 100, 100, 40, 100)
            s._v8_keys_of(r)
            s._free_request(r)
        # program D decodes, 2 tokens left (short phase); program A waits with a 30k-token prefill (long phase)
        s.running = [Req('d', 'D', 100, 100, 38, 100)]
        s.waiting = Queue([Req('pf', 'A', 30000, 0, 0, 30000)])
        s.schedule()
        self.assertEqual(seen['waiting'], [])                       # held: D finishes before A's prefill would
        # the same decode far past every observed length: expected residual ~ its age, no longer 'about to end'
        s.running = [Req('d2', 'D2', 100, 100, 4000, 100)]
        s.waiting = Queue([Req('pf2', 'A2', 30000, 0, 0, 30000)])
        s._v8_fit_t = 0.0
        s.schedule()
        self.assertEqual(seen['waiting'], ['pf2'])

    def _overrun(self, rule, n_dec):
        s, Req, Queue, seen = self._sched(rule)
        for i in range(30):                      # history: outputs of 40 tokens
            r = Req(f'h{i}', f'H{i}', 100, 100, 40, 100)
            s._v8_keys_of(r)
            s._free_request(r)
        # programs decoding far past every observed length (v7 would clamp them to 1 remaining token):
        # residual m(400) ~ 400 tokens (Lindy), i.e. Td ~ 12 s, against a 30k-token prefill (Tp ~ 2.5 s)
        s.running = [Req(f'd{i}', f'D{i}', 100, 100, 400, 100) for i in range(n_dec)]
        s.waiting = Queue([Req('pf', 'A', 30000, 0, 0, 30000)])
        s._v8_arr.extend([0.3] * 10)
        s.schedule()
        return seen['waiting']

    def test_overrun_decoders_do_not_hold_a_prefill(self):
        # sprint2: none of them ends before the prefill would -> no hold (the v7 clamp held here)
        self.assertEqual(self._overrun('sprint2', 20), ['pf'])
        # horizon, 2 programs: 2 x 2.5 s of inflation < ~12 s of waiting -> no hold (the clamp, Td ~ 0, would hold)
        self.assertEqual(self._overrun('horizon', 2), ['pf'])
        # horizon, 20 programs: 20 x 2.5 s > ~12 s -> holding is the better exchange (by design, not the clamp)
        self.assertEqual(self._overrun('horizon', 20), [])



class TestPr65283(unittest.TestCase):
    """engine_hook/baselines.py Pr65283Mixin (vLLM PR #65283 semantics) on a dummy base."""

    def _sched(self):
        sys.path.insert(0, str(ROOT / 'engine_hook'))
        import baselines
        seen = {}

        class Req:
            def __init__(self, rid, prio, prompt, computed, out, placeholders=0):
                self.request_id, self.priority = rid, prio
                self.num_prompt_tokens, self.num_computed_tokens, self.num_output_tokens = prompt, computed, out
                self.num_tokens = prompt + out
                if out > 0:                         # decoding: vLLM keeps num_computed = num_tokens - 1
                    self.num_computed_tokens = self.num_tokens - 1
                self.num_output_placeholders = placeholders

        class Queue(list):
            def peek_request(self):
                return min(self, key=lambda r: r.priority)

            def remove_requests(self, rs):
                for r in rs:
                    self.remove(r)

            def add_request(self, r):
                self.append(r)

        class Base:
            max_num_running_reqs = 64

            def schedule(self, throttle_prefills=False):
                seen['running'] = sorted(r.request_id for r in self.running)
                seen['waiting'] = sorted(r.request_id for r in self.waiting)
                seen['cap'] = self.max_num_running_reqs
                return None

            def _free_request(self, request, *a, **k):
                return None

        class S(baselines.Pr65283Mixin, Base):
            pass

        s = S()
        s._init_pr65283()
        s._pr_free_kv_tokens = lambda: 10 ** 9
        return s, Req, Queue, seen

    def test_holds_lower_priority_prefills_while_holder_in_first_tokens(self):
        s, Req, Queue, seen = self._sched()
        s.running = [Req('hi', 1, 100, 100, 3), Req('lo_pf', 5, 9000, 4000, 0), Req('lo_dec', 5, 100, 100, 50)]
        s.waiting = Queue([Req('lo_w', 7, 5000, 0, 0), Req('eq_w', 1, 5000, 0, 0)])
        s.schedule()
        self.assertEqual(seen['running'], ['hi', 'lo_dec'])          # lower-priority prefill chunk skipped
        self.assertEqual(seen['waiting'], ['eq_w'])                  # equal priority is not held
        self.assertEqual(seen['cap'], 63)                            # held running request keeps its slot
        self.assertEqual(sorted(r.request_id for r in s.running), ['hi', 'lo_dec', 'lo_pf'])
        self.assertEqual(sorted(r.request_id for r in s.waiting), ['eq_w', 'lo_w'])

    def test_no_hold_after_first_n_tokens_and_inflight_counts_one(self):
        s, Req, Queue, seen = self._sched()
        s.running = [Req('hi', 1, 100, 100, 16), Req('lo_pf', 5, 9000, 4000, 0)]
        s.waiting = Queue([])
        s.schedule()
        self.assertEqual(seen['running'], ['hi', 'lo_pf'])
        s.running = [Req('hi2', 1, 100, 100, 15, placeholders=1), Req('lo_pf', 5, 9000, 4000, 0)]
        s.schedule()
        self.assertEqual(seen['running'], ['hi2', 'lo_pf'])          # 15 + in-flight step = 16: no longer a holder

    def test_waiting_holder_is_bounded_by_n_steps(self):
        s, Req, Queue, seen = self._sched()
        s._pr_n = 3
        s.running = [Req('lo_pf', 5, 9000, 4000, 0)]
        s.waiting = Queue([Req('hiw', 1, 500, 0, 0)])
        held = 0
        for _ in range(5):
            s.schedule()
            held += seen['running'] == []
        self.assertEqual(held, 3)



class TestV7Resid(unittest.TestCase):
    """AIOLOS_V7_RESID=1: the v7 request-level sprint2 gate reads residual remaining output, not the 1-token clamp."""

    def _gate(self, resid):
        import collections
        import os
        sys.path.insert(0, str(ROOT / 'engine_hook'))
        import prio_gate
        env = {'AIOLOS_V7_RESID': '1' if resid else '0', 'AIOLOS_GATE_RULE': 'sprint2', 'AIOLOS_RANK_MARGIN': '1.0',
               'AIOLOS_PREFILL_S_PER_TOK': str(1 / 12000)}
        os.environ.update(env)
        try:
            seen = {}

            class Req:
                def __init__(self, rid, rank, prompt, computed, out, pred):
                    self.request_id, self.num_prompt_tokens, self.num_computed_tokens = rid, prompt, computed
                    self.num_output_tokens, self.num_tokens, self.block_hashes = out, prompt + out, []
                    self.status = type('S', (), {'name': 'FINISHED_STOPPED'})()
                    self.sampling_params = type('SP', (), {'extra_args': {
                        'aiolos_rank': rank, 'aiolos_pred_out': pred, 'aiolos_new_tokens': prompt,
                        'aiolos_structured': False}})()

            class Queue(collections.deque):
                def remove_requests(self, rs):
                    for r in rs:
                        self.remove(r)

                def prepend_request(self, r):
                    self.appendleft(r)

            class Base:
                def schedule(self, throttle_prefills=False):
                    seen['waiting'] = [r.request_id for r in self.waiting]
                    return type('O', (), {'num_scheduled_tokens': {}})()

                def _free_request(self, request, delay_free_blocks=False):
                    return None, None

            class Gate(prio_gate.PrioGateMixin, Base):
                pass

            g = Gate()
            g._init_gate()
            g._cached_tokens = lambda req: 0
            return g, Req, Queue, seen
        finally:
            for k in env:
                os.environ.pop(k, None)

    def test_overrun_decode_holds_only_with_clamp(self):
        for resid, expect in ((False, []), (True, ['pf'])):
            g, Req, Queue, seen = self._gate(resid)
            if resid:
                for i in range(30):                    # learned history: outputs of 40 tokens
                    r = Req(f'h{i}', 1.0, 100, 100, 40, 40)
                    g._v8_keys_of(r)
                    g._free_request(r)
            g.running = [Req('d', 0.5, 100, 100, 400, 40)]           # 360 tokens past its prediction
            g.waiting = Queue([Req('pf', 3.0, 30000, 0, 0, 40)])
            g.schedule()
            self.assertEqual(seen['waiting'], expect, resid)



class TestBuildV8Tables(unittest.TestCase):
    """analysis/build_v8_tables.py: which session supplies each matrix column."""

    @staticmethod
    def _m():
        sys.path.insert(0, str(ROOT / 'analysis'))
        import build_v8_tables
        return build_v8_tables

    def test_v8_column_depends_on_session(self):
        m = self._m()
        self.assertEqual(m.column('v8h_suite_mixed_s62', 'v8'), 'v8_horizon')
        self.assertEqual(m.column('v8r_suite_mixed_s62', 'v8'), 'v8_sprint2')
        self.assertEqual(m.column('v8h_suite_mixed_s62', 'pr65283_n16'), 'pr65283_n16')

    def test_v8b_v8c_sessions_fold_into_their_trace_as_horizon(self):
        m = self._m()
        self.assertEqual(m.trace_key('v8b_llama8b_suite_mixed_s61_cad'), 'llama8b_suite_mixed_s61')
        self.assertEqual(m.trace_key('v8b_llama8b_pipeline_s61_ctrl'), 'llama8b_pipeline_s61')
        self.assertEqual(m.trace_key('v8c_llama8b_suite_mixed_s61_nooff_r006'), 'llama8b_suite_mixed_s61_nooff_r006')
        self.assertEqual(m.column('v8b_llama8b_suite_mixed_s61_cad', 'v8'), 'v8_horizon')
        self.assertEqual(m.column('v8c_llama8b_suite_mixed_s61_nooff_r006', 'v8'), 'v8_horizon')
        a = m.assign([('v8b_x_cad', ['v8', 'cadence_n16', 'v8_budget']), ('v8h_x', ['v8', 'pr65283_n16']),
                      ('v8r_x', ['v8', 'pr65283_n16'])])
        self.assertEqual(a['v8_horizon'], ('v8h_x', 'v8'))            # v8h beats v8b for the horizon column
        self.assertEqual(a['cadence_n16'], ('v8b_x_cad', 'cadence_n16'))
        self.assertEqual(a['v8_budget'], ('v8b_x_cad', 'v8_budget'))
        self.assertEqual(a['pr65283_n16'], ('v8r_x', 'pr65283_n16'))

    def test_v8d_sessions_stacked_suffixes_and_base_rate_fold(self):
        m = self._m()
        self.assertEqual(m.trace_key('v8d_llama8b_suite_mixed_s61_nooff_r010'), 'llama8b_suite_mixed_s61_nooff')
        self.assertEqual(m.trace_key('v8c_llama8b_suite_mixed_s61_nooff_r006'), 'llama8b_suite_mixed_s61_nooff_r006')
        self.assertEqual(m.trace_key('v8b_suite_mixed_s62_budget_cad'), 'suite_mixed_s62')
        self.assertEqual(m.trace_key('v8c_llama8b_suite_mixed_s61_off20_kv'), 'llama8b_suite_mixed_s61_off20')
        self.assertEqual(m.trace_key('v8h_suite_mixed_s62_r045'), 'suite_mixed_s62_r045')
        self.assertEqual(m.trace_key('v8h_suite_mixed_s62_r030'), 'suite_mixed_s62')            # MoE base 0.30
        self.assertEqual(m.column('v8d_llama8b_suite_mixed_s61_nooff_r010', 'v8_diag'), 'v8_horizon')
        self.assertEqual(m.column('v8d_llama8b_suite_mixed_s61_nooff_r010', 'v8_kv2'), 'v8_kv2')

    def test_v8e_sessions_base_tier_fold_and_unified_columns(self):
        m = self._m()
        self.assertEqual(m.trace_key('v8e_llama8b_suite_mixed_s61_nooff_r010'), 'llama8b_suite_mixed_s61_nooff')
        self.assertEqual(m.trace_key('v8e_llama8b_suite_mixed_s61_off50'), 'llama8b_suite_mixed_s61')  # Dense base tier
        self.assertEqual(m.trace_key('v8d_llama8b_suite_mixed_s61_off50_check'), 'llama8b_suite_mixed_s61')
        self.assertEqual(m.trace_key('v8e_suite_mixed_s62_off100'), 'suite_mixed_s62')                # MoE base tier
        self.assertEqual(m.trace_key('v8d_llama8b_suite_mixed_s61_allbase'), 'llama8b_suite_mixed_s61')
        self.assertEqual(m.trace_key('v8h_llama8b_suite_mixed_s61_off100'), 'llama8b_suite_mixed_s61_off100')
        self.assertEqual(m.trace_key('v8h_llama8b_suite_mixed_s61_off20'), 'llama8b_suite_mixed_s61_off20')
        for arm in ('v8_all', 'v8_kv2_all', 'v8_ord_all', 'v8_budget_all', 'req_all'):
            self.assertIn(arm, m.COLS)
            self.assertEqual(m.column('v8e_x', arm), arm)
        self.assertEqual(m.column('v8e_x', 'v8'), 'v8_horizon')
        self.assertEqual(m.column('v8e_x', 'v8_diag'), 'v8_horizon')
        a = m.assign([('v8e_x', ['v8_diag', 'v8_all', 'v8_kv2_all', 'pr65283_n16']), ('v8h_x', ['v8'])])
        self.assertEqual(a['v8_horizon'], ('v8h_x', 'v8'))
        self.assertEqual(a['v8_all'], ('v8e_x', 'v8_all'))
        self.assertEqual(a['pr65283_n16'], ('v8e_x', 'pr65283_n16'))

    def test_horizon_only_trace_keeps_all_its_baselines(self):
        m = self._m()
        a = m.assign([('v8h_llama8b_suite_mixed_s61_nooff', ['v8', 'v8_ord', 'req_gate_ord_resid', 'pr65283_n16',
                                                             'mars_engine_only'])])
        self.assertEqual(a['v8_horizon'], ('v8h_llama8b_suite_mixed_s61_nooff', 'v8'))
        for col in ('v8_ord', 'req_gate_ord_resid', 'pr65283_n16', 'mars_engine_only'):
            self.assertEqual(a[col], ('v8h_llama8b_suite_mixed_s61_nooff', col))
        self.assertNotIn('v8_sprint2', a)

    def test_v8r_session_wins_shared_baselines_v8h_fills_the_rest(self):
        m = self._m()
        a = m.assign([('v8h_x', ['v8', 'pr65283_n16', 'mars_engine_only']),       # input order must not matter
                      ('v8r_x', ['v8', 'v8_ord', 'pr65283_n16']),
                      ('v8r_x_mars', ['mars_engine_only'])])
        self.assertEqual(a['v8_sprint2'], ('v8r_x', 'v8'))
        self.assertEqual(a['v8_horizon'], ('v8h_x', 'v8'))
        self.assertEqual(a['pr65283_n16'], ('v8r_x', 'pr65283_n16'))
        self.assertEqual(a['v8_ord'], ('v8r_x', 'v8_ord'))
        self.assertIn(a['mars_engine_only'][0], ('v8h_x', 'v8r_x_mars'))

    def test_survivorship_flag(self):
        m = self._m()
        self.assertFalse(m.survivorship_flag({'fcfs': (80, 80), 'v8': (80, 80), 'pr': (79, 80)}))
        self.assertTrue(m.survivorship_flag({'fcfs': (51, 80), 'v8': (68, 80)}))        # < 95% completion
        self.assertTrue(m.survivorship_flag({'fcfs': (300, 300), 'v8': (297, 300)}))    # gap of 3 programs
        self.assertFalse(m.survivorship_flag({'fcfs': (300, 300), 'v8': (298, 300)}))
        self.assertFalse(m.survivorship_flag({}))

    def test_completion_counts_status_ok(self):
        m = self._m()
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'v8.jsonl'
            f.write_text('\n'.join(json.dumps({'program_id': str(i), 'status': 'ok' if i % 4 else 'failed'})
                                    for i in range(8)) + '\n')
            self.assertEqual(m.completion(Path(tmp), 'v8'), (6, 8))

    def test_trace_key_strips_session_prefix_and_harvest_suffix(self):
        m = self._m()
        self.assertEqual(m.trace_key('v8h_llama8b_suite_mixed_s61_r006'), 'llama8b_suite_mixed_s61_r006')
        self.assertEqual(m.trace_key('v8r_llama8b_mixed_s22_nooff_mars'), 'llama8b_mixed_s22_nooff')

    @staticmethod
    def _session(tmp: Path, arms: dict) -> tuple[Path, dict]:
        """Write one fake run dir: arms = {arm: [(program_id, jct_s, status)]}; returns (dir, report dict)."""
        d = tmp / 'v8h_llama8b_drlock_s33_nooff'
        d.mkdir()
        rep = {}
        for arm, progs in arms.items():
            (d / f'{arm}.jsonl').write_text('\n'.join(json.dumps(
                {'program_id': p, 'workload': 'deep_research', 'arrival_s': 0.0, 'end_s': j, 'status': st,
                 'nodes': [{'kind': 'llm', 'output_tokens': 10}]}) for p, j, st in progs) + '\n')
            ok = [j for _, j, st in progs if st == 'ok']
            mu = sum(ok) / len(ok)
            rep[arm] = {'n': len(ok), 'mean': mu, 'p50': mu, 'p95': mu, 'p99': mu, 'by_class': {'deep_research': mu},
                        'ci_mean': [-0.6, -0.4] if arm != 'fcfs' else None}
        return d, rep

    def test_session_table_is_same_session_and_flags_survivorship(self):
        m = self._m()
        with tempfile.TemporaryDirectory() as tmp:
            d, rep = self._session(Path(tmp), {'fcfs': [('a', 100, 'ok'), ('b', 100, 'ok')],
                                               'v8': [('a', 50, 'ok'), ('b', 50, 'ok')],
                                               'pr65283_n16': [('a', 80, 'ok'), ('b', 0, 'failed')]})
            ses, md = m.session_table({d.name: (d, rep)})
        s = ses['v8h_llama8b_drlock_s33_nooff']
        self.assertEqual(s['trace'], 'llama8b_drlock_s33_nooff')
        self.assertEqual(s['kv'], 'tight (no offload)')
        self.assertEqual(s['cells']['v8_horizon']['mean'], -50.0)          # v8 in a v8h session = horizon
        self.assertEqual(s['cells']['pr65283_n16']['mean'], -20.0)
        self.assertEqual(s['cells']['pr65283_n16']['completed']['arm'], [1, 2])
        self.assertTrue(s['survivorship_flag'])                             # 1/2 completed
        self.assertIn('v8h_llama8b_drlock_s33_nooff &#9888;', md)

    @unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'matplotlib not installed')
    def test_seed_points_prefer_same_session_and_mark_fallbacks(self):
        sys.path.insert(0, str(ROOT / 'analysis'))
        import plot_v8_figures as pf
        cell = lambda x: {'mean': x}
        sessions = {'v8h_llama8b_drlock_s33': {'cells': {'v8_horizon': cell(-49), 'pr65283_n16': cell(-13)}},
                    'v8h_llama8b_drlock_s44': {'cells': {'v8_horizon': cell(-26)}}}
        matrix = {'llama8b_drlock_s33': {'cells': {'pr65283_n16': cell(-20)}},
                  'llama8b_drlock_s44': {'cells': {'pr65283_n16': cell(-8)}}}
        groups = {lab: (per, n) for lab, per, n in pf.seed_points(matrix, sessions)}
        per, n = groups['Dense · DR fork-join\noffload']
        self.assertEqual(n, 2)                                              # s55 has no horizon session: absent
        self.assertEqual(per['pr65283_n16'], [('llama8b_drlock_s33', -13, True), ('llama8b_drlock_s44', -8, False)])
        self.assertEqual(per['v8_horizon'], [('llama8b_drlock_s33', -49, True), ('llama8b_drlock_s44', -26, True)])



class TestV8Telemetry(unittest.TestCase):
    """analysis/v8_telemetry.py: Prometheus deltas + the last AIOLOS_GATE_STATS line, old and round-19/21 counters."""

    @staticmethod
    def _m():
        sys.path.insert(0, str(ROOT / 'analysis'))
        import v8_telemetry
        return v8_telemetry

    @staticmethod
    def _arm(d: Path, arm: str, stats: dict | None, comp=(1e6, 3e6), hit=(0.0, 1e6)):
        for tag, (c, h) in (('before', (comp[0], hit[0])), ('after', (comp[1], hit[1]))):
            (d / f'metrics-{arm}-{tag}.prom').write_text(
                f'vllm:prompt_tokens_by_source_total{{source="local_compute"}} {c}\n'
                f'vllm:prompt_tokens_by_source_total{{source="local_cache_hit"}} {h}\n'
                f'vllm:num_preemptions_total{{model="m"}} {2 if tag == "after" else 0}\n')
        if stats is not None:
            (d / f'engine-{arm}.log').write_text('INFO boot\n(EngineCore pid=1) AIOLOS_GATE_STATS ' + json.dumps(stats)
                                                 + '\n')

    def test_legacy_log_has_no_new_fields(self):
        m = self._m()
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self._arm(d, 'v8', {'steps': 10, 'gated_steps': 4, 'prog_paused_s': {'p95': 3.0, 'max': 5.0}})
            r = m.arm_stats(d, 'v8')
        self.assertEqual((r['computed_M'], r['hbm_hit_M'], r['preemptions'], r['gated_share']), (2.0, 1.0, 2, 0.4))
        for k in ('diag_admitted', 'diag_lost_share', 'kv2_holds', 'aw_moved'):
            self.assertNotIn(k, r)

    def test_unified_queue_and_diag_counters(self):
        m = self._m()
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self._arm(d, 'fcfs', None)
            self._arm(d, 'v8_kv2_all', {'steps': 10, 'gated_steps': 1, 'kv_diag_admitted': 50,
                                        'kv_diag_cached_at_arrival': 1000, 'cached_lost_while_waiting': 250,
                                        'kv2_holds_waiting': 3, 'kv2_holds_running_prefill': 4, 'aw_moved': 40,
                                        'aw_blocked_steps': 2, 'aw_blocked_req_steps': 5})
            r = m.arm_stats(d, 'v8_kv2_all')
            self.assertEqual(m.horizon_arm(d), 'v8')                     # nothing better on disk: legacy default
            self._arm(d, 'v8_all', {'steps': 1, 'gated_steps': 0})
            self.assertEqual(m.horizon_arm(d), 'v8_all')
            self._arm(d, 'v8_diag', {'steps': 1, 'gated_steps': 0})
            self.assertEqual(m.horizon_arm(d), 'v8_diag')
        self.assertEqual((r['diag_admitted'], r['diag_lost_share'], r['kv2_holds'], r['aw_moved'],
                          r['aw_blocked_req_steps']), (50, 0.25, 7, 40, 5))


class TestKvResidency(unittest.TestCase):
    """v8_core.kv_residency_holds (Price 2: HBM working-set admission as ski rental) -- pure function."""

    @staticmethod
    def _c():
        sys.path.insert(0, str(ROOT / 'engine_hook'))
        import v8_core
        return v8_core

    SPT = 1 / 12000

    def test_dormant_with_cpu_tier_when_it_fits_and_when_nothing_runs(self):
        c = self._c()
        warm = [c.WarmProg('A', 20000)]
        cands = [('w', 'X', 30000, 0.0)]
        self.assertEqual(c.kv_residency_holds(cands, warm, 40000, self.SPT, True, True, 10), (set(), []))
        self.assertEqual(c.kv_residency_holds(cands, warm, 100000, self.SPT, True, False, 10), (set(), []))
        self.assertEqual(c.kv_residency_holds(cands, warm, 40000, self.SPT, False, False, 10), (set(), []))

    def test_head_of_queue_cold_request_is_held_too(self):
        """Catch 2: no index-0 exemption -- the head would otherwise evict one warm prefix per step."""
        c = self._c()
        held, ev = c.kv_residency_holds([('w', 'X', 20000, 0.0)], [c.WarmProg('A', 30000)], 40000, self.SPT,
                                        True, False, 10)
        self.assertEqual((held, ev), ({'w'}, []))

    def test_ski_rental_admits_once_accrued_wait_reaches_the_eviction_externality(self):
        c = self._c()
        buy = self.SPT * 30000 * (1 + 10)                       # victim A's recompute x (1 + active programs)
        held, ev = c.kv_residency_holds([('w', 'X', 20000, buy - 0.01)], [c.WarmProg('A', 30000)], 40000,
                                        self.SPT, True, False, 10)
        self.assertEqual(held, {'w'})
        held, ev = c.kv_residency_holds([('w', 'X', 20000, buy)], [c.WarmProg('A', 30000)], 40000, self.SPT,
                                        True, False, 10)
        self.assertEqual((held, ev), (set(), ['A']))

    def test_returning_request_pins_its_prefix_and_leaves_the_victim_pool(self):
        """Catch 3b: admitting a returning call moves its warm prefix to running: truly_free changes only by its
        own need, and a later cold call can no longer 'evict' that prefix."""
        c = self._c()
        warm = [c.WarmProg('A', 30000), c.WarmProg('B', 5000)]
        # free 45k incl. 35k warm -> truly free 10k; A returns (need 600) -> pinned; cold X needs 9k: fits in 9.4k
        held, ev = c.kv_residency_holds([('a2', 'A', 600, 0.0), ('x', 'X', 9000, 0.0)], warm, 45000, self.SPT,
                                        True, False, 5)
        self.assertEqual((held, ev), (set(), []))
        # cold Y needs 12k: short 2.6k -> only B is a victim now (A is pinned), held
        held, ev = c.kv_residency_holds([('a2', 'A', 600, 0.0), ('y', 'Y', 12000, 0.0)], warm, 45000, self.SPT,
                                        True, False, 5)
        self.assertEqual(held, {'y'})

    def test_oldest_idle_evicted_first_and_small_requests_pass_a_held_one(self):
        c = self._c()
        warm = [c.WarmProg('old', 10000), c.WarmProg('new', 10000)]
        held, ev = c.kv_residency_holds([('cold', 'X', 15000, 0.0), ('small', 'Y', 2000, 0.0)], warm, 30000,
                                        self.SPT, True, False, 4)
        self.assertEqual((held, ev), ({'cold'}, []))

    def test_fork_siblings_never_victims_of_their_own_program(self):
        c = self._c()
        held, ev = c.kv_residency_holds([('w', 'A', 20000, 0.0)], [c.WarmProg('A', 30000)], 40000, self.SPT, True,
                                        False, 4)
        self.assertEqual((held, ev), (set(), []))

    def test_calibrated_qwen_tight_kv_scenario(self):
        """Trace-calibrated (v8h_suite_mixed_s62_nooff): s_per_tok 8.33e-5 (asus01 calibration.env), 264,368 HBM KV
        tokens, swe_loop contexts p50 14.7k, idle gaps p50 0.4 s; 15 running calls hold 110k tokens, 8 swe programs
        are tool-waiting with 15k-token prefixes (120k warm) -> 34.4k truly free; 25 active programs; 30 ms steps."""
        c = self._c()
        spt, free, n_active, step = 0.0000833, 264368 - 110000, 25, 0.03
        warm = [c.WarmProg(f'swe{i}', 15000) for i in range(8)]
        # a cold deep_research synthesis (40k) would evict the oldest swe prefix (short 5.6k -> victim 15k)
        buy = spt * 15000 * (1 + n_active)
        self.assertAlmostEqual(buy, 32.5, places=1)
        # returning swe turns (600 tokens) sail through every step; the cold call is held until its rent reaches buy
        accrued, admitted_at = 0.0, None
        for k in range(2000):
            held, ev = c.kv_residency_holds([('swe0_turn', 'swe0', 600, 0.0), ('dr', 'DR', 40000, accrued)],
                                            [w for w in warm if w.prog != 'swe0'] + [c.WarmProg('swe0', 15000)],
                                            free, spt, True, False, n_active)
            self.assertNotIn('swe0_turn', held)
            if 'dr' not in held:
                admitted_at = k
                self.assertEqual(len(ev), 1)                     # exactly one (oldest) swe prefix evicted
                break
            accrued += step
        self.assertIsNotNone(admitted_at)                        # bounded wait (starvation-free)
        self.assertAlmostEqual(admitted_at * step, buy, delta=step)
        # a program ending frees its 15k: 34.4k + 15k truly free -> the 40k call enters without evicting anyone
        held, ev = c.kv_residency_holds([('dr', 'DR', 40000, 0.0)], warm[1:], free, spt, True, False, n_active)
        self.assertEqual((held, ev), (set(), []))
        # CPU tier present: zero holds
        self.assertEqual(c.kv_residency_holds([('dr', 'DR', 40000, 0.0)], warm, free, spt, True, True, n_active),
                         (set(), []))


class TestAllWaiting(unittest.TestCase):
    """AIOLOS_ALL_WAITING (round 21) on a fake of vLLM 0.30's two waiting queues: structured-output calls start in
    skipped_waiting (WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR), FCFS drains skipped_waiting before waiting, blocked
    requests are promoted (or re-skipped) on whichever queue they are popped from, step-skipped requests are
    prepended back to skipped_waiting with extendleft, admission sets num_computed_tokens = hit + scheduled."""

    BLOCKED = ('WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR', 'WAITING_FOR_REMOTE_KVS', 'WAITING_FOR_STREAMING_REQ')

    def _sched(self, allw: bool, v8kv: str = '0', diag: str = '1', rule: str = 'horizon', req_mode: bool = False,
               free_blocks: int = 5000):
        import collections
        import os
        import types
        sys.path.insert(0, str(ROOT / 'engine_hook'))
        import prio_gate
        env = {'AIOLOS_ORDER_WAITING': '1', 'AIOLOS_PREFILL_S_PER_TOK': '0.000151699',
               'AIOLOS_ALL_WAITING': '1' if allw else '0', 'AIOLOS_KV_DIAG': diag}
        if req_mode:
            env.update({'AIOLOS_V7_RESID': '1', 'AIOLOS_GATE_RULE': 'sprint2'})
        else:
            env.update({'AIOLOS_V8': '1', 'AIOLOS_V8_KV': v8kv, 'AIOLOS_V8_RULE': rule})
        os.environ.update(env)
        try:
            cache: dict = {}
            seen: dict = {'cap': 1000}
            finished_recving: set = set()
            st = lambda n: types.SimpleNamespace(name=n)

            class Block:
                def __init__(self, ref):
                    self.ref_cnt, self.is_null = ref, False

            class Coord:
                def find_longest_cache_hit(self_, hashes, maxlen):
                    b = cache.get(hashes[0], []) if hashes else []
                    return (b,), 16 * len(b), 0

            class SO:
                def __init__(self, ready=True, err=False):
                    self.is_grammar_ready = ready
                    self.grammar = Exception('bad schema') if err else ('G' if ready else None)

            class Req:
                def __init__(self, rid, prog, prompt, computed=0, out=0, new=None, structured=False,
                             status='WAITING', ready=True, err=False, rank=None):
                    self.request_id, self.num_prompt_tokens, self.num_computed_tokens = rid, prompt, computed
                    self.num_output_tokens, self.num_tokens, self.block_hashes = out, prompt + out, [rid]
                    self.status = st(status)
                    self.structured_output_request = SO(ready, err) if structured else None
                    x = {'aiolos_prog_id': prog, 'aiolos_new_tokens': prompt if new is None else new,
                         'aiolos_structured': structured}
                    if rank is not None:
                        x['aiolos_rank'] = rank
                    self.sampling_params = types.SimpleNamespace(extra_args=x)

            class FQ(collections.deque):                     # vLLM 0.30 FCFSRequestQueue semantics
                def add_request(self, r):
                    self.append(r)

                def pop_request(self):
                    return self.popleft()

                def peek_request(self):
                    return self[0]

                def prepend_request(self, r):
                    self.appendleft(r)

                def prepend_requests(self, q):
                    self.extendleft(q)

                def remove_requests(self, rs):
                    rs = set(rs)
                    keep = [r for r in self if r not in rs]
                    self.clear()
                    self.extend(keep)

            pool = types.SimpleNamespace(get_num_free_blocks=lambda: free_blocks)
            BL = self.BLOCKED

            class Base:
                block_size = 16
                max_num_running_reqs = 256
                kv_cache_manager = types.SimpleNamespace(block_pool=pool, usage=0.9, coordinator=Coord())

                def _promote(self, r):
                    if r.status.name == 'WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR':
                        so = r.structured_output_request
                        if so is None or so.grammar is None or isinstance(so.grammar, Exception):
                            return False
                    elif r.status.name == 'WAITING_FOR_REMOTE_KVS':
                        if r.request_id not in finished_recving:
                            return False
                    else:
                        return False
                    r.status = st('WAITING')
                    return True

                def schedule(self, throttle_prefills=False):
                    seen['running'] = [r.request_id for r in self.running]
                    seen['waiting'] = [r.request_id for r in self.waiting]
                    seen['skipped'] = [r.request_id for r in self.skipped_waiting]
                    step_skipped, admitted, sched = FQ(), [], {}
                    while (self.waiting or self.skipped_waiting) and len(admitted) < seen['cap']:
                        q = self.skipped_waiting or self.waiting          # FCFS: skipped first
                        r = q.peek_request()
                        if r.status.name in BL and not self._promote(r):
                            q.pop_request()
                            step_skipped.prepend_request(r)
                            continue
                        q.pop_request()
                        hit = 16 * len(cache.get(r.request_id, []))
                        sched[r.request_id] = min(512, r.num_prompt_tokens - hit)
                        r.num_computed_tokens = hit + sched[r.request_id]
                        self.running.append(r)
                        admitted.append(r.request_id)
                    if step_skipped:
                        self.skipped_waiting.prepend_requests(step_skipped)
                    seen['admitted'] = admitted
                    return types.SimpleNamespace(num_scheduled_tokens=sched)

                def _free_request(self, request, delay_free_blocks=False):
                    return None, None

            class Gate(prio_gate.PrioGateMixin, Base):
                pass

            g = Gate()
            g.connector = None
            g.running, g.waiting, g.skipped_waiting = [], FQ(), FQ()
            g._init_gate()
            return types.SimpleNamespace(g=g, Req=Req, seen=seen, cache=cache, Block=Block, FQ=FQ,
                                         finished_recving=finished_recving)
        finally:
            for k in env:
                os.environ.pop(k, None)

    @staticmethod
    def _ids(g):
        ids = [r.request_id for r in list(g.running) + list(g.waiting) + list(g.skipped_waiting)]
        return ids

    def _two_queue(self, t, w, sk):
        t.g.waiting = t.FQ(w)
        t.g.skipped_waiting = t.FQ(sk)

    # --- legacy -----------------------------------------------------------------------------------------------
    def test_flag_off_keeps_the_structured_bypass_and_no_new_state(self):
        t = self._sched(False)
        R = t.Req
        self._two_queue(t, [R('dr', 'D', 300)], [R('swe', 'S', 20000, structured=True, status=self.BLOCKED[0])])
        t.g.schedule()
        self.assertEqual(t.seen['admitted'], ['swe', 'dr'])                  # vLLM: skipped_waiting first
        self.assertNotIn('aw_moved', t.g._stats)
        self.assertEqual(t.g._stats['kv_diag_admitted'], 1)                  # legacy counters see only self.waiting

    # --- unified order ------------------------------------------------------------------------------------------
    def test_small_unstructured_beats_huge_cold_structured(self):
        t = self._sched(True)
        R = t.Req
        self._two_queue(t, [R('dr', 'D', 300)], [R('swe', 'S', 20000, structured=True, status=self.BLOCKED[0])])
        t.g.schedule()
        self.assertEqual(t.seen['skipped'], [])                              # moved: grammar ready
        self.assertEqual(t.seen['admitted'], ['dr', 'swe'])
        self.assertEqual(t.g._stats['aw_moved'], 1)

    def test_small_returning_structured_beats_huge_cold_unstructured(self):
        t = self._sched(True)
        R = t.Req
        t.cache['swe'] = [t.Block(0) for _ in range(938)]                   # 15,008 resident tokens
        self._two_queue(t, [R('dr', 'D', 20000)],
                        [R('swe', 'S', 15600, new=600, structured=True, status=self.BLOCKED[0])])
        t.g.schedule()
        self.assertEqual(t.seen['admitted'], ['swe', 'dr'])

    def test_req_all_orders_both_queues_by_rank(self):
        legacy, unified = self._sched(False, req_mode=True), self._sched(True, req_mode=True)
        for t in (legacy, unified):
            R = t.Req
            self._two_queue(t, [R('small', 'A', 300, rank=1.0)],
                            [R('big', 'B', 20000, structured=True, status=self.BLOCKED[0], rank=5.0)])
            t.g.schedule()
        self.assertEqual(legacy.seen['admitted'], ['big', 'small'])
        self.assertEqual(unified.seen['admitted'], ['small', 'big'])
        self.assertEqual(unified.g._stats['kv_diag_admitted'], 2)

    # --- Price 1 on structured requests ---------------------------------------------------------------------------
    def _backlog(self, allw):
        """10 programs decoding short calls vs one 2k-token STRUCTURED prefill (horizon holds it, see TestV8Engine)."""
        t = self._sched(allw)
        R = t.Req
        for i in range(30):
            r = R(f'h{i}', f'H{i}', 100, 100, 40, 100)
            t.g._v8_keys_of(r)
            t.g._free_request(r)
        t.g.running = [R(f'd{i}', f'D{i}', 100, 109, 10, 100) for i in range(10)]
        self._two_queue(t, [], [R('pf', 'A', 2000, structured=True, status=self.BLOCKED[0])])
        before = sorted(self._ids(t.g))
        t.g.schedule()
        return t, before

    def test_price1_holds_structured_prefill_and_restores_it_once(self):
        t, before = self._backlog(True)
        self.assertEqual(t.seen['admitted'], [])                             # held: invisible to vLLM this step
        self.assertEqual([r.request_id for r in t.g.waiting], ['pf'])       # restored exactly once
        self.assertEqual(list(t.g.skipped_waiting), [])
        self.assertEqual(sorted(self._ids(t.g)), before)
        self.assertEqual(t.g.max_num_running_reqs, 256)                      # no cap leak

    def test_flag_off_structured_prefill_bypasses_price1(self):
        t, _ = self._backlog(False)
        self.assertEqual(t.seen['admitted'], ['pf'])

    # --- Price 2' on structured returning turns ---------------------------------------------------------------
    def test_kv2_all_protects_structured_returning_turn(self):
        t = self._sched(True, v8kv='2')
        R = t.Req
        t.cache['swe'] = [t.Block(0) for _ in range(938)]
        t.g.running = [R('D', 'PD', 100, 4099, 4000), R('C', 'PC', 20000, 8192)]
        self._two_queue(t, [R('X', 'PX', 20000)],
                        [R('swe', 'S', 15600, new=600, structured=True, status=self.BLOCKED[0])])
        t.g.schedule()
        self.assertEqual(t.seen['running'], ['D'])                           # cold running prefill C paused
        self.assertEqual(t.seen['admitted'], ['swe'])                        # X held, swe admitted
        self.assertEqual(t.g._stats['kv2_holds_waiting'], 1)
        self.assertEqual(t.g._stats['kv2_holds_running_prefill'], 1)
        self.assertEqual(t.g._stats['kv_diag_admitted'], 1)
        self.assertEqual(t.g._stats['cached_lost_while_waiting'], 0)
        self.assertEqual(t.g._stats['kv_diag_cached_at_arrival'], 15008)
        self.assertEqual([r.request_id for r in t.g.waiting], ['X'])
        self.assertEqual(sorted(r.request_id for r in t.g.running), ['C', 'D', 'swe'])

    def test_kv2_legacy_cannot_see_structured_turn(self):
        t = self._sched(False, v8kv='2')
        R = t.Req
        t.cache['swe'] = [t.Block(0) for _ in range(938)]
        t.g.running = [R('D', 'PD', 100, 4099, 4000), R('C', 'PC', 20000, 8192)]
        self._two_queue(t, [R('X', 'PX', 20000)],
                        [R('swe', 'S', 15600, new=600, structured=True, status=self.BLOCKED[0])])
        t.g.schedule()
        self.assertEqual(t.g._stats['kv2_protect_steps'], 0)
        self.assertEqual(t.seen['admitted'][0], 'swe')                       # admitted only by the bypass

    # --- diagnostics cover every admission -------------------------------------------------------------------
    def test_diag_counts_structured_and_unstructured_admissions(self):
        for allw, expect in ((False, 2), (True, 5)):
            t = self._sched(allw)
            R = t.Req
            self._two_queue(t, [R('u1', 'A', 300), R('u2', 'B', 400)],
                            [R(f's{i}', f'S{i}', 500, structured=True, status=self.BLOCKED[0]) for i in range(3)])
            t.g.schedule()
            self.assertEqual(len(t.seen['admitted']), 5)
            self.assertEqual(t.g._stats['kv_diag_admitted'], expect, allw)

    def test_cached_lost_while_waiting_for_a_structured_call(self):
        t = self._sched(True)
        R = t.Req
        t.cache['swe'] = [t.Block(0) for _ in range(938)]
        t.seen['cap'] = 1
        self._two_queue(t, [R('a', 'A', 300)],
                        [R('swe', 'S', 15600, new=600, structured=True, status=self.BLOCKED[0])])
        t.g.schedule()                                                       # one admission per step: 'a' first
        self.assertEqual(t.seen['admitted'], ['a'])
        t.cache['swe'] = []                                                  # evicted while it waited
        t.g.schedule()                                                       # held while 'a' finishes (true 15600 prefill)
        self.assertEqual(t.seen['admitted'], [])
        t.g.running.clear()
        t.g.schedule()
        self.assertEqual(t.seen['admitted'], ['swe'])
        self.assertEqual(t.g._stats['cached_lost_while_waiting'], 15008)

    # --- blocked requests: never moved, never lost, never duplicated -------------------------------------------
    def test_blocked_requests_stay_in_skipped_and_are_promoted_later(self):
        t = self._sched(True)
        R = t.Req
        reqs = [R('pending', 'A', 900, structured=True, status=self.BLOCKED[0], ready=False),
                R('kvload', 'B', 900, status='WAITING_FOR_REMOTE_KVS'),
                R('badgrammar', 'C', 900, structured=True, status=self.BLOCKED[0], err=True),
                R('stream', 'E', 900, status='WAITING_FOR_STREAMING_REQ'),
                R('ready', 'D', 900, structured=True, status=self.BLOCKED[0])]
        self._two_queue(t, [R('u', 'U', 300)], reqs)
        before = sorted(self._ids(t.g))
        t.g.schedule()
        self.assertEqual(sorted(t.seen['skipped']), ['badgrammar', 'kvload', 'pending', 'stream'])
        self.assertEqual(sorted(t.seen['admitted']), ['ready', 'u'])
        self.assertEqual(t.g._stats['aw_moved'], 1)
        ids = self._ids(t.g)
        self.assertEqual(sorted(ids), before)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(t.g._stats['kv_diag_admitted'], 2)                  # blocked ones are not counted
        reqs[0].structured_output_request.is_grammar_ready = True            # grammar compiled
        reqs[0].structured_output_request.grammar = 'G'
        t.finished_recving.add('kvload')                                     # async KV load done
        t.g.schedule()
        self.assertIn('pending', t.seen['admitted'])
        self.assertIn('kvload', t.seen['admitted'])                          # promoted by vLLM from skipped_waiting
        self.assertEqual(sorted(r.request_id for r in t.g.skipped_waiting), ['badgrammar', 'stream'])
        ids = self._ids(t.g)
        self.assertEqual(sorted(ids), before)
        self.assertEqual(len(ids), len(set(ids)))

    def test_grammar_ready_flag_without_grammar_is_not_moved(self):
        """StructuredOutputRequest._check_grammar_completion() is True when _grammar is None, while .grammar is None and
        vLLM's _try_promote_blocked_waiting_request refuses (grammar is None -> False): the move predicate must agree,
        or the request would sit in self.waiting and be re-skipped by vLLM every step."""
        t = self._sched(True)
        R = t.Req
        odd = R('odd', 'A', 900, structured=True, status=self.BLOCKED[0])
        odd.structured_output_request.is_grammar_ready = True
        odd.structured_output_request.grammar = None
        self._two_queue(t, [R('u', 'U', 300)], [odd])
        self.assertFalse(t.g._aw_movable(odd))
        t.g.schedule()
        self.assertEqual(t.seen['skipped'], ['odd'])                      # not moved
        self.assertEqual(t.seen['admitted'], ['u'])                       # and vLLM did not promote it either
        self.assertEqual(t.g._stats['aw_moved'], 0)
        self.assertEqual([r.request_id for r in t.g.skipped_waiting], ['odd'])
        odd.structured_output_request.grammar = 'G'                       # compiled
        t.g.schedule()
        self.assertEqual(t.seen['admitted'], ['odd'])
        self.assertEqual(t.g._stats['aw_moved'], 1)

    def _ungated_stats_lines(self, allw: bool, diag: str):
        import contextlib
        import io
        import os
        os.environ.update({'AIOLOS_GATE_OFF': '1', 'AIOLOS_STATS_EVERY_S': '0'})
        try:
            t = self._sched(allw, diag=diag)
        finally:
            for k in ('AIOLOS_GATE_OFF', 'AIOLOS_STATS_EVERY_S'):
                os.environ.pop(k, None)
        R = t.Req
        self._two_queue(t, [R('dr', 'D', 300)], [R('swe', 'S', 20000, structured=True, status=self.BLOCKED[0])])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            t.g.schedule()
        return [l for l in buf.getvalue().splitlines() if l.startswith('AIOLOS_GATE_STATS')]

    def test_ordering_only_all_waiting_arm_emits_gate_stats(self):
        """v8_ord_all (GATE_OFF + ALL_WAITING + KV_DIAG) must print AIOLOS_GATE_STATS so aw_* / kv_diag_* reach the
        engine log; legacy v8_ord (both flags off) stays silent, as in every pre-round-21 log."""
        lines = self._ungated_stats_lines(True, '1')
        self.assertEqual(len(lines), 1)
        st = json.loads(lines[0].split('AIOLOS_GATE_STATS ', 1)[1])
        self.assertEqual(st['aw_moved'], 1)
        self.assertEqual(st['kv_diag_admitted'], 2)
        self.assertEqual(self._ungated_stats_lines(False, '0'), [])

    def test_ungated_ordering_arm_records_diagnostics(self):
        import os
        os.environ['AIOLOS_GATE_OFF'] = '1'
        try:
            t = self._sched(True)
        finally:
            os.environ.pop('AIOLOS_GATE_OFF', None)
        R = t.Req
        self._two_queue(t, [R('dr', 'D', 300)], [R('swe', 'S', 20000, structured=True, status=self.BLOCKED[0])])
        t.g.schedule()
        self.assertEqual(t.seen['admitted'], ['dr', 'swe'])
        self.assertEqual(t.g._stats['kv_diag_admitted'], 2)


class TestResidentFirst(unittest.TestCase):
    """v8_core.resident_first_holds (Price 2', AIOLOS_V8_KV=2) -- pure function."""

    @staticmethod
    def _c():
        sys.path.insert(0, str(ROOT / 'engine_hook'))
        import v8_core
        return v8_core

    SPT, STEP = 0.000151699, 0.03          # Llama-3.1-8B calibration (asus04), ~30 ms decode step

    def test_no_resident_waiter_means_no_action(self):
        c = self._c()
        self.assertEqual(c.resident_first_holds([('x', 0, 20000), ('y', 0, 900)], ['r'], 5, 40000, self.SPT, self.STEP,
                                                {}, False), (set(), set(), 0.0))

    def test_resident_waiter_protected_cold_waiting_and_running_prefill_held(self):
        c = self._c()
        P, held, buy = c.resident_first_holds([('x', 0, 20000), ('swe', 15000, 600)], ['cold_pf'], 5, 40000,
                                              self.SPT, self.STEP, {}, False)
        self.assertEqual((P, held), ({'swe'}, {'x', 'cold_pf'}))
        self.assertAlmostEqual(buy, self.SPT * 15000)

    def test_pinned_or_tiny_resident_prefix_is_not_protected(self):
        """a shared system prompt pinned by running requests has 0 at-risk tokens; a 100-token hit is worth less
        than one step (ski rental with a one-step rent)."""
        c = self._c()
        self.assertEqual(c.resident_first_holds([('api', 0, 800), ('x', 0, 9000)], [], 5, 40000, self.SPT, self.STEP,
                                                {}, False)[1], set())
        self.assertEqual(c.resident_first_holds([('api', 112, 800), ('x', 0, 9000)], [], 5, 40000, self.SPT,
                                                self.STEP, {}, False)[1], set())

    def test_hold_ends_when_accrued_rent_reaches_the_recompute_at_risk(self):
        c = self._c()
        buy = self.SPT * 15000
        W = [('x', 0, 20000), ('swe', 15000, 600)]
        self.assertIn('x', c.resident_first_holds(W, [], 5, 40000, self.SPT, self.STEP, {'x': buy - 0.01}, False)[1])
        self.assertNotIn('x', c.resident_first_holds(W, [], 5, 40000, self.SPT, self.STEP, {'x': buy}, False)[1])

    def test_dormant_with_cpu_tier(self):
        c = self._c()
        self.assertEqual(c.resident_first_holds([('x', 0, 20000), ('swe', 15000, 600)], ['r'], 5, 40000, self.SPT,
                                                self.STEP, {}, True), (set(), set(), 0.0))

    def test_no_hold_when_nothing_can_make_progress(self):
        """no decoder will free blocks and the protected waiter does not fit: holding would deadlock."""
        c = self._c()
        P, held, _ = c.resident_first_holds([('x', 0, 20000), ('swe', 15000, 30000)], ['r'], 0, 40000, self.SPT,
                                            self.STEP, {}, False)
        self.assertEqual((P, held), ({'swe'}, set()))
        P, held, _ = c.resident_first_holds([('x', 0, 20000), ('swe', 15000, 600)], ['r'], 0, 40000, self.SPT,
                                            self.STEP, {}, False)
        self.assertEqual(held, {'x', 'r'})              # it fits: it is admitted this step, holding is progress


class TestV8Kv2Engine(unittest.TestCase):
    """prio_gate with AIOLOS_V8_KV=2 (Price 2') and AIOLOS_KV_DIAG=1 on a fake vLLM block pool / admission."""

    def _sched(self, mode: str, diag: str = '0', connector=None, free_blocks: int = 2500):
        import collections
        import os
        sys.path.insert(0, str(ROOT / 'engine_hook'))
        import prio_gate
        env = {'AIOLOS_V8': '1', 'AIOLOS_ORDER_WAITING': '1', 'AIOLOS_PREFILL_S_PER_TOK': '0.000151699',
               'AIOLOS_V8_KV': mode, 'AIOLOS_KV_DIAG': diag}
        os.environ.update(env)
        try:
            cache: dict = {}                        # rid -> list of fake blocks (the request's cached prefix)
            seen: dict = {'admit': False}

            class Block:
                def __init__(self, ref):
                    self.ref_cnt, self.is_null = ref, False

            class Coord:
                def find_longest_cache_hit(self_, hashes, maxlen):
                    b = cache.get(hashes[0], []) if hashes else []
                    return (b,), 16 * len(b), 0

            class Req:
                def __init__(self, rid, prog, prompt, computed=0, out=0, new=None):
                    self.request_id, self.num_prompt_tokens, self.num_computed_tokens = rid, prompt, computed
                    self.num_output_tokens, self.num_tokens, self.block_hashes = out, prompt + out, [rid]
                    self.status = type('S', (), {'name': 'FINISHED_STOPPED'})()
                    self.sampling_params = type('SP', (), {'extra_args': {
                        'aiolos_prog_id': prog, 'aiolos_new_tokens': prompt if new is None else new,
                        'aiolos_structured': False}})()

            class Queue(collections.deque):
                def remove_requests(self, rs):
                    for r in rs:
                        self.remove(r)

                def prepend_request(self, r):
                    self.appendleft(r)

            pool = type('BP', (), {'get_num_free_blocks': lambda self_: free_blocks})()

            class Base:
                block_size = 16
                kv_cache_manager = type('KM', (), {'block_pool': pool, 'usage': 0.9, 'coordinator': Coord()})()

                def schedule(self, throttle_prefills=False):
                    seen['waiting'] = [r.request_id for r in self.waiting]
                    seen['running'] = [r.request_id for r in self.running]
                    sched = {}
                    if seen['admit']:                # vLLM semantics: computed = prefix hit, then += scheduled
                        for r in list(self.waiting):
                            r.num_computed_tokens = 16 * len(cache.get(r.request_id, []))
                            sched[r.request_id] = min(512, r.num_prompt_tokens - r.num_computed_tokens)
                            r.num_computed_tokens += sched[r.request_id]
                            self.running.append(r)
                        self.waiting.clear()
                    return type('O', (), {'num_scheduled_tokens': sched})()

                def _free_request(self, request, delay_free_blocks=False):
                    return None, None

            class Gate(prio_gate.PrioGateMixin, Base):
                pass

            g = Gate()
            g.connector = connector
            g._init_gate()
            return g, Req, Queue, seen, cache, Block
        finally:
            for k in env:
                os.environ.pop(k, None)

    def _scenario(self, g, Req, Queue, cache, Block, pinned=False):
        """D decodes a long answer; C is a cold 20k prompt half-way through chunked prefill; waiting: a cold 20k
        request X and a returning swe turn R (15,600-token prompt, 15,008 tokens resident, ref_cnt 0 unless pinned)."""
        cache['R'] = [Block(1 if pinned else 0) for _ in range(938)]
        g.running = [Req('D', 'PD', 100, 4099, 4000), Req('C', 'PC', 20000, 8192)]
        g.waiting = Queue([Req('X', 'PX', 20000), Req('R', 'PR', 15600, new=600)])
        g.schedule()

    def test_default_v8_has_no_kv2_or_diag_state(self):
        g, Req, Queue, seen, cache, Block = self._sched('0')
        self.assertFalse(g._v8_kv2 or g._kv_diag or g._v8_kv)
        self._scenario(g, Req, Queue, cache, Block)
        self.assertEqual(seen['waiting'], ['R', 'X'])
        self.assertEqual(seen['running'], ['D', 'C'])
        self.assertNotIn('kv_wait_resident', g._stats)

    def test_kv2_protects_resident_waiter_and_pauses_cold_prefills(self):
        g, Req, Queue, seen, cache, Block = self._sched('2')
        self._scenario(g, Req, Queue, cache, Block)
        self.assertEqual(seen['waiting'], ['R'])                 # X held
        self.assertEqual(seen['running'], ['D'])                 # C's chunked prefill paused this step
        self.assertEqual(g._stats['kv2_holds_waiting'], 1)
        self.assertEqual(g._stats['kv2_holds_running_prefill'], 1)
        self.assertEqual(set(g._kv2_since), {'X', 'C'})

    def test_kv2_ignores_pinned_prefix(self):
        g, Req, Queue, seen, cache, Block = self._sched('2')
        self._scenario(g, Req, Queue, cache, Block, pinned=True)
        self.assertEqual(seen['waiting'], ['R', 'X'])
        self.assertEqual(g._stats['kv2_protect_steps'], 0)

    def test_kv2_dormant_with_cpu_tier(self):
        g, Req, Queue, seen, cache, Block = self._sched('2', connector=object())
        self._scenario(g, Req, Queue, cache, Block)
        self.assertEqual(seen['waiting'], ['R', 'X'])
        self.assertGreaterEqual(g._stats['kv2_dormant_offload'], 1)

    def test_rent_clock_resets_only_on_admission(self):
        import time
        g, Req, Queue, seen, cache, Block = self._sched('2')
        self._scenario(g, Req, Queue, cache, Block)
        t_x = g._kv2_since['X']
        cache['R'] = []                                          # R no longer resident: no protection this step,
        g.schedule()                                             # X not held but not admitted (no admission yet)
        self.assertEqual(g._kv2_since.get('X'), t_x)             # clock kept: not admitted
        seen['admit'] = True
        g.schedule()                                             # X admitted
        self.assertNotIn('X', g._kv2_since)
        self.assertLessEqual(time.monotonic() - t_x, 5)

    def test_diag_counts_cached_tokens_lost_while_waiting_on_plain_v8(self):
        """AIOLOS_KV_DIAG=1 on v8: R arrives with 15,008 resident tokens, its blocks are evicted before admission,
        it is admitted with no hit -> cached_lost_while_waiting = 15,008 (scheduled tokens are not mistaken for
        hits); decisions are those of plain v8."""
        g, Req, Queue, seen, cache, Block = self._sched('0', diag='1')
        self.assertTrue(g._kv_diag and not g._v8_kv2)
        self._scenario(g, Req, Queue, cache, Block)
        self.assertEqual(seen['waiting'], ['R', 'X'])
        self.assertGreaterEqual(g._stats['kv_wait_resident'], 1)
        cache['R'] = []
        seen['admit'] = True
        g.schedule()
        self.assertEqual(g._stats['kv_diag_admitted'], 2)
        self.assertEqual(g._stats['kv_diag_cached_at_arrival'], 15008)
        self.assertEqual(g._stats['cached_lost_while_waiting'], 15008)
        self.assertEqual(g._stats['kv_diag_lost_admissions'], 1)

    def test_diag_no_loss_when_prefix_survives(self):
        g, Req, Queue, seen, cache, Block = self._sched('2')
        self._scenario(g, Req, Queue, cache, Block)
        seen['admit'] = True
        g.schedule()
        self.assertEqual(g._stats['cached_lost_while_waiting'], 0)
        self.assertGreaterEqual(g._stats['kv_diag_admitted'], 1)


class TestKvLruSim(unittest.TestCase):
    """analysis/kv_lru_sim.py: trace-calibrated block-level mechanism check of Price 2' (Dense tight-KV: 209,488
    HBM tokens, asus04 Llama-8B step model, swe contexts 12-20k with 600 new tokens per turn and 0.5 s tool gaps,
    cold prompts 2-16k). 3 seeds x 600 s."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / 'analysis'))
        import kv_lru_sim
        cls.R = {pol: [kv_lru_sim.simulate(pol, seed=s, cold_rate=0.25) for s in (0, 1, 2)]
                 for pol in ('v8', 'kv2', 'kv2_wait_only')}

    def m(self, pol, key):
        return sum(r[key] for r in self.R[pol]) / len(self.R[pol])

    def test_saturated_regime(self):
        for pol in self.R:
            self.assertGreaterEqual(self.m(pol, 'kv_at_swe_arrival_mean'), 0.75)

    def test_kv2_raises_retention_at_the_same_kv_level(self):
        self.assertGreaterEqual(self.m('kv2', 'retention'), self.m('v8', 'retention') + 0.10)
        self.assertLess(abs(self.m('kv2', 'kv_at_swe_arrival_mean') - self.m('v8', 'kv_at_swe_arrival_mean')), 0.05)

    def test_waiting_only_holds_reproduce_the_real_gpu_null_result_of_v8_kv(self):
        self.assertLess(self.m('kv2_wait_only', 'retention'), self.m('v8', 'retention') + 0.08)

    def test_no_deadlock_and_bounded_hold(self):
        for pol, rs in self.R.items():
            for r in rs:
                self.assertEqual(r['unfinished'], 0, pol)
                self.assertLessEqual(r['max_hold_s'], r['hold_bound_s'], pol)

    def test_net_compute_not_worse(self):
        """retention gain is partly paid back in preemption recompute: total computed tokens must not rise."""
        self.assertLessEqual(self.m('kv2', 'computed_tokens'), 1.02 * self.m('v8', 'computed_tokens'))


class TestV8KvEngine(unittest.TestCase):
    """prio_gate with AIOLOS_V8=1 (+ AIOLOS_V8_KV=1): Price 2 wiring, program table, flag-off equivalence."""

    def _sched(self, kv: bool, free_blocks: int = 2500, connector=None):
        import collections
        import os
        sys.path.insert(0, str(ROOT / 'engine_hook'))
        import prio_gate
        env = {'AIOLOS_V8': '1', 'AIOLOS_ORDER_WAITING': '1', 'AIOLOS_PREFILL_S_PER_TOK': str(1 / 12000),
               'AIOLOS_V8_KV': '1' if kv else '0'}
        os.environ.update(env)
        try:
            seen = {}

            class Req:
                def __init__(self, rid, prog, prompt, computed, out, new, finished=()):
                    self.request_id, self.num_prompt_tokens, self.num_computed_tokens = rid, prompt, computed
                    self.num_output_tokens, self.num_tokens, self.block_hashes = out, prompt + out, []
                    self.status = type('S', (), {'name': 'FINISHED_STOPPED'})()
                    x = {'aiolos_prog_id': prog, 'aiolos_new_tokens': new, 'aiolos_structured': False}
                    if finished:
                        x['aiolos_finished_progs'] = list(finished)
                    self.sampling_params = type('SP', (), {'extra_args': x})()

            class Queue(collections.deque):
                def remove_requests(self, rs):
                    for r in rs:
                        self.remove(r)

                def prepend_request(self, r):
                    self.appendleft(r)

            pool = type('BP', (), {'get_num_free_blocks': lambda self_: free_blocks})()

            class Base:
                block_size = 16
                kv_cache_manager = type('KM', (), {'block_pool': pool, 'usage': 0.3})()

                def schedule(self, throttle_prefills=False):
                    seen['waiting'] = [r.request_id for r in self.waiting]
                    return type('O', (), {'num_scheduled_tokens': {}})()

                def _free_request(self, request, delay_free_blocks=False):
                    return None, None

            class Gate(prio_gate.PrioGateMixin, Base):
                pass

            g = Gate()
            g.connector = connector
            g._init_gate()
            g._cached_tokens = lambda req: 0
            return g, Req, Queue, seen
        finally:
            for k in env:
                os.environ.pop(k, None)

    def _scenario(self, g, Req, Queue, seen):
        """Program A ran a 30k-token call and is now tool-waiting; a 20k cold request of program X waits behind a
        small request of program H while D runs a long decode (so horizon does not hold w). 40k tokens free."""
        for i in range(30):
            r = Req(f'h{i}', f'P{i}', 100, 100, 40, 100)
            g._v8_keys_of(r)
            g._free_request(r)
        a = Req('a1', 'A', 29960, 29960, 40, 200)
        g._v8_keys_of(a)
        g.running = [a]
        g.waiting = Queue([])
        g.schedule()                                 # A is running
        g.running = []
        g._free_request(a)                           # A's call finished: 30k-token warm prefix
        g.running = [Req('d', 'D', 100, 4099, 4000, 100)]    # long decode: Price 1 (horizon) stays neutral
        g.waiting = Queue([Req('s', 'H', 300, 0, 0, 300), Req('w', 'X', 20000, 0, 0, 20000)])
        g.schedule()
        return seen['waiting']

    def test_flag_off_is_plain_v8(self):
        g, Req, Queue, seen = self._sched(kv=False)
        self.assertFalse(g._v8_kv)
        self.assertEqual(self._scenario(g, Req, Queue, seen), ['s', 'w'])

    def test_kv_holds_cold_request_to_protect_tool_waiting_prefix(self):
        g, Req, Queue, seen = self._sched(kv=True)
        self.assertEqual(self._scenario(g, Req, Queue, seen), ['s'])     # w held, the small request proceeds
        self.assertEqual(g._kv_warm['A'], 30000)
        self.assertGreaterEqual(g._stats['kv_holds'], 1)

    def test_kv_dormant_with_cpu_tier(self):
        g, Req, Queue, seen = self._sched(kv=True, connector=object())
        self.assertEqual(self._scenario(g, Req, Queue, seen), ['s', 'w'])
        self.assertGreaterEqual(g._stats['kv_dormant_offload'], 1)

    def test_finished_program_releases_its_reservation(self):
        g, Req, Queue, seen = self._sched(kv=True)
        self._scenario(g, Req, Queue, seen)
        g.waiting = Queue([Req('s2', 'H', 300, 0, 0, 300, finished=['A']), Req('w2', 'X', 20000, 0, 0, 20000)])
        g.schedule()
        self.assertEqual(seen['waiting'], ['s2', 'w2'])                  # A ended: nothing left to protect
        self.assertNotIn('A', g._kv_warm)

    def test_price2_sees_post_sort_admission_order(self):
        """Catch 1: candidates reach kv_residency_holds in the order of self.waiting AFTER the phase-index sort."""
        import v8_core
        g, Req, Queue, seen = self._sched(kv=True)
        captured = {}
        real = v8_core.kv_residency_holds

        def spy(cands, *a, **k):
            captured['order'] = [x[0] for x in cands]
            return real(cands, *a, **k)
        v8_core.kv_residency_holds = spy
        try:
            g.running = [Req('d', 'D', 100, 4099, 4000, 100)]
            g.waiting = Queue([Req('big', 'X', 20000, 0, 0, 20000), Req('small', 'H', 300, 0, 0, 300)])
            g.schedule()
        finally:
            v8_core.kv_residency_holds = real
        self.assertEqual(captured['order'], ['small', 'big'])          # FCFS was big, small
        self.assertEqual([r.request_id for r in g.waiting], ['small', 'big'])

    def test_spacious_hbm_is_dormant(self):
        g, Req, Queue, seen = self._sched(kv=True, free_blocks=10000)    # 160k free: w fits beside A's prefix
        self.assertEqual(self._scenario(g, Req, Queue, seen), ['s', 'w'])


if __name__ == '__main__':
    unittest.main()
