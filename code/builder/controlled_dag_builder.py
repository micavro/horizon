"""Controlled branching-DAG workload builder (same JSONL schema as the live recorder, see workloads/dag_record.py).

Generates programs from explicit, sweepable distributions so each mechanism can be isolated:
  fork-join critical path   width W, rounds per branch (asymmetry), AND-join synthesizer
  C-DAG branch collapse     OR-join groups with per-candidate pass probability; pruned siblings marked 'pruned'
  sibling placement         shared planner prefix length (prefix_of edges) + per-branch uncacheable observations
  iteration-level prefill   uncacheable observation tokens P_obs vs short decode lengths n_d
Distributions can be calibrated from recorded JSONL (--calibrate recorded.jsonl): empirical samples of
new_tokens / output_tokens / obs_tokens / tool latency replace the defaults.
Tool latencies come from search/latency_cdfs.json (production-trace CDFs), deterministically per node.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'search'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'workloads'))
from latency import LatencyModel  # noqa: E402
from dag_record import validate  # noqa: E402

DEFAULTS = {
    'width': (3, 8), 'rounds': (1, 4), 'obs_tokens': (4000, 32000), 'query_out': (15, 50), 'notes_out': (80, 250),
    'planner_prompt': (1500, 3500), 'planner_out': (100, 300), 'synth_out': (300, 800),
    'or_width': (3, 5), 'or_depth': 3, 'pass_p': 0.35, 'tool_caller_steps': (6, 12), 'tool_obs': (300, 2000),
}


class Sampler:
    def __init__(self, rng, emp=None):
        self.rng, self.emp = rng, emp or {}

    def int(self, name, lo_hi):
        if name in self.emp and self.emp[name]:
            return int(self.rng.choice(self.emp[name]))
        return self.rng.randint(*lo_hi)


def _llm(nodes, nid, parents, new, out, prefix_of, prompt, branch=None, group=None, join=None):
    nodes.append({'node_id': nid, 'kind': 'llm', 'parents': parents, 'join': join, 'branch': branch, 'group': group,
                  'prefix_of': prefix_of, 'prompt_tokens': prompt + new, 'new_tokens': new, 'output_tokens': out,
                  'status': 'ok'})
    return prompt + new + out


def _tool(nodes, nid, parents, tool, lat, pid, obs, branch=None, group=None):
    nodes.append({'node_id': nid, 'kind': 'tool', 'tool': tool, 'parents': parents, 'join': None, 'branch': branch,
                  'group': group, 'prefix_of': None, 'injected_s': lat.sample(tool, pid, nid), 'obs_tokens': obs,
                  'status': 'ok'})


def fork_join(pid, s: Sampler, lat, cfg, asym=1.0):
    nodes, events = [], []
    ctx = _llm(nodes, 'L0', [], s.int('planner_prompt', cfg['planner_prompt']), s.int('planner_out', cfg['planner_out']),
               None, 0)
    width = s.int('width', cfg['width'])
    events.append({'type': 'fork', 'group': 'G0', 'nodes': [f'b{i}' for i in range(width)]})
    ends = []
    for b in range(width):
        rounds = max(1, int(round(s.int('rounds', cfg['rounds']) * (asym if b == 0 else 1.0))))
        prev, bctx = 'L0', ctx
        k = 0
        bctx = _llm(nodes, f'b{b}q', [prev], 300, s.int('query_out', cfg['query_out']), prev, bctx, f'b{b}', 'G0')
        prev = f'b{b}q'
        for r in range(rounds):
            _tool(nodes, f'b{b}s{r}', [prev], 'search', lat, pid, 0, f'b{b}', 'G0')
            obs = s.int('obs_tokens', cfg['obs_tokens'])
            _tool(nodes, f'b{b}f{r}', [f'b{b}s{r}'], 'fetch', lat, pid, obs, f'b{b}', 'G0')
            out = s.int('notes_out', cfg['notes_out']) if r == rounds - 1 else s.int('query_out', cfg['query_out'])
            # the observation is brand-new; afterwards it is dropped from the context (compact history)
            _llm(nodes, f'b{b}n{r}', [f'b{b}f{r}'], obs, out, prev, bctx, f'b{b}', 'G0')
            bctx += out + 50
            prev = f'b{b}n{r}'
        ends.append(prev)
    events.append({'type': 'join', 'group': 'G0', 'nodes': ends, 'detail': {'type': 'and'}})
    _llm(nodes, 'S', ends, 1000 + 150 * width, s.int('synth_out', cfg['synth_out']), 'L0', ctx, join='and')
    return nodes, events


def or_tree(pid, s: Sampler, lat, cfg, rng):
    nodes, events = [], []
    ctx = _llm(nodes, 'L0', [], s.int('planner_prompt', cfg['planner_prompt']), 40, None, 0)
    parents = ['L0']
    for d in range(cfg['or_depth']):
        g = f'D{d}'
        width = s.int('or_width', cfg['or_width'])
        events.append({'type': 'fork', 'group': g, 'nodes': [f'{g}c{i}' for i in range(width)]})
        finish = []
        for c in range(width):
            b = f'{g}c{c}'
            _llm(nodes, f'{b}q', parents, 200, s.int('query_out', cfg['query_out']), parents[0], ctx, b, g,
                 'and' if len(parents) > 1 else None)
            _tool(nodes, f'{b}s', [f'{b}q'], 'search', lat, pid, 0, b, g)
            obs = s.int('obs_tokens', (cfg['obs_tokens'][0] // 4, cfg['obs_tokens'][1] // 4))
            _tool(nodes, f'{b}f', [f'{b}s'], 'fetch', lat, pid, obs, b, g)
            _llm(nodes, f'{b}a', [f'{b}f'], obs, s.int('query_out', cfg['query_out']), f'{b}q', ctx + 200, b, g)
            _tool(nodes, f'{b}v', [f'{b}a'], 'verify', lat, pid, 0, b, g)
            nodes[-1]['passed'] = rng.random() < cfg['pass_p']
            finish.append(nodes[-1])
        passed = [v for v in finish if v['passed']]
        if passed:
            # OR-join: the verifier that would finish first wins; siblings are pruned (C-DAG branch collapse)
            win = min(passed, key=lambda v: v['injected_s'])
            for n in nodes:
                if n.get('group') == g and n.get('branch') != win['branch']:
                    n['status'] = 'pruned'
            events.append({'type': 'collapse', 'group': g, 'nodes': [win['node_id']]})
            nodes.append({'node_id': 'F', 'kind': 'tool', 'tool': 'finish', 'parents': [win['node_id']], 'join': None,
                          'branch': None, 'group': None, 'prefix_of': None, 'injected_s': 0.0, 'status': 'ok'})
            return nodes, events
        events.append({'type': 'join', 'group': g, 'nodes': [v['node_id'] for v in finish], 'detail': {'type': 'and'}})
        _llm(nodes, f'{g}r', [v['node_id'] for v in finish], 400, 100, 'L0', ctx, join='and')
        events.append({'type': 'retry', 'group': g, 'nodes': [f'{g}r']})
        parents = [f'{g}r']
    return nodes, events


def build(n, mix, seed, lat, cfg, emp=None, asym=1.0, rate=0.05):
    rng = random.Random(seed)
    s = Sampler(rng, emp)
    t = 0.0
    out = []
    kinds = list(mix)
    weights = [mix[k] for k in kinds]
    for i in range(n):
        t += rng.expovariate(rate)
        kind = rng.choices(kinds, weights)[0]
        pid = f'{kind}-{seed}-{i}'
        if kind == 'fork_join':
            nodes, events = fork_join(pid, s, lat, cfg, asym)
        elif kind == 'or_tree':
            nodes, events = or_tree(pid, s, lat, cfg, rng)
        else:   # serial tool caller
            nodes, events, prev, ctx = [], [], None, 0
            for k in range(s.int('tool_caller_steps', cfg['tool_caller_steps'])):
                parents = [f'T{k - 1}'] if k else []
                ctx = _llm(nodes, f'L{k}', parents, 2000 if k == 0 else s.int('tool_obs', cfg['tool_obs']),
                           s.int('query_out', cfg['query_out']), prev, ctx)
                _tool(nodes, f'T{k}', [f'L{k}'], 'search', lat, pid, 0)
                prev = f'L{k}'
        prog = {'program_id': pid, 'workload': kind, 'arrival_abs_s': t, 'status': 'ok', 'nodes': nodes, 'events': events}
        errs = validate(prog)
        if errs:
            raise ValueError(f'{pid}: {errs[:3]}')
        out.append(prog)
    return out


def calibrate(path):
    emp = {'obs_tokens': [], 'query_out': [], 'notes_out': [], 'width': [], 'rounds': []}
    for line in open(path, encoding='utf-8'):
        p = json.loads(line)
        for n in p['nodes']:
            if n['kind'] == 'tool' and n.get('tool') == 'fetch' and n.get('obs_tokens'):
                emp['obs_tokens'].append(n['obs_tokens'])
            if n['kind'] == 'llm' and n.get('output_tokens'):
                (emp['query_out'] if n.get('max_tokens', 0) <= 64 else emp['notes_out']).append(n['output_tokens'])
        for e in p['events']:
            if e['type'] == 'fork':
                emp['width'].append(len(e['nodes']))
    return {k: v for k, v in emp.items() if v}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--mix', default='fork_join=0.4,or_tree=0.2,tool_caller=0.4')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--rate', type=float, default=0.05)
    ap.add_argument('--asym', type=float, default=1.0, help='scale rounds of branch 0 (critical-branch asymmetry)')
    ap.add_argument('--latency', default=str(Path(__file__).resolve().parents[1] / 'search' / 'latency_cdfs.json'))
    ap.add_argument('--calibrate', default='')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    mix = {k: float(v) for k, v in (x.split('=') for x in a.mix.split(','))}
    progs = build(a.n, mix, a.seed, LatencyModel.load(a.latency, seed=a.seed), DEFAULTS,
                  calibrate(a.calibrate) if a.calibrate else None, a.asym, a.rate)
    with open(a.out, 'w', encoding='utf-8') as f:
        for p in progs:
            f.write(json.dumps(p) + '\n')
    print(json.dumps({'programs': len(progs), 'out': a.out}))
