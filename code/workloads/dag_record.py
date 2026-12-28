"""Recorded-DAG schema shared by the live runners, the controlled builder and the simulators.

One JSON object per program (JSONL):
{
  "program_id", "workload", "arrival_s", "end_s", "status": "ok"|"failed",
  "nodes": [ {
      "node_id", "kind": "llm"|"tool"|"verify",
      "parents": [node_id...],            # data dependencies (DAG edges)
      "join": "and"|"or"|null,            # join semantics when len(parents) > 1
      "branch": str|null, "group": str|null,   # sibling branch id / fork group id
      "prefix_of": node_id|null,          # LLM node whose prompt is a strict prefix of this prompt (KV reuse)
      "start_s", "end_s", "status": "ok"|"cancelled"|"pruned",
      # llm nodes
      "prompt_tokens", "cached_tokens", "new_tokens", "output_tokens", "max_tokens", "ttft_s",
      # tool nodes
      "tool", "obs_tokens", "obs_words", "injected_s"
  } ],
  "events": [ {"t_s", "type": "fork"|"join"|"collapse"|"cancel"|"retry", "group", "nodes": [...], "detail"} ]
}
Times are seconds since the program's arrival. new_tokens = prompt_tokens - tokens of prefix_of's prompt
(brand-new, uncacheable content such as tool observations).
"""
from __future__ import annotations

import itertools
import json
import threading
import time
from dataclasses import dataclass, field


@dataclass
class ProgramRecord:
    program_id: str
    workload: str
    arrival: float = field(default_factory=time.monotonic)
    nodes: list = field(default_factory=list)
    events: list = field(default_factory=list)
    status: str = 'ok'
    _ids: itertools.count = field(default_factory=itertools.count, repr=False)

    def now(self) -> float:
        return time.monotonic() - self.arrival

    def new_id(self, prefix: str) -> str:
        return f'{prefix}{next(self._ids)}'

    def add_node(self, **kw) -> dict:
        node = {'parents': [], 'join': None, 'branch': None, 'group': None, 'prefix_of': None, 'status': 'ok', **kw}
        self.nodes.append(node)
        return node

    def event(self, type_: str, **kw) -> None:
        self.events.append({'t_s': self.now(), 'type': type_, **kw})

    def finalize(self) -> None:
        by_id = {n['node_id']: n for n in self.nodes}
        for n in self.nodes:
            if n['kind'] == 'llm' and 'prompt_tokens' in n:
                base = by_id.get(n.get('prefix_of') or '', {}).get('prompt_tokens', 0)
                n['new_tokens'] = max(0, n['prompt_tokens'] - base)
            if n['kind'] == 'tool' and 'obs_words' in n:
                n['obs_tokens'] = int(round(n['obs_words'] * 1.33))   # ~1.33 tokens/word (English Wikipedia)

    def to_json(self) -> dict:
        self.finalize()
        return {'program_id': self.program_id, 'workload': self.workload, 'arrival_s': 0.0,
                'end_s': max((n.get('end_s') or 0.0) for n in self.nodes) if self.nodes else 0.0,
                'status': self.status, 'events': self.events,
                # '_'-prefixed keys are client scratch state (prompt signatures etc.), not part of the schema
                'nodes': [{k: v for k, v in n.items() if not k.startswith('_')} for n in self.nodes]}


class JsonlWriter:
    def __init__(self, path):
        self.f = open(path, 'a', encoding='utf-8')
        self.lock = threading.Lock()

    def write(self, rec: ProgramRecord, arrival_abs: float | None = None) -> None:
        obj = rec.to_json()
        if arrival_abs is not None:
            obj['arrival_abs_s'] = arrival_abs
        with self.lock:
            self.f.write(json.dumps(obj, ensure_ascii=False) + '\n')
            self.f.flush()

    def close(self):
        self.f.close()


def validate(program: dict) -> list[str]:
    """Structural checks: unique ids, parents exist and precede, acyclic, joins well-formed, times ordered."""
    errs = []
    ids = [n['node_id'] for n in program['nodes']]
    if len(ids) != len(set(ids)):
        errs.append('duplicate node ids')
    pos = {n: i for i, n in enumerate(ids)}
    for n in program['nodes']:
        for p in n['parents']:
            if p not in pos:
                errs.append(f"{n['node_id']}: unknown parent {p}")
            elif pos[p] >= pos[n['node_id']]:
                errs.append(f"{n['node_id']}: parent {p} recorded later (cycle or misordering)")
        if len(n['parents']) > 1 and n['join'] not in ('and', 'or'):
            errs.append(f"{n['node_id']}: multi-parent node without join type")
        if n.get('start_s') is not None and n.get('end_s') is not None and n['end_s'] < n['start_s'] - 1e-6:
            errs.append(f"{n['node_id']}: end before start")
        if n.get('prefix_of') and n['prefix_of'] not in pos:
            errs.append(f"{n['node_id']}: unknown prefix_of")
    return errs


def shape(program: dict) -> dict:
    """Summary used to calibrate the controlled builder."""
    llm = [n for n in program['nodes'] if n['kind'] == 'llm' and n['status'] == 'ok']
    tools = [n for n in program['nodes'] if n['kind'] == 'tool']
    forks = [e for e in program['events'] if e['type'] == 'fork']
    return {'llm_calls': len(llm), 'tool_calls': len(tools),
            'max_width': max((len(e.get('nodes', [])) for e in forks), default=1),
            'new_tokens': [n.get('new_tokens', 0) for n in llm], 'output_tokens': [n.get('output_tokens', 0) for n in llm],
            'tool_s': [n.get('injected_s', 0.0) for n in tools], 'obs_tokens': [n.get('obs_tokens', 0) for n in tools],
            'collapses': sum(1 for e in program['events'] if e['type'] == 'collapse')}
