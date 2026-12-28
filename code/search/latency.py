"""Empirical tool-latency CDFs and deterministic latency injection (InferCept / Continuum replay style).

CDFs are built from the tool gaps recorded in our production agent traces (source timing, not the 0.02x replay):
  fi_tool        FreeInference tool waits (source_gap)        -> default for 'search' and 'fetch'
  copilot_tool   GitHub Copilot coding-agent tool waits       -> 'code_exec' / repository tools
  tracelab_tool  Claude Code / Codex tool waits (TraceLab)    -> 'shell'
Injection is deterministic: latency = F^-1(u) with u = hash(seed, program_id, node_id, tool) in (0, 1), so every
scheduler baseline sees the same delays for the same DAG node.
"""
from __future__ import annotations

import bisect
import gzip
import hashlib
import json
from pathlib import Path

DEFAULT_MAP = {'search': 'fi_tool', 'fetch': 'fi_tool', 'code_exec': 'copilot_tool', 'shell': 'tracelab_tool',
               'verify': 'copilot_tool'}


class EmpiricalCDF:
    def __init__(self, samples: list[float], lo: float = 0.0, hi: float = float('inf')):
        xs = sorted(min(max(float(x), lo), hi) for x in samples)
        if not xs:
            raise ValueError('empty CDF')
        self.xs = xs

    def quantile(self, u: float) -> float:
        u = min(max(u, 0.0), 1.0 - 1e-12)
        i = u * (len(self.xs) - 1)
        j = int(i)
        if j + 1 >= len(self.xs):
            return self.xs[-1]
        return self.xs[j] + (i - j) * (self.xs[j + 1] - self.xs[j])

    def cdf(self, x: float) -> float:
        return bisect.bisect_right(self.xs, x) / len(self.xs)

    def summary(self) -> dict:
        q = self.quantile
        return {'n': len(self.xs), 'p10': q(0.1), 'p50': q(0.5), 'p90': q(0.9), 'p99': q(0.99),
                'mean': sum(self.xs) / len(self.xs)}


def unit(*parts) -> float:
    h = hashlib.sha256('|'.join(map(str, parts)).encode()).digest()
    return (int.from_bytes(h[:8], 'big') + 0.5) / 2 ** 64


class LatencyModel:
    def __init__(self, cdfs: dict[str, EmpiricalCDF], mapping: dict[str, str] | None = None, seed: int = 0,
                 scale: float = 1.0):
        self.cdfs, self.map, self.seed, self.scale = cdfs, mapping or DEFAULT_MAP, seed, scale

    def sample(self, tool: str, program_id: str, node_id: str) -> float:
        name = self.map.get(tool, 'fi_tool')
        return self.scale * self.cdfs[name].quantile(unit(self.seed, program_id, node_id, tool))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({'map': self.map, 'cdfs': {k: v.xs for k, v in self.cdfs.items()}}))

    @classmethod
    def load(cls, path: str | Path, seed: int = 0, scale: float = 1.0) -> 'LatencyModel':
        d = json.loads(Path(path).read_text())
        return cls({k: EmpiricalCDF(v) for k, v in d['cdfs'].items()}, d['map'], seed, scale)


def from_replay_inputs(data_dir: str | Path, lo: float = 0.05, hi: float = 600.0) -> dict[str, EmpiricalCDF]:
    """Tool gaps at source timing from outputs/online-session-20261123/data/*-online-input.json.gz."""
    files = {'fi_tool': 'freeinference', 'copilot_tool': 'copilot-turn', 'tracelab_tool': 'tracelab'}
    out = {}
    for name, fam in files.items():
        with gzip.open(Path(data_dir) / f'{fam}-online-input.json.gz', 'rt', encoding='utf-8') as f:
            d = json.load(f)
        gaps = [float(s.get('source_gap', s.get('gap')) or 0) for j in d['jobs'] for s in j['stages'][1:]]
        out[name] = EmpiricalCDF([g for g in gaps if g > 0], lo, hi)
    return out


if __name__ == '__main__':
    import sys
    cdfs = from_replay_inputs(sys.argv[1])
    model = LatencyModel(cdfs)
    model.save(sys.argv[2])
    print(json.dumps({k: {a: round(b, 2) for a, b in v.summary().items()} for k, v in cdfs.items()}, indent=1))
