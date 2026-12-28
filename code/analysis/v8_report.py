"""Aggregate program_sim_batch outputs: (1) relative fidelity of the simulator -- does it reproduce each v7 arm's
real-GPU effect vs fcfs?  (2) every arm across all traces: geometric-mean JCT ratio vs fcfs, worst trace, P95.
Usage: python v8_report.py <batch_dir> [<batch_dir> ...] [--real-root-of <batch_dir>=<runs_root> ...]
Each batch_dir must contain summary.json written by program_sim_batch.py.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path


def main():
    rows = {}
    for d in sys.argv[1:]:
        rows.update(json.loads((Path(d) / 'summary.json').read_text()))
    arms = sorted({a for r in rows.values() for a in r})
    # (1) fidelity on arms that ran on the GPU
    pairs = [(v['sim_pct'], v['real_pct'], run, a) for run, r in rows.items() for a, v in r.items()
             if a != 'fcfs' and v.get('real_pct') is not None]
    if pairs:
        sign = sum(1 for s, r, *_ in pairs if (s > 2 and r > 2) or (s < -2 and r < -2) or (abs(s) <= 2 or abs(r) <= 2))
        n = len(pairs)
        mx = sum(p[0] for p in pairs) / n
        my = sum(p[1] for p in pairs) / n
        cov = sum((p[0] - mx) * (p[1] - my) for p in pairs)
        sx = math.sqrt(sum((p[0] - mx) ** 2 for p in pairs))
        sy = math.sqrt(sum((p[1] - my) ** 2 for p in pairs))
        print(f'fidelity on {n} (run, arm) pairs with a real-GPU outcome: Pearson r = {cov / (sx * sy):.2f}, '
              f'direction agrees (or both within +-2%) on {sign}/{n}')
        bad = sorted(pairs, key=lambda p: -abs(p[0] - p[1]))[:8]
        print('  largest disagreements (sim vs real %): ' + '; '.join(f'{r} {a} {s:+.0f} vs {re:+.0f}'
                                                                      for s, re, r, a in bad))
    # (2) aggregate per arm
    print(f'\n{"arm":22s} {"geo-mean JCT/fcfs":>18s} {"worst":>8s} {"best":>8s} {"P95 geo":>8s}  traces')
    agg = {}
    for a in arms:
        xs = [(1 + r[a]['sim_pct'] / 100, 1 + r[a]['p95_pct'] / 100, run) for run, r in rows.items() if a in r]
        if not xs:
            continue
        g = math.exp(sum(math.log(max(x[0], 1e-3)) for x in xs) / len(xs))
        g95 = math.exp(sum(math.log(max(x[1], 1e-3)) for x in xs) / len(xs))
        worst = max(xs, key=lambda x: x[0])
        best = min(xs, key=lambda x: x[0])
        agg[a] = dict(geo=g, worst=worst, best=best, n=len(xs))
        print(f'{a:22s} {100 * (g - 1):+17.1f}% {100 * (worst[0] - 1):+7.1f}% {100 * (best[0] - 1):+7.1f}% '
              f'{100 * (g95 - 1):+7.1f}%  {len(xs)} (worst: {worst[2]})')
    # head-to-head per trace
    for a, b in [('v8', 'prog_gate_ord'), ('v8', 'prog_ord_tele'), ('v8', 'req_gate_ord'), ('v8', 'prog_ord_only'),
                 ('v8', 'v8_ord'), ('v8_kv', 'v8'), ('prog_gate_ord_resid', 'prog_gate_ord')]:
        both = [(run, r[a]['sim_pct'], r[b]['sim_pct']) for run, r in rows.items() if a in r and b in r]
        if not both:
            continue
        w = sum(1 for _, x, y in both if x < y - 1)
        l = sum(1 for _, x, y in both if x > y + 1)
        print(f'{a} vs {b}: better on {w}, worse on {l}, tie (+-1pt) on {len(both) - w - l} of {len(both)}; '
              f'worst gap {max(x - y for _, x, y in both):+.1f} pts')


if __name__ == '__main__':
    main()
