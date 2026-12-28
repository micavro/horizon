"""Work-adjusted arm effects across ab_gate runs whose agent trajectories drift between runs.

Agents' LLM outputs (and so their rounds, document choices, stop decisions) differ run to run (GPU batch
nondeterminism), so two identical fcfs runs of dr_mixed differ by up to 12% in offered prefill work. Model:
    log(mean JCT of programs common to all arms of the seed) = seed FE + beta * log(run's total prompt+output tokens)
                                                               + arm effect
fit by OLS over every run (repeat runs of an arm count as separate observations). Reports arm effects vs fcfs and
contrasts with +-2 SE intervals. Pure Python (no numpy).
Usage: python work_adjusted.py <merged_seed_dir> [...] --arms a,b,... [--alias fcfs2=fcfs] [--contrasts a:b,c:d]
"""
import argparse
import json
import math
from pathlib import Path


def solve(A, b):
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c and M[c][c] != 0:
                f = M[r][c] / M[c][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [M[i][n] / M[i][i] for i in range(n)]


def inverse(A):
    n = len(A)
    cols = [solve(A, [1.0 if i == j else 0.0 for i in range(n)]) for j in range(n)]
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--arms', required=True)
    ap.add_argument('--alias', default='fcfs2=fcfs')
    ap.add_argument('--contrasts', default='')
    a = ap.parse_args()
    alias = dict(x.split('=') for x in a.alias.split(',') if x)
    files = a.arms.split(',')
    rows = []
    for si, d in enumerate(a.dirs):
        d = Path(d)
        present = [f for f in files if (d / f'{f}.jsonl').exists()]
        data = {f: {p['program_id']: p for p in map(json.loads, open(d / f'{f}.jsonl'))} for f in present}
        common = set.intersection(*({k for k, p in v.items() if p['status'] == 'ok'} for v in data.values()))
        for f in present:
            jct = sum(data[f][k]['end_s'] - data[f][k]['arrival_s'] for k in common) / len(common)
            work = sum((n.get('prompt_tokens') or 0) + (n.get('output_tokens') or 0)
                       for p in data[f].values() for n in p['nodes'] if n['kind'] == 'llm')
            rows.append((si, alias.get(f, f), math.log(jct), math.log(work)))
    arms = sorted({r[1] for r in rows} - {'fcfs'})
    nseed = len(a.dirs)
    X = [[1.0] + [1.0 if si == s else 0.0 for s in range(1, nseed)] + [lw] + [1.0 if arm == b else 0.0 for b in arms]
         for si, arm, _, lw in rows]
    y = [r[2] for r in rows]
    k = len(X[0])
    XtX = [[sum(X[r][i] * X[r][j] for r in range(len(X))) for j in range(k)] for i in range(k)]
    Xty = [sum(X[r][i] * y[r] for r in range(len(X))) for i in range(k)]
    beta = solve(XtX, Xty)
    resid = [y[r] - sum(X[r][i] * beta[i] for i in range(k)) for r in range(len(X))]
    dof = len(y) - k
    s2 = sum(e * e for e in resid) / dof
    cov = [[s2 * v for v in row] for row in inverse(XtX)]
    off = nseed + 1
    print(f'runs={len(y)} params={k} dof={dof} residual sd={math.sqrt(s2):.3f} (log JCT); '
          f'work elasticity {beta[nseed]:.2f} +- {math.sqrt(cov[nseed][nseed]):.2f}')
    pct = lambda v: 100 * (math.exp(v) - 1)
    for i, b in enumerate(arms):
        j = off + i
        se = math.sqrt(cov[j][j])
        print(f'  {b:14s} {pct(beta[j]):+6.1f}%  [{pct(beta[j] - 2 * se):+6.1f}, {pct(beta[j] + 2 * se):+6.1f}]  vs fcfs')
    for c in (x for x in a.contrasts.split(',') if x):
        p, q = c.split(':')
        i, j = off + arms.index(p), off + arms.index(q)
        est = beta[i] - beta[j]
        se = math.sqrt(cov[i][i] + cov[j][j] - 2 * cov[i][j])
        print(f'  {p} vs {q}: {pct(est):+6.1f}%  [{pct(est - 2 * se):+6.1f}, {pct(est + 2 * se):+6.1f}]')


if __name__ == '__main__':
    main()
