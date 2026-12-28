"""Paired multi-seed comparison of two arms (e.g. prog_gate vs req_gate) across ab_gate.sh run directories.

Within a seed both arms replay the identical arrival stream, questions and tool latencies, so programs are paired by
program_id. Reports per-seed mean-JCT deltas and a paired bootstrap 95% CI of the pooled relative mean-JCT delta
(resampling programs within each seed, then pooling), overall and per program class.
Usage: python paired_seeds.py <arm_a> <arm_b> <dir> [<dir> ...] [--boot 2000]
       (delta = mean_b / mean_a - 1; negative = arm_b faster)
"""
import argparse
import gzip
import json
import random
from pathlib import Path


def load(d: Path, arm: str):
    f = d / f'{arm}.jsonl'
    with (open(f) if f.exists() else gzip.open(d / f'{arm}.jsonl.gz', 'rt')) as fh:
        return {p['program_id']: p for p in map(json.loads, fh)}


def paired(d: Path, a: str, b: str):
    A, B = load(d, a), load(d, b)
    ids = sorted(i for i in set(A) & set(B) if A[i]['status'] == 'ok' and B[i]['status'] == 'ok')
    return [(A[i]['workload'], A[i]['end_s'] - A[i]['arrival_s'], B[i]['end_s'] - B[i]['arrival_s']) for i in ids]


def rel(rows):
    sa, sb = sum(r[1] for r in rows), sum(r[2] for r in rows)
    return sb / sa - 1 if sa else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('arm_a')
    ap.add_argument('arm_b')
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--boot', type=int, default=2000)
    a = ap.parse_args()
    per_seed = {d: paired(Path(d), a.arm_a, a.arm_b) for d in a.dirs}
    classes = sorted({r[0] for rows in per_seed.values() for r in rows})
    rng = random.Random(0)
    print(f'{a.arm_b} vs {a.arm_a}: delta of mean JCT (negative = {a.arm_b} faster)')
    for d, rows in per_seed.items():
        print(f'  {Path(d).name:34s} n={len(rows):4d} all {100 * rel(rows):+6.1f}%  ' +
              '  '.join(f'{c} {100 * rel([r for r in rows if r[0] == c]):+6.1f}%' for c in classes))
    for c in ['all'] + classes:
        sel = {d: [r for r in rows if c == 'all' or r[0] == c] for d, rows in per_seed.items()}
        pooled = [r for rows in sel.values() for r in rows]
        boots = []
        for _ in range(a.boot):
            s = [r for rows in sel.values() for r in (rng.choices(rows, k=len(rows)) if rows else [])]
            boots.append(rel(s))
        boots.sort()
        lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]
        seeds_neg = sum(rel(rows) < 0 for rows in sel.values() if rows)
        print(f'  pooled {c:14s} {100 * rel(pooled):+6.1f}%  95% CI [{100 * lo:+6.1f}%, {100 * hi:+6.1f}%]  '
              f'seeds with {a.arm_b} faster: {seeds_neg}/{sum(1 for rows in sel.values() if rows)}')


if __name__ == '__main__':
    main()
