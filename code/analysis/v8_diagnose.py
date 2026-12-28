"""Round-7 diagnosis of the three v7 failure modes from real-GPU run directories (read-only).

Per run directory and arm:
  B1  decode-length overrun: share of LLM calls whose output exceeded the predicted output (aiolos_pred_out) and
      share of decode tokens generated while the gate saw rem_out = max(1, pred_out - a) == 1 (clamped)
  gate engine-side AIOLOS_GATE_STATS (last line): share of steps with >= 1 held request, per-program paused seconds
  B2  rank quality for ranked arms: pairwise concordance between the submitted rank and the program's TRUE
      remaining GPU work at submission (pairs of calls from different programs submitted within --window s), and
      per-class median log2(rank / true remaining) (rank bias; > 0 = program looks longer than it is)
  JCT mean program JCT per arm and per class (all programs that succeeded in every arm of the directory)
Usage: python v8_diagnose.py <run_dir> [<run_dir> ...] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
from pathlib import Path

SPT, DEC = 1 / 12000, 0.02          # the client predictor's work units (run_workload.py defaults)


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path)]


def llm_nodes(p):
    return [n for n in p['nodes'] if n.get('kind') == 'llm' and n.get('end_s') is not None]


def work(n) -> float:
    return (n.get('new_tokens') or 0) * SPT + (n.get('output_tokens') or 0) * DEC


def gate_stats(log: Path) -> dict | None:
    if not log.exists():
        return None
    last = None
    for line in open(log, errors='replace'):
        if 'AIOLOS_GATE_STATS' in line:
            last = line
    if last is None:
        return None
    d = json.loads(last.split('AIOLOS_GATE_STATS ', 1)[1])
    out = {'gated_step_frac': round(d['gated_steps'] / max(1, d['steps']), 3), 'steps': d['steps']}
    if 'prog_paused_s' in d:
        out.update({f'prog_paused_{k}': v for k, v in d['prog_paused_s'].items()})
    return out


def overrun(progs) -> dict | None:
    calls = [n for p in progs for n in llm_nodes(p) if n.get('pred_out') is not None]
    if not calls:
        return None
    out = [n.get('output_tokens') or 0 for n in calls]
    pred = [n['pred_out'] for n in calls]
    over = sum(1 for o, q in zip(out, pred) if o > q)
    clamped = sum(max(0, o - max(1, int(q))) for o, q in zip(out, pred))
    return {'calls': len(calls), 'overrun_call_frac': round(over / len(calls), 3),
            'clamped_decode_tok_frac': round(clamped / max(1, sum(out)), 3),
            'median_out_over_pred': round(statistics.median(o / max(1, q) for o, q in zip(out, pred)), 2)}


def rank_quality(progs, window: float, rng: random.Random) -> dict | None:
    rows = []                             # (submit_abs_s, rank, true_remaining, program, class)
    for p in progs:
        nodes = llm_nodes(p)
        if not nodes or nodes[0].get('pred_rank') is None:
            continue
        total = sum(work(n) for n in nodes)
        t0 = p.get('arrival_abs_s', 0.0)
        for n in nodes:
            att = sum(work(m) for m in nodes if m['end_s'] <= n['start_s'])
            rows.append((t0 + n['start_s'], n['pred_rank'], total - att, p['program_id'], p['workload']))
    if len(rows) < 50:
        return None
    rows.sort()
    conc = tot = 0
    for i, (t, r, R, pid, _) in enumerate(rows):
        j = i + 1
        cand = []
        while j < len(rows) and rows[j][0] - t <= window:
            if rows[j][3] != pid:
                cand.append(rows[j])
            j += 1
        for t2, r2, R2, _, _ in rng.sample(cand, min(5, len(cand))):
            if R == R2 or r == r2:
                continue
            tot += 1
            conc += (r < r2) == (R < R2)
    bias = {}
    for c in sorted({x[4] for x in rows}):
        xs = [math.log2(max(r, 1e-4) / max(R, 1e-4)) for _, r, R, _, cc in rows if cc == c]
        bias[c] = round(statistics.median(xs), 2)
    return {'pair_concordance': round(conc / max(1, tot), 3), 'pairs': tot, 'log2_rank_over_true_by_class': bias}


def jct(run: Path, arms: list[str]) -> dict:
    data = {a: {p['program_id']: p for p in load(run / f'{a}.jsonl')} for a in arms}
    common = set.intersection(*({k for k, p in d.items() if p['status'] == 'ok'} for d in data.values()))
    out = {}
    for a, d in data.items():
        xs = [d[k]['end_s'] - d[k]['arrival_s'] for k in common]
        by = {}
        for k in common:
            by.setdefault(d[k]['workload'], []).append(d[k]['end_s'] - d[k]['arrival_s'])
        out[a] = {'mean': statistics.fmean(xs), 'by_class': {c: statistics.fmean(v) for c, v in by.items()}}
    return {'n_common': len(common), 'arms': out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--window', type=float, default=60.0)
    ap.add_argument('--json', default='')
    a = ap.parse_args()
    rng = random.Random(0)
    res = {}
    for r in map(Path, a.runs):
        arms = sorted(f.stem for f in r.glob('*.jsonl'))
        if 'fcfs' not in arms:
            continue
        j = jct(r, arms)
        base = j['arms']['fcfs']['mean']
        res[r.name] = {'n_common': j['n_common'], 'arms': {}}
        print(f'== {r.name} (n={j["n_common"]}, fcfs mean {base:.1f}s)')
        for arm in arms:
            progs = load(r / f'{arm}.jsonl')
            row = {'mean_vs_fcfs_pct': round(100 * (j['arms'][arm]['mean'] / base - 1), 1),
                   'class_vs_fcfs_pct': {c: round(100 * (v / j['arms']['fcfs']['by_class'][c] - 1), 1)
                                         for c, v in j['arms'][arm]['by_class'].items()},
                   'overrun': overrun(progs), 'gate': gate_stats(r / f'engine-{arm}.log'),
                   'rank': rank_quality(progs, a.window, rng)}
            res[r.name]['arms'][arm] = row
            o, g, q = row['overrun'], row['gate'], row['rank']
            print(f'  {arm:22s} {row["mean_vs_fcfs_pct"]:+7.1f}%  '
                  + (f'overrun {o["overrun_call_frac"]:.2f} clampedTok {o["clamped_decode_tok_frac"]:.2f}  ' if o else '')
                  + (f'gated {g["gated_step_frac"]:.2f} paused p50 {g.get("prog_paused_p50", "-")} max {g.get("prog_paused_max", "-")}  ' if g else '')
                  + (f'conc {q["pair_concordance"]:.2f} bias {q["log2_rank_over_true_by_class"]}' if q else ''))
            print(f'  {"":22s} classes {row["class_vs_fcfs_pct"]}')
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
