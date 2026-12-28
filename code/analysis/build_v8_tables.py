"""Consolidated real-GPU results matrix for code_v8 (rounds 8-10).

For every run directory: arms whose metrics-<arm>-after.prom exists are complete; analysis/full_report.py is run on
them (baseline = the same run's fcfs, paired by program, bootstrap CI) and its JSON is written to
<out>/runs/<run>.json. The matrix (matrix.md / matrix.json) has one row per trace; `v8 sprint2` comes from the v8r_*
run, `v8 horizon` from the v8h_* run of the same trace (AIOLOS_V8_RULE=horizon, its own fcfs).
Usage: python build_v8_tables.py <out_dir> <run_dir> [<run_dir> ...]
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLS = ['v8_sprint2', 'v8_horizon', 'v8_kv', 'v8_kv2', 'v8_budget', 'v8_ord', 'req_gate_ord_resid', 'pr65283_n16', 'cadence_n16',
        'mars_engine_only', 'autellix_nopreempt', 'autellix_q16',
        # round 21 (code_v8e): the same policies on BOTH vLLM waiting queues (AIOLOS_ALL_WAITING=1)
        'v8_all', 'v8_kv2_all', 'v8_ord_all', 'v8_budget_all', 'req_all', 'fcfs_rep']


BASE_RATE = {'llama8b': '010', 'qwen': '030'}   # default offered load of each model's sessions (programs / s x 100)
BASE_TIER = {'llama8b': '50', 'qwen': '100'}     # default CPU KV tier (GiB) of each model's offload sessions


def trace_key(name: str) -> str:
    """v8r_llama8b_mixed_s22_nooff_full -> llama8b_mixed_s22_nooff (strip prefix and harvest suffixes).
    Session prefixes: v8r_ (sprint2 code_v8), v8h_ (horizon), v8b_ (code_v8b: budget / cadence / control arms),
    v8c_ (code_v8c: v8_kv), v8d_ (code_v8d: v8_diag = horizon + residency counters, v8_kv2), v8e_ (code_v8e: *_all
    arms on both waiting queues). Suffixes _cad / _ctrl / _budget / _kv / _check / _allbase name the extra arms of a
    session, not a new trace; a rate suffix equal to the base rate and an _offNN suffix equal to the base CPU tier are
    dropped."""
    k = re.sub(r'^v8[rhbcde]_', '', name)
    while True:                                  # suffixes stack (e.g. _budget_cad)
        k2 = re.sub(r'_(full|mars|cad|ctrl|budget|kv|check|allbase)$', '', k)
        if k2 == k:
            break
        k = k2
    model = 'llama8b' if k.startswith('llama8b_') else 'qwen'
    k = re.sub(rf'_r{BASE_RATE[model]}$', '', k)               # the default load needs no suffix
    return re.sub(rf'_off{BASE_TIER[model]}$', '', k)           # nor the default CPU tier


def done_arms(d: Path) -> list[str]:
    arms = [f.name[len('metrics-'):-len('-after.prom')] for f in d.glob('metrics-*-after.prom')]
    return [a for a in arms if (d / f'{a}.jsonl').exists()]


def report(d: Path, out: Path) -> dict | None:
    arms = done_arms(d)
    if 'fcfs' not in arms or len(arms) < 2:
        return None
    arms = ['fcfs'] + sorted(a for a in arms if a != 'fcfs')
    dst = out / 'runs' / f'{d.name}.json'
    subprocess.run([sys.executable, str(HERE / 'full_report.py'), str(d), *arms, '--boot', '1000', '--json', str(dst)],
                   check=True, capture_output=True)
    return json.loads(dst.read_text())


CAP = 4000   # a call whose output reached the 4,096-token cap: runaway (degenerate) generation, not scheduling


def runaway_stats(d: Path, arm: str):
    """(capped calls, {program: has a capped call}, {program: JCT}) for one arm."""
    capped, has, jct = 0, {}, {}
    for line in open(d / f'{arm}.jsonl'):
        p = json.loads(line)
        if p['status'] != 'ok':
            continue
        c = sum(1 for n in p['nodes'] if n['kind'] == 'llm' and (n.get('output_tokens') or 0) >= CAP)
        capped += c
        has[p['program_id']] = c > 0
        jct[p['program_id']] = p['end_s'] - p['arrival_s']
    return capped, has, jct


def clean_pct(d: Path, arm: str):
    """Mean JCT % vs fcfs over programs with no capped call in EITHER arm (paired)."""
    _, hf, jf = runaway_stats(d, 'fcfs')
    _, ha, ja = runaway_stats(d, arm)
    ks = [k for k in jf if k in ja and not hf[k] and not ha[k]]
    if not ks:
        return None, 0
    return round(100 * (sum(ja[k] for k in ks) / sum(jf[k] for k in ks) - 1), 1), len(ks)


def completion(d: Path, arm: str) -> tuple[int, int]:
    """(programs with status ok, programs recorded) for one arm."""
    ok = n = 0
    for line in open(d / f'{arm}.jsonl'):
        n += 1
        ok += json.loads(line)['status'] == 'ok'
    return ok, n


def survivorship_flag(oks: dict, min_rate: float = 0.95, max_gap: int = 3) -> bool:
    """True if any arm completed < min_rate of its programs or completed counts differ by >= max_gap.
    oks: {arm: (ok, n)} including fcfs. Paired JCT is then over survivors only and must be read with ok/N."""
    if not oks:
        return False
    if any(n and ok / n < min_rate for ok, n in oks.values()):
        return True
    counts = [ok for ok, _ in oks.values()]
    return max(counts) - min(counts) >= max_gap


def pct(x, b):
    return None if x is None or b in (None, 0) else round(100 * (x / b - 1), 1)


def column(run_name: str, arm: str) -> str:
    """Matrix column of an arm: `v8` is sprint2 in v8r_* runs and horizon everywhere else (v8h_*, and the v8b_ / v8c_
    sessions staged after horizon became the default, AIOLOS_V8_RULE=horizon)."""
    if arm == 'v8':
        return 'v8_sprint2' if run_name.startswith('v8r_') else 'v8_horizon'
    if arm == 'v8_diag':                         # code_v8d: v8 horizon + residency counters (decisions identical)
        return 'v8_horizon'
    return arm


def assign(runs: list[tuple[str, list[str]]]) -> dict:
    """(column -> (run name, arm)) for one trace. runs: [(run name, completed non-fcfs arms)] in input order.
    Rules: a column comes from the main v8r_* run when it has that arm; otherwise from any other run of the trace
    (v8h_* sessions of Wave 4 carry full baseline sets; `_mars` runs add mars_engine_only), first come first served.
    The horizon column always comes from a v8h_* run."""
    def prio(name):
        if name.startswith('v8r_') and not name.endswith('_mars'):
            return 0
        return 1 if name.startswith('v8h_') else 2      # then horizon sessions, then v8b_ / v8c_ / harvest runs
    out: dict = {}
    for name, arms in sorted(runs, key=lambda x: prio(x[0])):
        for arm in arms:
            out.setdefault(column(name, arm), (name, arm))
    return out


def cell(d: Path, r: dict, arm: str) -> dict:
    """One method's result vs the fcfs of its own session (paired by program, bootstrap CI, runaway/ok annotations)."""
    v = r[arm]
    base = r['fcfs']
    ci = v.get('ci_mean')
    ok_arm, n_arm = completion(d, arm)
    ok_f, n_f = completion(d, 'fcfs')
    cm, cn = clean_pct(d, arm)
    return {
        'capped_calls': {'fcfs': runaway_stats(d, 'fcfs')[0], 'arm': runaway_stats(d, arm)[0]},
        'mean_no_runaway': cm, 'n_no_runaway': cn,
        'completed': {'arm': [ok_arm, n_arm], 'fcfs': [ok_f, n_f]}, 'paired_n': v['n'],
        'mean': pct(v['mean'], base['mean']), 'ci': [round(100 * c, 1) for c in ci] if ci else None,
        'p50': pct(v['p50'], base['p50']), 'p95': pct(v['p95'], base['p95']), 'p99': pct(v['p99'], base['p99']),
        'ttft': pct(v.get('ttft_mean_s'), base.get('ttft_mean_s')),
        'tpot': pct(v.get('tpot_mean_ms'), base.get('tpot_mean_ms')),
        'computed': pct(v.get('computed_M'), base.get('computed_M')),
        'makespan': pct(v.get('makespan_s'), base.get('makespan_s')),
        'by_class': {c: pct(x, base['by_class'].get(c)) for c, x in v['by_class'].items()},
        'run': d.name, 'fcfs_mean_s': round(base['mean'], 1)}


def session_table(reports: dict) -> tuple[dict, str]:
    """Same-session head-to-head: every completed arm of every run vs that run's own fcfs (no cross-session mixing).
    The paper's baseline-dominance claims use v8h_* sessions, which carry v8 horizon and the baselines together."""
    ses: dict = {}
    for name, (d, r) in reports.items():
        key = trace_key(name)
        cells = {column(name, a): cell(d, r, a) for a in r if a != 'fcfs'}
        oks = {c: tuple(v['completed']['arm']) for c, v in cells.items()}
        oks['fcfs'] = tuple(next(iter(cells.values()))['completed']['fcfs'])
        ses[name] = {'trace': key, 'model': 'llama8b' if 'llama8b' in key else 'qwen3-30b-a3b',
                     'kv': 'tight (no offload)' if 'nooff' in key else 'offload', 'fcfs_mean_s': round(r['fcfs']['mean'], 1),
                     'fcfs_ok': list(oks['fcfs']), 'survivorship_flag': survivorship_flag(oks), 'cells': cells}
    lines = ['| session | model | KV | fcfs mean (ok/N) | ' + ' | '.join(COLS) + ' |', '|' + '---|' * (4 + len(COLS))]
    for name in sorted(ses, key=lambda n: (ses[n]['model'], ses[n]['kv'], ses[n]['trace'], n)):
        s = ses[name]
        cs = []
        for c in COLS:
            v = s['cells'].get(c)
            if v is None:
                cs.append('')
                continue
            t = f"{v['mean']:+.1f}%"
            if v['ci']:
                t += f" [{v['ci'][0]:+.0f},{v['ci'][1]:+.0f}]"
            t += f"<br>P95 {v['p95']:+.0f} / P99 {v['p99']:+.0f}<br>ok {v['completed']['arm'][0]}/{v['completed']['arm'][1]}"
            cf, ca = v['capped_calls']['fcfs'], v['capped_calls']['arm']
            if abs(cf - ca) > 5 and v['mean_no_runaway'] is not None:
                t += f"<br>&dagger; capped {cf}/{ca}; clean {v['mean_no_runaway']:+.1f}%"
            cs.append(t)
        flag = ' &#9888;' if s['survivorship_flag'] else ''
        lines.append(f"| {name}{flag} | {s['model']} | {s['kv']} | {s['fcfs_mean_s']} s ({s['fcfs_ok'][0]}/{s['fcfs_ok'][1]}) | "
                     + ' | '.join(cs) + ' |')
    lines += ['', 'Each % = paired mean program JCT vs the fcfs arm of the SAME session (95% bootstrap CI). '
              '&#9888; survivorship (an arm < 95% ok or ok counts differ by >= 3); &dagger; runaway-cap imbalance.']
    return ses, '\n'.join(lines) + '\n'


def main():
    out = Path(sys.argv[1])
    (out / 'runs').mkdir(parents=True, exist_ok=True)
    rows: dict = {}
    reports: dict = {}
    by_trace: dict = {}
    for d in map(Path, sys.argv[2:]):
        r = report(d, out)
        if r is None:
            continue
        reports[d.name] = (d, r)
        by_trace.setdefault(trace_key(d.name), []).append((d.name, [a for a in r if a != 'fcfs']))
    for key, runs in by_trace.items():
        row = rows.setdefault(key, {'model': 'llama8b' if 'llama8b' in key else 'qwen3-30b-a3b',
                                    'kv': 'tight (no offload)' if 'nooff' in key else 'offload', 'cells': {}})
        main_run = next((n for n, _ in runs if n.startswith('v8r_') and not n.endswith('_mars')), runs[0][0])
        row['fcfs_mean_s'] = round(reports[main_run][1]['fcfs']['mean'], 1)
        row['n'] = reports[main_run][1]['fcfs']['n']
        for col, (name, arm) in assign(runs).items():
            row['cells'][col] = cell(*reports[name], arm)
    for row in rows.values():
        oks = {c: tuple(v['completed']['arm']) for c, v in row['cells'].items()}
        oks.update({'fcfs@' + v['run']: tuple(v['completed']['fcfs']) for v in row['cells'].values()})
        row['survivorship_flag'] = survivorship_flag(oks)
    (out / 'matrix.json').write_text(json.dumps(rows, indent=1))
    ses, ses_md = session_table(reports)
    (out / 'sessions.json').write_text(json.dumps(ses, indent=1))
    (out / 'sessions.md').write_text(ses_md)
    lines = ['| trace | model | KV | fcfs mean | ' + ' | '.join(COLS) + ' |',
             '|' + '---|' * (4 + len(COLS))]
    for key in sorted(rows, key=lambda k: (rows[k]['model'], rows[k]['kv'], k)):
        row = rows[key]
        cells = []
        for c in COLS:
            v = row['cells'].get(c)
            if v is None:
                cells.append('')
                continue
            s = f"{v['mean']:+.1f}%"
            if c.startswith('v8_') and v['ci']:
                s += f" [{v['ci'][0]:+.0f},{v['ci'][1]:+.0f}]"
            s += f"<br>P95 {v['p95']:+.0f} / P99 {v['p99']:+.0f}"
            if row.get('survivorship_flag'):
                (oa, na), (of, nf) = v['completed']['arm'], v['completed']['fcfs']
                s += f"<br>&#9888; ok {oa}/{na} (fcfs {of}/{nf}); paired n={v['paired_n']}"
            if not v['run'].startswith('v8r_') and not (c == 'v8_horizon' and v['run'].startswith('v8h_')):
                s += f"<br>&sect; {v['run'].split('_', 1)[0]} session"
            cf, ca = v['capped_calls']['fcfs'], v['capped_calls']['arm']
            if abs(cf - ca) > 5 and v['mean_no_runaway'] is not None:
                s += f"<br>&dagger; capped {cf}/{ca}; clean {v['mean_no_runaway']:+.1f}% (n={v['n_no_runaway']})"
            cells.append(s)
        fm = row.get('fcfs_mean_s')
        lines.append(f"| {key} | {row['model']} | {row['kv']} | {fm if fm is not None else ''} s | " + ' | '.join(cells) + ' |')
    lines.append('')
    lines.append('&dagger; fcfs / arm differ by > 5 calls that hit the 4,096-token output cap (runaway generation); '
                 '"clean" = paired mean over programs with no capped call in either arm. '
                 '&sect; = cell from another session of this trace (v8h / v8b / v8c; vs that session\'s fcfs). '
                 '&#9888; = some arm completed < 95% of programs or completed counts differ by >= 3: the % is over '
                 'programs completed in every arm of that session (survivors); read it with ok/N.')
    (out / 'matrix.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
