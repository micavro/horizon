"""Run analysis/program_sim.py over many recorded runs x arms in parallel and compare with the real-GPU outcome.

Each job replays <run>/<trace_arm>.jsonl under one arm (model and CPU tier read from the run's engine-fcfs.log) and
writes <out>/<run>__<arm>.json. The summary prints, per run, sim %-vs-fcfs next to the real %-vs-fcfs (common
programs of the real arms) for every arm that also ran on the GPU.
Usage: python program_sim_batch.py <runs_root> <out_dir> --runs r1,r2 --arms a,b [--jobs 10]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def engine_cfg(run: Path, model=None, offload=None):
    if model is not None:
        return model, float(offload or 0.0)
    log = (run / 'engine-fcfs.log').read_text(errors='replace')[:200000]
    model = 'llama8b' if 'llama' in log[:20000].lower() else 'qwen'
    m = re.search(r"kv_offloading_size'?:?\s*([0-9.]+)", log)
    return model, float(m.group(1)) if m else 0.0


def job(run: str, arm: str, out: str, trace_arm: str, model=None, offload=None):
    import program_sim as ps
    r = Path(run)
    dst = Path(out) / f'{r.name}__{arm}.json'
    if dst.exists():
        return run, arm, 'cached'
    model, off = engine_cfg(r, model, offload)
    res = ps.Sim(ps.load_programs(r / f'{trace_arm}.jsonl'), model, arm, off).run()
    res.update(model=model, offload=off)
    dst.write_text(json.dumps(res))
    return run, arm, f'{res["mean"]:.1f}'


REAL_NAME = {'v8s': 'v8', 'pr65283_req_n16': 'pr65283_n16'}     # sim arm -> real-GPU arm (round 8)


def real_pct(run: Path):
    done = set()                     # skip an arm still being written (no metrics-<arm>-after.prom yet)
    for f in run.glob('metrics-*-after.prom'):
        done.add(f.name[len('metrics-'):-len('-after.prom')])
    arms = {f.stem: {} for f in run.glob('*.jsonl') if not done or f.stem in done}
    for a in arms:
        for line in open(run / f'{a}.jsonl'):
            p = json.loads(line)
            if p['status'] == 'ok':
                arms[a][p['program_id']] = p['end_s'] - p['arrival_s']
    common = set.intersection(*(set(v) for v in arms.values()))
    base = statistics.fmean(arms['fcfs'][k] for k in common)
    return {a: 100 * (statistics.fmean(v[k] for k in common) / base - 1) for a, v in arms.items()}, base


def summary(root: Path, out: Path, runs, arms):
    rows = {}
    for run in runs:
        real, base = real_pct(root / run)
        sim = {}
        for a in arms:
            f = out / f'{run}__{a}.json'
            if f.exists():
                sim[a] = json.loads(f.read_text())
        if 'fcfs' not in sim:
            continue
        sb = sim['fcfs']['mean']
        rows[run] = {a: {'sim_pct': round(100 * (sim[a]['mean'] / sb - 1), 1),
                         'real_pct': (None if REAL_NAME.get(a, a) not in real else round(real[REAL_NAME.get(a, a)], 1)),
                         'held': round(sim[a]['held_steps'] / max(1, sim[a]['steps']), 2),
                         'p95_pct': round(100 * (sim[a]['p95'] / sim['fcfs']['p95'] - 1), 1)} for a in sim}
        print(f'== {run}: fcfs sim {sb:.0f}s real {base:.0f}s ({sim["fcfs"]["model"]}, offload {sim["fcfs"]["offload"]:g})')
        print('   ' + '  '.join(f'{a} {v["sim_pct"]:+.1f}' + (f'[{v["real_pct"]:+.1f}]' if v['real_pct'] is not None else '')
                               for a, v in rows[run].items()))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('out')
    ap.add_argument('--runs', required=True)
    ap.add_argument('--arms', required=True)
    ap.add_argument('--trace-arm', default='fcfs')
    ap.add_argument('--jobs', type=int, default=10)
    ap.add_argument('--summary-only', action='store_true')
    ap.add_argument('--model', default=None, help='override (runs without engine logs)')
    ap.add_argument('--offload', type=float, default=None)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs, arms = a.runs.split(','), a.arms.split(',')
    if not a.summary_only:
        with ProcessPoolExecutor(a.jobs) as ex:
            futs = [ex.submit(job, str(root / r), arm, str(out), a.trace_arm, a.model, a.offload)
                    for r in runs for arm in arms]
            for f in as_completed(futs):
                try:
                    run, arm, msg = f.result()
                    print(f'done {Path(run).name} {arm} {msg}', flush=True)
                except Exception as e:          # keep the batch going; report the failure
                    print(f'FAILED {e!r}', flush=True)
    rows = summary(root, out, runs, arms)
    (out / 'summary.json').write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
