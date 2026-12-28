"""Phase diagram for iteration-level prefill gating (see iteration_sim.py for the model).

Axes: model, uncacheable prefill size P of ingest steps, decode length n_d of short tool-calling steps, load.
Load is set by scaling arrival rates (mix fixed: 1 ingest program per 5 tool-calling programs) until the FCFS
replica's busy fraction reaches the target. Output: JSON rows + a printed table of gains of the in-engine gate
over (a) vLLM FCFS and (b) the best proxy-only policy (priority admission).
"""
import json
import random
import sys

from iteration_sim import make_programs, simulate, MODELS


def offered_util(model, P, n_hp, n_lp, scale, horizon=600, seed=1):
    progs = make_programs(random.Random(seed), horizon, 0.10 * scale, 0.02 * scale, P, n_hp, n_lp)
    m = MODELS[model]
    work = sum(p.remaining_work(m) for p in progs)
    return work / horizon


def point(model, P, n_hp, load, n_lp=200, horizon=600, seeds=(1, 2, 3)):
    lo, hi = 0.01, 20.0
    for _ in range(30):                     # bisection on arrival scale to hit the offered utilization
        mid = (lo * hi) ** 0.5
        if offered_util(model, P, n_hp, n_lp, mid, horizon) < load:
            lo = mid
        else:
            hi = mid
    scale = lo
    agg = {}
    for s in seeds:
        progs = make_programs(random.Random(s), horizon, 0.10 * scale, 0.02 * scale, P, n_hp, n_lp)
        for pol in ('fcfs', 'proxy_prio', 'prio_chunk', 'prio_gate'):
            r = simulate(model, pol, progs)
            for k, v in r.items():
                agg.setdefault(pol, {}).setdefault(k, 0.0)
                agg[pol][k] += v / len(seeds)
    return {'model': model, 'P': P, 'n_hp': n_hp, 'load': load, 'scale': scale, **agg}


if __name__ == '__main__':
    rows = []
    models = sys.argv[1].split(',') if len(sys.argv) > 1 else ['llama8b', 'qwen30b_a3b_tp2']
    for model in models:
        for load in (0.6, 0.8, 0.95):
            for P in (4000, 8000, 16000, 32000, 64000):
                for n_hp in (10, 30, 100, 300):
                    r = point(model, P, n_hp, load)
                    rows.append(r)
                    g, px, f = r['prio_gate'], r['proxy_prio'], r['fcfs']
                    print(f"{model:16s} load={load:.2f} P={P//1000:>2}k n_d={n_hp:>3}  k={f['k_mean']:.1f}  "
                          f"gate vs proxy: all {1-g['all']/px['all']:+.0%} hp {1-g['hp']/px['hp']:+.0%} "
                          f"step {px['hp_step_latency']:.1f}->{g['hp_step_latency']:.1f}s lp {g['lp']/px['lp']-1:+.0%} | "
                          f"gate vs fcfs all {1-g['all']/f['all']:+.0%} | chunk-only vs proxy {1-r['prio_chunk']['all']/px['all']:+.0%}",
                          flush=True)
    json.dump(rows, open('phase_diagram_results.json', 'w'), indent=1)
