"""Stress tests for the in-engine prefill gate (see dag_iteration_sim.py).

E1 serial mix (tool-callers + uncacheable ingest), key phase-diagram points:
   oracle gate vs non-oracle gate (sigma=0.4 ~ +-50%, sigma=0.7 ~ x2 errors) vs non-oracle gate + guard.
E2 fork-join deep-research mix (dag + tool-callers), uncacheable observations of P_obs tokens:
   proxy priority vs gate (program key) vs gate (critical-path key), all non-oracle + guard.
"""
import json
import sys
from dag_iteration_sim import run

SERIAL = {'hp': 0.10, 'lp': 0.02}
DAGMIX = {'hp': 0.10, 'dag': 0.02}
rows = []
which = sys.argv[1] if len(sys.argv) > 1 else 'all'
if which in ('all', 'e1'):
    pts = [('llama8b', 16000, 100, 0.8), ('llama8b', 32000, 30, 0.8), ('llama8b', 64000, 10, 0.95),
           ('qwen30b_a3b_tp2', 64000, 100, 0.95), ('qwen30b_a3b_tp2', 16000, 10, 0.95), ('qwen30b_a3b_tp2', 8000, 10, 0.8)]
    for model, P, n, load in pts:
        for sigma in (0.4, 0.7):
            V = {'fcfs': dict(policy='fcfs'), 'proxy': dict(policy='proxy_prio'),
                 'gate_oracle': dict(policy='gate', oracle=True), 'gate_est': dict(policy='gate'),
                 'gate_est_guard': dict(policy='gate', guard=True)}
            r = run(model, SERIAL, P, n, 0, load, V, sigma=sigma)
            px = r['proxy']
            f = lambda v: f"all {1-r[v]['all']/px['all']:+.0%} hp {1-r[v]['hp']/px['hp']:+.0%} lp {r[v]['lp']/px['lp']-1:+.0%}"
            print(f"E1 {model:16s} P={P//1000}k n_d={n} load={load} sigma={sigma}: vsproxy | oracle {f('gate_oracle')} | est {f('gate_est')} | est+guard {f('gate_est_guard')} | guard vs fcfs all {1-r['gate_est_guard']['all']/r['fcfs']['all']:+.0%}", flush=True)
            rows.append({'exp': 'e1', 'model': model, 'P': P, 'n_hp': n, 'load': load, 'sigma': sigma, **r})
if which in ('all', 'e2'):
    for model in ('llama8b', 'qwen30b_a3b_tp2'):
        for P_obs in (4000, 8000, 16000, 32000):
            for load in (0.7, 0.9):
                V = {'fcfs': dict(policy='fcfs'), 'proxy_prog': dict(policy='proxy_prio'),
                     'proxy_cp': dict(policy='proxy_prio', prio_mode='cp'),
                     'gate_prog': dict(policy='gate', guard=True), 'gate_cp': dict(policy='gate', guard=True, prio_mode='cp')}
                r = run(model, DAGMIX, 0, 30, P_obs, load, V, sigma=0.4)
                b = r['proxy_prog']
                f = lambda v: f"all {1-r[v]['all']/b['all']:+.0%} dag {1-r[v]['dag']/b['dag']:+.0%} hp {1-r[v]['hp']/b['hp']:+.0%}"
                print(f"E2 {model:16s} P_obs={P_obs//1000}k load={load}: vs proxy_prog | proxy_cp {f('proxy_cp')} | gate_prog {f('gate_prog')} | gate_cp {f('gate_cp')} | gate_cp vs fcfs all {1-r['gate_cp']['all']/r['fcfs']['all']:+.0%}", flush=True)
                rows.append({'exp': 'e2', 'model': model, 'P_obs': P_obs, 'load': load, **r})
json.dump(rows, open(f'robustness_{which}.json', 'w'), indent=1)
