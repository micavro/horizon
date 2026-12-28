"""Second robustness pass: (1) pause-budget guard (alpha x own prefill time) on the E1 points;
(2) E2 fork-join mix with a 2400 s horizon (the 600 s horizon held only a handful of 32k-observation programs)."""
import json
from dag_iteration_sim import run

SERIAL = {'hp': 0.10, 'lp': 0.02}
DAGMIX = {'hp': 0.10, 'dag': 0.02}
rows = []
for model, P, n, load in [('llama8b', 16000, 100, 0.8), ('llama8b', 32000, 30, 0.8), ('llama8b', 64000, 10, 0.95),
                          ('qwen30b_a3b_tp2', 64000, 100, 0.95), ('qwen30b_a3b_tp2', 16000, 10, 0.95),
                          ('qwen30b_a3b_tp2', 8000, 10, 0.8)]:
    V = {'proxy': dict(policy='proxy_prio'), 'est': dict(policy='gate'),
         'budget1': dict(policy='gate', guard=1.0), 'budget2': dict(policy='gate', guard=2.0)}
    r = run(model, SERIAL, P, n, 0, load, V, sigma=0.7)
    px = r['proxy']
    f = lambda v: f"all {1-r[v]['all']/px['all']:+.0%} hp {1-r[v]['hp']/px['hp']:+.0%} lp {r[v]['lp']/px['lp']-1:+.0%}"
    print(f"G {model:16s} P={P//1000}k n_d={n} load={load} sigma=0.7: est {f('est')} | budget1 {f('budget1')} | budget2 {f('budget2')}", flush=True)
    rows.append({'exp': 'guard', 'model': model, 'P': P, 'n_hp': n, 'load': load, **r})
for model in ('llama8b', 'qwen30b_a3b_tp2'):
    for P_obs in (8000, 16000, 32000):
        for load in (0.7, 0.9):
            V = {'fcfs': dict(policy='fcfs'), 'proxy_prog': dict(policy='proxy_prio'),
                 'proxy_cp': dict(policy='proxy_prio', prio_mode='cp'),
                 'gate_prog': dict(policy='gate', guard=2.0), 'gate_cp': dict(policy='gate', guard=2.0, prio_mode='cp')}
            r = run(model, DAGMIX, 0, 30, P_obs, load, V, sigma=0.4, horizon=2400, seeds=(1, 2))
            b = r['proxy_prog']
            f = lambda v: f"all {1-r[v]['all']/b['all']:+.0%} dag {1-r[v]['dag']/b['dag']:+.0%} hp {1-r[v]['hp']/b['hp']:+.0%}"
            print(f"E2b {model:16s} P_obs={P_obs//1000}k load={load}: proxy_cp {f('proxy_cp')} | gate_prog {f('gate_prog')} | gate_cp {f('gate_cp')} | gate_prog vs fcfs all {1-r['gate_prog']['all']/r['fcfs']['all']:+.0%}", flush=True)
            rows.append({'exp': 'e2b', 'model': model, 'P_obs': P_obs, 'load': load, **r})
json.dump(rows, open('robustness2.json', 'w'), indent=1)
