"""Item 2: gap-aware prefill gate vs sprint2 (non-oracle estimates, online tool-return hazard) on the points where
the gate regressed (dense Llama-8B, fork-join mix) and where it won (Qwen3-30B-A3B TP2)."""
import json
from dag_iteration_sim import run
rows = []
serial = [('llama8b', 16000, 100, 0.8), ('llama8b', 32000, 30, 0.8), ('llama8b', 16000, 10, 0.95),
          ('qwen30b_a3b_tp2', 64000, 100, 0.95), ('qwen30b_a3b_tp2', 16000, 10, 0.95), ('qwen30b_a3b_tp2', 8000, 10, 0.8)]
for model, P, n, load in serial:
    V = {'proxy': dict(policy='proxy_prio'), 'sprint2': dict(policy='gate', guard='sprint2'), 'gap': dict(policy='gate', guard='gap')}
    r = run(model, {'hp': 0.10, 'lp': 0.02}, P, n, 0, load, V, sigma=0.7)
    f = lambda v: f"all {1-r[v]['all']/r['proxy']['all']:+.0%} hp {1-r[v]['hp']/r['proxy']['hp']:+.0%} lp {r[v]['lp']/r['proxy']['lp']-1:+.0%}"
    print(f"SER {model:16s} P={P//1000}k n_d={n} load={load}: sprint2 {f('sprint2')} | gap {f('gap')}", flush=True)
    rows.append({'exp': 'serial', 'model': model, 'P': P, 'n': n, 'load': load, **r})
for model in ('llama8b', 'qwen30b_a3b_tp2'):
    for P_obs in (8000, 16000, 32000):
        V = {'proxy': dict(policy='proxy_prio'), 'sprint2': dict(policy='gate', guard='sprint2'), 'gap': dict(policy='gate', guard='gap')}
        r = run(model, {'hp': 0.10, 'dag': 0.02}, 0, 30, P_obs, 0.9, V, sigma=0.4, horizon=2400, seeds=(1, 2))
        f = lambda v: f"all {1-r[v]['all']/r['proxy']['all']:+.0%} dag {1-r[v]['dag']/r['proxy']['dag']:+.0%} hp {1-r[v]['hp']/r['proxy']['hp']:+.0%}"
        print(f"DAG {model:16s} P_obs={P_obs//1000}k load=0.9: sprint2 {f('sprint2')} | gap {f('gap')}", flush=True)
        rows.append({'exp': 'dag', 'model': model, 'P_obs': P_obs, **r})
json.dump(rows, open('gap_aware.json', 'w'), indent=1)
