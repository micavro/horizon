"""Fourth pass: 'sprint2' = pause iff |H_s|*Tp > max_{h in H_s} Td(h), H_s = higher-priority decoders finishing
before this prefill would (Td(h) < Tp). Non-oracle estimates."""
import json
from dag_iteration_sim import run
rows = []
pts = [('llama8b', 16000, 100, 0.8), ('llama8b', 32000, 30, 0.8), ('llama8b', 64000, 10, 0.95), ('llama8b', 16000, 10, 0.95),
       ('qwen30b_a3b_tp2', 64000, 100, 0.95), ('qwen30b_a3b_tp2', 16000, 10, 0.95), ('qwen30b_a3b_tp2', 8000, 10, 0.8),
       ('qwen30b_a3b_tp2', 16000, 100, 0.8)]
for model, P, n, load in pts:
    V = {'fcfs': dict(policy='fcfs'), 'proxy': dict(policy='proxy_prio'), 'est': dict(policy='gate'),
         'sprint2': dict(policy='gate', guard='sprint2')}
    r = run(model, {'hp': 0.10, 'lp': 0.02}, P, n, 0, load, V, sigma=0.7)
    px = r['proxy']
    f = lambda v: f"all {1-r[v]['all']/px['all']:+.0%} hp {1-r[v]['hp']/px['hp']:+.0%} lp {r[v]['lp']/px['lp']-1:+.0%}"
    print(f"S {model:16s} P={P//1000}k n_d={n} load={load}: est {f('est')} | sprint2 {f('sprint2')} | sprint2 vs fcfs all {1-r['sprint2']['all']/r['fcfs']['all']:+.0%}", flush=True)
    rows.append({'exp': 'sprint2-serial', 'model': model, 'P': P, 'n_hp': n, 'load': load, **r})
for model in ('llama8b', 'qwen30b_a3b_tp2'):
    for P_obs in (8000, 16000, 32000):
        V = {'fcfs': dict(policy='fcfs'), 'proxy': dict(policy='proxy_prio'), 'sprint2': dict(policy='gate', guard='sprint2')}
        r = run(model, {'hp': 0.10, 'dag': 0.02}, 0, 30, P_obs, 0.9, V, sigma=0.4, horizon=2400, seeds=(1, 2))
        b = r['proxy']
        print(f"S2 {model:16s} P_obs={P_obs//1000}k load=0.9: sprint2 all {1-r['sprint2']['all']/b['all']:+.0%} dag {1-r['sprint2']['dag']/b['dag']:+.0%} hp {1-r['sprint2']['hp']/b['hp']:+.0%} | vs fcfs all {1-r['sprint2']['all']/r['fcfs']['all']:+.0%}", flush=True)
        rows.append({'exp': 'sprint2-dag', 'model': model, 'P_obs': P_obs, 'load': 0.9, **r})
json.dump(rows, open('robustness4.json', 'w'), indent=1)
