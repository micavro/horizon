"""Asymmetric fork-join check for critical-path priority (+ cross-program slack sleep).
DAG programs: 1 heavy branch (3-4 rounds, 10-20 s tools) + 3-4 light single-call branches, mixed with short
tool-callers. Proxy-level policies isolate the priority signal; the sprint2 gate is added on top.
prog = program remaining work; cp = + slack; cp2 = critical calls ranked by remaining critical-path work, + slack."""
import json
import dag_iteration_sim as D
D.DAG_SHAPE['kind'] = 'asym'
rows = []
for model in ('qwen30b_a3b_tp2', 'llama8b'):
    for P_obs in (4000, 8000, 16000):
        for load in (0.7, 0.9):
            V = {'fifo': dict(policy='fcfs'), 'prog': dict(policy='proxy_prio'), 'cp': dict(policy='proxy_prio', prio_mode='cp'),
                 'cp2': dict(policy='proxy_prio', prio_mode='cp2'),
                 'gate_prog': dict(policy='gate', guard='sprint2'), 'gate_cp2': dict(policy='gate', guard='sprint2', prio_mode='cp2'),
                 'cp2_oracle': dict(policy='proxy_prio', prio_mode='cp2', oracle=True), 'prog_oracle': dict(policy='proxy_prio', oracle=True)}
            r = D.run(model, {'hp': 0.10, 'dag': 0.03}, 0, 30, P_obs, load, V, sigma=0.4, horizon=2400, seeds=(1, 2))
            b = r['prog']
            f = lambda v, base='prog': f"all {1-r[v]['all']/r[base]['all']:+.0%} dag {1-r[v]['dag']/r[base]['dag']:+.0%} hp {1-r[v]['hp']/r[base]['hp']:+.0%}"
            print(f"A {model:16s} P_obs={P_obs//1000}k load={load}: vs prog | cp {f('cp')} | cp2 {f('cp2')} | "
                  f"oracle cp2 vs oracle prog {f('cp2_oracle','prog_oracle')} | gate_cp2 vs gate_prog {f('gate_cp2','gate_prog')}", flush=True)
            rows.append({'model': model, 'P_obs': P_obs, 'load': load, **r})
json.dump(rows, open('asym_cp.json', 'w'), indent=1)
