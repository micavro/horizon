"""Same asymmetric fork-join check as asym_cp.py, but with GPU KV capacity squeezed so admission queues form
(the only place a proxy-level priority can act). Qwen3-30B-A3B TP2 with kv_cap 80k tokens."""
import json
import dag_iteration_sim as D
D.DAG_SHAPE['kind'] = 'asym'
D.MODELS['qwen30b_kv80k'] = {**D.MODELS['qwen30b_a3b_tp2'], 'kv_cap': 80000}
rows = []
for P_obs in (8000, 16000):
    for load in (0.7, 0.9):
        V = {'prog': dict(policy='proxy_prio'), 'cp': dict(policy='proxy_prio', prio_mode='cp'),
             'cp2': dict(policy='proxy_prio', prio_mode='cp2'), 'cp2_oracle': dict(policy='proxy_prio', prio_mode='cp2', oracle=True),
             'prog_oracle': dict(policy='proxy_prio', oracle=True), 'fifo': dict(policy='fcfs')}
        r = D.run('qwen30b_kv80k', {'hp': 0.10, 'dag': 0.03}, 0, 30, P_obs, load, V, sigma=0.4, horizon=2400, seeds=(1, 2))
        f = lambda v, base='prog': f"all {1-r[v]['all']/r[base]['all']:+.0%} dag {1-r[v]['dag']/r[base]['dag']:+.0%} hp {1-r[v]['hp']/r[base]['hp']:+.0%}"
        print(f"K qwen kv80k P_obs={P_obs//1000}k load={load}: vs prog | cp {f('cp')} | cp2 {f('cp2')} | oracle cp2 vs oracle prog {f('cp2_oracle','prog_oracle')} | prog vs fifo {f('prog','fifo')}", flush=True)
        rows.append({'P_obs': P_obs, 'load': load, **r})
json.dump(rows, open('asym_cp_kv.json', 'w'), indent=1)
