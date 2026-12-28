"""Engine telemetry for the HBM cache-residency mechanism (paper Table 4).

For each trace: fcfs / v8 sprint2 / v8 horizon (each method vs the fcfs of its own run) from Prometheus deltas
(metrics-<arm>-before/after.prom) and the AIOLOS_GATE_STATS line of engine-<arm>.log:
  HBM hit share   local_cache_hit / (local_compute + local_cache_hit + external_kv_transfer) prompt tokens
  PCIe load/store vllm:kv_offload_load_bytes_total / store_bytes_total (CPU tier; 0 without offload)
  async stall     vllm:kv_offload_lookup_async_delay_seconds_sum
  computed        local_compute prompt tokens; preemptions; gated-step share; per-program pause p95 / max
Other completed arms of the same run (baselines) are reported too, under `baselines` in the JSON.
Usage: python v8_telemetry.py <out.json> <label>=<sprint2_run_dir>,<horizon_run_dir> [...]
       (either side may be empty, e.g. label=,<horizon_dir>)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def prom(f: Path) -> dict:
    out: dict = {}
    for line in open(f):
        if line.startswith('#'):
            continue
        m = re.match(r'([a-zA-Z_:]+)(\{[^}]*\})? ([\d.e+-]+)', line)
        if not m:
            continue
        name, labels, v = m[1], m[2] or '', float(m[3])
        if name == 'vllm:prompt_tokens_by_source_total':
            k = 'pt_' + re.search(r'source="(\w+)"', labels)[1]
        elif name in ('vllm:num_preemptions_total', 'vllm:kv_offload_load_bytes_total',
                      'vllm:kv_offload_store_bytes_total', 'vllm:kv_offload_lookup_async_delay_seconds_sum'):
            k = name.split(':', 1)[1]
        else:
            continue
        out[k] = out.get(k, 0.0) + v
    return out


def arm_stats(d: Path, arm: str) -> dict:
    a, b = prom(d / f'metrics-{arm}-after.prom'), prom(d / f'metrics-{arm}-before.prom')
    x = {k: a[k] - b.get(k, 0.0) for k in a}
    comp, hit, ext = (x.get('pt_local_compute', 0), x.get('pt_local_cache_hit', 0), x.get('pt_external_kv_transfer', 0))
    r = {'computed_M': round(comp / 1e6, 2), 'hbm_hit_M': round(hit / 1e6, 2), 'cpu_hit_M': round(ext / 1e6, 2),
         'hbm_hit_share': round(hit / max(1.0, comp + hit + ext), 3),
         'pcie_load_TB': round(x.get('kv_offload_load_bytes_total', 0) / 1e12, 2),
         'pcie_store_TB': round(x.get('kv_offload_store_bytes_total', 0) / 1e12, 2),
         'async_stall_s': round(x.get('kv_offload_lookup_async_delay_seconds_sum', 0)),
         'preemptions': int(x.get('num_preemptions_total', 0))}
    last = None
    log = d / f'engine-{arm}.log'
    if log.exists():
        for line in open(log, errors='replace'):
            if 'AIOLOS_GATE_STATS' in line:
                last = line
    if last:
        g = json.loads(last.split('AIOLOS_GATE_STATS ', 1)[1])
        r['gated_share'] = round(g['gated_steps'] / max(1, g['steps']), 2)
        pp = g.get('prog_paused_s') or {}
        r['pause_p95_s'], r['pause_max_s'] = pp.get('p95'), pp.get('max')
        # round 19-21 counters (absent in older logs): residency diagnostics, Price 2' holds, unified-queue moves
        if 'kv_diag_admitted' in g:
            r['diag_admitted'] = g['kv_diag_admitted']
            r['diag_lost_share'] = round(g.get('cached_lost_while_waiting', 0) /
                                         max(1, g.get('kv_diag_cached_at_arrival', 0)), 3)
        if 'kv2_holds_waiting' in g:
            r['kv2_holds'] = g['kv2_holds_waiting'] + g.get('kv2_holds_running_prefill', 0)
        if 'aw_moved' in g:
            r['aw_moved'] = g['aw_moved']
            r['aw_blocked_req_steps'] = g.get('aw_blocked_req_steps', 0)
    return r


def horizon_arm(d: Path) -> str:
    """The session's v8 horizon arm: `v8` (code_v8..v8c, v8e offload sessions), `v8_diag` (code_v8d), `v8_all`."""
    for a in ('v8', 'v8_diag', 'v8_all'):
        if (d / f'metrics-{a}-after.prom').exists():
            return a
    return 'v8'


def main():
    out = Path(sys.argv[1])
    res = {}
    for spec in sys.argv[2:]:
        label, dirs = spec.split('=', 1)
        s_dir, h_dir = (dirs.split(',') + [''])[:2]
        row = {}
        for rule, dd in (('sprint2', s_dir), ('horizon', h_dir)):
            if not dd:
                continue
            d = Path(dd)
            v8arm = horizon_arm(d)
            row[rule] = {'fcfs': arm_stats(d, 'fcfs'), 'v8': arm_stats(d, v8arm), 'run': d.name}
            others = sorted(f.name[len('metrics-'):-len('-after.prom')] for f in d.glob('metrics-*-after.prom'))
            others = [a for a in others if a not in ('fcfs', v8arm) and (d / f'metrics-{a}-before.prom').exists()]
            if others:                                   # same-session baselines (additive key; fig3 ignores it)
                row[rule]['baselines'] = {a: arm_stats(d, a) for a in others}
        res[label] = row
    out.write_text(json.dumps(res, indent=1))
    hdr = ('| trace | arm | HBM hit share | HBM hits (M tok) | CPU-tier hits (M) | PCIe load TB | PCIe store TB | '
           'async stall s | computed (M) | preempt | gated | pause p95 / max s | diag admitted | cached lost '
           'while waiting | aw moved |')
    lines = [hdr, '|' + '---|' * 15]
    for label, row in res.items():
        for rule in ('sprint2', 'horizon'):
            if rule not in row:
                continue
            for arm in ['fcfs', 'v8'] + sorted(row[rule].get('baselines', {})):
                v = row[rule][arm] if arm in ('fcfs', 'v8') else row[rule]['baselines'][arm]
                name = arm if arm not in ('fcfs', 'v8') else ('fcfs' if arm == 'fcfs' else f'v8 {rule}')
                if arm == 'fcfs':
                    name += f' ({rule} run)'
                pause = f"{v.get('pause_p95_s', '')} / {v.get('pause_max_s', '')}" if 'pause_p95_s' in v else ''
                lines.append(f"| {label} | {name} | {v['hbm_hit_share']:.1%} | {v['hbm_hit_M']} | {v['cpu_hit_M']} | "
                             f"{v['pcie_load_TB']} | {v['pcie_store_TB']} | {v['async_stall_s']} | {v['computed_M']} | "
                             f"{v['preemptions']} | {v.get('gated_share', '')} | {pause} | "
                             f"{v.get('diag_admitted', '')} | "
                             f"{format(v['diag_lost_share'], '.1%') if 'diag_lost_share' in v else ''} | "
                             f"{v.get('aw_moved', '')} |")
    md = '\n'.join(lines) + '\n'
    out.with_suffix('.md').write_text(md)
    print(md)


if __name__ == '__main__':
    main()
