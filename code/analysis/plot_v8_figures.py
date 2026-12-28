"""Paper figures from the v8 result tables (no recomputation: reads outputs/v8_tables/{matrix,telemetry}.json).

  fig1_main_e2e        mean program JCT vs same-session fcfs, horizon / sprint2 / PR #65283, 95% CI (v8 arms)
  fig2_ablation        ladder v8_ord -> req_gate_ord_resid -> v8 sprint2 -> v8 horizon, one panel per trace
  fig3_telemetry       HBM prefix-hit share and PCIe CPU->GPU reload (two panels, not a dual axis); PR #65283 from
                       the same horizon session when it ran there
  fig4_load_tier       (a,b) Dense and MoE load curves side by side, (c,d) CPU-tier size, (e) multi-seed robustness
                       (same-session v8h data; baselines from another session of that seed drawn as squares)
  fig5_pareto          (a) mean vs P99 per trace for sprint2 / horizon / v8_budget / v8_kv; (b) horizon vs PR #65283 /
                       request-level gate, same session
Colors follow the method, never its rank (validated categorical order, dataviz reference palette, light mode).
Cell flags in labels: dagger = runaway-cap imbalance (clean mean shown in matrix.md), warning = survivorship (ok/N).
Reads matrix.json, telemetry.json and sessions.json (build_v8_tables.py).
Usage: <python with matplotlib> plot_v8_figures.py <outputs/v8_tables> [--formats pdf,png]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

COLOR = {   # fixed per method (dataviz reference palette slots 1..7, validated adjacent-pair CVD / normal-vision)
    'v8_horizon': '#257de0', 'v8_sprint2': '#f47230', 'v8_ord': '#00b894', 'req_gate_ord_resid': '#f2a600',
    'pr65283_n16': '#ee7fac', 'mars_engine_only': '#008a17', 'autellix_nopreempt': '#6a4ce2',
    'v8_budget': '#ec4647', 'fcfs': '#9e9e9e',
    'v8_kv': '#257de0',                       # our variant: horizon's hue + hatch (no 9th hue)
    'cadence_n16': '#6a4ce2', 'fcfs_rep': '#9e9e9e',   # composite encodings: Autellix / fcfs hue + hatch & square
    'v8_kv2': '#257de0'}                                 # Price 2' (round 19): horizon hue + cross-hatch / triangle
HATCH = {'v8_kv': '////', 'v8_kv2': 'xxxx', 'cadence_n16': '\\\\', 'fcfs_rep': '....'}
MARKER = {'v8_kv': 'D', 'v8_kv2': '^', 'cadence_n16': 's', 'fcfs_rep': 'x'}
LABEL = {'v8_horizon': 'v8 horizon (ours)', 'v8_sprint2': 'v8 sprint2', 'v8_ord': 'program order only',
         'req_gate_ord_resid': 'request-level gate', 'pr65283_n16': 'vLLM PR #65283', 'mars_engine_only': 'MARS engine',
         'autellix_nopreempt': 'Autellix', 'v8_budget': 'v8 horizon + pause budget', 'fcfs': 'fcfs (vLLM default)',
         'v8_kv': 'v8 horizon + HBM residency (v8_kv)', 'cadence_n16': 'vLLM PR #54627 (cadence)',
         'fcfs_rep': 'fcfs repeat (noise floor)', 'v8_kv2': "v8 horizon + resident-first (v8_kv2)"}
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
# base operating points of the load / tier sweeps (cluster chains): trace key -> (offered rate, CPU tier GiB)
SWEEP_BASE = {'llama8b_suite_mixed_s61': (0.10, 50), 'suite_mixed_s62': (0.30, 100)}


def style():
    plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 8, 'axes.edgecolor': TEXT2, 'axes.linewidth': 0.6,
                         'axes.labelcolor': TEXT, 'xtick.color': TEXT2, 'ytick.color': TEXT2, 'text.color': TEXT,
                         'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                         'savefig.bbox': 'tight', 'savefig.dpi': 200})


def recess(ax, axis='x'):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, out: Path, name: str, formats):
    for f in formats:
        fig.savefig(out / f'{name}.{f}')
    plt.close(fig)


def pretty(key: str, row: dict) -> str:
    model = 'Llama-8B' if row['model'].startswith('llama') else 'Qwen3-30B'
    kv = 'tight KV' if row['kv'].startswith('tight') else 'offload'
    wl = re.sub(r'^llama8b_', '', key).replace('_nooff', '').replace('_', ' ')
    return f'{model} · {kv} · {wl}'


def flags(row: dict, col: str) -> str:
    v = row['cells'].get(col) or {}
    f = ''
    cap = v.get('capped_calls') or {}
    if cap and abs(cap.get('fcfs', 0) - cap.get('arm', 0)) > 5:
        f += ' †'
    if row.get('survivorship_flag'):
        f += ' ⚠'
    return f


def fig_main(matrix: dict, out: Path, formats):
    keys = [k for k in sorted(matrix, key=lambda k: (matrix[k]['model'], matrix[k]['kv'], k))
            if 'v8_horizon' in matrix[k]['cells'] or 'v8_sprint2' in matrix[k]['cells']]
    series = ['v8_horizon'] + [m for m in ('v8_kv', 'v8_kv2') if any(m in matrix[k]['cells'] for k in matrix)] + \
        ['v8_sprint2', 'pr65283_n16'] + (['cadence_n16'] if any('cadence_n16' in matrix[k]['cells'] for k in matrix)
                                         else [])
    nmax = max(sum(m in matrix[k]['cells'] for m in series) for k in keys)
    fig, ax = plt.subplots(figsize=(6.5, 0.09 * nmax * len(keys) + 1.2))
    h = 0.84 / nmax - 0.03                            # bars of one trace fill <= 84% of its row; 0.03 surface gap
    for i, k in enumerate(keys):
        row = matrix[k]
        present = [m for m in series if m in row['cells']]      # pack only the methods this trace has
        for j, s in enumerate(present):
            v = row['cells'][s]
            y = i + (j - (len(present) - 1) / 2) * (h + 0.03)
            ax.barh(y, v['mean'], height=h, color=COLOR[s], label=LABEL[s], hatch=HATCH.get(s),
                    edgecolor='white' if s in HATCH else None, linewidth=0)
            if v.get('ci'):
                ax.errorbar(v['mean'], y, xerr=[[v['mean'] - v['ci'][0]], [v['ci'][1] - v['mean']]], fmt='none',
                            ecolor=TEXT2, elinewidth=0.7, capsize=1.5)
            if s == 'v8_horizon':                              # label right of 0 and of the CI: never hits a whisker
                x = max(0.0, v['mean'], (v.get('ci') or [0, 0])[1]) + 1.2
                ax.text(x, y, f"{v['mean']:+.0f}%", va='center', ha='left', fontsize=6.5, color=TEXT)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([pretty(k, matrix[k]) + flags(matrix[k], 'v8_horizon') for k in keys], fontsize=7)
    ax.axvline(0, color=TEXT2, linewidth=0.8)
    ax.set_xlabel('mean program JCT vs same-session fcfs (%)  —  lower is better')
    recess(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=COLOR[s], hatch=HATCH.get(s), edgecolor='white')
               for s in series]
    ax.set_ylim(len(keys) - 0.5, -0.5)
    ax.legend(handles, [LABEL[s] for s in series], loc='lower left', bbox_to_anchor=(0, 1.0), ncol=3, fontsize=7)
    ax.set_title('End-to-end: mean program JCT vs fcfs (95% bootstrap CI)', loc='left', fontsize=9, pad=30)
    ax.annotate('† runaway-generation imbalance (see clean mean in matrix.md);  ⚠ survivorship: some arm '
                'completed < 95% (ok/N in matrix.md)', xy=(0, 0), xycoords='axes fraction', xytext=(-120, -34),
                textcoords='offset points', fontsize=6.5, color=TEXT2)
    save(fig, out, 'fig1_main_e2e', formats)
    return len(keys)


def fig_ablation(matrix: dict, out: Path, formats):
    steps = ['v8_ord', 'req_gate_ord_resid', 'v8_sprint2', 'v8_horizon']
    keys = [k for k in sorted(matrix, key=lambda k: (matrix[k]['model'], matrix[k]['kv'], k))
            if sum(s in matrix[k]['cells'] for s in steps) >= 3]
    if not keys:
        return 0
    ncol = 4
    nrow = (len(keys) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.0, 1.9 * nrow + 0.4), sharey=True, squeeze=False)
    fig.subplots_adjust(hspace=0.75, wspace=0.12)
    lo = min(min(matrix[k]['cells'][s]['mean'] for s in steps if s in matrix[k]['cells']) for k in keys)
    hi = max(max(matrix[k]['cells'][s]['mean'] for s in steps if s in matrix[k]['cells']) for k in keys)
    for ax, k in zip(axes.flat, keys):
        cells = matrix[k]['cells']
        for x, s in enumerate(steps):
            if s in cells:
                ax.bar(x, cells[s]['mean'], width=0.78, color=COLOR[s])
        ax.axhline(0, color=TEXT2, linewidth=0.7)
        ax.set_xticks([])
        ax.set_title(pretty(k, matrix[k]).replace(' · ', '\n', 1) + flags(matrix[k], 'v8_horizon'), fontsize=6.5)
        ax.set_ylim(min(lo, 0) - 5, max(hi, 0) + 5)
        recess(ax, 'y')
    for ax in axes.flat[len(keys):]:
        ax.axis('off')
    for ax in axes[:, 0]:
        ax.set_ylabel('JCT vs fcfs (%)')
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[s]) for s in steps]
    fig.legend(handles, [LABEL[s] for s in steps], loc='lower center', ncol=4, fontsize=7,
               bbox_to_anchor=(0.5, 0.905))
    save(fig, out, 'fig2_ablation', formats)
    return len(keys)


def fig_telemetry(tele: dict, out: Path, formats):
    rows = []
    for label, r in tele.items():
        h = r.get('horizon') or {}
        s = r.get('sprint2') or {}
        base = (h or s).get('fcfs')
        if base is None:
            continue
        rows.append((label, base, (s.get('v8') if s else None), (h.get('v8') if h else None),
                     (h.get('baselines') or {}).get('pr65283_n16')))
    if not rows:
        return 0
    rows.sort(key=lambda r: (not r[0].startswith('MoE'), r[0]))   # MoE block, then Dense; alphabetical within
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 0.36 * len(rows) + 1.0), sharey=True)
    hgt = 0.18
    names = [('fcfs', 0), ('v8_sprint2', 1), ('v8_horizon', 2), ('pr65283_n16', 3)]
    for i, (label, *vals) in enumerate(rows):
        for (name, j), v in zip(names, vals):
            if v is None:
                continue
            y = i + (j - 1.5) * (hgt + 0.03)
            a1.barh(y, 100 * v['hbm_hit_share'], height=hgt, color=COLOR[name])
            a2.barh(y, v['pcie_load_TB'], height=hgt, color=COLOR[name])
    a1.set_yticks(range(len(rows)))
    a1.set_yticklabels([r[0] for r in rows], fontsize=7)
    a1.set_xlabel('HBM prefix-hit share of prompt tokens (%)')
    a2.set_xlabel('PCIe CPU→GPU KV reload (TB)\n(0 = tight KV, no CPU tier)')
    for a in (a1, a2):
        recess(a)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[n]) for n, _ in names]
    a1.set_ylim(len(rows) - 0.45, -0.55)
    fig.tight_layout(rect=(0, 0, 1, 0.97), w_pad=2.5)
    fig.legend(handles, [LABEL[n] for n, _ in names], loc='upper center', ncol=4, fontsize=7,
               bbox_to_anchor=(0.55, 1.0))
    save(fig, out, 'fig3_telemetry', formats)
    return len(rows)


def cell_flag(cell: dict) -> bool:
    """Survivorship for one method's point: it or its session's fcfs completed < 95% of programs."""
    c = cell.get('completed') or {}
    return any(n and ok / n < 0.95 for ok, n in (c.get('arm', (1, 1)), c.get('fcfs', (1, 1))))


def sweep_points(matrix: dict):
    """{base trace: {'load': {rate: cells}, 'tier': {GiB: cells}}} from trace-key suffixes."""
    out: dict = {}
    for key, row in matrix.items():
        m = re.match(r'^(.*?)(?:_r(\d{3})|_off(\d+)|_(nooff))?$', key)
        base = m.group(1)
        if base not in SWEEP_BASE:
            continue
        rate0, tier0 = SWEEP_BASE[base]
        d = out.setdefault(base, {'load': {}, 'tier': {}})
        flag = {c: cell_flag(v) for c, v in row['cells'].items()}
        d.setdefault('key', {})
        if m.group(2):
            d['load'][int(m.group(2)) / 100] = (row['cells'], flag)
            d['key'][('load', int(m.group(2)) / 100)] = key
        elif m.group(3):
            d['tier'][int(m.group(3))] = (row['cells'], flag)
            d['key'][('tier', int(m.group(3)))] = key
        elif m.group(4):
            d['tier'][0] = (row['cells'], flag)
            d['key'][('tier', 0)] = key
        else:
            d['load'][rate0] = (row['cells'], flag)
            d['tier'][tier0] = (row['cells'], flag)
            d['key'][('load', rate0)] = d['key'][('tier', tier0)] = key
    return out


# multi-seed groups for the robustness panel: label -> trace keys (one per seed)
SEED_GROUPS = [('Dense · DR fork-join\noffload', ['llama8b_drlock_s33', 'llama8b_drlock_s44', 'llama8b_drlock_s55']),
               ('Dense · DR fork-join\ntight KV', ['llama8b_drlock_s33_nooff', 'llama8b_drlock_s44_nooff',
                                                   'llama8b_drlock_s55_nooff']),
               ('Dense · suite mixed\noffload', ['llama8b_suite_mixed_s61', 'llama8b_suite_mixed_s62',
                                                  'llama8b_suite_mixed_s63']),
               ('Dense · swe loop\noffload', ['llama8b_swe_loop_s61', 'llama8b_swe_loop_s62']),
               ('Dense · tree\noffload', ['llama8b_tree_lock_s61', 'llama8b_tree_lock_s62', 'llama8b_tree_lock_s63']),
               ('Dense · pipeline (homog.)\noffload', ['llama8b_pipeline_s61', 'llama8b_pipeline_s62']),
               ('MoE · suite mixed\noffload', ['suite_mixed_s61', 'suite_mixed_s62', 'suite_mixed_s63']),
               ('MoE · DR fork-join\noffload', ['drlock_s33', 'drlock_s44', 'drlock_s55']),
               ('MoE · DR fork-join\ntight KV', ['drlock_s33_nooff', 'drlock_s44_nooff'])]
SEED_METHODS = ['v8_horizon', 'req_gate_ord_resid', 'pr65283_n16']


def seed_points(matrix: dict, sessions: dict) -> list:
    """[(group label, {method: [(seed trace, mean %, same_session)]}, seeds present)]. Same-session values come from
    the v8h_* session of that seed; a baseline missing there falls back to the matrix cell (another session of the
    same seed, vs its own fcfs) and is marked same_session=False."""
    out = []
    for label, keys in SEED_GROUPS:
        per: dict = {m: [] for m in SEED_METHODS}
        present = 0
        for k in keys:
            ses = sessions.get('v8h_' + k, {}).get('cells', {})
            if 'v8_horizon' not in ses:
                continue
            present += 1
            for m in SEED_METHODS:
                if m in ses:
                    per[m].append((k, ses[m]['mean'], True))
                elif m in matrix.get(k, {}).get('cells', {}):
                    per[m].append((k, matrix[k]['cells'][m]['mean'], False))
        if present:
            out.append((label, per, present))
    return out


def _load_panel(ax, d: dict, methods, xlabel):
    for s in methods:
        xs = sorted(x for x, (cells, _) in d.items() if s in cells)
        if not xs:
            continue
        ys = [d[x][0][s]['mean'] for x in xs]
        ax.plot(xs, ys, color=COLOR[s], linewidth=2, marker=MARKER.get(s, 'o'), markersize=4, label=LABEL[s],
                linestyle='-' if len(xs) > 1 else 'none')
        for x, y in zip(xs, ys):
            if d[x][1].get(s):                              # survivorship-flagged point: hollow ring
                ax.plot(x, y, marker='o', markersize=7, markerfacecolor='white', markeredgecolor=COLOR[s])
    ax.axhline(0, color=TEXT2, linewidth=0.7)
    ax.set_xlabel(xlabel)
    recess(ax, 'y')


def fig_load_tier(matrix: dict, out: Path, formats, sessions: dict | None = None):
    pts = sweep_points(matrix)
    seeds = seed_points(matrix, sessions or {})
    if not pts and not seeds:
        return 0
    methods = ['v8_horizon', 'v8_sprint2', 'v8_budget', 'v8_ord', 'req_gate_ord_resid', 'pr65283_n16', 'cadence_n16',
               'mars_engine_only']
    bases = [b for b in ('llama8b_suite_mixed_s61', 'suite_mixed_s62') if b in pts]
    fig = plt.figure(figsize=(8.6, 7.8))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.05], hspace=0.62, wspace=0.18)
    n = 0
    for row, kind in ((0, 'load'), (1, 'tier')):
        first = None
        for c, base in enumerate(bases):
            d = pts[base][kind]
            ax = fig.add_subplot(gs[row, c], sharey=first)
            first = first or ax
            n += len(d)
            model = 'Dense Llama-8B' if base.startswith('llama') else 'MoE Qwen3-30B'
            if kind == 'load':
                _load_panel(ax, d, methods, 'offered load (programs / s)')
                xs = sorted(d)
                ax.set_xticks(xs)
                ax.set_xticklabels([f"{x:.2f}\nfcfs {d[x][0][next(iter(d[x][0]))]['fcfs_mean_s']:.0f} s" for x in xs],
                                   fontsize=6.5)
                tier = SWEEP_BASE[base][1]
                ax.set_title(f"({'ab'[c]}) {model} · suite mixed · load ({tier} GiB CPU tier)",
                             fontsize=7, loc='left')
            else:
                _load_panel(ax, d, methods, 'CPU KV tier (GiB; 0 = tight KV, no offload)')
                for x in d:                          # every session of the same trace: small dots (session variance)
                    key = pts[base]['key'].get(('tier', x))
                    for s_ in (sessions or {}).values():
                        if s_['trace'] != key:
                            continue
                        for m in ('v8_horizon', 'pr65283_n16'):
                            if m in s_['cells']:
                                ax.scatter(x, s_['cells'][m]['mean'], s=9, color=COLOR[m], alpha=0.8, zorder=1,
                                           linewidth=0)
                xs = sorted(d)
                ax.set_xticks(xs)
                ax.set_xticklabels([f'{x:g}' for x in xs], fontsize=6.5)
                ax.set_title(f"({'cd'[c]}) {model} · suite mixed · CPU-tier size", fontsize=7,
                             loc='left')
            if c == 0:
                ax.set_ylabel('mean JCT vs fcfs (%)')
            else:
                plt.setp(ax.get_yticklabels(), visible=False)
    if seeds:
        ax = fig.add_subplot(gs[2, :])
        w = 0.24
        for g, (label, per, present) in enumerate(seeds):
            for j, m in enumerate(SEED_METHODS):
                x0 = g + (j - 1) * w
                vals = per[m]
                for i, (k, y, same) in enumerate(vals):
                    ax.scatter(x0 + (i - (len(vals) - 1) / 2) * 0.05, y, s=20, marker='o' if same else 's',
                               color=COLOR[m], edgecolor='white', linewidth=0.8, zorder=3)
                if vals:
                    mu = sum(y for _, y, _ in vals) / len(vals)
                    ax.plot([x0 - w * 0.42, x0 + w * 0.42], [mu, mu], color=COLOR[m], linewidth=2, zorder=2)
            n += present
        ax.set_xticks(range(len(seeds)))
        ax.set_xticklabels([lab.replace(' · ', '\n', 1) + f'\n{p} seeds' for lab, _, p in seeds], fontsize=6)
        ax.axhline(0, color=TEXT2, linewidth=0.7)
        ax.set_ylabel('mean JCT vs fcfs (%)')
        ax.set_title('(e) Multi-seed robustness: dots = seeds, bar = seed mean (same session)', fontsize=7,
                     loc='left')
        recess(ax, 'y')
    handles = [plt.Line2D([], [], color=COLOR[m], linewidth=2, marker=MARKER.get(m, 'o'), markersize=4) for m in methods]
    fig.legend(handles, [LABEL[m] for m in methods], loc='upper center', ncol=4, fontsize=7, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.02, 0.005, 'hollow ring = this method or its session fcfs completed < 95% of programs (JCT over '
             'survivors).  (c,d) small dots = every session of that trace.  (e) square = baseline taken from another '
             'session of the same seed.', fontsize=6, color=TEXT2)
    fig.subplots_adjust(top=0.9, bottom=0.13)
    save(fig, out, 'fig4_load_tier', formats)
    return n


def fig_pareto(matrix: dict, out: Path, formats, sessions: dict | None = None):
    methods = ['v8_sprint2', 'v8_horizon', 'v8_budget', 'v8_kv']
    keys = [k for k in matrix if sum(m in matrix[k]['cells'] for m in methods) >= 2]
    rivals = ['v8_horizon', 'req_gate_ord_resid', 'pr65283_n16', 'cadence_n16']
    ses = {n: s for n, s in (sessions or {}).items()
           if not n.startswith('v8r_') and 'v8_horizon' in s['cells'] and len(set(rivals) & set(s['cells'])) >= 2}
    if not keys and not ses:
        return 0
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 4.0), sharey=True)
    for k in keys:
        cells = matrix[k]['cells']
        pts = [(cells[m]['p99'], cells[m]['mean'], m) for m in methods if m in cells]
        a1.plot([p[0] for p in pts], [p[1] for p in pts], color=GRID, linewidth=1, zorder=1)
        for x, y, m in pts:
            a1.scatter(x, y, s=26 if m == 'v8_kv' else 22, color=COLOR[m], marker=MARKER.get(m, 'o'),
                       edgecolor='white', linewidth=1.2, zorder=2)
    for m in methods:
        if any(m in matrix[k]['cells'] for k in keys):
            a1.scatter([], [], s=22, color=COLOR[m], marker=MARKER.get(m, 'o'), label=LABEL[m])
    n_arrow = 0
    for n_, s in (sessions or {}).items():           # same-session shifts from horizon to each opt-in variant
        cells = s['cells']
        if 'v8_horizon' not in cells:
            continue
        h = cells['v8_horizon']
        if any(m in cells for m in ('v8_budget', 'v8_kv', 'v8_kv2')):
            a1.scatter(h['p99'], h['mean'], s=16, color=COLOR['v8_horizon'], edgecolor='white', linewidth=1, zorder=4)
        for m in ('v8_budget', 'v8_kv', 'v8_kv2'):
            if m in cells:
                a1.annotate('', xy=(cells[m]['p99'], cells[m]['mean']), xytext=(h['p99'], h['mean']),
                            arrowprops=dict(arrowstyle='->', color=COLOR[m] if m == 'v8_budget' else TEXT2,
                                            linewidth=1.2), zorder=3)
                a1.scatter(cells[m]['p99'], cells[m]['mean'], s=30, color=COLOR[m], marker=MARKER.get(m, 'o'),
                           edgecolor='white', linewidth=1.2, zorder=4)
                n_arrow += 1
    if any('v8_kv2' in s['cells'] for s in (sessions or {}).values()):
        a1.scatter([], [], s=22, color=COLOR['v8_kv2'], marker=MARKER['v8_kv2'], label=LABEL['v8_kv2'])
    a1.set_title(f'(a) v8 variants: {len(keys)} traces; {n_arrow} same-session\narrows horizon -> variant',
                 loc='left', fontsize=7.5)
    for n_, s in ses.items():
        cells = s['cells']
        pts = [(cells[m]['p99'], cells[m]['mean'], m) for m in rivals if m in cells]
        a2.plot([p[0] for p in pts], [p[1] for p in pts], color=GRID, linewidth=1, zorder=1)
        for x, y, m in pts:
            a2.scatter(x, y, s=22, color=COLOR[m], marker=MARKER.get(m, 'o'), edgecolor='white', linewidth=1.2,
                       zorder=2)
    for m in rivals:
        if any(m in s['cells'] for s in ses.values()):
            a2.scatter([], [], s=22, color=COLOR[m], marker=MARKER.get(m, 'o'), label=LABEL[m])
    a2.set_title(f'(b) horizon vs baselines,\nsame session: {len(ses)} sessions', loc='left', fontsize=7.5)
    for a in (a1, a2):
        a.axhline(0, color=TEXT2, linewidth=0.7)
        a.axvline(0, color=TEXT2, linewidth=0.7)
        a.set_xlabel('P99 program JCT vs fcfs (%)')
        a.legend(fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2)
        recess(a, 'both')
    a1.set_ylabel('mean program JCT vs fcfs (%)')
    fig.tight_layout()
    save(fig, out, 'fig5_pareto', formats)
    return len(keys) + len(ses)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tables')
    ap.add_argument('--formats', default='pdf,png')
    a = ap.parse_args()
    root = Path(a.tables)
    matrix = json.loads((root / 'matrix.json').read_text())
    tele = json.loads((root / 'telemetry.json').read_text())
    sp = root / 'sessions.json'
    sessions = json.loads(sp.read_text()) if sp.exists() else {}
    out = root / 'figures'
    out.mkdir(exist_ok=True)
    style()
    fm = a.formats.split(',')
    counts = {'fig1_main_e2e (traces)': fig_main(matrix, out, fm), 'fig2_ablation (traces)': fig_ablation(matrix, out, fm),
              'fig3_telemetry (traces)': fig_telemetry(tele, out, fm), 'fig4_load_tier (points)': fig_load_tier(matrix, out, fm, sessions),
              'fig5_pareto (traces + sessions)': fig_pareto(matrix, out, fm, sessions)}
    for k, v in counts.items():
        print(f'{k}: {v}')


if __name__ == '__main__':
    main()
