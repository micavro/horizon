# Paper evaluation blueprint (round 14, 2026-12-15)

Method = **v8 (horizon)**: engine-side censoring-aware residuals, prefill-phase program order, horizon exchange hold
(`AIOLOS_V8_RULE=horizon`, local default since round 11). Zero offline prior. Cells: % mean program JCT vs the SAME
session's fcfs (paired programs, 95% bootstrap CI), real GPU, vLLM 0.30 AsyncScheduler, `--uniform-max-tokens 4096`.
Sources: `matrix.{md,json}`, `telemetry.{md,json}`, `runs/*.json` (`analysis/build_v8_tables.py`,
`analysis/v8_telemetry.py`).

**Runaway rule (Llama-8B).** Calls that hit the 4,096-token cap are degenerate generation. They inflate their own
program AND congest the engine for everyone, so excluding runaway programs ("clean") does not remove the externality.
The same trace's fcfs differs by up to 38% between sessions (Llama swe_loop: 1726 s with 16 capped calls vs 2384 s
with 48). For Llama traces with > 5 capped-call imbalance we therefore quote (a) the clean paired mean AND (b) the
absolute JCT of horizon vs sprint2 across sessions; a % vs an inflated fcfs is not a headline.

## Table 1 -- main end-to-end (v8 horizon; best competing baseline in the same session)

| model | KV | workload | fcfs | v8 horizon | P95 / P99 | best baseline | note |
|---|---|---|---|---|---|---|---|
| Qwen3-30B-A3B TP2 | offload 100G | suite_mixed s62 | 905 s | **-51.7%** [-59,-45] | -5 / -8 | mars_engine_only -41.1 | |
| Qwen | offload | dr_mixed s44 | 251 s | **-35.8%** [-45,-24] | -33 / -3 | pr65283_n16 -20.9 | P99 tail: 3 DR programs ~1.9x |
| Qwen | offload | swe_loop s61 | 1208 s | **-11.2%** [-19,-4]; clean -13.1 | +7 / -6 | req_gate_ord_resid -9.7 | |
| Qwen | offload | tree_lock s61 | 177 s | +3.1% [-6,+15] | +3 / +11 | req_gate_ord_resid -3.3 | neutral; pr65283 +9.0 |
| Qwen | offload | pipeline r012 s61 | 447 s | +1.7% [-2,+6] | +8 / -2 | v8 sprint2 -5.9 | neutral; gate rarely fires |
| Qwen | offload | dr_multiwave s61 | 2223 s | **-22.8%** [-31,-13] | -8 / -8 | v8_ord -23.2 (tie) | horizon fixes sprint2's P99 (+7.8 -> -7.6); HBM hit 16.9 -> 41.3% |
| Qwen | tight | dr_mixed s44 | 295 s | **-48.0%** [-56,-40] | -46 / -15 | req_gate_ord_resid -30.8 | 0 programs > 1.02x slower |
| Qwen | tight | mixed s33 | 162 s | -26.9% [-33,-20] | -1 / -11 | pr65283_n16 -29.6, sprint2 -28.1 | **not best** (CIs overlap); TPOT -87% |
| Qwen | tight | suite_mixed s62 | 2218 s | **-63.2%** [-71,-57] (118/120 ok) | -24 / -19 | baselines running (v8_ord, req, pr65283, mars) | HBM hit 55.0 -> 71.4%, computed 29.9 -> 19.0 M |
| Llama-3.1-8B TP1 | offload 50G | suite_mixed s61 | 1261 s | **-51.9%** [-61,-44] | -27 / -11 | v8_ord -29.8 | absolute 682 s vs sprint2 927 s |
| Llama | offload | mixed s22 | 179 s | **-25.0%** [-34,-16]; clean -22.1 | +22 / +7 | pr65283 clean -19.1 | absolute 131 s vs sprint2 158 s |
| Llama | offload | tree_lock s61 | 319 s | **-12.1%** [-22,-1] | -10 / -2 | pr65283_n16 -6.6 | absolute 276 s vs 298 s |
| Llama | offload | dr_multiwave s61 | 4324 s | queued (asus03 Wave 4) | | v8_ord -39.2 (sprint2 -35.6) | |
| Llama | offload | dr_mixed s44 | 267 s | **-26.2%** [-34,-17] | -31 / +1 | req_gate_ord_resid -8.4 | pr65283 running |
| Llama | offload (high load 0.14) | suite_mixed s61 r014 | 1809 s | **-59.8%** [-68,-51] | -27 / -15 | baselines running | load curve 0.06 / 0.10 / 0.14: -37.6 / -51.9 / -59.8 |
| Llama | offload | dr_mixed s33 | 1056 s | (sprint2 **-48.2%** [-56,-40]) | -28 / -25 | v8_ord -42.9; pr65283 -20.3 | horizon queued (asus04 Wave 4) |
| Llama | offload (low load 0.06) | suite_mixed s61 r006 | 1201 s | -37.6% [-47,-27] | -21 / -5 | v8_ord **-43.1** | **not best** at low load: ordering alone wins |
| Llama | offload | swe_loop s61 | 1726 s* | -42.8% vs inflated fcfs | | | **corrected: horizon 1363 s vs sprint2 1223 s absolute -> not a win; seed 62 queued** |
| Llama | offload | pipeline s61 | 693 s | +7.9% [-3,+23]; clean +5.8 | +8 / +29 | v8_ord +0.0 | 23 vs 12 capped calls; 1 transient HTTP failure |
| Llama | offload | longctx s61 | 2094 s* | -33.6% vs inflated fcfs | | | **no-headroom row: gate fired 0.09% of steps; horizon 1924 s vs sprint2 1874 s** |
| Llama | tight | dr_mixed s44 | 352 s | **-43.3%** [-52,-32] | -44 / -13 | mars_engine_only +72.2 | |
| Llama | tight | mixed s22 | 211 s | **-37.7%** [-46,-29]; clean -34.6 | +7 / -10 | req_gate_ord_resid -33.3 | |
| Llama | tight | suite_mixed s61 | 3041 s (51/80 done) | 68/80 completed; -51.4% (n=43 common) | | **pr65283_n16 78/80, -78.9%** | overload regime (fcfs 64%); PR #65283 wins here -- see forensics |

\* fcfs of the sprint2 session (the horizon session's fcfs was runaway-inflated).

## Forensics: PR #65283 wins the Llama tight-KV overload (round 14)

| arm | ok/80 | DR / pipe / swe / api | preempt | computed | HBM hit share | reusable-prefix hit: swe / api / DR | waiting (mean) |
|---|---|---|---|---|---|---|---|
| fcfs | 51 | 3/18, 0/5, 12/14, 36/43 | 21 | 27.2 M | 48% | 0.51 / 0.33 / 0.45 | 32 |
| v8 horizon | 68 | 10/18, 3/5, 12/14, 43/43 | 13 | 21.0 M | 53% | 0.56 / 0.50 / 0.58 | 34 |
| **pr65283_n16** | **78** | 16/18, 5/5, 14/14, 43/43 | 43 | **11.9 M** | **80%** | **0.85 / 0.89** / 0.47 | **74** |

Mechanism (verified in telemetry): under request-level priority, a loop program's continuation call (small new-token
count) outranks every cold prefill, and PR #65283 withholds ALL lower-priority prefills while any higher-priority
request is in its first 16 tokens. The waiting queue doubles (74 vs 34), few cold contexts are allocated at once, and
loop programs' prefixes stay resident between tool calls (swe reuse 0.85 vs 0.56) instead of being evicted and
recomputed (no CPU tier). Cost: TTFT P95 +245%. Horizon has no KV term: the v8 path calls the hold rule with
`kv_usage=1.0, kv_min=0`, so it prices decode interference only and keeps admitting cold prefills that evict live
prefixes. The gap is regime-specific: with a CPU tier (eviction becomes a cheap reload) PR #65283 gets -15.7% vs
horizon -51.9% on the same workload; outside overload (Qwen suite tight, fcfs completes >= 95%) horizon -63.2% (PR
arm still running). PR #65283 also regresses on swe_loop (Llama +21.7%, clean +6.0%; Qwen +28.0%), pipeline, tree
and dr (-20.3 vs -48.2).

## Survivorship audit (Llama suite_mixed s61, tight KV; all failures = client TimeoutError after 3600 s)

| arm | completed | DR / pipeline / swe / api completed | goodput (prog/h) | output tokens |
|---|---|---|---|---|
| fcfs | 51/80 | 3/18, 0/5, 12/14, 36/43 | 21.5 | 282k |
| v8_ord | 59/80 | 4/18, 0/5, 12/14, 43/43 | 32.2 | 223k |
| req_gate_ord_resid | 61/80 | 6/18, 3/5, 9/14, 43/43 | 42.7 | 219k |
| **v8 horizon** | **68/80** | **10/18**, 3/5, 12/14, 43/43 | 35.6 | **310k** |

Mean JCT vs fcfs by program set: common survivors (n=43) req_gate -54.2 / horizon -51.4; all 80 with failures at
their failure time (lower bound, favours arms that fail more) -41.4 / -37.5; all 80 with failures at the run horizon
(never completed) -38.8 / **-43.5**. req_gate's lower computed tokens (-41.5%) and makespan come from abandoned heavy
programs (its timed-out programs stop issuing calls); fcfs computes the most (27.2 M) yet completes the fewest:
recompute thrash. Report completion rate + both censoring rules with any survivor JCT. Qwen swe_loop s61 also shows
ok 25-26/30 in every arm: the same 4-5 programs fail with HTTP 400 (context overflow) in all arms -- workload, not
scheduler.

## Table 2 -- ablation ladder (same session per column; % vs fcfs)

| trace | v8_ord | req_gate_ord_resid | v8 sprint2 | v8 horizon |
|---|---|---|---|---|
| Qwen suite_mixed s62 | -32.2 | -33.1 | -35.1 | **-51.7** |
| Qwen dr s44 | -19.9 | -13.2 | -28.2 | **-35.8** |
| Qwen dr s44 tight | -27.4 | -30.8 | -45.9 | **-48.0** |
| Qwen swe_loop s61 | -4.5 | -9.7 | -6.2 | **-11.2** |
| Qwen tree s61 | -1.5 | -3.3 | -1.1 | +3.1 |
| Qwen pipeline r012 | -1.7 | -3.9 | **-5.9** | +1.7 |
| Llama suite_mixed s61 | -29.8 | -25.4 | -30.4 | **-51.9** |
| Llama mixed s22 (clean) | -1.4 | -16.6 | -16.4 | **-22.1** |
| Llama mixed s22 tight (clean) | -10.8 | -33.3 | -32.6 | **-34.6** |
| Llama tree s61 | +1.9 | -6.4 | -6.7 | **-12.1** |
| Llama dr s44 tight | -- | -- | -35.4 | **-43.3** |
| Llama pipeline s61 (clean) | -4.3 | +4.2 | +0.3 | +5.8 |
| Llama dr_multiwave s61 | **-39.2** | -25.2 | -35.6 | queued |
| Llama dr s33 | -42.9 | -18.4 | **-48.2** | queued |
| Llama suite r006 (low load) | **-43.1** | -22.9 | -- | -37.6 |
| Qwen dr_multiwave s61 | **-23.2** | -15.9 | -20.4 | -22.8 |
| Qwen mixed s33 tight | -7.5 | -28.1 | **-28.1** | -26.9 |

## Table 3 -- baseline attribution (real GPU)

| baseline | configuration | result | why it loses |
|---|---|---|---|
| vLLM PR #54627 | `cadence_n16` (tuned), v7 sessions | -13.9 .. +2.7% | fixed cadence, no priority or program structure |
| vLLM PR #65283 | `pr65283_n16`, request-level priority feed | suite -40.4 / -15.7 (Llama); swe **+28.0**; Qwen tree **+9.0**; Qwen pipeline **+5.7** [+0.1,+11.3] (TTFT +453%); Llama pipeline +7.9 | unconditional hold for every higher-priority first-N tokens starves prefills when first tokens are due back to back |
| vLLM PR #66927 | -- | n/a | DP+EP only; priority-blind |
| Autellix | full / `nopreempt` / `q16` | Llama suite +22.1 / +24.9 (computed +315%); Llama tree +17.9 / +6.1 / +11.6; Qwen suite -13.8 / -18.7 | LAS demotes long programs (prefix eviction + recompute); not displacement or quantum |
| MARS | `mars_w256` / `mars_engine_only` | engine only: dr +24.9, dr tight +54.8, Llama dr tight +72.2, Llama mixed tight +22.7, Llama suite +4.0 (P95 +146); Qwen suite -41.1 | MLFQ engine side causes the dr / tight-KV regressions; admission causes the mixed ones |

## Table 4 -- engine telemetry (`telemetry.md`; each method vs its own session's fcfs)

| trace | HBM hit share sprint2 / horizon | PCIe load TB | async stall s | computed M | gated steps | pause p95 / max s |
|---|---|---|---|---|---|---|
| Qwen suite s62 (offload) | 53.1% / **77.7%** (fcfs 48.7) | 2.55 / **0.95** (fcfs 2.64) | 3619 / **338** | 5.23 / 5.18 (fcfs 7.1-7.2) | 47% / 68% | 659/1385 ; 1389/1671 |
| Qwen swe s61 (offload) | 72.1% / **78.4%** | 2.76 / **2.01** | 167 / 100 | 3.4 / 3.3 | 14% / 32% | 291/372 ; 476/784 |
| Qwen dr s44 tight | 34.3% / 34.1% | -- | -- | 11.0 / 11.1 | 72% / 76% | 893/974 ; 816/992 |
| Qwen tree s61 (offload) | 27.6% / 28.0% | ~0 | 77 / 51 | 5.7 / 5.6 | 20% / 62% | 97/205 ; 372/650 |
| Qwen pipeline r012 | 20.4% / 20.5% | 0 | 80 / 110 | 4.4 / 4.4 | 0% / 6% | 1/2 ; 30/62 |
| Llama suite s61 (offload) | 48.0% / 52.5% | 3.46 / 3.25 | 7092 / 1580 | 4.61 / **3.44** | 43% / 54% | 774/1855 ; 1291/1920 |
| Llama mixed s22 (offload) | 20.4% / **26.3%** | 0.04 / 0.00 | 4 / 0 | 2.41 / 2.41 | 12% / 78% | 135/242 ; 396/482 |
| Llama mixed s22 tight | 24.5% / 25.5% | -- | -- | 2.47 / 2.42 | 35% / 74% | 214/247 ; 377/476 |
| Llama dr s44 tight | 27.5% / **32.3%** | -- | -- | 8.17 / **7.63** | 52% / 65% | 447/494 ; 601/845 |
| Llama tree s61 (offload) | 28.6% / 30.9% | 0.03 / 0.01 | 272 / 38 | 4.6 / 4.4 | 7% / 46% | 187/261 ; 528/800 |
| Llama pipeline s61 | 28.5% / 28.2% | 0.02 / 0.02 | 695 / 1119 | 3.7 / 3.7 | 1% / 4% | 14/16 ; 15/139 |
| Llama longctx s61 | 63.2% / 69.8% | 0.99 / 0.77 | 23 / 0 | 2.9 / 2.9 | 0.0% / 0.1% | 3/3 ; 7/7 |

## Mechanism synthesis (one rule, three regimes)

Horizon holds a lower-priority prefill v iff `units(Td <= Td_k) * Tp_v > Td_k`: how many higher-priority programs it
would slow, times its prefill time, versus its own wait. Its effect is therefore (gated share) x (value of a hold):
1. **Heterogeneous mixes and tight KV** (suite, mixed, dr): many short higher-priority decodes per heavy prefill ->
   holds fire 54-78% of steps and each one (i) keeps short critical-path calls free of co-scheduled prefill chunks
   (TPOT -61..-81%) and (ii) keeps loop programs' prefixes resident in HBM instead of round-tripping over PCIe (Qwen
   suite: hit share 48.7 -> 77.7%, PCIe load -64%, async stall -78%; Llama dr tight: computed -24%). Wins -22..-52%.
2. **Homogeneous trees** (similar W across programs): holds mostly swap delay among near-equal programs. On Llama
   (23.1 ms decode step) the interference removed is worth it (-12.1%); on the 30B MoE (8.8 ms step, 2.6x faster) the
   same 62% gating buys TPOT -69% but costs TTFT +172% and no HBM gain -> +3.1% (CI spans 0), and the slowdown tail
   grows (9.3% of programs > 2x, max 15x vs 2.4x for sprint2).
3. **Pipelines and long-context loops**: few concurrent short decodes per prefill -> the condition rarely holds (gated
   1-6%; longctx 0.1%) -> horizon is neutral by construction (Qwen pipeline +1.7% [-2,+6]; Llama pipeline +5.8% clean
   with a runaway burst; longctx equal to sprint2 in absolute JCT).

## Fairness and tails

Per-program slowdown vs fcfs (share > 2x, max): Qwen tree 9.3% / 15.2x (sprint2 0.7% / 2.4x); Llama tree 5.8% / 21.4x
(2.5% / 3.2x); Llama pipeline 6.1% / 6.0x (2.0% / 3.1x); Qwen dr tight 0% / 1.02x; Llama mixed tight 0.5% / 4.4x;
Qwen dr s44 P99 -3.1% (sprint2 -29.5%). Horizon has no aging; mean JCT is the target. The parameter-free pause budget
(`AIOLOS_PAUSE_BUDGET=1`: hold iff units*Tp > Td_k + time the program has already been paused) is now wired into the
v8 path locally (arm `v8_budget`, test `test_pause_budget_releases_a_long_paused_program`); it is NOT in the deployed
code_v8 (there it is a no-op for v8).

## Figures (`analysis/plot_v8_figures.py`, `figures/*.pdf|png`)

Regenerate: `~/.venvs/aiolos-plot/bin/python analysis/plot_v8_figures.py outputs/v8_tables` (matplotlib lives in an
isolated venv). fig1 main end-to-end (horizon / sprint2 / PR #65283, 95% CI, † runaway and ⚠ survivorship flags);
fig2 ablation ladder (small multiples); fig3 HBM hit share + PCIe reload (two panels); fig4 load and CPU-tier curves
(points auto-added from `_rNNN`, `_offNN`, `_nooff` trace keys; hollow ring = that point's method or fcfs completed
< 95%); fig5 mean-vs-P99 per trace (v8_budget joins automatically). Colors are fixed per method (validated palette).

## Checklist

MUST-HAVE (queued in Wave 4 unless noted)
- [x] Qwen dr s44 tight, Qwen tree, Qwen pipeline r012, Llama mixed s22 / tight, Llama pipeline, Llama longctx (done).
- [ ] Qwen + Llama dr_multiwave horizon (queued asus01 / asus03 g0).
- [ ] Qwen mixed s33 tight, Qwen suite tight, Llama suite tight (queued).
- [ ] Seeds: Qwen suite s61/s63, Qwen dr s33/s55/s33-tight, Llama dr s33/s55 (+ tight), Llama suite / tree s62/s63,
      Llama swe / pipeline s62 (queued).
- [ ] **Not queued:** runaway control for Llama swe_loop / pipeline / longctx (see recommendation 2).

NICE-TO-HAVE
- [ ] Load curves: Qwen suite r015/r045, Llama suite r006 (done: -37.6%) / r014 (queued) -> Fig. load sensitivity.
- [ ] CPU-tier curves: Llama suite off20 / off100 (queued) + off50 (done) + tight (queued) -> Fig. offload tier.
- [ ] **Not queued:** pause-budget Pareto (recommendation 1); cadence_n16 under code_v8 (recommendation 3).

## Recommended additions to the tail of Wave 4 (need a new staged dir, e.g. `code_v8b`, since code_v8 must not change)

1. **Pause-budget Pareto** (`fcfs v8 v8_budget`) on Qwen tree s61, Llama tree s61, Qwen dr s44 and Qwen suite s62:
   the four traces where horizon's tail is visible. Decision rule: adopt the budget only if it improves P99 / max
   slowdown without losing more than ~2 pts of mean anywhere; otherwise report it as the Pareto point.
2. **Runaway control on Llama swe_loop s61 / pipeline s61**: rerun `fcfs v8_sprint2 v8` in ONE session with a
   duplicate `fcfs_rep` arm (noise floor), or with `--uniform-max-tokens 1024` for all arms (removes the cap
   pathology; protocol change to be stated).
3. **cadence_n16 under code_v8** on Qwen suite s62 and Llama suite s61 (same session as v8) to close Table 3.

## Recommendation from the round-14 forensics (no engine change yet)

1. Wait for `pr65283_n16` on Qwen suite_mixed tight-KV (running, asus01). It decides the scope of the gap:
   if PR #65283 does NOT beat horizon there (fcfs completes >= 95%, no overload), the Llama result is an overload
   artifact; report it as such (completion rate + both censoring rules) and keep horizon unchanged.
2. If it DOES beat horizon outside overload, add the missing term with no tuned constant: hold a cold prefill v when
   the recompute it forces on live programs' evicted prefixes, times the programs queued behind it, exceeds v's
   expected wait for KV to free (from the decode residuals) -- `v8_core.kv_admit_wait`, already unit-tested but not
   wired into the engine. Engine work needed: an estimate of evictable cached tokens that belong to live programs
   (the engine knows each program's last context size; liveness needs the client's finished-program list, which the
   v8 client does not send yet). Test on Llama + Qwen suite tight-KV, plus offload suite_mixed and swe_loop as safety.
3. Either way, add one non-overload tight-KV point for Llama suite_mixed (e.g. rate 0.06, no offload) so the
   tight-KV row is not only an overload row.

## Round 15: Price 2 (HBM prefix residency) and its validation plan

Two-price program-aware scheduler: Price 1 = horizon (decode-interference hold, default); Price 2 = `v8_kv`
(admission of a cold request that would evict tool-waiting programs' warm prefixes; dormant with a CPU tier). Equation
and invariants: README "Round 15". Evidence motivating it: Qwen suite tight-KV, PR #65283 -72.6% vs v8 -66.5%, 98% of
the recompute gap is swe_loop prefixes (reuse 0.96 vs 0.77).

Minimal GPU validation (stage the local tree as `code_v8c`; never touch code_v8 / code_v8b):
1. asus01, Qwen suite_mixed s62 tight-KV: fcfs, v8, v8_kv, pr65283_n16 (same session). Accept if v8_kv beats v8 on
   mean with P99 no worse, swe_loop prefix reuse rises toward 0.96, computed tokens fall toward PR #65283's 8 M.
2. asus03 GPU 0/1, Llama suite_mixed s61 tight-KV: the overload point (rate 0.10) AND a non-overload point (rate
   0.06): fcfs, v8, v8_kv, pr65283_n16. Report ok/N and both censoring rules at 0.10.
3. asus04 GPU 1, zero-regression check with a CPU tier: Llama suite_mixed s61 r010 offload 50: fcfs, v8, v8_kv.
   Expect v8_kv = v8 within noise, `kv_holds = 0`, `kv_dormant_offload` > 0 in AIOLOS_GATE_STATS.
Nice-to-have: Qwen swe_loop s61 tight-KV (fcfs, v8, v8_kv) -- the class where the residency loss concentrates.

## Round 16: Price 2 fixed (ski rental); `code_v8c` ready to stage

Equation, invariants and calibrated test: README "Round 16". Summary: hold a cold request w iff its accrued Price-2
wait < s_per_tok * (tokens of the warm prefixes it would evict) * (1 + active programs); returning requests pin their
prefix and are never self-blocked; no queue-position exemption; dormant with a CPU tier. Paper claim: deterministic
2-competitive admission without tuned constants, deadlock-free (no hold with an empty batch) and starvation-free
(bounded buy). The round-15 validation plan (items 1-3) stands unchanged for `code_v8c`; add to the acceptance check
for item 1 the `AIOLOS_GATE_STATS` ratio kv_evicted_progs / kv_holds (should be well below 1: most holds end because
a program finishes, not because rent reached buy). New matrix entries: MoE tight-KV `mars_engine_only` -38.8%; Llama
dr_multiwave horizon -36.5%.

## Round 17: Headline Claims & Evidence Matrix (locked tables: `matrix.md`, `sessions.md`, `telemetry.md`)

% = paired mean program JCT vs fcfs of the same session, 95% bootstrap CI, ok/N = programs completed. "Same session"
rows come from `sessions.md`; "matrix" rows may mix sessions (v8r baselines). Pending slots in the last column.

| # | claim | evidence (trace / session: result) | figure | open slots |
|---|---|---|---|---|
| C1 | **Two-Price scheduler**: Price 1 (decode-interference hold) and Price 2 (HBM prefix residency) are distinct mechanisms | Price 1: Dense drlock s33 tight-KV v8 -53.4% [-64,-43] (99/100) vs PR -20.1% [-28,-12] (100/100), gap -33.3 pts, 99.7% from deep_research, computed 14.4 vs 14.0 M (equal); same with CPU tier (s33 offload -49.4 [-58,-40] vs -12.6 [-23,-1]). Price 2 need: MoE suite tight-KV PR -72.6% [-77,-68] vs v8 -66.5% [-74,-60] (n=111), swe_loop +6.2 of +7.3 pts, computed 8.0 vs 19.0 M | fig1, fig3, README R17 table | **`v8_kv` (Wave 6, code_v8c staged on asus01/03/04)** |
| C2 | **Load-phase transition**: the gain grows with load; ordering alone suffices only at low load | Dense suite s61 at 0.06 / 0.10 / 0.14: horizon -37.6 [-47,-27] / -51.9 [-61,-44] / -59.8 [-68,-51] (80/80 each); program order only -43.1 / -29.8 / -6.5; PR -28.0 / -15.7 / -32.5. MoE suite s62 at 0.15 / 0.30 / 0.45: horizon -34.7 [-43,-27] / -51.7 [-59,-45] / -55.4 [-62,-49] (119/120 each); request gate -30.8 / -33.1 / -40.2; PR -33.2 / -40.4 / pending. At 0.06 (Dense) `v8_ord` beats horizon; at 0.15 (MoE) horizon ~ PR (CIs overlap) | fig4 (a,b) | PR at MoE 0.45 (running); Dense 3rd seed s63 (running) |
| C3 | **Cross-architecture generality** (MoE TP2, Dense TP1) | horizon < fcfs with CI excluding 0 in 9/11 MoE traces and 18/20 Dense traces; exceptions are the homogeneous controls (MoE pipeline r012 +1.7 [-2,+6], MoE tree +3.1 [-6,+15], Dense pipeline s61/s62) | fig1, fig2 | |
| C4 | **Multi-seed robustness** (Dense) | DR offload s33/s44/s55: horizon -49.4 / -26.2 / -9.7 vs PR -12.6 / -8.3 / -8.4 and req -14.6 / -8.4 / -4.0 (same session, 100/100 all) -- horizon ahead on every seed; s55 margin small (CIs [-14,-6] vs [-12,-5]). DR tight s33/s44/s55: -53.4 / -43.3 / -12.1. suite s61/s62: -51.9 / -54.1. swe s61/s62: -42.8 (runaway-flagged, clean -37.5) / -22.6 [-32,-11] vs PR +21.7 / +9.3 | fig4 (e) | req on drlock s55 tight (running); suite s63 |
| C5 | **Baseline dominance** | Same session (13 v8h sessions with baselines): horizon beats PR #65283 10/12, request gate 11/13, program order 4/5, MARS 2/2. Losses: MoE suite tight-KV (PR, C1), Dense suite tight-KV (PR, req; fcfs 51/80 ok -- survivorship), Dense suite 0.06 (v8_ord), Dense pipeline s62 (req -3.6 vs +0.5, CIs overlap). Matrix: vs PR 24/28, req 23/29, v8 sprint2 14/18, MARS 8/8 (MARS worse than fcfs on 5 traces: +4 to +72%), Autellix 5/5 (Dense swe +230%) | fig1, fig5 (b) | `cadence_n16`; Autellix on more traces |
| C6 | **Zero harm on homogeneous workloads** | Dense pipeline s61 +7.9 [-3,+23] (capped 12/23, clean +5.8), s62 +0.5 [-5,+7] (25/25 better/worse, computed equal, 2.7% steps gated); MoE pipeline r012 +1.7 [-2,+6]; MoE tree +3.1 [-6,+15]; Dense tree -12.1 [-22,-1] | fig1, fig4 (e) | `v8_budget` (pause-budget fairness ablation) |
| C7 | **CPU-tier sensitivity** | Dense suite s61: tight -51.5 (survivors) vs 50 GiB -51.9; MoE suite s62: tight -66.5 vs 100 GiB -51.7; PR swings -80 -> -16 (Dense) and -73 -> -40 (MoE) | fig4 (c,d) | `OFFLOAD=20` (Dense, asus04 running: fcfs only), `OFFLOAD=100` Dense |

Wording rules for the paper: report C1's PR wins (tight-KV suites) in the main text, not a footnote; C5 counts use
same-session numbers; Dense suite tight-KV (fcfs 51/80) is always shown with ok/N; MARS is labelled "MARS engine
component" (`mars_engine_only`).

## Round 18: `v8_kv` verdict and the candidate Price 2 redesign (for review; code_v8c unchanged)

**Verdict on code_v8c `v8_kv` (first real-GPU arm, Dense tight-KV r0.06):** no retention effect (swe reusable hit
0.59 = 0.59; warm-after-short-gap 38% vs 39%); it acts as a size-based throttle at >= 80% KV (99.9% of its holds):
small calls faster (api -33%, DR -27% paired vs v8), swe +12% [-0.6, +24.9], overall -6.4% [-18.5, +4.2] n.s.,
censored tie. Do not extend Wave 6 conclusions beyond "no harm on mean, no retention gain"; do not stage a patch of
this design.

**Root cause (measured, README Round 18):** prefixes are lost between a returning request's arrival and its
admission (queue wait, p50 ~30 s), not during the tool call (p50 0.5 s). Price 2's model protects idle programs;
the at-risk object is a *waiting* request whose prefix is still resident. Its world model saw 33 evictions against
>= 1,378 cold swe turns.

**Candidate Price 2' (zero constants; to be reviewed before any edit):**
```
c_w      = resident prefix tokens of waiting request w (vLLM prefix lookup, `_cached_tokens`; > 0 = still in HBM)
risk_w   = s_per_tok * c_w           recompute that w pays if it is not admitted before its blocks are reused
order    : waiting requests with c_w > 0 are admitted ahead of requests that would allocate blocks they need
           (the head-of-line reservation PR #65283 gets from its priority, keyed on residency instead of size)
hold w'  : a cold w' (c_w' = 0) is held iff admitting it allocates blocks out of the LRU tail that holds a waiting
           resident prefix c_w ahead of it AND rent_w' < risk_w (ski rental with the at-risk recompute as buy;
           no (1 + n) multiplier: the victim is one known request that is about to be admitted)
release  : protection ends when w is admitted (its prefix is pinned) -- holds last ~one admission, not a tool call
dormant  : connector set (CPU tier) -- unchanged
```
Fixes carried over regardless of the redesign: the rent clock should stop only on admission (not on "not held this
step"), and `AIOLOS_GATE_STATS` needs per-class hold counters, the number of waiting requests with c_w > 0, and
the resident tokens lost while waiting (`cached at arrival - cached at admission`), so the next GPU run can test the
mechanism directly.

**Validation plan for a possible code_v8d (after review):** same session as PR #65283 on Dense suite s61 tight-KV
r0.10 and MoE suite s62 tight-KV: accept if warm-after-short-gap moves from 34% / 64% toward 82% / 99% and the
DR advantage of Price 1 (drlock tight-KV -53% vs PR -20%) is kept.

## Round 18: Headline Claims & Evidence Matrix (supersedes the Round 17 table; 61 sessions, 40 traces)

Same-session % from `sessions.md` unless marked "matrix". ok/N = 100% unless shown.

| # | claim | evidence | figure | status |
|---|---|---|---|---|
| C1 | Two mechanisms; Price 1 is the DR / fork-join win, residency is the swe win | Dense drlock tight-KV 3 seeds: v8 -53.4 / -43.3 / -12.1 vs PR -20.1 / - / -17.8, req -22.2 / - / -14.9 (s55 is a v8 loss, CIs overlap). Residency: Dense tight r0.10 PR -80.0 vs v8 -51.5 (fcfs 51/80), MoE tight PR -72.6 vs -66.5; swe warm after a < 1 s tool gap 82% / 99% (PR) vs 34% / 64% (v8) | fig1, fig3, fig4(c,d) | **`v8_kv` (code_v8c) does not deliver the residency half** (Round 18 verdict); candidate Price 2' under review |
| C2 | Load-phase transition | Dense 0.06 / 0.10 / 0.14: v8 -37.6 / -51.9 / -59.8, v8_ord -43.1 / -29.8 / -6.5, PR -28.0 / -15.7 / -32.5. MoE 0.15 / 0.30 / 0.45: v8 -34.7 / -51.7 / -55.5 [-63,-49], PR -33.2 / -40.4 / -42.5 [-52,-35], req -30.8 / -33.1 / -40.3 | fig4(a,b) | closed |
| C3 | Cross-architecture | horizon CI < 0 on 12/14 MoE and 24/26 Dense traces; the exceptions are homogeneous controls (pipeline, MoE tree) | fig1, fig2 | closed |
| C4 | Multi-seed robustness | MoE suite s61/s62/s63: v8 -45.3 / -51.7 / -45.0 vs req -29.4 / (-33.1 matrix) / -34.1, PR -25.2 / (-40.4 matrix) / -27.8. Dense suite s61/s62/s63: v8 -51.9 / -54.1 / -44.3 vs req (-25.4 matrix) / -51.0 / **-53.1**, PR (-15.7 matrix) / -44.4 / -18.2. Dense tree s61/s62/s63: v8 -12.1 / -18.9 / -12.5 vs PR (-6.6) / -12.7 / +9.7, req (-6.4) / -11.6 / -0.3. Dense DR offload s33/s44/s55: v8 -49.4 / -26.2 / -9.7 vs PR -12.6 / -8.3 / -8.4 | fig4(e) | closed; Dense suite vs request gate is seed-dependent (s63: v8 +18.6% [+9.1,+30.9] vs req; runaway-balanced, clean -52.6 vs -61.2) |
| C5 | Baseline dominance (same session) | vs PR #65283 17/21 (losses: three tight-KV / 20 GiB residency sessions + Dense drlock s55 tight), vs request gate 16/20 (losses: Dense suite s63, drlock s55 tight, suite s61 tight, pipeline s62 within noise), vs program order 5/6 (Dense 0.06), vs **PR #54627 cadence 1/1: v8 -56.2 [-65,-48] vs -5.9 [-10,-2]** (Dense suite s61, 80/80), vs MARS 2/2 (matrix 8/8), Autellix (matrix) 5/5 | fig1, fig5(b) | closed |
| C6 | Zero harm on homogeneous work | duplicate-fcfs control on Dense pipeline s61: fcfs_rep -4.8 [-10.3,+0.3] = noise floor; v8 -3.0 [-8,+2], sprint2 -9.1 [-15,-3]; pipeline s62 +0.5 [-5,+7]; MoE pipeline +1.7 [-2,+6], MoE tree +3.1 [-6,+15] | fig1 | closed |
| C7 | CPU-tier phase boundary | Dense suite s61 tier 0 / 20 / 50 / 100 GiB: v8 -51.5 (51/80 fcfs) / -49.0 (fcfs 62/80, v8 69/80) / -51.9 / -51.0; PR -80.0 / -69.7 / -15.7 / -13.5. swe warm-after-short-gap fcfs / v8 / PR: 25/34/82, 45/66/92, 97/100/-, 98/100/99%: once the tier holds the swe working set (>= 50 GiB) residency is free and Price 1 decides (+37.5 pts at 100 GiB) | fig4(c) | closed |
| C8 | Pause-budget ablation (fairness knob) | Dense suite s61: v8_budget -27.1 [-34,-20] vs v8 -56.2 in the same session; P99 -10 vs -12. Charging accumulated pause halves the gain; keep horizon default, report budget as the fairness trade-off | fig5(a) | `v8_budget` on tree (asus03, running) |

Still open: `pr65283_n16` on v8c r006 and MoE drlock s33 (running); v8c r010 / s62 r006 (Wave 6, running); Price 2'
decision.

## Round 19: Price 2' (`v8_kv2`) and the Go/No-Go for code_v8d

**Root cause (measured):** returning swe prefixes die in the admission wait (31-73% of returns in fcfs / v8_ord / v8,
1-18% under PR #65283), not in the tool gap (0-11%); 97-98% of the evicting allocations are prefill chunks of
RUNNING cold requests, which vLLM schedules before WAITING. Candidate Price 2' from round 18 (hold cold *waiting*
requests) would not have worked -- the block model reproduces that (waiting-only holds: no gain) -- so the
implemented rule also pauses in-flight cold prefills while a resident waiter is exposed.

**Recommendation: conditional GO for a 2-trace mechanism showdown, not yet a paper claim.**
- Stage the local tree as `code_v8d` (code_v8c untouched). Arms, same session: `fcfs`, `v8_diag` (= v8 + counters),
  `v8_kv2`, `pr65283_n16`. Traces: MoE tight-KV `suite_mixed_s62_nooff` and Dense tight-KV `suite_mixed_s61_nooff`
  r0.10.
- Mechanism pass: `cached_lost_while_waiting / kv_diag_cached_at_arrival` in v8_kv2 at most half of v8_diag's, and
  swe warm-after-short-gap rising from 64% / 34% toward PR's 99% / 82%.
- Outcome pass: mean JCT better than v8_diag with the deep_research class within v8's CI (Price 1 kept), preemptions
  not above ~3x v8 and P99 not worse.
- If the mechanism passes but JCT does not, or DR regresses: stop the Price-2 line and write the two-regime result
  (C1 / C7): Price 1 wins where HBM holds the working set (offload >= 50 GiB, DR fork-join, every load point);
  residency-first wins on tight-KV swe-heavy mixes; the boundary is measurable from `kv_wait_resident` and the KV
  band at return. That is a clean, honest systems result either way.
- CPU tier: v8_kv2 stays dormant with a connector (vLLM 0.30's lookup is asynchronous and stateful). The OFFLOAD=20
  GiB point (PR -69.7 vs v8 -49.0) is reported as the case where the CPU tier itself overflows (swe warm 66% v8 vs
  92% PR); >= 50 GiB retention is 97-100% for every policy.

## Round 20: Final scorecard (74 sessions, 44 matrix traces; same-session numbers from `sessions.md`)

**Scope note that must appear in the paper.** vLLM 0.30 admits structured-output calls from `skipped_waiting`, ahead
of `waiting`, and the engine hook orders / holds only `waiting` (plus RUNNING prefills). Every FCFS-policy arm
(fcfs, v8, v8_ord, req gate, v8_kv, v8_kv2, MARS, Autellix) therefore serves structured calls (85% of calls) FCFS
first; PR #65283 and cadence run under `--scheduling-policy priority`, where vLLM orders both queues by priority.
Comparisons among FCFS-policy arms are like-for-like; versus PR #65283 the structured queue is a confound that
favours PR on structured classes (api, swe).

| # | claim | final evidence | status |
|---|---|---|---|
| C1 | Price 1 (horizon P/D gate) is the deep_research / fork-join win | Dense DR tight-KV s33/s44/s55: -53.4 / -43.3 / -12.1 (v8c s33: -54.5 vs PR -19.5); MoE DR tight s33 -53.1 vs PR -23.2, req -26.5; deep_research beats PR in every Dense tight-KV session (-23 to -84%) | **holds** |
| C1' | Residency (Price 2) as a scheduler mechanism | v8_kv: no retention gain (null on 4 sessions); v8_kv2: mechanism gate failed (swe warm 34 vs 40%; cached-lost 32.1 vs 31.7%, counters blind to structured calls), JCT -7.5% [-24.6, +9.1] n.s. | **closed: not a paper mechanism** |
| C2 | Load-phase transition | Dense 0.06/0.10/0.14: -37.6/-51.9/-59.8; MoE 0.15/0.30/0.45: -34.7/-51.7/-55.5 (PR -33.2/-40.4/-42.5) | holds |
| C3 | Cross-architecture | horizon CI < 0 on 14/16 MoE and 26/28 Dense traces; the 4 exceptions are homogeneous controls | holds |
| C4 | Multi-seed | MoE DR s33/s44/s55 -41.8/-35.8/-13.4 (all #1); MoE suite s61/s62/s63 -45.3/-51.7/-45.0; Dense suite s61/s62/s63 -51.9/-54.1/-44.3 (s63 loses to req gate, +18.6% [+9.1, +30.9]); Dense tree -12.1/-18.9/-12.5 | holds, with the s63 exception |
| C5 | Baseline dominance, same session (33 sessions) | PR #65283 23/31 (all 8 losses: Dense tight-KV / 20 GiB suite & swe sessions, Dense DR s55 tight); request gate 18/22; **PR #54627 cadence 2/2** (Dense -56.2 vs -5.9; MoE -51.0 vs -3.2); program order 5/6; MARS 2/2 (matrix 8/8); Autellix (matrix) 5/5 | holds outside tight-KV swe-heavy mixes |
| C6 | Zero harm on homogeneous work | pipeline s61/s62 within noise (fcfs_rep -4.8% [-10.3, +0.3]); swe_loop control: v8 -3.2% is one runaway program (13 capped calls); without it -10.3% [-18.0, -2.7] vs fcfs_rep +9.6%; MoE / Dense tree budget-session v8 +3.1 / -10.1 | holds |
| C7 | Two-regime CPU-tier / HBM characterization | Dense suite 0/20/50/100 GiB: retention 97-100% for all policies at >= 50 GiB, where v8 wins by 36-38 pts; at 0-20 GiB the structured-queue + residency regime, v8 vs PR censored mean 2-2-1 over five sessions with a stable class split (v8 DR, PR api/swe) | holds, measured |
| C8 | Pause budget = Pareto fairness knob | MoE suite s62: mean -34.5 vs -51.0, P95 -17.0 vs -9.2, **P99 -13.5 vs -3.4**; MoE DR s44: -24.0 vs -33.3, **P99 -26.3 vs -13.7**; MoE tree P99 +2.7 vs +12.3; Dense tree P99 +1.1 vs +5.6; Dense suite P99 -9.8 vs -12.1 (no tail gain) | holds on MoE 3/3, Dense 1/2 |

### Algorithm freeze recommendation
Freeze the system as **v8 horizon (zero-prior online residuals, Price 1)** with **v8_budget** as the optional
tail / fairness knob, and use **AIOLOS_KV_DIAG** plus `analysis/residency_forensics.py` as the measurement tool for
the two-regime characterization (C7). Close the Price-2 line: two real-GPU designs (v8_kv, v8_kv2) failed their
mechanism gates, and the structured-queue finding explains why neither could reach swe turns.
Before submission, one change is worth more than any Price-2 variant: make the hook govern `skipped_waiting` as well
(or run v8 under the priority policy), so v8 and PR #65283 are compared on the same queues. If that is out of scope,
disclose it as above; the FCFS-policy comparisons and every DR / offload result are unaffected.
