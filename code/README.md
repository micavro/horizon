# Branching workloads, local search simulation and in-engine prefill gate (2026-12-10)

| Path | What it is |
|---|---|
| `cluster/pool_ctl.py` | Four-GPU pool control over `lab-ssh` (start engines, optional vLLM native CPU KV tier, helpers, driver launch, status, stop). Port of `scheduling_matrix_20261117/lab_control.py`. |
| `cluster/fetch_modelscope_model.py` | Parallel, resumable, SHA-256-verified model download from ModelScope (HF serves ~1 MB/s to the lab). |
| `plans/online-C-b9.json` | b9 trials (Program-FIFO, Deepest-first, depth-only, FI 6x) on pool C = asus03 (controller) + asus02. |
| `plans/online-D-tier-{lru,arc}.json` | CPU KV tier baseline (vLLM 0.30 `OffloadingConnector`) on pool D = asus04 + asus01. 75 GiB/GPU: `/dev/shm` is 189 GB per node. |
| `analysis/trial_forensics.py` | Per-trial forensics on the GPU host: recompute, prompt tokens by source (GPU hit / CPU-tier load / computed), offload bytes and time. |
| `prefill_phase/iteration_sim.py`, `phase_diagram.py` | Iteration-level replica model (vLLM V1 chunked prefill) and the original phase diagram (`phase_diagram_results.json`). |
| `prefill_phase/dag_iteration_sim.py`, `robustness*.py` | DAG programs, non-oracle estimates, guards (`True` cumulative, float pause budget, `'sprint'`, `'sprint2'`), critical-path priority. Logs: `robustness*.log`. |
| `engine_hook/prio_gate.py` | `PrioGateScheduler`: vLLM 0.30 V1 scheduler subclass (`--scheduler-cls prio_gate.PrioGateScheduler`); metadata via `vllm_xargs` (`aiolos_rank`, `aiolos_pred_out`, `aiolos_new_tokens`, optional `aiolos_prog_id`). `AIOLOS_GATE_RULE=sprint2` (default) or `horizon` (unit counting: requests without a program id, distinct programs with one). |
| `workloads/online_predictor.py` | `OnlinePredictor` (program-aware, zero-prior: depth / cumulative tokens / last output, learned remaining work) and `RequestPredictor` (program-blind: `(structured, new_tokens)` only). |
| `cluster/ab_gate.sh` | Fresh-engine A/B arms `fcfs`, `prio`, `gate`, `gate_online`, `prio_gate`, `req_gate`, `req_gate_h`, `prog_gate`, `prog_gate_s2`; env `OFFLOAD=<GiB>` adds the native CPU KV tier to every arm, `CLIENT_EXTRA` is appended to the client. |
| `cluster/engine_up.sh`, `cluster/pilot_load.sh` | Pilot engine (FCFS, optional `OFFLOAD`) and open-loop pilot (`WL=mixed|dr_mixed`, `PILOT_EXTRA`) sampling GPU busy + running/waiting. |
| `analysis/stage_report.py` | Per-arm JCT, heavy-prefill calls split early / final, prompt tokens by source (GPU compute / GPU hit / CPU tier), offload bytes, gate counters. |
| `engine_hook/prog_cpu_policy.py` | Zero-fork CPU-tier eviction policy (`cache_policy_module_path`): finished programs' and superseded (program, branch) context first, then LRU; inputs via `kv_transfer_params`. |
| `cluster/ab_gate_v3.sh` | ab_gate.sh + ablation arms (`pr_m1`, `pr_m2`, `prog_budget`, `req_budget`, `prog_progress`) and CPU-policy arms (`fcfs_arc`, `fcfs_pcpu`, `fcfs_pcpu_dead`, `prog_gate_pcpu`; `CPU_HINTS=1`). |
| `analysis/paired_seeds.py`, `analysis/work_adjusted.py` | Program-paired bootstrap across seeds; run-level OLS (seed FE + log offered work + arm) for workloads whose agent trajectories drift between runs. |
| `workloads/run_workload.py --lock-trajectory` | Seed-locked agent trajectories: DAG shape (rounds, steps), retrieved documents and tool latencies fixed by the seed; the LLM still generates every call live. `--lock-rounds 1,3 --lock-tc-steps 5,6` keep the unlocked offered load. |
| `cluster/ab_gate_v4.sh` | v3 + `prog_gate_ord`, `req_gate_ord`, `prog_full`, `fcfs_rep` arms. |
| `engine_hook/baselines.py` | Zero-fork AsyncScheduler baselines: `CadenceScheduler` (vllm_cadence, upstream PR #54627 lineage) and `AutellixScheduler` (Autellix Alg. 1: PLAS / ATLAS). |
| `engine_hook/mars.py`, `workloads/mars_admission.py` | MARS: vLLM 0.30's own `schedule()` source with MARS's 5 edits applied as exact-match patches at import; client-side root admission (`--mars-admission`). |
| `cluster/ab_gate_v5.sh`, `analysis/tune_pick.py` | Arms `cadence_n<N>`, `chunkcap_<C>`, `autellix`, `mars`, `prog_ord_only`, `prog_gate_ord_cap<C>`; tuning pick by mean JCT. |
| `analysis/full_report.py` | Mean / P50 / P95 / P99 JCT, per-workload, TTFT / TPOT (Prometheus histograms), cache-hit tokens, makespan, paired bootstrap CI. |
| `analysis/index_sim.py` | Offline single-replica replay of recorded DAGs with KV capacity: which program index should order the queue; hold rules. |
| `cluster/async_bench.sh` | Scheduler-class parity gate (decode throughput vs stock FCFS); run it for every new scheduler. |
| `workloads/sandbox.py` | Local deterministic tools: `CodeSandbox` (real grep / read / ls / py_compile over a frozen corpus, bimodal latency = max(real, seeded draw)), `ApiSandbox` (stateful retail/airline API, ms latency). |
| `workloads/suite_agents.py` | 6-class suite agents: `swe_loop` (class 1), `pipeline` (class 3), `longctx` (class 4), `api_agent` (class 6); class 2 = `agents.deep_research` (+ `--dr-waves`), class 5 = locked `agents.tree_search`. |
| `cluster/build_code_corpus.sh` | Frozen Python 3.10 stdlib snapshot for swe_loop (`data/code_corpus`, 23 packages / 369 files + SHA256 manifest). |
| `cluster/ab_gate_v7.sh`, `cluster/calibrate.py` | `MODEL=qwen` (TP2, 40,960) or `MODEL=llama8b` (TP1 on `GPU`, 131,072); arm `mars_w<W>`; probe JSON -> calibration env. |
| `cluster/calibrate_model.sh` | One-shot calibration on an idle stock engine (foreign-GPU guard): `MODEL=llama8b GPU=0` -> `qwen_probe.py` -> `calibrate.py` -> `ab/calibration_llama8b.env`. |
| `engine_hook/baselines.py` `Pr65283Scheduler` | vLLM PR #65283 (`--priority-prefill-budget-cap`) as a zero-fork AsyncScheduler baseline (env `PR65283_CAP_TOKENS`, default 16); Autellix knobs `AUTELLIX_Q0_S`, `AUTELLIX_DISPLACE` (round-8 fairness checks). |
| `cluster/ab_gate_v8.sh` | v8 arms (`v8`, `v8_ord`) + round-8 baselines (`req_gate_ord_resid`, `pr65283_n<N>`, `autellix_nopreempt`, `autellix_q<Q0>`, `mars_engine_only`); `CODE` root (default `code_v8`), `PORT` per GPU. |
| `cluster/pull_model_http.sh` | Copy a model between nodes over the 100G LAN from a temporary `http.server` share and `sha256sum -c` it. Exactly one writer per destination directory. |
| `analysis/cpu_tier_phase.py` | Offline KV-reuse phase diagram (LRU / finished-first / superseded / remaining-work order / Belady) from recorded runs. |
| `placement/placement_headroom.py` | Offline Layer-3 check: recorded Qwen DAGs replayed on R replicas (iteration model), placement rr / least_req / least_work / prog_count / I62 (oracle and noisy). |
| `search/` | `build_corpus.py` (Wikipedia 20231101.en shard 0 + HotpotQA distractor context paragraphs), `bm25.py` (pure-Python BM25), `latency.py` + `latency_cdfs.json` (tool-latency CDFs from FreeInference / Copilot / TraceLab source timing), `retrieval_server.py` (FastAPI `/search`, `/fetch`, deterministic latency injection). |
| `workloads/` | `dag_record.py` (recorded-DAG JSONL schema + validator), `clients.py` (vLLM chat + retrieval clients), `agents.py` (deep_research fork-join, tree_search verify/OR-collapse, tool_caller, ingest), `run_workload.py` (Poisson or closed-loop recorder). |
| `builder/controlled_dag_builder.py` | Sweepable fork-join / OR-tree / tool-caller generator in the same schema; `--calibrate recorded.jsonl` replaces defaults with recorded samples. |
| `router/` (`replica_router.py`, `policies.py`, `cost_model.py`, `state.py`, `prefix_index.py`) | Multi-replica router (design: `plans/multi-replica-horizon-design-20261224.md`): aiohttp proxy in front of R vLLM replicas; policies `rr`, `jsq`, `sticky`, `cache_aware` (sglang-router 0.3.2 defaults), `autellix_mr`, `thunder_mr`, `horizon_mr` (argmin marginal completion time, `--engine-discipline srpt|fcfs`). `python router/replica_router.py --backends http://127.0.0.1:8000,... --policy horizon_mr --engine-discipline srpt --port 8100`. `/metrics` returns 404 on purpose (scrape replicas). |
| `cluster/ab_multi_a800.sh` | Pool-scoped multi-replica A/B runner (inspur A800): `MODEL=llama8b R=4 GPUS=0,1,2,3 BASE_PORT=8000 ROUTER_PORT=8100 SEARCH_PORT=8300 OFFLOAD=50 cluster/ab_multi_a800.sh <tag> suite_mixed 200 0.48 61 0.2 horizon_mr+v8 cache_aware+fcfs ...`; arms are `<router>+<engine>`; `HORIZON_EXTRA_ENV`, `ENGINE_EXTRA_ARGS`, `ROUTER_EXTRA` pass through. Needs `MODEL=llama8b cluster/calibrate_a800.sh` first. |
| `analysis/mr_report.py` | `merge` per-replica `.prom` into `metrics-<arm>-<phase>.prom` (existing reports read it unchanged); `report <session> <arm> [--baseline <arm>]`: per-replica load share, cluster hit ratio, computed tokens, router audit (migrations, spills, ping-pong, hit MAE). |
| `workloads/run_workload.py --router-headers` | Sends `X-Aiolos-Program` / `X-Aiolos-Branch` for the router (off by default: single-replica requests unchanged). |

Tests: `python -m unittest discover -s tests/branching_workloads_20261210 -v` (44 tests; stdlib only, fakes for LLM/search; also pass on asus01/02/04 with vLLM 0.30 installed).

## On asus04 (`~/branching`)

```bash
# corpus + index (done 2026-12-10: 219,938 docs, 884k terms, 68 s; 7,405 questions)
PYTHONPATH=~/branching/pylib ~/triage/.venv/bin/python code/search/build_corpus.py --wiki data/wiki-en-00000.parquet \
  --hotpot data/hotpot-distractor-validation.parquet --out-corpus data/corpus.jsonl --out-questions data/questions.jsonl
~/triage/.venv/bin/python code/search/bm25.py data/corpus.jsonl data/bm25.pkl
# retrieval server (port 8300)
~/triage/.venv/bin/python code/search/retrieval_server.py --corpus data/corpus.jsonl --index data/bm25.pkl \
  --latency code/search/latency_cdfs.json --port 8300 --seed 1
# Qwen3-30B-A3B TP2 on the NVLink pair (after pool D frees asus04)
~/triage/.venv/bin/vllm serve ~/models/qwen3-30b-a3b --served-model-name qwen3-30b-a3b --tensor-parallel-size 2 \
  --enable-prefix-caching --enable-prompt-tokens-details --max-model-len 65536 --port 8000
# record
~/triage/.venv/bin/python code/workloads/run_workload.py --workload deep_research --base-url http://127.0.0.1:8000 \
  --model qwen3-30b-a3b --search-url http://127.0.0.1:8300 --questions data/questions.jsonl \
  --latency code/search/latency_cdfs.json --n-programs 200 --concurrency 16 --out data/deep_research_v1.jsonl
```

pyarrow lives in `~/branching/pylib` (pip `--target`); the vLLM venv is unchanged.

## First real-GPU A/B of the prefill gate (2026-12-10, asus04, Qwen3-30B-A3B TP2)

`cluster/ab_gate.sh mixed_r1.0_s0.3 mixed 300 1.0 11 0.3 fcfs prio gate prio_gate` (open-loop Poisson 1.0 programs/s,
30% ingest, seed 11, fresh engine per arm). Calibration (`qwen_probe.py`, idle engine): prefill 13.3-14.0k tok/s at
2-8k tokens, 11.5k at 16k, 8.0k at 32k; decode step 7.9 / 16.4 / 22.7 ms at batch 1 / 8 / 16 ->
`AIOLOS_PREFILL_S_PER_TOK=1/12000`, step model 7.9 ms + 0.93 ms x batch. Raw results:
`outputs/branching-workloads-20261210/ab_mixed_r1.0_s0.3/`. 295 programs succeeded in all four arms:

| arm | mean JCT | tool_caller mean / p95 | ingest mean | GPU-side time | ITL | TTFT |
|---|---|---|---|---|---|---|
| fcfs | 112.7 s | 86.3 / 238.9 s | 197.6 s | 50.0 s | 179.5 ms | 2.12 s |
| prio (`--scheduling-policy priority`) | -3.5% | -2.8% / -2.0% | -4.5% | -7.0% | 174.3 ms | 2.00 s |
| **gate** (`PrioGateScheduler`, sprint2) | **-12.7%** | **-13.9% / -26.9%** | **-11.0%** | **-24.1%** | 140.3 ms | 1.59 s |
| prio + gate | -6.7% | -7.3% / -12.9% | -6.0% | -14.2% | 153.1 ms | 2.01 s |

Gate fired on 35% of engine steps (5,407 / 15,247), 74 distinct requests paused, 462 s of total pause.
Single run per arm (no repeats yet). An earlier gate arm was aborted because the step time was measured from
schedule() gaps (0.6 ms; vLLM 0.30 schedules ahead), see `engine_hook/prio_gate.py`.

## Program-blind vs program-aware gate, with and without CPU KV offload (2026-12-10)

Arms (`cluster/ab_gate.sh`, fresh engine each, identical arrivals / questions / tool latencies per seed, Qwen3-30B-A3B
TP2, `--uniform-max-tokens 4096`, mixed = 70% tool_caller / 30% ingest at 1.0 programs/s, 300 programs):
`req_gate` = program-blind `RequestPredictor` ranks + sprint2 (no program id, no depth / cum_new / last_out);
`prog_gate` = `OnlinePredictor` program remaining-work ranks + `aiolos_prog_id` + horizon rule with distinct-program
counting; `req_gate_h` = request ranks + horizon rule with raw request counts (ablation). `OFFLOAD=100` adds vLLM's
native CPU KV tier (`--kv-offloading-size 100 --kv-offloading-backend native`, LRU) to every arm.

**sprint2 makes unit counting vacuous.** Every member of H_s has Td < Tp, so |H_s|*Tp > max Td holds as soon as H_s is
non-empty; counting distinct programs only changes decisions under the horizon rule (`AIOLOS_GATE_RULE=horizon`:
pause iff units(Td <= Td_k) * Tp > Td_k for some k).

**Hint bug (found 2026-12-10, affects every gate arm before `*_fix`).** The client's `aiolos_new_tokens` hint was
words(prompt) - words(prefix_of prompt). Ingest drops documents from its context after each step, so steps >= 2 got
hint 0; the engine uses min(engine estimate, hint), so the gate never saw (and never paused) those 10-20k-token
prefills. Fixed: words after the longest common message prefix (`run_workload._new_tokens_prefix`); the old hint is
kept as `--hint-mode legacy` (arms `req_gate_lh`, `prog_gate_lh`) as an explicit ablation.

Noise floor: identical-config fcfs repeat on asus04 (no offload, seed 22) differed by +1.8% mean JCT, +3.3% p95.
Nodes differ (fcfs seed 22 with offload: asus04 145.9 s, asus02 136.9 s): compare arms only within a node.

### Fixed hint, offload on (`mixed_u4096_s{22,33,44,55}_off_fix`; s22, s55 on asus02, s33, s44 on asus04)

| seed | fcfs mean JCT | req_gate | prog_gate | prog vs req | req p95 | prog p95 |
|---|---|---|---|---|---|---|
| 22 | 136.9 s | -6.3% | -13.2% | -7.3% | +12.5% | +3.6% |
| 33 | 147.6 s | -5.2% | -9.4% | -4.4% | +1.2% | +4.0% |
| 44 | 113.1 s | -5.8% | -12.9% | -7.5% | +10.8% | +4.5% |
| 55 | 131.8 s | -5.0% | -8.1% | -3.2% | +10.3% | +4.7% |

Pooled paired bootstrap over programs (`analysis/paired_seeds.py`; does not include run-to-run engine noise, see the
repeat above): prog vs req **-5.5% [-6.7, -4.3]**, 4/4 seeds (every per-seed delta exceeds the 1.8% repeat noise);
prog vs fcfs -10.8% [-12.4, -9.2]; req vs fcfs -5.6% [-7.2, -4.0]. Ingest: req **+6.1% [+3.5, +8.8]** (request-level
SJF pauses later ingest steps because each is a 13k-token "big job"), prog -1.3% [-3.9, +1.1]. Tool callers: req
-18.5%, prog -21.3%. Neither gate improves p95.

### What CPU offload changes (seed 22, legacy hint, asus04 except where noted)

| | fcfs | req_gate | prog_gate | computed prompt tokens fcfs / req / prog |
|---|---|---|---|---|
| no offload (`mixed_u4096_s22_nooff`) | 153.7 s | -20.1% | -23.1% | 4.62 / 3.94 / 3.84 M |
| offload 100 GiB (`mixed_u4096_s22_off`) | 145.9 s | -16.4% | -19.4% | 3.74 / 3.74 / 3.74 M |
| offload, 12-18k-word ingest (asus02, `mixed_large_u4096_s22_off`) | 278.5 s | -15.1% | -17.5% | 8.31 / 8.28 / 8.28 M |

The CPU tier alone recovers ~0.9 M prompt tokens (fcfs -3.4% JCT); with offload the gate saves no compute at all
(identical computed tokens: fcfs gets the reuse from the CPU tier, the gate from GPU residency), yet keeps a -16%
gain, so most of the gate's effect is decode-interference ordering, not recomputation. Best absolute JCT is the same
with and without the tier (prog_gate 117.6 s vs 118.3 s): the tier and the gate do not compound. Program-aware over
request-level: -3.6% (offload) and -3.7% (no offload) with the legacy hint, single seed each.

### CPU-tier cache-policy plugin interface (vLLM 0.30, read-only check on asus04)

`vllm/v1/kv_offload/cpu/policies/base.py` `CachePolicy`: `get(key)`, `insert(key, chunk)`, `remove(key)`,
`touch(keys, req_context)`, `evict(n, protected)`, `clear()`, `mark_evictable/mark_non_evictable(key)`; keys are
opaque `OffloadKey = bytes` (block hash + group index). Loaded out-of-tree via
`kv_connector_extra_config.cache_policy_module_path` (`CachePolicyFactory.get_cache_policy_cls`).
* Only `touch` receives request context: `ReqContext(req_id, kv_transfer_params, load_tier_filter)`.
  `kv_transfer_params` is a client-settable per-request dict (OpenAI body field, passed via `extra_args`), so a client
  can put `aiolos_prog_id` / rank there. The connector calls `touch` at lookup (all prefix keys) and after every
  `prepare_store` (incl. the just-inserted keys), so a policy can keep its own key -> program / rank map.
* `evict` gets no context (only `n` and the protected set): ranking must come from that self-maintained map.
* No program-end signal. Request end reaches `OffloadingManager.on_request_finished(req_context)` but the CPU manager
  does not forward it to the policy; program end exists nowhere in the engine. Release on program end needs a client
  hint (e.g. a flag on the program's last call) or a custom `OffloadingSpec` / manager (`spec_module_path`).

### Layer-3 placement headroom (I62), offline (`placement/placement_headroom.py`)

Recorded Qwen DAGs (live_mixed_150 + live_deep_research_60) replayed open-loop on R replicas with the probe-calibrated
iteration model; programs bound to a replica at arrival; steady state (arrivals over 2400 s, utilization measured over
[T/4, T], JCT for arrivals in [T/4, 3T/4]); 3 seeds. Results in
`outputs/branching-workloads-20261210/placement/headroom_r{4,8}.json`.

| R | mix | GPU busy | best request-level (least_req / least_work) | I62 oracle | I62 sigma 0.5 | I62 sigma 1.0 | round robin |
|---|---|---|---|---|---|---|---|
| 4 | mixed | 0.75-0.99 | baseline | +0.1 to +0.4% | -0.2 to -0.7% | -0.9 to -3.0% | 0 to -0.5% |
| 4 | dr_mixed | 0.62-0.98 | baseline | -0.4 to 0.0% | -0.9 to -5.0% | -2.8 to -16.9% | -0.5 to -8.2% |
| 8 | dr_mixed | 0.62-0.99 | baseline | -0.1 to +0.1% | -1.4 to -5.9% | -4.5 to -19.5% | -0.3 to -9.3% |

(positive = I62 faster.) Headroom is < 0.5% even with oracle remaining work; with realistic error it loses. Caveat: the
replay model has no KV-capacity limit or eviction, so placement-for-residency effects are not modelled.

## Round 3 (2026-12-10 evening): fork-join deep research, program pause budget, CPU-tier lifecycle policy

### dr_mixed (20% deep_research 8-way fork-join + 80% tool_caller, 0.1 programs/s, 150 programs, offload 100 GiB)

`--dr-obs-words 10700,16000` (~16-24k tokens per fetch: Wikipedia runs ~1.5 tokens/word; Qwen3-30B-A3B's window is
40,960) `--dr-width 8 --ingest-search-k 24`, evidence re-read (same size) before the final synthesis. Pilot at 0.10/s:
GPU busy 89% (nvidia-smi), but each deep_research program prefills 250-650k uncached tokens and fcfs DR JCT is ~1500 s,
so this is close to saturation. Context overflow: the client clamps max_tokens on vLLM's context-length 400
(`clients.clamp_max_tokens`; 'at least N' bounds -> halve); 2-6 DR programs per arm still fail (a single document so
token-dense that the prompt alone exceeds 40,960) and are excluded from comparisons (programs succeeding in all arms).

Seed 33 (asus01), 142 common programs:

| arm | all | p95 | deep_research | DR p95 | tool_caller | DR heavy early / final call latency | paused request-steps |
|---|---|---|---|---|---|---|---|
| fcfs | 437.7 s | 1951 s | 1527 s | 2042 s | 107.8 s | 267 / 153 s | - |
| req_gate | -7.0% | -14.3% | -3.1% | +21.1% | -23.6% | +13% / +28% | 1.78 M |
| prog_gate | -15.9% | -15.4% | -14.1% | -14.7% | -24.0% | -3% / -15% | 0.93 M |

(The live 119-program snapshot, -21.2% / DR -30.8% vs req, overstated the final effect: the DR programs still running
were the slowest ones.) prog vs req: -9.6% all, -11.3% DR.

### Pause accounting bug and the program pause budget

The engine's `paused_s_total` counter credited the decode-step model (8.8-22.8 ms) per schedule() call, not
wall-clock time; on a live dr_mixed engine wall-clock pause was 1149 s vs 168 s counted (6.8x undercount): every
earlier paused_s_total figure understates real pausing. `prio_gate.py` now also reports `paused_wall_s_total` and
`unit_paused_wall_s_total` (once per program per interval: 8 paused sibling branches delay their program once).

Why the legacy hint won (the `*_lh` ablation). It made the gate blind to every prefill whose agent had compacted its
context, i.e. to steps >= 2 of ingest: the gate then paused each ingest program at most once (its first heavy
prefill). That is program knowledge leaking through the client (`prefix_of` identifies "continuation of an
already-started program"); a single-request engine cannot make that distinction. Mechanism: the exchange rule
charges a pause Td_k (a 1-3 s decode tail), but the gate re-decides every step and new short decoders keep refilling
H_s, so pauses chain far beyond Td_k; pausing every step of a multi-step program multiplies the underestimate.

Program pause budget (`AIOLOS_PAUSE_BUDGET=1`): pause v iff units(Td <= Td_k) * Tp > Td_k + paused(unit(v)), with
paused(.) the wall-clock time the unit has already been held. With `aiolos_prog_id` the unit is the program (all its
steps and branches share one account, as they share one JCT); without it the unit is the request, which restarts at
every new call (`req_budget` control). No depth or progress threshold, identical on mixed and deep_research.

### Layer 2: CPU-tier eviction driven by the same program state (`engine_hook/prog_cpu_policy.py`)

Offline phase diagram first (`analysis/cpu_tier_phase.py`, object-level replay of the recorded prog_gate runs;
`outputs/branching-workloads-20261210/placement/cpu_tier_phase.json`). Reuse working set W (live reusable prefixes
between a call and its children) is only ~24k tokens (mixed) / ~29k tokens (dr_mixed), while 1.6-1.9 TB per dr_mixed
run streams through the tier: most stored KV is context read once (documents, dropped scratch). Capacity = GPU KV
left after in-flight requests (mixed ~117k tokens; dr_mixed ~0, the GPU is full of running requests) + tier.

| regime | W / capacity | LRU | finished-first | finished + superseded | remaining-work order | Belady |
|---|---|---|---|---|---|---|
| tier 100 GiB (all GPU runs so far) | 0.02-0.03 | 0.99 | 0.99-1.00 | 1.00 | 0.88-1.00 | 1.00 |
| mixed, tier 0.25-10 GiB | 0.11-0.20 | 0.84-0.91 | 0.89-0.95 | **0.92-0.99** | 0.88-0.94 | 1.00 |
| dr_mixed, tier 5-10 GiB | 0.26-0.53 | 0.76-0.90 | 0.77-0.91 | **0.81-0.95** | 0.71-0.77 | 0.94-1.00 |
| dr_mixed, tier 0.25-2 GiB (true overflow) | 1.3-10.6 | 0.04-0.55 | = LRU | = LRU | ~LRU | 0.05-0.59 |

(KV-reuse hit ratio.) Physics: with the 100 GiB tier there is no headroom at all; when capacity is below the reuse
working set nothing helps (Belady itself <= 0.59), so the W/(G+C) ~ 1.5-2 regime is the wrong place to look. The
headroom is where the reuse set fits but the one-time stream pollutes the tier. Ordering live programs by remaining
work is physically wrong for caching (it evicts the long-lived programs that re-read their prefixes most; dr 0.77 vs
LRU 0.90 at 10 GiB) and is not implemented in the engine policy.

Policy: evictable chunks of finished programs and of SUPERSEDED context first (oldest first), then LRU. Superseded:
when unit (program, branch) issues its next request, its older blocks that are not in that request are context it has
moved past (a single-request cache cannot tell a dropped document from a live prefix; program/branch identity can).
Inputs ride on `kv_transfer_params` (OpenAI body field -> `ReqContext` -> `CachePolicy.touch`): `aiolos_prog_id`,
`aiolos_branch`, `aiolos_finished_progs` (ids finished in the last 120 s, piggybacked on every request; `--cpu-hints`).
The superseded scan runs once per request (its lookup touch), not on every store-time touch. Real-engine check
(asus01, 4 GiB tier, 4 programs, one finished): loaded out-of-tree by EngineCore, no unattributed chunks, the finished
program's 750 chunks evicted first. Expected end-to-end effect is small: +4-8 hit points on 1.5 M (mixed) / 8 M (dr)
reusable tokens is ~0.1-0.4 M recomputed tokens (~10-30 GPU-seconds) per run.

**Result: the pause budget is falsified on deep research** (dr_mixed seed 33, asus01, 141 common programs):
`prog_budget` +17.1% vs fcfs (deep_research +22.4%). Each DR program's account saturates at ~20 s (p50 19.9 s,
max 23.4 s) and the gate is then never applied to it again: gated request-steps fall from 932k (prog_gate) to 6.5k.
Sunk pause time is not part of the marginal cost of the next pause: charging it turns the exchange rule into a
fairness cap, which happens to fit mixed's chaining problem but switches the gate off for ~1500-s fork-join programs
whose gain needs sustained pausing. (That a near-ungated arm is 17% WORSE than fcfs also says dr_mixed single runs
are noisy near saturation; fcfs repeats `dr_mixed_off_s{33,44,55}_r2` measure it.)

**Fork-join predictor bug (fixed 2026-12-10 evening).** `OnlinePredictor.predict` kept one pending slot per program;
deep_research has 8 branch calls in flight, so they overwrote each other and only one call per fork wave was observed
(attained work and depth under-counted for DR; serial mixed programs unaffected). Pending state is now per call
(`call_id = node_id`). All `prog_gate` dr_mixed results before `*_r2` used the old predictor; `*_r2` re-runs
`prog_gate` with the fix.

**Progress protection (`prog_progress`, `AIOLOS_PROTECT_PROGRESS=1`).** Never pause a prefill of a program past its
midpoint: attained GPU work (`aiolos_attained`, completed calls) >= predicted remaining work (`aiolos_rank`). Generic
program state only (no depth threshold, no workload name): ingest's first heavy step is still gateable, its later
steps become protected once half the program's work is done; a deep_research program's late rounds and final
synthesis become protected once half its work is done.


## Round 3 verified results (2026-12-11 00:30; archived in `outputs/branching-workloads-20261210/round3/`)

All with vLLM 0.30 native CPU KV offload 100 GiB, uniform max_tokens 4096, Qwen3-30B-A3B TP2, fixed new-token hint,
fresh engine per arm, identical arrivals / questions / tool latencies within a seed.

### Mixed (70% tool_caller / 30% ingest): ablation ladder, 4 seeds (s22, s55 asus02; s33, s44 asus04)

Offered work differs by <= 0.6% across arms (agent trajectories barely drift); fcfs repeat noise 1.8%; work-adjusted
OLS over 31 runs: residual sd 1.4%.

| step | contrast | mean JCT, pooled paired (95% CI) | seeds | p95 vs fcfs (mean of seeds) |
|---|---|---|---|---|
| program-blind gate | req_gate vs fcfs | -5.6% [-7.2, -4.0] | 4/4 | +8.7% |
| + program remaining-work ranks | pr_m1 vs req_gate | **-5.2% [-6.4, -4.0]** | 4/4 | +9.9% |
| + rank margin 2.0 | pr_m2 vs pr_m1 | +2.5% [+1.1, +3.8] (worse) | 0/4 | +5.9% |
| + program id, horizon counting | prog_gate vs pr_m2 | -2.7% [-3.7, -1.8] | 4/4 | +4.2% |
| (id+horizon+margin vs ranks alone) | prog_gate vs pr_m1 | -0.3% [-1.7, +1.1] | 3/4 | +4.2% vs +9.9% |
| + midpoint protection | prog_progress vs prog_gate | +0.9% [-0.4, +2.3] (n.s.) | 2/4 | +4.5% |
| program pause budget | prog_budget vs prog_gate | +11.9% [+10.1, +13.7] (worse) | 0/4 | |
| request pause budget | req_budget vs req_gate | +4.1% [+2.4, +5.8] (worse) | 0/4 | |

Causal reading. (1) Program remaining-work ranks carry the mean gain: because a request-level ranker sees each
13k-token ingest step as a big job, it pauses later steps of almost-finished ingest programs (ingest +6.1% vs fcfs
under req_gate); the program's remaining work ranks them urgent (ingest -5.5% vs req_gate). (2) The margin and the
id+horizon steps trade mean for tail: the margin removes near-tie pauses (tail +9.9% -> +5.9%, mean +2.5%); program
grouping restores the mean (-2.7%) while keeping the tail at +4.2%. Net: the full prog_gate equals ranks-only on the
mean and halves the p95 damage. (3) No gate variant improves mixed p95 over fcfs (the legacy-hint arms did, +-1%, but
only by leaking prefix_of). (4) Midpoint protection adds nothing on mixed: cut from the mixed configuration. (5) Pause
budgets switch the gate off: falsified on both workloads.

### CPU-tier lifecycle policy on the GPU (mixed s22, 6 GiB tier = replay sweet spot, asus01, one run per arm)

| arm | mean JCT (paired 95% CI) | computed / GPU-hit / CPU-hit prompt tokens |
|---|---|---|
| fcfs + LRU | 155.6 s | 4.281 / 0.287 / 0.337 M |
| fcfs + ARC | -1.6% [-3.0, -0.2] | 4.304 / 0.305 / 0.289 M |
| fcfs + finished-first (`pcpu_dead`) | -4.0% [-5.4, -2.7] | 4.238 / 0.316 / 0.368 M |
| fcfs + finished + superseded (`pcpu`) | -4.4% [-5.8, -3.0] (vs pcpu_dead -0.4% n.s.) | 4.228 / 0.326 / 0.356 M |
| prog_gate + LRU | -22.0% | 3.835 / 1.066 / 0.002 M |
| prog_gate + pcpu | vs prog_gate -1.2% [-3.7, +1.1] (n.s.) | 3.830 / 1.111 / 0.000 M |

Causal reading. Finished-program-first is the only active ingredient: superseded detection fired on 4.8k of 260k
evictions, because in a 6 GiB tier the previous step's documents are already evicted by traffic before the program's
next request could mark them. The JCT gain (-4%) exceeds the computed-prefill saving (-1.0 to -1.2%); with one run
per arm and 1.8% session noise its size is uncertain (needs repeats). Layer 1 and Layer 2 do not compound here:
the gate keeps reusable prefixes resident on the GPU (GPU hits 0.29 -> 1.07 M) and CPU-tier hits drop to zero, so a
CPU-tier policy has nothing left to protect. Both layers act on the same physical quantity (reuse of program
context); the gate captures it first.

### Deep research (dr_mixed), 3 seeds (s33 asus01, s44 asus04, s55 asus02)

Two sessions per seed, each with its own fcfs: session 1 = fcfs, req_gate, prog_gate (old fork-join predictor);
session 2 (`*_r2`) = fcfs repeat, prog_fix (prog_gate with the fixed predictor), prog_progress, pr_m2.

**Noise is workload drift, not engine noise.** Two identical fcfs runs differ by +0.3%, +11.8%, +1.3% (DR +1.3%,
+17.9%, -0.4%). Only 3-5 of 17-30 deep_research programs make the same number of LLM calls in both runs: GPU batch
nondeterminism changes sampled tokens -> which documents are read and when an agent stops; on s44 the repeat did 12%
more prefill. Seeds also differ in load (fcfs DR JCT 1511 / 885 / 345 s: s33 saturated, s55 light) and gains scale
with load. Program-level bootstrap CIs do not capture this, so DR claims use the run-level work-adjusted OLS
(`analysis/work_adjusted.py`, 21 runs, seed FE + log offered work; residual sd 7.3%) and within-session deltas.

| arm | vs fcfs (work-adjusted, 95%) | vs req_gate | within session, all programs s33 / s44 / s55 | final-synthesis prefill latency s33 / s44 / s55 |
|---|---|---|---|---|
| req_gate | -4.8% [-14.1, +5.6] | | -6.9 / -1.0 / +1.2% | +32 / +96 / +95% |
| prog_gate (old predictor) | -9.3% [-18.3, +0.7] | | -15.9 / -6.6 / -0.1% | -19 / +31 / -46% |
| prog_fix | -12.2% [-20.8, -2.7] | -7.8% [-18.2, +3.9] | -13.1 / -20.6 / -8.0% | -73 / -19 / -23% |
| pr_m2 (program ranks, no id) | -16.6% [-24.7, -7.5] | **-12.4% [-22.3, -1.2]** | -23.8 / -25.9 / -4.0% | -67 / -34 / +5% |
| prog_progress | -19.1% [-27.7, -9.5] | **-15.1% [-25.6, -3.1]** | -33.5 / -24.4 / -5.2% | -89 / -68 / -52% |
| prog_budget / req_budget (s33 only) | +24% / +20% | | | |

Pairwise differences among the program-aware arms are not significant (pr_m2 vs prog_fix -5.0% [-15.7, +7.0],
prog_progress vs pr_m2 -3.1% [-14.5, +9.9]).

Causal reading. Because a request-level ranker scores the final evidence synthesis (a ~19k-token prefill) as a big
job, it pauses the one call that ends a 1000-s program: final-synthesis latency +32 to +96% on every seed, DR JCT no
better than fcfs. The program's remaining work marks that call as nearly finished, so program ranks let it through
(8 of 9 program-arm/seed cases faster). Program grouping (id + horizon) is not where the DR gain comes from: ranks
without an id (pr_m2) are at least as good. Midpoint protection is the natural extension of the same signal
(program past its midpoint is never paused) and has the best DR point estimate, but is not separable from pr_m2 /
prog_fix at 3 seeds and adds nothing on mixed.

### Converged findings (one theme: zero-prior online program state)

1. The causal core is **program remaining-work ranking** learned online with zero priors (OnlinePredictor). Because
   single-request engines rank a call by its own size, they hold back the large final steps of nearly finished
   programs; program state ranks those steps urgent. Mixed: -5.2% [-6.4, -4.0] vs the request-level gate (4/4
   seeds), ingest from +6% worse than fcfs to -1 to -2%. Deep research: -12.4% [-22.3, -1.2] (ranks only) to -15.1%
   (with midpoint protection) vs the request-level gate; final synthesis 1.3-2x slower under request ranks, 19-89%
   faster under program ranks in 8 of 9 arm/seed cases (pr_m2 s55: +5%).
2. Second-order, workload-dependent ingredients: program grouping + horizon counting (mixed: -2.7% mean, best p95;
   DR: no measurable gain), rank margin (mixed: tail-for-mean trade), midpoint protection (DR: best point estimate,
   mixed: nothing). None is significant on DR at 3 seeds.
3. Falsified: pause budgets (cumulative program or request pause charged as cost) switch the gate off and lose on
   both workloads (mixed +11.9% vs prog_gate; DR +20-24% vs fcfs). Remaining-work-ordered CPU-tier eviction
   (physically wrong: it evicts the programs that re-read their prefixes most; replay).
4. CPU KV offload does not remove the gate's gain and the two do not compound: the gate keeps reusable program
   context resident on GPU, so CPU-tier hits drop to ~0 under the gate; at 100 GiB the tier has no headroom at all.
   The lifecycle CPU policy helps only through finished-program-first eviction (fcfs -4.0%, one run) and adds
   nothing on top of the gate.
5. Layer-3 placement by bound programs' remaining work (I62): < 0.5% headroom even with oracle (offline replay).

Bugs found and fixed during this round (all affected arms are labelled; none is silently mixed into a comparison):
new-token hint 0 after context compaction (gate blind to later ingest steps; legacy arms), pause counter in model
time instead of wall time (6.8x undercount), fork-join predictor state overwritten by parallel branches
(`prog_gate` vs `prog_fix`), client max_tokens clamp halving on 'at least N' errors (DR context overflows).

### Open questions and next steps

* DR significance between program-aware variants needs >= 5 seeds or trajectory-controlled agents: fix each
  program's DAG shape (rounds, documents) from the seed so LLM outputs only change content, which removes the
  +-12% workload drift that dominates DR noise.
* Midpoint protection: decide on principle + more DR seeds whether it belongs to the default (it is the same
  remaining-work signal; mixed neither gains nor loses on mean).
* tree_search safety check of the converged gate (homogeneous programs) was not run this round.
* CPU-tier policy: repeat runs for the finished-first gain; a regime where the gate is off (e.g. many tenants
  without program ids) is where it would matter.
* All gates still worsen mixed p95 slightly (+4 to +10%); no principled tail mechanism has survived yet.


## Round 4 (2026-12-11): seed-locked deep research, program-grouped waiting order, safety checks
Archived in `outputs/branching-workloads-20261210/round4/` (33 JSONL files, SHA256SUMS).

### Seed-locked trajectories remove the workload drift
`--lock-trajectory` fixes each program's DAG shape and retrieved documents from the seed: no LLM-driven early stop;
retrieval uses the original question and a seeded choice/order of the same `search_k` candidates per
(program, branch, round); tool latencies and sampling seeds are keyed by (branch, n-th call in branch) instead of
global node ids, whose order depends on which concurrent branch finishes first. The LLM still generates every call
live and its text stays in the context; fetched documents stay fresh and uncached.
* Identical fcfs runs: seed 44 -0.7% [-2.0, +0.5] all, -1.2% DR (unlocked: up to +11.8% / +17.9%); seed 33, same
  node hours apart, -0.8%. Prompt tokens within 0.03-0.14%; all 150 programs fetch identical documents; the one
  program whose prompt overflows the 40,960 window fails identically in every arm.
* First lock attempt doubled the search k to build a candidate pool; the extra search-results text accumulates in
  each branch's context and overflowed the window by round 3 (73 HTTP 400s, 2 failed programs in minutes). Fixed:
  same k as unlocked, seeded order.
* Offered load vs unlocked fcfs at seed 33: +5-9% DR prompt tokens, +7% tool-caller calls (rounds / steps chosen to
  match the measured unlocked averages: ~1.9 rounds per branch, 6 calls per tool caller).

### Engine bug: held running requests and the worker slot limit (fixed)
To pause a running prefill the gate hides it from `self.running` during vLLM's schedule(); vLLM then admitted new
requests into the hidden requests' slots although they still hold model-runner state. Once running + held + new
exceeded max_num_seqs the worker asserted `No free indices` and the engine died (seed 33 `prog_gate_ord`, 103
programs failed). Fix: lower `max_num_running_reqs` by the number of held running requests for the duration of the
call (identical admission whenever running + held <= max_num_seqs). A scan of all 128 engine logs of every earlier
run found the assertion only in that one run; it was set aside (`*.crashed`) and re-run with the fix (0 assertions at
145 waiting requests).

### Results on locked dr_mixed (3 seeds; offload 100 GiB; each seed's arms on one node)

Change in mean JCT vs fcfs (all programs / deep_research / tool_caller / p95):

| arm | s33 (fcfs DR 1752 s, saturated) | s44 (965 s) | s55 (472 s) |
|---|---|---|---|
| req_gate | | +3.8 / +14.5 / -16.6 / +21.1 | |
| req_gate_ord | -10.5 / -6.3 / -33.0 / +7.3 | -6.6 / +4.6 / -27.7 / +19.7 | -8.5 / -1.0 / -15.8 / +9.2 |
| prog_gate | -15.8 / -15.1 / -19.7 / -5.4 | -19.3 / -20.6 / -16.6 / -12.8 | -2.7 / -2.7 / -2.8 / -4.2 |
| pr_m2 | | -16.6 / -20.8 / -8.7 / -15.6 | |
| prog_progress | -29.7 / -31.3 / -20.6 / -20.4 | -25.2 / -28.3 / -19.3 / -21.8 | -7.8 / -10.5 / -5.2 / -2.8 |
| **prog_gate_ord** | **-39.3 / -45.2 / -7.6 / -25.8** | **-32.0 / -36.7 / -23.0 / -26.0** | **-13.5 / -13.8 / -13.2 / -2.8** |
| prog_full (progress + order) | | -25.1 / -33.2 / -9.6 / -29.4 | |

Pooled paired contrasts (3 seeds; locked run-to-run noise ~0.7-0.8%):

| contrast | all programs | deep_research | tool_caller | seeds |
|---|---|---|---|---|
| prog_gate vs fcfs | -14.7% [-18.5, -11.1] | -15.1% | -13.6% | 3/3 |
| prog_progress vs prog_gate | -12.3% [-16.8, -8.0] | -15.8% | -2.3% | 3/3 |
| prog_gate_ord vs prog_gate | **-22.0% [-27.7, -16.2]** | -29.4% | -1.1% | 3/3 |
| prog_gate_ord vs prog_progress | -11.1% [-17.3, -4.2] | -16.1% | +1.1% | 3/3 |
| prog_gate_ord vs req_gate_ord | **-26.8% [-35.4, -16.6]** | -38.1% | +15.5% | 3/3 |
| prog_full vs prog_gate_ord (s44) | +10.2% [+2.3, +18.9] (worse) | | | 1/1 |

Causal reading.
1. Program-grouped waiting order is the largest single gain (-22% on top of prog_gate, all three seeds). Because a
   single-request engine admits waiting prefills in arrival order, the fork-join fetches of young programs, the
   final steps of nearly finished programs and short tool calls interleave; ordering the queue by program remaining
   work (which already counts siblings still out at tools) admits programs in program-SRPT order.
2. The gain is program state, not generic SJF admission: ordering the same queue by each request's own predicted
   size (req_gate_ord) fast-tracks short tool calls (tool_caller +15.5% better than under program ordering) but leaves
   deep research no better than fcfs (DR -6.3 / +4.6 / -1.0%) and raises p95 (+7 to +20%); program ordering vs
   request ordering is -26.8% overall, -38.1% on deep research.
3. Mechanism is admission order, not branch interleaving inside a fork wave (seed 44: other programs' heavy prefills
   finishing inside a program's round-1 wave 60 -> 50; median early-prefill wait 132 -> 55 s; last-branch lag behind
   the median branch 136 -> 103 s). Young programs pay: early-prefill p95 431 -> 692 s (s44).
4. Midpoint protection is real on locked deep research (-12.3%, 3/3; it was not separable before the lock and adds
   nothing on mixed), but it is dominated by ordering (-11.1% in favour of ordering, 3/3) and the two do not compose
   (s44: +10.2% when combined; tool callers -9.6% vs -23.0%): both act on the same program-progress signal, and
   exempting near-finished programs' heavy prefills from pausing on top of admitting them first lets them stall the
   tool callers' decodes.
5. Ordering's gain grows with load (-11% / -16% / -28% vs prog_gate at s55 / s44 / s33), consistent with the
   regime condition (queueing delay > sibling arrival slack); even s55 is queue-bound under the lock.

Default configuration (evidence-based): `prog_gate` + program-grouped waiting order (`AIOLOS_ORDER_WAITING=1`),
without midpoint protection.

### Safety checks
* Mixed (unlocked, 2 seeds): prog_gate_ord vs prog_gate -1.0% [-2.6, +0.9]; no harm, no gain (short queue).
* tree_search (homogeneous, closed loop c16, seed 44, asus04): every arm within +-4% of fcfs (req_gate -0.1%,
  prog_gate -1.7%, pr_m2 +3.8%, prog_progress +3.2%, prog_gate_ord -2.1%; p95 -1.0 to +5.1%); the program gates fire on
  3-7% of steps. Program-level CIs are +-20% (OR-collapse variance, not trajectory-locked): no harm detected, low power.

### Infrastructure notes
asus01 and asus02 were taken by other users' GPU jobs (root `vllm ... Qwen3.8-27B`, user `sdn` service) for several
hours; our engines failed to start there and the queued runs were stopped rather than started next to them; later
chains check for foreign GPU processes before launching. Locked seed 33 and seed 55 were run from scratch once the
nodes were free; arms are only compared within one node.

### Remaining open questions
* Ordering with p95 control for young programs (early-prefill p95 rises); a principled bound has not been found
  (pause budgets were falsified in round 3).
* Tool callers at saturation (s33) lose part of their gain under program ordering (-7.6% vs -19.7% under prog_gate).
* tree_search safety with trajectory control (OR-collapse decisions are LLM-driven) for a tighter interval.
* CPU-tier lifecycle policy repeats (one run per arm).

## Round 5 prerequisite: AsyncScheduler (2026-12-11)

vLLM >= 0.14 enables async scheduling by default and keeps it enabled with `--scheduler-cls`; it simply loads the
given class. `AsyncScheduler` keeps output placeholders so a decode request can be put into the next batch while its
previous token is in flight; a plain `Scheduler` subclass (our `PrioGateScheduler` until now) skips that, so in-flight
decodes look like they have no new tokens. Microbenchmark on asus04 (`cluster/async_bench.sh`, A/B engine flags,
offload 100 GiB, requests without `aiolos_*` metadata so the gate never fires; results in
`outputs/branching-workloads-20261210/round5/async_bench/`):

| engine | decode tok/s | ITL p50 | mixed-phase tok/s | 8k prefill latency p50 |
|---|---|---|---|---|
| stock FCFS (AsyncScheduler) | 1250 / 1238 | 33.6 ms | 993 | 1.06 s |
| gate on Scheduler (every gated arm before this) | 826 / 815 | 54.4 ms | 702 | 1.68 s |
| gate on AsyncScheduler (`PrioGateScheduler` now) | 1245 / 1233 | 33.7 ms | 981 | 1.06 s |

Every gated arm in rounds 1-4 ran with a ~1.5x slower engine than its fcfs baseline; all gate-vs-fcfs numbers above
are confounded (gate-vs-gate comparisons share the handicap). The vLLM warning "If you have subclassed Scheduler ...
async scheduling being disabled" is printed for ANY custom class, so the log cannot distinguish the two; the
benchmark can. `PrioGateSchedulerSync` keeps the old base for reproduction only.


### AsyncScheduler anchor re-runs (2026-12-11/12; `outputs/branching-workloads-20261210/round5/`)

Same node and settings as the round-4 anchors, gate now on AsyncScheduler. Engine logs clean (no tracebacks, no
slot assertions, no 500s; 4 HTTP 400s per DR arm are the identical deterministic context-clamp retries); 0 failed
programs. `analysis/full_report.py` (paired bootstrap over programs):

mixed s22 (asus02), 300 programs:

| arm | mean JCT | 95% CI | P50 | P95 | P99 | ingest | tool_caller | TTFT mean | TPOT mean | cache-hit tok | makespan |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fcfs | 137.8 s | | 91 s | 346 s | 653 s | 243.2 s | 91.1 s | 4.13 s | 202.7 ms | 1.19 M | 917 s |
| req_gate | -14.4% | [-17.0, -11.9] | -22.3% | +0.8% | -1.9% | -15.2% | -13.4% | +5.5% | -45.0% | -0.0% | -0.4% |
| prog_gate | -16.1% | [-18.9, -13.6] | -20.5% | +5.6% | -1.1% | -14.7% | -17.8% | +2.6% | -47.9% | -0.2% | +0.9% |
| prog_gate_ord | **-21.3%** | [-24.3, -18.3] | -29.9% | -8.6% | -2.2% | -22.0% | -20.4% | -2.1% | -59.5% | -1.6% | -2.3% |

locked dr_mixed s44 (asus04), 150 programs:

| arm | mean JCT | 95% CI | P50 | P95 | P99 | deep_research | tool_caller | TTFT mean | TPOT mean | cache-hit tok | computed tok | makespan |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fcfs | 245.8 s | | 93 s | 1110 s | 1347 s | 957.8 s | 103.4 s | 32.15 s | 305.3 ms | 4.78 M | 11.98 M | 2178 s |
| req_gate | -7.2% | [-10.3, -4.1] | -11.0% | -5.1% | -9.6% | -7.0% | -7.6% | -4.4% | -56.0% | +16.3% | -6.5% | -0.3% |
| prog_gate | -17.9% | [-22.8, -12.7] | -19.7% | -13.6% | -20.3% | -21.8% | -10.6% | -8.6% | -49.6% | +23.8% | -9.5% | -4.3% |
| prog_gate_ord | **-28.7%** | [-34.2, -22.4] | -18.1% | -35.6% | -22.4% | -36.6% | -14.1% | -10.5% | -57.7% | +35.3% | -14.1% | -9.3% |

What the fixed engine changes: the program-blind gate is much stronger once it is not handicapped (mixed req_gate
-14.4% vs ~-5.5% before), so on mixed program awareness adds ~8% over it (prog_gate_ord vs req_gate); on deep
research it adds ~23%, and there the gain includes real work removed (14% fewer computed prompt tokens, 35% more
cache hits, 9% shorter makespan): program-grouped admission keeps a program's context resident until its next call.

### Baselines (zero fork; constants and defaults)

Every baseline subclasses AsyncScheduler and passes the parity gate (decode tok/s; stock 1246 / 1235 on asus01):
cadence 1249 / 1223, autellix 1241 / 1226, mars 1242 / 1223 (`round5/async_bench_baselines/`). MARS's mixed phase is
slower (851 vs 979 tok/s, 8k-prefill latency 3.2 vs 1.1 s) by design: its quanta cap long prefills at 2048 -> 512 -> 256
tokens per step.

* vllm_cadence (`baselines.CadenceScheduler`): PR #66927 is DP+EP only (rejected on a single replica); #65283 is
  unmerged and needs externally declared priorities. #54627's cadence is the single-replica program-blind match.
  vLLM 0.30 runs the cadence only in the DP engine core (fixed grid `executed_steps % N`, empty steps do not count,
  capacity escape), so `--prefill-schedule-interval` is a no-op on one replica; the subclass computes the same flag
  and hands it to vLLM's own schedule(). N tuned once over {4, 8, 16, 32} on mixed s22.
* fcfs_chunkcap: stock fcfs with `--long-prefill-token-threshold` C (0.30 default 0 = off), C tuned once over
  {1024, 2048, 4096} on mixed s22; prog_gate_ord is also run with the tuned C.
* Autellix (`baselines.AutellixScheduler`, `--scheduling-policy priority`, client sends only the session id):
  Algorithm 1 literally. pt.service = max(pt.service, c.service + c.model_time) on call completion = PLAS (sum of
  completed calls) for sequential programs, ATLAS (critical path) for DAGs -- the paper's own rule. model_time = the
  wall time of every forward step the call is in. Queue by program service, quantum demotion, anti-starvation
  promotion when (W_p + W_c) / (T_p + T_c) >= beta, batch in queue order with displacement when the running set is
  full; vLLM's priority policy preempts the lowest priority on KV shortage (recompute; Autellix swaps). Not specified
  in the paper (17 pages, no appendix), plain defaults: K = 8 queues, Q1 = [0, 1 s) of program service with doubling
  ranges, quantum of Q_i = 2^(i-1) s, beta = 10, schedule every step (N = 1).
* MARS (`mars.MarsScheduler` + `--mars-admission`), constants verbatim from MARS_preview source: 4 levels, prefill
  quanta (2048, 1024, 512, 256) tokens, remaining-prefill level thresholds (2048, 8192, 32768), 30 s aging per level
  (never-scheduled calls start at level 0), demotion per quantum, decode -> level 0, chunk halving to one block on KV
  allocation failure, victim key (level, blocks, arrival) with decodes last, recompute; waiting queue levelled by
  total prompt tokens, preempted calls requeued at level 0. Admission: window 30, floor 4, +1 / x0.7, KV watermarks
  0.9 / 0.85, 0.2 s control, reserve = 10% of GPU blocks, footprint = round-1 prompt blocks, FCFS at low pressure,
  smallest footprint first under contention, long (> 50k tokens) roots drained one per opportunity, oldest admitted
  alone on deadlock. Deviation: MARS's CPU-backlog gate is not ported (our tools are not CPU-bound sandboxes).
  The 5 source patches are verified against the installed vLLM in the unit tests (import fails if vLLM's text moves).

### Offline checks (CPU only)

`analysis/index_sim.py`: single-replica replay of the recorded DAGs with the step model and a 264k-token KV limit;
loads chosen so FCFS deep-research JCT is 700-1000 s, as on GPU (at the nominal loads used before, the queue never
formed and every ordering was identical -- the replay needs KV capacity and saturation to be informative). Mixed at
load 1.5 (3 seeds; the remaining load points are still running, `round5/index_sim.log`):

| ordering | mean JCT vs FCFS |
|---|---|
| oracle SRPT | -39.3% |
| request SJF with true own size (optimistic) | -38.5% |
| E[R] + agent-type pooling | -33.7% |
| Gittins + agent-type pooling | -34.2% |
| E[R] / Gittins, progress features only | +5.0% / +8.9% |
| PLAS (attained service) | +13.1% |
| E[R]+pooling with the sprint2 hold | -2.6% |
| E[R]+pooling with the rate hold `g_Q s_c >= nu_t Delta_c` | +77% |

Gittins adds nothing over E[R]. A type signal is essential (progress-only buckets mix tool callers with ingest and
lose to FCFS); the replay's "no fingerprint" estimator lacks the per-call client features of the real predictor, so
fingerprint vs client features is not yet settled. Holds give back most of the ordering gain in the replay, and the
one-line rate rule starves heavy prefills (a heavy program's g is always below the batch mean, and the rule never
accounts for the prefill having to run eventually): rejected as specified. GPU arm `prog_ord_only` (ordering without
holds) tests the hold question directly.

`analysis/cpu_tier_phase.py` with the proposed eviction score w_P = P(return < 30 s | idle age) x rebuild_s x
max(nu, g_P) / B_P (return-gap distribution learned online; `round5/cpu_tier_hazard.json`), KV-reuse hit ratio:

| tier | LRU | finished first | finished + superseded | w_P | w_P + superseded | remaining-work order | Belady |
|---|---|---|---|---|---|---|---|
| mixed 2 GiB | 0.864 | 0.899 | **0.936** | 0.879 | 0.921 | 0.890 | 1.000 |
| mixed 10 GiB | 0.913 | 0.949 | **0.994** | 0.910 | 0.939 | 0.937 | 1.000 |
| dr 5 GiB | 0.763 | 0.771 | **0.810** | 0.780 | 0.781 | 0.710 | 0.939 |
| dr 10 GiB | 0.903 | 0.908 | **0.947** | 0.848 | 0.923 | 0.767 | 0.999 |

w_P fixes the worst failure of remaining-work eviction on deep research (0.848 vs 0.767 at 10 GiB) but stays below
plain finished+superseded everywhere and below LRU at dr 10 GiB: with one hazard per program it cannot separate a
program's live prefix from its dead documents, and the max(nu, g_P) factor still ranks by program priority, which
is not reuse probability. Finished + superseded remains the best rule.

### Code audit (2026-12-12) and staged fixes

Reviewed findings; fixes are in the repo but NOT deployed into the chains running on 2026-12-12 (deploying mid-sweep
would mix code versions inside a comparison); they apply from the next sweep (`code_v6`).

| finding | verdict | fix |
|---|---|---|
| OnlinePredictor trained a parallel branch's output under the depth / last-output left by a sibling that finished first | real (fork-join only) | predict-time keys snapshotted per call |
| 8 sibling calls of one program can fill a bucket's min_n | real, mild | open (per-program sample weighting) |
| remaining-work label includes in-flight siblings | intended ("remaining incl. siblings out at tools") | none |
| cpu_tier_phase: KEEP/TAIL split and last-read removal use future children; return gaps recorded on hits only; fixed 30 s horizon; live p=0 ties dead | real | the w_P result in `round5/cpu_tier_hazard.json` is inconclusive, not a refutation; needs an online-object replay |
| MARS admission: cancelled waiter -> set_result on a done future; release outside finally | latent (no cancellations in our runs; live MARS run clean: 150/150 admitted, num_gpu_blocks parsed, window reached its floor 4 under real KV pressure) | done() check, guarded tick, release in finally, cancelled waiter leaves the queue |
| Autellix charged the idle gap before a step (up to 2 s) as model time | real at light load | step time measured from the batch's own schedule time |
| Autellix resets model_time on anti-starvation promotion | this is Algorithm 1 line 29 | kept (faithful) |
| Autellix displaced at most one running call per step | deviation from Alg. 1's batch rebuild | displaces as many as there are better-ranked waiters |
| prio_gate with AIOLOS_GATE_OFF=1 still built gate views | CPU overhead only | skipped |
| remaining_prefill min(engine estimate, client hint) undercounts when a cached prefix was evicted | real, minor | open |
| log-t predictive has no finite mean; Gittins sup diverges as Delta -> 0 for continuous left tails | correct | applies only to parametric posteriors (we use empirical buckets); restrict Delta to the service grid if ever used |

Affected finished run: `async_drlock_s44/autellix` (old step-time accounting; saturated workload, so the engine is
rarely idle); it is re-run with the fixed code in the next sweep.


## Round 6: 6-class workload suite (2026-12-12)

All classes support `--lock-trajectory` (DAG shape, tool actions/arguments and latencies seeded per
(program, branch, call); the LLM generates live and its text stays in the context). Unit tests run each class with
two fake LLMs that answer differently and require identical locked DAGs and tool sequences.

| class | `--workload` | shape | tools | key flags |
|---|---|---|---|---|
| 1 deep tool loop + rollout/verify | `swe_loop` | 30-90 turns; K in {1,4,8} rollouts (0.5/0.3/0.2) from a shared 4-9k-word repo context; verification fan-in; LLM compaction at `--ctx-budget` | real grep / read / ls / py_compile on `data/code_corpus`; latency max(real, seeded): interactive mostly < 2 s, test runs 10-60 s (p 0.7) | `--code-corpus`, `--ctx-budget` |
| 2 multi-wave search DAG | `deep_research` / `dr_mixed` | wave 0 = planner's branches (unchanged, round-4 lock keys); `--dr-waves 2,4` adds gap-analysis waves of `--dr-wave-width 4,16` branches | BM25 search + fetch (retrieval server) | `--dr-obs-words`, `--dr-waves`, `--dr-wave-width` |
| 3 role pipeline | `pipeline` | perspectives -> 4-8 interview branches x 2-3 rounds -> outline -> 4-8 section writers (fetch 3-6k words, 500-token decode) -> [review wave -> revise] (p 0.5) -> polish (800 tokens): 5 or 7 stages | BM25 search + fetch | |
| 4 long context + subagents | `longctx` | 30-80 turns, 600-2000-word observations, compaction at `--ctx-budget` (~100k on 131k-context models), p 0.45: 4 subagents x 5-15 turns AND-joined mid-flight | BM25 search + fetch | `--ctx-budget` |
| 5 homogeneous tree (safety) | `tree_search` | width 3-5 per depth, OR-collapse; locked verdict p `--tree-p-pass` per branch, depth up to `--tree-depth` | BM25 + seeded verifier latency | `--tree-depth 20 --tree-p-pass 0.15` |
| 6 multi-tenant mix | `suite_mixed` | `--mix api_agent:0.6,swe_loop:0.15,deep_research:0.15,pipeline:0.1`; `api_agent` = 10-30 turns, 48-token actions | ApiSandbox (5-50 ms) | `--mix` |

Corpus: `cluster/build_code_corpus.sh` on one node, then copy `data/code_corpus` + `code_corpus.SHA256SUMS` and
`sha256sum -c` (done on asus01-04). Pilot a class: `WL=<class> PILOT_EXTRA='--lock-trajectory ...'
cluster/pilot_load.sh <rate> 0 300 <seed>` against `cluster/engine_up.sh`.

Dense model: Llama-3.1-8B-Instruct from ModelScope (`LLM-Research/Meta-Llama-3.1-8B-Instruct`, safetensors only):
`cluster/fetch_modelscope_model.py ... --exclude original/` on asus04, then `cluster/pull_model_http.sh` to the other
nodes; calibrate with `MODEL=llama8b GPU=0 cluster/calibrate_model.sh` (wraps `cluster/qwen_probe.py --model
llama-3.1-8b-instruct` + `cluster/calibrate.py probe.json ab/calibration_llama8b.env`);
run arms with `MODEL=llama8b GPU=0 cluster/ab_gate_v7.sh ...`. (The pre-existing `triage/models/llama-3.1-8b` is the
base model without a chat template.) The calibrator reproduces the Qwen file from its archived probe
(7.5 vs 7.9 ms step base, 0.98 vs 0.93 ms per sequence).

MARS forensics (round 5): clean execution (no errors, 0 failed programs). Deep research: admission waits 16% of
JCT, window shrank to the floor 4 under KV > 0.9, 46 preemptions (fcfs 1) -- MARS's algorithm. Mixed: the window
never shrank, yet 70% of JCT was admission wait: MARS's active-pool size 30 (a deployment constant of its harness)
caps concurrent roots far below what an open-loop 1.0 programs/s mix needs (~130 by Little's law). Sensitivity arm
`mars_w256` (ab_gate_v7) separates that constant from the algorithm.

## Round 7: diagnosis of v7 failures and the v8 scheduler (2026-12-13, staged locally, NOT deployed)

### Diagnosis from the real-GPU v7 matrix (`analysis/v8_diagnose.py`, `outputs/.../round7/diagnose_v7.json`)

| finding | evidence (real GPU) |
|---|---|
| **Bug 1: overrun clamp.** `rem_out = max(1, pred_out - a)` (`engine_hook/prio_gate.py` `_view`): 17-44% of calls exceed `pred_out` (exp(mean log) x 1.25 is below the mean of a heavy tail); every overrun decode then looks 1 token from done, so horizon/telescope keep holding prefills | Llama: 22-49% of all decode tokens generated while clamped. Gated arms lose exactly there: Llama mixed s22 `prog_gate_ord` +41.2% (gated 89% of steps, median program pause 570 s), Llama pipeline `prog_ord_tele` +122.8% (gated 90%) |
| **Bug 2: program ranks near random on long/branchy classes.** Remaining-work table learns only from completed programs (survivorship), no censoring, backs off to depth-only keys | Pairwise concordance of rank vs true remaining work 0.46-0.63 on suite_mixed / multiwave / tree / swe_loop (0.70-0.80 on mixed / dr). swe_loop ranks 2^-2.6 (about 1/6) of its true remaining work, deep_research and pipeline 2-8x too small |
| `req_gate_ord` "wins" suite_mixed for a different reason | its ranks order programs no better than chance (concordance 0.52); it is shortest-next-call-first, which is what matters for programs that alternate GPU phases with tool waits. It also runs `sprint2`, not `horizon` (confound) |
| **Bug 3 is not independent.** horizon = priority-weighted exchange: pays when ranks are informative (Llama dr nooff, concordance 0.80: -40.4% vs telescope -30.9%), random holds when not (multiwave, concordance 0.50: gated 81% of steps, median pause 917 s; telescope -26.9% vs -14.6%) | the clamp feeds both rules |

### Simulator (`analysis/program_sim.py`, `analysis/program_sim_batch.py`, `analysis/v8_report.py`)

Replays each recorded run's DAGs (fcfs arm) at their recorded arrival times through one vLLM-like engine running the
DEPLOYED decision code (v7 predictors + `gate_decision` + `order_waiting`; v8 = `engine_hook/v8_core.py`).
Fidelity work that mattered (each verified against the real engine logs / vLLM 0.30 source):
- decode step pays `per_kv x` running context tokens (KV streamed from HBM: Qwen TP2 1.07e-7 s, Llama TP1 1.7e-7 s);
  prefill chunks pay attention to their position, `pf_a * c + pf_q * c * (pos + c/2)` (fit on the 2k-32k probe);
- admission only if the whole uncached prompt fits (`scheduler_reserve_full_isl=True` default), no admissions in a
  preempting step;
- content-addressed prefix cache as chains (recompute recreates the same entries, no duplicates), only the matched
  root-side prefix is referenced; Qwen3's template rewrites the previous turn (thinking stripped), so reuse ends at
  that turn's prompt (real hit ratio 0.48 at low load, vs ~1.0 for Llama).

Result: fcfs mean JCT within -33%..+43% of real per trace; on the 74 (trace, arm) pairs with a real outcome, sim vs
real %-vs-fcfs Pearson r = 0.68, direction agrees on 64/74 (it exaggerates the v7 gate's harm on Llama mixed).

### v8 (one index, two decisions, conditional residuals)

```
m(a)    = E[Y - a | Y > a]  online product-limit over completed + in-flight (censored) decodes, one pseudo-obs at
          +inf, Pareto(2) tail beyond the data  (m(a) = a once a exceeds all evidence; never "1 token left")
t_d     = base + per_seq * decodes + per_kv * running context tokens
W_P     = sum_{r in flight(P)} remaining_prefill_r * s_per_tok  +  max_r m(a_r) * t_d     (current GPU phase)
order   : waiting queue by sum_r remaining_prefill_r (program-grouped; = W_P's server-time part)
gate    : hold prefill v iff exists program Q != P_v with W_Q < W_v and m(a_d) * t_d < Tp_v for one of Q's decodes
          (sprint2 exchange on W; margin 1 -- no 2x constant)
```
Engine: `AIOLOS_V8=1` in `prio_gate.PrioGateScheduler` (`AIOLOS_V8_RULE=sprint2|horizon|onestep`,
`AIOLOS_STEP_PER_KVTOK_S`); the engine learns output lengths itself from finished requests (aborts ignored) and keeps
each program's previous output length. Client: `--rank-mode v8` sends only `aiolos_prog_id`, `aiolos_new_tokens`,
`aiolos_structured` (no client-side prediction at all). Arms `v8` / `v8_ord` in `cluster/ab_gate_v8.sh`.

### Offline results (22 traces: 18 v7 runs + 4 round-5 Qwen offload anchors; geo-mean of JCT / fcfs)

| arm | mean JCT | worst trace | P95 | note |
|---|---|---|---|---|
| **v8 (`v8s`)** | **-29.7%** | **+1.6%** | -10.3% | beats `prog_gate_ord` on 17/22 (worst gap +2.3 pts), phase order alone on 16/22 |
| `v8h` (horizon on W) | -30.3% | +20.4% (tree) | -4.4% | +10 pts on suite_mixed, blows up tree: aggressive variant only |
| `req_gate_ord` + Bug-1 fix | -27.1% | +8.7% | -6.0% | |
| `prog_gate_ord` + Bug-1 fix | -25.5% | +4.1% | -9.3% | |
| `v8_ord` (phase order only) | -23.5% | +0.4% | -11.2% | |
| `prog_ord_only` (v7) | -19.7% | +0.4% | -9.2% | |
| `req_gate_ord` (v7) | -13.1% | +95.8% | +11.4% | |
| `prog_gate_ord` (v7) | -12.8% | +132.1% | +4.3% | |
| `prog_ord_tele` (v7) | +5.8% | +196.1% | +13.6% | |
| SRPT oracle (order only, true remaining work) | -27.9% | 0.0% | -14.9% | v8's gate beats perfect ordering |

Rejected offline (kept for the record): one-step exchange hold with arrival correction (`hold_decision`: = phase
order alone); KV-pressure admission guard (`kv_admit_wait`: +-7 pts per trace, no net gain); a censoring-aware
future-work term `+ E[R - A | R > A]` in W (-28.3% vs -29.7%, -14 pts on swe_loop where every program is long).

The remaining gap (suite_mixed: v8 -36% vs horizon-on-W -45%) is NOT a KV effect: an expected-growth admission check
(`kv_growth_admits`: admit only if sum of running contexts' expected final size + v fits, using the residuals) removes
96% of preemptions (suite s62 260 -> 10; Llama tree 22 -> 0) with unchanged JCT (-36.4%). horizon wins suite_mixed by
holding heavy deep-research prefills through whole busy periods of light api/pipeline decodes (api -92% vs -73%, dr
+21% vs 0%) -- and the same aggressiveness costs +20% on tree (near-equal priorities). With v7's 2x priority margin
it is a dial, not a fix: suite -42% / tree +6.3% (Qwen), +2.2% (Llama) / multiwave -12.9% vs v8's -36.5% / -0.3% /
+1.6% / -17.6%. v8 (sprint2 on W, margin 1) stays the default; `AIOLOS_V8_RULE=horizon` is the aggressive option.

Reproduce: `python analysis/program_sim_batch.py outputs/branching-workloads-20261210/round7 <out> --runs <v7 dirs>
--arms fcfs,v8s,... --jobs 11` (model / offload read from each run's engine log; `--model qwen --offload 100` for
the round-5 anchors), then `python analysis/v8_report.py <out> ...`. Tests: `TestV8Core`, `TestV8Engine`,
`TestProgramSim` in `tests/branching_workloads_20261210/test_branching_workloads.py`.


## Round 8: waiting-order check, baseline fairness audit, PR #65283, real-GPU v8 queue (2026-12-13)

### Item 1 -- full W_P in the waiting order (offline, 22 traces, geo-mean JCT vs fcfs)

| order (gate = sprint2 on W in all) | mean | worst | P95 | suite_mixed s62 / s61 / tele |
|---|---|---|---|---|
| **sum remaining prefill (v8)** | **-29.7%** | +1.6% | -10.3% | -36.8 / -36.2 / -34.7 |
| full W_P = prefill + max m(a) t_d (`v8sW`) | -28.1% | +1.7% | -11.1% | -26.6 / -29.3 / -26.9 |
| per-request W, no grouping (`v8sWr`) | -23.3% | +3.9% | -7.3% | -19.7 / -2.2 / -15.9 |
| prefill + m(a) x marginal decode cost (`v8sM`) | -29.8% | +0.7% | -9.6% | -36.9 / -36.3 / -33.6 |
| v8 order, request-level gate priority (`v8sGr`) | -28.6% | +0.5% | -8.4% | -37.0 / -35.7 / -34.7 |
| `req_gate_ord_resid` | -27.1% | +8.7% | -6.0% | -42.3 / -37.8 / -45.3 |

The decode term HURTS when charged at step latency: m(0) x t_d (~100 tokens x 50 ms = 5 s) swamps prefill
differences (5k tokens = 0.4 s) with output-length noise, while decodes do not take the shared prefill budget
(continuous batching). Charged at its marginal server cost (per_seq + per_kv x ctx per token) it is neutral. Neither
the order's decode term nor gate-level grouping explains the suite_mixed gap: per class it is pipeline (-37% vs -19%
on s62): request-level order lets a pipeline's parallel section writers pass larger swe/dr calls one by one, whereas
the program-summed index (the mean-JCT exchange quantity for a shared prefill budget) queues the wave as a whole.
v8 keeps the prefill-sum order (cleanest; v8sM is not better on every trace).

### Item 2 -- why we beat each baseline

| baseline | finding | attribution |
|---|---|---|
| Autellix | Offline: Q0 in {1, 4, 16} x displacement on/off all -7.2..-7.6% (22 traces). Real logs: computed tokens +260% on Llama suite_mixed come with swe_loop +122% while preemptions FELL (28 -> 14): LAS demotes long-running programs, whose cached prefixes (GPU + CPU tier) are evicted before reuse. api_agent +14..+44%: "model time" charges each step's wall time to every call in it, so light calls co-batched with heavy prefills accrue service and are demoted. Displacement preemptions matter only on tree (0 -> 145) and pipeline (0 -> 90). | mechanism (LAS ordering + no prefill/decode gating), not tuning. Sim fidelity for Autellix is weak (dr s33 sim -41% vs real +6%); real-GPU `autellix_nopreempt` / `autellix_q16` queued. |
| MARS (`mars_w256`) | JCT minus admission wait vs fcfs: mixed (5 runs) -12.5..+2.3% -> the mixed regression is admission throttling; Llama dr nooff +66% with preemptions 13 -> ~700 and pipeline r012 +25.6% (no admission wait) -> engine side; suite_mixed -40..-47% -> MARS's engine MLFQ is strong there. | both components, workload-dependent; `mars_engine_only` queued on dr s44, suite s62, Llama dr nooff. |
| vLLM PR #65283 | Request-level priority feed (predicted work, ms) is its strongest feed: N=16 -13.5% (PLAS feed -4.7%); N=64 +23%, N=inf +115%. Blows up where high-priority first tokens arrive back to back: Llama tree +89%, tree +42%, swe_loop +16% (the PR author notes "lower-priority prefill makes no progress while higher-priority requests' first tokens are due back to back"). | mechanism (unconditional hold for every higher-priority request's first N tokens, no program structure, no exchange test). |
| vLLM PR #66927 | `--enable-prefill-hold` is DP+EP only: docs "non-DP EngineCore is untouched", validation requires `--data-parallel-size > 1` on a MoE model; priority-blind. | inapplicable to a single replica (not re-implemented). |

### Real-GPU v8 verification queue (`/home/lhy/branching/code_v8`, `cluster/ab_gate_v8.sh`)

Staged identically on asus01-04 (checksums verified, imports against each node's vLLM; 85 tests pass on asus04
with vLLM 0.30, no skips). Chains wait for the active v7 chain PID, then run the foreign-GPU guard before each trace.
Outputs: `/home/lhy/branching/ab/v8r_*`.

| node | after v7 chain | traces (arms) |
|---|---|---|
| asus01 (Qwen TP2) | 3725138 | dr s44 offload 100 (fcfs v8 v8_ord req_gate_ord_resid pr65283_n16 mars_engine_only); swe_loop s61 (5 core); dr_multiwave s61 (5 core) |
| asus02 (Qwen TP2) | 1548564 | suite_mixed s62 (5 core + mars_engine_only + autellix_nopreempt) |
| asus04 GPU1 (Llama) | 835823 | mixed s22 offload 50 (5 core); tree_lock s61 (5 core + autellix_nopreempt + autellix_q16) |
| asus04 GPU0 (Llama) | 835822 | mixed s22 nooff (5 core); dr s44 nooff (fcfs v8 mars_engine_only) |

5 core arms = fcfs, v8, v8_ord, req_gate_ord_resid, pr65283_n16.

## Round 9: Wave-1 real-GPU diagnosis (2026-12-14)

- Simulator bug fixed: `load_programs` read `new_tokens or prompt_tokens`, so the 6-21% of calls with a recorded
  `new_tokens = 0` (prompt extends a cached prefix) were replayed as full-prompt prefills in every arm and ranked as
  heavy by request-level priority feeds. Also: PR #65283 priorities are now quantised like the deployed client
  (`int(round(rank * 1000))`). Corrected 22-trace geo-means: v8 -22.9% (worst +3.0%), horizon-on-W -24.2% (worst
  +21.8%, tree), req_gate_ord_resid -21.1%, pr65283_n16 -10.4% (worst +72%), v7 prog_gate_ord -5.1%, SRPT oracle -23.1%.
- The simulator remains unreliable for hold-intensive policies: on the real Llama tree trace it predicts
  pr65283_n16 +65% vs real -6.6% although priorities (median rank 3.40 vs 3.25 for 1-4k calls) and inter-token latency
  (57 vs 64 ms) match; held 1-4k calls wait ~95 s in the sim vs ~6 s on the GPU. Hold-rule decisions need real A/B.
- Real suite_mixed s62: pr65283_n16's lead over v8 (-40.7% vs -35.3%) is entirely small calls (<1k new tokens) in
  every class (api 2.1 s vs 7.3 s, swe 6.9 vs 10.7, dr 11.1 vs 18.4, pipeline 18.7 vs 33.1); req_gate_ord_resid with
  the same request-level order stays at v8's level (api 8.2 s): the hold, not the order, makes the difference. v8's
  sprint2 test (m(a) t_d < Tp_v) never fires for ~1.4 s api decodes against 0.1-0.25 s uncached swe prefills; the
  cumulative-backlog exchange reduces exactly to the horizon test on W (`AIOLOS_V8_RULE=horizon`), which needs a real
  A/B (sim tree penalty not trustworthy).
- Real fairness arms: mars_engine_only dr s44 +24.9% (DR +41%, P99 +49.9%) / suite s62 -41.1% (P95 0.0%, makespan
  +10.1%); autellix_nopreempt suite s62 -18.4% (P50 +12.2%) vs v7 autellix -13.8%.


## Round 10: consolidated real-GPU matrix (code_v8, vLLM 0.30 AsyncScheduler, 2026-12-14)

Built by `python analysis/build_v8_tables.py outputs/v8_tables <run dirs>` (per-run `full_report.py` JSON in
`outputs/v8_tables/runs/`, matrix in `outputs/v8_tables/matrix.{md,json}`). Every cell is % mean program JCT vs the
SAME run's fcfs (paired programs; [95% bootstrap CI] for v8), then P95 / P99. `v8_horizon` = the v8h_* run of the same
trace (`AIOLOS_V8_RULE=horizon`, its own fcfs). Completed arms only; running chains will add v8h on Qwen suite /
swe / dr / dr nooff / tree / pipeline and Llama dr nooff / swe / pipeline, and finish Llama suite / longctx /
dr_multiwave / dr s33,s55.

| trace | model | KV | fcfs mean | v8_sprint2 | v8_horizon | v8_ord | req_gate_ord_resid | pr65283_n16 | mars_engine_only | autellix_nopreempt | autellix_q16 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llama8b_longctx_s61 | llama8b | offload | 2094.2 s | -10.5% [-30,+5]<br>P95 -36 / P99 -36 |  |  |  |  |  |  |  |
| llama8b_mixed_s22 | llama8b | offload | 179.0 s | -11.8% [-18,-5]<br>P95 +22 / P99 +28 |  | -1.4% [-8,+6]<br>P95 +15 / P99 +23 | -13.2%<br>P95 +18 / P99 +70 | -14.9%<br>P95 +24 / P99 +26 |  |  |  |
| llama8b_suite_mixed_s61 | llama8b | offload | 1307.3 s | -29.1% [-38,-20]<br>P95 -9 / P99 -5 | -51.9% [-61,-44]<br>P95 -27 / P99 -11 | -29.4% [-36,-23]<br>P95 -11 / P99 -7 | -23.8%<br>P95 +2 / P99 +30 |  |  |  |  |
| llama8b_tree_lock_s61 | llama8b | offload | 319.4 s | -6.7% [-12,-2]<br>P95 -10 / P99 -1 | -12.1% [-22,-1]<br>P95 -10 / P99 -2 | +1.9% [-5,+10]<br>P95 +1 / P99 +0 | -6.4%<br>P95 -9 / P99 +0 | -6.6%<br>P95 +8 / P99 +8 |  | +6.1%<br>P95 +6 / P99 +3 | +11.6%<br>P95 +8 / P99 +7 |
| llama8b_drlock_s44_nooff | llama8b | tight (no offload) | 352.3 s | -35.4% [-43,-28]<br>P95 -29 / P99 -33 |  |  |  |  | +72.2%<br>P95 +87 / P99 +76 |  |  |
| llama8b_mixed_s22_nooff | llama8b | tight (no offload) | 211.0 s | -35.4% [-40,-30]<br>P95 -21 / P99 -15 |  | -10.8% [-18,-2]<br>P95 -3 / P99 +36 | -33.3%<br>P95 -16 / P99 -14 | -30.9%<br>P95 -12 / P99 -13 | +22.7%<br>P95 +24 / P99 +10 |  |  |
| dr_multiwave_s61 | qwen3-30b-a3b | offload | 2222.9 s | -20.4% [-27,-14]<br>P95 -3 / P99 +8 |  | -23.2% [-31,-15]<br>P95 -2 / P99 -2 | -15.9%<br>P95 -12 / P99 -5 | -14.4%<br>P95 +4 / P99 +2 |  |  |  |
| drlock_s44 | qwen3-30b-a3b | offload | 251.4 s | -28.2% [-34,-22]<br>P95 -30 / P99 -30 |  | -19.9% [-26,-12]<br>P95 -32 / P99 -10 | -13.2%<br>P95 -10 / P99 +17 | -20.9%<br>P95 +7 / P99 +15 | +24.9%<br>P95 +35 / P99 +50 |  |  |
| suite_mixed_s62 | qwen3-30b-a3b | offload | 905.0 s | -35.1% [-40,-30]<br>P95 -11 / P99 -13 |  | -32.2% [-37,-27]<br>P95 -5 / P99 -6 | -33.1%<br>P95 -16 / P99 -9 | -40.4%<br>P95 -1 / P99 -0 | -41.1%<br>P95 -0 / P99 +3 | -18.7%<br>P95 -8 / P99 -8 |  |
| swe_loop_s61 | qwen3-30b-a3b | offload | 1208.2 s | -6.2% [-12,-1]<br>P95 -6 / P99 -9 |  | -4.5% [-11,+1]<br>P95 -4 / P99 +5 | -9.7%<br>P95 +2 / P99 +17 | +28.0%<br>P95 +29 / P99 +22 |  |  |  |
| tree_lock_s61 | qwen3-30b-a3b | offload | 176.8 s | -1.1% [-3,+1]<br>P95 -2 / P99 +3 |  | -1.5% [-3,-0]<br>P95 -2 / P99 -0 | -3.3%<br>P95 -3 / P99 +3 | +9.0%<br>P95 +11 / P99 +11 |  |  |  |
| drlock_s44_nooff | qwen3-30b-a3b | tight (no offload) | 294.9 s | -45.9% [-54,-37]<br>P95 -47 / P99 -14 |  | -27.4% [-34,-19]<br>P95 -31 / P99 -22 | -30.8%<br>P95 -15 / P99 +2 | -30.5%<br>P95 -10 / P99 +0 | +54.8%<br>P95 +69 / P99 +81 |  |  |
| mixed_s33_nooff | qwen3-30b-a3b | tight (no offload) | 162.1 s | -28.1% [-32,-24]<br>P95 -7 / P99 -10 |  | -7.5% [-10,-6]<br>P95 -0 / P99 -6 | -28.1%<br>P95 -7 / P99 -10 | -29.6%<br>P95 -4 / P99 -11 |  |  |  |

### horizon vs sprint2 (same trace, same seed; telemetry from engine logs and Prometheus)

| | Llama suite_mixed s61: sprint2 / horizon | Llama tree_lock s61: sprint2 / horizon |
|---|---|---|
| mean JCT vs fcfs | -29.1% / **-51.9%** | -6.7% / **-12.1%** |
| steps with a held prefill | 43% / 54% | 7% / 46% |
| computed prompt tokens vs fcfs | -12% / **-39%** (5.67 -> 3.44 M) | -2% / -6% |
| GPU prefix-cache hits | 25.2 -> 28.5 M / 25.3 -> **31.0 M** | 1.75 -> 1.91 / 1.78 -> 2.01 M |
| CPU-tier loads / store bytes | 28.8 -> 26.2 M, 691 -> 615 GB / 28.3 -> 24.7 M, **744 -> 454 GB** | 0.41 -> 0.22 / 0.29 -> 0.06 M |
| small calls (< 1k new tokens) | api 21.6 -> 6.9 s, dr 104 -> 56, pipe 28 -> **54**, swe 29 -> 18 / api 23.1 -> 4.1, dr 114 -> 15, pipe 83 -> 11, swe 32 -> 15 | 11.6 -> 8.4 s / 9.9 -> **3.6 s** |
| large calls (>= 1k) | pipe 405 -> 300, swe 77 -> **92** / pipe 464 -> 214, swe 92 -> 63 | 43 -> 41 / 48 -> 48 |
| program pause p50 / p95 / max (s) | 60 / 774 / 1855 / 130 / 1291 / 1920 | 19 / 187 / 261 / 18 / 528 / 800 |
| engine steps | 36,194 / 34,028 | 30,084 / 23,492 |

Mechanism: sprint2 (hold v iff a higher-priority decode ends before v's own prefill, m(a) t_d < Tp_v) almost never
fires for short decodes (~1-1.5 s) against 1-4k-token uncached prefills (0.15-0.6 s); horizon counts how MANY
higher-priority programs would be inflated (units x Tp > Td_k), which is the cumulative-backlog exchange. Holding
lower-priority prefills while many short decodes finish (1) removes prefill-decode co-scheduling for the critical-path
calls (tree TPOT -57.5%, P50 -35.6%) and (2) under offload keeps the high-priority programs' prefixes resident: fewer
concurrent new prefills allocate KV, so loop programs' contexts are re-used from GPU (+5.8 M GPU hits) instead of being
evicted, stored to CPU and reloaded or recomputed (CPU store bytes -39%, computed -39%). program_sim.py missed it
(+21.8% / +12.5% sim vs -12.1% real on tree): its additive step model under-prices mixed prefill+decode steps (real
fcfs ITL 182-200 ms vs sim 145 ms while decode-only steps match, 64 vs 57 ms) and over-prices held-request waits
(Round 9) -- three independent misses on hold-heavy policies, so hold rules are decided on real GPU only.

### Baseline attribution (real GPU)
- vLLM PR #65283 (`pr65283_n16`, request-level priority feed, its strongest offline): strong mean on suite_mixed
  (-40.4%) and mixed nooff (-29.6%), but tail-unsafe: dr s44 P95 +7 / P99 +15, Llama mixed P95 +24, Qwen tree +9.0%
  (P99 +11), Qwen swe_loop +28.0% (P95 +29).
- MARS engine side only (`mars_engine_only`): dr s44 +24.9%, dr s44 nooff +54.8%, Llama dr nooff +72.2%, Llama mixed
  nooff +22.7% (cache -23.5%) -- the dr / tight-KV regressions are its MLFQ engine side, not admission; strong only on
  suite_mixed (-41.1%, P95 0.0, makespan +10.1%).
- Autellix without displacement: suite -18.7% (P50 +12.2%, api +25.7%), Llama tree +6.1%; with Q0 = 16 s +11.6%:
  displacement and quantum are not the reason it loses (LAS ordering + no prefill/decode exchange).
- PR #66927: DP+EP only (not applicable to one replica).

## Round 11: horizon becomes the default (2026-12-14)

**Decision.** `AIOLOS_V8_RULE` now defaults to `horizon` in `engine_hook/prio_gate.py` and `cluster/ab_gate_v8.sh`
(new arm `v8_sprint2` = the conservative round 8-10 rule). Local only: the cluster's `code_v8` is unchanged while
chains run (its v8h runs set `AIOLOS_V8_RULE=horizon` explicitly). Tests: `test_default_rule_is_horizon`,
`test_horizon_holds_for_a_backlog_of_short_decodes`, `test_sprint2_does_not_hold_when_each_decode_outlasts_the_prefill`,
overrun test split by rule (89 tests pass).

**Real GPU, horizon vs sprint2 (same trace/seed):** Qwen suite s62 -51.7 vs -35.1; Qwen swe s61 -11.2 vs -6.2
(runaway-clean -13.1 vs -6.5, P95 -1); Qwen dr s44 -35.8 vs -28.2; Llama suite s61 -51.9 vs -30.4; Llama tree -12.1 vs
-6.7; Llama dr s44 tight-KV -43.3 vs -35.4. Llama swe s61 -42.8% is confounded by runaway generation (fcfs 48 vs 14
calls at the 4,096-token cap; clean -37.5% on n=5).

**Mechanism (telemetry, `outputs/v8_tables/telemetry.md`):** MoE suite HBM hit share 48.7% -> 77.7% (+19.4 M tokens),
PCIe CPU->GPU load 2.64 -> 0.95 TB, async CPU-lookup stall 1547 -> 338 s (sprint2: 3619 s); MoE swe 65.9% -> 78.4%,
load 3.37 -> 2.01 TB; Dense dr tight-KV 10.5% -> 32.3%, preemptions 3 -> 1; Dense tree (KV-light): TPOT -57.5%, small
calls 9.9 -> 3.6 s, computed flat.

**Costs:** longer pauses (MoE suite pause p95 1389 s vs 659 s, max 1671 s); MoE dr s44 P99 -3.1% (sprint2 -29.5%) from
three mid-run deep_research programs ~1.9x slower than fcfs; worst per-program slowdown 9.4x (Llama suite) and 21x (one
Llama tree program) vs 5.8x / 3.2x for sprint2. No starvation to non-completion; mean JCT is the target metric.

**Methodology fix:** `analysis/build_v8_tables.py` now reports capped-call counts per arm and a paired runaway-clean
mean. Llama longctx's arm ranking (req_gate_ord_resid -17.0 vs sprint2 -10.5) tracks capped calls (fcfs 43, v8 28,
req 4); on clean programs all arms are within -6..0% and no gate fired (gated 0.00): no scheduling headroom at this
load.

Paper tables and freeze checklist: `outputs/v8_tables/paper_eval_blueprint.md`.

## Round 12: tight-KV / tree / pipeline / longctx results, runaway correction, pause budget (2026-12-15)

- Matrix builder now keeps every baseline arm of `v8h_*` sessions (Wave 4 runs carry full baseline sets): `column()`
  / `assign()` in `analysis/build_v8_tables.py` (v8r session wins shared arms; v8h fills the rest, marked &sect;),
  tests `TestBuildV8Tables`.
- New horizon cells: Qwen dr s44 tight -48.0% (0 programs > 1.02x slower), Qwen tree +3.1% [-6,+15], Qwen pipeline
  r012 +1.7% [-2,+6], Llama mixed s22 -25.0% (clean -22.1), Llama mixed s22 tight -37.7% (clean -34.6), Llama
  pipeline +7.9% (clean +5.8; 23 vs 12 capped calls; one transient `Connection reset by peer`), Llama longctx (gate
  0.09% of steps). New sprint2 cells: Llama swe_loop -29.2%, Llama dr s33 -47.4%, Qwen pipeline r012 -5.9%.
- **Correction:** runaway decodes congest the engine, so the same trace's fcfs varies up to 38% across sessions.
  Llama swe_loop horizon is 1363 s vs sprint2 1223 s in absolute JCT (the -42.8% was vs an fcfs with 48 capped
  calls); Llama longctx horizon 1924 s vs sprint2 1874 s (the -33.6% likewise). Neither is a horizon win.
- Mechanism: effect = gated share x value of a hold. Heterogeneous / tight-KV mixes gate 54-78% of steps (decode
  unblocking + HBM residency); homogeneous MoE tree gates 62% but at an 8.8 ms step the swap among near-equal
  programs is a wash (TPOT -69%, TTFT +172%); pipelines and longctx gate 0-6%, so horizon is neutral there.
- `AIOLOS_PAUSE_BUDGET=1` now also applies to the v8 path (it was a no-op), new arm `v8_budget`; local only.
- Blueprint (tables, synthesis, checklist, 3 recommended Wave-4 additions): `outputs/v8_tables/paper_eval_blueprint.md`.

## Round 13: multiwave / tight-KV results, survivorship audit, figures (2026-12-15)

- New: Qwen dr_multiwave horizon -22.8% (v8_ord -23.2%, sprint2 -20.4% with P99 +7.8% -> horizon P99 -7.6%; HBM hit
  16.9 -> 41.3%); Qwen mixed s33 tight horizon -26.9% (not best: pr65283 -29.6, sprint2 -28.1, CIs overlap); Llama dr
  s33 sprint2 -48.2% (pr65283 -20.3, req_gate -18.4); Llama suite r006 (low load) horizon -37.6% vs v8_ord -43.1%;
  Llama swe_loop sprint2 -29.2%, req_gate -21.8%.
- Survivorship: Llama suite tight-KV is an overload regime (fcfs completes 51/80; all failures are 3600-s client
  timeouts). Horizon completes 68/80 (10/18 DR vs 6/18 for req_gate); req_gate's survivor-only lead (-54.2 vs -51.4)
  and its low computed tokens come from abandoned heavy programs; counting failures as never completed, horizon leads
  -43.5 vs -38.8. `build_v8_tables.py` now annotates ok/N in every cell of a trace where any arm completes < 95% or
  completed counts differ by >= 3 (`survivorship_flag`, `completion`; tests in `TestBuildV8Tables`).
- Telemetry: `outputs/v8_tables/telemetry_pairs.txt` lists every pair; `telemetry.md` now has 19 traces.
- Figures: `analysis/plot_v8_figures.py` -> `outputs/v8_tables/figures/fig1..fig5.{pdf,png}` (matplotlib in the
  isolated venv `~/.venvs/aiolos-plot`; validated categorical palette, fixed color per method).

## Round 14: tight-KV and load curve, PR #65283 overload forensics (2026-12-15)

- New: Qwen suite_mixed tight-KV horizon -63.2% (118/120 ok, computed 29.9 -> 19.0 M); Llama suite load curve
  0.06 / 0.10 / 0.14 = -37.6 / -51.9 / -59.8% (horizon's edge grows with load); Llama dr s44 offload horizon -26.2%
  (req_gate -8.4); PR #65283 on Llama swe_loop +21.7% (clean +6.0%, runaway imbalance 16/23).
- Llama suite tight-KV is an overload regime (fcfs completes 51/80) where PR #65283 wins (78/80, -78.9% on the 43
  common programs). Telemetry: reusable-prefix hit ratio swe 0.85 vs 0.56 (horizon), api 0.89 vs 0.50; computed 11.9
  vs 21.0 M; waiting queue 74 vs 34. It holds all lower-priority prefills behind continuation calls, which keeps loop
  prefixes resident. Horizon has no KV term (`gate_decision(..., kv_usage=1.0, kv_min=0)` in the v8 path), so in
  no-offload overload it admits cold prefills that evict live prefixes. Not fixed yet; see recommendation in the
  blueprint.

## Round 15: Price 2 -- HBM prefix residency (`v8_kv`, opt-in) (2026-12-15)

**Forensics (Qwen suite_mixed s62, no offload; 111 common programs):** PR #65283 -72.6% (computed 8.0 M) vs v8 -66.5%
(computed 19.0 M). 10.25 of the 10.49 M extra computed tokens (98%) are swe_loop prefixes: reusable-prefix hit 0.96
(PR) vs 0.77 (v8). PR #65283 runs ~14 sequences (v8 21), active-block KV mean 46% / p95 86% / 0 preemptions vs v8
59% / 99% / 14: the unused ~half of HBM is where the swe programs' 12-37k-token prefixes survive their tool calls.
v8 wins deep_research (-80.1 vs -66.8). vLLM 0.30 source (read-only, asus01): `BlockPool.get_usage()` =
1 - free/total and released blocks join the free queue with their hash ("last-resort eviction candidates ... count as
free"); `get_new_blocks` pops the queue head and evicts the hash. So `kv_cache_usage_perc` counts only blocks of
running requests and says nothing about warm prefixes -- `kv_admit_wait` (kv_usage-based) is structurally late.

**Price 2 (`v8_core.kv_residency_holds`, `prio_gate._kv_price`, `AIOLOS_V8_KV=1`, arm `v8_kv`):**
```
truly_free = free_blocks * block_size - sum_{P idle, live} warm_P        (warm_P: last context, max over fork siblings)
cold request w (need = uncached prompt + m_out(0)) with need > truly_free evicts oldest-idle warm prefixes E
hold w  iff  s_per_tok * sum_{P in E} warm_P  >  max_{P in E} t_return_P          (program-seconds, like horizon)
t_return_P = 0 if P already has a waiting request, else KM residual of observed tool gaps at P's idle age
```
No tuned constants. Dormant when a CPU tier exists (`Scheduler.connector` is set: eviction = reload), when w fits in
truly free HBM, when nothing runs, and for the head of the waiting order. w's own program (fork siblings) is never a
victim. Long-idle programs lose protection by themselves (Lindy: t_return grows with idle age); programs the client
reports finished (`--send-finished`, only in the v8_kv arm) are released immediately; predicted-evicted programs leave
the table. Default `v8` is unchanged (flag off: same code path; test `test_flag_off_is_plain_v8`). vLLM attribute
names verified on asus01 (`connector`, `block_size`, `kv_cache_manager.block_pool.get_num_free_blocks`,
`Request.num_tokens`). Tests: `TestKvResidency` (6), `TestV8KvEngine` (5); 107 pass.

## Round 16: Price 2 audit -- ski-rental admission (`v8_kv`, still opt-in) (2026-12-15)

Three defects in the round-15 Price 2 were fixed (default `v8` untouched: the flag-off branch of `_v8_prepare` is the
same `_v8_horizon` call; `test_flag_off_is_plain_v8`):
1. **Stale order.** `_kv_price` got `wait` built before `order_waiting` re-sorted `self.waiting`; it now receives the
   views re-sorted by their post-sort position (= vLLM's admission order). Test `test_price2_sees_post_sort_admission_order`.
2. **Head leak.** The `i > 0` exemption let the head of the queue evict one warm prefix per step; removed (the
   deadlock guard is "nothing running -> no hold", not queue position). Test `test_head_of_queue_cold_request_is_held_too`.
3. **Units / externality / pinning.** `s_per_tok * warm` (recompute seconds) was compared with `t_return` (seconds
   until the victim returns), which is not a cost. HBM space is freed only when a program ends or a prefix is evicted,
   so the decision is an online ski rental. A returning request (its program has a warm prefix) pins that prefix: the
   program leaves the victim pool and `truly_free` drops only by the request's uncached need (`_cached_tokens` is
   already subtracted in `remaining_prefill`).

```
truly_free = free_blocks*block_size - sum_{P idle, live} warm_P
for w in admission order (not held by Price 1):
    if prog(w) in pool: pool -= prog(w)                                   # returning: prefix pinned
    need_w = uncached prompt + m_out(0)
    if need_w <= truly_free: admit, truly_free -= need_w; continue
    E = oldest-idle prefix of pool covering need_w - truly_free            (none suffices -> no hold)
    buy_w  = s_per_tok * sum_{P in E} warm_P * (1 + n_active_units)        # recompute x everyone it delays
    rent_w = now - first_hold_time(w)
    hold w iff rent_w < buy_w ; else admit, pool -= E, truly_free += sum_E warm - need_w
```
Deterministic ski rental: 2-competitive against an offline oracle that knows when a program will end, no tuned
constants, no priors (`s_per_tok` is the measured calibration). **Deadlock-free**: no hold when nothing runs, and a
held request does not consume HBM. **Starvation-free**: rent grows 1 s/s and buy <= s_per_tok * HBM_tokens *
(1 + n_active) is bounded, so every held w is admitted within that bound (Price-1 holds do not reset the clock).
**Dormant** (zero holds) when `Scheduler.connector` is set (CPU tier).

Real numbers (Qwen suite_mixed s62 tight-KV, asus01, read-only): s_per_tok 8.33e-5; HBM 264,368 tokens; swe_loop
context p50 14.7k / p90 20.3k / max ~40k (recompute 1.2-1.7 s per prefix); swe idle gaps p50 0.4 s / p90 2.0 s.
Calibrated test `test_calibrated_qwen_tight_kv_scenario`: 15 running calls (110k), 8 tool-waiting swe programs (15k
each), 25 active programs, 30 ms steps: a cold 40k DR call is held (also at index 0) for 32.5 s = buy, then evicts
exactly one (oldest) swe prefix; a returning 600-token swe turn passes every step; a program ending lets the 40k call
in with no eviction; with a CPU tier: zero holds. Tests: TestKvResidency 7, TestV8KvEngine 6; full suite green.

Known approximation: vLLM evicts in free-queue (LRU) order and does not know which programs are waiting; Price 2
ranks returning programs last, so its victim *names* can differ from vLLM's, but the evicted *token count* (what buy
charges) is the same.

New results: Qwen suite_mixed s62 tight-KV `mars_engine_only` -38.8% (P95 +41 / P99 +38; ok 119/120) -- below v8
(-66.5%) and PR #65283 (-72.6%) in the same session. Llama dr_multiwave s61 horizon -36.5% (P95 -18 / P99 -15, 25/25;
round-12 session: sprint2 -35.6%, v8_ord -39.2%). Llama drlock_s33 tight-KV is still running on asus03 (fcfs done).

## Round 17: Wave-4 multi-seed / MoE load-curve harvest, same-session table, figure upgrades (2026-12-15)

**Sync (read-only `lab-ssh get`, finished arms only = `metrics-<arm>-after.prom` present):** asus01
`v8h_suite_mixed_s62_r015` (4/4), `_r045` (fcfs, v8, req; pr65283 still running); asus03
`v8h_llama8b_suite_mixed_s62` (5/5), `v8h_llama8b_drlock_s33_nooff` (4/4), `v8h_llama8b_drlock_s55_nooff` (fcfs, v8;
req running), `v8h_llama8b_suite_mixed_s61_nooff` re-checked (6/6, already local); asus04 `v8h_llama8b_pipeline_s62`,
`_swe_loop_s62`, `_drlock_s55` (4/4 each), `_drlock_s33`, `_drlock_s44` (4/4, refreshed). `_suite_mixed_s61_off20`
has only fcfs (skipped). New local dirs: `outputs/branching-workloads-20261210/round17/`. Tables: 50 run dirs, 31
matrix traces, 50 sessions.

**New table `sessions.{md,json}`** (`build_v8_tables.session_table`): every arm of every run vs that run's own fcfs,
no cross-session mixing. The matrix is unchanged (byte-identical rebuild); it still prefers v8r baselines, so e.g.
Dense drlock s33 PR #65283 is -20.3% in the matrix (v8r session) and -12.6% in the v8h session. Paper head-to-head
claims use `sessions.md`. `v8_telemetry.py` now also reports same-session baseline arms (`baselines` key).

**Audit 1 -- homogeneous pipeline (Dense s62: v8 +0.5% [-5,+7], 50/50).** Not a harm signal:
- runaway: capped calls fcfs 15 / v8 11; clean (no capped call in either arm, n=37) +2.1%;
- paired per-program: 25 better / 25 worse, median -1.6 s, mean +3.7 s on 734 s; P99 -4%, makespan -2.9%;
- holds were rare and zero-sum: 727 of 26,917 steps gated (2.7%), 42 requests, 15 of 50 programs paused, 157 s total
  program pause (p50 3.6 s, two programs ~46-48 s);
- "cache-hit -12%" is lower prompt volume, not recompute: computed prompt tokens are identical (3.35 M vs 3.35 M);
  total prompt tokens 4.82 vs 5.03 M because v8's run generated fewer runaway outputs (0.433 vs 0.458 M output tokens)
  that later stages re-read;
- TTFT +76% (3.46 -> 6.09 s; P95 22 -> 29 s): v8 had 35 preemptions vs 15 and 680 s vs 189 s of async CPU-tier
  lookup stall, plus the held requests. fcfs TTFT alone ranges 3.5-8.5 s across pipeline sessions (s61 v8h 8.5 s).
  Two seeds: s61 +7.9% [-3,+23] (runaway-confounded, clean +5.8%), s62 +0.5% [-5,+7]: both CIs include 0.

**Audit 2 -- tight-KV split (gap = v8 - PR #65283 in points of fcfs mean JCT, paired over all three arms):**

| session | gap | by class (pts) | computed M (fcfs / v8 / PR) | HBM hit share v8 / PR | v8 gated steps |
|---|---|---|---|---|---|
| Dense drlock s33 tight-KV (n=99) | **-33.3** (v8 better) | deep_research -33.2, tool_caller -0.1 | 18.1 / 14.4 / 14.0 | 0.25 / 0.28 | 67% |
| Dense drlock s33 offload (n=100) | -36.8 | deep_research -33.9, tool_caller -2.8 | 17.1 / 12.9 / 13.0 | 0.25 / 0.27 | 68% |
| MoE suite_mixed s62 tight-KV (n=118) | **+7.3** (PR better) | swe_loop +6.2, pipeline +1.6, api +0.5, DR -1.0 | 29.9 / 19.0 / 8.0 | 0.71 / 0.88 | 45% |
| Dense suite_mixed s61 tight-KV (n=47, fcfs 51/80 ok) | +25.1 | api_agent +15.2, swe_loop +8.9 | 27.2 / 21.0 / 11.9 | 0.53 / 0.80 | 46% |

On DR fork-join v8 and PR compute the same tokens and hit the cache equally, and the gap is the same with and without
a CPU tier: the win is Price 1 (holding fork/synthesis prefills behind decoders that are about to finish,
P/D interference), not KV. On the swe-heavy suites the gap is almost entirely the multi-turn classes and PR computes
2.4x (MoE) / 1.8x (Dense) fewer tokens: Price 2 (warm swe prefixes evicted in HBM). Same tight KV, opposite winner,
two different mechanisms; `v8_kv` (Wave 6) is the test of whether the two prices compose. Fairness note: v8's
program pause on Dense drlock tight-KV is large (p95 1,680 s, max 2,125 s) while P99 JCT still improves (-12%).

**Figures (all regenerated):** fig1 31 traces (labels right of the CI); fig2 22 traces; fig3 31 traces, MoE block then
Dense, PR #65283 bars from the same session; fig4 now (a) Dense and (b) MoE load curves side by side (x ticks carry
fcfs mean JCT), (c,d) CPU-tier panels, (e) Dense multi-seed strip (DR offload 3 seeds, DR tight 3 seeds, suite 2, swe 2,
pipeline 2; same-session dots, squares = baseline from another session of the same seed); fig5 adds panel (b) horizon
vs request gate / PR #65283 in 13 same-session v8h sessions. Tests: +2 (`session_table`, `seed_points`); 111 run, 4
skipped under system python (the seed test needs matplotlib and passes in `~/.venvs/aiolos-plot`).

## Round 18: first real-GPU `v8_kv` forensics, Wave-4/5 harvest (2026-12-16)

### `v8c_llama8b_suite_mixed_s61_nooff_r006` (Dense tight-KV, 209,488 HBM tokens, rate 0.06, asus04 g1)

Completion: fcfs 52/80, v8 72/80, v8_kv 71/80 (all failures are client TimeoutError; 7 programs fail in both v8 arms:
5 deep_research + 2 swe_loop; v8 adds 1 swe, v8_kv adds 2 pipeline). pr65283_n16 still running at pull time.

**D. Direct comparison (the 46-program fcfs intersection drops 24 programs both v8 arms finished):**
- paired over the 70 programs ok in both v8 arms: v8_kv vs v8 **-6.4% [-18.5, +4.2]** (n.s.); api_agent -33.0%
  [-50.7, -10.3] (n=43), deep_research -26.6% [-35.2, -16.4] (n=13), **swe_loop +12.1% [-0.6, +24.9]** (n=11);
- censored over all 80 (a failed program's JCT = run end - arrival, a lower bound): v8 2,154 s, v8_kv 2,131 s (tie);
- the round-17 claim "swe -27% vs -43%" is over the <= 7 swe programs fcfs completed.

**What Price 2 did not do -- retain swe prefixes.** Reusable-prefix hit (cached / (prompt - new tokens)) on swe_loop
calls: v8 0.59, v8_kv 0.59. 64% of swe calls of >4k tokens arrive cold in both arms (1,371 / 2,130 vs 1,378 /
2,130). Computed tokens per swe call 8.37k vs 8.46k. The global "computed -24.6% vs -30.8%" is a completion
artifact: v8_kv finished one more swe program (+213 swe calls, +2.0 M tokens).

**What it did instead -- a size-based throttle at saturation.**
- 99.9% of Price-2 request-steps were issued while running requests already held >= 80% of HBM (`kv_usage`; 15,802
  at 80-95%, 10,824 at >= 95%, 23 below 80%). There, free blocks <= 42k tokens (~2 swe prefixes), the warm pool is
  clamped to fit them, `truly_free` is the clamp remainder, and almost every non-tiny waiting request is held:
  26,649 holds over 2,790 hold steps = 9.6 requests per hold step (waiting queue mean 24).
- Engine histograms: queue time per request 57.2 -> 40.5 s, TTFT 60.7 -> 45.5 s, prefill time 2.79 -> 3.33 s,
  ITL 0.313 -> 0.335 s, preemptions 22 -> 14, ticks with `kv_usage` >= 99%: 9 -> 15 (saturation not prevented).
- Small calls benefit (api, DR); swe turns are the largest needs (cold swe turn ~22k tokens) and multi-turn
  programs pay the rent on every turn: swe +12%. Warm swe turns (>= 80% cached) also slow down: mean latency
  14.7 -> 23.0 s (752 calls).

**Hypotheses.**
- **A (`got < short: continue`)**: not the cause of saturation. That branch only fires when need > all clamped free
  space, and then vLLM cannot allocate the request either, so it waits regardless. KV saturation is decode growth
  of the running batch. Side effect: a non-held request's ski-rental clock is popped, so rent restarts from 0 when
  it later becomes holdable -- the round-16 starvation bound holds per hold episode, not per request.
- **B (who was held, who paused)**: by size, not class (no per-class counter exists; inferred from per-call latency).
  `prog_paused_s` max 3,139 s is **Price 1**: Price 2 is 7.7% of held request-steps overall; from stats line 140 to
  180 the max rose 2,489 -> 3,140 s while Price 2 added 435 request-steps and Price 1 53,491. v8 alone reaches 2,162 s.
- **C (stale model)**: Price 2 predicted 33 evictions; reality had >= 1,378 cold swe turns (each one a prefix vLLM
  evicted). > 97% of prefix losses happen outside its model: decode growth of the running batch and LRU eviction
  while a returning request waits in the queue (vLLM pins a prefix only at admission). `--send-finished` is not the
  issue (failed programs are reported too). Buy with n_active ~30: s_per_tok 1.517e-4 x 20k x 31 = 94 s per swe victim;
  cap at 80% KV ~ 1.517e-4 x 42k x 31 = 197 s per hold episode.

**Verdict.** Price 2 as designed models admission-caused eviction; in Dense tight-KV overload eviction is caused by
the running batch's growth and by queue waits, and the swe working set (11-14 swe programs x 15-25k) exceeds HBM.
Its measured effect is a size-based admission throttle (good for small calls, bad for multi-turn swe) with no
retention gain. Not a bug to patch in code_v8c; see the blueprint "Round 18" section for the candidate redesign.

**Where swe prefixes are actually lost (the window Price 2 did not guard).** swe turns pair with the call whose
context they extend (`prefix_of`); warm = >= 80% of the prompt served from HBM at admission. Tool gaps are the same in
every arm (p50 0.5 s, p90 13-15 s), so the difference is made after the returning request reaches the engine:

| session | warm after a < 1 s tool gap: fcfs / v8_ord / req gate / v8 / v8_kv / PR #65283 / MARS | swe turn latency p50 (v8 / PR) |
|---|---|---|
| Dense suite s61 tight-KV r0.10 (round 15) | 25 / 29 / 31 / 34 / - / **82** / 16 % | 31.2 / 9.3 s |
| Dense suite s61 tight-KV r0.06 (v8c) | 28 / - / - / 39 / 38 / (running) / - % | 28.0 / - s |
| MoE suite s62 tight-KV (round 15) | 39 / 38 / 53 / 64 / - / **99** / 31 % | 13.6 / 5.2 s |

A just-released prefix sits at the tail of vLLM's LRU free queue and outlives a 0.5 s tool call; it is evicted
while the returning request waits for admission (vLLM pins a prefix only when the request is scheduled), by the
growth of the running batch and by other admissions. Holds are not the cause (`v8_ord`, no holds, 29% < v8 34%).
PR #65283 retains prefixes because its priority is the call's own appended work, so a returning turn (a few hundred
new tokens) is the top-priority waiter, and its holder rule keeps lower-priority prefills out while that waiter fits
-- the returning request is admitted within seconds. Price 2 instead protected programs idle in a tool call, where
almost nothing is lost, and charged rent to everything else.

### Round 18 sync, s63 audit, tables

Synced read-only (finished arms only): asus04 v8c r006 (fcfs, v8, v8_kv), off20 / off100 (3/3), pipeline ctrl
(4/4); asus01 MoE suite s61 / s63 (4/4), r045 (refresh, pr65283 added), MoE drlock s33 (fcfs, v8, req); asus03 Dense
suite s63 (5/5), tree s62 / s63 (4/4), cadence session (4/4), drlock s55 tight (refresh, 4/4). New dirs in
`round18/`. Tables: 61 sessions, 40 matrix traces; builder now maps `v8b_` / `v8c_` sessions (v8 = horizon), folds
`_cad` / `_ctrl` / `_budget` into the base trace, and adds `cadence_n16` and `fcfs_rep` columns.

**Dense suite s63 (req -53.1% beats v8 -44.3%):** not runaway: capped calls fcfs 19 / v8 19 / req 15; clean in all
five arms (n=63) v8 -52.6% vs req -61.2%. Paired v8 vs req: +18.6% [+9.1, +30.9]. The gap is deep_research +4.6,
swe +2.6, pipeline +1.6 pts; a few DR programs take 3-7x longer under v8 (e.g. 240 s fcfs, 1,175 s v8, 171 s req).
v8's Price-1 statistics on s63 are in line with s61 / s62 (gated 47%, pause max 1,713 s). Conclusion: v8 vs the
request-level gate on Dense suite is seed-dependent (v8 ahead on s62, behind on s63); v8 vs PR #65283 is not (all
three seeds).

**Figures:** fig1 40 traces (bar height scaled to the series count, legend above, cadence and v8_kv shown), fig2 23,
fig3 42 rows, fig4 (a,b) load curves incl. PR #54627 and pause budget at Dense 0.10, (c) the 4-point Dense
CPU-tier curve 0/20/50/100 GiB, (e) 7 multi-seed groups incl. Dense tree x3 and MoE suite x3, fig5 (b) 23
same-session sessions incl. cadence. cadence_n16 / fcfs_rep use composite encodings (Autellix / fcfs hue + hatch and
square / x markers) instead of a ninth hue. Tests: 112 run (4 skipped without matplotlib; those pass in the plot venv).

## Round 19: waiting-queue vs headroom eviction; Price 2' (`v8_kv2`, opt-in, local only) (2026-12-16)

### Forensics (existing real-GPU logs; `python analysis/residency_forensics.py`)

Per returning swe turn (prompt > 4k, `prefix_of` pairing, tool gap < 1 s) the engine's 10 s logger tick at its
arrival gives the active KV (`kv_cache_usage`: running blocks only), queue depth and allocation rate.

| session / arm | running | KV mean | prefill tok/s | decode tok/s | swe returns at KV >= 80% | warm % at KV <50 / 50-80 / 80-95 / >=95 |
|---|---|---|---|---|---|---|
| MoE tight s62 fcfs | 27.9 | 81% | 5,770 | 112 | 86% | 100 / 82 / 33 / 28 |
| MoE v8_ord | 27.8 | 77% | 5,426 | 110 | 90% | 100 / 87 / 36 / 28 |
| MoE v8 | 21.0 | 59% | 3,707 | 163 | 57% | 100 / 95 / 69 / 26 |
| MoE PR #65283 | 15.3 | 49% | 3,250 | 182 | 6% | 99 / 99 / 95 / 76 |
| Dense tight r0.10 v8_ord | 12.8 | 69% | 2,265 | 66 | 90% | 100 / 95 / 13 / 60 |
| Dense r0.10 v8 | 12.6 | 69% | 2,181 | 85 | 83% | 100 / 97 / 18 / 23 |
| Dense r0.10 PR #65283 | 12.7 | 74% | 2,317 | 73 | 55% | 99 / 96 / 75 / 51 |
| Dense r0.06 v8_kv | 13.1 | 66% | 2,263 | 72 | 79% | 100 / 96 / 26 / 15 |

Where each lost prefix died (LRU lifetime at release = free tokens / allocation rate vs the tool gap):

| arm | warm | lost during the tool gap | lost while waiting for admission |
|---|---|---|---|
| MoE fcfs / v8_ord / v8 / PR | 39 / 38 / 64 / 99% | 11 / 8 / 5 / 0% | 50 / 54 / 31 / 1% |
| Dense r0.10 fcfs / v8_ord / v8 / PR | 25 / 29 / 34 / 82% | 2 / 0 / 1 / 0% | 73 / 70 / 65 / 18% |
| Dense r0.06 fcfs / v8 / v8_kv | 28 / 39 / 38% | 3 / 1 / 3% | 70 / 60 / 60% |

1. **Allocation churn is prefill, not decode growth**: 97-98% of block allocations are prompt tokens. Decode growth
   of the running batch (Mechanism 2 as stated) is 2-4% of the churn; `kv_growth_admits` targets the wrong flow.
2. **Below 80% active KV every policy keeps 82-100%** of swe prefixes; the arms differ in how often a returning turn
   meets >= 80% (MoE 86-90% fcfs/v8_ord, 57% v8, 6% PR) **and** in what happens inside the 80-95% band (PR 75-95% vs
   13-69%): both mechanisms are visible, but the loss itself is in the waiting window (5-70x more than in the gap).
3. **Why `v8_ord` loses 62-71% with zero holds**: vLLM 0.30 (source, asus01, read-only) schedules RUNNING before
   WAITING; in-flight cold chunked prefills allocate blocks from the LRU head every step (allocate_slots per chunk;
   `full_sequence_must_fit` is only an admission check); a resident waiter that does not fit stops the waiting loop,
   and WAITING is skipped in any step that preempted. Reordering WAITING cannot stop RUNNING prefills from consuming
   the free queue. PR #65283 also removes lower-priority RUNNING prefills while its top waiter exists.
4. **No concurrency cap is needed**: on Dense, PR retains 82% at the same running count (12.7 vs 12.6) and a higher
   mean KV (74% vs 69%). MoE PR's low KV is the non-thrashing equilibrium (computed 8.0 M vs 19.0 M: less recompute ->
   less prefill churn -> longer LRU life), not a cap.
5. vLLM facts used: `KVCacheBlock.ref_cnt == 0` <=> block in the free queue (`BlockPool.touch`); after `schedule()`,
   `num_computed_tokens` = prefix hit + this step's scheduled tokens (`_update_after_schedule`); the connector lookup
   `get_num_new_matched_tokens` is asynchronous/stateful (may return None), so a CPU-tier-aware variant would perturb
   vLLM's own lookup -- v8_kv2 stays dormant with a connector.

### Price 2' = `v8_core.resident_first_holds` (AIOLOS_V8_KV=2, arm `v8_kv2`)
```
a_w   = resident prefix tokens of waiting w whose blocks have ref_cnt 0           (vLLM prefix lookup + refcounts)
P     = { w waiting : s_per_tok * a_w > step }      ski rental with a one-step rent: pinned or tiny hits are ignored
if P:  P is exempt from Price-1 holds;
       every other prefill -- waiting OR running chunked prefill -- is held while rent_x < buy,
       buy = s_per_tok * sum_P a_w,  rent_x = accrued hold since first held, reset ONLY on admission / prefill done
dormant: connector set (CPU tier); no hold if no decoder runs and no P member fits (no progress source)
```
Zero constants (s_per_tok and the step model are the calibration). Deadlock-free: holds need a progress source (a
running decoder frees blocks, or a P member fits and is admitted). Starvation-free: per request, total Price-2' hold
<= buy <= s_per_tok x HBM tokens (31.8 s Dense, 22 s MoE). Default `v8` and `v8_kv` code paths unchanged.
Diagnostics (`AIOLOS_KV_DIAG=1`, also on plain v8 as arm `v8_diag`, decisions identical): `kv_wait_resident`,
`kv_diag_cached_at_arrival`, `cached_lost_while_waiting`, `kv_diag_lost_admissions`, `kv_diag_*_kv_ge80`, plus
`kv2_*` hold counters (waiting vs running-prefill holds, protected, Price-1 holds lifted, max buy).

### Mechanism check: `analysis/kv_lru_sim.py` (block-level vLLM model, Dense calibration, 3 seeds x 600 s)

| cold rate | policy | retention | KV at swe arrival | computed | preemptions | swe / cold latency | max hold (bound 31.8 s) |
|---|---|---|---|---|---|---|---|
| 0.25/s | v8 (order only) | 0.73 | 0.81 | 3.64 M | 2.7 | 34.3 / 33.6 s | - |
| 0.25/s | **v8_kv2** | **0.91** | 0.81 | 3.61 M | 50.3 | 32.4 / 35.0 s | 9.1 s |
| 0.25/s | holds on waiting only (~v8_kv) | 0.68 | 0.80 | 3.65 M | 4.0 | 35.9 / 36.5 s | 6.4 s |
| 0.25/s | pause running only when P fits | 0.72 | - | 3.65 M | 33.7 | 35.9 / 36.7 s | 4.6 s |
| swe-heavy (24 swe, 0.10/s) | v8 / v8_kv2 | 0.77 / 0.87 | 0.76 / 0.76 | 3.93 / 3.79 M | 1.3 / 49.7 | 45.7 / 42.3 s swe | 11.7 s |

Reads: (i) retention rises +10-24 pts at the same KV level -- no cap; (ii) holding only waiting requests (what
code_v8c's `v8_kv` does) gives nothing -- the model reproduces the real-GPU null result; (iii) the gain comes
precisely from pausing in-flight cold prefills while the protected request cannot fit yet; (iv) it is partly paid
back in preemption recompute (net computed -1 to -4%). The model is milder than the real engine (v8 keeps 68-84% in
the model vs 34-39% on the GPU: no 50-150-deep queues, no Price 1), so magnitudes are not predictions.
Tests: `TestResidentFirst` (6), `TestV8Kv2Engine` (7), `TestKvLruSim` (5); suite 130 run, 4 skipped (matplotlib).

## Round 20: structured-output queue finding, `v8_kv2` gate verdict, tight-KV variance, freeze (2026-12-16)

### Finding: structured-output calls bypass the engine hook (vLLM 0.30, source read-only on asus01)
`Scheduler.add_request -> _enqueue_waiting_request`: a request with `structured_output_request` starts in
`WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` and goes to `self.skipped_waiting`, not `self.waiting`; it stays there until
admitted (`_try_promote_blocked_waiting_request` only flips its status). Under the FCFS policy
`_select_waiting_queue_for_scheduling` returns `self.skipped_waiting or self.waiting`, i.e. structured calls are
admitted **before** anything in `self.waiting`. Our client sends `response_format: json_object` for structured calls:
85% of all calls in the Dense suite (api_agent 812/855, swe_loop 2,045/2,111, deep_research 396/758, pipeline 84/200),
85% on MoE suite s62, and every drlock tool_caller call. Consequences:
- `prio_gate` (v8 phase-index order, Price-1 holds of WAITING requests, v8_kv, v8_kv2, the KV_DIAG counters) acts only
  on unstructured waiting calls (~15%). Holds of RUNNING prefills (Price 1, v8_kv2) apply to every request.
  Measured results stand as measured; their attribution changes: in our engine, structured calls are FCFS and served
  ahead of the governed queue in every FCFS-policy arm (fcfs, v8_ord, req gate, v8, v8_kv, v8_kv2, MARS, Autellix).
- PR #65283 runs with `--scheduling-policy priority`; vLLM then compares the heads of both queues by request priority,
  so PR's priority (small appended work first) also orders the structured queue. This, not a residency mechanism we
  could reproduce in the hook, is the most direct explanation of PR's swe / api advantage on tight KV.
- The `v8d` diagnostics saw 579 / 648 admissions = the unstructured calls (3,924 - 3,337 = 587): their 31.7% / 32.1%
  lost ratio describes deep_research / pipeline calls, not swe turns.

### `v8_kv2` acceptance gate (v8d Dense tight-KV r0.10; PR #65283 arm still running at pull time)
| gate | v8_diag | v8_kv2 | verdict |
|---|---|---|---|
| cached lost while waiting (unstructured calls only) | 31.7% | 32.1% | not halved |
| swe warm after a < 1 s tool gap (jsonl, all calls) | 40% | 34% | no gain |
| preemptions | 24 | 74 (3.1x) | at the limit |
| paired mean JCT, 71 programs ok in both | - | -7.5% [-24.6, +9.1] | n.s. |
| censored mean JCT, all 80 | 2,152 s | 1,939 s (-9.9%) | positive |
| by class (paired) | - | api -47% [-72, -0.2], DR -4%, swe +1%, pipeline +11% | api only |
Mechanism gate failed, and it could not have passed: the protected set lives in `self.waiting`, which holds 3% of swe
turns. The JCT / makespan gain is not attributable to residency (swe unchanged); its plausible source is the
running-prefill pauses freeing token budget for small structured calls (api), and it is inside the paired CI.

### Dense tight-KV: v8 vs PR #65283 is session variance with a stable class split
| session | ok fcfs / v8 / PR | censored all-80 v8 vs PR | paired v8 vs PR by class (both ok) | swe warm v8 / PR |
|---|---|---|---|---|
| r0.10 s61 v8h (round 15) | 51 / 68 / 78 | 2,739 vs 1,884 s | api +349%, DR -23%, swe +37% | 34 / 82% |
| r0.10 s61 v8c | 55 / 73 / 72 | **1,344 vs 2,072 s** | api -13%, DR -84%, swe -17% | 48 / 79% |
| r0.06 s61 v8c | 52 / 72 / 76 | 2,154 vs 1,668 s | api +557%, DR -31%, swe +37% | 39 / 85% |
| r0.06 s62 v8c | 64 / 71 / 72 | 1,729 vs 1,718 s | api +166%, DR -58%, swe +18% | 39 / 75% |
| r0.10 s61 v8d (v8_diag; v8_kv2) | 57 / 72; 72 / 70 | 2,152; **1,939** vs 2,238 s | v8_diag: api +77%, DR -54%, swe +7%; v8_kv2: api -6%, DR -58%, swe +8% | 40; 34 / 75% |
The same trace (r0.10 s61) gives v8 2,739 s in one session and 1,344 s in another (PR: 1,884 / 2,072 s); v8's
outcome swings with how many deep_research programs time out (8 vs 5). The stable part is the class split: v8 wins
deep_research in every session (Price 1); PR wins api and (3 of 4) swe, the structured classes that PR's priority
orders and our hook cannot reach. Overall on censored mean: v8 2, PR 2, tie 1 (five sessions). v8_kv2's pauses
of running cold prefills close the api gap in its session (-6% vs PR), consistent with freeing budget for small
structured calls.

### swe_loop control (v8b, Dense offload 50 GiB, 20 programs, all ok)
Capped (4,096-token runaway) calls fcfs 15 / fcfs_rep 17 / v8 27 / sprint2 15. One program generated 13 capped calls
under v8 (2,382 -> 4,493 s); it alone produces v8's P95 +49.6%. Without it (n=19): v8 -10.3% [-18.0, -2.7], P95 -7.4%,
faster than fcfs on 15/20; sprint2 -18.4% [-26.1, -9.7]; fcfs_rep +9.6% [+1.7, +18.5] -- the noise floor on this
trace is about +-10%. Holds were modest (15% of steps gated, max program pause 401 s). Verdict: runaway variance, not
a horizon problem.

### Round 20 sync, tables, figures
Synced read-only (finished arms only): asus03 v8d r010 (4/4 incl. PR #65283), v8c r010, off20_kv, swe_loop ctrl, Dense
tree budget; asus04 v8c s62 r006, v8c r006 (PR added), v8c drlock s33 tight, v8c swe_loop tight; asus01 MoE suite s62
budget/cadence, DR s44 budget, tree budget, DR s33 (PR added), DR s33 tight, DR s55. New dirs in `round20/`.
`v8r_llama8b_mixed_s22_nooff` (round 8) is a duplicate of the registered `_full` copy and stays unregistered.
Builder: `v8d_` prefix, `v8_diag` -> horizon column, `v8_kv2` column, stacked suffixes (`_budget_cad`, `_kv`), and a
rate suffix equal to the model's base rate (Dense r0.10, MoE r0.30) folds into the base trace. Telemetry uses
`v8_diag` as the horizon arm of v8d sessions. Tables: 74 sessions, 44 matrix traces.
Figures: fig1 packs each trace's bars (adds v8_kv2 and cadence where present); fig4 adds MoE DR seed groups (offload
x3, tight x2) and overlays every session of a trace on the CPU-tier panels (the Dense tight-KV point spans v8 -51.5 /
-66 / -76% across sessions); fig5(a) draws same-session arrows horizon -> v8_budget / v8_kv / v8_kv2 (MoE budget:
P99 -3.4 -> -13.5 on suite s62, -13.7 -> -26.3 on DR s44); fig5(b) covers 33 same-session sessions incl. MoE cadence.
Same-session win rates: PR #65283 23/31, request gate 18/22, cadence 2/2, program order 5/6, MARS 2/2.
Tests: 131 run, 4 skipped (matplotlib; pass in the plot venv). Local code_v8d files are byte-identical to asus03.

## Round 21: `AIOLOS_ALL_WAITING` (code_v8e), builder / telemetry for v8e, new sessions (2026-12-17)

**prio_gate.** `AIOLOS_ALL_WAITING=1` moves every admissible request from vLLM 0.30's `skipped_waiting` into
`self.waiting` at the start of each step (non-blocked statuses, and structured calls whose grammar future completed
with a non-None, non-Exception grammar -- the same predicate as `_try_promote_blocked_waiting_request`). Remote-KV loads
and streaming requests stay in `skipped_waiting` (`_handle_invalid_blocks` scans only that queue). Ordering, Price 1,
Price 2' and the KV diagnostics then act on one queue. Arms: `v8_all`, `v8_kv2_all`, `v8_ord_all`, `v8_budget_all`,
`req_all`. Flag off: a differential replay of the pre-round-21 `prio_gate.py` and the current one (fake two-queue
vLLM, 8 legacy modes x 6 seeds x 120 steps, frozen clock) is identical in admissions, queue contents and stats.
This round: stats emission factored into `_emit_stats`; the gate-off path now prints `AIOLOS_GATE_STATS` when
`AIOLOS_ALL_WAITING` or `AIOLOS_KV_DIAG` is set (legacy `v8_ord` logs never contained stats and still do not), so
`v8_ord_all` reports `aw_*` / `kv_diag_*`. **The staged code_v8e lacks this logging change** (decisions identical).
Latent, pre-existing: `Residual.mean_residual` returns NaN for a pool with events but no `fit()` yet (<= 1 s after
the engine's first completion); legacy `v8_kv` would raise on `int(NaN)` if it evaluated a candidate in that window
(never observed in 6 real runs); left unchanged to keep legacy arms bit-for-bit.

**Analysis.** Builder: `v8e_` prefix, `_check` / `_allbase` suffixes, an `_offNN` suffix equal to the model's base CPU
tier (Dense 50, MoE 100 GiB) folds into the base trace; columns `v8_all`, `v8_kv2_all`, `v8_ord_all`,
`v8_budget_all`, `req_all`. No registered session changed trace key. Telemetry: horizon arm `v8` -> `v8_diag` ->
`v8_all`; new columns diag admitted, cached lost while waiting, aw moved (blank for older logs).
Tests: `TestAllWaiting` 14, `TestV8Telemetry` 2, builder +2; discover suite 148 run, 4 skipped (matplotlib).

**New sessions (round21/).** MoE tight-KV s62 `v8c` (4/4): v8 -70.3% vs PR -67.5%, v8_kv -61.1%; censored all-120 v8
670 s vs PR 722 s, while the round-15 session of the same trace gave v8 862 vs PR 665 s: v8's swe retention moved 64 ->
77% and its computed tokens 19.0 -> 14.3 M between sessions; the class split is unchanged (v8 wins DR -9 / -33% and
pipeline, PR wins api +41 / +81% and swe +50 / +11%). Dense off50 check (`v8d`, 3/3, 80/80): `v8_kv2` dormant on
31,662 / 31,662 steps (zero holds) -> identical decisions to v8_diag; -49.8 vs -52.5% is the noise floor (A/A). All
arms keep 98-100% of swe prefixes at 50 GiB; lost HBM blocks are reloaded over PCIe (~3 TB), so `cached lost while
waiting` means reloaded, not recomputed, when a CPU tier exists. Dense all-baselines s61 (`v8d`, 5/6, 80/80): v8
-56.1% vs request gate -32.7%, program order -39.3%, PR -12.2% (cadence running). Dense tight r0.06 `v8d` (v8_diag
-56.7%, v8_kv2 running); Dense dr_multiwave `v8d` (v8 -35.3% vs request gate -28.5%, PR running).
Tables: 79 sessions, 44 traces; same-session wins PR #65283 25/33, request gate 20/24, program order 6/7, cadence 2/2,
MARS 2/2.
