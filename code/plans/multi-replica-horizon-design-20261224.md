# Horizon Multi-Replica: survey, design, and 8xA800 plan (2026-12-24, design only, nothing deployed)

Status: blueprint for approval. No production file was changed. Every "verify" item must be checked on the node before
the matrix starts (Section 6).

## 0. Summary and decisions to approve

1. **Routing rule.** For every call, a router picks the replica $r^*=\arg\min_r \Delta J_r(c)$. $\Delta J_r(c)$ is the
   increase in total completion time on replica $r$ if call $c$ runs there. The same rule covers cold programs,
   returning turns and fork branches. Stickiness, migration and fork spill come out of it; no rule is hand-written
   for any of them. Its inputs are calibration constants we already have (`s_per_tok`, step model), things the
   router learns online (residency survival, output residuals reused from `v8_core`) and counts. **No tuned
   thresholds.**
2. **Closed form for returning turns** (Prop. 1): stay on home $h$ rather than move to $r'$ iff
   $\Lambda_h-\Lambda_{r'} \le a\,\rho_h(g)\,C_P\,(1+N_{r'}) + a\,u_h\,(N_{r'}-N_h)$.
   The rule you proposed, $T_{wait}(h)\le T_{wait}(r')+C_P s$, is the special case $N\equiv0,\ \rho\equiv1$. Our rule
   adds three corrections: recompute delays everyone queued behind it ($1+N$), the prefix may already be evicted
   ($\rho$), and decode/KV shadow load ($\Lambda$).
3. **The engine discipline enters the router's cost.** Under FCFS, a heavy prefill on $r$ inflates every decoding
   program on $r$. Under Horizon, holds confine the damage to programs with larger $W$. The router takes
   `--engine-discipline {srpt,fcfs}`, a deployment fact and not a knob. This coupling is the concrete reason the
   router and engine compose.
4. **Zero vLLM changes for v1.** Signals are in-proxy lifecycle accounting, response `usage` (including
   `cached_tokens`) and a `/metrics` scrape. Small harness changes still need approval: (a) the client sends
   `X-Aiolos-Program` / `X-Aiolos-Branch` headers; (b) the router **must drop `aiolos_new_tokens` from `vllm_xargs`**
   when it sends a call to a replica that does not hold its prefix. Otherwise, with a CPU tier, `prio_gate`
   undercounts the prefill (`remaining_prefill` takes `min(rem, hint)`), which is a correctness bug; (c) optional:
   a 5-line `baselines.py` change so Autellix uses a router-supplied global attained service. Without it, document
   the deviation.
5. **Today's budget is 6 arms, not the full matrix** (Section 5). The full ask (7 policies x 3 workloads x 2
   topologies) is about 40 arm-runs at 35-60 min each, or 20+ GPU-hours. Today: Tier 1 = two 4 x Llama-3.1-8B pools,
   suite_mixed, 3 arms per pool. The factorial completes, other workloads and Tier 2 (Qwen3-30B-A3B) run overnight
   and tomorrow.
6. **Set expectations before running.** Our own offline Layer-3 study (`placement/placement_headroom.py`, README
   "Layer-3 placement headroom") found that placing *new* programs by predicted remaining work gains **< 0.5% even
   with an oracle**, and loses with realistic error. Its replay had no KV limit. Large wins over jsq / sticky /
   Autellix-MR are plausible. Against a good cache-aware router the router's own gain may be single-digit, and it
   would come from KV-tight fork spill and hot-spot escape, not from cold placement. "Multiplicative" composition is
   the *null* hypothesis (no interaction in log-JCT). We test the interaction rather than claim synergy.

---

## 1. Literature: how multi-replica serving handles agentic programs

Sources: local notes in `literature/reading-notes/`, `paper reading/writing/advisor-talk-2026-12-25/related-work-comparison-table-en.md`.
Venue labels follow that table's caveats: the local PDFs confirm only Agentix (NSDI'26). ThunderAgent's ICML'26
Spotlight label comes from the authors' repo; the local copy is arXiv v3. Rows marked (docs) come from public
documentation, not from a local note. Re-check them against the version you cite.

| System | Multi-replica mechanism | Signals | Constants | What breaks on branching agent programs |
|---|---|---|---|---|
| **Agentix / Autellix** (NSDI'26) | Alg. 2: prompt ≤ 2048 tok → least-used engine; else the program's engine from a global process table. Engine: PLAS / ATLAS (attained service, critical path) | session id, prompt length | 2048 | Long programs never leave a congested home (failure 2). Length, not load, decides. No fork spill. No tool-wait warm-set accounting. Our engine port keeps a **per-engine** process table (deviation under multi-replica) |
| **ThunderAgent** (arXiv v3; ICML'26 Spotlight per repo) | Global waiting queue over DP replicas. Pause whole programs at a KV high watermark (tool-waiting first, weight $2^{-t}$, shortest context first). Restore onto **any** replica (KV of a paused program assumed gone). Active programs stay on their backend | context tokens per program, KV usage | Δt = 5 s, $f(t)=2^{-t}$, watermarks | Restore ignores where residual KV lives (HBM / CPU tier), so it recomputes. Optimises throughput, not latency. No in-batch P/D control |
| **Continuum** (arXiv v6) | Per-engine TTL pinning across tool calls; no replica routing in our notes | tool-duration CDF | TTL from cost model | A pin ties a program to its replica. After any migration the pinned KV is pure waste. Complementary to routing |
| **Hermes** (TACO, year per brief) | Gittins order from an offline PDGraph plus backend prewarm; no prefix-aware replica routing in our notes | offline profiles (App Info = yes) | ~1000 offline runs/app | Not zero-prior |
| **MARS** (arXiv v2) | Single GPU; multi-replica gateway only discussed | KV + CPU tool pressure | AIMD, window | No multi-replica evaluation |
| **CONCUR** (arXiv v1) | Single-engine AIMD agent admission; offline batch | KV usage, hit rate | α = 2, β = 0.5, U thresholds | Throughput only. No routing |
| **Preble** (E2) | Exploit (longest-prefix GPU) if matched > missing tokens; else explore by $L_i+M_i+P_i$ (window load + eviction recompute × historical hit + own prefill). Rebalancing, hot-prefix replication | global radix tree, window H | H = 3 min, $Th_{bal}$, offline decode regression | Closest cost model to ours. Works per request: no program or branch units, no engine-discipline coupling, window constant, M uses historical hit rate rather than live warm sets |
| **SMetric** | First turn spread by load; later turns pinned to the highest-hit instance; migrate to the least-loaded instance only if estimated TTFT > SLACK·SLO; global KV tier | turn count, local hit | SLACK, SLO, HIT_RATIO | Closest to our returning-turn rule. Needs an SLO constant. Session = a chain, not a fan-out DAG |
| **LMETRIC** | score = new prefill tokens × batch size (threshold-free) | per-instance hit, batch | none (by design) | Fails on KV hot spots (needs a detector). Request-level |
| **DualMap** | Two prefix-hash candidates; cache-first until pending prefill exceeds the SLO budget; one-hop cuckoo rebalance | pending prefill tokens | SLO threshold | **Reports that greedy Min-TTFT oscillates and loses cache.** Our Prop. 1 must be checked against exactly this (Section 2.5) |
| **Llumnix** (OSDI'24) | Live KV migration of in-flight requests; virtual usage unifies balancing, defrag, priority | per-instance usage | virtual-usage rules | Needs a KV-transfer path, which our vLLM 0.30 setup lacks. No program notion |
| SGLang cache-aware router (docs) | Approximate radix tree per worker; JSQ if imbalanced (abs and rel thresholds), else best-match if ratio ≥ cache threshold, else the emptiest tree | request text, in-flight count | 3 thresholds | Request-level. Constants. Blind to phase work and to tool-waiting warm sets |
| vLLM production-stack router (docs) | `roundrobin`, `session` (header hash), prefix-aware, KV-aware (LMCache) | header, prompt | — | Session hash = failure 2 |
| llm-d inference scheduler / NVIDIA Dynamo KV router (docs) | Weighted scorers (prefix-cache, queue, KV-utilisation) / cost = w·prefill blocks + active blocks, softmax temperature | KV events, queues | weights, temperature | Request-level weighted sums. Weights are constants |

**Common gap.** Every cluster router above scores *requests*. None prices (i) the externality of a placement under
the replica's own scheduling discipline, (ii) the **live** warm set of tool-waiting programs whose prefixes a cold
prefill will evict, or (iii) fork siblings as one critical-path unit. Every program-aware system above (Agentix,
ThunderAgent, Continuum, MARS, CONCUR) leaves in-batch P/D interference to a stateless engine scheduler. Horizon
already covers that engine side. The router is the missing half.

### 1.1 Three failure modes, with numbers from our setup

Notation for Llama-3.1-8B on A800: $a\approx 1/12000$ s/token prefill (placeholder until calibrated). Decode-step
KV read $\beta_2 \approx 131072\,\mathrm{B}/(0.8\times1.555\,\mathrm{TB/s}) \approx 1.05\times10^{-7}$ s per context
token. This first-principles number matches our A6000 measurement: 1.7e-7 s/token = 131072 B / 771 GB/s.

1. **Per-call RR / JSQ destroys locality.** A returning turn hits its prefix only if it lands on the replica holding
   it, which happens with probability ≈ 1/R. A 30k-token swe turn then recomputes about 2.5 s of prefill on the
   wrong replica instead of reusing it at home. With a per-replica CPU tier (OFFLOAD), a home miss would have been a
   PCIe reload, but a cross-replica miss is a **full recompute**. Rough estimate: 60 turns × 2.5 s × 3/4 ≈ 110
   GPU-seconds of extra prefill per swe program, and that prefill inflates everyone else's decodes. Our
   single-replica telemetry shows how strongly JCT tracks residency: MoE suite HBM hit share 48.7% → 77.7% under
   Horizon.
2. **Program-hash stickiness creates hot spots and traps forks.** Binomial placement of heavy programs causes skew.
   Worse, one `swe_loop` with K = 8 rollouts at `ctx_budget` 30k needs about 240k tokens, while one Llama replica
   on a 40-GB A800 holds about 150k (Section 4). The home thrashes or preempts while three siblings sit idle.
   Agentix's > 2048-token stickiness has the same failure.
3. **Shadow load: counts are not work.** Take a replica with 2 in-flight calls, each a 16k prefill followed by a
   4096-token decode: about 2.7 s of prefill backlog that stretches every co-batched step, then about 4096 steps
   paying 2 × 18k × β₂ ≈ 3.8 ms of KV reads each. A replica with 8 api_agent decodes at about 2k context pays 1.7
   ms per step and has no backlog. JSQ prefers the first replica. Counts also miss tool-waiting programs whose
   prefixes sit in the LRU free queue. Round 19 found that 31-73% of returning swe turns lose their prefix
   **while waiting for admission**, at ≥ 80% active KV. A cold prefill routed there destroys work that never shows
   up in `running + waiting`.

---

## 2. Design: one marginal-cost rule over R replicas

### 2.1 Router state per replica r (all in-proxy; O(64) items per replica)

| Symbol | Meaning | Source |
|---|---|---|
| $I_r$ | in-flight calls: program, branch, $L_j$ (prompt tokens), $u_j$ (expected uncached), dispatch time, structured flag, residual-pool keys | router bookkeeping |
| $V_r$ | prefill backlog in seconds (Lindley fluid: $V_r\leftarrow[V_r-\Delta t]^+ + c(u_j,L_j)$ at dispatch, corrected at completion with the true `prompt_tokens - cached_tokens`). Work-conserving, so **independent of the engine's order** | bookkeeping + `usage` |
| $\pi_j$ | estimated prefill-done time of call $j$ (FCFS fluid). After it, $j$ is decoding with age $a_j=(t-\pi_j)/t_{d,r}$ tokens | bookkeeping |
| $t_{d,r}$ | decode step $\beta_0+\beta_1|D_r|+\beta_2\sum_{j\in D_r}(L_j+a_j)$ | calibration env |
| $m_j$ | $E[Y-a_j\mid Y>a_j]$ from **`v8_core.ResidualPools` imported verbatim**, fed with `completion_tokens` (events) and in-flight ages (censored); pool keys are (structured, log2 L) | `usage` |
| $W_{Q,r}$ | program $Q$'s phase work on $r$: $\sum$ remaining prefill $+\max_j m_j t_{d,r}$, the same formula as the engine | derived |
| $\mathcal H_r$ | prefix index: chained message hashes $h_i=H(h_{i-1},\mathrm{role}_i,\mathrm{content}_i)$ → (tokens, last-use time, program, branch). After each response it inserts hash(prompt) → `prompt_tokens` and hash(prompt + assistant reply) → `prompt_tokens + completion_tokens` | request body + `usage` |
| $\rho_r(g)$ | **residency survival**: expected fraction of a matched prefix still cached after idle time $g$. Learned from returning calls (observed `cached_tokens` / matched tokens) with a product-limit fit over gaps. It absorbs LRU eviction, CPU-tier hits and Qwen3's template rewrite of the previous turn. Zero prior | `usage` |
| $\ell_r(g)$ | probability that an idle chain is still live (its program will return), via product-limit over inter-call gaps with idle chains censored. Finished programs fade out without a "done" signal | bookkeeping |
| $K_r, F_r, A_r$ | HBM capacity in tokens (`cache_config_info` num_gpu_blocks × block size), free tokens ($K_r$ minus active tokens), warm-at-risk tokens $A_r=\sum_{\text{idle chains}}\mathrm{tok}\cdot\rho_r(g)\cdot\ell_r(g)$ | `/metrics` (1 s) + bookkeeping |

Expected hit of call $c$ on $r$: $\hat h_r(c)=\rho_r(g)\cdot\mathrm{tok}(\text{longest chain match of }c\text{ in }\mathcal H_r)$.
Uncached tokens: $u_r(c)=L_c-\hat h_r(c)$. Prefill cost: $p_r(c)=c(u_r,L_c)=a\,u+b\,u\,(L_c-u/2)$, fit from the existing
2k-32k probe ($b=0$ falls back to `AIOLOS_PREFILL_S_PER_TOK`).

### 2.2 Marginal cost

$$
\Delta J_r(c)=\underbrace{\textstyle\sum_{Q\prec_r c} p_Q}_{\text{wait ahead}}
+\underbrace{p_r(c)\,\bigl(1+N_r(c)\bigr)}_{\text{own prefill + who it delays}}
+\underbrace{\hat m_c\,t^{+}_{d,r}}_{\text{own decode}}
+\underbrace{\delta_c\textstyle\sum_{Q\in\mathcal D_r}\min(m_Q,\hat m_c)}_{\text{decode interference}}
+\underbrace{\bar s_r\,E_r(c)\,\bigl(1+N_r(c)\bigr)}_{\text{KV eviction (Price 2 at cluster scope)}}
$$

- Units are **programs** (sibling branches count once), matching Horizon's unit counting. $\mathcal D_r$ is the set
  of decoding units; $m_Q=\max_{j\in Q} m_j$.
- **The engine discipline** fixes $\prec$ and $N$:
  - `srpt` (Horizon engine): $Q\prec c$ iff $W_Q\le W_c$, and $N_r(c)=\#\{Q:W_Q>W_c\}$. Horizon holds $c$'s prefill
    against shorter-phase decodes, so only larger-$W$ programs absorb it.
  - `fcfs`: every in-flight $Q$ is ahead, and $N_r(c)=|\mathcal D_r|$. Chunked P/D co-batching stretches every
    running decode by about $p_r(c)$.
- $t^{+}_{d,r}=t_{d,r}+\delta_c$, with $\delta_c=\beta_1+\beta_2(L_c+\hat m_c/2)$.
- $E_r(c)=\min\bigl(A_r,[u_r(c)+\hat m_c-F_r]^+\bigr)$ is the number of warm tokens this call's allocation evicts.
  $\bar s_r$ is the per-token restore cost: $a$ without a CPU tier, the PCIe reload cost per token with one. This is
  `v8_core.kv_residency_holds`'s buy term `evicted * s_per_tok * (1 + n_queued_units)`, lifted to the cluster.
- Ties go to the replica holding the longest match, then the lowest index. Cost is O(R·|I_r|) per call, R ≤ 8.

The router **does not** predict a program's total future work. That would violate zero-prior, and I62 shows it is
worth < 0.5% even with an oracle. It prices only the current call against observed state.

### 2.3 The three cases fall out of the single argmin

**Cold program (call 1).** $\hat h_r$ is only the shared system prompt, roughly equal everywhere. The argmin picks
the replica where the new prefill waits least and delays the fewest larger-phase programs, and where its decode adds
least interference and its allocation evicts the fewest live warm prefixes. Shadow load (failure 3) is in the
first, fourth and fifth terms.

**Returning turn. Proposition 1 (stay vs. migrate).** Let $h$ hold the chain, $r'$ hold only the system prefix
$\hat h_0$, and $b=0$. Define $\Lambda_r(c)=\Delta J_r(c)-a\,u_r(c)(1+N_r(c))$, i.e. everything except $c$'s own
prefill term. Since $u_{r'}=u_h+(\hat h_h-\hat h_0)$,

$$
\text{stay on }h\iff \Lambda_h-\Lambda_{r'}\;\le\;a\,(\hat h_h-\hat h_0)\,(1+N_{r'})\;+\;a\,u_h\,(N_{r'}-N_h),
\qquad \hat h_h=\rho_h(g)\,C_P .
$$

With $N\equiv0$, $\rho\equiv1$ and no decode or KV terms, this reduces to your rule
$T_{wait}(h)\le T_{wait}(r')+C_P\,s$. The three corrections:

- $(1+N_{r'})$: recompute on $r'$ delays every larger-phase program there. A naive rule over-migrates exactly when
  $r'$ is busy.
- $\rho_h(g)$: after a 60-s test run under KV pressure the prefix is often already gone (round 19). The learned
  survival lowers the stay premium automatically. This replaces a hand-set LRU decay.
- $\Lambda$: includes decode interference and eviction. A home "lightly loaded" by count but full of long decodes
  is not attractive.

**Fork-join branches (deep_research, dr_multiwave, tree_search, pipeline, swe_loop K = 4/8).** Siblings arrive
within milliseconds with a shared parent chain $S$ (agents build prompts by appending to the parent's message list).
They are placed one at a time by the same argmin, and state is updated after each placement. On $h$, sibling $k$
pays only its suffix $u_k$. On $r'$ it pays $S+u_k$. **Spill rule (Prop. 2):** send sibling $k$ to $r'$ iff

$$
\Lambda^{(k)}_h-\Lambda^{(k)}_{r'}\;>\;a\,(\hat h_h(S)-\hat h_{r'}(S))\,(1+N_{r'})\;+\;a\,u_k\,(N_{r'}-N_h),
$$

where $\Lambda_h^{(k)}$ already includes siblings $1..k-1$ on $h$: their prefill backlog, extra decoders and the KV
they took from $F_h$. Co-location wins while the shared-prefix saving exceeds the home's marginal congestion. Spill
starts when it doesn't. In swe_loop K = 8, $S$ is a 4-9k-word repo context (about 6-12k tokens, 0.5-1 s of prefill).
Each rollout then runs 30-90 turns on its own branch chain. Spill is cheap relative to the rollout, and it is the
only way 8 × 30k contexts fit (Section 4). After a spill the branch's later calls stick to their new replica through
$\mathcal H$, so branch-level homes emerge with no explicit table.

Caveat to verify: siblings dispatched in the same step on one replica may each compute an uncached $S$ (vLLM V1
caches only blocks that have finished computing). The model therefore charges $S$ to every sibling spilled together.
At home, $S$ is the parent's just-computed context, so it is warm.

### 2.4 Coupling with the per-replica Horizon engine

Time scales and resources differ, so neither layer can do the other's job:

- The **router** acts once per call, on a time scale of seconds. It decides *where KV lives and where work queues*:
  cross-replica recompute, skew, fork spill.
- The **engine** acts every 30-100 ms iteration. It decides *which prefills enter this batch*: P/D interference and
  phase SRPT.

A router can't stop co-batching inside a replica, and an engine can't move work off a hot replica. The interactions:

- (+) Locality makes more phases short and warm, which gives the engine's SRPT something to protect. The engine's
  holds keep warm prefixes resident (the residency side effect: hit share up, PCIe reloads down), which raises
  $\rho_h$ and makes stickiness pay more often.
- (+) Under `srpt`, the router may co-locate a heavy cold prefill with short-phase programs, because the engine
  confines its externality to $N^{>}$. Under `fcfs` the same placement is charged against every decoder.
- (−) Both layers cut recompute, and balancing lowers per-replica contention, which shrinks the engine's headroom.

The sign of the net effect is an empirical question. The 2 × 2 factorial in Section 5 estimates the interaction
$I=\log(F/E)-\log(G/C)$ (arm letters below). $I<0$ means the router helps more on Horizon engines. "Multiplicative"
gains mean $I=0$.

### 2.5 Herding and oscillation, without constants

- **Herding:** $V_r$, $I_r$ and $F_r$ update **at dispatch**, so back-to-back decisions see each other. Stale
  `/metrics` is used only to correct drift.
- **Ping-pong:** the dead band $a\,\hat h\,(1+N)$ grows with context length. Moving back costs the recompute again,
  and the old home's $\hat h$ decays via $\rho$. Each move improves the model's own objective when it is made, so a
  sustained cycle needs model error, not a missing hysteresis constant. Cheap programs may move often, but each move
  is cheap by construction.
- **Test against DualMap's finding** (Min-TTFT oscillation): the router logs `migrations`, `pingpong` (A→B→A
  within 3 turns of a chain) and predicted-vs-actual hit. If ping-pong is material, treat it as a model diagnostic
  and report it; do not add a knob.

### 2.6 Signals: what the engine must expose

- **v1 (proposed): nothing new.** In-proxy lifecycle accounting, response `usage` (`prompt_tokens`,
  `prompt_tokens_details.cached_tokens`, `completion_tokens`; `--enable-prompt-tokens-details` is already on), and a
  1-s scrape of `vllm:kv_cache_usage_perc`, `num_requests_{running,waiting}`, `cache_config_info`, preemptions.
  These signals don't depend on the engine, so **router decisions are a function of observed state only** and the
  factorial is clean.
- **Required harness edits** (see §0.4): (a) the program and branch headers; (b) dropping `aiolos_new_tokens` when
  the target is not the chain's replica; (c) optionally, a global `aiolos_attained` for Autellix.
- **v2 (ablation only, later):**
  1. Router → engine: `aiolos_prog_w_remote`, the program's phase work on other replicas, so a spilled program's
     local $W_P$ uses $\max$ across replicas (the join waits for the slowest branch). This needs a small
     `prio_gate` change.
  2. Engine → router: `prio_gate._emit_stats` writes `/dev/shm/horizon_state_<port>.json` (exact $W$ and resident
     tokens) every 0.5 s. That is zero vLLM fork, but it exists only for Horizon engines, so it is not for the main
     factorial.
- **Out of scope:** live KV transfer (Llumnix-style). On NV8 it would make migration nearly free: 30k tokens ×
  128 KiB ≈ 3.9 GB moves over NVLink in about 10 ms, against about 2.5 s of recompute. Prop. 1 would then use
  $\bar s_{move}=\min(a,\ \mathrm{kv\_bytes}/BW)$. That is future work: vLLM 0.30 here has only the native CPU
  offloading connector.

---

## 3. Implementation blueprint (next turn, after approval)

### 3.1 Files

| Path | Lines (est.) | Content |
|---|---|---|
| `experiments/branching_workloads_20261210/router/replica_router.py` | ~350 | aiohttp server: `POST /v1/chat/completions`, `GET /health` (all replicas), `GET /v1/models` (proxied), `GET /router/stats`; **`/metrics` returns 404 on purpose**, because the runner scrapes replicas directly and an aggregated scrape would silently break Thunder/CONCUR/MARS parsers. Per-replica state, 1-s `/metrics` poller, decision JSONL |
| `router/policies.py` | ~250 | `rr`, `jsq`, `sticky`, `cache_aware`, `autellix_mr`, `thunder_mr`, `horizon_mr` behind one `choose(call, state) -> r` interface |
| `router/cost_model.py` | ~150 | $\Delta J$ with `--engine-discipline`; imports `engine_hook/v8_core.ResidualPools` unchanged |
| `router/prefix_index.py` | ~120 | chained message hashes (blake2b-64), longest match per replica, $\rho_r(g)$ and $\ell_r(g)$ learners |
| `cluster/ab_multi_a800.sh` | ~300 | R fresh engines per arm (`CUDA_VISIBLE_DEVICES` per group, port `BASE_PORT+i`), router, client. Same kill-safety as `ab_gate_v9_a800.sh` (foreign-GPU guard over **this pool's GPUs only**, descendant check against **all R** engine PIDs, `DEADLINE_EPOCH`) |
| `analysis/mr_report.py` | ~150 | sums per-replica `.prom` into `metrics-<arm>-after.prom` (so `full_report.py` works unchanged); per-replica load share and imbalance; cluster hit ratio; recompute tokens; router audit (migrations, spills, ping-pong, hit-prediction MAE) |
| `tests/branching_workloads_20261210/test_replica_router.py` | ~250 | see 3.4 |
| `workloads/clients.py` (+3 lines) | | `--router-headers`: send `X-Aiolos-Program`, `X-Aiolos-Branch` (vLLM ignores them; the router strips them) |
| `cluster/calibrate_a800.sh` (+6 lines) | | add `llama8b` case (TP1, GPU 0, MAXLEN 131072) |

### 3.2 Request path (must be semantically invisible to the client)

1. Read the body bytes. Set `client_max_size` = 64 MiB: the aiohttp default of 1 MiB fails long contexts.
   Parse with `orjson` if available.
2. Program and branch come from the headers. Structured = `response_format` is present (engine-independent, unlike
   `aiolos_structured`). $L_c$ is estimated as chars × a tokens/char ratio learned online from `usage`.
3. Hash the chain, call `choose()`, register the call in flight (updates $V_r, I_r, F_r$). If the target is not the
   longest-match replica, `vllm_xargs.pop('aiolos_new_tokens')`. For `autellix_mr`, set `aiolos_attained`.
4. Forward with one shared `ClientSession` (`TCPConnector(limit=0)`, `ClientTimeout(total=None, sock_read=3600)`).
   Return **the backend's status, content-type and body bytes unchanged**. The client's 400-clamp path parses vLLM's
   error text, and its retry path expects ordinary disconnects.
5. On 200, parse a copy for `usage` and the reply text, update $\mathcal H_r$, $\rho$, residuals and $V_r$, and append
   a decision record: time, program, branch, chosen and home replica, $\Delta J_r$ and $\hat h_r$ for every $r$,
   actual cached tokens, latency. On an error status, release the call and pass the response through.
6. Overhead budget: < 2 ms p99 added per call. About 30 calls/s at R = 8 × about 5 ms of JSON work ≈ 15% of one
   core. Use uvloop if it's installed.

### 3.3 Policies (constants and their provenance)

| Policy | Router behaviour | Engine arm | Constants |
|---|---|---|---|
| `rr` | per-call round robin | `fcfs` | — |
| `jsq` | per-call least in-flight calls, rotating ties (same rule as `global_queue_20261117`) | `fcfs` | — |
| `sticky` | program-id hash mod R (production-stack `session` semantics) | `fcfs` | — |
| `cache_aware` | SGLang-router cache-aware algorithm over our chain index: JSQ if imbalanced, else best match if match ratio ≥ threshold, else the emptiest index | `fcfs` / `v8` | **copy sglang-router defaults from a pinned commit; never tune**; record them in the arm manifest |
| `autellix_mr` | Agentix Alg. 2: $L_c\le2048$ → least-used; else the program's engine (assign least-used on first long call) | `autellix_nopreempt` (as in Table 1) | 2048 (paper). Global attained service injected if §0.4c is approved, else a declared deviation |
| `thunder_mr` | ThunderAgent §4 in the router: active programs sticky; 5-s per-replica thrash check (context accounting + KV usage); pause at a call boundary (hold in the router's global queue; tool-waiting first, $2^{-t}$, shortest context); restore onto any replica below the low watermark. Logic reused from `thunder_admission.py` | `fcfs` | Δt = 5 s and $2^{-t}$ (paper); 0.85/0.70 watermarks (our harness defaults, declared) |
| `horizon_mr` | §2 argmin $\Delta J$; `--engine-discipline` matches the engine arm | `v8` (srpt) / `fcfs` (fcfs) | none |

Arm names are `<router>+<engine>`. The engine half reuses the existing `ab_gate_v9_a800.sh` case table (env and
client flags), copied into the new runner so the old script stays unchanged.

### 3.4 Tests (fake aiohttp backends, stdlib + aiohttp)

- Responses are byte-identical to direct calls. 400 errors pass through, and the client clamp path still works.
- Headers are stripped. `aiolos_new_tokens` is dropped on off-chain dispatch and kept on-chain.
- `sticky` is deterministic. `jsq` balances. `rr` cycles.
- Prop. 1 reduces to the naive rule when $N=0,\rho=1$. With $N_{r'}>0$ the router stays where the naive rule moves.
- Prop. 2: K = 8 siblings co-locate while $F_h$ is ample and spill once the home's congestion exceeds $aS(1+N)$.
- With two symmetric replicas and alternating load there is no ping-pong.
- Learned $\rho(g)$ recovers a synthetic eviction curve. $\ell(g)$ fades finished programs.
- Router-side `ResidualPools` is identical to the engine's on the same sequence.
- `/metrics` returns 404. `/health` fails if any replica is down.

---

## 4. Memory math on A800-SXM4-40GB (corrected units)

The card has 40 GiB (40,960 MiB), about 39.4 GiB of which torch sees. At `--gpu-memory-utilization 0.88` the budget is
**≈ 34.7 GiB**. The brief's "0.88 × 40 GB = 35.2 GB" mixes decimal GB and GiB. KV size per token =
layers × KV heads × head_dim × 2 (K, V) × 2 B. Activation and CUDA-graph reserves of 1-2.5 GiB are estimates; the
real figure is the engine log's `GPU KV cache size`.

| Config | Weights / GPU | KV bytes / token / GPU | KV room / GPU | **KV tokens per replica** | Verdict |
|---|---|---|---|---|---|
| Llama-3.1-8B, TP1 (32 L, 8 KV heads) | 14.96 GiB | 128 KiB | ≈ 18.2-18.7 GiB | **≈ 150k** (1.15 × MAXLEN 131072; vs ≈ 209k on the A6000 used in rounds 15-21) | clean; tighter than the paper's Dense runs |
| Qwen3-30B-A3B, TP2 (48 L, 4 KV heads → 2/GPU) | 28.4 GiB | 48 KiB | ≈ 4-5 GiB | **≈ 85-105k** | tight but usable; go if log shows ≥ 82k (= 2 × MAXLEN 40960) |
| Qwen3-30B-A3B, TP4 (1 KV head/GPU) | 14.2 GiB | 24 KiB | ≈ 18.5-19 GiB | **≈ 800k** | KV-loose; `max_num_seqs 64` binds first |

Consequences:

- One swe_loop K = 8 program at ctx_budget 30k (≈ 240k tokens) **cannot fit on one Llama replica**, and fills more
  than two Qwen TP2 replicas. The fork-spill rule matters most on exactly these topologies.
- 2 × TP4 is KV-loose and has only two choices per decision, so it should show small router effects. It serves as
  the "TP+DP hybrid doesn't hurt" check.
- **Host RAM for OFFLOAD:** two pools × 4 × 50 GiB = 400 GiB. **Verify whether `--kv-offloading-size` counts per
  engine or per TP rank** (round 2 notes say "75 GiB/GPU"). For Qwen TP2 × 4 at 100 GiB per rank the total would be
  800 GiB, which does not fit. Use 50 for Tier 2 until verified.

---

## 5. 8xA800 experiment plan

### 5.1 Fixed settings (all tiers)

- Engine: vLLM 0.30, AsyncScheduler subclasses only (memory note), `--max-num-seqs 64 --max-num-batched-tokens 8192
  --enable-prefix-caching --enable-prompt-tokens-details --seed 17`, util 0.88.
- Client: `--lock-trajectory --uniform-max-tokens 4096 --router-headers`. Fresh engines for every arm. **The same
  seed in both pools**, so programs are paired across pools.
- Arm-complete rule: all N `ok` plus every replica's `metrics-*-after.prom` plus `router-stats.json`.
- Pool A: GPUs 0-3, engines 8000-8003, router 8100, retrieval 8300. Pool B: GPUs 4-7, engines 8010-8013, router
  8110, **second retrieval server on 8301**, so BM25 CPU contention is not shared asymmetrically.

### 5.2 Today: Tier 1, 4 × Llama-3.1-8B TP1, two pools in parallel

Workload `suite_mixed` (default mix; includes swe_loop K = 8): **N = 200, rate 0.48/s (0.12 per replica), seed 61,
OFFLOAD = 50 (per engine, verify), MAXLEN = 131072**.

Rate rationale: the paper's single-replica Dense knee on the A6000 is λ ≈ 0.08-0.14. The A800 has about twice the
FLOPs and bandwidth but about 28% less KV, so 0.12 per replica is loaded but should still complete. Before the
matrix, sanity-check the offered GPU load from the existing Llama suite jsonl with the new A800 calibration.

| Pool | Order (most decisive first) | Contrast answered |
|---|---|---|
| A | **F** `horizon_mr+v8` → **C** `cache_aware+fcfs` → **E** `cache_aware+v8` → (G `horizon_mr+fcfs` if time) | full system vs best industry router; engine effect under multi-replica (E/C); router effect on Horizon engines (F/E) |
| B | **D** `autellix_mr+autellix_nopreempt` → **J** `jsq+fcfs` → **S** `sticky+fcfs` → (T `thunder_mr+fcfs` if time) | published multi-replica baseline; failure modes 1 and 2 |

**Wall clock per arm.** It is the arrival span (N/λ ≈ 420 s) plus the drain. The drain is set by the longest swe
programs, whose tool time doesn't shrink with more replicas; in rounds 20-21 it ran 2,700 s at single-replica load.
Estimate **35-50 min per arm, budget 50**.

Schedule from approval at T0:

| Time | Work |
|---|---|
| T0 + 0:00-1:15 | Implement router, runner and tests. On the node, in parallel: stage Llama (about 15 s plus sha256), check `free -g`, `/dev/shm`, `nproc` and foreign GPUs, start retrieval 8301, run the `llama8b` A800 calibration (about 5 min, GPU 0) |
| T0 + 1:15-1:30 | `/code-review`; unit tests locally and on the node |
| T0 + 1:30-1:45 | Smoke test on both pools: `rr+fcfs` (A) and `horizon_mr+v8` (B), `--workload suite_mixed --mix api_agent:0.5,deep_research:0.5`, N = 16, λ = 0.5. Checks: 16/16 ok, byte-identical responses, decision log, per-replica metrics, nonzero `cached_tokens` on chain hits, router overhead |
| T0 + 1:45-4:15 | Three arms per pool. Set `DEADLINE_EPOCH` so no arm starts after T0 + 3:20 |

Even if only two arms per pool finish, F vs C, F vs D and D vs J are already available.

### 5.3 Overnight queue (about 10-12 h on the two pools)

1. Finish the factorial: G `horizon_mr+fcfs` (A). Pool anchor: an A/A `cache_aware+fcfs` on B, which also measures
   cross-pool noise. T `thunder_mr+fcfs`.
2. Seed 62 for F, E, C, G: two seeds for the interaction estimate.
3. `all6_uniform` N = 144, λ = 0.40, which stresses fork spill (dr_multiwave, tree_search, pipeline). Arms F, E, C,
   D, J.
4. Scale check: 8 × TP1 on all GPUs, `suite_mixed` N = 400, λ = 0.96, arms F, E, C, J. Does the router's value grow
   with R? JSQ hit probability drops to 1/8.
5. `swebench_verified` N = 64, λ = 0.24 (tentative; pilot it). Arms F, E, C, D.

### 5.4 Tier 2 (tomorrow; one 8-GPU pool): Qwen3-30B-A3B

- **Primary topology: 4 × TP2** if the startup log shows ≥ 82k KV tokens per replica. It is KV-tight, offers 4
  routing choices and matches Tier 1's R. TP2 decode for a 3B-active MoE also carries less all-reduce overhead than
  TP4. Otherwise use **2 × TP4**.
- Settings: `suite_mixed` N = 240, λ = 0.80 (0.20 per replica, scaled down from the 0.30 MoE base rate for the
  smaller KV), OFFLOAD = 50, MAXLEN = 40960 (Qwen3 native). Arms F, E, C, D, J: 5 × about 50 min ≈ 4.2 h.
- **2 × TP4** robustness check: F, E, C. Expect a small router effect, since the claim there is only that it doesn't
  hurt.

### 5.5 Pre-registered analysis

Tools: `full_report.py` on the merged `.prom` files, the program-paired bootstrap (`paired_seeds.py`), and
`mr_report.py` for mechanism evidence.

| Claim | Test | Mechanism evidence required |
|---|---|---|
| H1: naive routers fail | J > C and S > C beyond the A/A band | J: cluster hit ratio collapse, more computed prompt tokens. S: per-replica load imbalance (max/mean computed tokens and busy time), K = 8 swe preemptions on the home |
| H2: Horizon engine survives multi-replica | E < C | gated-step share, HBM hit share as in the single-replica telemetry |
| H3: router adds on Horizon engines | F < E, CI excludes 0 | spills and migrations happen where Prop. 1/2 predict; hit-prediction MAE; ping-pong ≈ 0 |
| H4: beats the published MR baseline | F < D | D's long programs stuck on hot homes (per-replica queueing) |
| Interaction | $I=\log(F/E)-\log(G/C)$ with 2 seeds | report the sign and CI; no synergy claim unless $I<0$ beyond noise |

Metrics: mean, P50, P95 and P99 JCT; per-class JCT; makespan; capped (4096) calls per arm plus a runaway-clean mean
(round 11 methodology); completion count (report the censored mean if < N).

**Fallback framing if H3 is null:** the Horizon engine composes with any locality-preserving router, and our
threshold-free $\Delta J$ router matches tuned industry heuristics without their constants. That still answers the
advisor's request.

---

## 6. Risks and checks before the matrix

1. **Shared host:** the foreign-GPU guard checks only this pool's GPUs, so the two pools never flag each other. Never
   kill other users' processes. A pool interrupted mid-set re-runs from scratch.
2. **vLLM facts to verify on 0.30 (read-only source check):**
   - (a) does `cached_tokens` include CPU-tier (connector) hits?
   - (b) do same-step siblings each recompute an uncached shared prefix?
   - (c) is `--kv-offloading-size` per engine or per TP rank?
   - (d) where do the `cache_config_info` label names live?
3. **Structured-queue bypass** (memory note): the v8 arms keep `AIOLOS_ALL_WAITING=1`, as the A800 runner already
   does.
4. **CPU contention:** 8 API servers, tokenizers, `py_compile` sandboxes and two BM25 servers. Check `nproc` and
   watch `uptime` load during the smoke test.
5. **Router correctness is now on every arm's critical path.** No arm runs before the byte-identity and 400-path
   tests pass on the node.
6. **Cross-pool comparisons** (C vs J/S/D today) rely on identical GPUs and the same seed. Overnight A/A quantifies
   the residual.
7. **Qwen3 template rewrite:** chain matches overstate reuse. Learned $\rho$ corrects this, and the decision log
   audits it.

---

## 7. Implementation notes (2026-12-24, after approval)

- **Own-program term (refines §2.2 / Prop. 2).** For the call's own program, $\Delta J$ uses the change in the
  program's phase end: $\max(t^{after}_r,\ W_P^{\text{elsewhere}})-\max(W_{P,r},\ W_P^{\text{elsewhere}})$. Here
  $t^{after}_r$ is the wait ahead plus the program's queued prefill on $r$, plus $p_c$, plus its decode. With nothing
  of the program in flight, this is exactly the §2.2 formula. For fork siblings, it serialises the siblings already
  on the home, so spill begins once their queued prefill exceeds the shared-prefix recompute. That is Prop. 2. A
  spill is charged only for what it adds beyond the program's remaining phase elsewhere. Without this term the
  first implementation never spilled: own siblings were invisible under `srpt`.
- **cache_aware constants pinned:** sglang-router 0.3.2 `router_args.py` gives `cache_threshold=0.3`,
  `balance_abs_threshold=64`, `balance_rel_threshold=1.5`, `eviction_interval_secs=60`, `max_tree_size=2**26`
  (wheel sha256 `ba5a2495...1548eb`). The `router.py` docstring in the same wheel still lists 0.5 / 32 / 1.0001 /
  2^24, which is stale.
- **thunder_mr deviation:** an HTTP proxy sees no program termination. A program with nothing in flight whose
  $2^{-t}$-decayed footprint drops below one token is treated as terminated for slot counting. If it returns, it is
  re-admitted on its old backend when that backend fits.
- **Capacity** comes from `vllm:cache_config_info{kv_cache_size_tokens=...}`. The same label set also exposes
  `kv_offloading_size`, which settles §6 item 2(c) per engine on the first smoke run.
- **Decision cost** is O(in-flight calls) residual lookups per replica: ≈ 3 ms at R=4 and ≈ 7 ms at R=8, with every
  replica at 64 in flight (local CPU).
