# Horizon: Program-Aware Iteration Scheduling for Agentic LLM Serving

**Anonymous Author(s)**

## Abstract

Agentic large language model (LLM) applications execute multi-turn loops and parallel branches that alternate between GPU inference and external tools. For the user, end-to-end latency is governed by Program Job Completion Time (Program JCT): the wall-clock duration from a program's first request until every turn and branch finishes. Yet when a GPU server handles diverse agentic programs concurrently, serving engines still schedule each GPU iteration over isolated requests. Incoming long retrieval prompts stretch the step latency of active decodes, while request-level policies ignore parallel fan-out barriers and heavy-tailed output lengths.

We present Horizon, a program-aware online iteration scheduler integrated into vLLM's asynchronous scheduling loop without offline length predictors. Horizon aggregates all in-engine requests of a program into a single GPU phase, estimates remaining decode lengths online from completed and running requests via bucketed survival curves, and coordinates waiting-queue order and per-step prefill deferral to finish short-phase programs sooner. Across four dense and mixture-of-experts (MoE) models spanning 8B to 106B parameters, Horizon reduces Mean Program JCT by 24.8%–56.0% against default FCFS on nine full-baseline configurations (ranking first on eight of nine) and outperforms our reimplementations of Autellix, MARS, CONCUR, and ThunderAgent on mixed multi-workflow benchmarks, while reaching 34.3%–60.3% reductions over FCFS on a 106B MoE model under heavy load. Program-level aggregation pays off mainly on branching programs, where it keeps large join prefills from starving. We also report where Horizon loses: mixed 8B workloads, where request-level gating is faster; homogeneous coding loops at 70B, against outer concurrency control; and a tight-memory pipeline cell.

---

## 1. Introduction

Large language models (LLMs) have made rapid progress in language understanding, reasoning, and generation, expanding the range of tasks they can solve [28], [23], [29], [24]. Yet an isolated single-turn call remains limited by knowledge staleness and hallucination [30], degraded long-context recall [31], and an inability to reliably verify its own reasoning [32]. To tackle harder real-world problems, orchestrating multiple LLM calls with external tools into an *agentic workflow* (also called an agentic program) has become a mainstream paradigm [33], [34], [35]. In these workflows, a system breaks down a task [33], invokes external tools such as search engines or code compilers [34], [35], [36], iteratively revises outputs from execution feedback [37], [38], or branches into parallel sub-tasks before synthesizing a final answer [39], [40], [41]. Combining multi-step collaboration with external tools pushes LLMs well beyond single-turn capabilities, powering complex applications such as automated software repair [21], [42], deep research [43], and computer-use automation [44].

As agentic workflows move into widespread use, serving them efficiently has become a natural requirement for LLM inference infrastructure. Unlike single-turn chat, one user task often expands into dozens of interdependent model calls, and intermediate outputs deliver no standalone value to the user. This shift changes the fundamental unit of serving: what users truly care about is not how fast an individual call runs, but the end-to-end completion time of the entire workflow, from when it starts until every step finishes and the final result is delivered.

Serving agentic workflows for end-to-end completion time is challenging. First, workflow execution structure is inherently complex: it mixes serial multi-turn loops with parallel branches that synchronize at join barriers, while repeatedly leaving the inference engine to run external tools with variable latencies. Second, resource demands unfold dynamically and vary widely across concurrent workloads. A shared serving cluster handles diverse workflows at once, from brief tool-calling turns of a few dozen tokens to multi-thousand-token retrieval prompts and lengthy synthesis reports, with heavy-tailed output lengths [18] that cannot be known statically in advance. Third, when multiple workflows share finite GPU capacity, a local request-level view conflicts with the end-to-end workflow goal: a scheduler that sees only isolated requests cannot tell which calls belong to the same workflow or which workflow is close to finishing, so locally reasonable decisions can slow down entire task chains.

Both academia and industry have explored LLM serving and agentic inference extensively. At the engine layer, systems such as vLLM [2] and SGLang [4] combine continuous batching [1], chunked prefill [3], prefix caching, and host-memory KV offloading to achieve high single-node throughput. Yet they still schedule each GPU iteration over isolated requests: batching a single long prompt alongside active decodes stretches step latency from tens of milliseconds to over a second (Figure 1a). When short interactive workflows hit incoming large prompts across dozens of turns, their completion times stretch from seconds to minutes. Above the engine, workflow- and program-aware systems—including Parrot [5], Teola [6], Autellix [8], Continuum [9], ThunderAgent [7], MARS [11], and CONCUR [12]—optimize cross-replica routing, KV retention across tool gaps, concurrency admission, or outer queue order. However, they operate primarily outside the inference engine; once requests enter the engine, per-step GPU batching still falls back to a stateless request-level scheduler. Meanwhile, in-engine mitigations for prefill–decode interference [15], [16], [17] rely on explicit workload class labels, latency deadlines, or static chunking rules, which do not fit open multi-workflow deployments.

> **Figure 1** (`figures/fig1_motivation.pdf`): Motivation measurements. (a) Adding an 8K-token prefill chunk to 12 active decodes inflates GPU iteration latency by 22.4× on Qwen3-30B-A3B (TP2) and 44.3× on Llama-3.1-8B (TP1) on 48 GB RTX A6000 GPUs. (b) Normalized mean end-to-end completion time on selected workloads where queue ordering alone (Queue-Only) and request-level gating (Req-Level Gate) trail workflow-level gating (Horizon). Section 4.4 evaluates all 12 standalone classes, including cells where request-level gating outperforms Horizon.

Bringing workflow-aware scheduling into every engine iteration poses three core challenges. First, cross-workflow prefill–decode blocking creates a fundamental batching trade-off. On a shared GPU, each iteration packs prefill and decode requests from different workflows into one synchronous forward pass. Because these requests belong to workflows with different urgencies, mixing heavy prefills with nearly finished short decodes causes severe cross-workflow blocking; yet persistently delaying heavy prefills starves those workflows and degrades overall performance. Deciding on each step which requests should batch together and which should be staggered by workflow priority is difficult. Second, predicting the remaining generation length of in-flight requests is inherently hard. Knowing which workflows are close to finishing requires estimating how many tokens active decodes still have to generate. Agentic outputs span a wide range, exhibit heavy tails, and shift across prompts and tasks: offline predictors require workload-specific training and drift under evolving workflows, while past completed calls alone fail to capture long-running active generations. Third, intra-workflow request coupling invalidates request-level decisions. A workflow often holds multiple parallel requests inside the engine at once—some waiting to prefill and others actively decoding—that must synchronize at a downstream barrier, so progress depends on the slowest branch. Evaluating requests in isolation fails to reflect a workflow's true remaining work and can sacrifice a workflow's own critical path for local gains (Figure 1b).

To address these challenges, we present Horizon, a workflow-aware online iteration scheduler integrated directly into vLLM's asynchronous scheduling loop. At every scheduling step, Horizon aggregates all in-engine requests of a workflow into one execution phase and estimates its remaining GPU time $W_P$: prefill sums serially across branches, while decode takes the maximum because continuous batching advances parallel branches together. To handle heavy-tailed outputs without offline training, Horizon builds an online estimator from completed and in-flight requests to predict remaining decode lengths. Driven by a calibrated step-time model, Horizon unifies waiting-queue ordering and runs a per-step lookahead check that dynamically staggers heavy prefill chunks—preserving their HBM KV blocks without recomputation—whenever the wait avoided across distinct higher-priority workflows outweighs the added wait to the deferred workflow.

This paper makes three contributions:

- We bring workflow-aware scheduling inside the chunked-prefill iteration loop at the granularity of a workflow's current execution phase. Using standard request metadata, Horizon aggregates serial prefill and parallel decode work and applies a multi-step lookahead gate that dynamically balances batching and staggering without letting a workflow block itself (§3).
- We design a training-free online estimator that predicts remaining decode lengths from both completed and in-flight requests with heavy-tail handling, preventing long-running generations from misleading scheduling decisions (§3.2).
- We evaluate Horizon on four models (8B to 106B) on RTX A6000 and 8×A800 servers with CPU KV offloading. Horizon reduces mean end-to-end completion time by 24.8%–56.0% over FCFS across nine full-baseline cells (first on eight) and by 34.3%–60.3% on 106B MoE traces. Twelve standalone single-class ablations (96 arm runs), analyzed with output-adjusted paired regression, identify where each mechanism helps and where Horizon loses (§4).

---

## 2. Background and Motivation

### 2.1 Agentic Workflows on Chunked-Prefill Engines

Shared agentic serving clusters mix workflows with distinct compute, memory, and fan-out shapes. Short API agents run rapid loops with small incremental prompts and terse JSON outputs. Iterative coding loops execute dozens of edit-and-test turns with steadily growing contexts and high cross-turn prefix reuse. Parallel fan-out and multi-wave research DAGs issue concurrent retrieval branches that synchronize at join barriers before generating a synthesis response. Tree search and multi-stage pipelines have less length skew. Across all of these patterns, each program alternates between GPU inference and external tool execution.

Modern serving engines such as vLLM V1 [2] combine continuous batching [1], chunked prefill [3], prefix caching [4], and native host-memory KV offloading. Requests holding GPU HBM KV blocks form the running set $\mathcal{R}$, covering both active decoders and partially prefilled prompts. Newly arrived requests without HBM blocks wait in $\mathcal{W}$. On each iteration, the scheduler serves $\mathcal{R}$ first and admits waiting requests up to the per-step token budget $B_{\text{chunk}}$ (8,192 tokens by default) and available HBM blocks. All scheduled decode and prefill tokens run in one fused forward pass. With CPU KV offloading enabled, evicted warm blocks spill to host DRAM and reload asynchronously over PCIe upon reuse, avoiding recomputation at the cost of PCIe bandwidth and reload stalls.

### 2.2 Limits of Request-Level and Outer-Loop Scheduling

Pure decode steps are bound by HBM memory bandwidth, whereas prefill chunks are bound by matrix compute. With 12 active decodes on 48 GB RTX A6000 GPUs, adding an 8,192-token prefill chunk multiplies iteration latency by 22.4× on Qwen3-30B-A3B and 44.3× on Llama-3.1-8B (Figure 1a). Consider a short tool-calling turn needing roughly 40 output tokens (about 1.2 s of uninterrupted decoding) before calling an external tool. If parallel retrieval branches carrying multi-thousand-token documents enter the running batch mid-generation, every mixed step stalls that decoder by roughly a second, stretching a 1.2 s turn past ten seconds.

Figure 1b illustrates why two simpler designs leave large latency reductions uncaptured. First, waiting-queue ordering alone cannot protect active decodes once heavy prefills enter $\mathcal{R}$. Under moderate-to-heavy load, chunked prefills accumulate inside $\mathcal{R}$ and queue reordering has little effect: on Llama-8B TreeSearch, queue-only ordering is no better than FCFS (+0.7%), while in-iteration deferral cuts Mean JCT by 20.8%. Second, request-level deferral (Req-Level Gate) ignores program boundaries: each decoding sibling votes separately to hold incoming prefills, amplifying hold pressure by fan-out width and delaying each program's large cold join prefill (quantified in Section 4.4).

Outer-loop program schedulers tackle complementary concerns, including KV TTL pinning [9], concurrency admission [12], [7], and attained-service ordering [8], [11], but leave step-by-step prefill-decode batching to the engine. Policies that demote long-running coding loops by attained service can also displace warm prefixes from HBM, turning fast prefix-hit turns into recomputation stalls.

---

## 3. Horizon Design

Figure 2 shows Horizon inside vLLM's asynchronous scheduling loop. At every iteration, the CPU control plane runs four steps: tracking active program phases (§3.1), querying the online survival estimator (§3.2), computing remaining program phase times (§3.3), and applying program-grouped queue ordering with selective, zero-recomputation prefill deferral (§3.4). Horizon's priority is the GPU time a program still needs in its current phase; programs that need little are served first so they return to their tools, or finish, sooner.

> **Figure 2** (`figures/fig2_architecture.pdf`): Horizon system architecture. Standard metadata feeds a unified grammar-ready waiting queue sorted by program prefill time $W_P^{\mathrm{pf}}$. Inside vLLM's `AsyncScheduler`, active decodes advance every step while deferred prefill chunks $G$ are hidden with HBM KV blocks preserved (zero recomputation). A CPU control plane updates a four-level right-censored Kaplan–Meier + Pareto(2) survival estimator, aggregates program phase time $W_P$, and gates prefills via a multi-step lookahead test.

### 3.1 Tracking Active Program Phases

Let $\mathcal{R}$ and $\mathcal{W}$ denote the running set and unified waiting queue at a scheduling step. Program $P$'s active GPU phase is the set of its requests inside the engine:

$$\mathcal{F}(P) = \{ r \in \mathcal{R} \cup \mathcal{W} \mid P(r) = P \}. \tag{1}$$

A serial turn puts one request in $\mathcal{F}(P)$, whereas a parallel fan-out wave puts every queued or running branch in $\mathcal{F}(P)$. Calls waiting on external tools consume no GPU cycles and are excluded until their successor returns with the same program identifier.

Horizon requires no offline length model, workflow graph declaration, or user SLO. Table 1 lists the three standard request fields and derived quantities. A session identifier (`prog_id`) groups concurrent calls under $P$ (defaulting to the request ID if absent). An input-delta hint (`new_tokens`, $N_{\text{new}}$) estimates newly appended tokens beyond the longest shared prefix with the parent call. When CPU KV offloading is active and a request has not been preempted, vLLM's local prefix tree hides CPU-tier hits from scheduler subclasses, so Horizon caps remaining uncached prefill length as

$$L_p(r) = \min\!\big(\max(0, L_{\text{prompt}} - \max(L_{\text{comp}}, H_{\text{local}})),\, N_{\text{new}}\big). \tag{2}$$

A binary HTTP grammar flag (`structured`, $s \in \{0,1\}$) separates schema-constrained JSON tool outputs from free text.

**Table 1. Request inputs and scheduling quantities in Horizon.**

| Symbol / Field | Source | Role in Scheduling |
| :--- | :--- | :--- |
| $P, Q$ (`prog_id`) | Session metadata | Groups engine requests into phase $\mathcal{F}(P)$ |
| $N_{\text{new}}$ (`new_tokens`) | Input delta | Bounds uncached prefill length $L_p(r)$ |
| $s \in \{0,1\}$ | HTTP grammar flag | Separates JSON tool calls from free text |
| $m(a)$ | Online estimator | Conditional mean residual $\mathbb{E}[Y - a \mid Y > a]$ |
| $W_P^{\mathrm{pf}},\, W_P$ | Phase model | Prefill queue key and full deferral rank |
| $U(h)$ | Lookahead scan | Higher-priority programs with a decoder exiting in $h$ s |

**Table 2. Deployment-calibrated step constants ($B_{\text{chunk}} = 8192$).**

| Model (Hardware) | $s_{\text{tok}}$ (s/tok) | $t_{\text{base}}$ (ms) | $t_{\text{seq}}$ (ms/req) | $t_{\text{kv}}$ (s/tok) |
| :--- | :---: | :---: | :---: | :---: |
| Llama-3.1-8B (1×A6000) | $1.517\times 10^{-4}$ | 22.61 | 0.507 | $1.70\times 10^{-7}$ |
| Qwen3-30B-A3B (2×A6000) | $8.33\times 10^{-5}$ | 7.90 | 0.930 | $1.07\times 10^{-7}$ |
| Llama-3.3-70B (8×A800) | $1.25\times 10^{-4}$ | 23.50 | 0† | $4.20\times 10^{-8}$ |
| GLM-4.5-Air (8×A800) | $6.145\times 10^{-5}$ | 9.11 | 0.715 | $1.88\times 10^{-8}$* |

†On TP8 Llama-3.3-70B the per-sequence slope was below probe noise ($t_{\text{seq}} = 0$). *Launcher default for GLM-4.5-Air.

### 3.2 Online Residual Decode Estimator

Because agentic outputs are heavy-tailed, point-estimate residuals collapse once a generation outlives its expected length. Horizon instead estimates the conditional expected remaining decode tokens $m(a) = \mathbb{E}[Y - a \mid Y > a]$ online using a four-level backoff chain of survival curves, inspired by backoff smoothing [27].

Each request maps to a finest-to-coarsest key chain over $\log_2$-discretized observables:

$$k_1 = \big(s, \lfloor\log_2 N_{\text{new}}\rfloor, \lfloor\log_2 L_{\text{prev}}(P)\rfloor\big), \quad k_2 = \big(s, \lfloor\log_2 N_{\text{new}}\rfloor\big), \quad k_3 = (s,), \quad k_4 = (), \tag{3}$$

where $L_{\text{prev}}(P)$ is the output length of $P$'s most recently completed call (first-turn calls start at $k_2$). Non-aborted completed lengths $Y_r$ update every bucket along the chain, each retaining a sliding window of $W = 4096$ samples. When querying an active decoder of age $a$, Horizon picks the finest bucket with $\text{at\_risk}(a) \ge n_{\min} = 5$. Fine buckets separate JSON tool calls from long free-text answers; a bucket with too few samples falls back to its parent.

Once per second off the hot path, each bucket refits its survival function $S(t) = \Pr(Y > t)$ by pooling completed lengths $\{y_1, \dots, y_{n_e}\}$ with active decoders $\{a_1, \dots, a_{n_c}\}$ right-censored at their attained ages ($Y_j > a_j$). Over sorted unique lengths $0 = t_0 < t_1 < \dots < t_L$ with $t_L = \max(\max_i y_i, \max_j a_j)$, $d_k$ completions at $t_k$, and one pseudo-observation at $+\infty$, the Kaplan–Meier estimator [26] gives:

$$n_k = \#\{i : y_i \ge t_k\} + \#\{j : a_j \ge t_k\} + 1, \qquad S(t_k) = S(t_{k-1})(1 - d_k / n_k), \tag{4}$$

with $S(0) = 1$. Including live right-censored calls keeps long-running requests in the estimate rather than biasing $S(t)$ solely toward short completions. Past $t_L$, Horizon splices a Pareto($\alpha$) tail $S(t) = S(t_L)(t_L/t)^\alpha$ with $\alpha = 2$, the smallest integer exponent with a finite mean, which avoids noisy tail-shape fitting and yields a linear tail expectation.

Precomputing reverse suffix integrals $I_j = \int_{t_j}^{\infty} S(u)\,du$ from $I_L = S(t_L) t_L$ gives $O(1)$ lookup:

$$m(a) = \begin{cases} \dfrac{I_{j+1} + S(t_j)(t_{j+1} - a)}{S(t_j)}, & t_j \le a < t_{j+1}, \\[6pt] a, & a \ge t_L. \end{cases} \tag{5}$$

If a runaway generation crosses $t_L$, its estimated residual grows linearly with age instead of collapsing to one token, releasing deferred prefills automatically. All estimator parameters ($n_{\min}=5$, $W=4096$, $\alpha=2$, 1 s refit cadence) stay fixed across all models and workloads.

### 3.3 Program Phase Time and Single-Step Delay

In vLLM's asynchronous scheduler, CPU scheduling overlaps the GPU forward pass and compresses host-side inter-call intervals to sub-millisecond durations (0.6 ms in our Qwen3-30B-A3B TP2 probes vs. 16–23 ms actual step times). Horizon therefore estimates pure-decode step latency from the active decode count $b = |\mathcal{D}|$ and total running context $C_{\text{run}} = \sum_{r \in \mathcal{R}} L_{\text{comp}}(r)$ using the calibrated constants in Table 2:

$$t_d = t_{\text{base}} + t_{\text{seq}}\cdot \max(1, b) + t_{\text{kv}}\cdot C_{\text{run}}. \tag{6}$$

Using $t_d$ and $m(a)$, Horizon computes program $P$'s remaining GPU time for its current phase:

$$W_P = \sum_{r \in \mathcal{F}(P)} L_p(r)\cdot s_{\text{tok}} + \max_{r \in \mathcal{F}(P)} \big(m(a_r)\cdot t_d\big). \tag{7}$$

Prefill sums across siblings because $B_{\text{chunk}}$ is a serial compute pool; decode takes the maximum because continuous batching advances concurrent siblings together until the slowest exits. For waiting-queue ordering, Horizon uses the deterministic prefill key $W_P^{\mathrm{pf}} = \sum_{r \in \mathcal{F}(P)} L_p(r) s_{\text{tok}}$ (grouping siblings and breaking ties by earliest program arrival), avoiding jitter from noisy unstarted decode estimates $m(0)t_d$. Inside the deferral gate, Horizon compares full $W_P$ so active decoders ($W_P^{\mathrm{pf}} = 0$) and prefilling programs share one time scale.

The intuition is simple. Holding a prefill for one step does not remove its work; it slides the whole run of chunks one step later. A decoder that keeps running through the entire window sits in the same number of mixed steps either way, so the hold neither helps nor hurts it. Only decoders that would have finished while the chunks were running gain: they see one fewer slow mixed step before they exit. A hold pays off when their combined saving exceeds the one step the held prefill waits.

To make this precise, treat each active decoder's conditional mean residual $m(a_d)$ as an approximate exit step and ignore new arrivals across a short pause window. A candidate prefill $v$ needing $m_v = \lceil L_p(v)/B_{\text{chunk}} \rceil$ chunks adds $\Delta = B_{\text{chunk}} s_{\text{tok}}$ to each mixed step. Compare admitting $v$ immediately (chunks on steps $1, \dots, m_v$) against deferring $v$ by one pure-decode step (chunks on steps $2, \dots, m_v + 1$). On overlapping middle steps $\{2, \dots, m_v\}$, every surviving decoder pays the same $\Delta$ under both schedules, so those terms cancel (telescoping cancellation). Decoders lasting past $m_v$ steps shift $\Delta$ from step 1 to step $m_v+1$ with zero net change. Only decoders exiting within $m_v$ steps save $\Delta$, while $v$ pays one pure-decode step $t_d$. Hence, a one-step hold lowers total phase time iff $\#\{d : m(a_d) \le m_v\}\cdot \Delta > t_d$.

### 3.4 Lookahead Deferral Policy and Engine Integration

One-step lookahead misses multi-step wins when several short programs need tens of decode steps while a heavy prefill takes only one or two chunks. To cover longer windows without simulating future batches, Horizon considers ordered candidate exit horizons $h = T_{d,k}$ drawn from active decoders $d \in \mathcal{D}$ of strictly higher-priority distinct programs ($W_{P(d)} < W_{P(v)}$, $P(d) \neq P(v)$), sorted ascending by $T_d(d) = m(a_d) t_d$.

Running $v$'s full remaining prefill $T_p(v) = L_p(v)s_{\text{tok}}$ now delays every higher-priority program finishing within $T_{d,k}$ by $T_p(v)$, whereas holding $v$ until $T_{d,k}$ delays $v$'s single program by $T_{d,k}$. Rather than waiting for a program's slowest sibling to exit, our online check counts a program as a beneficiary as soon as its earliest active decoder reaches $T_d(d) \le T_{d,k}$:

$$U(T_{d,k}) = \big|\{ Q \neq P(v) \mid W_Q < W_{P(v)},\; \exists d \in Q : T_d(d) \le T_{d,k} \}\big|. \tag{8}$$

This optimistic count makes holds more likely than whole-phase ($\max$) counting; we keep $\max$ in $W_P$ only for ranking. Horizon defers $v$ on the current step if any horizon $k$ satisfies:

$$U(T_{d,k})\cdot T_p(v) > T_{d,k}. \tag{9}$$

This check enforces three structural rules: only higher-priority programs can hold $v$; counting unique program IDs stops $K$ decoding siblings from voting $K$ times; and excluding $Q = P(v)$ prevents a program's decoding branch from blocking its own prefilling sibling. Because it replaces stochastic exit times with conditional means and omits arrivals in $(0, T_{d,k}]$, it is an online heuristic rather than an optimal stochastic controller.

```text
Algorithm 1: Horizon Per-Iteration Loop (AsyncScheduler.schedule)
Input: Running set R, waiting queue W, constants (s_tok, t_base, t_seq, t_kv), estimator E
 1: Merge grammar-ready, non-async-KV requests from skipped_waiting into W
 2: for r in R U W: compute L_p(r), age a_r, and 4-level key chain K(r)
 3: Partition D = {r in R : L_p(r)=0} and V = {r in R : L_p(r)>0} U W
 4: Compute W_P^pf = sum_{r in F(P)} L_p(r)*s_tok; group W by P, sort by (W_P^pf, first_arrival(P))
 5: if 1 s elapsed: refit KM + Pareto(2) tables in E with completed + censored D
 6: Update t_d <- t_base + t_seq*max(1, |D|) + t_kv*sum_{r in R} L_comp(r)
 7: for active P: W_P <- W_P^pf + max_{r in F(P)} m(a_r)*t_d
 8: G <- empty
 9: for v in V:
10:   T_p(v) <- L_p(v)*s_tok; H_v <- sort_asc{(T_d(d), P(d)) : d in D, W_{P(d)} < W_{P(v)}, P(d) != P(v)}
11:   U <- empty
12:   for (T_{d,k}, Q_k) in H_v:
13:     U <- U U {Q_k}
14:     if |U|*T_p(v) > T_{d,k}: G <- G U {v}; break
15: Hide G intersect R and G intersect W; decrement max_num_running_reqs by |G intersect R|
16: try: out <- super().schedule()
17: finally: restore R, prepend G intersect W to W, restore max_num_running_reqs
18: on_free(r, ok): insert Y_r into E[K(r)]; L_prev(P(r)) <- Y_r
```

Algorithm 1 shows Horizon's integration into vLLM's `AsyncScheduler`. Step 1 merges grammar-ready structured requests from vLLM's secondary queue (`skipped_waiting`) into $\mathcal{W}$, excluding requests waiting on asynchronous remote KV loads, so constrained JSON tool calls obey program-grouped ordering. Step 15 temporarily hides deferred running chunks $G \cap \mathcal{R}$ while keeping their HBM KV blocks allocated; resuming them requires zero KV recomputation. Decrementing `max_num_running_reqs` by $|G \cap \mathcal{R}|$ preserves concurrency limits. Per-step CPU complexity is $O(|V|\,|\mathcal{D}|\log|\mathcal{D}| + |\mathcal{W}|\log|\mathcal{W}|)$, operating over bounded active sets ($|\mathcal{D}| \le 64$; $|\mathcal{W}|$ bounded by queued requests).

---

## 4. Evaluation

### 4.1 Experimental Setup

**Models and hardware.** We evaluate four open-weight BF16 models on vLLM V1 with asynchronous scheduling, chunked prefill ($B_{\text{chunk}} = 8192$), prefix caching, `max_num_seqs=64`, GPU memory utilization 0.88, output cap 4,096 tokens, and native CPU KV offloading:

- **Llama-3.1-8B-Instruct** [23] (Dense, TP1, 131K ctx, 50 GiB offload) on 1×48 GB RTX A6000;
- **Qwen3-30B-A3B** [24] (MoE, TP2, 65K YaRN ctx, 100 GiB offload) on 2×48 GB RTX A6000;
- **Llama-3.3-70B-Instruct** [23] (Dense, TP8, 65K ctx, 200 GiB offload) on 8×40 GB A800-SXM4;
- **GLM-4.5-Air** [25] (106B-A12B MoE, TP8, 65K ctx, 200 GiB offload) on 8×40 GB A800-SXM4.

**Workloads.** We evaluate three primary multi-workload benchmarks under open-loop Poisson arrivals (3,600 s per-request timeout): (1) *All-6 Uniform* combines six equal classes (1/6 each): `api_agent`, `swe_loop`, `deep_research`, `dr_multiwave`, `tree_search`, and `pipeline` ($N=60$–$72$; $N=180$ at 106B). (2) *Suite-Mixed* models skewed multi-tenant traffic: 60% `api_agent`, 15% `swe_loop`, 15% `deep_research`, and 10% `pipeline` ($N=80$–$120$; $N=240$ at 106B). (3) *SWE-bench Verified* runs multi-turn localization, editing, and check loops ($K \in \{1,4\}$ rollouts) from real SWE-bench Verified issue prompts [21], [22] ($N=40$–$48$; $N=120$ at 106B). The harness replaces Docker test execution with `py_compile`; it preserves prompt sizes, context growth, and tool latencies.

To isolate mechanisms without cross-class confounding, we run *12 standalone single-class ablations* (all six classes separately on Qwen3-30B-A3B and Llama-3.1-8B) and *two 5-point arrival-rate sweeps* on Suite-Mixed. Each standalone cell is sized so that FCFS completes all programs within 3,600 s. For `swe_loop` on 8B this gives $N=20, \lambda=0.015$; at $N=40, \lambda=0.04$, FCFS Mean JCT reaches 5,779.5 s and 6 of Horizon's 40 programs fail at the first call (9 unrecorded).

**Baselines (in-testbed reimplementations).** To run every policy under identical vLLM V1 engine flags, we reimplement four published program-aware baselines in our testbed: **Autellix** [8] (non-preemptive program-level least-attained-service ordering without active displacement), **MARS** [11] (client-side admission control with window hysteresis plus in-engine multilevel feedback continuation queues), **CONCUR** [12] (client-side congestion-based concurrency control using AIMD windows over active programs), and **ThunderAgent** [7] (client-side KV-aware admission with exponential-decay occupancy and pause/resume priority recovery). All baselines share the same engine backend and request timeout as default vLLM **FCFS** and **Horizon**. For ablations, we compare Horizon against six single-change variants: **Point** (point-estimate residual replacing KM+Pareto), **FlatKM** (single global pool replacing 4-level backoff), **NoCensor** (completed calls only, omitting live right-censored ages), **NoGate** ($W_P^{\mathrm{pf}}$ queue ordering only, deferral disabled), **ShortHorizon** (single-horizon deferral rule $T_d < T_p$), and **ReqGate** (request-level deferral without program-level phase aggregation).

**Statistical methodology.** Horizon's Mean JCT change vs. FCFS carries 95% paired bootstrap confidence intervals (2,000 resamples). Because autoregressive generation introduces output-length variance across runs (including occasional 4,096-token cap hits), single-run raw means are not exact deterministic replays. For every standalone ablation pair we fit $\Delta\text{JCT} = \alpha + \beta\,\Delta\text{out}$ (arm minus Horizon) across common completed programs and report $\alpha$ as a percentage of Horizon's mean (positive means Horizon is faster at equal output). On the uncontended `8b_api_agent` calibration cell (queue wait 0.0 s, ITL 30 ms), raw drift reaches 13.8% (`NoGate`) and shrinks to $|\alpha| \le 2.8\%$ across ablation arms (3.1% for FCFS vs. Horizon); we therefore treat $|\alpha| < 3\%$ as an effective tie when interpreting ablation effects.

### 4.2 End-to-End Main Results

**Table 3. Main end-to-end comparison across nine full-baseline configurations (Mean Program JCT in seconds; change vs. FCFS in parentheses). Every cell achieved 100% completion (0 failures). Bold marks the best policy per row. GLM-4.5-Air rows are a scale study comparing Horizon with FCFS only.**

| Model (Hardware) | Workload ($N, \lambda$) | FCFS | Autellix | MARS | CONCUR | ThunderAgent | Horizon (Ours) | 95% CI vs. FCFS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Llama-3.3-70B (8×A800, TP8) | All-6 Uniform (72, 0.40) | 742.9 | 661.8 (-10.9%) | 773.2 (+4.1%) | 731.7 (-1.5%) | 686.5 (-7.6%) | **558.6 (-24.8%)** | [-34.4, -15.8] |
| | Suite-Mixed (100, 0.50) | 595.0 | 514.1 (-13.6%) | 459.0 (-22.9%) | 490.1 (-17.6%) | 497.0 (-16.5%) | **385.0 (-35.3%)** | [-46.9, -23.9] |
| | SWE-bench Verif. (48, 0.28) | 1169.3 | 3497.4 (+199.1%) | 794.4 (-32.1%) | 672.3 (-42.5%) | **646.5 (-44.7%)** | 746.2 (-36.2%) | [-44.2, -28.3] |
| Qwen3-30B-A3B (2×A6000, TP2) | All-6 Uniform (72, 0.20) | 797.8 | 657.6 (-17.6%) | 837.7 (+5.0%) | 873.9 (+9.5%) | 789.1 (-1.1%) | **583.1 (-26.9%)** | [-34.4, -19.8] |
| | Suite-Mixed (120, 0.30) | 946.5 | 686.2 (-27.5%) | 717.0 (-24.2%) | 817.6 (-13.6%) | 758.7 (-19.9%) | **416.5 (-56.0%)** | [-63.7, -48.2] |
| | SWE-bench Verif. (48, 0.15) | 1147.7 | 1077.5 (-6.1%) | 889.5 (-22.5%) | 814.5 (-29.0%) | 886.2 (-22.8%) | **689.0 (-40.0%)** | [-47.0, -33.4] |
| Llama-3.1-8B (1×A6000, TP1) | All-6 Uniform (60, 0.08)§ | 1867.7 | 1627.8 (-12.8%) | 1567.7 (-16.1%) | 1531.3 (-18.0%) | 1464.3 (-21.6%) | **1131.9 (-39.4%)** | [-48.3, -30.7] |
| | Suite-Mixed (80, 0.10) | 825.2 | 683.1 (-17.2%) | 685.1 (-17.0%) | 874.5 (+6.0%) | 761.6 (-7.7%) | **522.9 (-36.6%)** | [-48.9, -23.9] |
| | SWE-bench Verif. (40, 0.06) | 1856.4 | 4561.9 (+145.7%) | 1356.8 (-26.9%) | 1440.3 (-22.4%) | 1331.2 (-28.3%) | **1082.6 (-41.7%)** | [-49.0, -33.9] |
| GLM-4.5-Air 106B (8×A800, TP8) | All-6 Uniform (180, 0.80) | 1699.0 | — | — | — | — | **825.4 (-51.4%)** | [-55.8, -46.8] |
| | Suite-Mixed (240, 1.00) | 1442.4 | — | — | — | — | **572.6 (-60.3%)** | [-65.1, -55.6] |
| | SWE-bench Verif. (120, 0.50) | 2201.1 | — | — | — | — | **1446.3 (-34.3%)** | [-40.0, -28.6] |

§On 8B All-6, retrieval seed differed across sub-batches (FCFS/ThunderAgent/Horizon: seed 1; others: seed 0); a matched seed-0 check yields FCFS 2,017.8 s, ThunderAgent 1,401.9 s (−30.5%), Horizon 1,151.3 s (−42.9%).

> **Figure 3** (`figures/fig3_main_e2e.pdf`): Normalized Mean Program JCT (FCFS = 1.0, lower is better) across all four models. Bars above 1.30× are clipped with ratios inside (Autellix SWE-bench: 3.0× at 70B, 2.5× at 8B). Horizon ranks first on eight of nine full-baseline cells and cuts Mean JCT by 34.3%–60.3% on GLM-4.5-Air 106B.

Table 3 and Figure 3 show the end-to-end results; every reported cell achieved 100% completion. Across the nine full-baseline configurations, Horizon lowers Mean Program JCT by 24.8%–56.0% relative to FCFS and ranks first on eight of nine cells. The largest gain is on MoE Suite-Mixed (−56.0%); on the dense models, SWE-bench Verified gains slightly exceed Suite-Mixed gains. On All-6 Uniform, Horizon leads the runner-up by 9.3–17.8 percentage points. On GLM-4.5-Air 106B under heavy open-loop load ($N=120$–$240$), Horizon reduces Mean JCT by 34.3%–60.3% and the Suite-Mixed median from 884.1 to 120.5 s.

Non-preemptive Autellix degrades sharply on long linear coding loops (up to +199.1% on SWE-bench Verified): least-attained-service ordering admits young jobs ahead of older long-context chains, driving HBM contention and mean ITL to 412 ms at 70B. MARS and CONCUR improve SWE-bench through admission throttling, yet lag Horizon by 12–43 percentage points on All-6 and Suite-Mixed because they leave in-batch prefill interference unmanaged.

The sole cell where Horizon trails external baselines is **Llama-3.3-70B SWE-bench Verified**, where ThunderAgent and CONCUR both finish ahead (Table 3). SWE-bench consists of homogeneous long-context chains with high prefix reuse and no short-versus-long skew. On 8×A800 pure decode is fast (33.0 ms ITL under Horizon), and the iteration gate delays newly arriving chains about twice as long end to end as outer concurrency control does: mean first-call latency is 414.3 s under Horizon, almost all of it in-engine, versus 180.4 s under ThunderAgent (171.9 s client admission wait plus 8.5 s in-engine) and 229.0 s under CONCUR (221.8 s plus 7.2 s). This result suggests that outer concurrency control addresses a regime that inner-loop deferral does not; we did not evaluate their combination.

### 4.3 Arrival-Rate Scaling

> **Figure 4** (`figures/fig4_arrival_scaling.pdf`): Five-point arrival-rate scaling on Suite-Mixed showing absolute Mean Program JCT (s) vs. $\lambda$. Vertical dotted markers ("main") denote anchor points taken from the main-matrix batch ($\lambda=0.10$ on 8B, $\lambda=0.30$ on MoE). Solid markers denote 100% completion; open markers denote 119/120 runs (means over 119 completed programs) from isolated 65K-context loop overflows, including Horizon at MoE $\lambda=0.60$. Horizon delays the onset of FCFS saturation across both models.

Figure 4 sweeps arrival rate $\lambda$ across five points on Suite-Mixed for Llama-3.1-8B ($N=80$, all 20/20 runs at 100%) and Qwen3-30B-A3B ($N=120$, 15/20 runs at 100% and five runs at 119/120 due to isolated 65K-context overflows, including Horizon at $\lambda=0.60$). At light 8B load ($\lambda=0.03$), all four policies cluster within 213–229 s; at $\lambda=0.05$, Horizon (365.8 s) is 5.5% slower than FCFS (346.8 s), showing slight overhead near the onset of contention. From $\lambda=0.08$ to $0.14$, FCFS rises from 674.3 s to 945.7 s while Horizon stays within 467.7–522.9 s (−50.5% at peak load, beating MARS by 155 s and ThunderAgent by 300 s). On MoE-30B, Horizon stays nearly flat from $\lambda=0.20$ to $0.60$ (404.1 to 449.3 s) while FCFS plateaus above 1,040 s (−56.8% at $\lambda=0.60$).

### 4.4 Mechanism Ablations and Micro-Analysis

Figure 5 summarizes all 12 standalone single-class ablations (95/96 arms at 100% completion) using output-adjusted paired $\alpha\%$ (positive favors Horizon; `*` marks 95% bootstrap CIs excluding zero). Table 4 adds the mixed-workload ablations (raw single-run deltas vs. FCFS). We summarize each mechanism in turn, treating $|\alpha| < 3\%$ as an effective tie per Section 4.1.

> **Figure 5** (`figures/fig5_ablation_mechanism.pdf`): Standalone six-class ablation analysis (12 configs × 8 arms). (a) Output-adjusted paired difference $\alpha\%$ (+ favors Horizon; `*` marks 95% bootstrap CI excluding zero; symmetric color scale clipped to $[-30\%, +30\%]$). †On `moe_swe_loop`, ReqGate failed 3/48 L0 requests at 3,600 s (imputation bounds [2,076, 2,291] s vs. Horizon 2,226 s). (b) Mean per-program longest single-call latency across all six branching DAG configs, showing how $W_P$ reduces cold-prefill waits relative to ReqGate.

**Table 4. Mixed-workload ablation matrix (raw Mean Program JCT change vs. FCFS). On 70B Suite-Mixed and SWE-bench we evaluate only gate-related variants (NoGate, ReqGate); estimator variants were run on 70B All-6. Bold marks the best recorded arm per row.**

| Workload (Model) | Horizon | NoGate | ReqGate | ShortHorizon | Point | NoCensor | FlatKM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| All-6 Uniform (Llama-70B) | -24.8% | -16.6% | -15.1% | **-26.6%** | +20.4% | -22.8% | -24.7% |
| Suite-Mixed (Llama-70B) | -35.3% | -30.5% | **-35.9%** | — | — | — | — |
| SWE-bench (Llama-70B) | **-36.2%** | -26.9% | -36.1% | — | — | — | — |
| All-6 Uniform (MoE-30B) | -26.9% | -4.7% | **-28.4%** | -25.6% | -12.2% | -22.9% | -26.1% |
| Suite-Mixed (MoE-30B) | -56.0% | -38.6% | -54.7% | -40.4% | -49.5% | **-56.2%** | -45.8% |
| SWE-bench (MoE-30B) | **-40.0%** | -31.8% | -37.6% | -38.6% | -37.3% | -36.5% | -35.4% |
| All-6 Uniform (Llama-8B)§ | -39.4% | -12.9% | **-49.7%** | -40.6% | — | -46.7% | -18.1% |
| Suite-Mixed (Llama-8B) | -36.6% | -32.0% | **-44.8%** | -36.0% | -7.2% | -36.7% | -32.5% |
| SWE-bench (Llama-8B) | -41.7% | -40.8% | **-42.2%** | -35.1% | -10.9% | -40.6% | -36.1% |

§Retrieval seed mismatch between Horizon (seed 1) and ablation arms (seed 0); see Table 3 for matched seed-0 check.

**Online residual estimator (M1).** The three estimator ablations differ sharply in effect. *(a) Point estimate.* `Point` replaces the survival curve with a naive point residual and should be read as a lower-bound strawman rather than a competitive predictor. Once a decode outlives its estimate, it looks one step from finishing and pins prefill holds, so `Point` has the highest queue wait on all six 8B cells. It is significantly worse in **8 of 12** standalone cells with no significant reversals; the extreme +542.7% on uncontended `8b_api_agent` reflects this collapse, not the size of a typical estimator gain. *(b) Flat vs. four-level backoff.* `FlatKM` keeps the survival curve and right-censoring but pools all calls in one bucket, so it is the tighter test of the estimator design. It is significantly worse on **6 of 12** cells (up to +16.5% on `8b_tree_search`), with one −2.6%\* tie on `8b_api_agent`, and trails by 10.2 pp on MoE Suite-Mixed and 21.4 pp on 8B All-6 (cross-batch). *(c) Right-censoring.* After output adjustment, `NoCensor` gives Horizon zero significant wins and two small losses (`8b_api_agent` −2.8%\*, `8b_pipeline` −4.8%\*), and stays within 4.0 pp on mixed workloads except 8B All-6 (7.3 pp, cross-batch). With $W=4096$ completed samples and only 10–60 concurrent decoders, censoring mainly shifts $S(t)$ at high ages already governed by the Pareto(2) tail, so its JCT effect is neutral; we keep it as a correctness safeguard, not a measured speedup.

**Program-level phase aggregation $W_P$ (M2).** The measured case for $W_P$ rests on branching programs. Across all six standalone branching DAG cells (`tree_search`, `deep_research`, `dr_multiwave` on MoE and 8B), Horizon beats `ReqGate` by **+15.1% to +30.9%** after output adjustment, plus **+10.0%** on `moe_pipeline`. The mechanism is cold-prefill protection (Figure 5b): when every decoding sibling votes separately, hold pressure grows with fan-out width and each program's large cold join prefill stalls. Averaged over programs, Horizon cuts the longest single-call latency by 30%–49%. These gains sit in the tail: per-program win rates span 41%–63% (sign tests non-significant), and the top 10% of programs carry 34%–68% of summed $\Delta\text{JCT}$.

The cost is higher warm-decode ITL: `ReqGate` has lower ITL in all 11 contended standalone cells (e.g., 25.7 vs. 68.9 ms on MoE MultiWave). On mixed 8B workloads this cost dominates, and `ReqGate` is faster in raw terms (−44.8% vs. −36.6% on 8B Suite-Mixed; Table 4), consistent with short `api_agent` bystanders paying the higher ITL. `ReqGate` also wins `8b_pipeline` (−11.3%\*; −10.8%\* for `NoGate`), where tight 1×A6000 memory and frequent long decodes ($\ge$1,000 tokens) raise Horizon's preemptions (25 vs. 11–12) and slow both cold and warm calls; Section 6 discusses this interaction.

**Lookahead prefill deferral (M3).** Enabling the gate beats `NoGate` beyond the 3% tie band in **5 of 12** standalone cells (up to +24.9%), with one further significant tie (+1.0%\*) and one significant loss (`8b_pipeline`, −10.8%\*). On mixed runs (Table 4), the gate gains 4.8–22.2 pp on MoE and 70B; on 8B the gains range from 0.9 pp (SWE-bench, within single-run noise) to 26.5 pp (All-6). The multi-step rule beats `ShortHorizon` significantly in **5 of 12** cells (up to +14.5%; one −1.2%\* tie) and by 15.6 pp on MoE Suite-Mixed, but `ShortHorizon` edges Horizon by 1.8 pp on 70B All-6 and 1.2 pp on 8B All-6.

**Output-length variance and worst-case waits.** On `moe_swe_loop`, Horizon's raw mean trails `Point` and `NoCensor` because 23 of its calls hit the 4,096-token cap (825K vs. 730K output tokens); after output adjustment both gaps vanish (−2.4%, −2.2%, non-significant). On the same cell `ReqGate` timed out on 3/48 first calls (L0) at 3,600 s; imputing 3,600 s to 3,600 s plus Horizon's JCT bounds its mean to [2,075.9, 2,290.9] s against Horizon's 2,225.6 s, so the comparison is inconclusive. Horizon's own worst-case L0 wait reached 3,418.7 s on `moe_swe_loop` and 1,556.3 s on `8b_swe_loop` (FCFS: 977.1 and 315.3 s); every phase-priority arm shows this tail under heavy single-chain overload.

### 4.5 Side Effect: HBM Prefix Locality and Tail Latency

> **Figure 6** (`figures/fig6_locality_tail.pdf`): (a) GPU HBM prefix hit share (%) and PCIe CPU-to-GPU reload reduction across six primary offloaded traces (engine Prometheus counters; 8B All-6 reflects the Table 3 cross-batch pair). (b) Program JCT CDF on Qwen3-30B-A3B Suite-Mixed ($N=120$, 100% ok): Horizon cuts median JCT from 676 s to 85 s and lowers P95 below FCFS, though its CDF plateaus near 0.86 around 1,300–1,500 s and ThunderAgent achieves lower P99 (1,934 s vs. 2,050 s).

Although Horizon has no custom eviction logic, deferring low-priority cold prefills shrinks the cold context competing for GPU HBM, so the warm prefixes of active tool loops stay resident across short tool gaps. Figure 6a shows the HBM prefix hit share rising on all six offloaded traces (e.g., 47.1% → 87.4% on MoE Suite-Mixed) and PCIe CPU-to-GPU reloads falling by 28.5% on 8B All-6 up to 99.8% on 70B Suite-Mixed. On GLM-4.5-Air 106B SWE-bench, the hit share rises from 35.1% to 93.2% and PCIe reloads fall from 17.64 to 0.99 TB (−94.4%).

Figure 6b plots the JCT CDF on Qwen3-30B-A3B Suite-Mixed. Horizon cuts median JCT by 87.4% and keeps P95 below FCFS (1,716.0 vs. 1,845.8 s); at P99 it beats MARS and FCFS but trails ThunderAgent (2,050.3 vs. 1,933.5 s). On Llama-8B SWE-bench, Horizon lowers P95 by 27.4% and P99 by 40.4%. The 70B Suite-Mixed run shows the other side of the trade-off: P50 falls by 91.0% (394.9 to 35.4 s), but P95/P99 rise to 1,727.7/1,863.7 s, slower than every baseline (ThunderAgent: 1,142.4/1,220.3 s), because shortest-remaining-phase ordering pushes the longest chains back.

---

## 5. Related Work

**Program-aware and agentic serving.** Parrot [5] uses Semantic Variables to expose inter-call data dependencies and shared prefixes to the server, while Teola [6] optimizes static multi-stage LLM application graphs end to end. Autellix [8] orders dynamic agent programs by attained service (PLAS/ATLAS) with cluster routing. Continuum [9] pins KV caches across tool gaps with predicted TTLs, and AgentScheduler [10] applies KV admission caps using application-supplied turn counts. Hermes [20] computes Gittins-index priorities over offline-profiled probabilistic demand graphs. ThunderAgent [7] handles program-level KV retention, tool reclamation, and pause/resume admission; MARS [11] combines admission control with multilevel feedback continuation queues; and CONCUR [12] regulates batch concurrency via congestion control. All operate outside the iteration loop. Horizon complements them by scheduling chunked-prefill batches per iteration without offline DAGs or demand profiling.

**Iteration-level scheduling and length uncertainty.** Sarathi-Serve [3] introduced fixed-budget chunked prefill to limit decode stalls. ConServe [13] and FlowPrefill [14] add operator- or layer-level preemption for co-serving and TTFT isolation. Adaptive chunk controllers rely on class labels [15], explicit request deadlines [16], or host-side decode-latency feedback [17]. Request-level schedulers handle heavy-tailed outputs via uncertainty-aware length predictions [18] or prediction-free tail-aware priority boosting [19]. Horizon combines online survival-based residual estimation, program-phase aggregation, and multi-step deferral inside chunked-prefill iterations.

---

## 6. Limitations and Future Work

**Metadata dependency.** Horizon relies on client-supplied `new_tokens` to bound uncached prefill work when CPU offloading is active because vLLM's local prefix tree hides CPU-tier hits from scheduler subclasses. Exposing the unified GPU+CPU prefix index inside the engine would remove that hint, leaving `prog_id` as the only client metadata.

**Priority-order tail latency and tight-HBM preemption.** Under sustained overload of long homogeneous chains (`moe_swe_loop`), phase-priority ordering pushes worst-case first-call wait to 3,418.7 s (vs. 977.1 s FCFS), and on 70B Suite-Mixed it raises P95/P99 above every baseline. Adding a simple cumulative pause-budget term inside the deferral check increased 70B SWE-bench Mean JCT by +12.5% in a separate run (accompanied by +13.9% more output tokens), which suggests pairing inner-loop deferral with an outer admission limit (such as CONCUR or ThunderAgent) or calibrated preemption-aware throttling. Separately, hiding deferred running chunks outside `self.running` while retaining their HBM KV blocks shields them from vLLM's preemption selector; under tight 1×A6000 memory with frequent long decodes (`8b_pipeline`), vLLM may evict an active decoder instead of a paused prefill. Exposing hidden chunks to low-cost preemption remains open work.

**Scope of evaluation.** Experiments used single-node servers (A6000 and 8×A800), open-loop harnesses, single-run standalone ablation cells, reimplemented baselines, and a `py_compile` harness for SWE-bench Verified rather than Docker unit tests. Our `Point` ablation is a deliberately naive baseline; comparing the survival estimator against stronger point or quantile length predictors, including distributional ones [18], is open. Multi-node disaggregated serving, production agent traces, and multi-seed replication across tighter memory tiers remain future work.

---

## 7. Conclusion

Horizon schedules multi-turn and branching agent programs inside vLLM's asynchronous iteration loop using standard request metadata and calibrated step constants. By aggregating each program's active GPU phase, estimating heavy-tailed decode residuals online via bucketed survival curves, and deferring prefills only when escaping programs outweigh the added wait, Horizon cuts Mean Program JCT by 24.8%–56.0% across nine full-baseline configurations (first on eight) and by 34.3%–60.3% on a 106B MoE model, while reducing PCIe KV reloads by up to 99.8% as a side effect. Twelve single-run class ablations support hierarchical survival-based estimation and lookahead gating. Program-level aggregation helps most on branching programs, where it protects cold join prefills, while request-level gating remains faster on mixed 8B workloads. The ablations also identify heavy single-chain overload and tight-memory pipelines as regimes where outer admission limits and preemption-aware deferral are needed.

---

## References

1. G.-I. Yu, J. S. Jeong, G.-W. Kim, S. Kim, and B.-G. Chun, "Orca: A Distributed Serving System for Transformer-Based Generative Models," in *Proc. USENIX OSDI*, 2022.
2. W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica, "Efficient Memory Management for Large Language Model Serving with PagedAttention," in *Proc. ACM SOSP*, 2023.
3. A. Agrawal, N. Kedia, A. Panwar, J. Mohan, N. Kwatra, B. S. Gulavani, A. Tumanov, and R. Ramjee, "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve," in *Proc. USENIX OSDI*, 2024.
4. L. Zheng, L. Yin, Z. Xie, C. Sun, J. Huang, C. H. Yu, S. Cao, C. Kozyrakis, I. Stoica, J. E. Gonzalez, C. Barrett, and Y. Sheng, "SGLang: Efficient Execution of Structured Language Model Programs," in *Proc. NeurIPS*, 2024.
5. C. Lin, Z. Han, C. Zhang, Y. Yang, F. Yang, C. Chen, and L. Qiu, "Parrot: Efficient Serving of LLM-based Applications with Semantic Variable," in *Proc. USENIX OSDI*, 2024.
6. X. Tan, Y. Jiang, Y. Yang, and H. Xu, "Teola: Towards End-to-End Optimization of LLM-based Applications," in *Proc. ACM ASPLOS*, 2025.
7. H. Kang, Z. Li, W. Xu, X. Yang, Y. Chen, J. Wang, B. Chen, T. Krishna, C. Xu, and S. Arora, "ThunderAgent: A Fast, Simple, and Program-Aware Agentic Inference System," in *Proc. ICML* (arXiv:2602.13692), 2026.
8. M. Luo, X. Shi, C. Cai, T. Zhang, J. Wong, Y. Wang, C. Wang, Y. Huang, Z. Chen, J. E. Gonzalez, and I. Stoica, "Autellix: An Efficient Serving Engine for LLM Agents as General Programs," arXiv:2502.13965, 2025.
9. H. Li, R. He, Q. Mang, Q. Zhang, H. Mao, X. Chen, H. Zhou, H. Zhang, A. Cheung, J. E. Gonzalez, and I. Stoica, "Continuum: Efficient and Robust Multi-Turn LLM Agent Scheduling with KV Cache Time-to-Live," arXiv:2511.02230, 2025.
10. C. Gao, K. Ye, Y. Wang, and C. Xu, "AgentScheduler: Serving Context-Growing Agents for CoAgent Workflows," in *Proc. IEEE INFOCOM* (to appear), 2027.
11. Y. Wang, T.-Y. Yang, H. Ye, Y. Xu, C. Guo, C. Wei, Q. Wang, D. Li, T. Chen, H. Li, D. Zhuo, and Y. Chen, "MARS: Towards High Goodput and Low KV Thrashing in Agent Serving under GPU Memory Constraints," arXiv:2604.26963, 2026.
12. Q. Chen, Z. Ye, T. Tang, P. Sun, B. Tian, G. Wang, S. Li, Y. Wen, Z. Han, and T. Zhang, "CONCUR: High-Throughput Agentic Batch Inference of LLM via Congestion-Based Concurrency Control," in *Proc. ICML*, 2026.
13. Y. Qiao, S. Yu, S. Anzai, H. Ma, S. Yang, Y. Wang, M. Kim, Y. Wu, Y. Zhou, J. Xing, J. E. Gonzalez, I. Stoica, and H. Xu, "ConServe: Fine-Grained GPU Harvesting for LLM Online and Offline Co-Serving," in *Proc. ICML* (arXiv:2410.01228), 2026.
14. C.-C. Hsieh, Z. Zong, X. Chen, J. Li, J. Zhai, and L. Wen, "FlowPrefill: Decoupling Preemption from Prefill Scheduling Granularity to Mitigate Head-of-Line Blocking in LLM Serving," arXiv:2602.16603, 2026.
15. B. Wan, J. Zhao, C. Jiang, C. Guo, and C. Wu, "Efficient LLM Serving on Hybrid Real-time and Best-effort Requests," arXiv:2504.09590, 2025.
16. S. Song, Q. Bai, J. Hao, K. Li, C. Wang, and J. Sun, "Deadline-Aware Adaptive Prefill Chunking for Efficient Large Language Model Serving," arXiv:2609.07883, 2026.
17. G. Agarwal, A. Garg, and I. Singhal, "Decode-Latency Feedback Prefill: A Model-Free Controller and Its Generalization Limits," arXiv:2609.38386, 2026.
18. H. Zheng, Y. Zhang, F. Fu, X. Zhou, H. Luo, H. Zhu, Y. Zhu, H. Wang, X. Yan, and J. Jiang, "Scheduling LLM Inference with Uncertainty-Aware Output Length Predictions," in *Proc. ICML* (arXiv:2604.00499), 2026.
19. Y. Li, Y. Chen, J. Chen, E. Choukse, H. Qiu, G. E. Suh, R. Fonseca, Z. Scully, and U. Gupta, "Beyond Prediction: Tail-Aware Scheduling for LLM Inference," in *Proc. ICML* (arXiv:2606.18431), 2026.
20. Y. Liu, Z. Gan, Z. Gan, W. Wang, C. Chen, Y. Shan, X. Chen, Z. Han, Y. Zhu, S. Sun, and M. Guo, "Efficient Serving of LLM Applications with Probabilistic Demand Modeling," *ACM Trans. Archit. Code Optim.*, 2025.
21. C. E. Jimenez, J. Yang, A. Wettig, S. Yao, K. Pei, O. Press, and K. Narasimhan, "SWE-bench: Can Language Models Resolve Real-World GitHub Issues?" in *Proc. ICLR*, 2024.
22. OpenAI, "Introducing SWE-bench Verified," 2024. [Online]. Available: https://openai.com/index/introducing-swe-bench-verified/
23. A. Grattafiori et al., "The Llama 3 Herd of Models," arXiv:2407.21783, 2024.
24. Qwen Team, "Qwen3 Technical Report," arXiv:2505.09388, 2025.
25. GLM Team, "GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models," arXiv:2508.06471, 2025.
26. E. L. Kaplan and P. Meier, "Nonparametric Estimation from Incomplete Observations," *J. Amer. Statist. Assoc.*, vol. 53, no. 282, pp. 457–481, 1958.
27. S. M. Katz, "Estimation of Probabilities from Sparse Data for the Language Model Component of a Speech Recognizer," *IEEE Trans. Acoust., Speech, Signal Process.*, vol. 35, no. 3, pp. 400–401, 1987.
28. OpenAI, "GPT-4 Technical Report," arXiv:2303.08774, 2023.
29. DeepSeek-AI, "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning," arXiv:2501.12948, 2025.
30. L. Huang, W. Yu, W. Ma, W. Zhong, Z. Feng, H. Wang, Q. Chen, W. Peng, X. Feng, B. Qin, and T. Liu, "A Survey on Hallucination in Large Language Models: Principles, Taxonomy, Challenges, and Open Questions," *ACM Trans. Inf. Syst.*, 2025.
31. N. F. Liu, K. Lin, J. Hewitt, A. Paranjape, M. Bevilacqua, F. Petroni, and P. Liang, "Lost in the Middle: How Language Models Use Long Contexts," *Trans. Assoc. Comput. Linguist.*, vol. 12, pp. 157–173, 2024.
32. J. Huang, X. Chen, S. Mishra, H. S. Zheng, A. W. Yu, X. Song, and D. Zhou, "Large Language Models Cannot Self-Correct Reasoning Yet," in *Proc. ICLR*, 2024.
33. S. Yao, J. Zhao, D. Yu, N. Du, I. Shafran, K. R. Narasimhan, and Y. Cao, "ReAct: Synergizing Reasoning and Acting in Language Models," in *Proc. ICLR*, 2023.
34. T. Schick, J. Dwivedi-Yu, R. Dessì, R. Raileanu, M. Lomeli, E. Hambro, L. Zettlemoyer, N. Cancedda, and T. Scialom, "Toolformer: Language Models Can Teach Themselves to Use Tools," in *Proc. NeurIPS*, 2023.
35. P. Lewis, E. Perez, A. Piktus, F. Petroni, V. Karpukhin, N. Goyal, H. Küttler, M. Lewis, W.-t. Yih, T. Rocktäschel, S. Riedel, and D. Kiela, "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," in *Proc. NeurIPS*, 2020.
36. S. G. Patil, H. Mao, F. Yan, C. C.-J. Ji, V. Suresh, I. Stoica, and J. E. Gonzalez, "The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models," in *Proc. ICML*, 2025.
37. N. Shinn, F. Cassano, A. Gopinath, K. Narasimhan, and S. Yao, "Reflexion: Language Agents with Verbal Reinforcement Learning," in *Proc. NeurIPS*, 2023.
38. A. Madaan, N. Tandon, P. Gupta, S. Hallinan, L. Gao, S. Wiegreffe, U. Alon, N. Dziri, S. Prabhumoye, Y. Yang, S. Gupta, B. P. Majumder, K. Hermann, S. Welleck, A. Yazdanbakhsh, and P. Clark, "Self-Refine: Iterative Refinement with Self-Feedback," in *Proc. NeurIPS*, 2023.
39. S. Yao, D. Yu, J. Zhao, I. Shafran, T. L. Griffiths, Y. Cao, and K. Narasimhan, "Tree of Thoughts: Deliberate Problem Solving with Large Language Models," in *Proc. NeurIPS*, 2023.
40. M. Besta, N. Blach, A. Kubicek, R. Gerstenberger, M. Podstawski, L. Gianinazzi, J. Gajda, T. Lehmann, H. Niewiadomski, P. Nyczyk, and T. Hoefler, "Graph of Thoughts: Solving Elaborate Problems with Large Language Models," in *Proc. AAAI*, 2024.
41. A. Zhou, K. Yan, M. Shlapentokh-Rothman, H. Wang, and Y.-X. Wang, "Language Agent Tree Search Unifies Reasoning, Acting, and Planning in Language Models," in *Proc. ICML*, 2024.
42. J. Yang, C. E. Jimenez, A. Wettig, K. Lieret, S. Yao, K. Narasimhan, and O. Press, "SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering," in *Proc. NeurIPS*, 2024.
43. Y. Shao, Y. Jiang, T. Kanell, P. Xu, O. Khattab, and M. Lam, "Assisting in Writing Wikipedia-like Articles From Scratch with Large Language Models," in *Proc. NAACL*, 2024.
44. T. Xie, D. Zhang, J. Chen, X. Li, S. Zhao, R. Cao, T. J. Hua, Z. Cheng, D. Shin, F. Lei, Y. Liu, Y. Xu, S. Zhou, S. Savarese, C. Xiong, V. Zhong, and T. Yu, "OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments," in *Proc. NeurIPS*, 2024.
