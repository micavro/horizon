# Related-Work Comparison: Agentix → Horizon

Prepared for the 2026-12-25 advisor meeting. Every cell was checked against the local English primary PDFs, and against `submissions/iwqos2027/horizon-paper-blind.md` for Horizon.

All eight systems in the main table serve tool-using agent workloads, so the table has no "tools" column.

**Workload: App Info?** asks whether the scheduler needs to be told the application up front: its class, its identity, or an offline per-application workflow template or demand profile. `Yes` means it does. `No` means it works from ordinary request metadata, such as a program/session ID.

## 1. Main Comparison Table

| Work (Venue/Year) | Workload: App Info? | Scheduling Policy | KV Management | Prediction |
| :--- | :---: | :--- | :--- | :--- |
| Agentix (formerly Autellix; NSDI'26) | No | Runs first the program that has received the least total GPU service so far; preempts, and promotes long-waiting programs | Sends a program's long requests to the engine that already caches its prefix; swaps preempted KV to CPU in one bulk copy | No |
| LLMSched (ICDCS'25) | Yes | Usually runs the job with the shortest estimated remaining time; sometimes first runs stages that reveal unknown durations or branches | No | Remaining stage durations and which workflow branches will run, updated as stages finish |
| Hermes (ACM TACO'26) | Yes | Probabilistic shortest-remaining-first: serves the app most likely to finish soonest per unit of GPU work spent | Loads an app's KV cache (and LoRA) onto the GPU before its next step arrives; eviction policy unchanged | Distribution of each app's remaining work and next steps, from offline profiles refined online |
| Continuum (ICLR'26) | No | Program-level first-come-first-served: a program that arrived earlier keeps its priority on every later turn | During a tool call, keeps the program's KV in GPU memory for a cost-benefit time limit, then evicts it | How long each tool call will take, from that tool's past durations |
| CONCUR (ICML'26) | No | Outside the engine, caps how many agents run at once; grows the cap slowly, halves it when the cache thrashes | No direct mechanism: engine's LRU eviction untouched; capping active agents indirectly keeps their KV resident | No |
| ThunderAgent (ICML'26) | No | Pauses whole programs when KV memory overflows, resumes them as it frees; tool-waiting programs paused first; any replica resumes | Keeps tool-waiting programs' KV, but its weight shrinks as the tool runs; frees the smallest contexts first | No |
| MARS (arXiv'26) | No | Outer: caps admitted sessions based on GPU KV pressure and CPU tool congestion. Inner: small, lightly served calls first, with aging | Briefly pins KV across a tool call if a warm resume pays off; under pressure, shrinks prefill chunks, then evicts low-priority, large sessions | No |
| **Horizon (Ours)** | **No** | **Favors programs needing the least remaining GPU time this phase; each step, delays large prefills when that lets short programs finish** | **Eviction unchanged; delayed prefills keep their GPU KV blocks (no recompute); higher prefix hit rate is a side effect** | **Remaining output length of running calls, estimated online from finished and in-progress calls** |

## 2. KV Management & Subtle Distinctions

- **Agentix** (`paper reading/all/Agentix*.pdf`, USENIX NSDI'26 proceedings)
  - *Scheduling.* Programs with one thread (PLAS) are ranked by the total GPU service they have received. For programs with parallel threads (ATLAS), service is measured along the critical path. Ranks are bucketed into discrete queues, and a program that has waited too long is promoted so it does not starve.
  - *KV.* Requests under 2048 tokens go to the least-loaded engine, because short prompts hit the shared system prompt anywhere. Longer requests are pinned to their program's engine. A preempted call's KV blocks are gathered into one contiguous GPU↔CPU transfer. Agentix does not keep KV across tool pauses, so end-of-turn eviction stays.
  - *Watch out.* Horizon's in-testbed Autellix baseline is non-preemptive. The paper's scheduler preempts.
- **LLMSched** (verified from the local PDF `paper reading/prodag/2504.03444-llmsched.pdf`, arXiv v2)
  - *What it needs.* A per-application Bayesian network, trained offline on recorded stage runtimes. This is why App Info = Yes.
  - *Scheduling.* An ε-greedy rule usually picks shortest-remaining-time-first. Otherwise it runs a stage whose result most reduces uncertainty, for example a planner whose output decides the downstream branches.
  - *KV.* None.
- **Hermes** (`paper reading/all/Efficient Serving of LLM Applications with Probabilistic Demand Modeling.pdf`, arXiv v1)
  - *What it needs.* About 1000 offline runs per application, stored as a demand-distribution graph (PDGraph). Estimates are refined online as upstream units finish.
  - *Scheduling.* For each app, Hermes computes the minimum over budgets Δ of: expected GPU work over the next Δ ÷ probability of finishing within Δ. The app with the lowest such cost per completion runs first. This "Gittins index" is the optimal mean-completion-time policy when sizes are known only as distributions. It reduces to shortest-remaining-first when sizes are certain.
  - *KV.* KV management is only prefetch. Background threads load the next unit's KV blocks (and LoRA adapters; for non-LLM steps, Docker containers) before that request arrives. A knob K controls how early to prefetch. Hermes is compared against LRU and waiting-queue prefetch, but it proposes no new eviction policy.
- **Continuum** (arXiv v6)
  - *KV.* KV management is direct. After a request that ends in a tool call, the KV is pinned for a TTL τ that maximizes P(tool finishes within τ) × benefit − memory cost. The benefit counts the avoided re-prefill or reload and the avoided re-queueing delay. The KV is evicted automatically when the TTL expires, and Continuum works with CPU offloading.
  - *Prediction.* It predicts per-tool durations from history, not from application identity.
- **CONCUR** (`paper reading/all/CONCUR*.pdf`, arXiv v1)
  - *Framing.* Agent-level admission control is CONCUR's main contribution. It is a scheduling (admission) mechanism, not a KV mechanism. It is a middleware layer outside the engine that decides how many agents may issue generation steps. It does not reorder requests: the paper argues that ordering cannot prevent thrashing in large offline batches.
  - *Algorithm.* The window W changes by AIMD. It grows by α = 2 when KV usage U < 0.2. It is multiplied by β = 0.5 when U > 0.5 and the hit rate is below its threshold.
  - *KV.* The engine's own KV management (LRU in the SGLang diagram) is untouched: no eviction changes, no pinning. KV is only the control signal and what the cap protects. Admitting fewer agents keeps the KV of idle, tool-paused agents from being LRU-evicted ("middle-phase thrashing").
  - *Scope.* The goal is offline batch throughput, not online latency.
- **ThunderAgent** (`literature/papers/thunderagent-2602.13692.pdf` §4, v3)
  - *Scheduling.* There is no in-engine priority among active programs; the engine batches them as usual. Every Δt, a monitor checks each replica: is the sum of active programs' contexts greater than the KV capacity? If memory overflows, it pauses whole programs, unbinding them and releasing their KV, until usage drops below the high watermark. When memory frees below the low watermark, it restores paused programs from a global waiting queue shared by all data-parallel replicas.
  - *Ordering.* Only pause and restore are ordered. The pause score is 1/c + [tool-waiting], so tool-waiting programs go first, then shorter contexts. The restore score is 1/c + [reasoning], so reasoning programs go first, then shorter contexts. A paused program's KV is assumed gone, so it can resume on any replica with free memory. This is load balancing, not KV-affinity routing.
  - *KV.* The capacity check counts a tool-waiting program's tokens with weight f(t), which decays exponentially with tool time. Exponential decay is the only valid form if tool time is memoryless (§F.1). Short tool waits therefore keep their KV, while long-idle KV becomes the first to be paused out. Within a group, the shortest contexts are paused first. Re-prefill cost grows roughly with c², so freeing ΔC tokens through many small contexts costs less total recompute than through one large one.
  - *Other.* It garbage-collects sandboxes and ports when a program terminates (§4.4); that is separate from KV. It does not predict tool time. The paper criticizes Continuum for mispredicting it.
- **MARS** (local `paper reading/all/MARS*.pdf` = arXiv:2604.26963 **v2**, 15 Jun 2026)
  - *Outer control plane.*
    - A load balancer orders the queue. By default it puts small sessions first. During CPU tool overload it favors long, GPU-heavy sessions. When only long sessions are queued, it packs whichever fit in free memory.
    - An admission window caps how many sessions are admitted. The window grows additively and shrinks multiplicatively on overload. It is driven by KV block usage plus CPU tool congestion (count of active tools and an EMA of tool time), and clamped by separate KV-derived and CPU-derived limits.
  - *Inner scheduler.* A multi-level feedback queue gives higher starting priority to calls with a smaller context. Calls are demoted as they use more GPU service. A call that waits too long is promoted.
  - *KV.*
    - Eviction follows the same priority: lowest priority first, then larger footprints.
    - If allocation fails, MARS first shrinks the prefill chunk, down to a single block.
    - Across a tool call it pins KV for a bounded interval, only when a warm resume is worth more than holding the memory.
    - Pinned contexts are reclaimed before any running request is preempted.
  - *Prediction.* None. The paper says it works "rather than predicting phase durations".
  - *Version discrepancy.* Horizon's ref [11] cites the title *"Towards High Goodput and Low KV Thrashing in Agent Serving under GPU Memory Constraints"*, with author T.-Y. Yang. v2 is retitled *"Efficient, Adaptive Co-Scheduling for Heterogeneous Agentic Systems"*, drops that author, and adds GPU–CPU co-scheduling. Horizon's description of the baseline (admission window + MLFQ continuation queues) still matches v2's core.
- **Horizon** (`submissions/iwqos2027/horizon-paper-blind.md`)
  - *KV.* The eviction policy is unchanged ("no custom eviction logic", §4.5). The one explicit KV action: a deferred running prefill is hidden for that step while its HBM KV blocks stay allocated, so resuming needs no recompute (§3.4, Alg. 1 step 15). Better HBM prefix locality is only a side effect: delaying cold prefills leaves warm tool-loop prefixes resident (e.g., hit share 47.1% → 87.4%; PCIe reloads down by up to 99.8%). Do not present it as KV pinning.
  - *Prediction.* The remaining-output estimate is a Kaplan–Meier survival curve with a Pareto(2) tail. It is fitted online, there is no offline model, and the only metadata needed is a program ID, a new-token hint, and a structured-output flag.

## 3. Optional Extension Table (other post-Agentix systems)

Same columns as the main table. KVFlow and Helium do not model tool calls: their workloads are fixed-prompt multi-agent workflows and batch LLM-only pipelines. HexAGenT and Astraea do model tool calls.

| Work (Venue/Year) | Workload: App Info? | Scheduling Policy | KV Management | Prediction |
| :--- | :---: | :--- | :--- | :--- |
| KVFlow (NeurIPS'25) | Yes | Engine's default order, but skips requests whose cached prefix is still loading from CPU, running ready ones first | Evicts KV of agents due to run furthest in the future (instead of LRU); prefetches upcoming agents' KV from CPU | Which agents run next and how soon, read from the declared workflow graph |
| Helium (SIGMOD'26) | Yes | Like a database query optimizer, assigns and orders LLM calls across GPUs to maximize shared-prefix reuse | Precomputes KV of prompt parts shared across a batch; caches outputs of repeated deterministic calls; LRU eviction | Each call's output length, from optional user-supplied profiles |
| HexAGenT (arXiv'26) | No | Runs first calls whose workflow is most at risk of missing its deadline; jointly picks prefill and decode GPUs | No direct policy: only checks decode GPUs have room for the KV and counts KV transfer time | Each call's output length (small proxy model) and prefill/decode/transfer times |
| Astraea (arXiv'25) | No | Multi-level queue demotes requests as they consume tokens; within a level, favors short jobs that have waited long | During tool waits, keeps KV when memory is ample; under pressure, picks keep, drop, or swap-to-CPU by least waste | Compute time of each step and tool latency by API category (mean of past calls) |

Notes on the extension rows:

- **KVFlow** needs the app's agent-step graph sent from the workflow frontend with every request, so App Info = Yes. The local PDF footer confirms NeurIPS 2025.
- **Helium** has the workflow declared in a DSL as a query-plan template. It explicitly excludes remote API calls. The local file is the arXiv v1 extended version and does not print SIGMOD.
- **HexAGenT** learns the workflow DAG online and refines its horizon as calls appear. It needs no template.
- **Astraea**:
  - *Within-level order.* The score is (wait + service) ÷ service ("highest response ratio next"). It acts like shortest-first until a long job has waited long enough.
  - *Prediction caveat.* In the evaluation, decode length comes from a per-segment ground-truth oracle.

## Verification Caveats

- **Venue labels** follow the brief. The local PDFs themselves confirm only **Agentix (NSDI'26)** and **KVFlow (NeurIPS'25)**. The other local files are arXiv preprints with no venue printed: LLMSched v2, Hermes v1, Continuum v6, CONCUR v1, ThunderAgent v3, MARS v2, Helium v1, HexAGenT v1, and Astraea v1.
- **Horizon's reference list** differs from the local PDFs in a few places. These are worth fixing before submission:
  - [8] cites "Autellix", arXiv 2025; the local copy is "Agentix", NSDI'26.
  - [12] uses a CONCUR title that differs from local v1.
  - [7] swaps the order of "Simple, Fast" in the ThunderAgent title.
  - [20] gives Hermes as TACO **2025**; the brief says TACO'26.
  - [11] has the MARS version mismatch described above.
