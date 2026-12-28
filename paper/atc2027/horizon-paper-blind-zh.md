# Horizon：面向智能体大模型服务的程序感知迭代级调度

**匿名作者**

## 摘要

智能体大语言模型（LLM）应用由多轮交互循环与并行分支构成，在 GPU 推理与外部工具调用之间反复切换。由于中间步骤不产生独立价值，用户真正关心的是整个工作流从首个请求发出到全部串行轮次与并行分支结束的端到端完成时间。然而，当共享 GPU 服务器并发处理多种智能体工作流时，现有推理引擎仍以孤立请求为单位执行每次迭代调度：长检索提示词会拉长活跃解码请求的步延迟，而请求级策略忽略了并行扇出同步栅栏与输出长度的重尾特征。

本文提出 Horizon——一种直接集成于 vLLM 异步调度循环内的工作流感知在线迭代调度器。Horizon 将同一工作流在引擎内的全部请求聚合为单个 GPU 执行阶段，借助融合已完成与在途请求的免训练在线估计器预测剩余解码长度，并协同编排等待队列顺序与逐迭代 prefill 暂缓，以加速短阶段程序完成。在覆盖 8B 至 106B 参数的四款稠密与混合专家（MoE）模型上，Horizon 在全部九组全基线配置中将平均端到端完成时间较默认 FCFS 降低 24.8%–56.0%（八组位居第一），在混合多工作流基准上优于我们对 Autellix、MARS、CONCUR 与 ThunderAgent 的复现实现；在高负载 106B MoE 负载下较 FCFS 降低 34.3%–60.3%。程序级聚合的收益主要体现在分支程序上，可防止大规模汇合 prefill 长期受阻。同时，本文如实报告 Horizon 落后的场景：请求级门控更快的混合 8B 负载、外层并发控制更优的 70B 同质代码循环，以及紧显存流水线单元。

---

## 1. 引言

近年来，大语言模型（LLM）在语言理解、逻辑推理与内容生成上取得了显著进步 [1], [2], [3], [4]，能够胜任的任务范围不断扩大。然而，仅靠一次孤立的问答调用，模型仍受限于知识时效与幻觉 [5]、长上下文有效利用退化 [6]以及缺乏外部反馈时难以自我校验 [7]等瓶颈。为了解决更复杂的现实问题，将多次模型调用与外部工具编排在一起的*智能体工作流*（agentic workflow，亦称智能体程序）正成为一种主流的新型应用范式 [8], [9], [10]。在这类工作流中，系统可以先拆解任务 [8]、调用搜索引擎或代码编译器等外部工具 [9], [10], [11]、根据执行反馈反复修改 [12], [13]，也可以分出多条并行子任务同步检索与推理，最后再汇总生成完整结果 [14], [15], [16]。通过多步协作与外部工具的互补，LLM 突破了单次推理的能力边界，开始广泛落地于软件修复 [17], [18]、深度调研 [19]与自动化办公及桌面操作 [20]等复杂场景。

随着这类应用走向普及，如何高效服务智能体工作流，成为大模型推理系统面临的自然需求。与传统的单轮对话不同，用户提交的一个任务往往会在后端展开为数十次相互关联的推理调用，而中间步骤的输出本身并不能直接交付给用户。这种范式转变改变了推理服务的基本单位：用户真正关心的，不是其中某一次模型调用有多快，而是整个工作流从启动到全部步骤完成、交付最终结果的端到端完成时间。

面向端到端完成时间来服务智能体工作流并不容易。首先，工作流的执行结构本身就很复杂：它既包含多轮前后依赖的串行循环，也包含需要同步等待的并行分支，中间还会频繁离开推理引擎去执行耗时不一的外部工具。其次，工作流的资源需求在运行时动态显现且差异悬殊。同一套服务集群往往同时处理多种工作流，有的每轮只需几十个词的简短工具指令，有的则会输入数千词的检索文档或生成长篇分析报告，而且单次输出长度呈明显重尾分布 [21]，难以提前静态预知。更关键的是，当多个工作流共享有限的 GPU 资源时，局部单请求视角会与整体端到端目标产生冲突：若调度器只看到彼此孤立的单个请求，就无从判断哪些请求归属同一工作流、哪个工作流即将完工，局部合理的安排反而可能拖慢整条任务链路。

围绕大模型推理与智能体服务，学术界和工业界已经展开了大量探索。在底层，vLLM [22]、SGLang [23] 等主流推理引擎通过连续批处理 [24]、分块 prefill [25]、前缀缓存和主机内存卸载大幅提升了单机吞吐。然而，它们仍以单个请求为单位组织每一步 GPU 计算：当一个携带长提示词的新请求进入批处理、与一批正在逐词解码的请求混批执行时，该步推理延迟会从数十毫秒飙升至超过一秒（图 1）；对于需要多轮快速交互的短工作流而言，这类干扰不断叠加，足以将整体耗时从几秒拉长到几分钟。在上层，Parrot [26]、Teola [27]、Autellix [28]、Continuum [29]、ThunderAgent [30]、MARS [31] 和 CONCUR [32] 等工作流感知系统已经开始围绕整个应用优化服务，分别解决了跨机路由、工具空窗期缓存留存、并发准入控制或外层排队顺序等问题。不过，它们主要作用于推理引擎外部，一旦请求进入引擎，GPU 每一步具体如何混批仍交给无状态的请求级调度器。而在引擎内部尝试缓解 prefill 与 decode 干扰的方案 [33], [34], [35]，又普遍依赖人工指定的任务类别、延迟截止时间或静态分块规则，难以适配开放的多工作流混合场景。

> **图 1** (`figures/fig1_step_inflation.pdf`): 在 48 GB RTX A6000 上，12 个活跃解码请求在不混入与混入单个 8,192-token prefill 分块时的单步迭代延迟。混入分块使 Qwen3-30B-A3B（TP2）与 Llama-3.1-8B（TP1）的单步延迟分别膨胀 22.4× 与 44.3×。

要在推理引擎的每一步迭代中实现面向工作流的调度，需要解决三个核心难题。第一，跨工作流的 prefill 与 decode 同步阻塞与组批权衡困难。在共享 GPU 上，同一迭代步通常会把来自不同工作流的 prefill 和 decode 请求打包同步执行。由于这些请求所属工作流的紧迫程度各不相同，将重 prefill 与即将完工的短 decode 混在一起会产生严重的跨工作流阻塞；但反过来，如果一味压低或持续推迟重 prefill，又会导致对应工作流陷入饥饿、整体效率下降。如何在每一步迭代中权衡不同工作流的优先级，正确决定哪些请求应当同批执行、哪些应当错峰调度，是一个根本性的组批难题。第二，在途请求的剩余生成长度难以准确预测。判断哪些工作流即将完成，离不开对正在解码请求剩余输出长度的估计。但智能体输出跨度极大、呈现强重尾特性，且会随提示词与任务不断变化：离线预测模型依赖特定负载训练，在开放多工作流环境下容易漂移失效；而仅靠运行时的历史完成记录又难以刻画仍在持续生成的长尾请求，因此在线可靠估计剩余长度本身就极具挑战。第三，工作流内部的多请求耦合使单请求视角失效。一个智能体工作流往往同时在引擎内拥有多个并行的请求——有的正待 prefill，有的正在 decode——且它们需要在下游汇合点互相等待，整体进度取决于最慢的分支。如果调度器只孤立地评估单个请求，就无法反映整个工作流的真实剩余开销，甚至可能为了局部收益而拖慢同一工作流的关键路径。

为此，本文提出 Horizon——一种直接集成在 vLLM 异步调度循环内的工作流感知在线迭代调度器。在每一步调度中，Horizon 将同一工作流当前位于引擎内的全部请求聚合为一个执行阶段，结合串行 prefill 计算与并行 decode 关键路径来估算其剩余 GPU 时间 $W_P$；针对重尾输出，它通过在线估计器利用已完成与在途请求动态估计剩余解码长度；在此基础上，Horizon 结合校准步长模型统一编排等待队列，并经由逐迭代前瞻检查动态错峰重 prefill 分块（保留 HBM KV 块且无需重算），仅当高优先级短阶段工作流免除的等待超过被暂缓工作流自身新增的等待时才执行暂缓。

本文主要贡献有三点：

- 我们将工作流感知调度推进到分块 prefill 迭代循环内部，并在工作流当前执行阶段粒度聚合串行 prefill 与并行 decode 工作量，通过多步前瞻门控动态权衡同批执行与错峰暂缓，确保每个工作流仅计一次且不阻塞自身（§3）。
- 我们设计了免离线训练的在线估计器，融合已完成与在途请求并处理重尾输出，避免长期运行的长解码误导调度决策（§3.2）。
- 我们在配备 CPU KV 卸载的 RTX A6000 与 8×A800 服务器上评估四款模型（8B 至 106B）。Horizon 在九组全基线配置中将平均端到端完成时间较 FCFS 降低 24.8%–56.0%（八组第一），在 106B MoE 负载上降低 34.3%–60.3%。12 组单类独立消融（96 臂实测）配合输出长度校正的配对回归，揭示了收益来自哪些机制以及 Horizon 的失效边界（§4）。

## 2. 背景与动机

本节首先介绍分块 prefill 推理引擎的批处理与 KV 显存管理机制（§2.1），接着在其上对智能体程序建立形式化执行模型（§2.2），最后剖析现有调度方案为何在迭代循环内部留有空白（§2.3）。

### 2.1 分块 Prefill 推理引擎的内部机制

**Prefill 与 decode 阶段。** 一次 LLM 调用分为两个阶段。*Prefill* 并行处理完整提示词、构建键值（KV）缓存并产出首个输出 token；*decode* 随后每步生成一个 token，同时对之前所有 token 的 KV 缓存执行注意力计算。两阶段受限于不同的硬件瓶颈：prefill 分块在数千个 token 间复用模型权重，受限于矩阵算力，耗时随 prefill token 数近似线性增长；decode 每步仅对每条序列产出 1 个 token，却需从 GPU 高带宽显存（HBM）搬运全部模型权重与所有活跃序列的 KV 缓存，受限于 HBM 带宽，耗时随批大小与上下文长度缓慢增长。

**连续批处理与分块 prefill。** vLLM V1 [22] 等现代引擎以迭代为粒度调度 [24]，允许请求在每一步 GPU 前向时动态加入或离开批次。引擎为每条请求记录提示词长度 $L_{\text{prompt}}$ 及已完成 KV 计算的 token 数 $L_{\text{comp}}$（含前缀缓存命中）：当 $L_{\text{comp}} < L_{\text{prompt}}$ 时请求处于 prefill 阶段，完成后进入 decode。调度器维护两组核心状态：*运行集* $\mathcal{R}$ 保存已持有 HBM KV 块的请求（含活跃解码与部分 prefill 请求），*等待队列* $\mathcal{W}$ 保存尚未准入的请求。每一步迭代设有 token 预算 $B_{\text{chunk}}$（在我们的部署配置中为 8,192）。调度器优先推进 $\mathcal{R}$（每个解码推进 1 个 token，每个未完成 prefill 推进下一分块），随后在预算、空闲 HBM 块与并发上限允许的范围内从 $\mathcal{W}$ 队首准入新请求。分块 prefill [25] 将长提示词切分至连续多步执行，使单步不超过 $B_{\text{chunk}}$。此外，带语法约束（结构化输出）的请求在就绪前可能暂存于独立队列，从而绕开仅作用于 $\mathcal{W}$ 的排序策略。

**单步同步融合前向与异步调度。** 同一步调度出的全部 token——无论 decode 还是 prefill——都在单次同步融合前向中一起执行。批内所有活跃序列必须等待该次前向整体完成后才能推进，因此解码请求的单 token 延迟等于整步延迟（包含与其混批的任何 prefill 分块耗时）。vLLM 的异步调度器将第 $i+1$ 步的 CPU 调度与第 $i$ 步的 GPU 前向重叠执行，只要控制面策略逻辑能在单次 GPU 步内完成，就不会进入关键路径。

**KV 缓存显存与 CPU 卸载。** PagedAttention [22] 以固定大小的 HBM 块管理 KV 缓存。请求结束后，其 KV 块会留在基于哈希索引的前缀缓存中直至被逐出，后续共享前缀的调用可直接复用而免于重算。启用原生 CPU KV 卸载后，从 HBM 逐出的块会溢写至主机 DRAM，再次命中时经 PCIe 异步重载以规避重算，但需付出 PCIe 带宽与重载等待代价。当 HBM 紧张时，引擎首先逐出已完成请求的缓存块；若运行中请求仍无空间增长，调度器将抢占某条运行中请求、释放其 HBM 块并退回 $\mathcal{W}$，待后续重载或重算。

### 2.2 请求级引擎上的智能体程序

**执行模型。** 智能体工作流——下文统称为智能体*程序* $P$——在引擎推理阶段与外部工具间隔之间交替推进。在第 $\phi$ 阶段，程序 $P$ 发出调用集合 $\mathcal{C}_\phi$：串行轮次仅含单条调用，而并行扇出波次则同时发出多条分支并在汇合栅栏处同步，随后由汇总调用消费各分支输出。每条调用 $r$ 携带程序标识 $P(r)$，具有长度 $L_{\text{prompt}}(r)$ 的提示词，并最终生成 $Y_r$ 个输出 token。由于 $Y_r$ 在调用结束前未知，记其目前已生成的 token 数为解码年龄 $a_r$。当 $\mathcal{C}_\phi$ 中最后一条调用返回后，程序执行耗时为 $T^{\text{tool}}_\phi$ 的外部工具，再进入下一阶段。共享集群通常混跑形态各异的程序：短 API 智能体高频交替执行短提示与简短 JSON 工具调用；迭代代码循环在数十轮编辑—检查中不断累积共享上下文；深度调研与树搜索 DAG 在汇总前扇出多条并行检索或推理分支；流水线则串联若干固定阶段。

**Program JCT。** 由于中间调用对用户没有独立价值，用户必须等待整个程序完成。我们将一个程序从首条调用到达至最后一条调用结束的端到端完成时间定义为*程序作业完成时间*（Program JCT，记为 $\mathrm{JCT}(P)$）。对于各阶段在工具间隔之间同步推进的工作流，其 Program JCT 可表示为：

$$
\mathrm{JCT}(P) = \textstyle\sum_{\phi} \big( T^{\text{eng}}_\phi + T^{\text{tool}}_\phi \big), \tag{1}
$$

$$
T^{\text{eng}}_\phi = \max_{r \in \mathcal{C}_\phi} \Big( T^{\text{wait}}(r) + \textstyle\sum_{i \in \mathcal{I}(r)} \delta_i \Big), \tag{2}
$$

其中 $T^{\text{wait}}(r)$ 为调用 $r$ 在引擎内未被调度的等待时长，$\mathcal{I}(r)$ 为调度到 $r$ 的 GPU 迭代集合，$\delta_i$ 为第 $i$ 步耗时。推理引擎无法缩短外部工具时间 $T^{\text{tool}}_\phi$，而是通过两个抓手影响 $T^{\text{eng}}_\phi$：请求离开 $\mathcal{W}$ 的准入顺序，以及每一步 GPU 迭代打包哪些 prefill 与 decode token。

**请求级引擎看不见的三个特性。** 式 (2) 揭示了单请求调度无法感知的三类本质属性。其一，单步耗时全批共享：$\delta_i$ 取决于第 $i$ 步内的全部 token，因此某个程序的 prefill 分块会拖慢同批所有其他程序的解码。其二，剩余工作量具有不确定性：活跃解码仍需 $Y_r - a_r$ 步，而智能体输出长度跨度大且呈重尾分布 [21]。其三，同阶段分支高度耦合：整个阶段直到最慢分支完工才结束，而单阶段延迟会在数十轮交互中不断累加。此外，程序还跨工具间隔保持状态：下一轮提示词通常在历史上下文后追加工具返回，其前缀 KV 往往仍驻留于 HBM 或主机 DRAM。然而，vLLM 仍将每次调用视作孤立无状态请求，$\mathcal{R}$ 与 $\mathcal{W}$ 中既无程序标识，也无阶段归属与汇合关系。

### 2.3 为何现有调度方案仍留有空白

**重 Prefill 分块拖慢同批所有解码。** 如图 1 所示，向 12 个活跃解码请求混入单个 8,192-token prefill 分块，会使单步延迟在 Qwen3-30B-A3B 上从 31.9 ms 飙升至 713.9 ms（22.4×），在 Llama-3.1-8B 上从 28.7 ms 飙升至 1,272.0 ms（44.3×）。考虑一轮需约 40 个输出 token（无干扰解码约 1.2 s）的短工具调用：只要其中 10 步与另一程序的多千 token 检索提示词分块混跑，这轮 1.2 s 的推理就会被拖长至超过 10 秒。反过来，暂缓该 prefill 同样有代价——其所属程序被迫等待，且大型提示词往往正是该程序关键路径上的汇合 prefill。因此，每一步调度本质上都在权衡“该分块拖慢的一批程序”与“该分块所属的程序”。

> **图 2** (`figures/fig2_scheduling_gap.pdf`): 全部六组单类分支工作负载上的归一化平均 Program JCT（FCFS = 1.0 虚线基准，原始单次均值）。Queue-Only 仅按程序排序 $\mathcal{W}$ 而不做步内暂缓；Req-Level Gate 增加逐请求独立投票暂缓；Program-Level Gate 即 Horizon（§3）。第 4.4 节评估全部 12 类单类负载，包括请求级门控更快的混合与非分支场景。

**仅重排等待队列 $\mathcal{W}$ 无法消除步内干扰。** 一种直观做法是按待算 prefill 量重排 $\mathcal{W}$，让短 prefill 程序先入批。然而排队顺序只决定请求何时进入 $\mathcal{R}$；长提示词一旦进入 $\mathcal{R}$，其后续分块就会步步优先于所有等待请求直至 prefill 完成。中高负载下，部分 prefill 请求在 $\mathcal{R}$ 中不断堆积，同批解码依然持续承受混合步停顿。图 2 在全部六组单类分支工作负载上印证了这一点：在 Llama-8B TreeSearch 上，仅队列排序（Queue-Only）并不优于 FCFS（$+0.7%$），而程序级步内暂缓将平均 Program JCT 降低 20.8%；在全部六组分支负载上，仅队列排序落后程序级暂缓 4.7–21.5 个百分点。

**请求级暂缓误判程序进度。** 进一步的做法是在足够多活跃解码能更快结束时暂缓候选 prefill。但请求级门控（Req-Level Gate）将每个解码视为独立受益方，在分支程序上存在两重缺陷：第一，同一程序的 $K$ 个解码同胞会各自投出 1 票（共 $K$ 票），但该程序要等最慢分支退出才能推进，拦截压力随扇出宽度虚高；第二，同一程序的解码分支甚至会拦住自身同胞的 prefill，导致程序自己拖慢自己。这两种效应对大型冷汇合 prefill 打击最重。图 2 中，请求级门控在全部六组分支负载上落后程序级暂缓 10.8–26.0 个百分点，且在其中三组上慢于 FCFS（但需指出，它在混合 8B 负载上因热解码延迟更低而反而更快，详见 §4.4）。

**外层程序调度器作用于更粗粒度。** 既有程序感知系统大多工作在迭代循环之外：Parrot [26] 与 Teola [27] 优化执行前已知依赖图的应用；Autellix [28] 按已获服务排序程序，MARS [31] 结合准入控制与多级反馈续跑队列，二者本质仍作用于队列排序并继承其局限；Continuum [29] 通过预测 TTL 跨工具空窗固定 KV 缓存，ThunderAgent [30] 管理程序级 KV 留存、工具生命周期与暂停/恢复准入，CONCUR [32] 通过拥塞控制调节并发活跃程序数。这些方案控制请求何时进入引擎，与步内调度相互补充（§4），但均未在每一步 GPU 迭代中决定已准入 prefill 是否应与他程序的临近完工解码混批。而既有引擎内分块控制器 [33], [34], [35] 虽按步调节，却依赖单请求类别标签、截止时间或解码延迟反馈，缺乏程序状态感知。

填补上述空白，需要将程序感知推进至推理迭代循环内部。第 3 节提出的 Horizon 直接面向式 (2) 的三项要素：跨 $\mathcal{R}$ 与 $\mathcal{W}$ 追踪程序阶段（§3.1、§3.3）、通过免训练在线估计器预测剩余解码长度（§3.2），以及协同编排等待队列与逐迭代前瞻暂缓（§3.4）。

## 3. Horizon 系统设计

图 3 展示了 Horizon 在 vLLM 异步调度循环内的整体结构。每次迭代中，CPU 控制面依次执行四步：追踪活跃程序阶段（§3.1）、查询在线估计器（§3.2）、计算程序剩余阶段时间（§3.3），以及执行程序分组队列排序与零重算选择性 prefill 暂缓（§3.4）。Horizon 以程序当前阶段仍需的 GPU 时间为优先级，使剩余工作量小的程序优先返回工具或完成。

> **图 3** (`figures/fig2_architecture.pdf`): Horizon 系统架构。标准请求元数据驱动包含语法就绪请求的统一等待队列（按 $W_P^{\mathrm{pf}}$ 排序）。在 vLLM `AsyncScheduler` 内，活跃解码每步推进，被暂缓的 prefill 分块 $G$ 在保留 HBM KV 块的前提下临时隐藏（恢复零重算）。CPU 控制面维护在线估计器，聚合阶段时间 $W_P$，并通过多步前瞻判据控制暂缓。

### 3.1 活跃程序阶段追踪

在每一步调度中，Horizon 按程序视角组织运行集 $\mathcal{R}$ 与统一等待队列 $\mathcal{W}$（§2.1）。程序 $P$ 的活跃 GPU 阶段定义为当前阶段 $\mathcal{C}_\phi$ 中位于引擎内的请求子集：

$$
\mathcal{F}(P) = \{ r \in \mathcal{R} \cup \mathcal{W} \mid P(r) = P \}. \tag{3}
$$

串行轮次仅含一个请求，而并行扇出波次将全部排队与运行分支纳入 $\mathcal{F}(P)$；等待外部工具返回的调用不占用 GPU 周期，直至后继请求携相同程序标识返回。

Horizon 无需离线长度模型、工作流图声明或用户 SLO。表 1 汇总了三项标准请求字段与派生调度量：会话标识（`prog_id`）用于归组并发调用（缺省回退为请求 ID）；输入增量提示（`new_tokens`，$N_{\text{new}}$）估计相对父调用最长共享前缀之外的新增 token 数。启用 CPU KV 卸载且请求未被抢占时，vLLM 本地前缀树对调度器子类隐藏 CPU 层命中，因此 Horizon 对剩余未缓存 prefill 长度做上界约束：

$$
\begin{aligned}
L_p(r) = \min\!\big(&\max(0, L_{\text{prompt}} - \max(L_{\text{comp}}, H_{\text{local}})),\\
& N_{\text{new}}\big).
\end{aligned} \tag{4}
$$

二值 HTTP 语法标志（`structured`，$s \in \{0,1\}$）用于区分受模式约束的 JSON 工具输出与自由文本。

**表 1：Horizon 的请求输入与调度量。**

| l l l@{}}

**符号 / 字段** | **来源** | **调度作用** |
| — | — | — |
| $P, Q$（`prog_id`） | 会话元数据 | 将引擎请求归组为阶段 $\mathcal{F}(P)$ |
| $N_{\text{new}}$（`new_tokens`） | 输入增量 | 约束未缓存 prefill 长度 $L_p(r)$ |
| $s \in \{0,1\}$ | HTTP 语法标志 | 区分 JSON 工具调用与自由文本 |
| $m(a)$ | 在线估计器 | 条件期望残差 $\mathbb{E}[Y - a \mid Y > a]$ |
| $W_P^{\mathrm{pf}},  W_P$ | 阶段模型 | Prefill 队列排序键与完整暂缓排序值 |
| $U(h)$ | 前瞻扫描 | 在 $h$ s 内存在退出解码的高优先级程序数 |

### 3.2 在线残差解码估计器

由于智能体输出具有重尾特性，点估计残差在生成超过预测值后即发生塌缩。借鉴回退平滑思想 [36]，Horizon 的在线估计器通过四级回退生存曲线在线估计条件期望剩余解码 token 数 $m(a) = \mathbb{E}[Y - a \mid Y > a]$。

每个请求在 $\log_2$ 离散化可观测量上映射出由细到粗的键链：

$$
k_1 = \big(s, \lfloor\log_2 N_{\text{new}}\rfloor, \lfloor\log_2 L_{\text{prev}}(P)\rfloor\big),
$$

$$
k_2 = \big(s, \lfloor\log_2 N_{\text{new}}\rfloor\big),\quad k_3 = (s,),\quad k_4 = (), \tag{5}
$$

其中 $L_{\text{prev}}(P)$ 为程序 $P$ 最近一次完成调用的输出长度（首轮请求从 $k_2$ 起）。非中止的完成长度 $Y_r$ 同步更新键链上的每个桶，各桶保留 $W = 4096$ 条样本的滑动窗口。查询年龄为 $a$ 的活跃解码请求时，选取满足 $\text{at_risk}(a) \ge n_{\min} = 5$ 的最细桶；细桶区分 JSON 工具调用与长自由文本，样本不足时自动回退至父桶。

控制面在关键路径之外每秒重拟合一次各桶生存函数 $S(t) = \Pr(Y > t)$，将已完成长度 $\{y_1, \dots, y_{n_e}\}$ 与按当前已生成年龄右删失的活跃解码 $\{a_1, \dots, a_{n_c}\}$（$Y_j > a_j$）合并。在有序唯一长度 $0 = t_0 < t_1 < \dots < t_L$（$t_L = \max(\max_i y_i, \max_j a_j)$）、$t_k$ 处完成数 $d_k$ 以及无穷远处一个伪观测下，Kaplan–Meier 估计量 [37] 给出：

$$
n_k = \#\{i : y_i \ge t_k\} + \#\{j : a_j \ge t_k\} + 1,
$$

$$
S(t_k) = S(t_{k-1})\!\left(1 - d_k / n_k\right), \tag{6}
$$

且 $S(0) = 1$。纳入活跃右删失样本可避免生存函数仅偏向短完成样本。超过 $t_L$ 后，Horizon 拼接 Pareto($\alpha$) 尾部 $S(t) = S(t_L)(t_L/t)^\alpha$，取具备有限期望的最小整数指数 $\alpha = 2$，既规避高噪声尾部指数拟合，又保证尾部期望呈线性增长。

预计算逆后缀积分 $I_j = \int_{t_j}^{\infty} S(u) du$（以 $I_L = S(t_L) t_L$ 初始化）即可实现 $O(1)$ 查询：

$$
m(a) = \begin{cases}
\dfrac{I_{j+1} + S(t_j)(t_{j+1} - a)}{S(t_j)}, & t_j \le a < t_{j+1}, \\[7pt]
\dfrac{S(t_L) t_L^2 / a}{S(t_L) (t_L/a)^2} = a, & a \ge t_L.
\end{cases} \tag{7}
$$

若失控生成跨越 $t_L$，其估计残差随年龄线性增大而非塌缩为 1，从而自动放行此前被暂缓的 prefill。全部估计器超参数（$n_{\min}=5$、$W=4096$、$\alpha=2$、1 s 重拟合周期）在所有模型与负载间保持固定。

### 3.3 程序阶段时间与单步延迟

在 vLLM 异步调度器中，CPU 调度与 GPU 前向重叠，主机侧两次调用间隔被压缩至亚毫秒级，远短于真实 GPU 步长。因此，Horizon 基于活跃解码数 $b = |\mathcal{D}|$ 与当前总运行上下文 $C_{\text{run}} = \sum_{r \in \mathcal{R}} L_{\text{comp}}(r)$ 构建轻量线性步长模型估算纯 decode 步延迟：

$$
t_d = t_{\text{base}} + t_{\text{seq}}\cdot \max(1, b) + t_{\text{kv}}\cdot C_{\text{run}}. \tag{8}
$$

该模型包含四个按模型与硬件部署一次性轻量校准的常量：单 token prefill 计算斜率 $s_{\text{tok}}$（s/tok）、纯 decode 固定基础步开销 $t_{\text{base}}$（ms）、每条活跃序列的 decode 增量斜率 $t_{\text{seq}}$（ms/req）以及每缓存 token 的 KV 访存斜率 $t_{\text{kv}}$（s/tok）。各评测部署的具体实测校准值详见第 4.1 节。

结合 $t_d$ 与 $m(a)$，程序 $P$ 当前阶段的剩余 GPU 时间为：

$$
W_P = \underbrace{\sum_{r \in \mathcal{F}(P)} L_p(r)\cdot s_{\text{tok}}}_{W_P^{\mathrm{pf}}:\;\text{串行 prefill 计算}} \;+\; \underbrace{\max_{r \in \mathcal{F}(P)} \big(m(a_r)\cdot t_d\big)}_{\text{并行 decode 关键路径}}. \tag{9}
$$

$W_P$ 即对式 (2) 中当前引擎阶段剩余耗时 $T^{\text{eng}}_\phi$ 的在线估计：prefill 在同胞间累加，因为分块预算 $B_{\text{chunk}}$ 为串行算力池；decode 取最大值，因为连续批处理同步推进并发同胞直至最慢分支结束。等待队列排序采用确定性的 prefill 键 $W_P^{\mathrm{pf}}$（同组内聚并按最早到达打破平局），以避免尚未开始的 decode 估计值 $m(0)t_d$ 引入抖动。在暂缓门控内，Horizon 比较完整 $W_P$，使活跃解码（$W_P^{\mathrm{pf}} = 0$）与 prefill 程序共享统一时间尺度。

其直觉十分简单。将 prefill 暂缓一步并不会消减它的计算量，只是把整串分块整体向后平移一步。贯穿整个窗口持续解码的请求，无论哪种安排承受的混合步数完全相同，因此暂缓对其既无收益也无损失。真正获益的只是那些本会在分块运行期间结束的解码请求：它们在退出前少承受一次缓慢的混合步。当这些收益之和超过被暂缓 prefill 多等待的那一步时，暂缓即合算。

为严谨刻画上述直觉，将各活跃解码的条件期望残差 $m(a_d)$ 视为近似退出步，并忽略短暂停窗口内的新到达。需 $m_v = \lceil L_p(v)/B_{\text{chunk}} \rceil$ 个分块的候选 prefill $v$ 会为每个混合步增加 $\Delta = B_{\text{chunk}} s_{\text{tok}}$ 耗时。对比立即准入 $v$（占用第 $1, \dots, m_v$ 步）与暂缓一个纯 decode 步（占用第 $2, \dots, m_v + 1$ 步）：在重叠的中间步 $\{2, \dots, m_v\}$ 上，所有存活解码在两种方案下承受相同的 $\Delta$，因而通过裂项相消彼此抵消；存活超过 $m_v$ 步的解码仅将 $\Delta$ 从第 1 步挪至第 $m_v+1$ 步，净变化为零；仅在第 $m_v$ 步内退出的解码节省 $\Delta$，而 $v$ 付出一个纯 decode 步 $t_d$。由此得到单步暂缓降低总阶段时间的充要条件：$\#\{d : m(a_d) \le m_v\}\cdot \Delta > t_d$。

### 3.4 前瞻暂缓策略与引擎集成

当多个短程序需数十个 decode 步而重 prefill 仅占一两个分块时，单步前瞻会错失多步收益。为在不模拟未来批处理的前提下覆盖更长窗口，Horizon 按 $T_d(d) = m(a_d) t_d$ 升序扫描严格更高优先级且不同程序（$W_{P(d)} < W_{P(v)}$，$P(d) \neq P(v)$）的活跃解码退出视界 $h = T_{d,k}$。

立即执行 $v$ 的全部剩余 prefill $T_p(v) = L_p(v)s_{\text{tok}}$ 会使每个在 $T_{d,k}$ 内结束的高优先级程序延迟 $T_p(v)$，而将 $v$ 暂缓至 $T_{d,k}$ 仅使 $v$ 单个程序延迟 $T_{d,k}$。不同于等待程序内最慢同胞退出，在线检查在程序最早的活跃解码达到 $T_d(d) \le T_{d,k}$ 时即将其计为受益程序：

$$
\begin{aligned}
U(T_{d,k}) = \big|\{ Q \neq P(v) \mid\; & W_Q < W_{P(v)},\\
& \exists d \in Q : T_d(d) \le T_{d,k} \}\big|.
\end{aligned} \tag{10}
$$

这种乐观计数比整阶段（$\max$）计数更容易触发暂缓；$\max$ 仅保留于 $W_P$ 中用于阶段排序。只要存在任意视界 $k$ 满足下式，Horizon 即在当前步暂缓 $v$：

$$
U(T_{d,k})\cdot T_p(v) > T_{d,k}. \tag{11}
$$

该判据强制执行三条结构约束：仅高优先级程序可拦住 $v$；按唯一程序 ID 去重可防止 $K$ 个解码同胞重复计票；排除 $Q = P(v)$ 可避免同程序解码分支阻塞自身 prefill 同胞。由于它以条件均值替代随机退出时间并忽略 $(0, T_{d,k}]$ 内的新到达，其本质为在线启发式而非最优随机控制。

> **算法 1：Horizon 逐迭代调度循环（AsyncScheduler.schedule）**（完整伪代码见 LaTeX / PDF）

算法 1 展示了 Horizon 在 vLLM `AsyncScheduler` 中的集成。第 1 步将二级队列 `skipped_waiting` 中语法就绪的受控 JSON 请求并入 $\mathcal{W}$（排除等待异步远端 KV 加载的请求），确保结构化工具调用同样遵循程序分组排序。第 15 步临时隐藏被暂缓的运行中分块 $G \cap \mathcal{R}$ 并保留其 HBM KV 块，恢复执行无需任何 KV 重算；同时将 `max_num_running_reqs` 扣减 $|G \cap \mathcal{R}|$ 以维持并发上限。每步 CPU 复杂度为 $O(|V| |\mathcal{D}|\log|\mathcal{D}| + |\mathcal{W}|\log|\mathcal{W}|)$，作用于有界活跃集（$|\mathcal{D}| \le 64$，$|\mathcal{W}|$ 由排队请求数决定）。

## 4. 实验评估

### 4.1 实验设置

**模型与硬件。** 我们在 vLLM V1（v0.30）上评估四款开源 BF16 模型，统一开启异步调度、分块 prefill（$B_{\text{chunk}} = 8192$）、前缀缓存、`max_num_seqs`=64、显存利用率 0.88、输出上限 4,096 token 及原生 CPU KV 卸载：

- **Llama-3.1-8B-Instruct** [2]（Dense，TP1，131K 上下文，50 GiB 卸载），1×48 GB RTX A6000；
- **Qwen3-30B-A3B** [4]（MoE，TP2，65K YaRN 上下文，100 GiB 卸载），2×48 GB RTX A6000；
- **Llama-3.3-70B-Instruct** [2]（Dense，TP8，65K 上下文，200 GiB 卸载），8×40 GB A800-SXM4；
- **GLM-4.5-Air** [38]（106B-A12B MoE，TP8，65K 上下文，200 GiB 卸载），8×40 GB A800-SXM4。

表 2 给出了各部署配置一次性探针校准得到的步长模型常量。

**表 2：各评测部署校准得到的步长模型常量（$B_{\text{chunk}} = 8192$）。**

| l c c c c@{}}

**模型（硬件）** | $s_{\text{tok}}$ (s/tok) | $t_{\text{base}}$ (ms) | $t_{\text{seq}}$ (ms/req) | $t_{\text{kv}}$ (s/tok) |
| — | — | — | — | — |
| Llama-3.1-8B（1×A6000） | $1.517{×}10^{-4}$ | 22.61 | 0.507 | $1.70{×}10^{-7}$ |
| Qwen3-30B-A3B（2×A6000） | $8.33{×}10^{-5}$ | 7.90 | 0.930 | $1.07{×}10^{-7}$ |
| Llama-3.3-70B（8×A800） | $1.25{×}10^{-4}$ | 23.50 | 0† | $4.20{×}10^{-8}$ |
| GLM-4.5-Air（8×A800） | $6.145{×}10^{-5}$ | 9.11 | 0.715 | $1.88{×}10^{-8 *}$ |

†TP8 下 Llama-3.3-70B 的每请求斜率低于探针噪声，置 $t_{\text{seq

**工作负载。** 我们在开环泊松到达（单请求超时 3,600 s）下评估三组多工作流主基准：
(1) *All-6 Uniform* 等权（各 $1/6$）混合 `api_agent`、`swe_loop`、`deep_research`、`dr_multiwave`、`tree_search` 和 `pipeline`（$N{=}60$–$72$；106B 下 $N{=}180$）；
(2) *Suite-Mixed* 模拟偏斜多租户流量：60% `api_agent`、15% `swe_loop`、15% `deep_research`、10% `pipeline`（$N=80$–$120$；106B 下 $N=240$）；
(3) *SWE-bench Verified* 基于真实 SWE-bench Verified 问题文本 [17], [39] 驱动多轮定位、编辑与检查循环（$K \in \{1,4\}$，$N=40$–$48$；106B 下 $N=120$），测试沙箱以 `py_compile` 替代 Docker 单测，保留真实的提示词长度、上下文增长与工具延迟。

为在不引入跨类混杂的情况下分离各机制，我们在 Qwen3-30B-A3B 与 Llama-3.1-8B 上开展*12 组单类独立消融*（六类各自独立运行），并在 Suite-Mixed 上进行*两组 5 点到达率扫描*。各单类单元均按 FCFS 在 3,600 s 内 100% 完成设定规模：8B `swe_loop` 为 $N=20, \lambda=0.015$（若设为 $N=40, \lambda=0.04$，FCFS 平均 JCT 达 5,779.5 s，Horizon 有 6/40 程序在首请求处失败，另有 9 条未记录）。

**基线（实验台复现）。** 为确保全部策略运行于完全一致的 vLLM V1 引擎参数下，我们在同一实验台内复现了四款已发表程序感知基线：**Autellix** [28]（无主动置换的非抢占程序级已获服务排序）、**MARS** [31]（带窗口滞回的客户端准入控制与引擎内多级反馈续跑队列）、**CONCUR** [32]（基于 AIMD 窗口的客户端拥塞并发控制）以及 **ThunderAgent** [30]（指数衰减占用感知的客户端 KV 准入与暂停/恢复优先级调度），并与默认 vLLM **FCFS** 及 **Horizon** 共享后端与超时设置。消融实验将 Horizon 与六个单点变更变体对比：**Point**（点估计残差替代 KM+Pareto）、**FlatKM**（全局单池替代四级回退）、**NoCensor**（仅用已完成样本，忽略活跃右删失年龄）、**NoGate**（仅启用 $W_P^{\mathrm{pf}}$ 队列排序，关闭暂缓；即图 2 中的 Queue-Only）、**ShortHorizon**（单步视界判据 $T_d < T_p$）以及 **ReqGate**（无程序阶段聚合的请求级暂缓；即图 2 中的 Req-Level Gate）。

**统计方法。** Horizon 相对 FCFS 的平均 JCT 变化率附带 95% 配对 bootstrap 置信区间（2,000 次重采样）。由于自回归生成存在跨运行输出长度波动（包括偶发触达 4,096-token 上限），单次原始均值并非严格确定性重放。对每一对单类消融，我们在共同完成程序上拟合 $\Delta\text{JCT} = \alpha + \beta \Delta\text{out}$（消融臂减 Horizon），报告占 Horizon 均值的百分比 $\alpha$（正值表示等输出下 Horizon 更快）。在无争用的 `8b_api_agent` 校准单元（排队等待 0.0 s、ITL 30 ms）上，原始漂移可达 13.8%（`NoGate`），而输出校正后各消融臂收敛至 $|\alpha| \le 2.8%$（FCFS 对比 Horizon 为 3.1%）；因此解读消融效应时将 $|\alpha| < 3%$ 视为等效平手区间。

### 4.2 端到端主实验结果

**表 3：九组全基线主实验对比（平均 Program JCT，单位：秒；括号内为相对 FCFS 变化率）。全部单元完成率均为 100%（0 失败）。粗体标出每行最优策略。GLM-4.5-Air 为仅对比 FCFS 的大规模扩展实验。§8B All-6 各子批次使用了不同检索种子（FCFS/ThunderAgent/Horizon 为种子 1，其余为种子 0）；同种子 0 对照复测结果为 FCFS 2,017.8 s、ThunderAgent 1,401.9 s（$-30.5%$）、Horizon 1,151.3 s（$-42.9%$）。**

| l l c c c c c c c@{}}

**模型（硬件）** | **工作负载（$N, \lambda$）** | **FCFS** | **Autellix** | **MARS** | **CONCUR** | **ThunderAgent** | **Horizon（本文）** | **相对 FCFS 95% CI** |
| — | — | — | — | — | — | — | — | — |
| Llama-3.3-70B | All-6 Uniform (72, 0.40) | 742.9 | 661.8 (-10.9%) | 773.2 (+4.1%) | 731.7 (-1.5%) | 686.5 (-7.6%) | **558.6 (-24.8%)** | [-34.4, -15.8] |
| （8×A800, TP8） | Suite-Mixed (100, 0.50) | 595.0 | 514.1 (-13.6%) | 459.0 (-22.9%) | 490.1 (-17.6%) | 497.0 (-16.5%) | **385.0 (-35.3%)** | [-46.9, -23.9] |
|  | SWE-bench Verif. (48, 0.28) | 1169.3 | 3497.4 (+199.1%) | 794.4 (-32.1%) | 672.3 (-42.5%) | **646.5 (-44.7%)** | 746.2 (-36.2%) | [-44.2, -28.3] |
| Qwen3-30B-A3B | All-6 Uniform (72, 0.20) | 797.8 | 657.6 (-17.6%) | 837.7 (+5.0%) | 873.9 (+9.5%) | 789.1 (-1.1%) | **583.1 (-26.9%)** | [-34.4, -19.8] |
| （2×A6000, TP2） | Suite-Mixed (120, 0.30) | 946.5 | 686.2 (-27.5%) | 717.0 (-24.2%) | 817.6 (-13.6%) | 758.7 (-19.9%) | **416.5 (-56.0%)** | [-63.7, -48.2] |
|  | SWE-bench Verif. (48, 0.15) | 1147.7 | 1077.5 (-6.1%) | 889.5 (-22.5%) | 814.5 (-29.0%) | 886.2 (-22.8%) | **689.0 (-40.0%)** | [-47.0, -33.4] |
| Llama-3.1-8B | All-6 Uniform (60, 0.08)§ | 1867.7 | 1627.8 (-12.8%) | 1567.7 (-16.1%) | 1531.3 (-18.0%) | 1464.3 (-21.6%) | **1131.9 (-39.4%)** | [-48.3, -30.7] |
| （1×A6000, TP1） | Suite-Mixed (80, 0.10) | 825.2 | 683.1 (-17.2%) | 685.1 (-17.0%) | 874.5 (+6.0%) | 761.6 (-7.7%) | **522.9 (-36.6%)** | [-48.9, -23.9] |
|  | SWE-bench Verif. (40, 0.06) | 1856.4 | 4561.9 (+145.7%) | 1356.8 (-26.9%) | 1440.3 (-22.4%) | 1331.2 (-28.3%) | **1082.6 (-41.7%)** | [-49.0, -33.9] |
| GLM-4.5-Air 106B | All-6 Uniform (180, 0.80) | 1699.0 | — | — | — | — | **825.4 (-51.4%)** | [-55.8, -46.8] |
| （8×A800, TP8） | Suite-Mixed (240, 1.00) | 1442.4 | — | — | — | — | **572.6 (-60.3%)** | [-65.1, -55.6] |
|  | SWE-bench Verif. (120, 0.50) | 2201.1 | — | — | — | — | **1446.3 (-34.3%)** | [-40.0, -28.6] |

> **图 4** (`figures/fig3_main_e2e.pdf`): 四款模型上的归一化平均 Program JCT（FCFS = 1.0，越低越好）。超过 1.30× 的柱体按 1.30× 截断并在柱内标注倍率（Autellix SWE-bench：70B 为 3.0×，8B 为 2.5×）。Horizon 在九组全基线配置中的八组位居第一，在 GLM-4.5-Air 106B 上降低 34.3%–60.3%。

表 3 与图 4 汇总了主实验结果，全部单元均达到 100% 完成率。在九组全基线配置上，Horizon 较 FCFS 将平均 Program JCT 降低 24.8%–56.0%，八组位列第一。最大收益位于 MoE Suite-Mixed（$-56.0%$）；两款稠密模型上，SWE-bench Verified 降幅略高于 Suite-Mixed。在 All-6 Uniform 上，Horizon 领先第二名 9.3–17.8 个百分点。在高负载开环 GLM-4.5-Air 106B（$N=120$–$240$）上，Horizon 将平均 JCT 降低 34.3%–60.3%，并将 Suite-Mixed 中位数从 884.1 降至 120.5 s。

无主动置换的 Autellix 在长线性代码循环上显著退化（SWE-bench Verified 最高 $+199.1%$）：按已获服务排序不断将新作业排在老长链之前，推高 HBM 争用并将 70B 下平均 ITL 拉升至 412 ms。MARS 与 CONCUR 通过准入限流改善 SWE-bench，但在 All-6 与 Suite-Mixed 上落后 Horizon 12–43 个百分点，因为它们未干预批内 prefill 干扰。

Horizon 唯一落后外部基线的单元是**Llama-3.3-70B SWE-bench Verified**，ThunderAgent 与 CONCUR 均领先于本文（表 3）。该基准由高前缀复用的同质长上下文链构成，缺乏短长偏斜。在 8×A800 上纯 decode 速度很快（Horizon 下 ITL 仅 33.0 ms），迭代门控在端到端上将新到达长链的首请求延迟拉长至外层并发控制的约两倍：Horizon 平均首请求延迟为 414.3 s（几乎全在引擎内），而 ThunderAgent 为 180.4 s（客户端准入等待 171.9 s + 引擎内 8.5 s），CONCUR 为 229.0 s（221.8 s + 7.2 s）。这表明外层并发控制针对的工况与内层暂缓互补；两者组合尚未评估。

### 4.3 到达率扩展性

> **图 5** (`figures/fig4_arrival_scaling.pdf`): Suite-Mixed 上五点到达率扩展曲线（纵轴为绝对平均 Program JCT，单位：s）。竖直虚线（"main"）标记取自主实验批次的锚点（8B 为 $\lambda=0.10$，MoE 为 $\lambda=0.30$）。实心点表示 100% 完成，空心点表示因偶发 65K 上下文溢出产生的 119/120 运行（按 119 个完成程序求均值），包括 MoE $\lambda=0.60$ 下的 Horizon。Horizon 在两款模型上均推迟了 FCFS 饱和拐点的到来。

图 5 在 Suite-Mixed 上扫描五个到达率：Llama-3.1-8B（$N=80$，全部 20/20 次运行 100% 完成）与 Qwen3-30B-A3B（$N=120$，15/20 次 100%，5 次因偶发 65K 上下文溢出为 119/120，含 $\lambda=0.60$ 的 Horizon）。在轻载 8B（$\lambda=0.03$）下四者均聚在 213–229 s；$\lambda=0.05$ 时 Horizon（365.8 s）比 FCFS（346.8 s）慢 5.5%，反映争用初起时的轻微开销。从 $\lambda=0.08$ 至 $0.14$，FCFS 由 674.3 s 飙升至 945.7 s，而 Horizon 维持在 467.7–522.9 s（峰值降幅 $-50.5%$，领先 MARS 155 s、ThunderAgent 300 s）。在 MoE-30B 上，Horizon 从 $\lambda=0.20$ 到 $0.60$ 几乎保持平坦（404.1 至 449.3 s），而 FCFS 在 1,040 s 以上进入饱和（$\lambda=0.60$ 时降幅 $-56.8%$）。

### 4.4 机制消融与微观分析

图 6 展示全部 12 组单类独立消融（95/96 臂 100% 完成）的输出校正配对 $\alpha%$（正值有利于 Horizon；`*` 表示 95% bootstrap 置信区间不含零）。表 4 补充混合工作流消融（相对 FCFS 的单次原始变化率）。遵循第 4.1 节统一标准，下文以 $|\alpha| < 3%$ 作为等效平手区间。

> **图 6** (`figures/fig5_ablation_mechanism.pdf`): 12 组单类独立消融（12 配置 × 8 臂）。(a) 输出校正配对差异 $\alpha%$（正值有利于 Horizon；`*` 标示 95% CI 不含零；对称色标截断于 $[-30%, +30%]$）。$\dagger$在 `moe_swe_loop` 上，ReqGate 有 3/48 首请求（L0）于 3,600 s 超时（插补区间 [2,076, 2,291] s vs. Horizon 2,226 s）。(b) 全部六组分支 DAG 配置的每程序最长单次调用平均延迟，刻画 $W_P$ 相对 ReqGate 对冷 prefill 等待的削减。

**表 4：混合工作流消融矩阵（相对 FCFS 的原始平均 Program JCT 变化率）。70B 的 Suite-Mixed 与 SWE-bench 仅评估门控相关变体（NoGate、ReqGate）；估计器变体在 70B All-6 上运行。粗体标出每行最优记录臂。**

| l c c c c c c c@{}}

**工作负载（模型）** | **Horizon** | **NoGate** | **ReqGate** | **ShortHorizon** | **Point** | **NoCensor** | **FlatKM** |
| — | — | — | — | — | — | — | — |
| All-6 Uniform (Llama-70B) | -24.8% | -16.6% | -15.1% | **-26.6%** | +20.4% | -22.8% | -24.7% |
| Suite-Mixed (Llama-70B) | -35.3% | -30.5% | **-35.9%** | — | — | — | — |
| SWE-bench (Llama-70B) | **-36.2%** | -26.9% | -36.1% | — | — | — | — |
| All-6 Uniform (MoE-30B) | -26.9% | -4.7% | **-28.4%** | -25.6% | -12.2% | -22.9% | -26.1% |
| Suite-Mixed (MoE-30B) | -56.0% | -38.6% | -54.7% | -40.4% | -49.5% | **-56.2%** | -45.8% |
| SWE-bench (MoE-30B) | **-40.0%** | -31.8% | -37.6% | -38.6% | -37.3% | -36.5% | -35.4% |
| All-6 Uniform (Llama-8B)§ | -39.4% | -12.9% | **-49.7%** | -40.6% | — | -46.7% | -18.1% |
| Suite-Mixed (Llama-8B) | -36.6% | -32.0% | **-44.8%** | -36.0% | -7.2% | -36.7% | -32.5% |
| SWE-bench (Llama-8B) | -41.7% | -40.8% | **-42.2%** | -35.1% | -10.9% | -40.6% | -36.1% |

§Horizon（种子 1）与消融臂（种子 0）存在检索种子差异；同种子 0 对照复测见表 tab:t3

**在线估计器（M1）。 三项估计器消融呈现鲜明分化。
*(a) 点估计。* `Point` 以朴素点残差替代生存曲线，应视作下界稻草人对照而非强竞争预测器。一旦解码存活超过估计值，它即被视作仅差一步结束并锁定 prefill 拦截，因而在 8B 全部六类上均造成最高排队等待。它在 \textbf{8/12} 组单类配置中显著更差且无显著反转；无争用 `8b_api_agent` 上极端的 $+542.7%$ 反映的是这一塌缩现象，而非典型估计器收益幅度。
*(b) 扁平 vs. 四级回退。* `FlatKM` 保留生存曲线与右删失但将全部请求混入单桶，是对估计器设计更紧凑的检验。它在 \textbf{6/12} 组单类配置中显著更差（`8b_tree_search` 上最高 $+16.5%$），仅在 `8b_api_agent` 上有一处 $-2.6%^*$ 平手，并在 MoE Suite-Mixed（10.2 pp）与 8B All-6（跨批，21.4 pp）上落后。
*(c) 右删失。* 输出校正后 `NoCensor` 带来零显著胜利与两处小幅负差（`8b_api_agent` $-2.8%^*$、`8b_pipeline` $-4.8%^*$），在混合负载上除 8B All-6（跨批，7.3 pp）外差距均在 4.0 pp 以内。在 $W=4096$ 条已完成样本而并发解码仅 10–60 条时，删失主要作用于已由 Pareto(2) 尾部主导的高龄区段，故其 JCT 效应呈中性；我们将其保留为正确性保障而非实测加速来源。

\textbf{程序级阶段聚合 $W_P$（M2）。} $W_P$ 的实测依据主要落在分支程序上。在全部六组独立分支 DAG 配置（MoE 与 8B 上的 `tree_search`、`deep_research`、`dr_multiwave`）中，输出校正后 Horizon 领先 `ReqGate` \textbf{+15.1% 至 +30.9%}，并在 `moe_pipeline` 上领先 \textbf{+10.0%}。其机制在于保护冷 prefill（图 6b）：当每个解码同胞独立投票时，拦截压力随扇出宽度放大，拖慢程序的大规模冷汇合 prefill；Horizon 将每程序平均最长单次调用延迟降低 30%–49%。上述收益集中在长尾：逐程序胜率分布在 41%–63%（符号检验不显著），前 10% 的程序贡献了总 $\Delta\text{JCT}$ 的 34%–68%。

代价是热解码 ITL 上升：在全部 11 组有争用单类配置上，`ReqGate` 的 ITL 均更低（如 MoE MultiWave：25.7 vs. 68.9 ms）。在混合 8B 负载上这一代价占主导，`ReqGate` 在原始均值上更快（表 4，8B Suite-Mixed：$-44.8%$ vs. $-36.6%$），与旁路短 `api_agent` 承受更高 ITL 一致。`ReqGate` 在 `8b_pipeline` 上亦占优（$-11.3%^*$；`NoGate` 为 $-10.8%^*$），因紧 1×A6000 显存叠加高频长解码（$\ge$1,000 token）推高 Horizon 抢占次数（25 vs. 11–12）并拖慢冷热调用；第 6 节讨论该交互。

\textbf{前瞻 prefill 暂缓（M3）。} 开启门控在 \textbf{5/12} 组单类配置中显著胜过 `NoGate` 并超出 3% 平手区间（最高 $+24.9%$），另有 1 处显著平手（$+1.0%^*$）和 1 处显著落后（`8b_pipeline`，$-10.8%^*$）。混合负载上（表 4），门控在 MoE 与 70B 带来 4.8–22.2 pp 收益，在 8B 上为 0.9 pp（SWE-bench，位于单次噪声内）至 26.5 pp（All-6）。多步规则在 \textbf{5/12} 组单类配置中显著胜过 `ShortHorizon`（最高 $+14.5%$，另 1 处 $-1.2%^*$ 平手），在 MoE Suite-Mixed 上领先 15.6 pp；但 `ShortHorizon` 在 70B All-6 与 8B All-6 上分别略优于 Horizon 1.8 pp 与 1.2 pp。

\textbf{输出长度波动与最坏等待。} 在 `moe_swe_loop` 上，Horizon 原始均值劣于 `Point` 和 `NoCensor`，原因是 23 次调用触及 4,096-token 上限（总输出 825K vs. 730K）；输出校正后差异完全消失（$-2.4%$、$-2.2%$，均不显著）。同一单元中 `ReqGate` 有 3/48 首请求（L0）于 3,600 s 超时，按 [3,600, 3,600+Horizon JCT] 插补后均值为 [2,075.9, 2,290.9] s，相对 Horizon 的 2,225.6 s 无法得出确切优劣。Horizon 自身最坏 L0 等待在 `moe_swe_loop` 上达 3,418.7 s，在 `8b_swe_loop` 上达 1,556.3 s（FCFS 分别为 977.1 与 315.3 s），这是重单链过载下所有阶段优先策略的共同尾延迟。

### 4.5 副效应：HBM 前缀局部性与尾延迟

> **图 7** (`figures/fig6_locality_tail.pdf`): (a) 六组主卸载实验的 GPU HBM 前缀命中占比（%）与 PCIe CPU-to-GPU 重载降幅（引擎 Prometheus 计数器；8B All-6 反映表 3 跨批对照）。(b) Qwen3-30B-A3B Suite-Mixed（$N=120$，100% 完成）的 Program JCT CDF：Horizon 将中位数从 676 s 降至 85 s 并使 P95 低于 FCFS，但其 CDF 在 1,300–1,500 s 附近于 0.86 处趋缓，且 ThunderAgent 取得更低 P99（1,934 s vs. 2,050 s）。

尽管 Horizon 不含任何定制逐出策略，暂缓低优先级冷 prefill 自然压缩了争用 GPU HBM 的冷上下文规模，使活跃工具循环的热前缀在短工具空窗内得以留存。图 7a 显示全部六组卸载实验的 HBM 前缀命中占比均有所提升（如 MoE Suite-Mixed 上 $47.1% \to 87.4%$），PCIe CPU-to-GPU 重载降幅从 8B All-6 的 28.5% 扩展至 70B Suite-Mixed 的 99.8%。在 GLM-4.5-Air 106B SWE-bench 上，命中率由 35.1% 升至 93.2%，PCIe 重载由 17.64 TB 降至 0.99 TB（$-94.4%$）。

图 7b 绘制了 Qwen3-30B-A3B Suite-Mixed 的 JCT CDF。Horizon 将中位数降低 87.4% 并使 P95 低于 FCFS（1,716.0 vs. 1,845.8 s）；P99 处优于 MARS 与 FCFS，但劣于 ThunderAgent（2,050.3 vs. 1,933.5 s）。在 Llama-8B SWE-bench 上，Horizon 将 P95 降低 27.4%、P99 降低 40.4%。70B Suite-Mixed 则呈现另一面权衡：P50 下降 91.0%（394.9 至 35.4 s），但 P95/P99 升至 1,727.7/1,863.7 s，慢于全部基线（ThunderAgent：1,142.4/1,220.3 s），因最短剩余阶段排序将最长链条推后。

## 5. 相关工作

\textbf{程序感知与智能体服务。} 第 2.3 节已对比 Parrot [26]、Teola [27]、Autellix [28]、Continuum [29]、ThunderAgent [30]、MARS [31] 与 CONCUR [32]。另两类外层调度器依赖更强的工作流提示：AgentScheduler [40] 依据应用提供的轮数施加 KV 准入上限，Hermes [41] 在离线画像的概率需求图上计算 Gittins 指数优先级。Horizon 无需离线 DAG 或需求画像，在分块 prefill 迭代内与之互补。

\textbf{迭代级调度与长度不确定性。} Sarathi-Serve [25] 提出固定预算分块 prefill 以抑制 decode 停顿；ConServe [42] 与 FlowPrefill [43] 引入算子或层级抢占以实现混部与 TTFT 隔离。自适应分块控制器依赖类别标签 [33]、显式请求截止时间 [34] 或主机侧 decode 延迟反馈 [35]。请求级调度器则利用不确定性感知长度预测 [21] 或免预测尾感知提权 [44] 应对重尾输出。Horizon 在分块 prefill 迭代内将其在线估计器、程序阶段聚合与多步暂缓结合于一体。

## 6. 局限性与未来工作

\textbf{元数据依赖。} 由于开启 CPU 卸载时 vLLM 本地前缀树对调度器子类隐藏 CPU 层命中，Horizon 需借助客户端提供的 `new_tokens` 约束未缓存 prefill 长度。若引擎内部暴露统一的 GPU+CPU 前缀索引，即可移除该提示，仅保留 `prog_id`。

\textbf{优先级尾延迟与紧显存抢占。} 在长同质链持续过载（`moe_swe_loop`）下，阶段优先排序将最坏首请求等待推高至 3,418.7 s（FCFS 977.1 s），并在 70B Suite-Mixed 上使 P95/P99 高于全部基线。在一次独立运行中，向暂缓判据加入简单累积暂停预算使 70B SWE-bench 平均 JCT 上升 $+12.5%$（同时伴随 $+13.9%$ 输出 token），提示宜将内层暂缓与外层准入限流（如 CONCUR 或 ThunderAgent）或经校准的抢占感知节流相结合。另一方面，在保留 HBM KV 块的同时将暂缓的运行中分块移出 `self.running`，使其免受 vLLM 抢占选择器回收；在 1×A6000 紧显存且长解码密集的场景（`8b_pipeline`）下，引擎可能转而逐出活跃解码而非被暂停的 prefill。将隐藏分块暴露给低代价抢占机制仍属开放问题。

\textbf{评估范围。} 实验基于单机服务器（A6000 与 8×A800）、开环负载框架、单次运行的独立消融单元、复现基线以及以 `py_compile` 替代 Docker 单测的 SWE-bench Verified 测试台。本文的 `Point` 消融是有意设计的朴素基线；将本文在线估计器与更强的点估计或分位数长度预测器（含分布预测器 [21]）对比仍待开展。多机分离式推理、生产环境智能体轨迹以及紧显存层级的多随机种子复现留作未来工作。

## 7. 结论

Horizon 仅凭标准请求元数据与部署校准步长常量，即可在 vLLM 异步迭代循环内调度多轮与分支智能体程序。通过聚合程序活跃 GPU 阶段、借助免训练在线估计器估计重尾解码残差，并仅当退出程序收益大于新增等待时暂缓 prefill，Horizon 在九组全基线配置中将平均 Program JCT 降低 24.8%–56.0%（八组第一），在 106B MoE 模型上降低 34.3%–60.3%，并作为副效应将 PCIe KV 重载削减至多 99.8%。12 组单类独立消融支持在线估计器与前瞻门控的有效性。程序级聚合在分支程序上收益最明显（保护冷汇合 prefill），而请求级门控在混合 8B 负载上依然更快。消融实验同时明确了重单链过载与紧显存流水线两类需引入外层准入限流及抢占感知暂缓的边界场景。
**

---

## 参考文献

1. OpenAI, "GPT-4 Technical Report," arXiv:2303.08774, 2023.
2. A. Grattafiori et al., "The Llama 3 Herd of Models," arXiv:2407.21783, 2024.
3. DeepSeek-AI, "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning," arXiv:2501.12948, 2025.
4. Qwen Team, "Qwen3 Technical Report," arXiv:2505.09388, 2025.
5. L. Huang, W. Yu, W. Ma, W. Zhong, Z. Feng, H. Wang, Q. Chen, W. Peng, X. Feng, B. Qin, and T. Liu, "A Survey on Hallucination in Large Language Models: Principles, Taxonomy, Challenges, and Open Questions," *ACM Trans. Inf. Syst.*, 2025.
6. N. F. Liu, K. Lin, J. Hewitt, A. Paranjape, M. Bevilacqua, F. Petroni, and P. Liang, "Lost in the Middle: How Language Models Use Long Contexts," *Trans. Assoc. Comput. Linguist.*, vol. 12, pp. 157–173, 2024.
7. J. Huang, X. Chen, S. Mishra, H. S. Zheng, A. W. Yu, X. Song, and D. Zhou, "Large Language Models Cannot Self-Correct Reasoning Yet," in *Proc. ICLR*, 2024.
8. S. Yao, J. Zhao, D. Yu, N. Du, I. Shafran, K. R. Narasimhan, and Y. Cao, "ReAct: Synergizing Reasoning and Acting in Language Models," in *Proc. ICLR*, 2023.
9. T. Schick, J. Dwivedi-Yu, R. Dessì, R. Raileanu, M. Lomeli, E. Hambro, L. Zettlemoyer, N. Cancedda, and T. Scialom, "Toolformer: Language Models Can Teach Themselves to Use Tools," in *Proc. NeurIPS*, 2023.
10. P. Lewis, E. Perez, A. Piktus, F. Petroni, V. Karpukhin, N. Goyal, H. Küttler, M. Lewis, W.-t. Yih, T. Rocktäschel, S. Riedel, and D. Kiela, "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," in *Proc. NeurIPS*, 2020.
11. S. G. Patil, H. Mao, F. Yan, C. C.-J. Ji, V. Suresh, I. Stoica, and J. E. Gonzalez, "The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models," in *Proc. ICML*, 2025.
12. N. Shinn, F. Cassano, A. Gopinath, K. Narasimhan, and S. Yao, "Reflexion: Language Agents with Verbal Reinforcement Learning," in *Proc. NeurIPS*, 2023.
13. A. Madaan, N. Tandon, P. Gupta, S. Hallinan, L. Gao, S. Wiegreffe, U. Alon, N. Dziri, S. Prabhumoye, Y. Yang, S. Gupta, B. P. Majumder, K. Hermann, S. Welleck, A. Yazdanbakhsh, and P. Clark, "Self-Refine: Iterative Refinement with Self-Feedback," in *Proc. NeurIPS*, 2023.
14. S. Yao, D. Yu, J. Zhao, I. Shafran, T. L. Griffiths, Y. Cao, and K. Narasimhan, "Tree of Thoughts: Deliberate Problem Solving with Large Language Models," in *Proc. NeurIPS*, 2023.
15. M. Besta, N. Blach, A. Kubicek, R. Gerstenberger, M. Podstawski, L. Gianinazzi, J. Gajda, T. Lehmann, H. Niewiadomski, P. Nyczyk, and T. Hoefler, "Graph of Thoughts: Solving Elaborate Problems with Large Language Models," in *Proc. AAAI*, 2024.
16. A. Zhou, K. Yan, M. Shlapentokh-Rothman, H. Wang, and Y.-X. Wang, "Language Agent Tree Search Unifies Reasoning, Acting, and Planning in Language Models," in *Proc. ICML*, 2024.
17. C. E. Jimenez, J. Yang, A. Wettig, S. Yao, K. Pei, O. Press, and K. Narasimhan, "SWE-bench: Can Language Models Resolve Real-World GitHub Issues?" in *Proc. ICLR*, 2024.
18. J. Yang, C. E. Jimenez, A. Wettig, K. Lieret, S. Yao, K. Narasimhan, and O. Press, "SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering," in *Proc. NeurIPS*, 2024.
19. Y. Shao, Y. Jiang, T. Kanell, P. Xu, O. Khattab, and M. Lam, "Assisting in Writing Wikipedia-like Articles From Scratch with Large Language Models," in *Proc. NAACL*, 2024.
20. T. Xie, D. Zhang, J. Chen, X. Li, S. Zhao, R. Cao, T. J. Hua, Z. Cheng, D. Shin, F. Lei, Y. Liu, Y. Xu, S. Zhou, S. Savarese, C. Xiong, V. Zhong, and T. Yu, "OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments," in *Proc. NeurIPS*, 2024.
21. H. Zheng, Y. Zhang, F. Fu, X. Zhou, H. Luo, H. Zhu, Y. Zhu, H. Wang, X. Yan, and J. Jiang, "Scheduling LLM Inference with Uncertainty-Aware Output Length Predictions," in *Proc. ICML* (arXiv:2604.00499), 2026.
22. W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica, "Efficient Memory Management for Large Language Model Serving with PagedAttention," in *Proc. ACM SOSP*, 2023.
23. L. Zheng, L. Yin, Z. Xie, C. Sun, J. Huang, C. H. Yu, S. Cao, C. Kozyrakis, I. Stoica, J. E. Gonzalez, C. Barrett, and Y. Sheng, "SGLang: Efficient Execution of Structured Language Model Programs," in *Proc. NeurIPS*, 2024.
24. G.-I. Yu, J. S. Jeong, G.-W. Kim, S. Kim, and B.-G. Chun, "Orca: A Distributed Serving System for Transformer-Based Generative Models," in *Proc. USENIX OSDI*, 2022.
25. A. Agrawal, N. Kedia, A. Panwar, J. Mohan, N. Kwatra, B. S. Gulavani, A. Tumanov, and R. Ramjee, "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve," in *Proc. USENIX OSDI*, 2024.
26. C. Lin, Z. Han, C. Zhang, Y. Yang, F. Yang, C. Chen, and L. Qiu, "Parrot: Efficient Serving of LLM-based Applications with Semantic Variable," in *Proc. USENIX OSDI*, 2024.
27. X. Tan, Y. Jiang, Y. Yang, and H. Xu, "Teola: Towards End-to-End Optimization of LLM-based Applications," in *Proc. ACM ASPLOS*, 2025.
28. M. Luo, X. Shi, C. Cai, T. Zhang, J. Wong, Y. Wang, C. Wang, Y. Huang, Z. Chen, J. E. Gonzalez, and I. Stoica, "Autellix: An Efficient Serving Engine for LLM Agents as General Programs," arXiv:2502.13965, 2025.
29. H. Li, R. He, Q. Mang, Q. Zhang, H. Mao, X. Chen, H. Zhou, H. Zhang, A. Cheung, J. E. Gonzalez, and I. Stoica, "Continuum: Efficient and Robust Multi-Turn LLM Agent Scheduling with KV Cache Time-to-Live," arXiv:2511.02230, 2025.
30. H. Kang, Z. Li, W. Xu, X. Yang, Y. Chen, J. Wang, B. Chen, T. Krishna, C. Xu, and S. Arora, "ThunderAgent: A Fast, Simple, and Program-Aware Agentic Inference System," in *Proc. ICML* (arXiv:2602.13692), 2026.
31. Y. Wang, T.-Y. Yang, H. Ye, Y. Xu, C. Guo, C. Wei, Q. Wang, D. Li, T. Chen, H. Li, D. Zhuo, and Y. Chen, "MARS: Towards High Goodput and Low KV Thrashing in Agent Serving under GPU Memory Constraints," arXiv:2604.26963, 2026.
32. Q. Chen, Z. Ye, T. Tang, P. Sun, B. Tian, G. Wang, S. Li, Y. Wen, Z. Han, and T. Zhang, "CONCUR: High-Throughput Agentic Batch Inference of LLM via Congestion-Based Concurrency Control," in *Proc. ICML*, 2026.
33. B. Wan, J. Zhao, C. Jiang, C. Guo, and C. Wu, "Efficient LLM Serving on Hybrid Real-time and Best-effort Requests," arXiv:2504.09590, 2025.
34. S. Song, Q. Bai, J. Hao, K. Li, C. Wang, and J. Sun, "Deadline-Aware Adaptive Prefill Chunking for Efficient Large Language Model Serving," arXiv:2609.07883, 2026.
35. G. Agarwal, A. Garg, and I. Singhal, "Decode-Latency Feedback Prefill: A Model-Free Controller and Its Generalization Limits," arXiv:2609.38386, 2026.
36. S. M. Katz, "Estimation of Probabilities from Sparse Data for the Language Model Component of a Speech Recognizer," *IEEE Trans. Acoust., Speech, Signal Process.*, vol. 35, no. 3, pp. 400–401, 1987.
37. E. L. Kaplan and P. Meier, "Nonparametric Estimation from Incomplete Observations," *J. Amer. Statist. Assoc.*, vol. 53, no. 282, pp. 457–481, 1958.
38. GLM Team, "GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models," arXiv:2508.06471, 2025.
39. OpenAI, "Introducing SWE-bench Verified," 2024. [Online]. Available: https://openai.com/index/introducing-swe-bench-verified/
40. C. Gao, K. Ye, Y. Wang, and C. Xu, "AgentScheduler: Serving Context-Growing Agents for CoAgent Workflows," in *Proc. IEEE INFOCOM* (to appear), 2027.
41. Y. Liu, Z. Gan, Z. Gan, W. Wang, C. Chen, Y. Shan, X. Chen, Z. Han, Y. Zhu, S. Sun, and M. Guo, "Efficient Serving of LLM Applications with Probabilistic Demand Modeling," *ACM Trans. Archit. Code Optim.*, 2025.
42. Y. Qiao, S. Yu, S. Anzai, H. Ma, S. Yang, Y. Wang, M. Kim, Y. Wu, Y. Zhou, J. Xing, J. E. Gonzalez, I. Stoica, and H. Xu, "ConServe: Fine-Grained GPU Harvesting for LLM Online and Offline Co-Serving," in *Proc. ICML* (arXiv:2410.01228), 2026.
43. C.-C. Hsieh, Z. Zong, X. Chen, J. Li, J. Zhai, and L. Wen, "FlowPrefill: Decoupling Preemption from Prefill Scheduling Granularity to Mitigate Head-of-Line Blocking in LLM Serving," arXiv:2602.16603, 2026.
44. Y. Li, Y. Chen, J. Chen, E. Choukse, H. Qiu, G. E. Suh, R. Fonseca, Z. Scully, and U. Gupta, "Beyond Prediction: Tail-Aware Scheduling for LLM Inference," in *Proc. ICML* (arXiv:2606.18431), 2026.
