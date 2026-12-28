# Horizon 中英文论文深度只读审计报告

**审计对象**

- 英文稿 `submissions/iwqos2027/horizon-paper-blind.md`，共 337 行。
- 中文稿 `submissions/iwqos2027/horizon-paper-blind-zh.md`，共 337 行。
- 两稿引用的全部 10 张 PNG 图片，以及同目录下两份 PDF 的双盲元数据。
- 用户指定的 6 个核心代码文件，并补充核查了 v8 实验启动脚本、工作负载依赖、统计分析脚本、会期汇总及原始实验记录。

**审计口径**

本次以 **v8 实机结果和 v8 实际运行配置** 为判断依据。未将 v9 尚未回填、中文摘要与引言已先行修改、英文尚未同步等事项计入论文硬错误。

为方便定位，下文采用以下路径缩写。

| 缩写 | 实际路径 |
|---|---|
| 两稿 | 上述英文稿和中文稿，主体章节行号基本完全对应 |
| `E/` | `experiments/branching_workloads_20261210/` |
| `H/` | `experiments/branching_workloads_20261210/engine_hook/` |
| `W/` | `experiments/branching_workloads_20261210/workloads/` |
| `A/` | `experiments/branching_workloads_20261210/analysis/` |
| `T/` | `experiments/branching_workloads_20261210/outputs/v8_tables/` |
| `R/` | `outputs/branching-workloads-20261210/` |

本次还依据 `A/full_report.py:65–97` 和 `A/build_v8_tables.py:51–58`，独立从原始 JSONL 重算了本地归档的 **79 个 v8 会期、226 组策略相对 FCFS 的配对均值、公共样本数及 Bootstrap CI**。重算结果与归档汇总逐项一致。所有核算均在内存中完成，全程未创建、修改或删除文件。

---

# 一、总体审计结论

## 1.1 是否存在阻断投稿的 P0 硬错误

**存在。共确认 6 组 P0 问题。**

其中最严重的三项集中于论文核心方法的数学解释、关键基线的真实决策逻辑，以及实验公平性的事实陈述。

| 编号 | 级别 | 核心问题 | 证据性质 |
|---|---|---|---|
| P0-1 | P0 | \(U(h)\) 将任意一条解码分支退出计为整个程序完工，导致程序级净收益解释失效 | 数学反例、代码直接证实 |
| P0-2 | P0 | `new_tokens` 被写成真实新增 token 数和未缓存预填充上界，实际为词数换算估计，且大量低估 | 客户端源码、原始 JSONL |
| P0-3 | P0 | ReqGate 实际采用 `sprint2` 和两倍优先级门槛，重复计票不会影响其暂扣决策，论文的核心归因不成立 | 启动脚本、决策函数、代数证明 |
| P0-4 | P0 | “各策略锁定相同轨迹回放”与真实执行 DAG 不符，同一程序出现不同扇出宽度及调用数 | 实机 JSONL 直接对照 |
| P0-5 | P0 | 表 8 同一行混用全样本与剔除跑飞后的样本，并将其他会期的消融结果放进八臂会期标记行 | 会期 JSON、统计脚本、原始数据 |
| P0-6 | P0 | 图 1a、§2.2 把物理模型演算值表述为直接实测的混合 GPU 步长 | 机制手册、探针实现、标定数据、预算约束 |

另有多项 P1 问题，包括复杂度声明错误、KM 冷启动行为遗漏、Budget 的全负载 P99 改善宣称被实测反例推翻、表 3 的唯一性宣称与表内数字直接矛盾、44 个配置的展示范围不一致等。

## 1.2 经核查没有发现硬错误的核心部分

以下内容应当保留，避免误改。

| 核查项 | 结论 |
|---|---|
| 右删失 Kaplan–Meier 主递推 | 正确，与 `v8_core.py` 一致 |
| 在风险集合中加入一个 \(+\infty\) 伪观测 | 正确，与实现一致 |
| Pareto 尾部积分与 \(\alpha>1\) 的有限均值条件 | 正确 |
| \(\alpha=2\) 时尾部 \(m(a)=a\) | 正确 |
| 正长度样本下的后缀积分公式 | 正确，无分母、符号或积分上下限错误 |
| \(W_P\) 的求和与最大值组合 | 与实际代码一致，作为近似指标成立 |
| \(t_d\) 中的并发数和运行上下文项 | 与 v8 默认决策路径一致 |
| 默认 Horizon 的严格优先级比较、去重、自程序排除 | 与代码一致 |
| Horizon-Conservative 的严格 \(T_d<T_p\) 条件 | 与代码一致 |
| 隐藏运行请求时的槽位守恒与恢复 | 与实际代码一致 |
| 40/44 的显著改善计数 | 对本地归档的 44 个配置重新统计后成立 |
| 表 3 Horizon 的 −57.0% | 可从现有原始记录重构并复现 |
| §2–§6 中英文表格主要数字 | 未发现数字翻译颠倒、正负号互换或公式分支翻译冲突 |
| Markdown 稿件直接身份泄漏 | 未发现 |

**关键判断是，当前稿件的主要风险集中在已经实现的启发式算法被赋予了过强的数学含义，以及若干实验对照关系和结论超出了现有数据能够支持的范围。KM 积分本身没有发现需要推倒重写的代数错误。**

---

# 二、P0 级确凿硬错误

## P0-1　\(U(h)\) 数的是“至少一条分支退出的程序”，论文却把它解释成“整个程序完工”

**涉及文件**

- 两稿 §3.1，L74。
- 两稿 §3.3，L106–110。
- 两稿 §3.4，L114–121、L139–148。
- 两稿 §7，L295。
- `H/v8_core.py:276–287`。
- `H/prio_gate.py:118–138, 492–513`。

### 论文原文

中文稿 L118：

> 表示预期在 \(T_{d,k}\) 内完工的高优独立程序去重个数。立刻放行 \(v\) 会使这 \(U(T_{d,k})\) 个程序各自延误 \(T_p(v)\)。

英文稿 L118：

> count the distinct higher-priority programs expected to finish within \(T_{d,k}\).

论文公式为

\[
U(h)=
\left|
\left\{
Q\ne P(v):
W_Q<W_{P(v)},
\ \exists d\in Q:T_d(d)\le h
\right\}
\right|.
\]

### 真实代码

`H/prio_gate.py:126–137`：

```python
hs = sorted((d.remaining_out * step_s, d.prog ...)
            for d in ranked
            if d.rank * rank_margin <= v.rank
            and d.rank < v.rank
            and (v.prog is None or d.prog != v.prog))

units = set()
for td, u in hs:
    ...
    units.add(u)
    if len(units) * tp > td + paid:
        out.add(v.rid)
        break
```

这段实现确实与 L117 的存在量词一致。一个程序只要有**第一条**兄弟分支进入当前视界，就会加入 `units`。

然而 `H/v8_core.py:284–287` 的程序阶段剩余时间使用

```python
dec[u] = max(dec.get(u, 0.0), r)
return {u: pf[u] + dec[u] for u in pf}
```

因此，即使暂时忽略该程序所有正在预填充和等待的请求，在并行 AND-join 阶段，预测完工时间仍取决于

\[
\max_{d\in Q}T_d(d),
\]

现有 \(U(h)\) 的入选时间则取决于

\[
\min_{d\in Q}T_d(d).
\]

两者不是同一个事件。

### 可以直接推翻程序完工解释的数学反例

设纯解码步长为 \(t_d=0.03\) 秒。

| 程序 | 分支 | 剩余解码步数 | 剩余解码时间 |
|---|---|---:|---:|
| \(Q\) | \(d_1\) | 2 | 0.06 s |
| \(Q\) | \(d_2\) | 100 | 3.00 s |
| \(P(v)\) | 候选预填充 \(v\) | 预填充后还需 100 步 | 3.00 s |

另设候选预填充自身耗时 \(T_p(v)=1\) 秒，且它可以在一个混合步中完成预填充。

根据论文的阶段指标，

\[
W_Q=3\text{ s},\qquad W_{P(v)}=4\text{ s}.
\]

满足严格高优先级条件。

在第一个候选视界 \(h=0.06\) 秒处，

\[
U(h)=1,\qquad
U(h)T_p(v)=1>0.06.
\]

Horizon 将暂扣 \(v\)。

但是，程序 \(Q\) 的第二条分支还有 98 个解码步。无论现在执行这次预填充，还是等第一条分支退出后再执行，第二条分支都会承受这 1 秒干扰。

于是，在论文所采用的固定轨迹近似下：

- \(d_1\) 提前完成。
- \(d_2\) 的完成时间不变。
- 程序 \(Q\) 的阶段完成时间不变。
- 程序 \(P(v)\) 多等 0.06 秒。

实际程序总完成时间变化为

\[
\Delta\sum_P C_P=+0.06\text{ s}.
\]

论文的收益解释却给出

\[
1-0.06=0.94\text{ s}
\]

的正收益。

**该反例在没有新到达、没有预测误差、没有随机性、没有缓存干扰的条件下已经成立。**

### 与论文内部的进一步冲突

两稿 L107–108 明确强调并行解码以最慢分支为关键路径，而 L117–118 在计算程序受益数量时使用最快分支。两处对同一程序阶段的完工定义互相冲突。

此外，一个程序仍可能存在等待中的预填充兄弟，甚至尚未返回的工具调用。即使全部当前解码分支退出，也不足以保证整个 Program JCT 到达终点。

**裁定：P0。** 代码实现的去重机制真实存在，但论文所声称的“程序完工计数”和由此得到的程序总 JCT 净收益解释不成立。若保留当前 v8 算法，应明确将 \(U(h)\) 定义为至少有一个解码分支预计在视界内退出的不同程序数量，并将乘积解释为启发式收益代理量。

---

## P0-2　`new_tokens` 的来源和数学上界性质均被实机记录推翻

**涉及文件**

- 两稿 §3.1，L63、L70。
- 两稿 §3.2，L89–91。
- 两稿 §6，L287。
- `W/run_workload.py:148–166, 197–208, 403–405`。
- `W/clients.py:40–53, 88–91`。
- `H/prio_gate.py:161–167, 425–443`。

### 论文原文

中文稿 L63：

> 输入增量（`new_tokens`，\(N_{\text{new}}\)）给出相对父调用最长共享前缀之外的新增输入 token 数……该字段用于给出未缓存预填充上界。

英文稿表 1，L70：

> Upper-bounds remaining uncached prefill tokens \(L_p(r)\).

### 真实代码

`W/run_workload.py:154–166`：

```python
sig = [(m['role'], hash(m['content']),
        len(m['content'].split())) for m in messages]

...

return int(1.33 * (sum(s[2] for s in sig) - common))
```

真实公式为

\[
\widehat N_{\text{new}}
=
\left\lfloor
1.33\times
\text{共享完整消息前缀以外的空白分词数}
\right\rfloor.
\]

该计算没有使用模型 tokenizer，也没有直接计算 token 级最长公共前缀。

`H/prio_gate.py:164–166` 确实执行了

```python
rem = max(0, num_prompt - max(num_computed, cached_hit))
rem = min(rem, max(0, int(new_tokens_hint)))
```

因此，论文的 `min` 公式与代码一致，但它只能证明内部估计值被该提示值截断。它无法证明该提示值是真实未缓存工作量的上界。

### 原始实机记录反例

文件 `R/round10/v8h_llama8b_suite_mixed_s61/v8.jsonl`，第 1 行，首个程序的前两个请求。

| 字段 | 首请求 L0 | 第二个请求 L2 |
|---|---:|---:|
| `prompt_tokens` | 127 | 175 |
| `cached_tokens` | 0 | 128 |
| `xargs.aiolos_new_tokens` | 74 | 18 |
| `prompt_tokens - cached_tokens` | 127 | 47 |

首请求没有任何父调用，缓存命中数为零，真实未缓存输入为 127 token，而传给调度器的值只有 74。

\[
74<127.
\]

已经构成严格反例。

该会期的 4,529 个成功 LLM 调用中，有 **4,008 个**满足

\[
\texttt{prompt\_tokens}-\texttt{cached\_tokens}
>
\texttt{aiolos\_new\_tokens}.
\]

另一份独立证据位于 `R/round21/v8d_llama8b_suite_mixed_s61_allbase/v8.jsonl`，4,561 个调用中有 3,992 个出现相同方向的差异。

还存在第二层独立的数学问题。即使能够精确计算相对父调用的新增 token 数，只要父前缀已经同时从 GPU 和 CPU 缓存逐出，真实未缓存工作量就可能包含整个旧前缀。

代码自身已经承认这一点。`H/prio_gate.py:572–576`：

```python
# no client hint: a returning call whose prefix was
# evicted needs its whole prompt
```

### 影响范围

该提示量同时进入：

- 预填充耗时 \(T_p(v)\)。
- 排队键 \(W_P^{\rm pf}\)。
- 完整优先级 \(W_P\)。
- 输出长度估计器的 \(\log_2 N_{\rm new}\) 特征桶。

因此，这一错误涉及核心模型的输入定义和误差来源。

**裁定：P0。** 现有 v8 结果仍然是该估计器真实运行产生的结果。论文必须准确披露 `new_tokens` 为基于完整消息公共前缀和词数换算的客户端估计量，并撤销其对真实未缓存 token 数的普遍上界保证。

---

## P0-3　ReqGate 的实际门控条件使“兄弟重复计票导致错误暂扣”的核心实验归因失效

**涉及文件**

- 两稿 §2.2，L47。
- 两稿 §4.1，L166。
- 两稿 §4.2，L199。
- 两稿 §4.4，L261、L265–271。
- `E/cluster/ab_gate_v8.sh:76–99, 160`。
- `H/prio_gate.py:74–100, 118–138, 298–310, 342–357, 501–512`。
- `W/online_predictor.py:122–148`。
- `writing/horizon-paper-draft-zh.md:86, 219`，用于确认论文名称与实验臂的映射。

### 论文原文

中文稿 L47：

> ReqGate 将并行扇出分支穿插排队，将同一程序的每个解码兄弟重复计为独立程序，甚至允许解码分支拦截自身所属程序的待预填充兄弟。

英文稿 L261：

> Dropping program scope (ReqGate) forfeits a substantial share of the reduction ...

### 实验臂真实配置

论文 ReqGate 对应 `req_gate_ord_resid`。

`E/cluster/ab_gate_v8.sh:77,94`：

```bash
RULE=sprint2
MARGIN=2.0
BUDGET=0
```

```bash
req_gate_ord_resid)
    ...
    RULE=sprint2
    ORDER=1
    V7RESID=1
```

完整 Horizon 默认使用 `horizon` 规则，且 `H/prio_gate.py:510–512` 明确传入 `rank_margin=1.0`。

二者的实际差异如下。

| 决策组件 | Horizon | 实测 ReqGate |
|---|---|---|
| 程序 ID | 有 | 无 |
| 排队指标 | 程序预填充工作量之和 | 客户端单请求预测工作量 |
| 门控优先级 | 程序 \(W_P\) | 单请求 `aiolos_rank` |
| 优先级门槛 | 严格更高，margin 1 | 更高且至少满足两倍差距 |
| 允许的前瞻视界 | 所有候选退出视界 | 只接受 \(T_d<T_p\) |
| 解码步长 | 包含运行上下文 KV 项 | 不包含运行上下文 KV 项 |
| 在线残差估计 | KM + Pareto | 共享 KM 核心，缺少程序历史细桶 |
| Budget | 默认关闭 | 关闭 |

### 决定性的代数证据

`H/prio_gate.py:131–137`：

```python
for td, u in hs:
    if rule == 'sprint2' and td >= tp:
        break
    units.add(u)
    if len(units) * tp > td + paid:
        out.add(v.rid)
        break
```

实测 ReqGate 满足 `paid=0`。

当第一条符合门槛的解码器满足

\[
T_d<T_p
\]

时，第一次循环中已有

\[
|\mathrm{units}|=1.
\]

于是

\[
1\cdot T_p>T_d
\]

必然成立，函数立即 `break`。

如果第一条解码器满足 \(T_d\ge T_p\)，则循环直接结束，同样不会累计后续解码器。

所以，该实验臂的真实决策等价于

\[
\exists d:
\quad
2\,\mathrm{rank}(d)\le\mathrm{rank}(v)
\quad\land\quad
T_d(d)<T_p(v).
\]

**一条分支与八条同样满足条件的分支，对该门控规则的计票效果完全相同。**

源码注释也明确记录了这一性质。`H/prio_gate.py:87–89`：

> unit counting is vacuous under sprint2.

因此，论文将 ReqGate 的性能损失解释为重复计票造成的错误门控，已经被实际算法推翻。

其缺乏程序级同源排除、没有程序分组排序等事实仍然成立，但现有实验没有单独识别这些机制的贡献。

**裁定：P0。** 表 8 的 ReqGate 比较同时改变了程序信息、预测优先级、优先级门槛、前瞻规则和步长模型。不能将其作为仅移除程序视角的独立消融，也不能用该实验论证兄弟去重的独立收益。

---

## P0-4　“锁定相同轨迹回放”与实际执行的 DAG 直接冲突

**涉及文件**

- 两稿 §4.1，L164。
- `W/run_workload.py:278–297, 391–393`。
- `W/agents.py:87–99, 122–143, 193–220, 234–252`。
- `W/clients.py:41–47, 120–126`。
- 下列 v8 真实轨迹文件。

### 论文原文

中文稿：

> 我们评测六类开放泊松到达的智能体工作负载套件，并在各策略间锁定相同轨迹回放。

英文稿：

> We evaluate six open-loop Poisson workload suites with deterministic trace replay.

### 代码中的实际控制范围

`W/agents.py:91–95`：

```python
plan, p_node = await llm.chat(...)
subs = parse_json(plan, {}).get('subquestions', [])
subs = [s for s in subs if isinstance(s, str)][:cfg['max_branches']]

while len(subs) < cfg['min_branches']:
    subs.append(...)
```

初始扇出宽度依然取决于模型实时生成的 `subquestions` 数量。

当工作负载没有强制设置相同的 `min_branches=max_branches` 时，`locked` 选项没有把这个初始宽度锁死。

### 实机反例一，Dense 多租户混合种子 1

目录 `R/round10/v8h_llama8b_suite_mixed_s61/`。

同一程序 `deep_research-56-5ab38cdd5542992ade7c6de2`：

| 实验臂 | 文件及行号 | 初始扇出宽度 | 成功 LLM 调用数 | 首轮规划输出 |
|---|---|---:|---:|---:|
| FCFS | `fcfs.jsonl:68` | 7 | 50 | 133 token |
| Horizon | `v8.jsonl:70` | 3 | 18 | 369 token |

两条记录均为 `status=ok`，且具有相同的 `program_id` 和首调用 `seed_key=trunk.llm1`。

该会期所有 80 个程序中，有 3 个程序的扇出结构不同。FCFS 实际完成 4,561 次 LLM 调用，Horizon 完成 4,529 次。

该会期恰好是论文表 5 中 Dense Mix 的 **−51.9%** 结果来源，也是表 6 Dense Mix 遥测数据的来源。

### 实机反例二，Dense 多租户混合种子 3

目录 `R/round18/v8h_llama8b_suite_mixed_s63/`。

同一程序 `deep_research-26-5adefcf15542995ec70e8f4c`：

| 实验臂 | 文件及行号 | 扇出宽度 | 成功 LLM 调用数 |
|---|---|---:|---:|
| FCFS | `fcfs.jsonl:28` | 3 | 28 |
| Horizon | `v8.jsonl:74` | 7 | 58 |
| ReqGate | `req_gate_ord_resid.jsonl:75` | 3 | 28 |

这个种子恰好对应两稿 L205 讨论的 Horizon 落败案例。

### 实机反例三，表 3 的旗舰八臂轨迹

目录 `R/round21/v8d_llama8b_suite_mixed_s61_allbase/`。

| 程序 | FCFS | Horizon |
|---|---|---|
| `deep_research-37-...` | `fcfs.jsonl:51`，8 路、56 次调用 | `v8.jsonl:28`，7 路、52 次调用 |
| `deep_research-50-...` | `fcfs.jsonl:69`，7 路、48 次调用 | `v8.jsonl:57`，8 路、52 次调用 |

两个程序的调用次数变化正好互相抵消，因此只比较全局调用总数会漏掉这一问题。

### 实机反例四，表 8 的短解码强争用负载

目录 `R/round12/v8h_llama8b_mixed_s22/`。

`tool_caller-38-5a77a65b5542992a6e59df57` 在：

- `fcfs.jsonl:25` 执行 7 次 LLM 调用。
- `v8.jsonl:21` 执行 8 次 LLM 调用。

该负载的 200 个程序中，有 35 个程序的 LLM 调用次数在两臂之间不同，记录中的 `seed_key` 使用 `L0`、`L2` 等节点编号，与 `W/clients.py:43,120–126` 的非稳定键路径一致。

### 全量核查结果

对 `T/matrix.json` 中选定的 44 个 Horizon 会期逐个检查，发现：

- 5 个配置存在至少一个公共成功程序的扇出宽度变化。
- 14 个配置存在公共成功程序的成功 LLM 调用次数变化。

其中树搜索包含由运行速度决定的 OR-join 取消行为，调用数变化可能是调度策略的自然结果。上述 Dense Mix 的初始规划扇出变化则已经足以独立推翻“确定性完整轨迹回放”的表述。

**裁定：P0。** 现有数字可以作为实时生成、部分随机因素受控的在线实验结果使用。论文对各策略执行完全相同工作量的承诺不成立，尤其影响对调度机制独立收益和种子差异原因的归因。

---

## P0-5　表 8 混用过滤前后的 JCT，八臂行还混入其他会期的消融结果

**涉及文件**

- 两稿 §4.1，L166。
- 两稿 §4.4，L261–271。
- `A/build_v8_tables.py:62–86, 139–158`。
- `T/sessions.json:447–765, 3025–3121`。
- `T/sessions.md:12–13, 21–22, 44–45`。
- `writing/horizon-paper-draft-zh.md:319–320`。

### 错误 A，同一行混用全样本与 clean 样本

论文表 8，L270：

| 工作负载 | Horizon-Order | ReqGate | Conservative | Horizon |
|---|---:|---:|---:|---:|
| Dense 短解码强争用，分层 | −1.4% | −16.6% | −16.4% | −22.1% |
| Dense 短解码强争用，紧显存 | −10.8% | −33.3% | −32.6% | −34.6% |

`A/build_v8_tables.py:62–86` 明确定义过滤规则，当任一对照臂存在输出达到 4,000 token 的请求时，剔除该程序，另算 `mean_no_runaway`。

直接对照 `T/sessions.json`：

#### 分层条件 `llama8b_mixed_s22`

| 方法 | 全样本均值 | 过滤跑飞后 | 论文值 | 论文实际采用 |
|---|---:|---:|---:|---|
| Horizon-Order | **−1.4%** | −4.0% | −1.4% | 全样本，200 |
| ReqGate | −13.2% | **−16.6%** | −16.6% | 过滤后，196 |
| Conservative | −11.8% | **−16.4%** | −16.4% | 过滤后，196 |
| Horizon | −25.0% | **−22.1%** | −22.1% | 过滤后，198 |

证据行号：

- `T/sessions.json:495–513`。
- `T/sessions.json:532–550`。
- `T/sessions.json:569–587`。
- `T/sessions.json:3086–3104`。

#### 紧显存条件 `llama8b_mixed_s22_nooff`

| 方法 | 全样本均值 | 过滤跑飞后 | 论文值 | 论文实际采用 |
|---|---:|---:|---:|---|
| Horizon-Order | **−10.8%** | −10.1% | −10.8% | 全样本，200 |
| ReqGate | **−33.3%** | −30.6% | −33.3% | 全样本，200 |
| Conservative | −35.4% | **−32.6%** | −32.6% | 过滤后，195 |
| Horizon | −37.7% | **−34.6%** | −34.6% | 过滤后，197 |

证据行号：

- `T/sessions.json:656–674`。
- `T/sessions.json:693–711`。
- `T/sessions.json:730–748`。
- `T/sessions.json:3036–3054`。

这里已经发生了**策略排名反转**。

论文数字显示：

\[
-33.3\%<-32.6\%,
\]

即 ReqGate 优于 Conservative。

统一使用全样本则有：

\[
-35.4\%<-33.3\%.
\]

统一使用各自的 clean 样本也有：

\[
-32.6\%<-30.6\%.
\]

两种一致口径均得到 Conservative 优于 ReqGate。

### 错误 B，八臂会期行混入单独基线会期

两稿 L269：

> Dense Multi-Tenant Mix (8-arm) … −39.9% / −32.8% / −30.4% / −57.0%。

表 3 的八臂已有 FCFS、Horizon、Horizon-Order、ReqGate、PrioHold、Cadence、MARS-Engine、Autellix，里面没有 Conservative。

`T/sessions.json:2316–2320, 2483–2501` 记录了 Conservative 的实际来源：

```text
v8r_llama8b_suite_mixed_s61
fcfs_mean_s = 1261.0
v8_sprint2.mean = -30.4
paired_n = 77
```

而表 3 八臂会期的 FCFS 为 1,351.4 秒。

原始写作底稿 `writing/horizon-paper-draft-zh.md:319` 还明确将 −30.4% 标记为“基线会期”。当前两份盲稿均删去了该区分。

因此，该行不能被解读为同一八臂会期内部完成了包括 Conservative 的组件消融。

**裁定：P0。** 已证明存在不同样本筛选标准的混用，并且足以改变消融策略的相对排名。需要统一统计口径及受比较程序集合，并保留各项指标的实际会期来源。

---

## P0-6　图 1a 的混合步长数值来源是物理模型演算，当前稿件以直接实测形式呈现

**涉及文件**

- 两稿 L11、L21、§2.2 L37–41。
- 两稿表 2，L76–83。
- 两稿 §3.3，L103–110。
- `figures/fig1_motivation.png` 与 `figures_zh/fig1_motivation_zh.png`。
- `E/cluster/qwen_probe.py:26–39`。
- `E/cluster/calibrate.py:8–17`。
- `E/recordings_summary/qwen3_30b_a3b_tp2_probe.json:2–60`。
- `docs/v8-horizon-mechanism-guide.pdf` 第 4 页。

### 论文原文

中文稿 L21：

> 在 48 GB RTX A6000 GPU 上的动机实测。

中文稿 L37–39：

> 实测了上述瓶颈……在 Qwen3-30B-A3B 存在 12 个活跃解码请求时，纯解码步耗时 31.9 ms，混入单个满额预填充块后单步延迟升至 713.9 ms。

英文稿图 1：

> Motivation measurements on 48 GB RTX A6000 GPUs.

### 数值真实来源

机制手册 `docs/v8-horizon-mechanism-guide.pdf` 第 4 页明确从假设场景出发：

> 假设在 Qwen3-30B-A3B TP2 上，当前 GPU 里正有 \(b=12\) 个请求在解码，它们的上下文总和 \(C_{\rm run}=120,000\) tok。

随后计算

\[
\begin{aligned}
t_d
&=7.90+0.93\times12
  +1.07\times10^{-7}\times120000\times1000\\
&=7.90+11.16+12.84\\
&=31.9\text{ ms}.
\end{aligned}
\]

再将满块计算开销取整为 682 ms：

\[
\Delta\approx8192\times8.33\times10^{-5}
\approx0.682\text{ s},
\]

得到

\[
31.9+682=713.9\text{ ms}.
\]

该连续数值链与论文完全吻合。

### 探针实际测量的内容

`E/cluster/qwen_probe.py:31–39`：

```python
for n in (2048, 8192, 16384, 32768):
    ...
    await complete(..., n, 1, ...)
```

```python
for batch in (1, 8, 16):
    ...
    complete(..., 512, 256, ...)
```

探针分别测量独立预填充吞吐和固定输入长度的解码批次。归档 Qwen 探针中：

| 探针项目 | 实机记录 |
|---|---:|
| 独立 8192 token 预填充 | 588.6 / 584.7 ms |
| 解码 batch 1 | 7.88 ms |
| 解码 batch 8 | 16.44 ms |
| 解码 batch 16 | 22.69 ms |

现有探针没有执行 12 个解码器、120K 运行上下文与一个满额 8K 新预填充共同进批的测量。

### 额外的物理预算冲突

两稿 L33、L162 以及 `E/cluster/ab_gate_v8.sh:59–61` 已固定：

\[
B_{\rm chunk}=8192\text{ tokens}.
\]

该预算覆盖整个调度步。若 12 个在跑解码器各占用一个新 token，则同一步可分给预填充的预算最多为

\[
8192-12=8180.
\]

因此，严格意义上的“12 个解码 token 加 8192 个实际新算预填充 token 在同一批中执行”，与本实验设置的总预算不相容。

将约 8K 块作为近似模型是合理的，但不能同时把该近似描述为精确的满额混合批实测。

**裁定：P0。** 现有材料足以确认 31.9 ms 和 713.9 ms 有明确的物理模型演算来源。当前没有找到对应混合步长的独立原始实测，图 1a 及相关正文对测量性质的陈述超出了证据。Dense 28.7 ms / 1.27 s 同样未在已核查材料中找到相应直接混合步测量记录。22.4 倍、44.3 倍的比值计算本身正确。

---

# 三、P1 级明显逻辑、符号、中英文一致性或宣称过界问题

## P1-1　单步裂项抵消的代数方向正确，但“当且仅当”缺少决定性条件

**位置**　两稿 §3.3 L110、§3.4 L114–119。对照 `H/prio_gate.py:103–117`、`H/v8_core.py:302–338`。

论文写出

\[
m_v=\left\lceil\frac{L_p(v)}{B_{\rm chunk}}\right\rceil,
\quad
\Delta=B_{\rm chunk}s_{\rm tok},
\]

并得出

\[
\#\{d:m(a_d)\le m_v\}\Delta>t_d
\]

是单步暂扣降低总 JCT 的充要条件。

在所有块开销完全相同、每个解码请求独立对应一个结束事件、执行轨迹固定、被扣候选确实处于其程序关键路径的条件下，裂项抵消成立，没有正负号错误。

真实分块存在部分尾块。令第 \(i\) 个预填充块的实际边际开销为 \(\delta_i\)，解码器还需 \(n\) 个离散步。

立即执行产生的累计阻塞为

\[
D_0(n)=\sum_{i=1}^{\min(n,m_v)}\delta_i.
\]

推迟一个步产生的累计阻塞为

\[
D_1(n)=
\sum_{i=1}^{\min((n-1)_+,m_v)}\delta_i.
\]

因此实际节省量为

\[
D_0(n)-D_1(n)=
\begin{cases}
\delta_n,&1\le n\le m_v,\\
0,&n>m_v.
\end{cases}
\]

论文将这里的 \(\delta_n\) 全部替换为固定的满块 \(\Delta\)。

### 能改变决策方向的例子

取 \(L_p(v)=8192+100\)，两块分别为 8192 和 100 token，先按论文简化假定完整块预算可用。

采用表 2 的 MoE 常数：

\[
\delta_1\approx682.4\text{ ms},\qquad
\delta_2\approx8.33\text{ ms}.
\]

一个恰好在第 2 步退出的独立解码器只节省第二块的 8.33 ms。

若 \(t_d=31.9\) ms，论文判据认为

\[
682.4>31.9,
\]

而正确的单步交换结果为

\[
8.33<31.9.
\]

两者给出相反的决策。

更一般地，延迟 \(\ell\) 个解码步时，

\[
D_0(n)-D_\ell(n)=
\sum_{i=\min((n-\ell)_+,m_v)+1}^{\min(n,m_v)}
\delta_i.
\]

它也不普遍等于 \(T_p(v)\)。

代码的历史 `telescope` 路径至少对不足一块的候选使用了 `min(remaining_prefill, chunk_tokens)`。当前默认 Horizon 并不直接执行该单步判据，因此这一问题主要属于论文推导的适用条件和理论宣称范围。

---

## P1-2　\(W_P\) 与实现一致，但“阶段期望剩余时间”的概率解释过强

**位置**　两稿 L106–110。对照 `H/v8_core.py:276–287`。

论文使用

\[
W_P=W_P^{\rm pf}+\max_r m(a_r)t_d.
\]

对于随机分支剩余长度 \(X_r\)，随机阶段关键路径的条件期望一般为

\[
\mathbb E[\max_r X_r\mid\mathcal I].
\]

代码计算的是

\[
\max_r\mathbb E[X_r\mid\mathcal I].
\]

二者满足

\[
\mathbb E[\max_r X_r\mid\mathcal I]
\ge
\max_r\mathbb E[X_r\mid\mathcal I].
\]

例如两个独立分支的剩余长度均以相同概率取 1 或 3，则

\[
\max(\mathbb E X_1,\mathbb E X_2)=2,
\]

但

\[
\mathbb E[\max(X_1,X_2)]=2.5.
\]

论文 L110 已提到确定性等价近似，因此这项不判为公式实现错误。但 L106 的“预期剩余 GPU 阶段时间”应明确限定为条件均值代入后的近似阶段指标。

此外，L108 所称“活跃解码（\(W_P^{\rm pf}=0\)）”仅在其程序没有任何待预填充兄弟时成立。一个正在解码的分支完全可能属于 \(W_P^{\rm pf}>0\) 的程序，这也是论文引入程序聚合机制的直接场景。

---

## P1-3　KM 桶选择条件没有完整覆盖实际代码，尤其遗漏全局强制退避及冷启动

**位置**　两稿 §3.2 L89–99、算法 1 L131–139。对照 `H/v8_core.py:129–131, 168–231, 240–248`、`H/prio_gate.py:425–435, 644–654`。

论文称选择第一个满足

\[
\mathrm{at\_risk}(a)\ge5
\]

的桶。

实际代码具有下列行为：

| 项目 | 真实实现 | 代码行号 |
|---|---|---|
| 查询风险数 | 已完成长度严格大于 \(a\) 的数量，加删失年龄严格大于 \(a\) 的数量 | `v8_core.py:129–131` |
| 伪观测 | 拟合时加入，查询风险数不计入 | `107,129–131` |
| 全局兜底 | 所有桶均不足 5 个风险样本时，仍返回有完成样本的全局桶 | `211–223` |
| 完全冷启动 | 返回 \(\max(64-a,a,1)\) | `225–230` |
| 最终输出 | 对残差应用至少为 1 的下限 | `231` |
| 首轮分桶 | 缺少 `last_out` 时只有 \(k_2,k_3,k_4\) 三个桶 | `185–192,240–248` |
| 桶键生成 | 初次看见请求时确定，并按 request ID 缓存 | `prio_gate.py:425–435` |
| 完成过滤 | 缺少键、请求中止、输出长度为零时均不入桶 | `prio_gate.py:644–654` |

其中至少有两个重要后果。

第一，论文的拟合风险集合 \(n_k\) 与运行时选择桶的 `at_risk(a)` 不是完全相同的计数。实现对应

\[
n_k=\#(y_i\ge t_k)+\#(a_i\ge t_k)+1
\]

以及

\[
N_{\rm query}(a)=\#(y_i>a)+\#(a_i>a).
\]

两者可以合法地具有不同用途，但必须分别定义。

第二，任一桶达到其最大观测年龄 \(t_L\) 后，其 `at_risk(a)` 已经为零，因此不能按“至少 5 个风险样本”的条件继续使用该桶。实际尾部查询依赖进一步退避及最终的全局桶兜底。

只依照当前论文的文字，无法完整复现这一行为。

---

## P1-4　首次观测至首次有效拟合之间存在 NaN 路径，论文算法未覆盖

**位置**　两稿 L91–99、L136–153。对照 `H/v8_core.py:153–161, 211–231, 282–287` 和 `H/prio_gate.py:461–464, 644–654`。

`Residual.mean_residual()`：

```python
if not self._t:
    return float('nan')
```

但是全局桶选择逻辑：

```python
return g if g is not None and g.n > 0 else None
```

使用的是完成样本数量，未检查该桶是否已经完成首次拟合。

因此以下状态真实可达：

1. 引擎已经完成第一次空拟合。
2. 第一个请求完成并写入样本。
3. 下一次 1 秒刷新尚未发生。
4. 全局桶已有完成样本，但 `self._t` 仍为空。

对实际纯函数进行内存核查得到：

| 状态 | 查询结果 |
|---|---:|
| 完全没有样本，\(a=0\) | 64.0 |
| 写入首个长度为 6 的完成样本，尚未拟合 | NaN |
| 完成拟合后，\(a=0\) | 9.0 |

在 `phase_remaining()` 中，`max(0.0, nan)` 还会使该请求的解码贡献被置为零。

该行为也由 `E/README.md:1294–1296` 明确记录。

**裁定：P1，真实实现边界缺陷。** 已证明存在该路径，未确认其对现有主要实验均值造成可测量的影响。

---

## P1-5　Pareto 无界尾与实验 4,096 token 硬上限之间缺少必要的随机变量区分

**位置**　两稿 L72、L93–99、L162。对照 `H/v8_core.py:114–161`、`W/clients.py:40–49, 69–74`。

论文定义

\[
m(a)=\mathbb E[Y-a\mid Y>a]
\]

且将 \(Y\) 表述为请求真实输出长度。

实验又采用 4,096 token 上限。因此对实验中实际可执行的输出长度，应有

\[
Y\le4096.
\]

于是

\[
m_{\rm actual}(a)\le4096-a.
\]

特别是

\[
m_{\rm actual}(4095)=1
\]

只要相应条件事件具有正概率。

代码使用无界 Pareto 尾。以完成观测 \(\{100,4096\}\) 为例，直接查询该实现得到

\[
\widehat m(4095)=2049.
\]

这在无界模型下计算正确，但已经超出真实剩余输出最多 1 token 的物理限制。

同时，当 \(a\ge4096\) 时，实际有界随机变量对应的条件事件 \(Y>a\) 概率为零。

因此应当区分：

- 实机的受输出上限约束的随机长度。
- 调度器使用的无界平滑生存模型。
- 模型产生的剩余长度估计值 \(\widehat m(a)\)。

这项问题不影响 Pareto 积分的代数正确性，但影响“精确条件期望”的统计含义。

---

## P1-6　查询复杂度、每候选门控复杂度和整步复杂度均与实现不符

**位置**　两稿 L55、L93、L97、L121、L156；图 2。对照 `H/v8_core.py:87–151, 194–225`、`H/prio_gate.py:118–138, 320–336, 445–489`。

### ① 残差查询

论文写 \(O(1)\) 查表。

代码实际执行：

```python
bisect.bisect_right(self._evs, a)
bisect.bisect_right(self._ces, a)
bisect.bisect_right(t, a)
```

确定所在区间之后，积分计算为 \(O(1)\)。确定区间本身需要二分查找。

若桶内观测数为 \(M\)，则当前查询实现为

\[
O(\log M).
\]

四级退避是常数层数，不会消除桶内二分查找成本。

### ② 暂扣检查

论文 L121 声称每个候选为 \(O(|\mathcal D|)\)。

实际 `H/prio_gate.py:120–128` 在每个候选内部执行

```python
hs = sorted(...)
```

设 \(D=|\mathcal D|\)，则每候选最坏复杂度为

\[
O(D\log D).
\]

### ③ 每步总开销

论文 L156：

\[
O(|R|+|W|\log|W|).
\]

令 \(V\) 为候选预填充数量，忽略缓存查询内部成本和周期重拟合时，至少需要考虑

\[
O\left(
(|R|+|W|)\log M
+
|W|\log|W|
+
VD\log D
\right).
\]

如果将窗口大小和最大并发 64 全部视为独立于输入规模的固定部署常数，可进一步简化部分项。但这不能证明当前通用算法描述下的每候选线性复杂度。

### ④ “每秒重拟合位于热路径之外”

`H/prio_gate.py:335–336,461–464` 明确通过 `schedule()` 同步调用：

```python
self._v8_pools.set_inflight(...)
self._v8_pools.fit()
```

`H/v8_core.py:90` 又执行：

```python
evs = sorted(self.ev)
```

重拟合是周期性地在调度调用内部执行，没有独立后台线程或异步任务。

### ⑤ 亚毫秒声明缺少对应 v8 日志证据

当前源码 `H/prio_gate.py:415–420` 已支持 `hook_cpu_us` 统计。

对本地归档中 107 份相关 v8 引擎日志的 8,190 条 `AIOLOS_GATE_STATS` 记录检查后，未发现该字段。

因此，只能确认当前源码具备测量能力，尚不能由这些已归档的 v8 日志证实 L156 的亚毫秒开销宣称。

---

## P1-7　默认 Horizon 的程序阶段并不覆盖引擎内全部在途请求

**位置**　两稿 L23、L59–61、L130–132、L156、L242。对照 `H/prio_gate.py:193–198, 324–325, 448–451, 667–707`、`E/cluster/ab_gate_v8.sh:81,97–109`。

论文定义

\[
\mathcal F(P)=
\{r\in\mathcal R\cup\mathcal W:P(r)=P\}
\]

并称其为引擎内的全部请求。

实际默认 v8 构造为

```python
run = [self._v8_view(r, False) for r in self.running]
wait = [self._v8_view(r, True) for r in self.waiting]
```

`skipped_waiting` 没有进入上述程序阶段。

实验启动脚本将 `ALLW=0` 作为默认值，仅在 `v8_all`、`v8_kv2_all` 等变体中置为 1。

`E/README.md:1214–1225` 还记录了这一实现边界和结构化请求绕过主等待队列的机制。

在 `R/round21/v8d_llama8b_suite_mixed_s61_allbase/v8.jsonl` 中，我统计到 4,561 个成功调用中有 3,914 个具有结构化输出标志，约为 85.8%。

该比例说明这一队列差异涉及大量调用。已经进入运行集合的结构化请求仍会被默认门控看到，不能将其进一步解释为 85.8% 的请求完全未被调度。

UnifiedQueue 的真实 `_aw_movable()` 也比论文描述更宽：

- 语法等待状态需要语法编译成功。
- 远程 KV 等待状态不移动。
- 流式输入等待状态不移动。
- 其他被跳过的状态默认允许移入主队列。

因此，程序阶段的定义应当限定为**当前调度器可见的运行请求和受治理的等待请求**。当前 §3.1、§3.4 与 §4.3 的口径没有完全统一。

---

## P1-8　Horizon-Budget 的墙钟记账语义与实际代码存在差异

**位置**　两稿 L123–125、L147。对照 `H/prio_gate.py:312–318,359–360,507–512,722–724`。

论文写每步累计真实墙钟暂扣时间，且每个程序计一次。

同程序去重确实正确：

```python
self._last_gated_units = {
    unit_by_rid[r] for r in gated ...
}
```

但时间增量实际为

```python
dt = min(max(0.0, now - self._last_t), 1.0)
```

因此真实实现为

\[
\tau_P^{(i+1)}
=
\tau_P^{(i)}
+
\mathbf 1_{\{P\text{ 上步被扣}\}}
\min\{1,\max(0,t_{i+1}-t_i)\}.
\]

有两个未披露的限制：

1. 使用相邻调度调用的宿主墙钟差。
2. 每个增量最多计 1 秒。

例如相邻调用间隔 1.27 秒时，计入预算的时间只有 1 秒。

此外，L125 所称“放行门槛线性提高”在符号方向上不严谨。增加 \(\tau_P\) 后提高的是**继续暂扣所需的收益门槛**，从而更容易放行。

该机制可以限制反复门控，但获得门控放行资格也不等于立即获得 vLLM 的实际准入槽位。现有公式没有证明完整的端到端无饥饿保证。

---

## P1-9　表 3 的“唯一全面改善策略”被同一张表直接推翻，中英文显著性表述存在差异

**位置**　两稿表 3 L174–183、正文 L197。对照 `A/full_report.py:82–97`。

英文稿：

> Horizon ... is the only policy that improves every tenant class along with P95, P99, and total computed tokens.

中文稿：

> 并且是唯一在全部四类租户以及 P95、P99 和总计算 token 上同时显著改善的策略。

表中实际数字如下。

| 方法 | api | DR | pipe | swe | P95 | P99 | 计算 token |
|---|---:|---:|---:|---:|---:|---:|---:|
| Horizon | −84.0% | −55.0% | −57.5% | −39.4% | −30.4% | −18.4% | −39.0% |
| Horizon-Order | −62.5% | −44.0% | −25.0% | −25.0% | −22.0% | −12.6% | −20.7% |
| ReqGate | −80.0% | −19.0% | −44.5% | −10.6% | −9.9% | −6.2% | −27.5% |

三个策略在所列七个指标上的点估计全部为负。

因此英文稿的 `only policy` 明确错误。

中文稿增加了“显著”这一统计限定，但 `A/full_report.py:90–97` 的 Bootstrap 只计算 `ci_mean`，没有给出每个租户、P95、P99 以及计算 token 的显著性检验。

进一步对表 3 可恢复的 77 个公共程序独立进行配对 Bootstrap 后，Horizon-Order 的四类租户 JCT、P95、P99 的改善区间也全部落在零以下。仅凭增加“显著”二字，无法挽救该唯一性宣称。

**这是 §2–§6 中确认存在的关键中英文语义差异之一。**

---

## P1-10　40/44 的统计计数成立，但表 5 与图 3 没有展示这 44 个配置

**位置**　两稿 L201、L203、L207–222。对照 `T/matrix.md:3–46`、`T/matrix.json`、`A/build_v8_tables.py:113–136,198–225`。

论文原文：

> 表 5 与图 3 汇总了双架构共 44 个工作负载与模型配置点的实测结果。

按表 5 实际列出的种子和独立配置计数：

| 架构 | 逐行配置数量 | 合计 |
|---|---|---:|
| MoE | \(3+3+1+1+2+2\) | 12 |
| Dense | \(3+3+3+3+2+3\) | 17 |
| 总计 | | **29** |

图 3 是表 5 的多种子聚合展示，没有再补充另外 15 个独立配置。

本地 `T/matrix.json` 则确实具有 44 个配置。独立复算得到：

| 模型 | 总配置数 | Horizon 相对 FCFS 的 CI 上端点小于零 |
|---|---:|---:|
| MoE | 16 | 14 |
| Dense | 28 | 26 |
| 合计 | **44** | **40** |

因此 **40/44 本身可以验证**。

两套配置集合的差异包括：

- 归档矩阵含额外的 `mixed_s22`、`mixed_s33_nooff`。
- 含 `llama8b_longctx_s61`。
- 含额外的 Dense `swe_loop`。
- 含到达率扫描、分层容量扫描及其他紧显存配置。
- 论文表 5 加入了本地旧矩阵中尚未收录的 Dense 多波 DAG 其余种子。

按配置名称匹配，当前表 5 与旧矩阵只有 27 个配置键重合，且部分重合键又使用了后续不同会期的数据。

因此，L203 的问题是把不同统计集合写成同一集合。40/44 的结论必须明确对应哪一版 44 配置的归档矩阵，不能由目前表 5 与图 3 直接推出。

---

## P1-11　“剩余四个配置暂扣极少触发，且均落在 −4.8% 噪声范围内”有两个实测反例

**位置**　两稿 L203、L215、L221、L295。对照 `T/telemetry.md:55,61–62,279`、`T/sessions.md:14–15,30,73`。

### 反例一，MoE 树搜索并非极少触发门控

`T/telemetry.md:55`：

```text
MoE tree s61 | v8 horizon | ... | gated 0.62
```

意味着

\[
\mathrm{gated\_share}=62\%.
\]

独立的 Budget 对照会期中，`T/telemetry.md:279` 记录基础 Horizon 的触发率仍然是 58%。

这与“暂扣极少触发”直接冲突。

### 反例二，44 配置矩阵中的 Dense 流水线点估计超过 4.8%

`T/sessions.md:15`：

```text
v8h_llama8b_pipeline_s61
Horizon +7.9%, CI [-2.7%, +23.0%], 49/50
```

表 5 使用的是另一个控制会期。

`T/sessions.md:14`：

```text
v8b_llama8b_pipeline_s61_ctrl
Horizon -3.0%
fcfs_rep -4.8%
```

其中 `T/sessions.json:6103–6106` 给出重复 FCFS 的区间为

\[
-4.8\%\quad[-10.5\%,+0.8\%].
\]

单次重复实验的相对变化 −4.8% 既不是标准差，也不是经过估计的对称等效界。

并且 `T/sessions.md:30` 的另一个 FCFS 重复实验还有 +9.2% 的变化。

因此，“未达到统计显著”可以由部分结果支持，“均位于固定 ±4.8% 的噪声带内”不能由此推出。

---

## P1-12　“树搜索保持中性”与 Dense 树搜索三粒种子的显著改善直接冲突

**位置**　两稿 L25、L31、L203、L215、L220、L295。对照 `T/sessions.md:35,37–38`。

表 5 的 Dense Tree Search 三个 Horizon 数据点为：

| 种子 | Mean JCT | 95% CI |
|---|---:|---:|
| s61 | −12.1% | [−21.5%, −0.8%] |
| s62 | −18.9% | [−27.8%, −9.7%] |
| s63 | −12.5% | [−21.9%, −0.7%] |

其三种子算术平均为

\[
\frac{-12.1-18.9-12.5}{3}=-14.5\%.
\]

两稿结论 L295 却将树搜索整体归为运行噪声范围内的负载。

中文稿：

> 同时同质流水线与树搜索保持在运行噪声范围内。

英文稿：

> homogeneous pipelines and trees remain within run-to-run variance.

仅 MoE Tree 的 +3.1% 属于未显著改善的控制点。Dense Tree 三个种子均与该整体表述冲突。

---

## P1-13　Horizon-Budget 在全部测试负载上改善 P99 的宣称被同会期数据推翻

**位置**　两稿 §4.4 L273、L277，图 5c。对照 `T/sessions.json:6195–6321, 7429–7933`。

中文稿原文：

> 计入累计暂扣等待时间在全部测试负载上均压低了 P99 JCT。

英文稿：

> Accounting for cumulative deferral reduces P99 JCT across every tested workload.

已归档的五个 Horizon-Budget 同会期对照如下。

| 工作负载 | Horizon P99 相对 FCFS | Budget P99 相对 FCFS | Budget 相比 Horizon |
|---|---:|---:|---|
| MoE Mix | −3.4% | −13.5% | 改善 |
| MoE Fork-Join DR | −13.7% | −26.3% | 改善 |
| MoE Tree | +12.3% | +2.7% | 改善 |
| Dense Tree | +5.6% | +1.1% | 改善 |
| **Dense Mix** | **−12.1%** | **−9.8%** | **恶化** |

Dense Mix 原始绝对值见 `T/runs/v8b_llama8b_suite_mixed_s61_cad.json:7,55,81`：

\[
P99_{\rm FCFS}=3108.80\text{ s},
\]

\[
P99_{\rm Horizon}=2731.23\text{ s},
\]

\[
P99_{\rm Budget}=2803.57\text{ s}.
\]

因此 Budget 相比基础 Horizon 增加了

\[
2803.57-2731.23=72.34\text{ s}.
\]

当前图 5c 只画出了另四个改善案例，没有展示这个反例。

此外，MoE Tree 的 Mean JCT 从 +3.1% 变为 +1.8%，均值和尾部同时改善，也不符合正文所称所有树搜索均表现为牺牲均值换取尾部的相同权衡。

**可验证的结果是，已有五组同会期实验中有四组 Budget 降低了 P99。**

---

## P1-14　“相对基线领先幅度随负载单调扩大”与图 1b、图 5b 数值不符

**位置**　两稿 L273–275。对照 `T/sessions.md:21–22,26–27,65–68`、`writing/horizon-paper-draft-zh.md:325–334`。

根据论文实际使用的绘图数据计算。

### Dense Mix

| 到达率 | Horizon | ReqGate | PrioHold | 相对 ReqGate 领先 | 相对 PrioHold 领先 |
|---:|---:|---:|---:|---:|---:|
| 0.06 | −37.6% | −22.9% | −28.0% | 14.7 点 | 9.6 点 |
| 0.10 | −51.9% | −25.4% | −15.7% | 26.5 点 | 36.2 点 |
| 0.14 | −59.8% | −40.6% | −32.5% | 19.2 点 | 27.3 点 |

两项领先幅度均在中负载达到最大，随后下降。

### MoE Mix

| 到达率 | Horizon | ReqGate | 相对 ReqGate 领先 |
|---:|---:|---:|---:|
| 0.15 | −34.7% | −30.8% | 3.9 点 |
| 0.30 | −51.7% | −33.1% | 18.6 点 |
| 0.45 | −55.5% | −40.3% | 15.2 点 |

MoE 同样存在反例。

两个架构上，Horizon **相对 FCFS 的自身降幅**随三个负载点单调增大，这一点成立。相对其他竞争策略的领先幅度没有普遍的单调性。

---

## P1-15　默认多租户收益区间与“全面领先”宣称超出表内数据

**位置**　两稿 L7、L25、L201、L203、L205、L211、L217、L222、L295。

两稿反复给出：

> 45%–57%

但是 Dense 默认 50 GiB 多租户混合种子 3 在表 5 中明确为 −44.3%。按整数四舍五入为 44%，并不属于 45%–57%。

若限定默认到达率、默认分层的表 3 与表 5 已展示多租户实验，真实点估计区间为

\[
44.3\%\text{–}57.0\%.
\]

如果将图 1b 和图 5b 的负载扫描也纳入“开启 CPU KV 分层的多租户混合负载”，已展示范围进一步扩展至

\[
34.7\%\text{–}59.8\%.
\]

此外，图 3 图注与 L203 的领先宣称存在明确例外。

`T/sessions.md:43`，Dense 紧显存 DR 第三个种子：

| 策略 | Mean JCT |
|---|---:|
| Horizon | −12.1% |
| ReqGate | −14.9% |
| PrioHold | −17.8% |

基础 Horizon 同时落后于两个竞争策略。

Dense 多租户种子 3 同样存在 ReqGate −53.1% 优于 Horizon −44.3% 的情况，正文 L205 已经承认。

如果“领先”专指图 3 展示的多种子聚合均值，则均值层面的部分结论成立。若解释为逐配置或全部种子领先，则被表 5 直接推翻。

---

## P1-16　图 1b、图 5b 和表 5 中若干 FCFS 标签不能作为对应 Horizon 百分比的实际分母

**位置**　两稿 L21、L207–222、L273。对照 `A/build_v8_tables.py:123–158,209–217`。

实际统计脚本允许在同一个矩阵行中从不同会期选取不同实验臂。每个实验臂使用自身会期的 FCFS，但矩阵展示的行级 FCFS 优先取 `v8r_` 主会期值。

由此产生下列可复现的差异。

| 论文位置 | 展示的 FCFS | Horizon 实际配对 FCFS | Horizon 结果 | 证据 |
|---|---:|---:|---:|---|
| 图 1b，Dense 0.10 | 1261 s | 1418.1 s | −51.9% | `T/sessions.json:1965–2013,2316–2320` |
| 图 5b，MoE 0.30 | 905 s | 920.3 s | −51.7% | `T/sessions.json:200–204,2116–2164` |
| 表 5，MoE Coding Loop | 1208 s | 1266.0 s | −11.2% | `T/sessions.md:70–71` |
| 表 5，MoE Pipeline | 447 s | 419.8 s | +1.7% | `T/sessions.md:61–62` |
| 表 5，MoE Tree | 177 s | 182.0 s | +3.1% | `T/sessions.md:73–74` |
| 表 5，MoE 紧显存 DR 第二粒种子 | 295 s | 298.5 s | −48.0% | `T/sessions.md:76–77` |

例如 Dense 0.10 的实际 Horizon 均值为 681.72 秒。

使用真实分母：

\[
\frac{681.72}{1418.1}-1\approx-51.9\%.
\]

使用图中标出的分母：

\[
\frac{681.72}{1261.0}-1\approx-45.9\%.
\]

差距约 6 个百分点。

各百分比本身可以是正确的会期内配对结果，但单个 FCFS 标签不能同时代表同一行所有策略的分母。

---

## P1-17　图 3 的部分多种子柱状图使用不同种子集合

**位置**　两稿 L201、L221–222，图 3b。

Dense Tight-KV DR 行：

| 策略 | 种子 1 | 种子 2 | 种子 3 |
|---|---:|---:|---:|
| Horizon | −53.4% | −43.3% | −12.1% |
| ReqGate | −22.2% | 缺失 | −14.9% |
| PrioHold | −20.1% | 缺失 | −17.8% |

图 3b 标注 `Tight-KV DR (3s)`，Horizon 绘制值约 −36%，对应

\[
\frac{-53.4-43.3-12.1}{3}=-36.27\%.
\]

其他两根柱子约为 −19%，分别对应两个已有种子的平均值：

\[
\frac{-22.2-14.9}{2}=-18.55\%,
\]

\[
\frac{-20.1-17.8}{2}=-18.95\%.
\]

若三种策略统一使用共同具有数据的种子 1 和 3，Horizon 应为

\[
\frac{-53.4-12.1}{2}=-32.75\%.
\]

图 3b 的 Dense Pipeline 也存在 Horizon 两粒种子、对手仅一粒种子的情况。

这里没有发现均值加法错误，但图中统一的种子数标记掩盖了每根柱子实际统计集合的区别。

---

## P1-18　实验设置承诺普遍报告 CI 与完工率，实际表格没有满足

**位置**　两稿 L166、L207–222、L246–257、L263–271。对照 `A/full_report.py:65–97`、`T/matrix.md:23,30,36–41`。

英文稿 L166：

> Every relative percentage is ... reported with 95% bootstrap confidence intervals.

中文稿：

> 全部相对百分比均严格与同一会期背靠背运行的 FCFS 配对计算，给出 95% Bootstrap 置信区间。

实际情况：

- 表 3、表 4 仅提供 Mean JCT 的 CI。
- 表 5 没有列出 CI。
- 表 7 仅个别行提供 CI。
- 表 8 没有列出 CI。
- 分租户改善、P95、P99、计算 token 的 CI 未由当前统计函数生成。

完工率披露同样存在实质性缺口。

例如表 5 MoE Coding Loop 的 −11.2% 来自 `T/sessions.md:70`：

```text
FCFS 25/30
Horizon 25/30
paired n = 25
capped calls 1/8
```

表 5 Dense 紧显存 DR 的 −53.4% 来自 `T/sessions.md:40`：

```text
FCFS 100/100
Horizon 99/100
paired n = 99
```

更极端的例子出现在支撑 40/44 结论的矩阵中。`T/matrix.md:30` 的 Dense 紧显存 Coding Loop 只有 5 个公共成功程序：

\[
\mathrm{FCFS}=11/20,\qquad
\mathrm{Horizon}=13/20,\qquad
n_{\rm common}=5.
\]

其 −47.5% 和显著性统计均针对这 5 个公共成功程序。

因此，40/44 可以复现，但不能不加限定地解释为覆盖全部到达程序的显著改善。

---

## P1-19　20 GiB UnifiedQueue 的 −79.5% 没有直接配套的同会期 PrioHold 证据

**位置**　两稿 L240、L242–257。对照 `T/sessions.json:6667–6754`、`writing/horizon-paper-draft-zh.md:303–305`。

表 7 的 20 GiB 部分列出：

| 方法 | 完工数 | Mean JCT |
|---|---:|---:|
| FCFS | 61/80 | 3679.7 s |
| Horizon | 71/80 | −47.3% |
| Horizon+UnifiedQueue | 78/80 | −79.5% |

没有列出同会期 PrioHold。

图 4b 中的 PrioHold 约 −69.7%，可对应 `T/sessions.json:6667–6754` 的另一份 20 GiB 会期：

| 方法 | 原始归档结果 |
|---|---:|
| FCFS | 62/80，3206.5 s |
| Horizon | 69/80，−49.0% |
| PrioHold | 79/80，−69.7% |
| 公共程序 | 57 |

后续 UnifiedQueue 底稿同时给出 54 个公共程序，FCFS 为 61/80。

两组数据的完工数、FCFS 均值和公共程序集合都不同。

因此，有证据支持“基础版在某一会期落后于 PrioHold”和“另一会期增开 UnifiedQueue 后相对 FCFS 改善 79.5%”。现有表格不能证明两者在相同 54 个程序上的直接优势。

另需注意，−79.5% 对应的统计总体为 54 个公共完成程序，占总到达程序的 67.5%。78/80 是 UnifiedQueue 自身完工率。摘要、引言与结论没有明确区分这两个分母。

**证据边界**：本地 `T/run_dirs.txt` 的 79 个归档会期不包含该后续 `v8e` 实机目录。这项裁定针对直接对照和统计口径，未将 −79.5% 本身判定为错误数字。

---

## P1-20　表 6 和图 4a 的计算 token 指标被扩大解释为总计算量或重算量

**位置**　两稿 L197、L226–240，图 4a 最右侧 `Recompute: −20% tok`。对照 `A/full_report.py:74–89`、`A/v8_telemetry.py:41–50`。

实际遥测：

```python
comp, hit, ext = (
    x.get('pt_local_compute', 0),
    x.get('pt_local_cache_hit', 0),
    x.get('pt_external_kv_transfer', 0)
)
```

`computed_M` 直接取 `local_compute` 的 prompt token 数。

因此，该指标统计的是本地实际计算的预填充 token，包含：

- 真正首次出现的新输入。
- 缓存未命中需要重新计算的历史输入。
- 其他被计入本地 prompt compute 的 token。

它不包含全部解码计算，也没有把首次计算和重计算分开。

图 4a 的 Dense Tight DR 数据可复现为：

- `R/round17/v8h_llama8b_drlock_s33_nooff/metrics-fcfs-after.prom:123`  
  `local_compute = 18,076,565`
- 同目录 `metrics-v8-after.prom:123`  
  `local_compute = 14,396,623`

\[
\frac{14,396,623}{18,076,565}-1
=-20.36\%.
\]

−20% 的数字正确，但它是本地预填充计算 token 的下降。当前计数器不能单独证明重算 token 恰好下降 20%。

此外，JCT 的统计按公共成功程序过滤，Prometheus 的 `computed_M` 则取全会期计数器增量。表 3 中“77 个全臂公共程序”的限定不能自动应用于计算 token 列。

---

## P1-21　Autellix 的“非抢占”与 MARS-Engine 的实际策略需要更精确限定

**位置**　两稿 L47、L166、L197、L281、L291。对照 `H/baselines.py:15–29,49–59,135–175`、`H/mars.py:29–32,115–175`、`E/cluster/ab_gate_v8.sh:85–96`。

### Autellix

实际实验臂为 `autellix_nopreempt`，其启动脚本设置

```bash
export AUTELLIX_DISPLACE=0
```

这关闭的是主动槽位置换。vLLM 自身的 KV 不足抢占仍然存在。

真实日志：

`R/round11/v8r_llama8b_suite_mixed_s61/engine-autellix_nopreempt.log:6439`

```json
{"demotions": 1718, "promotions": 1183, "displacements": 0}
```

同目录 `metrics-autellix_nopreempt-after.prom:286`：

```text
vllm:num_preemptions_total ... 15.0
```

起始值为 0。

因此，实机确实发生了 15 次引擎抢占。非抢占只能限定为不执行主动优先级槽位置换。

### MARS-Engine

`H/mars.py:115–175` 根据当前请求 ID、剩余 prompt、反馈层级、上次调度时间和抢占次数决定层级及处理顺序。

`E/cluster/ab_gate_v8.sh:90` 的 `mars_engine_only` 没有发送程序 ID，也没有启用客户端 `--mars-admission`。

因此：

- §6 表述未部署外层准入控制器，与实现一致。
- MARS-Engine 的四级反馈、分块调整及抢占顺序真实存在。
- L47、L197 将 MARS-Engine 与 Autellix 共同概括为按老程序或程序累计已耗服务进行降级，超出了 MARS-Engine 实际可观测的信息。

尤其不能将 MARS-Engine 的全部退化归因于其识别并降级了较老的程序，因为该路径没有程序身份字段。

---

## P1-22　工作负载“真实编辑与测试循环”的描述超过实际沙盒能力

**位置**　两稿 L31、L164。对照 `W/suite_agents.py:24–25,46–106`、`W/sandbox.py:3–10,94–126`。

英文稿 L31：

> Coding loops (swe_loop) run dozens of edit-and-test turns ...

中文稿：

> 编码循环（swe_loop）执行数十轮编辑与测试交互。

实际动作集合为

```python
('grep', 'read', 'ls', 'test')
```

`W/sandbox.py:106–109` 中的测试实际执行

```python
res = await self._run(
    [sys.executable, '-m', 'py_compile', *files]
)
```

`W/suite_agents.py:88–106` 让模型最终生成 patch 文本，但没有将 patch 应用到仓库，最后的 `test` 也没有对已修改代码执行单元测试。

因此，沙盒确实访问真实的冻结源码，并执行真实的读文件、搜索和编译工作，但没有构成真实的反复修改代码、运行测试、再修改代码的闭环。

此外，`W/sandbox.py:3–7` 将默认来源描述为 Python 3.10 标准库快照。当前稿件不应让读者据此推断使用了真实缺陷修复任务、已应用补丁及针对补丁的功能测试。

---

## P1-23　Program JCT 起点的文字定义没有覆盖先执行外部工具的程序

**位置**　两稿 L5、L11、L164、L270。对照 `W/dag_record.py:32–43,65–69`、`W/run_workload.py:53–59`、`W/agents.py:255–266`、`A/full_report.py:66–73`。

论文定义从程序提交首个请求开始计时。

实际 `ProgramRecord` 在程序启动时记录 `time.monotonic()`，最终写入

```python
'arrival_s': 0.0,
'end_s': max(n.get('end_s') ... for n in self.nodes)
```

`full_report.py` 计算

```python
jct = end_s - arrival_s
```

对于先执行搜索和抓取的 `ingest` 程序，第一条 LLM 请求可能远晚于程序启动。

实机反例 `R/round12/v8h_llama8b_mixed_s22/v8.jsonl:186`：

| 事件 | 时间 |
|---|---:|
| 程序到达 | 0.000 s |
| 搜索结束 | 195.463 s |
| 抓取结束 | 198.704 s |
| 第一个 LLM 请求开始 | 198.704 s |
| 程序结束 | 359.872 s |

报表实际 JCT 为 359.872 秒。

如果按首个 LLM 请求开始计时，则为

\[
359.872-198.704=161.168\text{ s}.
\]

例如该会期 Horizon 的全样本降幅按当前代码为 −25.0%，若统一改成首个 LLM 请求起点，重算约为 −26.0%。

若论文中的“首个请求”包括外部工具请求，则应明确说明这一点，并将 JCT 定义固定为程序到达至终止的完整墙钟时间。

---

## P1-24　部分机制因果解释缺少能够识别该机制的实测量

以下事项均有相关性能测量，但由现有测量不能直接推出当前文字中的具体机制。

| 论文位置与原文 | 实际证据 | 审计结论 |
|---|---|---|
| L41“每一次混合步都将短解码器阻塞超过 1 秒” | `R/round10/v8h_llama8b_suite_mixed_s61/fcfs.jsonl:38` 的 L24 确实有 40 token、12.18 s；同文件 L66 的 DR 请求存在大文档到达 | 调用级记录能证实长延迟和时间重叠。`W/clients.py:88–91` 没有记录逐 token 批组成和每步 GPU 阻塞，无法找到所述逐步实测 |
| L41“暂扣约 1 秒，短轮次即可立刻完工” | 同上，且没有对应同一 GPU 排程状态的反事实重放 | 属于模型反事实推断，不能作为已观察到的实机事实 |
| L45 PrioHold“导致持续编码循环发生饥饿” | `T/sessions.md:71` 显示 swe_loop 均值 +28.0%，PrioHold 完工 26/30，FCFS 25/30 | 延迟退化成立，未由该表证明持续饥饿 |
| L199“借助兄弟去重与禁止自锁使 P99 改善” | P0-3 已证明 ReqGate 的计票不决定门控，表 8 没有仅关闭去重或仅关闭同程序排除的对照 | 机制独立因果贡献未被识别 |
| L205“多个中等程序密集到达且 \(W_P^{\rm pf}\) 高度接近” | `T/sessions.json:6839–6840,6878–6879` 显示两臂 api 改善 −76.5% / −76.8%，DR 为 −63.6% / −48.4%；另有 P0-4 的 DAG 变化 | 种子 3 落败成立，具体由相近排序键和短调用等待造成的解释没有相应逐步排序日志支撑 |
| L226“集中放行导致重载等待重叠” | `T/telemetry.md:32–33` 显示累计异步阻塞 758→1734 s。`A/v8_telemetry.py:44–50` 只读取累计量 | 阻塞增加成立，不能仅由累计计数器识别其发生机制及波次重叠 |
| L242“达到 50 GiB 后……各策略下热编码前缀均能保持驻留” | `T/telemetry.md:65–71` 不同策略在 Dense 分层场景下计算量及缓存命中差异很大；`E/README.md:1307–1310` 给出的是特定检查会期 | 仅能对实际检查过的策略和会期作驻留结论，无法推广至全部策略 |

---

# 四、P2 级细节表述瑕疵与待同步项清单

## 4.1 公式与算法伪代码细节

| 编号 | 位置 | 确认问题与对应证据 |
|---|---|---|
| P2-1 | 两稿 L89–90 | \(s\in\{0,1\}\) 是二元标志，没有进行 \(\log_2\) 离散化。`H/v8_core.py:242–247` 只对新增输入和历史输出做对数分桶 |
| P2-2 | 两稿 L90 | 代码使用 \(\lfloor\log_2\max(1,N_{\rm new})\rfloor\)，论文省略零值保护。若 \(N_{\rm new}=0\)，文本公式无定义 |
| P2-3 | 两稿 L91 | “每个请求同时写入全部四个桶”与首轮从 \(k_2\) 接入冲突。`H/v8_core.py:185–192,244–248` 使首轮仅写入三个桶 |
| P2-4 | 两稿 L91、L153 | `L_prev(P)` 实际是该请求首次进入估计器时可见的最近完成输出，可能来自并行兄弟。`H/prio_gate.py:425–435,650–653` 不保证来自逻辑 DAG 父节点 |
| P2-5 | 两稿 L93 | \(t_L=\max(\max_i y_i,\max_j a_j)\) 未规定只有完成样本或只有删失样本时空集合的最大值。代码 `H/v8_core.py:99–119` 使用零起点并设置最小尾部尺度 1 |
| P2-6 | 两稿 L95 | \(\alpha=2\) 是有限方差条件的临界点，其自身方差发散。当前“有限方差边界”基本成立，但不得进一步解释为已经取得有限方差 |
| P2-7 | 两稿 L99 | 进入 Pareto 尾后，单桶残差线性增长成立。是否立即放行仍依赖 `U`、其他解码器及优先级。`H/prio_gate.py:126–137` 没有仅因越过 \(t_L\) 而强制解除暂扣 |
| P2-8 | 两稿 L151 | `super(AsyncScheduler).schedule()` 不是实际 Python 调用。`H/prio_gate.py:375–376` 使用 `super().schedule(throttle_prefills)`，类定义为 `PrioGateMixin, AsyncScheduler` |
| P2-9 | 两稿 L108、L135 | 等键排序依据当前等待列表中首次出现的位置。`H/prio_gate.py:61–71,384–385,455–460` 没有按原始 `arrival_time` 重建全局先来先服务顺序 |
| P2-10 | 两稿 L130、L156 | UnifiedQueue 搬移范围包含其他可移动的非结构化状态，且排除 streaming 状态。见 `H/prio_gate.py:673–706` |

## 4.2 配置、模型与指标细节

### P2-11　4,096 是统一初始输出上限，部分请求实际发生缩减

**位置**　两稿 L162。

`W/clients.py:69–74,101–117` 在上下文超限时会降低输出上限后重试。

原始记录：

- `R/round11/v8h_drlock_s44/v8.jsonl:145`，节点 L80，`sent_max_tokens=1024`，`clamped=2`。
- `R/round11/v8h_swe_loop_s61/v8.jsonl:29`，节点 L450，`sent_max_tokens=256`，`clamped=4`。

因此，可保留“统一设置 4,096 token 输出上限”，但不能解释为所有成功请求实际都带着完全相同的 4,096 token 生成预算。

### P2-12　表 2 的硬件常数来源并非完全由当前空闲探针脚本直接生成

**位置**　两稿 L76–83。

`E/cluster/ab_gate_v8.sh:47–55` 直接设置两款模型的 `AIOLOS_STEP_PER_KVTOK_S`，其余常数从标定环境文件载入。

`E/cluster/calibrate.py:9–17` 没有拟合 \(t_{\rm kv}\)。

进一步使用归档 Qwen 探针和当前 `calibrate.py` 的计算规则重算：

| 常数 | 当前归档探针重算 | 论文表 2 |
|---|---:|---:|
| \(s_{\rm tok}\) | \(7.3113\times10^{-5}\) | \(8.33\times10^{-5}\) |
| \(t_{\rm base}\) | 7.483 ms | 7.90 ms |
| \(t_{\rm seq}\) | 0.9825 ms | 0.93 ms |

`E/README.md:68–70,641–642` 已记录历史 Qwen 运行配置与重新拟合值的差异。

论文表 2 使用的历史配置有文档依据，不能据此判定其运行数值错误。需要区分历史使用的标定常数、当前脚本重新拟合值以及独立按带宽估计的 KV 项。

### P2-13　Cadence 的源码默认值 8 不构成论文 16 的配置错误

**位置**　两稿 L45、L166。

`H/baselines.py:49–52` 的确写有默认值 8，但 `E/cluster/ab_gate_v8.sh:83,160` 会由实验臂 `cadence_n16` 覆盖为 16。

问题局限于“每 16 步才放行一次”的绝对化描述。`H/baselines.py:7–13,74–79` 仅在非空执行步上推进计数器，并继承引擎本身的容量逃逸机制。

### P2-14　PrioHold 的 16 单位为 token，且存在条件例外

**位置**　中文稿 L45，英文稿 L45。

中文稿同时使用“前 16 token”和“前 16 词”。源码 `H/baselines.py:234–254` 检查 `num_output_tokens` 和异步占位符。

此外，满足容量条件的等待队首也可充当 holder，运行中仅余一个 token 的请求有特殊处理。论文“无条件拦截低优预填充”未覆盖这些例外。

### P2-15　表 6 的 0 TB 和 −43% 来自精度截断

**位置**　两稿 L235、L238。

MoE Pipeline 真实重载量见：

- `R/round12/v8h_pipeline_r012_s61/metrics-fcfs-after.prom:114`，4,418,174,976 bytes。
- 同目录 `metrics-v8-after.prom:114`，3,968,335,872 bytes。

表中 `0 / 0 TB` 是保留两位小数后的结果，实际均非零。写作 `<0.01 TB` 更能保持事实准确性。

MoE Multi-Wave 的真实重载量见 `R/round13/v8h_dr_multiwave_s61/` 两份 `metrics-*-after.prom:114`，从 921,401,032,704 bytes 降至 517,330,698,240 bytes。

按原始值计算：

\[
-43.854\%.
\]

按整数四舍五入应为 −44%。表中的 −43% 来自用已舍入的 0.92 TB 和 0.52 TB 再计算百分比。

### P2-16　表 4 的“全基线对比”少了一个正文定义的基线

**位置**　两稿 L166、L170、L185–195。

L166 规定七个基线加 Horizon，总计八臂。

表 4 标注七臂，实际也只有七臂，其中缺少 Horizon-Order。七臂计数本身正确，L170 的 `compare all policies` 或“全基线对比”范围不准确。

### P2-17　P99 在当前小样本定义下实际等于最大观测 JCT

**位置**　两稿 L172–199。对照 `A/full_report.py:52–54`。

实现使用

```python
xs[min(len(xs) - 1, int(p * len(xs)))]
```

当 \(n=77\) 时，

\[
\lfloor0.99\times77\rfloor=76,
\]

当 \(n=100\) 时，

\[
\lfloor0.99\times100\rfloor=99.
\]

因此，表 3 和表 4 的 P99 都等于该公共样本集合的最大值。

此经验分位数定义本身可以使用，但单一会期的最大观测值不足以支持 L199 所称 P99 “稳定”改善。

---

## 4.3 双盲信息核查

| 核查对象 | 核查结果 | 级别 |
|---|---|---|
| 中英文 Markdown 全文 | 未发现真实作者姓名、机构、邮箱、个人主页、绝对本机路径、实验室机器名或实验日期 | 通过 |
| 中英文 Markdown 图片路径 | 均为 `figures/` 和 `figures_zh/` 相对路径 | 通过 |
| 全部 10 张实际 PNG 图片 | 未发现可见作者、机构、机器名称和目录信息 | 通过 |
| PNG 元数据 | 包含 Matplotlib 3.9.2 软件标识和分辨率信息，未发现作者身份字段 | 通过 |
| 英文 PDF 署名和文档作者 | `Anonymous Author(s)`，`Author` 为空 | 通过 |
| 中文 PDF 署名和文档作者 | 匿名作者，`Author` 为空 | 通过 |
| 两份 PDF 中的外部链接、附件和批注 | 未发现泄漏身份的链接、附件或批注 | 通过 |
| PDF 编译日期和时区 | 存在，见下文 | P2 |

### P2-18　PDF 保留了精确编译日期和时区

**英文文件** `submissions/iwqos2027/horizon-paper-en.pdf`，PDF 对象 `165 0 R`：

```text
/Creator (TeX)
/Producer (pdfTeX-1.40.26)
/CreationDate (D:20261217223107-08'00')
/ModDate (D:20261217223107-08'00')
```

**中文文件** `submissions/iwqos2027/horizon-paper-zh.pdf`，PDF 对象 `2 0 R`：

```text
/Creator ( XeTeX output 2026.12.17:2231)
/Producer (xdvipdfmx (20240407))
/CreationDate (D:20261217223117-08'00')
```

两份 PDF 都暴露了 2026 年 12 月 17 日的编译时间及 UTC−08:00 时区偏移。

这是用户特别要求检查的日期信息残留。单独凭该时间戳不能识别作者，因此未判为 P0 身份泄漏。

---

## 4.4 中英文待同步项及未完成证据归档

以下事项均不计入已确认的 P0 数学或实验错误。

| 项目 | 文件与位置 | 核查结论 |
|---|---|---|
| 摘要的实验细节 | 两稿 L7 | 英文仍含 80+、具体模型、基线名称、20 GiB / 79.5% 等内容，中文已压缩。属于已知英译待同步 |
| 引言点估计超预测比例 | 两稿 L17 | 英文有 `up to 44%`，中文已删。`E/README.md:656` 确有历史 17%–44% 记录，不能判为凭空编造 |
| 引言相关工作范围 | 两稿 L15、L19、L23 | 存在中文先行调整，与用户提供的修改背景一致 |
| §2–§6 数值及公式 | 两稿 L27–291 | 未发现百分比正负号、Pareto 指数、Bootstrap 置信区间端点等实质翻译错误 |
| §4.2 唯一性和显著性 | 两稿 L197 | 中文增加“显著”，英文仅称改善。属于真实语义差异，已列 P1-9 |
| 当前中文 PDF | `horizon-paper-zh.pdf` 第 1 页与中文 Markdown L5–7 | PDF 仍是旧版摘要，属于生成物待同步 |
| v9 实验 | 当前两稿全部实验章节 | 按用户要求不以 v9 新结果否定现有 v8 结论 |
| 80+ 组配对实验 | 英文 L7、L25，两稿 L295 | 现有归档为 79 个会期、226 组相对 FCFS 对照。后续写作底稿另有新增会期记录，不能仅凭旧归档数量判定 80+ 错误，但需统一“会期”和“配对对照组”的统计单位 |
| 表 4 七臂、表 7 UnifiedQueue、Dense 多波 DAG 后续种子 | 两稿 L185–195、L218、L252–257 | `writing/horizon-paper-draft-zh.md:244–256,273,303–305` 有对应后续实机汇总，本地 79 会期归档未完整包含原始记录。本次无法独立验证全部底层数字，未将归档缺失当成数据造假或数值错误 |

---

# 五、公式与代码逐项核对矩阵

## 5.1 右删失 KM、Pareto 尾与条件剩余期望

| 核查对象 | 稿件位置 | 对照实现 | 核查结论 |
|---|---|---|---|
| 生存函数 \(S(t)=\Pr(Y>t)\) | L93 | `v8_core.py:61–63,133–140` | 一致，右连续分段常数 |
| 完成事件并列计数 \(d_k\) | L93–94 | `v8_core.py:101–106` | 正确，重复事件合并处理 |
| 完成样本风险集 \(y_i\ge t_k\) | L94 | `v8_core.py:107` | 正确 |
| 右删失样本风险集 \(a_j\ge t_k\) | L94 | `v8_core.py:107` | 正确，使用 `bisect_left` |
| \(+\infty\) 伪观测 | L93–94 | `v8_core.py:107–108` | 正确，分母加入 1 |
| 初始值 \(S(0)=1\) | L94 | `v8_core.py:99,109–113`、`prio_gate.py:647–649` | 实机正长度观测下正确 |
| 最大删失年龄大于全部完成长度 | L93 | `v8_core.py:114–116` | 正确，添加保持 \(S\) 不变的终点 |
| KM 生存曲线单调性 | L94 | `v8_core.py:107–108` | 正确，非增且严格为正 |
| Pareto 尾部连续拼接 | L95 | `v8_core.py:137–140` | 正确 |
| 有限均值条件 | L95 | `v8_core.py:53–55,119` | 正确，\(\alpha>1\) |
| 有限方差条件 | L95 | 数学积分条件 | 正确，要求 \(\alpha>2\)，取 2 时方差发散 |
| Pareto 后缀积分初值 | L97 | `v8_core.py:118–125` | 正长度时正确 |
| KM 区间剩余积分 | L98 | `v8_core.py:148–151` | 正确 |
| Pareto 区间剩余积分 | L98 | `v8_core.py:142–147` | 正确 |
| \(m(a)=a\) 的尾部化简 | L95–98 | `v8_core.py:137–161` | 正确 |
| \(m(a)\) 的全局单调性 | L97–99 | `v8_core.py:133–161` | 不具有全局单调性，稿件仅声称尾部线性增长时成立 |
| 查询时的风险阈值 | L91 | `v8_core.py:129–131,211–223` | P1，严格大于、全局兜底未完整披露 |
| 冷启动及最小残差 | L91–99 | `v8_core.py:225–231` | P1，缺 64 token 默认公式及下限 |
| 首样本未拟合 | L136–153 | `v8_core.py:153–161,211–231` | P1，存在 NaN |
| 真实最大输出预算 | L162 | `clients.py:41–49,69–74` | P1，模型无界尾与实际有界输出需区分 |
| \(O(1)\) 查询 | L97、图 2 | `v8_core.py:129–151` | P1，当前使用二分查找 |

### KM 与 Pareto 核心推导独立验算

对 \(t_L>0\)，令

\[
S_L=S(t_L).
\]

对于一般 \(\alpha>1\)：

\[
S(t)=S_L\left(\frac{t_L}{t}\right)^\alpha,
\qquad t\ge t_L.
\]

则

\[
\begin{aligned}
I_L
&=\int_{t_L}^{\infty}
S_Lt_L^\alpha u^{-\alpha}\,du\\
&=\frac{S_Lt_L}{\alpha-1}.
\end{aligned}
\]

对于 \(a\ge t_L\)：

\[
\begin{aligned}
m(a)
&=
\frac{\int_a^\infty S_Lt_L^\alpha u^{-\alpha}\,du}
{S_L(t_L/a)^\alpha}\\
&=
\frac{S_Lt_L^\alpha a^{1-\alpha}/(\alpha-1)}
{S_Lt_L^\alpha a^{-\alpha}}\\
&=\frac{a}{\alpha-1}.
\end{aligned}
\]

令 \(\alpha=2\)，得到

\[
\boxed{I_L=S_Lt_L,\qquad m(a)=a.}
\]

在 KM 分段常数部分，

\[
I_j=I_{j+1}+S(t_j)(t_{j+1}-t_j).
\]

对 \(t_j\le a<t_{j+1}\)，

\[
\boxed{
m(a)=
\frac{I_{j+1}+S(t_j)(t_{j+1}-a)}{S(t_j)}
}.
\]

两个公式均与实际实现对应。

伪观测使每个完成事件的风险集合满足

\[
n_k\ge d_k+1.
\]

从而

\[
0<1-\frac{d_k}{n_k}<1
\]

对正完成数事件成立，保证正长度拟合中不会出现生存概率被最后一个完成事件直接降为零。

### 数值边界测试

采用完成样本 \(\{2,2,4\}\)、右删失样本 \(\{2,5\}\)，通过实际 `Residual` 纯函数核算：

| \(t_j\) | \(S(t_j)\) | \(I_j\) |
|---:|---:|---:|
| 0 | 1 | 6 |
| 2 | \(2/3\) | 4 |
| 4 | \(4/9\) | \(8/3\) |
| 5 | \(4/9\) | \(20/9\) |

所得条件残差：

| 年龄 \(a\) | \(m(a)\) |
|---:|---:|
| 0 | 6 |
| 1 | 5 |
| 2 | 6 |
| 3 | 5 |
| 4 | 6 |
| 5 | 5 |
| 6 | 6 |

该例同时证明：

- \(S(t)\) 保持非增。
- \(m(a)\) 在事件之间以斜率 −1 下降。
- 在完成事件处，条件残差可能向上跳跃。
- 进入 \(\alpha=2\) 的 Pareto 尾后，以斜率 +1 增长。
- 不应把生存曲线的单调性误套到完整的 \(m(a)\) 曲线上。

**KM、后缀积分和 Pareto 尾部核心数学验算通过。**

---

## 5.2 程序阶段、物理步长与门控算法

| 核查对象 | 稿件位置 | 对照代码 | 结论 |
|---|---|---|---|
| 程序标识及缺失回退 | L63、L69 | `v8_core.py:262–263` | 一致 |
| 三个客户端字段 | L63–71 | `run_workload.py:197–208` | 主路径字段数量一致，实际为自定义 `vllm_xargs` |
| 新增输入量 | L63、L70 | `run_workload.py:154–166` | **P0**，词数换算与真实 token 上界冲突 |
| 缓存预填充估计 | L63 | `prio_gate.py:161–167,437–443` | `min/max` 结构正确，运行请求不另查本地缓存 |
| 四级桶链 | L89–91 | `v8_core.py:185–192,240–248` | 主结构一致，首轮和零值细节遗漏 |
| 4096 样本窗口 | L91 | `v8_core.py:53–58` | 一致 |
| \(n_{\min}=5\) | L91 | `prio_gate.py:218` | 一致 |
| 刷新周期 1 s | L93 | `prio_gate.py:221,461–464` | 周期一致，执行位置描述不一致 |
| \(\alpha=2\) | L95 | `prio_gate.py:220` | 一致 |
| \(b=|\mathcal D|\) | L103–104 | `prio_gate.py:450,468` | 一致 |
| \(C_{\rm run}=\sum_R L_{\rm comp}\) | L103–104 | `prio_gate.py:467` | 一致 |
| \(t_d=t_{\rm base}+t_{\rm seq}\max(1,b)+t_{\rm kv}C_{\rm run}\) | L104 | `prio_gate.py:273–274,467–468` | 一致 |
| 预填充工作量求和 | L107 | `v8_core.py:266–273,282–285` | 一致 |
| 最大条件残差 | L107 | `v8_core.py:282–287` | 实现一致，概率解释需要限定 |
| 等块裂项抵消 | L110 | `prio_gate.py:103–117` | 理想等块条件下成立 |
| 非满尾块裂项抵消 | L110 | 变长分块求和公式 | P1，节省量应为 \(\delta_n\) |
| \(U(h)\) 去重计数 | L117、L143–147 | `prio_gate.py:126–137` | 实现一致 |
| \(U(h)\) 程序完工含义 | L74、L118 | `v8_core.py:282–287` | **P0**，存在量词不能证明 AND-join 完工 |
| \(W_Q<W_P\) | L116 | `prio_gate.py:127,510–512` | 一致 |
| 禁止同程序自阻塞 | L116、L121 | `prio_gate.py:128` | 一致 |
| 严格净收益不等式 | L119 | `prio_gate.py:135` | 符号和量纲一致，净收益解释存在 P0-1 |
| Conservative 截断 | L261 | `prio_gate.py:132–133` | 一致 |
| Budget 按程序去重 | L123–124 | `prio_gate.py:312–318,359–360` | 一致 |
| Budget 时间增量 | L123–125 | `prio_gate.py:313` | P1，存在未披露的 1 秒上限 |
| 主等待队列程序分组 | L134–135 | `prio_gate.py:454–460` | 一致 |
| UnifiedQueue | L130、L156 | `prio_gate.py:673–707` | 部分一致，实际状态范围更宽 |
| 暂时隐藏与槽位扣减 | L149–152 | `prio_gate.py:361–385` | 一致 |
| `finally` 恢复顺序 | L152 | `prio_gate.py:377–385` | 一致 |
| 异步调度器继承 | L156 | `prio_gate.py:728–738` | 一致 |
| 完成回调 | L153 | `prio_gate.py:644–654,712–725` | 主逻辑一致，额外过滤未披露 |
| 每候选、整步复杂度 | L121、L156 | `prio_gate.py:120–137,445–489` | P1，遗漏排序与周期重拟合 |

### 量纲检查

| 变量 | 量纲 |
|---|---|
| \(L_p,N_{\rm new},a,Y,m(a)\) | token |
| \(S(t)\) | 无量纲 |
| \(I_j\) | token |
| \(s_{\rm tok}\) | 秒 / token |
| \(t_{\rm base}\) | 秒 |
| \(t_{\rm seq}\) | 秒 / 并发请求 |
| \(t_{\rm kv}\) | 秒 / 上下文 token |
| \(t_d,\Delta,T_p,T_d,W_P,\tau_{\rm paid}\) | 秒 |
| \(U(h)\) | 程序计数 |

因此，

\[
U(h)T_p(v)>h+\tau_{\rm paid}(P)
\]

在计数视为无量纲的通常约定下，两侧量纲相容。

**未发现 Horizon 判据中加减号颠倒、时间和 token 直接相加或秒与毫秒混算的硬错误。** 判据的主要错误在受益程序的数学语义和交换成本的适用条件。

---

## 5.3 基线、工作负载及实验数据核对

| 核查对象 | 实际代码或数据 | 结论 |
|---|---|---|
| FCFS | `ab_gate_v8.sh:116` | 默认引擎路径成立 |
| Horizon-Order | `ab_gate_v8.sh:98` | `ORDER=1, V8=1, GOFF=1`，成立 |
| Horizon | `ab_gate_v8.sh:78,97` | 默认 `horizon`，成立 |
| Horizon-Conservative | `ab_gate_v8.sh:99`、历史臂映射 `build_v8_tables.py:113–120` | `sprint2` 对应正确 |
| Horizon-Budget | `ab_gate_v8.sh:112` | 默认 Horizon 叠加暂扣预算，成立 |
| UnifiedQueue | `ab_gate_v8.sh:107–111` | 可选变体，成立 |
| ReqGate | `ab_gate_v8.sh:77,94`、`prio_gate.py:131–137` | **P0**，基线归因冲突 |
| Cadence | `baselines.py:69–79`、`ab_gate_v8.sh:83` | 实验间隔 16 成立，存在容量例外 |
| PrioHold | `baselines.py:216–276`、`ab_gate_v8.sh:92` | 16 token 参数成立，存在附加条件 |
| MARS-Engine | `mars.py:29–82,115–175` | 四级反馈及独立分块机制成立，无程序级已耗服务状态 |
| Autellix | `baselines.py:96–212`、`ab_gate_v8.sh:87` | 主动槽位置换关闭，引擎 KV 抢占仍存在 |
| 8192、64、0.88 | `ab_gate_v8.sh:59–61` | 一致 |
| MoE TP2 / Dense TP1 | `ab_gate_v8.sh:43–51` | 一致 |
| BF16、40960 / 131072 | `ab_gate_v8.sh:47–61` | 一致 |
| 开放泊松到达 | `run_workload.py:327–340` | 开放路径使用 `expovariate(rate)`，成立 |
| Multi-Tenant Mix 四个组成类 | `run_workload.py:322–324,378` | 一致 |
| Fork-Join DR 与 tool_caller 混跑 | `run_workload.py:320–321` | 一致 |
| DR 固定八路 | `run_workload.py:287–293` 及归档 DR 原始记录 | 已检查的 11 个 DR 主配置中，成功 Horizon 程序共 271 次对应扇出均为 8 路 |
| 多波 DAG | `agents.py:122–158` | 真实实现存在，Wave 0 与后续 Wave 的宽度来源不同 |
| Coding Loop | `suite_agents.py:46–106` | 真实源码访问成立，编辑与功能测试语义过强 |
| Pipeline | `suite_agents.py:190–261` | 多阶段并行流水线成立 |
| Tree Search | `agents.py:162–231` | 随机宽度、验证和 OR-join 取消行为成立 |
| API Agent | `suite_agents.py:323–346` | 10–30 轮、状态化 API 沙盒成立 |
| 完全锁定轨迹 | 原始 `fcfs.jsonl` 与 `v8.jsonl` | **P0**，实际存在 DAG 差异 |
| 表 3 Horizon −57.0% | 八臂归档的可恢复 77 个公共程序 | 复现通过 |
| 表 3 四个主要策略 CI | `full_report.py:65–97` 的同一统计规则 | 使用 300 次 Bootstrap、种子 0 及对应臂顺序，可复现表内已获得原始数据的四组 CI |
| 表 4 −30.1% | 后续七臂底稿有记录 | 本地完整七臂原始会期缺失，暂不作数值错误裁定 |
| 40/44 | `T/matrix.json` | 重算通过，表 5 和图 3 的覆盖范围存在 P1 |
| 表 6 遥测 | `T/telemetry.md` 及原始 Prometheus | 主要数字一致，存在计数器语义及精度问题 |
| 表 7 UnifiedQueue | 后续 `v8e` 底稿 | 当前证据不能完整复算全部会期，存在对照披露问题 |
| 表 8 消融 | `T/sessions.json` | **P0**，过滤口径混用 |
| 图 5c Budget | 五组同会期 v8 实验 | 四组 P99 改善，一组恶化 |

### 表 3 核心结果的独立复算说明

本次在 `R/round21/v8d_llama8b_suite_mixed_s61_allbase/` 的现有五个实验臂上，从 80 个成功程序中枚举与论文 FCFS 均值、swe 子类均值同时一致的三程序排除集合，得到唯一匹配的 77 程序集合。

该集合对应 43 个 api、18 个 DR、5 个 pipeline 和 11 个 swe 程序。

按照 `A/full_report.py` 的 JCT 计算方式，得到：

| 策略 | 重构公共样本均值 | 相对 FCFS | 稿件结果 |
|---|---:|---:|---:|
| FCFS | 1351.4369 s | — | 1351.4 s |
| Horizon | 581.2010 s | −57.0% | −57.0% |
| Horizon-Order | 812.6920 s | −39.9% | −39.9% |
| ReqGate | 907.9833 s | −32.8% | −32.8% |
| PrioHold | 1187.4840 s | −12.1% | −12.1% |

四个非 FCFS 策略的 P50、P95、P99 和四个租户类别的相对变化也全部匹配当前表 3。

进一步采用 300 次配对 Bootstrap、种子 0 并按完整八臂排序对应的随机采样顺序重构，四组 CI 分别得到：

| 策略 | 独立核算 CI | 论文 CI |
|---|---|---|
| Horizon | [−65.9, −49.0] | [−65.9, −49.0] |
| Horizon-Order | [−46.6, −33.5] | [−46.6, −33.5] |
| ReqGate | [−42.1, −21.6] | [−42.1, −21.6] |
| PrioHold | [−22.3, +0.9] | [−22.3, +0.9] |

这里使用的是根据已公开表内信息重构的公共程序集合。当前本地会期归档缺少后来补齐的全部八臂原始文件，无法独立确认 MARS 失败程序身份及其余三臂的全部统计量。该限制不影响上述五臂数值的一致性验证。

---

**最终审计裁定**

当前两份盲稿存在需要在投稿前解决的 P0 级事实和数学硬伤。优先级最高的是 \(U(h)\) 的程序完工语义、客户端 `new_tokens` 的真实定义、ReqGate 的真实门控规则、轨迹锁定声明、表 8 统计口径和图 1a 的实测性质。

与此同时，**KM 右删失递推、伪观测、Pareto(2) 后缀积分、默认物理步长公式、阶段指标的代码对应关系以及旗舰 −57.0% 主结果均通过了相应核查**。这些内容无需因其他问题被整体否定。

v9 新实验尚未回填和英文摘要、引言尚未同步均已单独处理，未作为上述硬错误的判定依据。