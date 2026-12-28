# V9 全矩阵实验失败根因取证报告

**调查结论：你的直觉是正确的。对于当前这种以比较调度器性能为目的、具有有限程序数量和有限执行步骤的基准实验，正常情况下，程序执行完成率应该争取达到 100%。**

而且，这次调查发现，当前看板上绝大多数失败，确实来源于可以修复的实验框架问题。与此同时，Dense-8B 上还有一批具有明显调度饥饿特征的超时，值得作为独立的系统研究问题保留下来。

本次调查严格采用只读方式，没有修改、创建或删除任何文件，没有读取受保护文件，也没有使用正在修复中的实验源码。所有代码行号均来自你指定的原始备份 `backup_v9_before_fix`。

---

# 一、直接回答：成功率是不是本来就应该 100%？

## 1.1 先看全量取证结果

我逐行解析了以下数据。

| 取证对象 | 实际核查数量 |
|---|---:|
| `outputs\v9_results` 已收割实验目录 | 9 个 |
| 已展开 JSONL 文件 | 89 个 |
| 客户端日志 | 63 个 |
| 引擎日志 | 63 个 |
| Prometheus 前后快照 | 178 个 |
| 历史压缩包 | 14 个 |
| 本地程序执行记录 | 6,906 条 |
| 本地 DAG 节点 | 663,575 个 |
| 本地引擎日志行 | 429,715 行 |
| A800 70B 导出的失败记录 | 13 条 |
| A800 70B 导出的引擎日志 | 47 行 |

历史压缩包还进行了内存中的内容比对，避免把重复收割的数据重复计数。发现一个额外的独立残缺运行，后文单列。

### 全部主要失败记录的最终分类

| 硬件及模型 | HTTP 400 上下文问题 | TimeoutError | ServerDisconnectedError | 失败合计 |
|---|---:|---:|---:|---:|
| 8×A800 Llama-3.3-70B | 12 | 0 | 1 | **13** |
| 2×A6000 Qwen3-30B-A3B | 495 | 0 | 0 | **495** |
| 1×A6000 Llama-3.1-8B | 2 | 56 | 1 | **59** |
| **合计** | **509** | **56** | **2** | **567** |
| 占全部失败比例 | **89.77%** | **9.88%** | **0.35%** | **100%** |

这里的单位是一次程序执行在某个调度臂上的失败。相同 `program_id` 在不同臂失败会分别计数。

**567 条主要失败记录全部找到了对应异常类型，没有剩余的未知异常类别。**

另一个相当重要的发现是，509 次 HTTP 400 失败全部具有同一个特征。

- 最终失败的是 LLM 请求。
- 最终请求的 `clamped = 6`。
- 最终发送的 `sent_max_tokens = 64`。
- 最终仍然收到 HTTP 400。
- 失败全部集中在 `swe_loop` 和 `swebench_verified`。

这已经足以把当前影响最大的系统性故障定位到 SWE 工作负载的上下文管理和客户端请求预算处理。

### 真实异常原文

全部主要失败只有以下三种异常记录。

```text
ClientResponseError
400, message='Bad Request', url='http://127.0.0.1:8000/v1/chat/completions'
```

```text
TimeoutError
message = ""
```

```text
ServerDisconnectedError
Server disconnected
```

在这批已收割的程序失败记录中，没有发现第四种异常，没有发现直接以 CUDA OOM、JSON 解析异常、HTTP 500、EngineDeadError 为程序失败原因的案例。

后文会说明为什么仍然需要防范这些风险。

---

## 1.2 应该怎样看待这三类失败？

| 失败性质 | 本次数量 | 是否应该归零 | 对调度器论文的意义 |
|---|---:|---|---|
| 上下文管理、输出预算、压缩策略缺陷 | 509 | **必须归零** | 严重污染比较结果 |
| HTTP 连接中断 | 2 | **应尽可能归零** | 基础设施可靠性问题 |
| 3600 秒请求超时 | 56 | **应查明并单独评价** | 可能揭示调度器饥饿和公平性缺陷 |
| 已证实的全引擎死锁 | 0 | 必须归零 | 尚无本批证据证明发生 |
| 已证实的 CUDA OOM | 0 | 必须归零 | 本批未发现 |

假设只消除上下文故障，其他执行轨迹完全保持不变，那么当前 567 次失败中就能消除 509 次。

但这是基于现有失败分类的静态推算。实际修复后，原来提前退出的程序会继续执行，增加后续 GPU 负载，可能暴露新的超时。因此不能直接把修复后的成功率预测成某一个确定数字。

**我的建议是把 100% 程序执行完成率设为实验框架验收目标，同时保留真实的调度超时、饥饿和服务质量指标。**

---

## 1.3 还有一个必须先说清楚的概念

当前看板中的 `success rate` 是程序执行完成率。

它与模型答题正确率、补丁正确率、SWE-bench 官方任务解决率有很大区别。

原始代码 `workloads/dag_record.py:32–39` 将程序初始状态设为：

```python
status: str = 'ok'
```

`workloads/run_workload.py:86–88` 只有捕获到异常才会将程序标记为失败：

```python
except Exception as exc:
    rec.status = 'failed'
    rec.event('error', detail={
        'type': type(exc).__name__,
        'message': str(exc)[:300]
    })
```

我还发现了实际存在的反例。

**MoE 的四组 All-6 数据中，共有 35 条 `tree_search` 程序记录，三轮候选验证全部失败，最终状态依然是 `ok`。**

它们对应同一个程序：

```text
tree_search-18-5aba65a055429939ce03dcd2
```

分布为主组 12 次、nooff 9 次、r008 7 次、r014 7 次。

根源在 `workloads/agents.py:223–231`。用尽所有搜索深度后，代码直接执行：

```python
rec.status = 'ok'
return None
```

因此，当前实验追求 100% 的正确含义是所有计划运行的程序都能按照工作负载协议正常结束。任务语义是否成功，需要另外设计评价指标。

---

# 二、三大硬件和模型层级全量失败解剖

## 2.1 三个层级的实际配置

先纠正一个容易引起误判的认识。模型参数量、GPU 数量、单请求上下文长度是三个独立概念。

| 配置 | A800 70B | A6000 MoE-30B | A6000 Dense-8B |
|---|---:|---:|---:|
| GPU 数量 | 8 | 2 | 1 |
| Tensor Parallel | 8 | 2 | 1 |
| 实际 `max_model_len` | **65,536** | **40,960** | **131,072** |
| GPU KV Cache 总容量 | 450,080 tokens | 264,368 tokens | 209,488 tokens |
| 满上下文理论并发 | 6.87× | 6.45× | 1.60× |
| 主实验 CPU KV Offload | 200 GB | 100 GB | 50 GB |
| GPU Memory Utilization | 0.88 | 0.88 | 0.88 |
| 最大并发序列 | 64 | 64 | 64 |
| 每批最大 tokens | 8,192 | 8,192 | 8,192 |
| 统一发送的初始 `max_tokens` | 4,096 | 4,096 | 4,096 |
| SWE 压缩预算 | 30,000 | 30,000 | 30,000 |
| 单次 HTTP 请求超时 | 3,600 秒 | 3,600 秒 | 3,600 秒 |

### 原始配置证据

- `cluster/ab_gate_v9_a800.sh:33–40、74–77`
- `cluster/ab_gate_v9.sh:19–24、32–34`
- `cluster/queue_v9_a800_v2.sh:18、62–70`
- `cluster/queue_v9_asus04_moe.sh:8、17–26`
- `cluster/queue_v9_asus03_dense_g0.sh:7–17`
- `cluster/queue_v9_asus03_dense_g1.sh:7–17`
- `workloads/run_workload.py:36–49、241–242、305–307、382`

70B 引擎导出日志第 44–47 行进一步确认：

```text
'max_model_len': 65536
'tensor_parallel_size': 8
'kv_offloading_size': 200.0
```

```text
Using max model len 65536
```

```text
GPU KV cache size: 450,080 tokens,
Maximum concurrency for 65,536 tokens per request: 6.87x
```

MoE 的 51 份实际引擎日志均确认 40,960。Dense SWE 的 12 份引擎日志均确认 131,072。

Dense All-6 虽然缺少引擎日志，但 18 份 Prometheus 快照中均可从 `kv_cache_size_tokens / kv_cache_max_concurrency` 反算出 131,072，与启动脚本一致。

**70B 的上下文只比 MoE 大 60%，Dense-8B 的上下文反而是 70B 的两倍。**

---

## 2.2 三个层级共有的核心代码缺陷

在分别分析 70B、MoE、Dense 之前，有必要先把共同的故障链条讲透。

### 缺陷一：实际输出预算与上下文估算使用了两套相互矛盾的数字

原始 `workloads/run_workload.py:36–38、47–49`：

```python
'swe_loop': {
    'turns': (30, 90),
    'repo_words': (4000, 9000),
    'obs_words': 400,
    'action_tokens': 96,
    'patch_tokens': 400,
    'ctx_budget': 30000,
    ...
}
```

`SWE-bench Verified` 同样使用 `action_tokens = 96` 和 `ctx_budget = 30000`。

然而实验队列统一传入：

```bash
--lock-trajectory --uniform-max-tokens 4096
```

原始 `workloads/clients.py:38–46`：

```python
sent_max = self.max_tokens_override or max_tokens
node['sent_max_tokens'] = sent_max
```

这意味着：

| 请求类型 | 工作负载设计的输出上限 | 实际初始发送上限 |
|---|---:|---:|
| SWE Plan | 160 | 4,096 |
| SWE Action | 96 | 4,096 |
| SWE Summary | 300 | 4,096 |
| SWE Patch | 400 | 4,096 |
| Deep Research 查询 | 48 | 4,096 |
| Deep Research 笔记 | 256 | 4,096 |
| API Agent Action | 48 | 4,096 |

SWE 的某一轮 Action 实际可能生成 4,096 tokens，估算器只给它记入 96。

单轮最大低估量达到：

\[
4096-96=4000\text{ tokens}
\]

实际最大生成预算是估算使用值的 **42.67 倍**。

这也是为什么 Dense-8B 即便配置了 131K 上下文，依然能够出现上下文溢出。

### 缺陷二：使用英文自然语言的词数系数估算 Python 源码

原始 `workloads/suite_agents.py:32–33`：

```python
def words(msgs) -> int:
    return sum(len(m['content'].split()) for m in msgs)
```

`workloads/suite_agents.py:67–87` 和 `136–156`：

```python
est = words(base) + 160
...
est += len(obs.split()) + cfg['action_tokens']

if est * 1.33 > cfg['ctx_budget']:
    ...
```

其实际思想是：

\[
\widehat{C}
=
1.33\times
\left(
W_{\mathrm{base}}+160+
\sum_{i=1}^{t}(W_{\mathrm{obs},i}+96)
\right)
\]

但真实上下文由以下部分共同构成：

\[
C_{\mathrm{real}}
=
T_{\mathrm{system}}
+T_{\mathrm{repo}}
+T_{\mathrm{plan}}
+\sum_i
\left(T_{\mathrm{generated},i}
+T_{\mathrm{obs},i}
+T_{\mathrm{template},i}\right)
\]

代码、标点、路径、行号、JSON、长标识符的 token 密度与自然语言差别非常大。

更直接的证据是，原作者在 `workloads/dag_record.py:62–63` 已经写明：

```python
n['obs_tokens'] = int(round(n['obs_words'] * 1.33))
# ~1.33 tokens/word (English Wikipedia)
```

这个系数来自英文维基百科词数估计，却被用于真实 Python 源码的上下文管理。

后面 70B 的实际记录可以直接证明，同一个 401 词的源码观察，有时会增加超过 3,700 个真实 tokens。

### 缺陷三：压缩触发时间太晚，而且压缩请求自身也会溢出

原始 `workloads/suite_agents.py:78–87`：

```python
msgs = msgs + [
    {'role': 'assistant', 'content': out},
    {'role': 'user', 'content': f'Observation:\n{obs}'}
]

est += len(obs.split()) + cfg['action_tokens']

if est * 1.33 > cfg['ctx_budget']:
    summ, s_node = await llm.chat(
        rec,
        msgs + [{'role': 'user', 'content': 'Summarise ...'}],
        300,
        ...
    )
```

执行顺序存在严重问题。

1. 完成上一轮模型生成。
2. 添加完整模型输出。
3. 添加完整工具反馈。
4. 估算上下文是否过长。
5. 使用已经膨胀的全部消息，再发起一次摘要请求。
6. 摘要成功后才清理历史并记录 `compaction`。

所以会出现两个故障分支。

- 低估真实上下文，下一轮 Action 先收到 400。
- 已经触发压缩，但摘要请求自身超过窗口，依然收到 400。

**第二种情况在本次 MoE 数据中真实出现了 5 次。**

这也是为什么简单统计 `compaction` 事件为零，不能直接认定没有尝试过压缩。

### 缺陷四：HTTP 400 的恢复机制只能缩小输出预算

原始 `workloads/clients.py:64–75`：

```python
for attempt in range(9):
    async with self.s.post(...) as r:
        if r.status == 400 and clamps < 6:
            new_max = clamp_max_tokens(
                await r.text(), body['max_tokens']
            )
            if new_max is not None:
                body['max_tokens'] = node['sent_max_tokens'] = new_max
                node['clamped'] = clamps = clamps + 1
                continue
        r.raise_for_status()
```

对应的 `clamp_max_tokens()` 位于 `workloads/clients.py:101–117`。

当 vLLM 报错只提供 `at least N` 或字符预检查信息时，客户端采用二分缩减。

```text
4096
 ↓
2048
 ↓
1024
 ↓
512
 ↓
256
 ↓
128
 ↓
64
 ↓
停止缩减，直接抛出异常
```

这批数据中全部 509 个最终 HTTP 400 都准确走到了这个终点。

代码虽然定义了 `min_out = 16`，但从 4,096 开始连续减半，6 次缩减之后只能到达 64。

即便当前 prompt 还能容纳 16 或 32 个输出 token，也可能提前宣告失败。

更严重的是，如果 prompt 本身已经超过窗口，继续缩减输出长度也没有恢复能力。此时必须缩短输入、重新组织上下文或执行安全压缩。

---

# 2.3 8×A800 Llama-3.3-70B

实验目录 `v9_a800_llama70b_all6_uniform_s61`。

## 2.3.1 一个需要纠正的计数

你提到的“11 个臂都稳定失败 1 个程序”，从最新导出的数据来看，实际已经覆盖 **12 个臂**。

其中：

- 11 个臂各失败 1 个程序。
- `autellix_nopreempt` 失败 2 个程序。
- 12 个臂全部失败了同一个 `swe_loop-6`。
- 总计 13 条失败记录。

按照每臂 72 个程序且导出覆盖完整的前提：

| 调度臂 | 成功数 | 成功率 | 失败原因 |
|---|---:|---:|---|
| FCFS | 71/72 | 98.61% | SWE-6 HTTP 400 |
| Req-SJF | 71/72 | 98.61% | SWE-6 HTTP 400 |
| Prog-SJF | 71/72 | 98.61% | SWE-6 HTTP 400 |
| Autellix | 70/72 | **97.22%** | SWE-6 HTTP 400、DR-42 断连 |
| MARS-Engine | 71/72 | 98.61% | SWE-6 HTTP 400 |
| MARS | 71/72 | 98.61% | SWE-6 HTTP 400 |
| CONCUR | 71/72 | 98.61% | SWE-6 HTTP 400 |
| ThunderAgent | 71/72 | 98.61% | SWE-6 HTTP 400 |
| Horizon | 71/72 | 98.61% | SWE-6 HTTP 400 |
| PrioHold | 71/72 | 98.61% | SWE-6 HTTP 400 |
| ReqGate | 71/72 | 98.61% | SWE-6 HTTP 400 |
| Horizon-Cons | 71/72 | 98.61% | SWE-6 HTTP 400 |
| **合计** | **851/864** | **98.50%** | **12 次 400、1 次断连** |

70B 提供的是失败记录导出，所以成功数使用计划数量减去导出失败数计算，无法独立验证全部成功记录的完整性。

---

## 2.3.2 为什么全部调度臂都死在 `swe_loop-6`？

完整程序 ID：

```text
swe_loop-6-5a77769e5542997042120a65
```

我对 12 条记录逐一提取了失败前最后一次成功的 LLM 调用、最后成功 prompt、生成长度以及累计 clamp 次数。

| 调度臂 | 失败节点 | 失败调用 | 上一次成功 prompt | 上次输出 | 累计 clamp | 成功压缩 |
|---|---|---|---:|---:|---:|---:|
| FCFS | L71 | llm37 | 65,361 | 76 | 22 | 0 |
| Req-SJF | L71 | llm37 | 64,867 | 73 | 17 | 0 |
| Prog-SJF | L71 | llm37 | **65,394** | 88 | 22 | 0 |
| Autellix | L71 | llm37 | 65,303 | 71 | 22 | 0 |
| MARS-Engine | L71 | llm37 | 65,032 | 62 | 18 | 0 |
| MARS | L71 | llm37 | 64,625 | 52 | 16 | 0 |
| CONCUR | L67 | llm35 | 65,139 | 88 | 16 | 0 |
| ThunderAgent | L65 | llm34 | 64,560 | 147 | 13 | 0 |
| Horizon | L65 | llm34 | 64,831 | 185 | 13 | 0 |
| PrioHold | L67 | llm35 | 65,116 | 115 | 16 | 0 |
| ReqGate | L71 | llm37 | 64,427 | 41 | 14 | 0 |
| Horizon-Cons | L71 | llm37 | 65,067 | 80 | 19 | 0 |

这 12 个失败程序累计有 **208 次输出预算缩减**。

所有失败节点都满足：

```text
kind             = llm
max_tokens       = 96
sent_max_tokens  = 64
clamped          = 6
status           = cancelled
```

异常全部为相同的 `ClientResponseError 400 Bad Request`。

### FCFS 的完整故障演化

从 `a800_70b_failed_records.jsonl` 第 4 行，可以还原最后七轮的请求演化。

| LLM 调用 | 实际 prompt | 实际输出 | 最终发送 max_tokens | clamp |
|---|---:|---:|---:|---:|
| llm30 | 61,364 | 66 | 4,096 | 0 |
| llm31 | 62,068 | 82 | 2,048 | 1 |
| llm32 | 63,378 | 67 | 2,048 | 1 |
| llm33 | 63,735 | 87 | 1,024 | 2 |
| llm34 | 64,816 | 67 | 512 | 3 |
| llm35 | 65,207 | 87 | 256 | 4 |
| llm36 | 65,361 | 76 | 128 | 5 |
| **llm37** | **服务端拒绝** | — | **64** | **6** |

在 llm36 成功以后：

\[
65536-65361-76=99
\]

整个上下文只剩 **99 tokens**。

紧接着，程序又执行了一次 `grep`，返回了 401 个词的源码，然后继续发送下一次模型请求。

只剩 99 tokens 的窗口已经不可能正常容纳这一轮输入及后续输出。

### 更关键的证据：为什么 30K 的压缩机制一直没有触发？

这条程序最初的 prompt 已达到 **22,457 tokens**。

而发送 token 估计信息的调度臂记录中，初始 `aiolos_new_tokens` 只有 **10,582**。

原始代码的单词估算已经在第一轮严重低估。

以 `req_sjf`、`v8_ord`、`req_gate_ord_resid` 等具有完整估算字段的记录为例，能够还原失败时的近似内部计数：

| 项目 | 数值 |
|---|---:|
| 初始消息词数 | 7,957 |
| Plan 新增词数 | 16 |
| 固定预留 | 160 |
| 已完成工具观察 | 35 次 |
| 累计观察词数 | 9,289 |
| 每轮估算 Action 长度 | 96 |
| 实际估算结果 | **27,640.06** |
| 压缩阈值 | 30,000 |
| 同期真实成功 prompt | 64,427–65,394 |

计算过程为：

\[
(7957+16+160+9289+35\times96)\times1.33
=27640.06
\]

**模型已经接近 65,536 tokens 的硬上限，框架还认为当前只有约 27,640 tokens。**

对于 Horizon 同样能还原出约 26,580 的估算值，PrioHold 则约为 26,839。

这就是程序为什么在 65K 窗口上依然必然撞墙。

### 可以进一步量化源码 token 低估

FCFS 在其中一次 `grep` 前后的真实记录为：

```text
前一轮 prompt = 32,246
前一轮 output = 67
下一轮 prompt = 35,473
```

新增观察及模板开销：

\[
35473-32246-67=3160
\]

但是这个 `grep` 节点只记录了 401 个词，对应估算约 533 tokens。

另一次 `grep` 的实际增量甚至达到：

\[
39372-35563-67=3742
\]

约为估算值的 **7 倍**。

这属于已经可以从原始记录直接验证的严重低估。

**判定：70B 的 12 次 `swe_loop-6` 失败属于实验框架缺陷，应当全部归零。**

主要代码定位：

- `workloads/suite_agents.py:32–33、46–87`
- `workloads/run_workload.py:36–38`
- `workloads/clients.py:41–45、64–75、101–117`
- `workloads/sandbox.py:39–41、94–112`

---

## 2.3.3 Autellix 为什么还额外死了一个 `dr_multiwave-42`？

完整程序 ID：

```text
dr_multiwave-42-5a8e1027554299653c1aa15f
```

来源 `a800_70b_failed_records.jsonl` 第 1 行。

异常原文：

```text
ServerDisconnectedError
Server disconnected
```

详细取证如下。

| 项目 | 实际值 |
|---|---|
| 调度臂 | `autellix_nopreempt` |
| 程序运行时间 | 827.543 秒 |
| 第一波并行分支 | 7 |
| 第一波完成时间 | 648.072 秒 |
| 第二波并行分支 | 9 |
| 第二波启动时间 | 722.800 秒 |
| 已完成 LLM 调用 | 75 |
| 已完成工具调用 | 50 |
| 失败节点 | `L130` |
| 失败分支 | `G1 / b2` |
| 失败调用 | `b2.llm8` |
| 上一次成功 prompt | 3,441 |
| 上一次输出 | 83 |
| 失败请求初始 max_tokens | 4,096 |
| clamp | 0 |
| retries | **2** |
| 失败请求持续时间 | **约 0.00368 秒** |

根据 `workloads/agents.py:118–119`，这是第二波某个研究分支的最终研究摘要请求。

对应 `workloads/clients.py:78–84`：

```python
if isinstance(exc, (
    aiohttp.ServerDisconnectedError,
    aiohttp.ClientOSError
)) and node.get('retries', 0) < 2:
    node['retries'] = node.get('retries', 0) + 1
    continue

node.update(status='cancelled', end_s=rec.now())
raise
```

意味着原请求加两次重试均未成功，并且在约 3.68 毫秒内耗尽。

可以确定：

- 这是 LLM 服务连接路径上的失败。
- 发生在发送请求阶段。
- 与 65K 上下文无关。
- 与 3,600 秒排队超时无关。
- 当前重试没有任何退避等待。
- 某一次瞬时连接异常可能导致短时间内连续重试均失败。

可能的底层原因包括连接池复用已经失效的 keep-alive 连接、API Server 短时重置连接或者服务端 HTTP 连接处理异常。

**现有导出没有包含对应请求的 TCP 状态、完整 API Server 日志及请求 ID，因此不能进一步证明具体是哪一种连接重置原因。**

也没有证据可以将其归因于 Autellix 调度算法本身。

**判定：传输层可靠性故障，高优先级修复。**

---

# 2.4 2×A6000 Qwen3-30B-A3B MoE

这是本次占比最高、根因最统一的一组失败。

## 2.4.1 全部收割目录汇总

| 实验目录 | 已收割臂数 | 每臂程序数 | 成功合计 | 失败合计 | 失败类型 |
|---|---:|---:|---:|---:|---|
| `v9_moe_all6_uniform_s61` | 12 | 72 | 781 | **83** | 全部 400 |
| `v9_moe_all6_uniform_s61_nooff` | 9 | 72 | 586 | **62** | 全部 400 |
| `v9_moe_all6_uniform_s61_r008` | 7 | 72 | 455 | **49** | 全部 400 |
| `v9_moe_all6_uniform_s61_r014` | 7 | 72 | 455 | **49** | 全部 400 |
| `v9_moe_drlock_s44_nooff_all8` | 9 | 150 | 1,350 | **0** | 全部成功 |
| `v9_moe_suite_mixed_s62_all8` | 12 | 120 | 1,308 | **132** | 全部 400 |
| `v9_moe_swebench_verified_s61` | 12 | 48 | 456 | **120** | 全部 400 |
| **合计** | **68** | — | **5,391** | **495** | **全部 400** |

这里有一个非常强的对照实验。

**DR-Lock 在 9 个调度臂共 1,350 条程序执行中全部成功。**

说明这台机器上的模型服务具备实现 100% 程序完成率的能力。MoE 当前的系统性失败集中在 SWE 类长上下文工作负载中。

---

## 2.4.2 全部 495 次失败的共同特征

| 取证字段 | 数量 |
|---|---:|
| HTTP 400 | 495/495 |
| 最终失败节点为 LLM | 495/495 |
| 最终 clamp 达到 6 | 495/495 |
| 最终发送 max_tokens 为 64 | 495/495 |
| 已成功完成的压缩事件为 0 | 495/495 |
| 死于普通 SWE Action 请求 | **483** |
| 死于最终 Patch 请求 | **7** |
| 死于 Summary 压缩请求 | **5** |
| 失败程序累计 clamp 次数 | **10,203** |
| 失败程序中发生 clamp 的不同 LLM 节点数 | **4,518** |
| TimeoutError | 0 |
| ServerDisconnectedError 导致最终失败 | 0 |

甚至包括所有成功程序在内，**本次 5,886 条 MoE 程序执行记录里，一个成功的 `compaction` 事件都没有。**

与此同时，全部 MoE 程序累计进行了 **12,116 次 clamp**。

说明原始框架的上下文保护主要依靠撞上服务端 400 后缩小生成预算来维持，预期的 SWE 上下文压缩机制没有在这批 MoE 实验中成功发挥作用。

---

## 2.4.3 All-6 Uniform 为什么稳定在 90.3%？

原始主组实际结果如下：

| 调度臂 | 成功 | 失败 | 成功率 |
|---|---:|---:|---:|
| FCFS | 65 | 7 | 90.28% |
| Req-SJF | 65 | 7 | 90.28% |
| Prog-SJF | **66** | **6** | **91.67%** |
| Autellix | 65 | 7 | 90.28% |
| MARS-Engine | 65 | 7 | 90.28% |
| MARS | 65 | 7 | 90.28% |
| CONCUR | 65 | 7 | 90.28% |
| ThunderAgent | 65 | 7 | 90.28% |
| Horizon | 65 | 7 | 90.28% |
| PrioHold | 65 | 7 | 90.28% |
| ReqGate | 65 | 7 | 90.28% |
| Horizon-Cons | 65 | 7 | 90.28% |

所以主组实际是 11 个臂达到 65/72，一个臂达到 66/72。

### 精确失败程序 ID

以下是主组全部 83 次失败涉及的 7 个程序。

这里使用的“最后 prompt”指失败请求所在分支上，沿 `prefix_of` 找到的最后成功 LLM 请求。这样能够避免并行分支的完成顺序干扰判断。

| 完整 program_id | 失败臂数 | 失败分支上次成功 prompt 范围 | 每程序累计 clamp 范围 | 成功压缩 |
|---|---:|---:|---:|---:|
| `swe_loop-6-5a77769e5542997042120a65` | 12/12 | 40,203–40,521 | 12–13 | 0 |
| `swe_loop-8-5a8edb7f55429917b4a5bdeb` | 12/12 | 39,879–40,869 | 21–33 | 0 |
| `swe_loop-22-5abd2eab5542992ac4f38210` | 12/12 | 39,463–40,672 | 18–28 | 0 |
| `swe_loop-27-5ab463da5542990594ba9c0d` | 12/12 | 40,008–40,888 | 15–20 | 0 |
| `swe_loop-36-5adf8c965542993344016cf5` | 12/12 | 39,851–40,781 | 11–36 | 0 |
| `swe_loop-52-5ac10c5e554299294b219074` | **11/12** | 39,717–40,707 | 12–21 | 0 |
| `swe_loop-66-5a89f58f5542992e4fca84af` | 12/12 | 40,079–40,865 | 15–31 | 0 |

All-6 中每个臂有 12 个 SWE 程序，其余 60 个属于另外五类工作负载。

FCFS 的实际结果为：

```text
其他五类工作负载    60/60
SWE Loop            5/12
整体                65/72
```

这就解释了为什么多个调度器稳定出现在 90.3%。

### FCFS 实例逐条定位

| JSONL 行号 | 程序 | 失败节点 | 失败调用 | 最后 prompt | 累计 clamp | 发生 clamp 的节点数 |
|---:|---|---|---|---:|---:|---:|
| 6 | SWE-6 | L27 | trunk.llm15 | 40,487 | 13 | 3 |
| 9 | SWE-22 | L150 | r1.llm28 | 39,700 | 18 | 10 |
| 24 | SWE-27 | L278 | r3.llm39 | 40,669 | 16 | 7 |
| 31 | SWE-36 | L298 | r1.llm40 | 40,781 | 31 | 16 |
| 34 | SWE-8 | L473 | r3.llm66 | 40,580 | 32 | 21 |
| 62 | SWE-52 | L115 | trunk.llm59 | 39,982 | 18 | 9 |
| 65 | SWE-66 | L107 | trunk.llm55 | 40,735 | 26 | 8 |

FCFS 的 `swe_loop-6` 仅运行到第 15 次模型请求就失败，前一次 prompt 为 40,487，输出 68，随后工具又返回 401 词的 `grep` 结果。

同一个程序放到 A800 70B 上，可以继续运行到第 34–37 次请求。

这是增大上下文窗口能够推迟故障、但无法从根本上消除故障的直接证据。

### 为什么 Prog-SJF 恰好多成功一个？

唯一幸存的边界程序是：

```text
swe_loop-52-5ac10c5e554299294b219074
```

主组 `v8_ord.jsonl` 第 47 行：

```text
status             = ok
最后节点            = L121
最后调用            = trunk.llm62
prompt_tokens      = 40206
output_tokens      = 512
sent_max_tokens    = 512
累计 clamp         = 8
compaction         = 0
```

同一程序在其他臂生成的历史内容更长。

例如在第 59 次调用之前：

| 调度臂 | 此前累计模型输出 |
|---|---:|
| Prog-SJF | 1,103 |
| FCFS | 4,575 |
| MARS | 4,971 |
| ThunderAgent | 4,477 |

程序使用相同初始 prompt 16,706，前 57 次工具的类型和输出词数也一致。

累计模型输出相差数千 tokens，足够决定最终是否越过 40,960 的窗口边界。

nooff 组中，同一个 SWE-52 恰好由 MARS 成功完成，其最后 prompt 为 40,228，输出 482，累计 clamp 8 次。

这说明此程序处在上下文容量临界位置，跨臂输出漂移可以改变成功状态。

---

## 2.4.4 Suite-Mixed 为什么稳定在 90.8%？

Suite-Mixed 的实际工作负载构成是：

| 类型 | 每臂程序数量 |
|---|---:|
| api_agent | 71 |
| swe_loop | 21 |
| deep_research | 19 |
| pipeline | 9 |
| **合计** | **120** |

12 个臂全部为：

```text
109/120 = 90.8333%
```

失败完全一致，均为下面 11 个 SWE 程序。

| 完整 program_id | 失败臂数 | 失败分支最后成功 prompt 范围 | 累计 clamp 范围 | 成功压缩 |
|---|---:|---:|---:|---:|
| `swe_loop-7-5a87081755429960ec39b6fe` | 12 | 40,004–40,719 | 15–19 | 0 |
| `swe_loop-20-5a7dff595542997cc2c474eb` | 12 | 39,924–40,894 | 20–33 | 0 |
| `swe_loop-22-5ae2f5b955429928c423957e` | 12 | 39,991–40,797 | 14–22 | 0 |
| `swe_loop-24-5a7f5c9f55429969796c1a0f` | 12 | 39,794–40,862 | 19–24 | 0 |
| `swe_loop-30-5a75f1a755429976ec32bcb1` | 12 | 39,821–40,507 | 12–35 | 0 |
| `swe_loop-47-5a8b397955429971feec4674` | 12 | 39,859–40,895 | 16–44 | 0 |
| `swe_loop-54-5a8db9b3554299068b959dde` | 12 | 39,700–40,859 | 19–29 | 0 |
| `swe_loop-69-5ab4071955429976abd1bd38` | 12 | 39,766–40,879 | 16–31 | 0 |
| `swe_loop-79-5ac245015542992f1f2b3829` | 12 | 40,163–40,895 | 14–30 | 0 |
| `swe_loop-108-5ae5c27b554299546bf82f4c` | 12 | 39,980–40,822 | 17–29 | 0 |
| `swe_loop-109-5a7fa1b05542994857a7678e` | 12 | 39,981–40,775 | 31–61 | 0 |

Suite-Mixed 中的实际完成情况是：

- 非 SWE 程序全部成功，99/99。
- SWE 程序只成功 10/21。
- 合计 109/120。

### 一个特别值得警惕的程序：SWE-79

以下四个调度臂都进入了压缩路径，然后压缩请求自身死亡。

| 调度臂 | JSONL 行 | 失败节点 | 失败请求 | 前一次 prompt |
|---|---:|---|---|---:|
| MARS-Engine | 111 | L450 | r0.llm69 | 40,621 |
| ReqGate | 115 | L399 | r0.llm69 | 40,895 |
| Req-SJF | 115 | L419 | r0.llm69 | 40,558 |
| Horizon | 110 | L414 | r0.llm69 | 40,593 |

这些失败节点的逻辑 `max_tokens` 都是 **300**，对应 `suite_agents.py:82–84` 中的摘要请求。

以 Horizon 为例，可还原触发摘要时的估算值：

\[
(5679+45+160+10186+68\times96)\times1.33
=30055.34
\]

此时真实 prompt 在上轮已经达到 40,593，又加入了 363 词的 `read` 结果，随后尝试把全部历史送往模型进行摘要。

压缩终于触发了，但已经来不及。

第五例压缩请求死亡出现在：

```text
v9_moe_all6_uniform_s61_nooff
v8_ord.jsonl 第 29 行
swe_loop-8-5a8edb7f55429917b4a5bdeb
L498 / r1.llm75
前一次 prompt = 40363
逻辑 max_tokens = 300
最终 sent_max_tokens = 64
clamped = 6
累计 clamp = 31
```

这是下一轮修复必须覆盖的明确回归测试案例。

---

## 2.4.5 SWE-bench Verified 为什么只有 77.1%–81.2%？

实际 12 个臂的数据如下：

| 调度臂 | 成功 | 失败 | 成功率 |
|---|---:|---:|---:|
| FCFS | 38/48 | 10 | 79.17% |
| Req-SJF | 39/48 | 9 | 81.25% |
| Prog-SJF | 38/48 | 10 | 79.17% |
| Autellix | 38/48 | 10 | 79.17% |
| MARS-Engine | 37/48 | 11 | 77.08% |
| MARS | 39/48 | 9 | 81.25% |
| CONCUR | 37/48 | 11 | 77.08% |
| ThunderAgent | 38/48 | 10 | 79.17% |
| Horizon | 37/48 | 11 | 77.08% |
| PrioHold | 39/48 | 9 | 81.25% |
| ReqGate | 38/48 | 10 | 79.17% |
| Horizon-Cons | 38/48 | 10 | 79.17% |

共计 120 次失败，全部是 HTTP 400。

其中包含两组程序。

### 第一组：9 个所有调度臂都失败的程序

| 完整 program_id | 失败次数 | 失败分支最后 prompt 范围 | 累计 clamp | 成功压缩 |
|---|---:|---:|---:|---:|
| `swebench_verified-0-pydata__xarray-6721` | 12 | 39,775–40,866 | 11–21 | 0 |
| `swebench_verified-1-django__django-11400` | 12 | 39,918–40,868 | 14–20 | 0 |
| `swebench_verified-4-matplotlib__matplotlib-22865` | 12 | 40,026–40,888 | 14–20 | 0 |
| `swebench_verified-12-sphinx-doc__sphinx-8475` | 12 | 40,102–40,233 | 18 | 0 |
| `swebench_verified-23-django__django-14580` | 12 | 39,881–40,833 | 14–23 | 0 |
| `swebench_verified-24-sympy__sympy-23824` | 12 | 37,984–40,460 | 11–16 | 0 |
| `swebench_verified-28-django__django-13449` | 12 | 39,945–40,880 | 17–25 | 0 |
| `swebench_verified-39-astropy__astropy-8872` | 12 | 39,530–40,887 | 28–47 | 0 |
| `swebench_verified-41-sympy__sympy-13877` | 12 | 39,093–40,737 | 8–15 | 0 |

合计：

\[
9\times12=108\text{ 次失败}
\]

#### 极端案例一：SWE-bench-12 在第一轮就已经接近硬上限

FCFS 的第 1 条程序记录：

```text
swebench_verified-12-sphinx-doc__sphinx-8475
```

| 节点 | prompt | output | sent_max_tokens | clamp |
|---|---:|---:|---:|---:|
| L0 | **39,967** | 69 | 512 | 3 |
| L1 | 40,044 | 16 | 512 | 3 |
| L3 | 40,077 | 14 | 512 | 3 |
| L5 | 40,112 | 14 | 512 | 3 |
| L7 | HTTP 400 | — | 64 | 6 |

累计 clamp 18 次。

这个程序的初始 issue 和仓库内容就已经使用了约 97.6% 的模型窗口。

即便后续每轮生成极短，程序也很难正常运行几十轮。

它说明下次修复不能只修改循环内压缩，还必须在第一次 Plan 请求之前检查和裁剪初始仓库上下文。

#### 极端案例二：SWE-bench-41 已经发生模型连续爆长

Autellix 第 17 行：

```text
swebench_verified-41-sympy__sympy-13877
```

| 节点 | prompt | output |
|---|---:|---:|
| L0 | 28,129 | 75 |
| L1 | 28,212 | **4,096** |
| L3 | 32,340 | **4,096** |
| L5 | 40,639 | 76 |
| L7 | 40,737 | 62 |
| L9 | HTTP 400 | — |

这里已经实际证明，MoE 同样会发生原本计划生成 96 tokens 的结构化请求连续生成 4,096 tokens 的现象。

这项风险不局限于 Dense 模型。

---

### 第二组：4 个跨调度臂非对称失败的程序

| 完整 program_id | 失败次数 | 具体失败臂 |
|---|---:|---|
| `swebench_verified-18-matplotlib__matplotlib-23299` | 5 | Autellix、CONCUR、MARS-Engine、ReqGate、Horizon |
| `swebench_verified-37-matplotlib__matplotlib-24870` | 1 | Horizon-Cons |
| `swebench_verified-44-sympy__sympy-13551` | 1 | ThunderAgent |
| `swebench_verified-45-django__django-15930` | 5 | FCFS、Prog-SJF、MARS-Engine、CONCUR、Horizon |

合计：

\[
5+1+1+5=12\text{ 次}
\]

因此完整失败数为：

\[
108+12=120
\]

这 13 个不同失败程序，也解释了为什么看板上的共同配对样本数只有：

\[
48-13=35
\]

### 12 次非对称失败逐条取证

| 程序 | 调度臂 | JSONL 行 | 失败节点 | 调用 | 最后 prompt | 累计 clamp |
|---|---|---:|---|---|---:|---:|
| 18 | Autellix | 22 | L77 | trunk.llm40 | 40,870 | 16 |
| 18 | CONCUR | 17 | L75 | trunk.llm39 | 39,941 | 11 |
| 18 | MARS-Engine | 33 | L75 | trunk.llm39 | 40,129 | 12 |
| 18 | ReqGate | 11 | L75 | trunk.llm39 | 40,019 | 12 |
| 18 | Horizon | 39 | L75 | trunk.llm39 | 39,872 | 10 |
| 37 | Horizon-Cons | 47 | L99 | trunk.llm51 | 40,213 | 22 |
| 44 | ThunderAgent | 46 | L103 | trunk.llm53 | 40,849 | 19 |
| 45 | FCFS | 42 | L274 | r2.llm47 | 40,829 | 20 |
| 45 | Prog-SJF | 42 | L274 | r2.llm47 | 40,878 | 21 |
| 45 | MARS-Engine | 41 | L268 | r2.llm44 | 40,056 | 18 |
| 45 | CONCUR | 42 | L276 | r2.llm48 | 40,769 | 24 |
| 45 | Horizon | 43 | L272 | r2.llm46 | 40,790 | 22 |

全部成功压缩次数均为零，最终失败节点均缩减到 64。

### 已锁定 trajectory，为什么还会非对称失败？

因为原始 `--lock-trajectory` 并没有冻结模型的全部输出内容。

代码依据：

- `workloads/run_workload.py:274–280、391–393`
- `workloads/clients.py:43–49、120–126`
- `workloads/suite_agents.py:133–149`
- `workloads/sandbox.py:28–29、114–126`

模型依然在线生成，温度仍为：

```python
'temperature': 0.7
```

虽然每个程序每次调用使用稳定的 seed，实际批处理、计算路径、历史生成内容都可能改变后续生成结果。

从数据中可以直接验证这种差异。

| 程序及调用 | 失败臂此前累计输出 | 成功臂相同步骤此前累计输出 |
|---|---:|---:|
| SWE-18，llm39，Horizon | 2,506 | 1,882–2,250 |
| SWE-18，llm39，MARS-Engine | 2,766 | 1,882–2,250 |
| SWE-37，llm51，Horizon-Cons | **4,541** | 2,142–3,299 |
| SWE-44，llm53，ThunderAgent | **5,545** | 3,145–4,220 |
| SWE-45，r2.llm44，MARS-Engine | **4,840** | 2,430–2,924 |
| SWE-45，r2.llm46，Horizon | **4,386** | 2,538–3,058 |

同时，这四个程序分别具有一致的初始 prompt，跨臂可比较阶段的工具类型和工具输出词数也一致。

可以进一步利用其他臂同一调用的真实 token 增量，对失败请求长度进行交叉推算：

\[
\widehat P_{\mathrm{fail}}
=
P_{\mathrm{previous}}+
O_{\mathrm{previous}}+
\Delta_{\mathrm{matched\ tool/template}}
\]

几个典型结果如下：

| 失败案例 | 推算失败请求 prompt | 窗口 |
|---|---:|---:|
| SWE-18 Autellix | 40,985 | 40,960 |
| SWE-18 MARS-Engine | 41,169 | 40,960 |
| SWE-18 Horizon | 40,909 | 40,960 |
| SWE-37 Horizon-Cons | 41,229 | 40,960 |
| SWE-44 ThunderAgent | 41,885 | 40,960 |
| SWE-45 MARS-Engine | 41,313 | 40,960 |
| SWE-45 Horizon | 41,815 | 40,960 |
| SWE-45 CONCUR | 40,898 | 40,960 |

注意，表中的失败 prompt 是利用其他成功臂推算的数值。原始客户端没有保存被拒绝请求的精确 token 数和完整响应体，因此不能将推算值描述为服务端直接测量值。

其中 Horizon 的 SWE-18 估算还剩 51 tokens，CONCUR 的 SWE-45 估算还剩 62 tokens。

这两例恰好说明了为什么客户端在缩减到 64 时停止，也会丢失一些尚有极少上下文空间的请求。

### 更全面的跨臂验证

对 MoE 的 495 条失败记录，在同一个实验目录内寻找具有相同程序、相同 `seed_key`、相同逻辑请求类型、相同工具类型及观察词数的已成功 LLM 请求。

其中 249 条能找到可用的同一步骤对照，匹配得到的 token 增量在对应样本中一致。

| 推算失败 prompt 范围 | 数量 | 含义 |
|---|---:|---|
| 超过 40,960 | 208 | 输入本身高度可能已经越界 |
| 40,944–40,960 | 8 | 剩余空间极少 |
| 40,897–40,943 | 33 | 剩余空间不足 64，可能仍能容纳更小生成预算 |
| 不超过 40,896 | **0** | 未发现与最终 64-token 失败矛盾的匹配样本 |
| 缺少同一步骤对照 | 246 | 无法精确推算下一次 prompt |

这进一步支持了上下文越界的归因。

**判定：四个非对称程序的直接故障都是上下文预算失败。现有数据不足以将其解释成某一个调度器固有的程序执行错误。**

---

## 2.4.6 其他 MoE 目录是否存在遗漏的故障？

没有发现其他主要异常类别。

| 目录 | SWE-6 | SWE-8 | SWE-22 | SWE-27 | SWE-36 | SWE-52 | SWE-66 |
|---|---:|---:|---:|---:|---:|---:|---:|
| All-6 主组 | 12 | 12 | 12 | 12 | 12 | 11 | 12 |
| nooff | 9 | 9 | 9 | 9 | 9 | 8 | 9 |
| r008 | 7 | 7 | 7 | 7 | 7 | 7 | 7 |
| r014 | 7 | 7 | 7 | 7 | 7 | 7 | 7 |

改变 CPU Offload 设置、改变到达速率，失败程序集合依然基本完全一致。

这进一步说明了 MoE 失败具有确定性的容量边界特征。

### 额外发现的历史残缺运行

压缩包：

```text
v9_moe_all6_uniform_s61_nooff_asus01.tar.gz
```

这是一批与当前已展开 nooff FCFS 不同的独立执行记录。

- 共 69 条 JSONL 记录。
- 62 个 `ok`。
- 7 个 HTTP 400。
- 客户端日志为空。
- `metrics-fcfs-after.prom` 为空。
- 引擎 PID 与现有完整运行不同。
- 69 条程序记录没有任何一条与现有完整文件中的对应记录完全相同。

7 个失败程序同样为 SWE-6、8、22、27、36、52、66。

其最后 prompt 和累计 clamp 分别为：

| 程序 | 最后 prompt | 累计 clamp |
|---|---:|---:|
| SWE-6 | 40,522 | 13 |
| SWE-8 | 40,531 | 25 |
| SWE-22 | 39,657 | 24 |
| SWE-27 | 40,388 | 23 |
| SWE-36 | 40,405 | 33 |
| SWE-52 | 39,797 | 12 |
| SWE-66 | 40,859 | 21 |

另外缺失的三个程序是：

```text
dr_multiwave-12-5ac286c055429963665199f8
deep_research-69-5ae60dcc554299546bf83043
dr_multiwave-55-5ac24a035542992f1f2b3832
```

这三个没有结束记录，不能计为成功，也无法直接认定发生了某种程序异常。

归档里的 `engine-fcfs.log:5221–5222` 显示最终出现空闲采样和 shutdown，但客户端日志没有留下最终程序汇总，具体中止原因无法恢复。

这份残缺运行没有混入前面的 567 条主要失败统计。如果把它也作为独立历史执行纳入，则共见到 **574 条显式失败记录**，另外还有 3 条缺失的预期执行结果。

---

# 2.5 1×A6000 Llama-3.1-8B Dense

Dense 是这份调查中最值得系统研究的一部分。

它揭示了上下文足够大以后，容易被此前大量 400 掩盖的调度公平性问题。

## 2.5.1 All-6 Uniform 全量结果

| 调度臂 | 成功 | 成功率 | 400 | 超时 | 断连 | 引擎抢占次数 |
|---|---:|---:|---:|---:|---:|---:|
| FCFS | 60/60 | **100%** | 0 | 0 | 0 | 35 |
| Req-SJF | 57/60 | 95.00% | 1 | 2 | 0 | 49 |
| Prog-SJF | 19/60 | **31.67%** | 0 | 41 | 0 | **2** |
| Autellix | 60/60 | **100%** | 0 | 0 | 0 | 36 |
| MARS-Engine | 60/60 | **100%** | 0 | 0 | 0 | 465 |
| MARS | 60/60 | **100%** | 0 | 0 | 0 | 215 |
| CONCUR | 60/60 | **100%** | 0 | 0 | 0 | 9 |
| ThunderAgent | 58/60 | 96.67% | 1 | 0 | 1 | 13 |
| Horizon | 59/60 | 98.33% | 0 | 1 | 0 | 36 |
| **总计** | **493/540** | **91.30%** | **2** | **44** | **1** | — |

这里出现了一个非常重要的反直觉现象。

抢占次数最高的 MARS-Engine 为 465 次，却完成了全部 60 个程序。

抢占次数最低的 Prog-SJF 只有 2 次，却失败了 41 个程序。

**抢占次数少，绝不等于调度公平性好，也不能证明请求能够及时得到执行。**

### 证据可用性说明

本地 `v9_llama8b_all6_uniform_s61` 目录只有：

- 9 个 JSONL。
- 18 个 Prometheus 快照。

对应的 `_h.tar.gz` 压缩包也只有上述内容，没有客户端和引擎实时日志。

因此以下分析利用了全部 DAG 请求时间、跨臂对照、Prometheus 和原始调度器代码。对于这组数据，能够判断全局引擎是否仍然持续产生结果，以及具体程序卡在哪个逻辑调用上。

但缺少逐请求引擎跟踪，无法精确区分每个超时请求内部花了多少时间等待队列、等待 KV、执行 prefill、执行 decode 或等待响应传输。报告不会把这些缺失字段当作已经观测到的事实。

---

## 2.5.2 为什么 131K 上下文还能收到 HTTP 400？

两次失败均为同一个程序：

```text
swe_loop-8-5a8edb7f55429917b4a5bdeb
```

而且都发生在同一条 rollout 分支 `r1`。

| 证据 | Req-SJF | ThunderAgent |
|---|---:|---:|
| JSONL 行号 | 60 | 60 |
| 程序运行时间 | 7,722.92 秒 | 7,280.38 秒 |
| 失败节点 | L513 | L507 |
| 失败调用 | r1.llm62 | r1.llm59 |
| 最后成功 prompt | **130,618** | **130,919** |
| 最后成功输出 | 256 | 128 |
| 最后一轮工具 | read | read |
| 工具观察词数 | 127 | 2 |
| 最终 sent_max_tokens | 64 | 64 |
| 最终 clamp | 6 | 6 |
| 全程序累计 clamp | 16 | 13 |
| 全程序已成功压缩 | 1 | 1 |
| **失败分支 r1 成功压缩** | **0** | **0** |
| r1 已完成模型调用 | 61 | 58 |
| **r1 生成满 4,096 的次数** | **24** | **24** |
| **r1 累计模型输出** | **102,695** | **101,297** |

这是此次最关键的证据之一。

程序使用的 `action_tokens` 明明是 96，但是失败的两个分支都出现了 **24 次结构化 Action 生成满 4,096 tokens**。

单单这些输出就占用了：

\[
24\times4096=98,304\text{ tokens}
\]

再加上初始仓库、工具观察、其他生成以及聊天模板开销，完全足以将 131K 窗口撑爆。

### Req-SJF 最后十轮真实演化

| 调用 | prompt | output | 实际 max_tokens | clamp |
|---|---:|---:|---:|---:|
| r1.llm52 | 105,484 | 17 | 4,096 | 0 |
| r1.llm53 | 105,595 | **4,096** | 4,096 | 0 |
| r1.llm54 | 109,841 | **4,096** | 4,096 | 0 |
| r1.llm55 | 114,378 | **4,096** | 4,096 | 0 |
| r1.llm56 | 118,723 | **4,096** | 4,096 | 0 |
| r1.llm57 | 123,422 | **4,096** | 4,096 | 0 |
| r1.llm58 | 127,921 | 2,048 | 2,048 | 1 |
| r1.llm59 | 129,985 | 22 | 1,024 | 2 |
| r1.llm60 | 130,057 | 512 | 512 | 3 |
| r1.llm61 | 130,618 | 256 | 256 | 4 |
| **r1.llm62** | **HTTP 400** | — | **64** | **6** |

根据同一程序其他调度臂相同步骤的工具与模板 token 增量，可以推算：

\[
130618+256+310=131184
\]

已经超过 131,072。

ThunderAgent 则约为：

\[
130919+128+15=131062
\]

只剩约 10 tokens，连代码设定的最低输出需求都难以满足。

### 为什么程序有一次压缩，依然失败？

因为那次压缩发生在另外一条分支 `r3`。

两个失败程序都记录了：

```text
compaction
branch = r3
turn = 68
```

真正失败的 `r1` 分支没有成功压缩过。

原始压缩机制按照工具词数和固定 96 的 Action 预算累积。对 Req-SJF 的 r1 分支，可以还原其估算值：

\[
(7627+12+160+6146+61\times96)\times1.33
=26335.33
\]

真实上下文已经超过 130K，估算器依旧停留在约 26.3K，甚至没有跨过 30K 的触发线。

### 为什么同一个程序在其他臂可以成功？

比较同一条 r1 分支相同步骤。

| 调度臂 | r1 前 61 次累计输出 | 第 61 次 prompt |
|---|---:|---:|
| FCFS | 2,801 | 32,504 |
| Req-SJF | **102,695** | **130,618** |

ThunderAgent 在前 58 次调用就累计生成了 101,297 tokens，而 FCFS 的对应数字只有 2,689。

所有成功完成 SWE-8 的臂都在 `r1` 第 73 轮左右完成了正常压缩。

因此，这是一个已经被数据直接证明的双重框架问题。

1. `--uniform-max-tokens 4096` 允许本应短输出的结构化请求进行超长生成。
2. 压缩逻辑持续按 96 计入生成长度。

模型究竟生成了何种重复文本、无效 JSON 或其他长内容，原始 JSONL 没有保存生成文本和 `finish_reason`，无法下结论。

**判定：这两次 Dense HTTP 400 也必须归零。仅仅扩大 MoE 上下文绝对解决不了这个问题。**

---

## 2.5.3 ThunderAgent 的 ServerDisconnectedError

完整程序 ID：

```text
pipeline-20-5ab2d3df554299194fa9352c
```

来源 `thunderagent.jsonl` 第 18 行。

异常为：

```text
ServerDisconnectedError
Server disconnected
```

程序在 1,996.395 秒时抛出异常。

当时仍然开放的节点有：

| 节点 | 分支 | 类型 | 开始时间 | 抛错时已持续 |
|---|---|---|---:|---:|
| L21 | v2 | LLM | 1942.865 | 53.530 秒 |
| L24 | v4 | LLM | 1949.937 | 46.458 秒 |
| T28 | v1 | fetch2 | 1990.954 | 5.441 秒 |
| T31 | v3 | fetch2 | 1996.388 | 约 7 毫秒 |
| L32 | v0 | LLM | 1996.389 | 约 6 毫秒 |

关键区别是，这条程序没有任何 `status='cancelled'` 的 LLM 节点。

按照 `workloads/clients.py:78–87`，如果是 LLM HTTP 请求在受保护的请求循环中断连，最终异常会将对应 LLM 节点更新为 `cancelled`。

但 `SearchClient._post()` 位于 `workloads/clients.py:134–144`，执行失败时直接向上抛出异常，不会给工具节点补写取消状态。

再对照其他调度臂的稳定工具延迟：

| 工具调用 | 其他臂约定的注入延迟 |
|---|---:|
| v1.fetch2 | 9.776 秒 |
| v3.fetch2 | 0.704 秒 |

T28 已经等待约 5.441 秒，仍然处在正常的注入延迟区间。

T31 则刚刚发起 7 毫秒就出现程序异常。

**因此最大嫌疑是 `T31 / v3.fetch2` 在访问 retrieval_server 的 HTTP 路径发生了瞬时断连，次要嫌疑是另一个仍在执行的 fetch。**

相关调用位置：

- `workloads/suite_agents.py:201–222`
- `workloads/clients.py:134–144、157–165`
- `cluster/ab_gate_v9.sh:98–102`

由于缺少 retrieval_server 请求日志和异常堆栈，不能将 T31 认定为已完全证实的唯一故障节点。

这条记录与 A800 上的 L130 断连有所区别。A800 的异常节点可以直接锁定为 LLM 请求，Dense 这条则具有更明显的检索服务路径特征。

---

# 2.6 Dense-8B 为什么出现大量 TimeoutError？

## 2.6.1 所有 56 个超时的直接原因已经确认

原始 `workloads/run_workload.py:241–242`：

```python
timeout = aiohttp.ClientTimeout(total=3600)

async with aiohttp.ClientSession(
    timeout=timeout,
    connector=aiohttp.TCPConnector(limit=0)
) as s:
```

这是**单次 HTTP 请求**的总时间限制。

它包含请求从建立连接、服务端排队、模型执行到收到响应的时间。

它并没有给整个程序设置 3,600 秒的生命周期限制。

例如 Dense All-6 的 MARS-Engine 中，最长成功程序的 JCT 达到了 **10,700.84 秒**，照样可以成功结束。

### 全部失败请求的实际持续时间

| 实验 | 调度臂 | 超时程序数 | 记录到的超时 LLM 节点数 | 节点实际持续时间 |
|---|---|---:|---:|---:|
| Dense All-6 | Prog-SJF | 41 | 49 | 3600.027–3600.994 秒 |
| Dense All-6 | Req-SJF | 2 | 2 | 3600.126–3600.279 秒 |
| Dense All-6 | Horizon | 1 | 1 | 3600.101 秒 |
| Dense SWE | Req-SJF | 5 | 5 | 3600.498–3600.913 秒 |
| Dense SWE | MARS-Engine | 7 | 7 | 3600.011–3600.913 秒 |
| **合计** | — | **56** | **64** | **全部准确命中 3600 秒边界** |

一个程序可以同时有多个并行分支超时，所以 56 个失败程序对应 64 个已记录的超时节点。

所有这些节点都符合：

```text
kind = llm
status = cancelled
未收到 prompt_tokens
未收到 output_tokens
clamped = 0
retries = 0
```

另外，客户端对超时异常没有重试逻辑。

`clients.py:78–84` 的重试白名单只包括 `ServerDisconnectedError` 和 `ClientOSError`。

由此可以确定，**这 56 个程序的直接终止条件就是客户端 3,600 秒请求超时。**

更深一层的问题是为什么会有这么多请求等待超过一个小时。

---

## 2.6.2 Prog-SJF 的 41 个程序为什么会超时？

这是整份调查中最严重的调度异常。

### 首先排除几个错误解释

这 41 个程序：

- 全部为 TimeoutError。
- 没有任何 HTTP 400。
- 没有任何 ServerDisconnectedError。
- 没有上下文 clamp。
- 明确包含所有 6 类工作负载。
- 甚至两个非常短的 API Agent 最终回复请求也超时。

### 失败类别分布

| 工作负载 | 总数 | 超时 | 成功 |
|---|---:|---:|---:|
| dr_multiwave | 10 | **10** | 0 |
| deep_research | 10 | **9** | 1 |
| pipeline | 10 | **9** | 1 |
| tree_search | 10 | 6 | 4 |
| swe_loop | 10 | 5 | 5 |
| api_agent | 10 | 2 | 8 |
| **合计** | **60** | **41** | **19** |

DR-Multiwave 全灭，Deep Research 和 Pipeline 各自只剩一个成功程序。

这绝非均匀随机的超时分布。

### 最重要的时间线证据

我把每个节点转换成同一实验时钟：

\[
t_{\mathrm{absolute}}
=
arrival\_abs\_s+t_{\mathrm{node}}
\]

然后重新构建了所有成功 LLM 调用的完成时间线。

发现了一个非常显著的现象：

| 时间点 | 发生的事情 |
|---|---|
| 325.047 秒 | 第一批最终超时的请求已经开始 |
| 601.89 秒 | 最后一次较早阶段的非结构化 LLM 请求完成 |
| 671.218 秒 | 全部 60 个程序已到达 |
| 1199.714 秒 | 最后一个最终超时请求开始 |
| 3925.362 秒 | 第一个程序正式因超时失败 |
| 4800.361 秒 | 最后一批超时发生 |
| 4827.04 秒 | 非结构化 LLM 请求再次成功完成 |
| 6343.23 秒 | 整个客户端运行结束 |

从 **601.89 秒到 4827.04 秒**：

\[
4827.04-601.89=4225.15\text{ 秒}
\]

在连续约 **70 分钟**的时间里，JSONL 记录中没有任何一个非结构化 LLM 请求完成。

然而同一段时间完成了：

- **1,642 个结构化 LLM 请求**。
- 共生成 **66,477 tokens**。

进一步取全部 49 个超时节点共同处于等待状态的交集：

```text
1199.714 秒 ～ 3925.362 秒
```

在这个交集内，有 688 个新的 LLM 请求从开始到成功完成。

**688 个全部是结构化请求。**

其中 664 个来自 SWE Loop。

这证明整个引擎一直在执行工作，模型也持续产生结果。

同时另一批请求在一个小时内无法拿到响应。

### 它为什么会发生？

原始 `cluster/ab_gate_v9.sh:62–69`：

```bash
req_sjf)
  ...
  --rank-mode v8 --no-prog-id
  ORDER=1
  V8=1
  GOFF=1
  ;;

v8_ord|prog_sjf)
  ...
  --rank-mode v8
  ORDER=1
  V8=1
  GOFF=1
  ;;
```

Prog-SJF 采用程序级排序，关闭 Horizon Hold 机制。

`engine_hook/v8_core.py:262–273`：

```python
def unit(v):
    return v.prog if v.prog is not None else 'r:' + v.rid
```

```python
out[u] = out.get(u, 0.0) + v.remaining_prefill * s_per_tok
```

程序级排序使用同一程序在途调用的剩余 prefill 工作量之和。

因此拥有大量并发分支、每次需要重新读入长文档的程序非常吃亏。

同时，`engine_hook/prio_gate.py:193–198` 中还存在一个关键、容易被忽略的设计事实。

原代码自己已经说明 vLLM 0.30 存在第二条等待队列 `skipped_waiting`，结构化输出等阻塞状态的请求会进入该队列，原生 FCFS 路径优先处理这部分请求。

默认配置：

```python
self._all_waiting = (
    os.environ.get('AIOLOS_ALL_WAITING', '0') == '1'
)
```

原始实验启动脚本使用：

```bash
ALLW=0
```

在 `engine_hook/prio_gate.py:445–460`，实际排序主要作用于：

```python
wait = [self._v8_view(r, True) for r in self.waiting]
```

于是可能形成下面这种行为：

1. SWE Action 和 API Action 大量使用结构化 JSON 输出。
2. 某些请求进入原生 `skipped_waiting` 路径。
3. 程序级排序对普通 waiting 中的宽分支研究程序施加较大的剩余工作量排序代价。
4. 活跃的短结构化调用持续产生下一轮请求。
5. 普通等待队列里的长请求、非结构化调用或其他未得到及时提升的请求长期没有完成。
6. 3,600 秒到达后，客户端开始批量取消程序。

这与真实记录中 **49 个超时节点里 48 个为非结构化请求** 的现象高度吻合。

需要保持严谨的是，缺少这组实验的实时队列跟踪，不能证明 48 个请求每一个都始终停留在 `self.waiting`，也无法直接证明 `skipped_waiting` 是唯一根因。

但它已是一个强证据支持的调度公平性问题。

### 非常有价值的反例

即便是逻辑输出上限只有 96 的最终 API 回复，仍然出现超时：

```text
api_agent-49-5a77984d5542992a6e59df14
L34 / trunk.llm18
aiolos_new_tokens = 29
```

```text
api_agent-57-5abd8ac25542993062266cc2
L22 / trunk.llm12
aiolos_new_tokens = 21
```

同期还有四个成功的短请求等待了极长时间：

| 程序序号 | 新增 token 估计 | 最终实际输出 | 请求耗时 |
|---|---:|---:|---:|
| 44 | 45 | 18 | 3,275.98 秒 |
| 52 | 18 | 27 | 3,099.14 秒 |
| 47 | 33 | 42 | 2,993.07 秒 |
| 43 | 29 | 46 | 3,463.76 秒 |

这进一步说明，仅凭这些请求自身的工作量无法解释数千秒延迟。

### 与其他臂的比较

| 调度臂 | 非结构化成功请求之间最长间隔 |
|---|---:|
| ThunderAgent | 168.44 秒 |
| Autellix | 248.14 秒 |
| Horizon | 388.53 秒 |
| MARS | 427.39 秒 |
| MARS-Engine | 834.33 秒 |
| CONCUR | 835.91 秒 |
| Req-SJF | 941.89 秒 |
| FCFS | 2,727.55 秒 |
| **Prog-SJF** | **4,225.15 秒** |

FCFS 也已经出现了很长的结构化请求集中执行阶段，只是尚未在这些程序上越过 3,600 秒的失败边界。

**最终判定：Prog-SJF 的 41 次失败有明确的请求超时证据和极强的选择性饥饿证据。全引擎持续死锁的解释与时间线不符。**

把超时提到 10,800 秒，很可能能够挽救其中相当一部分程序，但仍然需要保留和报告它的公平性缺陷。

---

## 2.6.3 Prog-SJF 全部 41 个失败程序明细

以下全部来自 `v9_llama8b_all6_uniform_s61\v8_ord.jsonl`。

表中给出 JSONL 行号、完整 `program_id`、超时节点和实际阻塞的工作负载阶段。多个节点表示同一程序在相近时刻有多个请求达到超时边界。

| 行 | program_id | 超时节点 | 逻辑阶段 |
|---:|---|---|---|
| 10 | `deep_research-16-5ae33cf45542990afbd1e0ea` | L46 | b3 文档读取后的笔记生成 |
| 11 | `dr_multiwave-25-5ab6a8b5554299710c8d1f30` | L29 | G0/b6 笔记生成 |
| 12 | `dr_multiwave-2-5a84b9c95542997b5ce3ff35` | L95 | G2/b6 分支摘要 |
| 13 | `pipeline-22-5abd2eab5542992ac4f38210` | L22 | v0 访谈回答 |
| 14 | `dr_multiwave-14-5ade063d5542995b365fabcd` | L104 | G1/b5 笔记生成 |
| 15 | `dr_multiwave-31-5a89f68f5542992e4fca84b6` | L26 | G0/b0 笔记生成 |
| 16 | `deep_research-24-5a78c56455429974737f7876` | L13 | b0 笔记生成 |
| 17 | `swe_loop-40-5a77b1a75542992a6e59df8d` | L0 | **首次 Plan** |
| 18 | `deep_research-33-5abc817c5542993a06baf8fd` | L12 | b2 笔记生成 |
| 19 | `deep_research-36-5adf8c965542993344016cf5` | L26 | b0 笔记生成 |
| 20 | `dr_multiwave-29-5a75ebfc5542992d0ec06018` | L16 | G0/b0 笔记生成 |
| 21 | `tree_search-12-5ac286c055429963665199f8` | L37 | D1c2 笔记生成 |
| 22 | `deep_research-15-5ae2eb7f55429928c423955b` | L86 | b3 笔记生成 |
| 23 | `pipeline-17-5ab61cf5554299637185c668` | L63 | v3 访谈回答 |
| 24 | `tree_search-34-5ac2dfac554299657fa290b3` | L22 | 候选全失败后的反思 |
| 25 | `pipeline-20-5ab2d3df554299194fa9352c` | L54 | v1 访谈回答 |
| 26 | `pipeline-37-5ae249925542994d89d5b3c1` | L13、L14 | v0、v4 访谈回答 |
| 27 | `pipeline-35-5ab8524f5542990e739ec8c4` | L13 | v3 访谈回答 |
| 28 | `pipeline-11-5ae3e84b5542996836b02bf0` | L57、L58 | s0、s5 章节生成 |
| 29 | `pipeline-41-5abd9c2355429924427fd06c` | L16 | v3 访谈回答 |
| 30 | `deep_research-39-5a775bab5542994aec3b72a8` | L12 | b2 笔记生成 |
| 31 | `dr_multiwave-7-5ae0b68e55429906c02daafb` | L101、L102、L103、L105 | G1 四个分支笔记生成 |
| 32 | `pipeline-19-5a81b2505542995ce29dcc32` | L54、L55 | s1、s0 章节生成 |
| 33 | `tree_search-45-5ae20c465542997283cd236a` | L14 | D0c1 笔记生成 |
| 34 | `pipeline-9-5ac05fb55542997d64295a0b` | L79 | 最终合并润色 |
| 35 | `dr_multiwave-48-5ab84de95542990e739ec8b4` | L27 | G0/b3 笔记生成 |
| 36 | `dr_multiwave-46-5a7415cf55429979e28828a6` | L15 | G0/b3 笔记生成 |
| 37 | `tree_search-54-5aba7bb4554299232ef4a2ee` | L12 | D0c1 笔记生成 |
| 38 | `deep_research-50-5a89217455429938390d4039` | L28 | b6 笔记生成 |
| 39 | `deep_research-53-5ab9dd1f554299232ef4a22d` | L24 | b2 笔记生成 |
| 40 | `dr_multiwave-21-5ab7f3285542992aa3b8c88f` | L55 | G0/b7 笔记生成 |
| 41 | `dr_multiwave-55-5ac24a035542992f1f2b3832` | L30 | G0/b0 笔记生成 |
| 42 | `tree_search-58-5a88f7855542993b751ca8da` | L15 | D0c0 笔记生成 |
| 43 | `tree_search-59-5adf0ae45542992d7e9f9286` | L12 | D0c0 笔记生成 |
| 44 | `deep_research-56-5ab38cdd5542992ade7c6de2` | L27、L29、L30 | b5、b2、b1 笔记生成 |
| 45 | `swe_loop-27-5ab463da5542990594ba9c0d` | L152 | r3 第 19 次 Action |
| 46 | `api_agent-49-5a77984d5542992a6e59df14` | L34 | 最终客户回复 |
| 47 | `swe_loop-4-5abdc74755429965af743e36` | L95 | 最终 Patch |
| 48 | `api_agent-57-5abd8ac25542993062266cc2` | L22 | 最终客户回复 |
| 49 | `swe_loop-8-5a8edb7f55429917b4a5bdeb` | L367 | r0 最终 Patch |
| 50 | `swe_loop-0-5a7fa97d5542994857a767a9` | L401 | r0 最终 Patch |

这些阶段对应的原始代码：

| 工作负载阶段 | 代码行号 |
|---|---|
| 读取文档后生成笔记 | `workloads/agents.py:74–84` |
| 研究分支最终摘要 | `workloads/agents.py:118–120` |
| Tree Search 反思 | `workloads/agents.py:223–229` |
| Pipeline 访谈回答 | `workloads/suite_agents.py:212–217` |
| Pipeline 章节生成 | `workloads/suite_agents.py:229–245` |
| Pipeline 最终润色 | `workloads/suite_agents.py:259–261` |
| SWE 首次 Plan | `workloads/suite_agents.py:55–56` |
| SWE Action | `workloads/suite_agents.py:68–70` |
| SWE 最终 Patch | `workloads/suite_agents.py:88–90` |
| API 最终回复 | `workloads/suite_agents.py:345` |

---

## 2.6.4 Req-SJF 两次超时和 Horizon 一次超时

| 调度臂 | JSONL 行 | 程序 | 节点 | 请求实际耗时 | 阶段 |
|---|---:|---|---|---:|---|
| Req-SJF | 44 | `deep_research-16-5ae33cf45542990afbd1e0ea` | L43 | 3600.279 s | b2.llm5 文档笔记 |
| Req-SJF | 46 | `swe_loop-27-5ab463da5542990594ba9c0d` | L0 | 3600.126 s | 首次 Plan |
| Horizon | 47 | `deep_research-16-5ae33cf45542990afbd1e0ea` | L18 | 3600.101 s | b4.llm3 文档笔记 |

### `deep_research-16` 是一个真实的长 prefill 压力点

该程序同时出现在三个调度臂的超时记录中。

| 调度臂 | 超时调用 | 父工具 | 已完成文档读取量 | 新增 token 估计 |
|---|---|---|---:|---:|
| Req-SJF | b2.llm5 | T42 / fetch2 | 9,133 词 | 12,173 |
| Prog-SJF | b3.llm3 | T33 / fetch1 | 9,133 词 | 12,173 |
| Horizon | b4.llm3 | T16 / fetch1 | 9,133 词 | 12,173 |

在这些请求中，检索已经结束，文档已经成功取回。

失败发生在随后读取大量文档并生成笔记的 LLM 请求。

因此可以排除检索服务等待导致这些超时的解释。

Horizon 的这条记录特别值得重视。程序当时有 7 个未完成 LLM 节点，所有节点的 `aiolos_new_tokens` 都为 12,173。

如果从程序级估算角度看，七个分支的新增输入总量约为：

\[
7\times12173=85,211
\]

在单张 A6000 上，面对其他并发程序的 KV 和 prefill 竞争，这是一个明显的大程序负载。

### `swe_loop-27` 则死在首次模型请求

Req-SJF 的这次失败更直接：

```text
node_id           = L0
seed_key          = trunk.llm1
已完成 LLM 调用    = 0
已完成工具调用     = 0
aiolos_new_tokens = 10819
持续时间           = 3600.126 秒
```

其他臂同一请求的真实初始 prompt 为 13,685。

它甚至没有进入工作负载循环。

### 当时引擎是否仍在工作？

| 调度臂与超时程序 | 在它等待期间，其他程序新发起且完成的 LLM 请求数 |
|---|---:|
| Req-SJF，DR-16 | 3,709 |
| Req-SJF，SWE-27 | 3,647 |
| Horizon，DR-16 | 4,406 |

Req-SJF 两个请求等待期间，其他程序从发起到完成的调用中，**没有任何一个具有同等或更大的新增 token 估计值**。

这与短请求优先导致的长 prefill 请求延迟高度一致。

Horizon 等待期间仍有其他程序的少量大输入请求完成，因此不能笼统归结为所有大请求都被阻塞。更可能涉及该程序的并发分支、程序级剩余工作量排序、KV 可用性和 Horizon Hold 决策之间的交互。

代码定位：

- `workloads/run_workload.py:154–166、197–208`
- `engine_hook/prio_gate.py:161–167、320–338、437–460、492–513`
- `engine_hook/v8_core.py:262–286`
- `cluster/ab_gate_v9.sh:62–69、92`

**判定：三个请求都是实际的单请求超时，具有调度选择性和长 prefill 请求饥饿特征。缺少逐请求调度记录，暂时无法确认具体的 engine 内部停滞状态。**

尤其是 Horizon 本身也已经出现了一例，需要认真检查，不能因为它是自己的算法就忽略。

---

# 2.7 Dense-8B SWE-bench Verified

## 2.7.1 实际全臂结果

| 调度臂 | 成功 | 超时 | 成功率 |
|---|---:|---:|---:|
| FCFS | 40/40 | 0 | 100% |
| Req-SJF | **35/40** | **5** | **87.5%** |
| Prog-SJF | 40/40 | 0 | 100% |
| Autellix | 40/40 | 0 | 100% |
| MARS-Engine | **33/40** | **7** | **82.5%** |
| MARS | 40/40 | 0 | 100% |
| CONCUR | 40/40 | 0 | 100% |
| ThunderAgent | 40/40 | 0 | 100% |
| Horizon | 40/40 | 0 | 100% |
| PrioHold | 40/40 | 0 | 100% |
| ReqGate | 40/40 | 0 | 100% |
| Horizon-Cons | 40/40 | 0 | 100% |

这里的 12 次失败全部是 TimeoutError。

**12 份引擎日志没有任何一次 `/v1/chat/completions` HTTP 400。**

所有 480 条程序执行中也没有一次 clamp。

所以这一组可以把上下文容量故障排除出去。

---

## 2.7.2 Req-SJF 的五个程序全部死在第一轮

| JSONL 行 | 完整 program_id | 失败节点 | 同程序其他臂初始实际 prompt | 新增 token 估计 | 请求耗时 |
|---:|---|---|---:|---:|---:|
| 21 | `swebench_verified-18-matplotlib__matplotlib-23299` | L0 | 18,219 | 11,257 | 3600.517 s |
| 24 | `swebench_verified-23-django__django-14580` | L0 | 15,928 | 11,021 | 3600.498 s |
| 27 | `swebench_verified-28-django__django-13449` | L0 | 17,041 | 11,681 | 3600.913 s |
| 30 | `swebench_verified-37-matplotlib__matplotlib-24870` | L0 | 17,262 | 11,940 | 3600.726 s |
| 31 | `swebench_verified-38-django__django-14011` | L0 | 17,047 | 11,283 | 3600.621 s |

这五个程序：

- 全部是 `trunk.llm1`。
- 全部尚未完成任何模型请求。
- 全部尚未执行任何工具。
- 全部没有发生压缩。
- 全部没有发生 clamp。
- 全部在 3,600 秒后退出。

逻辑请求位置为 `workloads/suite_agents.py:124–125`。

### 最具有证明力的排队特征

从第一个最终超时程序到达时，即约 229 秒开始，之后共有 22 个程序到达。

将这 22 个程序的初始请求按照 `aiolos_new_tokens` 从大到小排列：

| 排名 | 初始新增 token 估计 | 结果 |
|---:|---:|---|
| 1 | 11,940 | 超时 |
| 2 | 11,681 | 超时 |
| 3 | 11,283 | 超时 |
| 4 | 11,257 | 超时 |
| 5 | 11,021 | 超时 |
| 6 | 10,892 | 成功 |
| 7 | 10,448 | 成功 |
| 8–22 | ≤8,535 | 全部成功 |

五个最大的首请求恰好全部超时。

更重要的是，在这五个请求各自等待的时间区间内：

| 程序 | 其他程序新发起且完成的请求数 | 其中新增 token 估计达到该失败请求大小的数量 |
|---|---:|---:|
| 18 | 1,837 | 0 |
| 23 | 1,690 | 0 |
| 28 | 1,588 | 0 |
| 37 | 1,424 | 0 |
| 38 | 1,419 | 0 |

这是相当典型的请求级 SJF 长请求饥饿特征。

### 引擎日志证据

`engine-req_sjf.log:3061`：

```text
02:52:52
Avg generation throughput: 86.3 tokens/s
Running: 6 reqs
Waiting: 21 reqs
Deferred: 1 reqs
GPU KV cache usage: 95.3%
```

`engine-req_sjf.log:3171`：

```text
02:59:32
Avg generation throughput: 83.0 tokens/s
Running: 5 reqs
Waiting: 9 reqs
Deferred: 1 reqs
GPU KV cache usage: 91.2%
```

此次运行共记录：

- 2,240 个成功 LLM 请求。
- 12 次抢占。
- 最大 Waiting 为 34。
- 最大 Deferred 为 19。
- 整个客户端运行 4,741.1 秒。

引擎显然持续在生成。

**判定：Req-SJF 在高负载下对大初始 prefill 请求出现非常强的选择性饥饿证据。客户端的固定 3,600 秒阈值将这种长尾等待转化为了程序失败。**

---

## 2.7.3 MARS-Engine 的七个程序为什么超时？

这里发现了一个高度吻合原始调度器代码的阈值。

### 七条失败记录

| JSONL 行 | 完整 program_id | 失败节点 | 阶段 | 上次成功 prompt | 推算本轮 prompt | 请求耗时 |
|---:|---|---|---|---:|---:|---:|
| 9 | `swebench_verified-12-sphinx-doc__sphinx-8475` | L1 | 第一次 Action | 35,907 | 36,064 | 3600.161 s |
| 10 | `swebench_verified-6-django__django-16801` | L45 | 最终 Patch | 32,631 | 33,354 | 3600.011 s |
| 11 | `swebench_verified-4-matplotlib__matplotlib-22865` | L49 | Action | 32,192 | 33,624 | 3600.702 s |
| 12 | `swebench_verified-1-django__django-11400` | L43 | Action | 32,367 | 32,944 | 3600.684 s |
| 13 | `swebench_verified-39-astropy__astropy-8872` | L0 | 首次 Plan | 无 | 35,192 | 3600.913 s |
| 16 | `swebench_verified-24-sympy__sympy-23824` | L60 | r1.llm8 Action | 32,760 | 35,215 | 3600.859 s |
| 22 | `swebench_verified-0-pydata__xarray-6721` | L69 | Action | 32,391 | 33,279 | 3600.464 s |

这些失败请求的 prompt 根据另外 11 个臂同一步骤进行推算。每一例对应的工具及模板 token 增量在其他臂均一致。

**七个超时请求全部超过 32,768 tokens。**

而且都远低于模型的 131,072 上限。

为什么恰好是 32,768？

### MARS 原始调度器代码

`engine_hook/mars.py:29–31`：

```python
QUANTA = (2048, 1024, 512, 256)
LEVEL_THRESHOLDS = (2048, 8192, 32768)
AGING_S = 30.0
```

`engine_hook/mars.py:94–104`：

```python
def remaining_level(remaining_prompt, decoding):
    if decoding:
        return 0
    for i, t in enumerate(LEVEL_THRESHOLDS):
        if remaining_prompt <= t:
            return i
    return len(QUANTA) - 1
```

对应四个优先级：

| Prompt 长度 | MARS Level | Prefill Quantum |
|---|---:|---:|
| ≤2,048 | 0 | 2,048 |
| 2,049–8,192 | 1 | 1,024 |
| 8,193–32,768 | 2 | 512 |
| **>32,768** | **3** | **256** |

再看 `engine_hook/mars.py:147–160`：

```python
for req in list(self.waiting) + list(
    getattr(self, 'skipped_waiting', [])
):
    if req.num_preemptions != ...:
        req.priority = 0
    else:
        req.priority = queue_level(req.num_prompt_tokens)
```

等待队列中的普通请求每一步都重新依据**全部 prompt 长度**分配优先级。

尽管 `mars.py:115–121` 给 effective level 实现了 30 秒 Aging，等待队列中普通请求的 `priority` 赋值并没有同等地直接应用这一 Aging 公式。

因此长 prompt 请求进入最低优先级以后，可能长时间得不到正常提升。

### 时间线与代码阈值高度一致

我提取了 MARS-Engine 全部 2,139 个成功 LLM 调用，按完成时间排序，单独检查 prompt 超过 32,768 的请求。

结果如下：

| 时间 | 事件 |
|---|---|
| 195.163 秒 | 完成一个 35,907-token 请求 |
| 195.165 秒 | SWE-12 发出下一个最终超时请求 |
| 3795.326 秒 | SWE-12 正式超时 |
| 3830–5436 秒 | 其他六个程序陆续超时 |
| **5629.199 秒** | 再次有超过 32,768 的请求成功完成 |

从 195.163 秒到 5629.199 秒：

\[
5629.199-195.163=5434.036\text{ 秒}
\]

**连续约 90.6 分钟，没有任何一个大于 32,768 tokens 的请求成功完成。**

与此同时，期间完成了 **1,689 个其他请求**。

这些成功请求中最大的 prompt 为 32,760，恰好低于 MARS 的 32,768 分级阈值。

其他调度臂的大请求最长完成间隔如下。

| 调度臂 | 超过 32,768 的请求最长完成间隔 |
|---|---:|
| CONCUR | 169.32 秒 |
| ThunderAgent | 206.06 秒 |
| Autellix | 206.17 秒 |
| Req-SJF | 242.85 秒 |
| FCFS | 281.22 秒 |
| Horizon | 390.53 秒 |
| MARS | 459.15 秒 |
| Prog-SJF | 596.14 秒 |
| **MARS-Engine** | **5,434.04 秒** |

这个数字与代码阈值、失败请求长度形成了非常强的相互印证。

### 引擎异常还是饥饿？

实际日志 `engine-mars_engine_only.log:1088`：

```text
07:19:13
Avg generation throughput: 25.5 tokens/s
Running: 10 reqs
Waiting: 47 reqs
Deferred: 44 reqs
GPU KV cache usage: 89.6%
```

第 2414 行：

```text
08:07:54
Avg generation throughput: 7.1 tokens/s
Running: 14 reqs
Waiting: 31 reqs
Deferred: 28 reqs
GPU KV cache usage: 87.0%
```

第 3035 行：

```text
08:35:14
Avg generation throughput: 20.3 tokens/s
Running: 7 reqs
Waiting: 14 reqs
Deferred: 11 reqs
GPU KV cache usage: 79.9%
```

此外：

| 指标 | MARS-Engine | MARS |
|---|---:|---:|
| 程序成功 | 33/40 | 40/40 |
| 引擎抢占 | **351** | 83 |
| 已完成大于 32,768 的请求 | 89 | 425 |
| 最长大请求完成间隔 | 5,434 s | 459 s |

MARS 在引擎以外增加了客户端 admission control：

- `cluster/ab_gate_v9.sh:85–86`
- `workloads/run_workload.py:249–252`
- `workloads/mars_admission.py:74–99`

这会改变同时进入引擎的程序数量和 KV 竞争情况，与成功率改善的方向一致。

**判定：MARS-Engine 的七次失败极有可能与最低优先级长请求饥饿、KV 竞争及高抢占有关，32,768 是最值得复现和验证的分界点。没有证据表明整台引擎发生了持续死锁。**

---

# 三、最容易被忽视的隐蔽失败雷区

下面这些问题，即使已经把 MoE 上下文扩大、SWE 估算修正、超时统一提高到 10,800 秒，也仍然值得逐一处理。

我区分了本批已实际发生的故障，以及从原始代码中确认存在但本批没有直接触发的风险。

## 3.1 风险总表

| 优先级 | 隐蔽路径 | 本批证据 | 可能后果 |
|---|---|---|---|
| P0 | 96-token Action 实际允许 4,096 输出 | 已发生 | 131K 窗口照样溢出 |
| P0 | 初始仓库上下文过大 | 已发生 | 第一轮就开始 clamp |
| P0 | 摘要请求自身超长 | 已发生 5 次 | 压缩无法完成 |
| P0 | clamp 次数不足 | 已发生边界案例 | 剩余空间可用却提前失败 |
| P0 | 单请求 3,600 秒硬超时 | 已发生 56 个程序 | 调度长尾转换成程序失败 |
| P0 | 原生第二等待队列未统一管理 | 高度可疑 | 特定类别请求饥饿 |
| P0 | MARS 最低级队列 Aging 覆盖不足 | 高度可疑 | 长 prompt 大面积超时 |
| P0 | LLM keep-alive 连接重置 | 已发生 | 整个程序被提前终止 |
| P0 | retrieval_server 连接中断 | 高度可疑 | 整个并行工作负载退出 |
| P0 | 并行子任务在程序失败后继续运行 | 代码路径及数据均有证据 | 污染后续负载和统计 |
| P0 | 结果文件不完整或追加重复 | 已发现残缺运行 | 成功率、样本数量失真 |
| P1 | JSON 合法但字段为 null 或类型错误 | 存在代码路径 | TypeError、KeyError |
| P1 | 返回 HTTP 200 但输出被截断 | 已观察到生成打满上限 | 形式成功、语义失败 |
| P1 | Admission 等待没有独立截止时间 | 存在代码路径 | 整臂无限挂起 |
| P1 | Deferred/KV 回传长期无进展 | 需要持续监控 | 引擎局部或全局停滞 |
| P1 | 只使用共同成功样本评价 | 已发生 | 幸存者偏差、低估长尾 |
| P1 | 大幅扩大模型上下文但不验证 KV 和 RoPE | 潜在风险 | 启动失败、性能下降、OOM |

---

## 3.2 隐蔽雷区一：统一 4,096 输出限制会制造完全不同的实验负载

本次实际观察到，在 6,352 个本地 `ok` 程序里：

- 有 641 个已完成 LLM 节点生成了整整 4,096 tokens。
- 其中 92 个属于结构化输出请求。
- Dense All-6 中失败的两个 SWE-8 分支还有另外 48 个生成满 4,096 的结构化请求。

`clients.py:88–98` 只记录 token usage，并直接返回：

```python
return d['choices'][0]['message']['content'] or '', node
```

没有把 `finish_reason` 写入记录，也没有对生成是否异常截断做完整性评价。

因此，即便最终程序状态为 `ok`，仍然可能存在：

- JSON 在达到长度上限时被截断。
- 模型反复生成相似字符串。
- 工具输出解析失败后使用默认行为。
- 本应极短的工作负载变成超长 decode。
- 所有调度臂的实际 GPU 工作量出现显著差别。

如果你设置统一 4,096 是为了防止调度器通过不同 `max_tokens` 获得额外任务类型信息，需要在以后正式设计中保留这个公平性考虑，并另行解决实际生成长度和上下文安全问题。

不宜直接改变某个调度臂的输出预算，否则会同时改变它承受的工作负载。

---

## 3.3 隐蔽雷区二：`--lock-trajectory` 还没有完全锁住 DAG

除了此前已经量化的模型输出差异，我在 Dense All-6 中还发现真实的第一波分支数量变化。

在 20 个 Deep Research 和 DR-Multiwave 程序中，有 4 个程序跨臂第一波宽度出现变化。

例如：

| 程序序号 | 实际观察到的 G0 宽度 |
|---|---|
| 53 | 3 或 8 |
| 56 | 3 或 7 |
| 21 | 7 或 8 |

原因位于 `workloads/agents.py:87–96`：

```python
subs = parse_json(plan, {}).get('subquestions', [])
subs = [s for s in subs if isinstance(s, str)][:cfg['max_branches']]

while len(subs) < cfg['min_branches']:
    subs.append(...)
```

第一波分支数仍然取决于模型生成的 `subquestions` 数量。

即便后续检索固定，第一波实际并发宽度也可能不同。

这会带来新的问题：

1. 同一个 `program_id` 在不同臂上的实际请求数量不同。
2. 一个调度器可能碰巧获得更轻的 DAG。
3. 分支数量变多会放大连接失败和某个子请求超时的概率。
4. 单纯比较 JCT 会混入工作负载差异。

如果下一轮的目标是严格隔离调度算法，应同步验证每个程序跨臂的 DAG 结构、请求数量、输入长度及实际输出长度分布。

---

## 3.4 隐蔽雷区三：一个分支失败以后，其他分支可能仍在使用 GPU

这是本次额外发现的严重实验方法问题。

原始代码中存在多处：

```python
await asyncio.gather(...)
```

例如：

- `workloads/agents.py:143`
- `workloads/suite_agents.py:93、162、222、245、253`

默认 `asyncio.gather()` 在一个子任务抛出异常时，会把异常传播给等待者，其他尚未完成的任务不会因此自动全部取消并收尾。

而 `run_workload.py:86–101` 捕获异常后，会继续：

- 标记程序失败。
- 释放 admission。
- 记录程序结束。
- 写入 JSONL。

这意味着程序可能已经在统计上结束，但其他分支依然在运行。

### 实际数据证据

MoE 的 495 次失败中，有 **237 个失败程序**在写入 JSONL 时仍存在额外未结束的兄弟节点。

共计 630 个这样的节点。

Dense All-6 的失败记录中还有 153 个状态为 `ok` 但没有 `end_s` 的节点。

Dense SWE 还有 3 个。

更重要的是，比较同时具有引擎日志及 JSONL 的实验后：

| 统计项 | 数量 |
|---|---:|
| 引擎记录的成功 HTTP 200 请求 | 245,782 |
| 对应 JSONL 内有完整 usage 的 LLM 节点 | 242,098 |
| 差额 | **3,684** |
| 引擎真实 HTTP 400 响应 | 16,037 |
| JSONL 可解释的 clamp 加终止 400 | 10,056 |
| 差额 | **5,981** |

这些差额不能全部精确归因于残留任务，还可能包含取消竞态和失败记录序列化时点差异。

但是它们说明，一条程序记录写盘之后，引擎实际处理的工作不一定已经完整反映在该程序 DAG 中。

**这可能直接污染其他程序的 JCT、GPU 负载、KV 使用、抢占次数和调度器估算。**

下次必须实现完整的兄弟任务取消、等待收尾，并在全部子任务终止后才记录程序完成和释放 admission。

---

## 3.5 隐蔽雷区四：服务端 HTTP 400 的真实响应体被丢失

`workloads/clients.py:69–75` 在解析 clamp 时读取响应文本：

```python
new_max = clamp_max_tokens(await r.text(), body['max_tokens'])
```

但是最终并没有将原始错误正文写入 DAG。

而且最后一次 clamp 已经达到 6 时，直接跳到 `raise_for_status()`。

最终保存的报错只剩：

```text
400, message='Bad Request', url='...'
```

因此本次能够确认所有 509 个 400 节点都进入了上下文缩减路径，却无法逐条拿到被拒绝请求的准确 token 数和服务端完整判定理由。

下一轮建议保存：

- HTTP status。
- 原始响应 `error.type`。
- 原始响应 `error.code`。
- 限长且脱敏的 `error.message`。
- 请求 ID。
- 实际完整 prompt tokens。
- 初始及最终 max_tokens。
- clamp 历史数组。
- 执行重试或压缩的具体原因。

这样后续可以直接确认一条请求究竟是输入超长、输出预算超长、参数格式错误，还是服务端拒绝其他配置。

---

## 3.6 隐蔽雷区五：retrieval_server 瞬断和 keep-alive 重置

原始实现中，LLM 与 SearchClient 共用 aiohttp Session。

`workloads/run_workload.py:241–242`：

```python
aiohttp.ClientSession(
    timeout=timeout,
    connector=aiohttp.TCPConnector(limit=0)
)
```

当前连接池没有设置总连接数量上限。

`clients.py:78–84、134–144` 的连接重试：

- 最多重试两次。
- 没有退避。
- 没有随机抖动。
- 没有独立的连接超时、读取超时和服务超时。
- 没有将每次失败详情逐一保存。

本地原始数据中额外发现了 **65 个曾重试一次、随后成功获得模型响应的节点**。

说明短暂连接异常在这套系统里确实存在，最终的两次断连失败只是重试耗尽的部分。

下一轮需要单独监控：

- LLM API Server。
- retrieval_server。
- 连接建立。
- 连接复用。
- 连接重置。
- 服务端响应中断。
- 检索服务自身资源及文件描述符。
- 重试产生的重复推理。

建议采用有界退避重试，并记录稳定请求 ID。若服务器可能已经接受原请求，还需处理重复执行和取消，避免通过无限重试改变调度器负载。

---

## 3.7 隐蔽雷区六：vLLM Deferred 是否已经发生死锁？

我专门扫描了全部 63 个引擎日志的吞吐统计。

| 统计项 | 数量 |
|---|---:|
| 吞吐状态采样 | 15,449 |
| Waiting 大于 0 的采样 | 11,120 |
| Deferred 大于 0 的采样 | 9,708 |
| Waiting 大于 0 且 Running 等于 0 的采样 | **0** |
| Waiting 大于 0 且 prompt、generation 双零的采样 | 4 |
| 连续双零吞吐的最长异常采样段 | 1 个采样周期 |

所以在有日志的这些完整实验里，暂时没有观察到持续的全局 Deferred 死锁。

但以下代码值得继续检查。

`engine_hook/prio_gate.py:193–198、666–706`：

```text
skipped_waiting
WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
WAITING_FOR_REMOTE_KVS
WAITING_FOR_STREAMING_REQ
```

这些状态具有不同的可提升条件。

其中远端 KV 异步加载存在特殊的状态迁移及异常处理要求。即便后续准备统一两条等待队列，也不能无条件移动全部阻塞请求。

真实的潜在风险包括：

- 语法构建 Future 已异常完成，却没有被正确消费。
- KV 异步加载失败后无法完成状态迁移。
- 需要处理的请求一直留在 skipped 队列。
- 调度器只观察了一条队列。
- 全部运行请求结束，但等待请求没有再被调度。
- 局部程序长时间不前进，即使全局 GPU 仍有正吞吐。

**建议同时建立全局进度监控和逐请求进度监控。**

只看 `/health`、GPU utilization 和整体吞吐，无法发现此次 Prog-SJF 和 MARS-Engine 这种局部饥饿。

---

## 3.8 隐蔽雷区七：确实找到了一条 EngineDeadError，但发生在停机阶段

MoE SWE-bench 的文件：

```text
engine-pr65283_n16.log
```

第 3458–3464 行：

```text
AsyncLLM output_handler failed.
Traceback (most recent call last):
...
vllm.v1.engine.exceptions.EngineDeadError:
EngineCore encountered an issue.
See stack trace (above) for the root cause.
```

单独搜索 `ERROR` 很容易把它当成正在运行时的引擎崩溃。

但是前置日志顺序为：

| 日志行 | 事件 |
|---:|---|
| 3439 | Running=0，Waiting=0 |
| 3440 | GET /metrics 200 OK |
| 3441 | shutdown triggered |
| 3442 | stopping engine client mode=abort |
| 3445 | 向 EngineCore 发送 SIGTERM |
| 3450 | request processing complete |
| 3458–3464 | AsyncLLM output_handler failed / EngineDeadError |

因此，这条 EngineDeadError 发生在已有计划的停机资源清理阶段。

它无法解释该臂此前的程序 HTTP 400 失败。

同理，日志中的强制终止剩余进程、resource_tracker leaked semaphore 等信息需要结合时间判断，不能看到警告就认定运行阶段发生 GPU 故障。

---

## 3.9 隐蔽雷区八：JSON 合法但字段为 null，程序依然可能崩溃

原始 `workloads/clients.py:168–175`：

```python
def parse_json(text, default):
    m = re.search(r'\{.*\}|\[.*\]', text, re.S)
    if not m:
        return default
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return default
```

它能够处理部分 JSON 语法错误，但没有验证 JSON 的内容结构。

例如：

```json
{"subquestions": null}
```

这是合法 JSON。

`workloads/agents.py:92–93`：

```python
subs = parse_json(plan, {}).get('subquestions', [])
subs = [s for s in subs if isinstance(s, str)]
```

当 `subquestions` 明确为 `null` 时，`.get()` 返回 `None`，后续遍历可能产生：

```text
TypeError: 'NoneType' object is not iterable
```

同样的缺陷还存在于：

- `workloads/agents.py:70` 的 `read` 字段。
- `workloads/agents.py:135–136` 的下一波 `subquestions` 字段。

尤其值得注意的是，`agents.py:70–73` 即便最终要使用 locked documents，也已经先遍历了模型返回的 `read` 字段。

所以开启 `--lock-trajectory` 依然可能提前触发这种异常。

其他潜在路径：

| 位置 | 风险 |
|---|---|
| `clients.py:76` | 返回非 JSON 或损坏响应体 |
| `clients.py:88–90` | `usage` 明确为 null，无法 `.get()` |
| `clients.py:98` | `choices` 空列表、缺少 `message`、返回内容结构不符 |
| `clients.py:151–165` | 检索返回缺少 `results`、`doc_id`、`text` 等字段 |
| `suite_agents.py:71–73、140–142` | 工具 JSON 内容异常 |
| `sandbox.py:84–112` | 文件、子进程、工具执行异常 |

这些属于原始代码的可达风险。本次 567 条主要失败中，没有发现它们直接导致程序失败的记录。

---

## 3.10 隐蔽雷区九：客户端 admission 可能无限等待

这也是把 HTTP 超时改成 10,800 秒后仍然无法覆盖的路径。

`run_workload.py:59–67`：

```python
if ADMISSION is not None:
    ...
    await ADMISSION.acquire(...)
```

这里的 `acquire()` 出现在工作负载异常捕获的 `try` 之前。

而 `clients.py:60–65`：

```python
if self.call_gate is not None:
    await self.call_gate.before_call(...)

t0 = time.monotonic()
```

这些等待发生在 HTTP 请求创建之前。

关联代码：

- `workloads/mars_admission.py:101–124`
- `workloads/concur_admission.py:154–179`
- `workloads/thunder_admission.py:190–232`

部分 admission 等待通过 `await fut` 实现，没有明确的独立截止时间。

如果 controller：

- 长时间读取不到 metrics；
- 后台轮询异常；
- 错误地保留 paused 程序；
- `release` 后没有正确唤醒 Future；
- 认为不能恢复任何程序；

那么即便 HTTP 超时已经提升到 10,800 秒，程序仍然可能无限等待，因为 HTTP 请求甚至尚未发出。

还可能造成预期程序记录缺失。

这条路径必须具有单独的阶段监控和活性保障。

---

## 3.11 隐蔽雷区十：残缺结果、追加写入、错误跳过已完成实验

原始 `workloads/dag_record.py:74–85`：

```python
self.f = open(path, 'a', encoding='utf-8')
```

采用追加写入模式。

而 `cluster/ab_gate_v9.sh:55–56` 和 `ab_gate_v9_a800.sh:243–245` 通过 JSONL 非空以及 after metrics 非空判断是否已经完成。

潜在后果包括：

1. 上一次运行提前终止，JSONL 保留部分程序。
2. 重跑沿用相同输出目录。
3. 新结果追加到旧结果后面。
4. 相同 `program_id` 出现重复。
5. 一个非空文件被误认为完整实验。
6. 看板分母发生变化。

本次调查中，当前 89 份已展开 JSONL 的程序数量和唯一 ID 均正常，没有发现重复 ID。

但额外压缩包中真实存在 69/72 的残缺运行，已经证明收割完整性需要单独检查。

---

## 3.12 隐蔽雷区十一：只使用共同成功样本会掩盖调度器缺陷

目前重新计算的共同成功程序数如下。

| 实验 | 每臂预期程序 | 所有已收割臂共同成功 | 保留比例 |
|---|---:|---:|---:|
| MoE All-6 主组 | 72 | 65 | 90.28% |
| MoE Suite-Mixed | 120 | 109 | 90.83% |
| MoE SWE-bench | 48 | 35 | 72.92% |
| Dense All-6 | 60 | **19** | **31.67%** |
| Dense SWE-bench | 40 | **28** | **70.00%** |
| MoE DR-Lock | 150 | 150 | 100% |

Dense All-6 最危险。

如果只在 19 个共同成功程序上比较 JCT，那么由于 Prog-SJF 的失败分布，留下的样本中：

| 工作负载 | 原始数量 | 共同成功数量 |
|---|---:|---:|
| api_agent | 10 | 8 |
| swe_loop | 10 | 5 |
| deep_research | 10 | 1 |
| dr_multiwave | 10 | **0** |
| tree_search | 10 | 4 |
| pipeline | 10 | 1 |

原本严格六类均匀混合的实验，经过成功样本筛选，已经发生严重的工作负载构成变化。

所有 DR-Multiwave 程序都从配对评价中消失。

**这会使所谓的 All-6 Uniform 主表失去原本的实验含义。**

论文中应该同时报告完成率、全部程序的截止时间结果、超时数量、配对 JCT，以及必要时的删失处理指标。

当前数据适合作为故障定位和探索性实验，尚不宜直接将有严重非对称失败的 JCT 排名写入最终论文主结论。

---

# 四、让全矩阵成功率真正达到 100% 的具体检查清单

## 4.1 第一优先级：彻底消除 509 次上下文故障

### P0-1 使用实际 tokenizer 对最终消息计数

- [ ] 使用模型自身的 tokenizer。
- [ ] 使用与服务端一致的 chat template。
- [ ] 计入 system、user、assistant、角色标记和 generation prompt。
- [ ] 计入真实工具输出。
- [ ] 计入实际模型生成长度。
- [ ] 在所有请求发送之前检查最终输入。
- [ ] 不再使用 `words × 1.33` 作为上下文安全判断的最终依据。

推荐建立统一不变量：

\[
P_{\mathrm{actual}}+M_{\mathrm{sent}}+S
\le C_{\mathrm{model}}
\]

其中：

- \(P_{\mathrm{actual}}\) 为实际格式化后的模型输入长度。
- \(M_{\mathrm{sent}}\) 为本次实际发送的最大输出预算。
- \(S\) 为经过验证的安全余量。
- \(C_{\mathrm{model}}\) 为当前服务真实配置的上下文上限。

### P0-2 不能只在 SWE 主循环中检查

以下所有请求路径都必须执行同一套预算检查：

- [ ] 首次 Plan。
- [ ] 每次 Action。
- [ ] 每次 Observation 加入后。
- [ ] Summary 压缩请求。
- [ ] 最终 Patch。
- [ ] 多分支 Patch 汇合验证。
- [ ] Deep Research 文档读取。
- [ ] 多波研究证据拼接。
- [ ] Pipeline 章节生成、审阅、最终合并。
- [ ] Tree Search 反思。
- [ ] API Agent 最终回复。
- [ ] Long Context 和子代理汇合。

### P0-3 压缩请求必须有独立的安全退路

推荐顺序：

```text
准备下一次 LLM 请求
        ↓
精确计算完整输入 token 数
        ↓
当前窗口是否可以容纳请求和输出预算？
        ↓ 否
压缩或截取历史，保留必要上下文
        ↓
检查摘要请求自身是否能发送
        ↓ 否
分块摘要，或执行确定性的本地历史裁剪
        ↓
重新格式化并计算 token 数
        ↓
预算合法后再提交给引擎
```

压缩逻辑必须保证每次恢复操作能够真正减少输入长度，并设置有限的恢复次数，避免相同超长输入反复请求。

### P0-4 专门处理模型异常长输出

- [ ] 记录 `finish_reason`。
- [ ] 记录实际生成长度和逻辑请求预算。
- [ ] 记录结构化输出是否形成完整合法 JSON。
- [ ] 对短 Action 生成打满 4,096 设置异常诊断。
- [ ] 为连续异常长输出设计有界恢复策略。
- [ ] 评估统一 `max_tokens` 的公平性需求。
- [ ] 所有调度臂应用完全一致的输出策略。

**这是解决 Dense-8B 131K 依然报 400 的必要步骤。**

### P0-5 扩大 MoE 上下文前验证模型和硬件支持

可以考虑更大的窗口，但需要检查：

- 模型原始配置。
- 实际最大位置编码支持。
- RoPE/YaRN 配置及正确性。
- 使用的 vLLM 版本。
- 单 GPU 可用 KV。
- 最长序列所需缓存。
- 并发与吞吐下降。
- 扩窗后的任务质量。

按现有 264,368-token GPU KV 总容量简单估算：

| MoE 单请求窗口 | 理论满窗口并发 |
|---|---:|
| 40,960 | 6.45× |
| 65,536 | 4.03× |
| 98,304 | 2.69× |
| 131,072 | 2.02× |

长窗口可以改善上下文容量，却也可能增加 KV 压力、长尾等待及超时。

最终配置应以模型实际支持、引擎启动验证和目标并发条件为准。

---

## 4.2 第二优先级：把调度饥饿与客户端超时分开

将超时从 3,600 秒提高到 10,800 秒是合理的诊断步骤。

但需要明确区分三种指标：

| 指标 | 用途 |
|---|---|
| 3,600 秒服务目标 | 原始对照、衡量实际长尾和服务质量 |
| 10,800 秒请求保护上限 | 防止过早取消有机会成功的长请求 |
| 独立无进展检测 | 防止真正死锁无限拖住实验 |

例如，一个请求在 5,200 秒后完成：

```text
程序执行完成状态    = ok
是否超过 3600s     = true
是否超过 10800s    = false
```

这样就能同时获得真实完成率和公平性评价。

### 必须增加的逐请求观测字段

- [ ] `program_id`
- [ ] `node_id`
- [ ] `seed_key`
- [ ] `engine_request_id`
- [ ] `admission_wait_s`
- [ ] `call_gate_wait_s`
- [ ] `http_start_s`
- [ ] `engine_enqueue_s`
- [ ] `first_scheduled_s`
- [ ] `prefill_start_s`
- [ ] `prefill_end_s`
- [ ] `first_token_s`
- [ ] `decode_end_s`
- [ ] `response_end_s`
- [ ] `waiting_queue_name`
- [ ] `deferred_reason`
- [ ] `kv_wait_s`
- [ ] `preemption_count`
- [ ] `hold_duration_s`
- [ ] `last_progress_s`
- [ ] `finish_reason`

这样下一次就可以精确区分：

| 观测结果 | 根因判断 |
|---|---|
| 从未进入 HTTP 请求 | Admission 或 call gate 阻塞 |
| 已进入引擎，长时间没有首次调度 | 等待队列饥饿 |
| 已调度，KV 或远端加载长期无进展 | KV 分配及回传问题 |
| 有 prefill 进度，但反复被抢占 | 抢占或重计算抖动 |
| 已产生首 token，但 decode 极慢 | decode 调度、KV 或模型异常长生成 |
| 模型已完成但客户端没有收到响应 | HTTP 连接或响应传输问题 |
| 所有请求全部长期无进展 | 全局引擎活性问题 |
| 特定类别请求无进展，其他请求正常 | 局部饥饿或优先级问题 |

### 建议重点复现的五组对照

| 对照实验 | 需要回答的问题 |
|---|---|
| Prog-SJF，原始参数与 10,800 秒保护上限 | 41 个程序是否最终能够完成 |
| Prog-SJF，默认队列与统一可调度等待队列 | 4,225 秒非结构化请求断档是否消失 |
| Req-SJF，原始排序与带等待补偿的排序 | 五个大首请求是否能够得到执行 |
| MARS-Engine，原始等待优先级与真正覆盖 waiting 的 Aging | 32,768 阈值饥饿是否消失 |
| Horizon，原始设置与公平性保护配置 | DR-16 是否还能出现单程序大分支饥饿 |

这些属于机制验证实验。若修改了论文基线的调度策略，需要保留原始基线并将修正版明确标为独立变体，避免在比较过程中悄悄改变算法定义。

---

## 4.3 第三优先级：连接和基础设施可靠性

- [ ] LLM 和 retrieval 分开记录连接故障。
- [ ] 为连接建立设置独立超时。
- [ ] 为服务响应设置独立超时。
- [ ] 采用有界指数退避和随机抖动。
- [ ] 出现明确 stale connection 特征时重新建立连接。
- [ ] 保存每次重试的异常类型和耗时。
- [ ] 在请求可能重复执行时采用请求 ID 去重和取消机制。
- [ ] 对 retrieval_server 执行持续健康检查。
- [ ] 检查 CPU、内存、文件描述符和 HTTP 连接数量。
- [ ] 为 Admission 的 metrics 轮询配置独立超时。
- [ ] 将基础设施故障单独计入运行有效性。

不要把所有 HTTP 400 都当作可以无条件重试的瞬时故障。确定性参数错误必须改变请求内容后才能恢复。

---

## 4.4 第四优先级：实验数据完整性

从下一批正式数据开始，每个实验臂建议至少具备以下验收条件。

| 检查项 | 建议验收目标 |
|---|---|
| 计划程序数与写入程序数 | 完全一致 |
| 唯一 program_id 数量 | 等于计划数量 |
| 重复 program_id | 0 |
| 缺失程序 | 0 |
| 损坏 JSONL 行 | 0 |
| 未分类 HTTP 400 | 0 |
| 终止性上下文溢出 | 0 |
| 未恢复连接中断 | 0 |
| 非预期未结束 DAG 节点 | 0 |
| 程序结束后残留推理任务 | 0 |
| 未解释的引擎运行期 ERROR | 0 |
| after 快照 Running | 0 |
| after 快照 Waiting | 0 |
| after 快照 Deferred | 0 |
| 共同成功样本数 | 理想情况下等于计划程序数 |
| 执行超时与 SLA 违约 | 分开保存并报告 |

还要注意，合法的 Tree Search OR-join 会主动取消落败分支。

本次本地共有 **299 个正常成功程序包含 cancelled 节点**，均对应发生了 `collapse` 的 Tree Search。

这类合法取消不能简单计为程序失败。需要检查取消原因以及是否符合 DAG 的执行语义。

---

## 4.5 下一轮最小回归测试集合

在占用全部 GPU 集群重跑全矩阵之前，建议优先复现下列已确认的高价值故障程序。

| 回归程序 | 目标 |
|---|---|
| `swe_loop-6-5a77769e5542997042120a65` | 40K、65K 代码上下文低估 |
| `swe_loop-8-5a8edb7f55429917b4a5bdeb` | 131K 连续爆长、独立分支压缩 |
| `swe_loop-52-5ac10c5e554299294b219074` | 容量边界非对称失败 |
| `swe_loop-79-5ac245015542992f1f2b3829` | Summary 请求自身溢出 |
| `swebench_verified-12-sphinx-doc__sphinx-8475` | 初始上下文几乎占满窗口 |
| `swebench_verified-41-sympy__sympy-13877` | MoE 结构化连续生成 4,096 |
| `swebench_verified-18-matplotlib__matplotlib-23299` | 微小剩余空间及 Req-SJF 首请求饥饿 |
| `swebench_verified-45-django__django-15930` | 多分支末期边界溢出 |
| `deep_research-16-5ae33cf45542990afbd1e0ea` | 七分支大 prefill 饥饿 |
| `pipeline-20-5ab2d3df554299194fa9352c` | 并发 retrieval 连接恢复 |
| `dr_multiwave-42-5a8e1027554299653c1aa15f` | 模型 HTTP 连接重置恢复 |
| `api_agent-49-5a77984d5542992a6e59df14` | 极短最终回复被长期饥饿 |
| `tree_search-18-5aba65a055429939ce03dcd2` | 区分协议执行成功和语义失败 |

单程序回归适合验证上下文安全、JSON 和异常恢复。饥饿问题必须恢复原有到达分布、并发背景和 KV 压力才能有效复现。

---

# 附录 A：MoE 全部 495 条失败的逐臂数字核对表

为避免正文被数百个数字打断，逐臂完整明细放在这里。以下表格覆盖全部 495 条 MoE 主目录失败。

每个单元格的格式为：

```text
失败分支上次成功prompt(全程序最后完成prompt) / 累计clamp次数 / 发生clamp的节点数
```

括号只在两个 prompt 不同时出现。

例如 `40869(37409)/25/13` 表示失败分支上一次成功 prompt 为 40,869，而全程序按结束时间排序的最后一个成功 LLM 属于另一条分支，prompt 为 37,409。该程序累计缩减 25 次，共涉及 13 个 LLM 节点。

我专门检查了这个差异。495 条 MoE 失败中，有 **89 条**的两个 prompt 来源于不同节点。如果直接取最后一个 LLM 节点，很容易误以为某些程序明明只有 20K 或 30K 就触发了 40K 的上限。

全部表格中的失败记录均满足：

- 成功压缩事件为 0。
- 最终失败请求 clamp 为 6。
- 最终发送预算为 64。
- 异常为 `ClientResponseError 400`。

`—` 表示该臂成功完成。程序序号对应正文列出的完整 `program_id`。

### 列名缩写

| 缩写 | 实际文件名 |
|---|---|
| F | `fcfs.jsonl` |
| R | `req_sjf.jsonl` |
| P | `v8_ord.jsonl` |
| A | `autellix_nopreempt.jsonl` |
| E | `mars_engine_only.jsonl` |
| M | `mars.jsonl` |
| C | `concur.jsonl` |
| T | `thunderagent.jsonl` |
| H | `v8.jsonl` |
| B | `pr65283_n16.jsonl` |
| G | `req_gate_ord_resid.jsonl` |
| S | `v8_sprint2.jsonl` |

<details>
<summary><strong>A1. MoE All-6 主组，83 条失败</strong></summary>

```text
ID  F                 R                   P                   A                   E                   M
6   40487/13/3        40409/12/3          40444/12/3          40458/13/3          40521/13/3          40379/12/3
8   40580/32/21       40752/32/16         40729/33/17         40592/29/15         40869(37409)/25/13  40495/21/9
22  39700/18/10       39716(30298)/19/11  40645(30519)/21/10  40241/26/13         40645/28/14         39463/24/11
27  40669/16/7        40008(29632)/16/7   40265(26626)/16/7   40384/15/6          40888(31579)/20/7   40657(30040)/15/6
36  40781/31/16       40113/28/14         40182/14/6          40739/20/10         40401/22/10         40100/15/7
52  39982/18/9        39717/12/6          —                   40649/18/7          40707/21/8          40352/21/9
66  40735/26/8        40713/23/8          40079/15/7          40865/26/8          40717/31/11         40666/20/7

ID  C                 T                   H                   B                   G                   S
6   40246/12/3        40462/13/3          40203/12/3          40337/12/3          40267/12/3          40279/12/3
8   40544/26/16       40443/27/17         39879(37742)/24/17  40517/25/15         40465/24/14         40567/24/14
22  40657/23/11       40257(38072)/19/8   39666(30040)/18/10  39728(40565)/26/13  39482/24/12         40672/18/7
27  40754/19/8        40010/16/7          40821(21799)/18/7   40243(22022)/16/7   40591(35486)/17/7   40341/16/7
36  40143/20/10       39950(36309)/11/4   40694/36/15         39851/20/10         40408/24/12         40537(36891)/34/16
52  39931/12/6        39871/17/9          40167/13/6          40562/17/6          39903/12/6          40640/18/7
66  40813/26/8        40628/24/8          40763/31/11         40768/31/11         40635/20/7          40729/22/8
```

合计 83 次失败，累计 clamp 1,683 次，涉及 744 个 LLM 节点。

</details>

<details>
<summary><strong>A2. MoE All-6 nooff，62 条失败</strong></summary>

```text
ID  F                 R                   P                   A                   E
6   40358/12/3        40093/12/3          40377/12/3          40075/12/3          40206/12/3
8   40490/22/12       40850/36/18         40363/31/22         40673(38312)/28/18  40590/27/13
22  39543/11/5        39548/21/11         39715/22/14         39707/18/10         39541/31/18
27  40115/17/8        40086/15/6          39964/15/6          40338/16/7          40412/24/13
36  40787/35/20       40590(38777)/21/12  40405/33/19         40596/31/18         40638/29/19
52  40668/20/8        39827/17/9          40203/14/6          39832/12/6          39936/17/9
66  40800/23/8        40893/27/8          40769/21/7          40844/25/8          40844/25/8

ID  M                   C                   T                   H
6   40385/12/3          40186/12/3          40152/12/3          40262/12/3
8   40546/27/17         40619(35240)/31/17  40265/22/12         39866/24/17
22  40004/36/19         39690(29897)/18/10  39552(33889)/11/5   39699/20/12
27  40625(38747)/21/11  39948/16/7          40835/20/8          40803(31506)/18/6
36  40549/20/10         40773/22/10         39804/27/18         40098(36469)/13/5
52  —                   39941/13/6          40218/14/6          40725/19/7
66  40868/26/8          40100/15/7          40746/31/11         40672/20/7
```

合计 62 次失败，累计 clamp 1,276 次，涉及 609 个 LLM 节点。

</details>

<details>
<summary><strong>A3. MoE All-6 r008，49 条失败</strong></summary>

```text
ID  F                   R             P             A                   C                   T             H
6   40381/12/3          40238/12/3    40279/12/3    40518/13/3          40366/12/3          40351/12/3    40538/13/3
8   40858/33/19         40789/29/18   40558/28/14   40651/25/15         40695/34/19         40594/30/16   40573(38835)/30/19
22  39678/18/10         39691/18/10   40649/23/11   40640/23/11         40656(30597)/23/11  39685/18/10   40646(37917)/21/10
27  40467(32191)/18/8   40152/17/8    40869/22/9    40339/16/7          40691/17/7          40038/16/7    40193(31212)/16/7
36  40354/16/8          39885/25/14   40266/19/10   40843(37220)/26/14  40333(37348)/18/10  40500/25/11   40600(39682)/27/14
52  40627/19/8          39621/12/6    40458/18/7    40844/18/7          39533/12/6          40549/17/6    40597/17/6
66  40861/25/9          40864/26/9    40841/24/8    40704/30/11         40107/15/7          40770/22/8    40791/23/8
```

合计 49 次失败，累计 clamp 995 次，涉及 454 个 LLM 节点。

</details>

<details>
<summary><strong>A4. MoE All-6 r014，49 条失败</strong></summary>

```text
ID  F             R                   P                   A                   C                   T             H
6   40610/15/4    40397/12/3          40387/12/3          40518/13/3          40247/12/3          40525/13/3    40419/12/3
8   40680/31/16   40706(39686)/34/22  40870/31/17         40351(34378)/26/16  40484(32668)/26/16  40775/29/18   40669/32/17
22  40662/20/9    40645/25/13         40650(35916)/19/8   39909(36824)/34/17  39715(31911)/18/10  40656/18/7    39684(35859)/25/13
27  40882/21/8    40225/15/6          40211(26768)/15/6   40167/15/6          40572(31416)/17/7   40592/16/6    40086(20960)/15/6
36  40213/14/6    40434(38420)/20/12  40852/41/20         40491(40747)/35/16  39872(39972)/28/16  40829/19/6    40439(36006)/25/13
52  39630/16/8    40710/19/7          40605/17/6          40066/13/6          39941/13/6          39876/17/9    40845/21/8
66  40878/21/8    40744/22/7          40619/30/11         40301/16/7          40732/22/8          40620/20/7    40659/20/7
```

合计 49 次失败，累计 clamp 1,020 次，涉及 460 个 LLM 节点。

</details>

<details>
<summary><strong>A5. MoE Suite-Mixed，132 条失败</strong></summary>

```text
ID   F                   R                   P                   A                   E                   M
7    40004/17/9          40497/19/9          40387/15/7          40207/18/9          40186/18/9          40118/17/9
20   40879(32572)/26/13  40894/33/14         39955/23/12         40481/26/13         40713/28/14         40800/28/14
22   40216/15/6          40696/17/7          40556/17/7          40720/22/8          39996/14/6          40167/15/6
24   40484/23/13         40814/23/12         40770/23/12         40187/20/11         40862/24/12         40699/22/12
30   40362/25/14         40458(26592)/25/11  40499/25/11         40285/35/16         39821/18/9          40212/31/15
47   40734(30685)/21/8   40571/17/7          40797/24/11         40068/28/14         40579/44/27         40110(39128)/21/10
54   40644/20/10         39700/19/9          40375/23/10         40684/21/10         40502/24/9          40509/24/10
69   40134/31/14         40202/21/11         39766(38129)/25/13  39846/20/11         39862(37167)/17/9   39877(39027)/20/10
79   40650/30/12         40558/17/6          40831/18/7          40163(32518)/14/6   40621/30/12         40805/30/13
108  40583/20/10         40234/22/10         40355/22/10         40056/19/10         40638/29/11         40733/21/10
109  40508(39764)/31/17  39981/35/20         40037(40034)/35/19  40440(32909)/45/24  40129/34/20         40295/61/30

ID   C                   T                   H                   B                   G                   S
7    40184/18/9          40101/17/9          40678/17/8          40719/18/8          40098/17/9          40358/18/9
20   39924/20/12         40516/25/12         40785/31/14         39935/20/12         40575/25/12         40114/21/12
22   39991/14/6          40726/22/8          40011/15/6          40797/18/7          40028/15/6          40132/16/6
24   40692/21/11         39994/23/12         40343/21/12         39844/20/11         40342/21/12         39794/19/11
30   39883/15/8          40342(34573)/20/9   40113/21/10         39916(26572)/12/5   40457(37122)/26/12  40507/27/14
47   40885(39285)/31/13  40617/20/8          40118(32926)/16/6   40895(32127)/24/9   39859/22/11         40863/23/9
54   40718/27/10         40859/24/10         40773/29/10         40735/23/11         40482/24/10         40641/25/10
69   40055(35384)/16/7   40384(40467)/29/15  40466/31/13         40155/19/10         40879(39307)/31/15  39844(38683)/21/11
79   40369/14/6          40731(40631)/29/13  40593(30953)/17/6   40724(28702)/18/7   40895/22/8          40271/14/6
108  40477/20/10         40215/22/10         40822/21/10         39980/17/9          40295/22/10         40038/17/9
109  40480(28663)/34/19  40376/40/21         40724(31628)/52/25  40680(32774)/48/21  40661(28682)/45/22  40775/49/24
```

合计 132 次失败，累计 clamp 3,124 次，涉及 1,486 个 LLM 节点。

</details>

<details>
<summary><strong>A6. MoE SWE-bench Verified，120 条失败</strong></summary>

```text
ID  F                   R                   P                   A                   E                   M
0   39988/13/5          40084/13/5          40761/19/6          40723/19/6          40411/16/6          40697/18/6
1   40314/16/6          40313/16/6          40868/20/7          40044/16/6          40338/16/6          40687/18/7
4   40026/14/6          40888/20/7          40498/16/6          40757/18/6          40091/14/6          40280/15/6
12  40112/18/5          40114/18/5          40204/18/5          40110/18/5          40112/18/5          40115/18/5
18  —                   —                   —                   40870/16/5          40129/12/4          —
23  39881/14/6          40531/20/7          40833/19/6          40661/20/7          40252/18/7          40714/22/7
24  38004/11/5          37984(36827)/11/5   38094/12/6          39807(36879)/14/7   40401/15/7          40460/16/7
28  40856/25/9          40812/23/9          40880/22/10         40115/17/9          40564/20/9          40256/17/9
37  —                   —                   —                   —                   —                   —
39  40505(40864)/28/9   39530(40502)/28/9   40522(40891)/28/9   40502(39530)/36/11  40458(40829)/29/10  40525(39553)/28/9
41  39151/8/2           39156/8/2           39217/8/2           40737/15/3          39244/8/2           39154/8/2
44  —                   —                   —                   —                   —                   —
45  40829/20/9          —                   40878/21/9          —                   40056/18/8          —

ID  C                   T                   H                   B                   G                   S
0   40816/20/6          40829/20/6          40728/19/6          39775/11/5          40866/21/6          40013/13/5
1   40852/20/7          39918/14/6          39932/14/6          39969/15/6          40435/16/6          40179/16/6
4   40153/15/6          40716/18/6          40285/15/6          40501/16/6          40150/15/6          40063/14/6
12  40102/18/5          40233/18/5          40127/18/5          40102/18/5          40110/18/5          40114/18/5
18  39941/11/4          —                   39872/10/4          —                   40019/12/4          —
23  40814/18/7          40431/18/7          40785/23/7          40442/18/7          39883/14/6          40096/15/6
24  37994(32280)/11/5   38044(35960)/12/6   38024(35943)/12/6   38045/11/5          38073/13/7          38022/12/6
28  40849/24/9          40401/18/9          40192/17/9          40633/21/9          40780/20/9          39945/18/9
37  —                   —                   —                   —                   —                   40213/22/9
39  40865(39458)/47/13  40502(39530)/28/9   39530(40508)/28/9   40502(40864)/39/13  40887/30/10         39553/30/10
41  39117/8/2           39186/8/2           39147/8/2           39093/8/2           39154/8/2           39175/8/2
44  —                   40849/19/7          —                   —                   —                   —
45  40769/24/10         —                   40790/22/9          —                   —                   —
```

合计 120 次失败，累计 clamp 2,105 次，涉及 765 个 LLM 节点。

</details>

---

# 最终结论

回到你最初、也是最核心的那个问题。

**为什么现在的实验成功率不到 100%？**

因为目前这批 V9 实验同时存在三个层次的问题。

第一，**实验框架的上下文管理存在系统性缺陷**。它解释了主要取证集合里 509/567，即 89.77% 的失败。仅凭词数估算代码 token、统一将输出预算提升到 4,096、压缩触发位置过晚、摘要请求缺乏安全保障，这几个问题共同造成了 MoE、70B，甚至 131K Dense 模型的失败。它们都应该修复。

第二，**部分调度器确实暴露出了严重的长尾公平性问题**。Prog-SJF 连续 4,225 秒没有非结构化请求成功完成，MARS-Engine 连续 5,434 秒没有超过 32,768 tokens 的请求成功完成，Req-SJF 恰好让拥塞阶段最大的五个初始请求全部超时。这些现象非常值得进一步研究。Horizon 自己也存在一例大并行程序超时，必须用同样严格的标准处理。

第三，**客户端与基础设施的故障恢复机制还不够完善**。毫秒级断连就能终止一个已经执行数百秒甚至数千秒的程序，失败子任务还可能继续占用 GPU，部分错误响应和请求时间信息没有保存，导致事后无法完全还原服务端状态。

我对下一轮正式实验的建议可以归纳为以下验收目标。

> **框架导致的确定性失败归零，基础设施故障得到可追踪的有界恢复，所有调度臂尽可能完整执行相同的程序集合。对于真实的调度饥饿和截止时间违约，独立记录、完整报告，并保留其对系统性能评价的影响。**

当这些工作完成以后，对于有限、合法、能够在模型窗口内安全执行的工作负载，在引擎和外部服务健康、调度仍有进展保证且允许充分完成时间的条件下，**整个矩阵达到 100% 程序执行完成率是合理且应该追求的目标。**

但只做“扩大 MoE 上下文、修正 SWE 压缩、超时改成 10,800 秒”这三项，目前还不足以保证 100%。

本次调查没有运行任何修复、没有重跑实验，也没有改动源码或结果文件。以上判断全部来自原始快照及已经产生的实验数据。