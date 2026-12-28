# v9 核心代码深度只读审计报告

**审计目录**　`D:\cs研究\experiments\branching_workloads_20261210`

**审计范围**　用户指定的全部 20 个文件，以及与实验结论直接相关的 DAG 记录、离线估计器回放、结果汇总、实验队列和既有测试代码。下文除特别标注的绝对路径外，所有文件路径均相对于上述审计目录。

**审计方式**　源码逐段审查、公开上游实现与论文公式比对、内存单元测试、独立数学计算交叉验证、确定性反例构造。全程未创建、修改或删除任何文件，未访问受保护文件。

---

# 一、总体审计结论（是否存在阻断投稿的 P0 代码错误）

## 结论：存在 P0 级错误

确认存在 **2 项直接影响实验有效性的 P0 级硬错误**，以及多项影响线上调度行为、外部基线还原正确性及实验结果可信度的 P1 级错误。

两项 P0 分别涉及以下问题。

1. **Module 4 的离线在线估计器回放存在明确的未来信息泄漏和跨程序时间轴错误。** 当前实现无法有效证明各估计器在真实在线调度过程中的预测误差差异。
2. **`--lock-trajectory` 无法保证跨实验臂具有相同的工作负载 DAG。** 已通过确定性反例验证，同一程序、同一随机种子，仅改变模型返回内容，就能显著改变请求总数。

其中，第二项直接关系到主实验所依赖的严格配对公平性。

### 核心审计结果汇总

| 审查对象 | 结论 | 最高等级 |
|---|---|---|
| 右删失 Kaplan–Meier 生存函数 | 已拟合状态下的公式正确，首次拟合前及纯删失桶处理存在错误 | P1 |
| Pareto 尾积分与均值残差 | 正常参数范围内未发现公式错误 | — |
| 桶键与层级退避 | 键构造正确，纯删失细桶可能被跳过 | P2 |
| \(W_P\) 及 Horizon 交换公式 | 公式本身正确，输入工作量、队列覆盖以及 `NaN` 处理存在错误 | P1 |
| `v8_point / v8_nocensor / v8_flatkm` | 主脚本开关正确，存在未拟合状态错误及离线评估泄漏 | P0 |
| `req_sjf / v8_ord` | 分组开关正确，结构化请求绕过等待排序 | P1 |
| `autellix_nopreempt` | 服务量更新基本符合算法，等待计时和队内顺序有偏差 | P2 |
| `mars / mars_engine_only` | 引擎窗口、反馈降级、抢占恢复与上游存在实质差异 | P1 |
| `concur` | AIMD 主公式正确，旧命中率可能被重复用于缩窗 | P2 |
| `thunderagent` | 容量公式、暂停目标和恢复顺序与论文不符 | P1 |
| `pr65283_n16` | Holder 判定、等待保护和前缀命中处理与上游 PR 不符 | P1 |
| `req_gate_ord_resid` | 残差开关正确，存在队列覆盖和校准参数不一致 | P1 |
| `v8_sprint2` | 保守交换条件正确，继承公共调度路径问题 | P1 |
| 工作负载锁轨迹 | 同种子可以产生不同的 DAG 和请求数量 | P0 |
| 超长、超时、异常清理 | 存在可避免的失败及失败后残留请求 | P1 |
| A/B 脚本与结果汇总 | 存在跨次结果混写、错误完成判断和配置复用 | P1 |

### 验证证据及边界

本次只读验证共完成以下检查。

| 验证项目 | 结果 |
|---|---:|
| 用户指定的 `test_v9_baselines_and_workloads.py` | 5 项通过 |
| 既有 Module 4 估计器测试 | 6 项通过 |
| 既有核心模块只读测试 | 102 项通过，3 项因本机缺少 vLLM 跳过 |
| 独立 KM、生存函数、尾积分及条件概率交叉验证 | 3,000 组通过 |
| Horizon / Sprint2 独立交换判定交叉验证 | 10,000 组通过 |
| 对公开 vLLM 0.30.0 的 `mars.patch_source` 锚点检查 | 5 个锚点均唯一命中，内存编译通过 |

**证据边界**　当前目录中没有足以逐臂核实上述问题发生频率的完整 v9 真实 GPU 实验记录。本报告中的反例数值均来自内存构造验证，不能直接解释为真实 GPU 性能损失百分比。未验证的影响方向、真实发生比例和历史实验受污染程度均不作推断。

---

# 二、P0 级确凿硬错误

## P0-01　Module 4 离线回放使用错误的全局时间轴，并利用未来输出信息构造右删失观测

**涉及文件及位置**

- `analysis/estimator_audit.py:41–68` — `load_calls`
- `analysis/estimator_audit.py:71–85,104–131` — `replay_trace`
- `workloads/dag_record.py:36–43,65–85` — `ProgramRecord.now`、`to_json`、`JsonlWriter.write`
- `workloads/run_workload.py:53–57,101` — `one`
- `workloads/clients.py:38–40,60–64,88–91` — `LLMClient.chat`

### 错误 A：把程序内部相对时间当作跨程序全局时间

`ProgramRecord.now()` 明确返回相对于当前程序创建时间的时间差。

```python
def now(self) -> float:
    return time.monotonic() - self.arrival
```

实际程序到达实验系统的时间另外保存为：

```python
obj['arrival_abs_s'] = arrival_abs
```

但 `estimator_audit.py:59–67` 加载调用时直接使用：

```python
"start_s": float(s_t),
"end_s": float(e_t),
```

随后跨程序统一排序，全程没有加上 `arrival_abs_s`。

因此，真实实验中晚到达的程序，其已完成输出长度可以提前进入早到达程序的估计器训练集。

**确定性反例**

构造程序 A 在全局第 5 秒开始、第 7 秒完成。另构造 20 个程序，在全局第 61–80 秒依次到达，各自第一条调用持续 1 秒。

| 回放方式 | 程序 A 被评估时可见的完成样本 | 程序 A 的有效探针数量 |
|---|---:|---:|
| 当前代码 | 20 个实际来自未来的样本 | 3 |
| 按真实全局时间回放 | 0 个 | 0 |

当前代码还会让这些未来完成样本提前满足 `warmup_n = 20`。

### 错误 B：通过尚未完成请求的最终长度和结束时间推算当前 decode 年龄

`estimator_audit.py:79–81,108,119–127` 使用：

```python
t_a = c["start_s"] + dur * (a / max(1, c["out"]))
```

以及：

```python
est_age = int(min(
    y - 1,
    max(0, (t - st) / (et - st) * y)
))
```

这里的 `y` 和 `et` 分别是请求的最终输出长度和真实完成时间，在线调度器在时刻 `t` 均不知道。

同时，客户端记录的调用区间包含等待、准入暂停、prefill、decode 和可能发生的重试。当前实现将整个区间按最终输出长度匀速插值。

例如，一条最终输出 1,000 tokens、总延迟 100 秒、其中前 80 秒都在排队或 prefill 的请求，回放到第 50 秒时会产生约 500 tokens 的虚构 decode 年龄。真实引擎此时完全可能尚未输出第一个 token。

这些构造出来的年龄随后进入：

```python
pools.set_inflight(inflight)
pools.fit()
```

直接改变其他请求的预测值。

### 对实验结论的实际影响

- `km` 和 `flatkm` 接受了利用未来完成信息构造的右删失样本。
- `nocensor` 和 `point` 不接受相同的删失输入，导致消融对照受到不对称影响。
- warmup、历史完成分布、活跃请求集合及各年龄段的误差统计全部可能发生变化。
- MAE、signed bias、长尾 MAE、严重低估比例均无法按当前实现解释为真实在线估计器误差。

**裁定：P0。** 直接阻断基于该脚本得出的 Module 4 在线预测准确性及右删失收益结论。

本项确认的数据泄漏发生在离线分析链路。未发现同样的未来输出信息被直接传入真实线上 Horizon 调度器。

---

## P0-02　`--lock-trajectory` 未锁定实际 DAG，跨臂严格配对保证失效

**涉及文件及位置**

- `workloads/agents.py:44–48,87–100,122–145` — `locked`、`deep_research`
- `workloads/suite_agents.py:67,80–87,136,149–156,308–317`
- `workloads/run_workload.py:30–49,278–297,391–408`
- `cluster/queue_v9_a800_v2.sh:18,70–73`
- `cluster/queue_v9_asus04_moe.sh:8,17–23`
- `analysis/full_report.py:65–73`

### 错误 A：Deep Research 第一波分支宽度仍由 LLM 输出决定

`agents.py:91–95` 的核心代码为：

```python
subs = parse_json(plan, {}).get('subquestions', [])
subs = [s for s in subs if isinstance(s, str)][:cfg['max_branches']]
while len(subs) < cfg['min_branches']:
    subs.append(...)
```

`locked(rec)` 并未参与第一波宽度的确定。

v9 默认配置如下。

| 工作负载 | 最小分支数 | 最大分支数 |
|---|---:|---:|
| `deep_research` | 3 | 8 |
| `dr_multiwave` | 4 | 8 |

后续波次的 `width` 有独立种子，第一波仍然取决于模型返回的有效子问题数量。

第一波分支数量变化还会改变共享 `rng` 的消费次数，使后续分支的轮数和文档长度继续漂移。

**确定性反例**

保持程序 ID、问题、随机种子 61、锁轨迹开关及其余配置一致，仅改变规划器返回的子问题数量。

| 工作负载 | 规划器返回 3 项 | 规划器返回 8 项 |
|---|---:|---:|
| `deep_research` | 24 次 LLM 调用 | 58 次 LLM 调用 |
| `dr_multiwave` | 71 次 LLM 调用 | 95 次 LLM 调用 |

两组均开启 `--lock-trajectory`。

这已经构成了对“同种子锁定 DAG”这一程序契约的直接反例。

### 错误 B：SWE 的上下文压缩次数仍受生成文本长度控制

`workloads/suite_agents.py:67,80–87` 中：

```python
est = words(base) + 160
```

其中 `base` 包含模型实际生成的 `plan`。压缩完成后又执行：

```python
last, prev, est = s_node, s_node['node_id'], words(msgs)
```

此时 `msgs` 包含实际生成的摘要。

因此，即使工具行为、工具输出、轮数完全一致，摘要长度仍然可能改变下一次压缩触发时机。

`swebench_verified` 在第 136、149–156 行存在同一问题。

**确定性反例**

固定单分支、54 轮、9,000 词仓库上下文、每轮 400 词工具观察，仅改变生成摘要长度。

| 摘要长度 | 压缩触发轮次，从 0 开始 | LLM 调用数 |
|---|---|---:|
| 10 词 | `[26]` | 57 |
| 150 词 | `[26, 53]` | 58 |

增加的调用还会使后续同分支调用的 `stable_key` 序号发生偏移。

### 错误 C：配对分析没有检测上述 DAG 差异

`analysis/full_report.py:66–73` 仅按共同成功的 `program_id` 取交集并计算 JCT。

没有核对以下项目。

- 实际 fork 宽度。
- LLM 调用数和工具调用数。
- 上下文压缩次数。
- 每个分支的请求序列。

既有锁轨迹测试也未覆盖默认宽度区间。

`D:\cs研究\tests\branching_workloads_20261210\test_branching_workloads.py:712–720,1152–1157` 将 `min_branches` 和 `max_branches` 同时设为 4，因此恰好绕开了第一波宽度错误。

### 对实验结论的实际影响

相同 `program_id` 下，各臂可能执行不同数量的请求、不同规模的 fork-join 和不同数量的上下文压缩。由此产生的 JCT 差异同时包含调度差异及实际工作量差异。

在开放到达负载下，一个程序的额外分支还会改变其他程序的排队压力，因此影响可以扩散到整个实验臂。

**裁定：P0。** 当前实现不能支持“各臂执行严格相同 DAG 的配对实验”这一保证。实际已完成的某组实验是否发生漂移，仍需其逐臂记录才能确定。

`tree_search` 的 OR-join 会根据实际完成顺序取消失败分支，这符合其运行语义。本项没有将正常的 OR-join 取消行为列为错误。

---

# 三、P1 级明显错误或基线公平性/实现偏差

## P1-01　默认 Horizon、Req-SJF、Prog-SJF 和 ReqGate 均漏掉结构化请求的等待队列

**涉及文件及位置**

- `engine_hook/prio_gate.py:193–198,324–350,361–367,445–460,666–710`
- `workloads/clients.py:48–49`
- `workloads/suite_agents.py:331–333`
- `workloads/agents.py:239–251`
- `cluster/ab_gate_v9.sh:63–81,92`
- `cluster/ab_gate_v9_backoff.sh:133–154`
- `cluster/ab_gate_v9_a800.sh:256–277,290–296`

**触发机理**

客户端的结构化生成使用：

```python
body['response_format'] = {'type': 'json_object'}
```

对照公开的 vLLM 0.30.0 源码：

- [request.py 第 114–115 行](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/request.py#L114-L115)
- [scheduler.py 第 2304–2327 行](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/core/sched/scheduler.py#L2304-L2327)
- [scheduler.py 第 867–884 行](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/core/sched/scheduler.py#L867-L884)

结构化请求初始进入 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`，被放入 `skipped_waiting`。

FCFS 模式选择队列的规则是：

```python
return self.skipped_waiting or self.waiting or None
```

结构化请求在 grammar 就绪后可以直接从 `skipped_waiting` 准入，无须重新经过普通 `waiting`。

而默认 Horizon 使用：

```python
wait = [self._v8_view(r, True) for r in self.waiting]
```

排序和移除 gated 请求也都只操作 `self.waiting`。

v9 三个主脚本默认配置均为 `ALLW=0`，仅 `v8_all` 显式启用合并队列。

**已验证反例**

构造一条 20,000-token 的就绪结构化等待请求和一条 300-token 的普通等待请求。默认双队列下，长结构化请求优先；启用统一队列后，次序反转。

**实际影响**

| 实验臂 | 受到的影响 |
|---|---|
| `req_sjf` | 结构化等待请求不受请求级 SJF 排序 |
| `v8_ord` | 结构化等待请求不受程序级 SJF 排序 |
| `v8` | 结构化等待请求绕过 Horizon 的等待门控 |
| `v8_point / nocensor / flatkm` | 继承相同覆盖缺失 |
| `v8_sprint2` | 继承相同覆盖缺失 |
| `req_gate_ord_resid` | 结构化等待请求绕过请求级排序及等待门控 |

此外，未进入 `wait` 的程序兄弟请求也没有计入当前程序的 \(W_P\)。

在 `tool_caller` 等全部使用结构化输出的工作负载上，两种 SJF 的首次等待排序可以完全不生效。已经进入 `running` 的分块 prefill 仍可能受到门控。

该机制在项目自身 `README.md:1214–1226` 中已有记录，但 v9 默认主实验仍使用未统一的队列。

**裁定：P1。** 直接影响对 SJF 基线和 Horizon 门控覆盖范围的解释。不能据此把默认臂的实验结果解释为全队列 SJF 或全队列 Horizon。

---

## P1-02　`ResidualPools` 在首次拟合前返回 `NaN`，导致错误的 \(W_P\) 和门控判定

**涉及文件及位置**

- `engine_hook/v8_core.py:70–72,83–96,153–161,211–231,276–287`
- `engine_hook/prio_gate.py:218–228,461–464,502–512,644–654`
- `analysis/estimator_audit.py:119–150`

**触发机理**

`Residual.add()` 仅更新 `ev` 并设置 `_dirty`。

```python
self.ev.append(max(0, int(y)))
self._dirty = True
```

`n` 属性立即返回新的样本数量，但 `_evs`、`_t` 和 `_median` 只有在 `fit()` 后才更新。

因此出现以下不一致。

1. 新桶已经拥有 `n > 0`。
2. 全局退避或者 `point` 的样本数判定选中了该桶。
3. 桶尚未完成第一次拟合。
4. `mean_residual()` 返回 `float('nan')`。

外层代码：

```python
return max(p.mean_residual(a), 1.0)
```

无法修复 `NaN`。

随后：

```python
dec[u] = max(dec.get(u, 0.0), r)
```

又可能将 `NaN` 静默吞为零，而传给 `gate_decision` 的 `remaining_out` 仍为 `NaN`。

**内存验证**

构造 5 条完成长度均为 60 tokens 的观测，decode 年龄为 55，另一条 prefill 为 500 tokens，`s_per_tok=0.001`，`step_s=0.01`。

| 估计器状态 | Decode 程序 \(W_D\) | Prefill 程序 \(W_F\) | 门控结果 |
|---|---:|---:|---|
| KM 首次拟合前 | 0 | 0.50 | 不暂停 |
| KM 首次拟合后 | 0.15 | 1.20 | 暂停 |
| Point 首次拟合前 | 0 | 0.50 | 不暂停 |
| Point 首次拟合后 | 0.05 | 1.10 | 暂停 |

四种估计器均已复现首次拟合前的 `NaN`。

其中 `v8_point` 更容易在运行中再次触发该问题，因为它使用实时 `p.n` 判断是否达到细桶门槛，新桶可能在同一个 refit 周期内累计到 5 条完成记录。

离线回放中也已构造出 `point` 的 MAE 和 bias 同时变成 `NaN` 的反例。

**实际影响**

- 冷启动期间的 Horizon 交换判断可能错误。
- `v8_point` 可能受到额外的运行中未拟合桶错误。
- `v8_refit5.0` 等长重拟合周期可能放大这一时间窗口。
- 离线消融误差统计可能整体变成无效数值。

**裁定：P1。** 确凿的估计器状态同步错误。

---

## P1-03　剩余 prefill 工作量被不正确地截断，抢占恢复时还会误判为 decode

**涉及文件及位置**

- `engine_hook/prio_gate.py:161–167` — `remaining_prefill`
- `engine_hook/prio_gate.py:298–306,437–451`
- `workloads/run_workload.py:154–166,188–202`
- `workloads/dag_record.py:56–63`
- `analysis/estimator_audit.py:56–58`

### 错误 A：将历史新增词数估算当成实际未缓存 token 的上界

当前计算为：

```python
rem = max(0, num_prompt - max(num_computed, cached_hit))
if new_tokens_hint is not None:
    rem = min(rem, max(0, int(new_tokens_hint)))
```

客户端的 `new_tokens_hint` 来源于当前消息与 `prefix_of` 历史消息的公共前缀，乘以固定的 `1.33` 词数系数。

该提示无法证明对应 KV 仍然驻留在 GPU 或 CPU，更无法证明引擎已经命中这些 KV。

**已验证反例**

| 条件 | 实际待计算 prefill | 当前代码结果 |
|---|---:|---:|
| Prompt 10,100，缓存全部丢失，新增提示 99 | 10,100 | 99 |
| 同一请求已经计算 8,192 tokens，仍需继续分块 | 1,908 | 99 |

即使关闭 CPU offload，或者请求已经进入 running，仍然执行相同的 `min()`。

这直接影响：

\[
W_P=
\sum_{r\in P}R_r^{\mathrm{prefill}}s_p
+\max_{r\in P}m(a_r)t_d
\]

以及：

\[
T_p=R_v^{\mathrm{prefill}}s_p
\]

两处核心输入。

### 错误 B：抢占恢复时忽略已经生成、但需要重新计算的输出 token

当前代码只使用：

```python
req.num_prompt_tokens
```

vLLM 0.30.0 在抢占后将 `num_computed_tokens` 重置为零，并在重新调度时明确使用 `request.num_tokens` 计算恢复工作量。

上游依据：

- [scheduler.py 第 1036–1040 行](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/core/sched/scheduler.py#L1036-L1040)
- [scheduler.py 第 1495–1517 行](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/core/sched/scheduler.py#L1495-L1517)

例如，原 prompt 为 1,000 tokens，已经输出 500 tokens，抢占恢复后计算到 1,000 tokens。

当前代码判断 `remaining_prefill=0`，将其归入 decode。引擎实际还有约 500 个历史输出 token 需要恢复计算。

### 实际影响

- `req_sjf`、`v8_ord` 的排序工作量可能严重低估。
- Horizon 可能错误地放行实际很重的 cache-miss prefill。
- 抢占恢复请求可能作为 decoder 参与交换和右删失统计。
- 在 `OFFLOAD=""`、高 KV 压力及长上下文实验中，错误恰好更容易触发。

另有一个公平性边界：`req_sjf` 虽然没有收到 `program_id`，但仍然接收由程序历史 `prefix_of` 推导的 `aiolos_new_tokens`。该信息属于已发生的历史信息，未发现未来 oracle，但它并非完全由单条请求自身独立计算。

**裁定：P1。**

---

## P1-04　MARS 引擎实现缺少上游 30 请求窗口，反馈降级和抢占恢复也存在错误

**涉及文件及位置**

- `engine_hook/mars.py:29–82,107–129,147–175,184–197`
- `cluster/ab_gate_v9.sh:32–34,85–86`
- `cluster/ab_gate_v9_a800.sh:74–76,281–282`

对照 MARS 官方仓库固定提交：

- [MARS scheduler.py](https://github.com/Afterglow231/MARS_preview/blob/d2e34d007ad2013b4a2513efdb9b2f9b606369f6/vllm-continuum/vllm/v1/core/sched/scheduler.py#L1014-L1059)
- [MARS request_queue.py](https://github.com/Afterglow231/MARS_preview/blob/d2e34d007ad2013b4a2513efdb9b2f9b606369f6/vllm-continuum/vllm/v1/core/sched/request_queue.py#L515-L518)

### 错误 A：遗漏独立的引擎 active window

上游 `scheduler.py:169–171,1048–1059,1198–1203,2557–2565` 明确定义：

```python
self._mars_active_window_size = 30
self._mars_overflow = create_request_queue(SchedulingPolicy.FCFS)
```

并限制：

```python
len(self.running) + len(self.waiting)
```

超过 30 的请求进入 overflow。

本地 `MarsScheduler` 未实现该窗口或 overflow 队列。

v9 实际运行参数是 `--max-num-seqs 64`。

`mars` 客户端的 30 个程序准入窗口也不能代替这个机制，因为一个已准入程序可以同时 fork 多个 LLM 请求。

### 错误 B：使用错误的级别判断 quantum 是否耗尽

`mars.py:126–129` 通过 effective level 限制分块：

```python
self._mars_quantum(self._mars_effective_level(req))
```

但第 171–174 行判断是否降级时使用的是 feedback level：

```python
lvl = self._mars_level.get(rid, 0)
if n >= self._mars_quantum(lvl) and computed_after < req.num_prompt_tokens:
    self._mars_level[rid] = ...
```

上游 `scheduler.py:1027–1046,1257–1265,1461–1469` 则使用当前实际采用的 quantum 进行反馈判断。

**确定性反例**

持续调度一条 20,000-token 的长 prompt，无其他预算限制。

| 调度步 | 本地实际分块 | 本地反馈级别，调度后 | 上游预期反馈级别，调度后 |
|---|---:|---:|---:|
| 1 | 2,048 | 1 | 1 |
| 2 | 512 | 1 | 2 |
| 3 | 512 | 1 | 3 |
| 4 | 512 | 1 | 3 |

第 4 步，上游已经应当执行 256-token quantum，本地仍执行 512。

### 错误 C：抢占请求的 Q1 恢复只维持一个调度周期

`mars.py:149–156` 仅在发现 `num_preemptions` 变化时设置：

```python
req.priority = 0
```

若该请求未在这一轮准入，下一轮直接回到：

```python
req.priority = queue_level(req.num_prompt_tokens)
```

本地同时没有清除该请求的 `_mars_last`。

上游抢占路径会清除最后调度时间，并将请求以第 0 级插入队首。上游同级 running 排序还使用 `last_scheduled`，本地第 164 行只按 `arrival_time` 打破平局。

### 实际影响

`mars` 和 `mars_engine_only` 两臂都会受到影响。

- 活跃请求数量与上游不同。
- 长 prompt 的时间片和降级速度不同。
- 高负载下的饥饿缓解、抢占恢复和同级公平性不同。
- 无法将当前实验臂直接视作官方 MARS 引擎策略的等价还原。

**裁定：P1。** 具备改变实验排名的机制条件，实际方向尚无法从源码单独确定。

---

## P1-05　MARS 客户端准入缺少真实首轮 footprint 和上游 KV 窗口控制

**涉及文件及位置**

- `workloads/run_workload.py:59–65`
- `workloads/mars_admission.py:27–44,74–99`
- `workloads/suite_agents.py:46–56,109–125`

上游依据：[MARS run_experiment.py 第 2176–2252 行](https://github.com/Afterglow231/MARS_preview/blob/d2e34d007ad2013b4a2513efdb9b2f9b606369f6/experiments/replay/vllm_tool_baseline/run_experiment.py#L2176-L2252)。

### 错误 A：首轮 prompt footprint 计算漏掉实际仓库上下文

客户端在构造真实首轮 prompt 前就执行：

```python
init_tok = int(1.33 * (len(q['question'].split()) + 150))
```

对于 `swe_loop` 和 `swebench_verified`，首轮请求还包含配置为 4,000–9,000 词的代码仓库上下文。

这部分完全没有进入 MARS 的准入预算。

对于其他负载，首轮 prompt 的估计也不一定对应实际构造内容，部分调用甚至只使用原问题的一小段。

### 错误 B：遗漏 85%–90% 区间的连续窗口上限和过载滞回

上游在 KV 使用率 85%–90% 之间，将窗口上限从 30 线性收缩至 4，并维护过载状态。

本地仅实现：

```python
if self.usage > high:
    self.W = ...
elif self.usage < low:
    self.W = ...
```

初始窗口为 30 时：

| KV 使用率 | 上游 KV 窗口上限 | 本地窗口 |
|---|---:|---:|
| 85% | 30 | 30 |
| 87.5% | 17 | 30 |
| 90% | 4 | 30 |

在 KV 曾超过高水位、随后回落至中间区间时，本地也没有保持上游的过载状态。

此外，上游 `run_experiment.py:2385–2392` 要求 backlog 能够被剩余 slots 一次容纳，才退化为 FCFS。本地仅以 `usage < low` 作为判断条件。

### 实际影响

MARS 在代码型工作负载、分支负载及 KV 压力区间下的准入数量、准入顺序和内存预算均会偏离官方实现。

该问题仅涉及 `mars` 的客户端部分，`mars_engine_only` 没有运行该控制器。

**裁定：P1。**

---

## P1-06　ThunderAgent 的容量公式、暂停目标和恢复顺序与论文明确不符

**涉及文件及位置**

- `workloads/thunder_admission.py:23–30,95–116,118–176,228–246`
- `D:\cs研究\tests\test_v9_baselines_and_workloads.py:93–122`

论文依据：[ThunderAgent v3，§4.3.1，公式（7）、（10）、（11）](https://arxiv.org/html/2602.13692v3#S4.SS3.SSS1)。

### 错误 A：指数衰减没有进入实际容量判定

论文的有效内存需求为：

\[
C_{\mathrm{eff}}
=
\sum_{p\in R}c_p
+
\sum_{q\in A}c_qf(t_q)
\]

其中 Acting 程序的权重随工具执行时间衰减，且论文明确指出该检查同时控制 Pause 和 Restore。

本地：

```python
def _active_context_tokens(self):
    return sum(p.context_tokens for p in self.progs.values() if not p.paused)
```

没有任何衰减。

`2^{-t}` 只出现在 `_victim_score()` 中，用于选出暂停对象，无法修正容量判断。

同时 `before_call()` 和 `after_call()` 使用：

```python
p.context_tokens = max(p.context_tokens, ...)
```

导致程序完成上下文压缩后，估计占用仍保留历史最大值。

### 错误 B：暂停目标水位错误

论文暂停直到有效占用降至高水位以内，低水位用于决定何时开始恢复。

本地第 133 行直接设置：

```python
target_tokens = int(low_wm * self.kv_cap_tokens)
```

因此会一次暂停更多程序。

### 错误 C：恢复次序与论文公式相反

论文给出的 Restore 分数为：

\[
S_{\mathrm{restore}}(P)
=
\frac{1}{c_P}+\mathbb I(\tau=R)
\]

即优先恢复 Reasoning，同状态内优先短上下文。

本地第 168 行：

```python
paused_list.sort(key=lambda p: (-p.context_tokens, p.admitted_at))
```

优先恢复最长上下文，没有 Reasoning 优先级。

### 错误 D：恢复时不检查恢复后的容量

本地只检查恢复前的占用是否低于低水位，随后直接恢复一个程序。

**确定性反例**

- KV 总容量 10,000。
- 当前未暂停程序总占用 6,000。
- 等待恢复的两个程序分别占用 5,000 和 1,000。
- 默认低水位 70%，高水位 85%。

本地优先恢复 5,000-token 程序，逻辑占用直接变为 11,000，超过总容量。

另一个反例中，三个各占 3,000 tokens 的长工具态程序会在同一 `_tick()` 中出现一次暂停和一次立即恢复。

### 实际影响

该基线可能过度暂停工具态程序、错误地恢复重程序、在水位附近反复振荡，并在上下文压缩后持续高估需求。

用户提供的 ThunderAgent 测试第 113 行还显式采用了最长上下文优先的预期，因此测试通过不能证明恢复策略符合论文。

**裁定：P1。** 属于直接违反原始算法规定的基线还原偏差。

---

## P1-07　`pr65283_n16` 的 Holder 判定及保护窗口实现与上游 PR 存在实质差异

**涉及文件及位置**

- `engine_hook/baselines.py:215–276`
- `cluster/ab_gate_v9.sh:81`
- `cluster/ab_gate_v9_a800.sh:277`

上游依据：[vLLM PR #65283 对应提交，scheduler.py 第 3788–3960 行](https://github.com/vllm-project/vllm/blob/fe4720517d45cfc47acd81716baabf2cf1f124e1/vllm/v1/core/sched/scheduler.py#L3788-L3960)。

### 错误 A：等待请求的 KV 可容纳性未扣除前缀命中

本地第 241 行：

```python
if w.num_tokens <= self._pr_free_kv_tokens():
```

直接比较完整序列长度与空闲 token。

上游 `_waiting_request_holds()` 结合 prefix cache hit、实际新增块数和可释放块判断。

当请求具有大量可复用前缀时，本地可能将能够正常准入的高优先级请求错误排除出 Holder 集合。

### 错误 B：等待保护窗口可以被更高优先级请求提前消耗

本地第 242–245 行只要等待队头满足条件，就累计：

```python
self._pr_wait_steps[w.request_id] = k + 1
```

没有确认它是否真的成为当前有效保护者。

上游第 890–897 行要求该请求的优先级至少达到现有 Holder 的保护级别。

**已验证反例**

优先级 1 的运行请求持续保护 16 步，优先级 2 的等待请求同期停留在队头。

本地优先级 2 的请求会提前耗尽 16 步保护预算。优先级 1 离开时，优先级 2 已经失去本应获得的保护。

### 错误 C：缺少连续无进展计数重置和 running Holder 退出条件

上游 `_holds_while_scheduled()` 在 `num_computed_tokens` 改变时重置计数，并限制连续无进展的保护长度。

本地：

- 等待计数没有基于计算进展重置。
- running 请求只检查输出 token 数。
- 缺少对应的 KV 传输 Holder 处理。

### 错误 D：完整命中且仅剩一个 token 的等待请求仍可能被挡住

本地第 254 行：

```python
held_waiting = [r for r in self.waiting if r.priority > fp]
```

没有检查实际剩余 prefill 长度。

上游第 1521–1526 行明确豁免只剩一个 token 的请求。

此外，本地 Holder 和等待过滤逻辑仅遍历普通 `waiting`，没有覆盖 vLLM 0.30 的 `skipped_waiting`。

### 实际影响

在优先级竞争、长前缀命中、外部 KV 传输及高压运行下，`pr65283_n16` 可能过早失去保护，也可能错误地阻塞本可执行的请求。

`N=16` 和 `--native-priority-scale 1000` 两项参数本身传递正确。

**裁定：P1。**

---

## P1-08　并发分支发生异常后没有完整取消，失败程序仍可能继续向引擎发送请求

**涉及文件及位置**

- `workloads/agents.py:70–73,92–93,135–136,143,200–214`
- `workloads/suite_agents.py:93,162,222,245,253,306`
- `workloads/run_workload.py:86–101`
- `workloads/clients.py:66–95`

**触发机理**

多个并行 agent 使用：

```python
done = await asyncio.gather(...)
```

Python 默认 `asyncio.gather()` 在一个子协程抛出异常后，将该异常传播给调用者，但其他子协程不会因此自动全部取消。

`run_workload.one()` 捕获异常后立即执行：

```python
rec.status = 'failed'
```

然后进入 `finally` 释放程序准入名额，随后执行：

```python
FINISHED.append(...)
writer.write(rec, arrival_abs)
```

此时其他兄弟分支可能仍然运行。

`tree_search` 也只在找到 winner 的正常路径上清理 pending tasks，`t.result()` 抛出异常时没有等价的完整清理。

**确定性反例**

人工令 `deep_research` 的 `b0` 分支抛出超时。

观测到：

- 程序被写为 `failed` 时，另外 3 个分支仍在运行。
- 在失败记录已经完成写入后，其他分支又产生了 22 次 FakeLLM 调用。

另一个明确触发条件是锁轨迹模式下的：

```python
{"read": null}
```

`agents.py:70` 在覆盖为 `locked_docs()` 之前已经尝试遍历 `None`，会直接触发 `TypeError`。

### 实际影响

- 已经释放准入名额的程序仍可能占用 GPU。
- 实验中的 `concur`、`mars`、`thunderagent` 实际在途程序数量可能超过控制器记录。
- JSONL 已写入失败程序后发生的额外请求不会完整出现在该记录中。
- 删除失败程序进行共同成功配对，无法消除这些残留请求对其他成功程序造成的排队干扰。

**裁定：P1。** 确凿的异步任务生命周期错误。

---

## P1-09　A/B 重跑及中断恢复存在结果追加、跨次混写和错误完成判定

**涉及文件及位置**

- `workloads/dag_record.py:74–85` — `JsonlWriter`
- `cluster/ab_gate_v9.sh:12,55–58,95–107`
- `cluster/ab_gate_v9_backoff.sh:120–123,185–191,210–219`
- `cluster/ab_gate_v9_a800.sh:243–246,327–337,364–373`
- `cluster/ab_gate_v9_norevive.sh:123–126,170–175,186–195`
- `analysis/ab_report.py:32–41`
- `analysis/full_report.py:15–18,65–81`

### 错误 A：JSONL 永久以追加模式打开

```python
self.f = open(path, 'a', encoding='utf-8')
```

脚本重新执行相同 `TAG/ARM` 时，从第一个程序开始重新运行全部试验，没有清空旧 JSONL，也没有按已存在的程序 ID 恢复。

与此同时，`metrics-before.prom`、`metrics-after.prom` 和日志采用覆盖模式。

假设一次 72 程序实验在完成 30 个程序后中断，第二次重跑完整 72 个程序：

| 数据文件 | 结果 |
|---|---|
| `ARM.jsonl` | 102 条记录 |
| 独立程序 ID | 72 个 |
| `metrics-before/after.prom` | 第二次运行的指标 |
| 引擎日志 | 第二次运行的日志 |

`analysis/ab_report.py` 会重复计入部分 ID。

`analysis/full_report.py` 则通过字典保留同 ID 的后一次记录。若第二次也未完整结束，还可能混合两次运行的程序样本。

### 错误 B：非空文件被视为完整实验

三个主脚本的跳过条件基本一致：

```bash
[ -s "$OUT/$ARM.jsonl" ] &&
[ -s "$OUT/metrics-$ARM-after.prom" ]
```

没有校验预期程序数、唯一 ID 数、失败数量、实验参数和数据完整性。

普通 `ab_gate_v9.sh` 只设置：

```bash
set -uo pipefail
```

运行客户端后没有检查返回码，仍可能继续写入 `metrics-after.prom` 并打印完成。

其他两个脚本检查客户端返回码，但 `run_workload.py:86–101` 会捕获单个程序的异常并继续，故客户端退出码为 0 仍不代表全部程序成功。

`curl -s` 未使用 HTTP 错误失败检查，HTTP 500 也可能通过健康检查。

### 错误 C：不同 GPU 配置复用相同实验标签

涉及：

- `cluster/queue_v9_a800_m1_m4.sh:39,74–82`
- `cluster/queue_v9_a800_v2.sh:70–73,91,100`
- `cluster/ab_gate_v9_a800.sh:31,243–246`

例如：

| 实验标签 | 旧队列配置 | 新队列配置 |
|---|---|---|
| `v9_a800_llama70b_all6_uniform_s61_nooff` | 默认 GPU_UTIL 0.88 | GPU_UTIL 0.65 |
| `v9_a800_glm45air_all6_uniform_s61_nooff` | 默认 GPU_UTIL 0.88 | GPU_UTIL 0.80 |

两个版本的队列还可能对同一标签使用不同到达率。

如果旧结果已经存在，新的 Tight-KV 实验会被直接跳过，或者只补跑缺少的实验臂。

### 实际影响

这是明确的跨实验结果污染路径。

- 样本权重可能错误。
- 真实 GPU 指标和客户端 JCT 可能来自不同轮次。
- 同一结果目录可能混入不同 GPU 容量或不同负载点。
- 已中断的实验可能被视为已完成。

**裁定：P1。** 若实际结果目录已触发上述混写，相应结果应升格为 P0 无效数据。当前没有完整 v9 结果文件可以确认已经发生。

---

## P1-10　请求级预测器未使用硬件校准常数，导致跨硬件基线成本模型不一致

**涉及文件及位置**

- `cluster/calibrate.py:9–18`
- `cluster/ab_gate_v9.sh:28–29,80–81,98–102`
- `cluster/ab_gate_v9_backoff.sh:25–26,142–143,186–190`
- `cluster/ab_gate_v9_a800.sh:68–69,276–277,328–337`
- `workloads/run_workload.py:263–268,410–411`
- `workloads/online_predictor.py:127–144`

**触发机理**

校准脚本正确输出：

```text
AIOLOS_PREFILL_S_PER_TOK
AIOLOS_DECODE_STEP_S
AIOLOS_STEP_BASE_S
AIOLOS_STEP_PER_SEQ_S
```

这些变量被 `source` 后由引擎侧 `prio_gate.py` 使用。

客户端构造 `RequestPredictor` 时却使用：

```python
REQ_PREDICTOR = RequestPredictor(a.s_per_tok, a.decode_s)
```

命令行默认值固定为：

```python
--s-per-tok = 1 / 12000
--decode-s = 0.02
```

三个主脚本均没有在默认调用中传递这两个参数。已核查的 v9 队列 `CLIENT_EXTRA` 也只有锁轨迹和统一输出上限。

因此，请求级排序使用：

\[
\text{rank}_{req}
=
\frac{\text{new tokens}}{12000}
+
0.02\,\widehat Y
\]

无论运行在 Qwen TP2、Qwen TP4、Llama 8B、Llama 70B 还是 GLM TP8 上，默认成本比值均不变。

### 实际影响

直接涉及：

- `pr65283_n16`
- `req_gate_ord_resid`

这两个基线的请求优先级和 Horizon 的引擎侧成本判断没有使用同一组硬件成本比例。

当模型间 prefill/decode 的相对代价发生变化时，两个请求之间的优先级次序可以反转。

同时，`prio_gate.py:351` 中 `req_gate_ord_resid` 的 decode step 使用 `base + per_seq`，没有 Horizon 第 467–468 行的 KV 上下文项。该差异属于 v7 路径遗留设计，未单独裁定为代码错误，但会进一步扩大两个成本模型之间的差异。

**裁定：P1。** 确认存在校准参数传递遗漏。若实验明确将请求级预测器定义为跨硬件固定参数基线，则该结果只能按固定成本模型解释。

---

## P1-11　`all6_uniform` 的六类均匀混合与项目定义的六种工作流类别不一致

**涉及文件及位置**

- `workloads/run_workload.py:68–79,311–315`
- `workloads/suite_agents.py:1–14`
- `README.md:623–630`
- `D:\cs研究\tests\test_v9_baselines_and_workloads.py:168–175`

**触发机理**

代码声明：

```python
# Exact stratified 1/6 uniform mix across all 6 agentic workflow classes
```

实际构造：

```python
all6 = [
    'api_agent',
    'swe_loop',
    'deep_research',
    'dr_multiwave',
    'tree_search',
    'pipeline'
]
```

其中 `deep_research` 和 `dr_multiwave` 均执行：

```python
await agents.deep_research(...)
```

它们分别是同一类搜索工作流的单波及多波变体。

而项目定义中的第 4 类 `longctx` 完全没有进入该混合。

以旗舰实验 `N=72` 为例：

| 工作流结构 | 实际程序数 |
|---|---:|
| SWE 深循环 | 12 |
| Deep Research 搜索类，包括两种变体 | 24 |
| Pipeline | 12 |
| Long-context + subagents | **0** |
| Tree Search | 12 |
| API Agent | 12 |

用户提供的 `test_all6_uniform_stratification()` 在测试内部重新复制了相同的六个标签，没有调用生产代码，也没有验证工作流类别映射。

### 实际影响

当前实验能够证明六个工作负载标签各占 \(1/6\)，无法证明既定的六类 agentic workflow 各占 \(1/6\)。

搜索类负载权重为 \(1/3\)，长上下文多子代理类权重为零，因此混合结果不能直接代表原六类工作流的均匀分布。

**裁定：P1。** 属于明确的实验构成偏差。

---

## P1-12　Backoff 脚本在停止引擎时可能强杀同账号的其他 GPU 实验

**涉及文件及位置**

- `cluster/ab_gate_v9_backoff.sh:49–57,60–95,125`
- `cluster/ab_gate_v9_a800.sh:136–159`

**触发机理**

`list_lhy_gpu_pids()` 执行全机 GPU 进程查询：

```bash
nvidia-smi --query-compute-apps=pid --format=csv,noheader
```

只检查进程所有者是否为 `lhy`，未限定当前实验 GPU、端口、进程树或者实验标签。

等待 12 次、每次 3 秒后：

```bash
for pid in $(list_lhy_gpu_pids); do
    kill -KILL "$pid"
done
```

因此，只要同账号同时运行另一项 GPU 作业，该作业就可能被当前脚本的 `stop_lhy_engine` 强制终止。

A800 版本使用了进程树检查，但第 154–159 行在没有内存中的 `ENGINE_PID` 时，仍允许通过旧 PID 文件和 `kill -0` 直接终止一棵进程树，没有确认 PID 是否已经被别的进程复用。

### 实际影响

- 同账号并行运行的其他实验可能被误杀。
- 受误杀实验留下部分 JSONL，随后还可能触发 P1-09 的跨次混写。
- Backoff 的退出记录无法证明只有本次实验受影响。

**裁定：P1。** 确凿的进程所有权判断错误。本次审计未执行这些停止逻辑。

---

# 四、P2 级边界风险与潜在隐患

以下均有具体代码依据和触发条件。因依赖特定运行状态、参数或实验路径，列为 P2。

## P2-01　纯右删失细桶被忽略，未严格遵循按 at-risk 样本数选桶的规则

**位置**

- `engine_hook/v8_core.py:12–13,179–183,194–205,211–223`

**触发机理**

`set_inflight()` 收集了所有 key 的年龄，但最后仅遍历已经存在的桶：

```python
for k, p in self.pools.items():
    p.set_censored(ages.get(k, ()))
```

没有完成样本的细桶不会被创建。

即使桶存在，`pick()` 仍先要求：

```python
if p is None or p.n <= 0:
    continue
```

而 `p.n` 仅计算完成样本数。

**已验证反例**

目标细桶有 5 个年龄为 400 的在途请求，没有完成事件；其他桶有 5 个完成长度为 1,000 的事件。查询目标桶年龄 100 时：

| 处理方式 | 预测剩余长度 |
|---|---:|
| 单独拟合目标细桶的 5 个删失观测 | 700 |
| 当前 `ResidualPools` 实际退避结果 | 1,066.67 |

目标细桶满足 `at_risk(100)=5`，仍未被选择。

**影响**　新出现的长输出类别在首批请求完成之前，无法充分利用其正在观察到的删失信息。若算法有额外的“至少一条完成事件”规定，则当前实现符合该额外限制，但与模块头部所写的选桶条件并不完全相同。

---

## P2-02　CONCUR 在没有新 prompt 统计时重复使用旧低命中率连续缩窗

**位置**

- `workloads/concur_admission.py:94–117,154–163`

**触发机理**

```python
if dt > 0:
    self.hit_rate = ...
```

当 `dt == 0` 时，`hit_rate` 保留上一个采样周期的值，但 `_tick()` 每 0.5 秒仍继续执行：

```python
elif self.usage > c['u_high'] and self.hit_rate < c['h_thresh']:
    self.W = floor(self.W * beta)
```

**已验证反例**

KV 使用率固定为 0.8，第一次窗口观测到零命中，此后没有新增 prompt token。

窗口仍会连续变化：

\[
32\rightarrow16\rightarrow8\rightarrow4
\]

**影响**　长 decode 阶段或者连续工具等待阶段，单次低命中率统计可能被重复当作多次独立低命中观测，压低程序准入并发度。

[CONCUR 公式（1）](https://arxiv.org/html/2601.22705v1#S4.SS3) 的 AIMD 分支条件和默认参数本身未发现传反。

---

## P2-03　Autellix 将请求到达之前的时间计入等待，队列升降级顺序也有偏差

**位置**

- `engine_hook/baselines.py:116–154,203–208`
- `cluster/ab_gate_v9.sh:84`

**触发机理**

```python
dt = min(max(0.0, now - self._ax_last_sched), 1.0)
```

之后，对所有未参与上一步调度的请求，包括刚创建的请求：

```python
c['wait'] += dt
```

该请求可能在本次调度前才刚刚到达。

已构造引擎空闲 100 秒后新请求立即到达的反例，新请求第一次 `_ax_tick()` 就获得了 1 秒虚假等待时间。

与此同时，升降级后仍使用原始 `arrival_time` 排序。

[Autellix Algorithm 1](https://arxiv.org/html/2502.13965v1) 第 21、27 行要求将升降级请求追加到对应队列队尾。

**影响**　会改变反饥饿提升的触发时机和同级请求先后顺序，尤其影响低负载、频繁工具间隔及短服务时间程序。

`AUTELLIX_DISPLACE=0` 的参数确实生效。该开关只关闭主动槽位置换，vLLM 自身的 KV 不足抢占仍然存在，这与项目中该开关的定义一致。

---

## P2-04　HTTP 400 上下文超长处理存在可避免失败，普通请求超时也不会重试

**位置**

- `workloads/clients.py:66–95,101–117,134–144`
- `workloads/run_workload.py:241`
- `cluster/queue_v9_a800_v2.sh:18`

**触发机理**

对于 `at least N` 或字符长度格式的上下文错误，当前逻辑最多执行 6 次减半。

初始 `max_tokens=4096` 时：

\[
4096\rightarrow2048\rightarrow1024\rightarrow512
\rightarrow256\rightarrow128\rightarrow64
\]

如果上下文还剩 50 tokens，发送 32 tokens 即可成功，但客户端已经耗尽 6 次 clamp，下一次 400 会直接失败。

精确长度分支还会执行：

```python
new = ctx - int(n.group(2)) - 1
```

当剩余空间恰好为 16 tokens 时，得到 15，低于 `min_out=16`，也会失败。

上游 vLLM 的长度判定允许输入加输出等于最大上下文长度，参见 [renderers/params.py 第 494–518 行](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/renderers/params.py#L494-L518)。

另外：

- HTTP 总超时设为每次请求 3,600 秒。
- 仅 `ServerDisconnectedError` 和 `ClientOSError` 最多重试两次。
- 普通 `TimeoutError` 不在重试范围内。
- HTTP 异常和超时均会进入程序失败路径。

**影响**　长上下文程序存在额外失败概率，失败程序随后又会从共同成功样本中排除。若不同实验臂产生不同长度的上下文，或者排队尾延迟差异较大，将产生条件成功样本偏差。

`range(9)` 与最多 6 次 clamp、2 次连接重试的总次数相匹配，未发现必然的越界或未赋值错误。

---

## P2-05　离线 DAG 的 `new_tokens` 与线上调度使用的分桶特征不一致

**位置**

- `workloads/dag_record.py:56–63`
- `workloads/run_workload.py:154–166`
- `analysis/estimator_audit.py:56–58`
- `engine_hook/prio_gate.py:425–435`

**触发机理**

线上使用公共消息前缀估计新增工作量。

DAG 最终记录仍采用：

```python
n['new_tokens'] = max(0, n['prompt_tokens'] - base)
```

当程序删除旧文档、保留公共历史并增加新内容时，整体 prompt 可以变短，导致这里记录为 0。

离线回放进一步使用：

```python
x.get("aiolos_new_tokens") or n.get("new_tokens") or n.get("prompt_tokens") or 1
```

显式的 0 会因为 Python 的布尔求值被替换为整个 prompt 长度。

**影响**　没有 `xargs` 的 FCFS 等基线轨迹尤其容易出现错误分桶。离线 estimator 可能观察到与真实线上 Hook 完全不同的新增 token 桶，影响 `flatkm` 对照及细桶命中率。

另外，`suite_agents.py:308–317` 将并行子代理报告追加到 `longctx` 的实际上下文，却没有把报告长度计入 `est`，可导致压缩延后和额外上下文超长。

---

## P2-06　校准探针的 decode step 混入批量首 token 时间，Qwen 重校准文件名也存在不匹配

**位置**

- `cluster/qwen_probe.py:35–39`
- `cluster/calibrate.py:9–18`
- `cluster/calibrate_model.sh:11,28–29`
- `cluster/ab_gate_v9.sh:21–29`
- `cluster/ab_gate_v9_backoff.sh:18–26`

### 批量 decode 估计偏差

`qwen_probe.py` 首先测量单请求 512-token prompt 的首 token 延迟 `t1`，随后对 batch 1、8、16 均执行：

```python
step_ms = 1000 * (t - t1) / 255
```

对于批量 \(B\)，得到的近似值包含：

\[
\widehat t_d(B)
=
t_d(B)
+
\frac{\mathrm{TTFT}_B-\mathrm{TTFT}_1}{255}
\]

多请求的额外 prefill 和调度等待被部分计入 decode slope。

**影响**　可能偏置 `AIOLOS_STEP_PER_SEQ_S` 和 `AIOLOS_STEP_BASE_S`，改变交换判定阈值。没有实测探针数据，无法确定偏差数量级。

### Qwen 文件名不匹配

`calibrate_model.sh:11` 的 Qwen 输出为：

```text
calibration_qwen_recal.env
```

普通和 backoff v9 脚本读取：

```text
calibration.env
```

若直接执行该重校准脚本，且没有另外同步文件，v9 将继续使用旧校准文件或报缺失。

---

## P2-07　部分 v9 脚本不支持新增消融，Qwen GPU 设备选择也未完整传递

**位置**

- `cluster/ab_gate_v9_backoff.sh:18–22,131–154`
- `cluster/ab_gate_v9_norevive.sh:134–154`
- `cluster/ab_gate_v9.sh:21–25`
- `cluster/ab_gate_v9_a800.sh:254–297`

**触发机理及影响**

| 脚本问题 | 实际影响 |
|---|---|
| `backoff` 缺少 `v8_point`、`v8_nocensor`、`v8_flatkm` 和敏感性实验分支 | 传入对应 arm 会落入 `unknown arm` 并退出 |
| `norevive` 同样缺少这些 arm | 不能通过该入口执行对应消融 |
| 上述入口未显式重置或设置新的估计器环境变量 | 继承外部同名环境变量时，普通 `v8` 可能采用非默认估计器 |
| 普通及 backoff 的 Qwen 分支设置 `GPUS`，但没有像 Llama 分支一样导出 `CUDA_VISIBLE_DEVICES` | 非默认 GPU 选择时，实际运行设备和脚本监控设备可能不一致 |

普通 `ab_gate_v9.sh` 和 A800 版本已完整实现三种新增估计器开关。当前核查到的 Module 4 主队列使用支持这些开关的入口，因此未将该问题判为所有消融运行必然错误。

---

## P2-08　CPU Program-aware CachePolicy 的 `clear()` 没有清除生命周期状态

**位置**

- `engine_hook/prog_cpu_policy.py:86–99,120–160,166–168`

**触发机理**

```python
def clear(self) -> None:
    for d in (self.chunks, self.owner, self.keys_of, self.junk, self.live):
        d.clear()
```

没有清空：

- `done_progs`
- `dead_units`
- `units_of`
- `last_seen`
- `scanned`

如果同一个策略对象执行 `clear()` 后重新使用相同的 program ID 或 request ID，旧生命周期状态仍然存在。

已通过内存反例复现，旧程序被标记结束、清空缓存后，复用相同 ID 的新块仍可能被归为 `junk`。

**影响**　缓存重置、同进程重复实验、程序 ID 重用时，活跃程序可能被错误地优先驱逐。

本次列出的 v9 主启动脚本使用 native KV offload，没有发现默认明确启用该自定义 CPU policy 的证据，因此该错误不直接归入当前所有主实验臂。

---

## P2-09　SWE 沙箱执行 `py_compile` 会改变后续 `ls` 观测，冻结语料并非完全无状态

**位置**

- `workloads/sandbox.py:3–11,84–109,114–126`
- `workloads/suite_agents.py:72–80,141–149`
- `cluster/build_code_corpus.sh:9–15`

**触发机理**

语料构建脚本排除了 `__pycache__`，但工具的 `test` 行为执行：

```python
await self._run([sys.executable, '-m', 'py_compile', *files])
```

在默认可写环境且没有重定向字节码缓存时，`py_compile` 会在源代码目录中生成 `__pycache__`。

与此同时，`ls` 工具使用：

```python
sorted((self.root / rel).iterdir())
```

没有过滤生成的缓存目录。

因此，即使固定同一程序 ID 和随机工具动作，先前是否已经执行过 `test`、其他并行程序是否编译过同一包，均可能改变之后 `ls` 的文本结果。

**影响**　同一冻结语料在不同实验臂、不同执行顺序或并发条件下可能产生不同工具观测，进而改变 prompt 和压缩阈值。该问题与 P0-02 的锁轨迹错误会发生叠加。

本次审计仅检查了此代码路径，没有实际运行会写入字节码的沙箱命令。

---

# 五、逐模块核查清单

## 5.1 Horizon 核心算法

### `engine_hook/v8_core.py`

| 核查项 | 审计结果 |
|---|---|
| `Residual.fit:87–127` | 同值事件合并正确 |
| 右删失风险集 `:107` | 事件时刻采用 `bisect_left` 纳入同龄删失观测，未发现 off-by-one |
| 无穷远伪观测 `:107–108` | `+1` 与模块定义一致 |
| 最大删失年龄延伸 `:114–116` | 生存曲线保持至最大已观察年龄，逻辑正确 |
| Pareto 尾积分 `:117–125` | 正常参数下正确 |
| `survival:133–140` | 分段生存函数查找正确 |
| `_tail_integral:142–151` | 分段积分及尾部公式正确 |
| `mean_residual:153–161` | 已拟合状态的条件均残公式正确，未拟合状态见 P1-02 |
| `p_done_within:163–165` | 条件完成概率公式正确 |
| `out_keys:240–248` | `structured → log₂(new) → log₂(last_out)` 的层级构造正确 |
| `phase_index:266–273` | 按程序求和剩余 prefill 工作，符合实现所声明的排序定义 |
| `phase_remaining:276–287` | prefill 求和与 decode 残差取最大值正确 |

独立数学验证覆盖了 \(\alpha=1.5,2.0,3.0\)。

尾部分布在 \(a\geq L\) 时满足：

\[
S(a)=S(L)\left(\frac{L}{a}\right)^\alpha
\]

\[
\int_a^\infty S(t)\,dt
=
\frac{S(L)L^\alpha}
{(\alpha-1)a^{\alpha-1}}
\]

因此：

\[
m(a)=\frac{a}{\alpha-1}
\]

当 \(\alpha=2\) 时为 \(m(a)=a\)。

在正常 v9 参数及有效正长度样本下，未发现 Pareto 尾指数写反、积分漏项、除零或数组越界错误。

### `engine_hook/prio_gate.py`

| 核查项 | 审计结果 |
|---|---|
| `gate_decision:118–138` | Horizon 累计交换条件与代码声明公式一致 |
| `gate_decision:126–130` | 排除同程序，严格要求更短 rank |
| `gate_decision:130–136` | 同程序的多个 decoder 通过集合去重 |
| `sprint2:132–133` | 严格限制 \(T_d<T_p\)，边界相等时不启用 |
| `_init_gate:209–236` | 三种新增估计器映射正确 |
| `_v8_keys_of:425–435` | 采用首次观察时的历史输出构造 key |
| `_v8_observe:644–654` | 排除 ABORT 和非正输出，完成后更新历史 |
| `schedule:368–385` | 隐藏 running 请求时同步扣减槽位，`finally` 恢复 |
| 门控交换输入 | 存在 P1-01、P1-02、P1-03 所述错误 |

Horizon 的独立判定验证采用了：

\[
\exists k:\quad
\left|
\left\{Q:T_{d,Q}\leq T_{d,k},\,W_Q<W_P\right\}
\right|T_p>T_{d,k}
\]

按代码定义进行程序去重，并核查严格不等号、同程序排除及 Sprint2 保守条件，共 10,000 组判定一致。

**未发现默认 Horizon 公式本身存在乘除方向写反或稳定可复现的全局死锁。**

---

## 5.2 新增消融开关专项核查

涉及：

- `engine_hook/prio_gate.py:214–223`
- `engine_hook/v8_core.py:74–81,153–157,185–205,211–231`
- `cluster/ab_gate_v9.sh:64–76,92`
- `cluster/ab_gate_v9_a800.sh:257,267–274,295–296`

| 实验臂 | 实际行为 | 开关判断 |
|---|---|---|
| `v8` | 层级 KM、使用右删失、Pareto 尾 | 正确 |
| `v8_point` | 层级完成样本中位数，`max(1, median-a)`，忽略删失 | 正确 |
| `v8_nocensor` | 保持 KM 和 Pareto，关闭右删失输入 | 正确 |
| `v8_flatkm` | `estimator='km'` 且 `flat=True`，仅使用全局桶 | 正确 |
| `v8_nmin3 / 10` | 覆盖 `n_min` | 正确 |
| `v8_alpha1.5 / 3.0` | 覆盖 Pareto 指数 | 正确 |
| `v8_win1024` | 覆盖完成样本窗口大小 | 正确 |
| `v8_refit5.0` | 覆盖重拟合周期 | 正确 |
| `v8_sprint2` | 覆盖交换规则，保留残差估计 | 正确 |

未发现普通及 A800 主脚本将 `point`、`nocensor`、`flatkm` 互相传反，亦未发现它们在这些脚本的正常逐臂重启流程中共享同一个估计器实例。

消融实验仍受到 P0-01、P1-01、P1-02 和 P2-01 的影响。

---

## 5.3 外部基线及其调度路径

| 文件或实验臂 | 已核查且未发现硬错误的部分 | 关联问题 |
|---|---|---|
| `req_sjf` | `--no-prog-id` 生效，使用独立请求单元，关闭 gate | P1-01、P1-03 |
| `v8_ord` | 保留程序 ID，按程序汇总 prefill，关闭 gate | P1-01、P1-03 |
| `engine_hook/baselines.py` — Autellix | 服务量最大值更新、slot displacement 开关 | P2-03 |
| `engine_hook/baselines.py` — PR65283 | 优先级数值方向、N=16、毫秒尺度 | P1-07、P1-10 |
| `engine_hook/mars.py` | quantum 常数、剩余工作阈值、源码补丁锚点 | P1-04 |
| `workloads/mars_admission.py` | AIMD 基础常数、等待队列、无活跃时的放行路径 | P1-05 |
| `workloads/concur_admission.py` | AIMD 分支、默认阈值、暂停恢复及释放路径 | P2-02 |
| `workloads/thunder_admission.py` | 轮询入口、程序级状态、调用边界等待 | P1-06 |
| `workloads/online_predictor.py` | 请求预测器仅使用已完成调用统计，未发现直接读取未来输出 | P1-10 |
| `req_gate_ord_resid` | `AIOLOS_V7_RESID=1` 生效，未退化成固定 point clamp | P1-01、P1-03、P1-10 |
| `v8_sprint2` | 保守阈值分支生效 | P1-01、P1-02、P1-03 |
| `engine_hook/prog_cpu_policy.py` | 主要块归属、live/junk 驱逐及引用状态逻辑 | P2-08 |

**关于额外信息泄漏的专项结论**

`workloads/run_workload.py:104–108,169–214,263–277` 中虽然保留了历史 `PRIOR_CALLS` 和 `PRIOR_NEW` 常量，但核查到的 v9 主实验脚本均对相关调度臂显式设置了相应 `rank-mode`。

未发现默认 `v8`、`req_sjf`、`v8_ord` 将工作负载标签先验、真实未来调用次数、未来输出长度或剩余 DAG 结构直接发送给引擎。

`pr65283_n16` 和 `req_gate_ord_resid` 使用的请求级预测器具有 `default_out=64` 及固定的预测校正系数 1.25。这些是可见的固定初始化和估计规则，未发现其从当前待测轨迹的未来输出中提前取值。

---

## 5.4 工作负载、客户端和脚本

| 文件 | 已核查且未发现硬错误的部分 | 关联问题 |
|---|---|---|
| `workloads/run_workload.py` | 程序 ID、程序独立 RNG、开放到达采样、准入前开始 JCT 计时 | P0-02、P1-05、P1-08、P1-10、P1-11 |
| `workloads/clients.py` | 分支稳定采样键、CRC32 种子、统一 max_tokens、重试次数上限 | P1-08、P2-04 |
| `workloads/agents.py` | 锁定检索问题、文档选择、后续波宽度、验证器 verdict | P0-02、P1-08 |
| `workloads/suite_agents.py` | 主要分支的独立随机流、API 动作、Pipeline 形状、SWE 轮数 | P0-02、P1-05、P1-08 |
| `workloads/sandbox.py` | 随机工具动作、延迟采样、API 状态隔离 | P2-09 |
| `cluster/ab_gate_v9.sh` | 主臂参数映射、估计器映射、offload 参数 | P1-01、P1-09、P1-10、P2-07 |
| `cluster/ab_gate_v9_backoff.sh` | 客户端退出码、截止时间和外部终止检测主流程 | P1-09、P1-12、P2-07 |
| `cluster/ab_gate_v9_a800.sh` | 模型选择、TP、GPU 可见性、估计器环境变量映射 | P1-01、P1-09、P1-10 |
| `cluster/calibrate.py` | prefill 吞吐取倒数、毫秒转秒、线性回归计算及 export 名称 | P1-10、P2-06 |
| `cluster/qwen_probe.py` | 固定随机种子、唯一随机 prompt、`ignore_eos`、255 个后续 decode step | P2-06 |

另核实 `workloads/suite_agents.py:109–125,141–175` 的 `swebench_verified` 使用真实 issue prompt，但仓库内容来自 `sandbox.repo(r0)` 随机选取的冻结代码包，测试工具执行的是 `py_compile`。因此该实现的数据口径是 **SWE-bench Verified 问题文本驱动的合成工具循环**，不能直接解释为在对应真实仓库中执行补丁和验证测试。项目代码本身已经将其描述为 issue prompts，本项未单独判为调度算法错误。

---

## 5.5 用户指定测试文件

**文件**　`D:\cs研究\tests\test_v9_baselines_and_workloads.py`

全部 5 项测试通过。

| 测试位置 | 实际验证内容 | 未能检出的关键问题 |
|---|---|---|
| `:24–52` | 纯函数层面的 Req-SJF / Prog-SJF 排序 | 双等待队列、真实调度准入、gate 覆盖 |
| `:55–90` | CONCUR 单次缩窗、增窗、暂停与恢复 | 没有新增统计时重复缩窗 |
| `:93–124` | ThunderAgent 的本地暂停和恢复行为 | 论文恢复公式、恢复后的容量限制 |
| `:127–165` | 500 条问题数据及 FakeLLM/FakeSandbox 最小执行 | 真实仓库对应关系、压缩轨迹漂移 |
| `:168–175` | 测试内部六个标签数量相等 | 生产路径和六类工作流实际覆盖 |

---

# 最终审计裁定

| 结论类别 | 裁定 |
|---|---|
| Horizon 已拟合状态下的 KM、Pareto、残差积分和交换公式 | **未发现数学硬错误** |
| Horizon 真实调度时的工作量输入及估计器状态 | **存在 P1 级实现错误** |
| 各实验臂严格相同工作负载的保证 | **存在 P0 级错误** |
| Module 4 在线估计准确性回放 | **存在 P0 级未来信息泄漏** |
| MARS、ThunderAgent、PR65283 的官方算法等价还原 | **存在 P1 级实质偏差** |
| 默认线上 Horizon 使用未来输出 oracle | **未发现确凿证据** |
| 默认 Horizon 存在必然性死锁 | **未发现确凿证据** |
| 并发异常后的分支清理 | **存在 P1 级任务泄漏** |
| A/B 中断恢复、重新运行和结果隔离 | **存在 P1 级数据污染路径** |

**总体结论：当前 v9 存在阻断直接采用严格配对主实验结论和 Module 4 在线估计器误差结论的 P0 级错误。**

数学核心公式通过独立交叉验证，但这一结果不能消除真实调度中的队列遗漏、工作量低估、估计器未拟合状态、基线还原偏差及实验记录污染问题。现有证据足以确定上述代码错误及其触发机制，尚不足以判定修复后各实验臂的真实性能排名。