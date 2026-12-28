已完成指定的 **10 项工程修复**，并新增 92 个回归测试。修改范围限定在 12 个业务代码/脚本文件、1 个既有测试文件和 1 个新增测试文件。

**本次 v9 专项测试 97/97 通过，4 个 Bash 脚本全部通过语法检查。** 全仓复测仍存在一个与 Item 13 新语义冲突的旧断言，以及原有的跨子项目 pytest 导入冲突。下面分别说明，未通过修改调度参数或放宽断言来掩盖这些问题。

## 一、10 项修复完成情况

以下业务文件路径均相对于 `D:\cs研究\experiments\branching_workloads_20261210`。

| Item | 修改文件 | 实际修复内容 | 自检 |
|---|---|---|---|
| **1** | `workloads/run_workload.py` | HTTP 请求默认超时提升至 **10800 秒**，新增 `--req-timeout` 支持覆写。 | ✅ 默认值、浮点覆写及实际 ClientSession 参数均通过 |
| **2** | `workloads/suite_agents.py`、`workloads/run_workload.py`、3 个 Qwen runner | 支持 `MAXLEN`、`ROPE_SCALING`、自动 YaRN 和 `--model-max-len`。两个 SWE 工作负载统一使用代码友好的 token 估算，并加入真实 prompt 安全检查。 | ✅ 长短窗口、显式覆写、压缩阈值、真实用量、缺失用量均通过 |
| **3** | `workloads/agents.py`、`workloads/suite_agents.py` | 第一波宽度由 `program_id\|wave0` 决定，每个 researcher 使用独立种子。锁定轨迹时使用固定生成预算估算常规压缩轮次。 | ✅ 不同模型输出、分支数量、独立 RNG、多次压缩均通过 |
| **6** | `workloads/agents.py`、`workloads/suite_agents.py` | 新增 `gather_or_cancel()`，异常时取消并回收兄弟任务。`tree_search` 使用 `finally` 清理，`_read_round` 防护 `read: null` 和非列表值。 | ✅ 8 个并发分支入口、父任务取消、清理时二次异常均通过 |
| **7** | `workloads/thunder_admission.py`、`tests/test_v9_baselines_and_workloads.py` | 修复 Acting 指数衰减、压缩后占用下降、高水位暂停目标、恢复评分和候选加入后的容量检查。 | ✅ 衰减、恢复优先级、高低水位、容量边界及防死锁下限均通过 |
| **8** | `workloads/run_workload.py`、`workloads/mars_admission.py`、`engine_hook/mars.py` | SWE 初始准入计入实际抽样仓库上下文。冻结调度前有效层级，保持抢占优先级直至重新调度。补齐 KV 线性窗口上限及过载滞回。 | ✅ 首轮规模、随机状态、量子降级、跨步抢占保护及窗口边界均通过 |
| **9** | 4 个 `ab_gate_v9*.sh` | ReqGate 使用与 Horizon 一致的 `ORDER=1`、`V8=1`、`ALLW=1`、`V8RULE=horizon`，客户端仅增加 `--no-prog-id`。 | ✅ Bash 实际参数展开及 HTTP 请求体对照通过 |
| **11** | `engine_hook/v8_core.py` | 冷桶在首次使用前拟合。`mean_residual()` 显式处理 NaN，并保证结果至少为 1。 | ✅ KM、point、nocensor、全局回退及 NaN 注入测试通过 |
| **12** | 4 个 `ab_gate_v9*.sh`，核查 `engine_hook/prio_gate.py` | 指定实验臂默认启用 `ALLW=1`。核查合并队列、过滤状态、排序、暂缓和回插行为。 | ✅ 阻塞状态保护、异常回插、异步调度占位符检查通过 |
| **13** | `engine_hook/prio_gate.py`、`workloads/run_workload.py` | 抢占后按 `num_tokens` 计算重算量。关闭 offload 时使用 HBM 实际命中，开启时仅对未抢占且有提示的请求应用提示。v8 首请求省略新增 token 提示，后续请求采用词数与字符数估算的较大值。 | ✅ 新增回归测试全部通过，另有一个旧断言需要同步 |

## 二、关键实现与边界处理

### 1. MoE 长上下文启动参数

涉及以下三个脚本。

- [ab_gate_v9.sh](D:/cs研究/experiments/branching_workloads_20261210/cluster/ab_gate_v9.sh)
- [ab_gate_v9_backoff.sh](D:/cs研究/experiments/branching_workloads_20261210/cluster/ab_gate_v9_backoff.sh)
- [ab_gate_v9_norevive.sh](D:/cs研究/experiments/branching_workloads_20261210/cluster/ab_gate_v9_norevive.sh)

Qwen 分支的实际参数展开结果如下。

| 环境变量配置 | 模型窗口 | RoPE 行为 |
|---|---:|---|
| 未指定 `MAXLEN` | 40960 | 保持原默认，不自动添加 YaRN |
| `MAXLEN=20480` | 20480 | 不添加 YaRN，支持短窗口冒烟 |
| `MAXLEN=40960` | 40960 | 不添加 YaRN |
| `MAXLEN=65536` | 65536 | 自动使用 YaRN，`factor=2.0` |
| `MAXLEN=131072` | 131072 | 自动使用 YaRN，`factor=4.0` |
| 显式指定 `ROPE_SCALING` | 由 `MAXLEN` 决定 | 优先采用指定的 JSON |

自动生成的 YaRN 配置保留 `original_max_position_embeddings=32768`。

三个脚本均已将 `--model-max-len "$MLEN"` 传给客户端。A800 脚本仅实施 Item 9 和 Item 12，未扩展其模型启动配置。

### 2. SWE 历史压缩

两个 SWE 工作负载共用同一套初始提示构造和 rollout 实现，确保各实验臂遵循相同的压缩策略。原有沙箱执行机制保持不变。

代码文本估算采用：

```python
max(int(len(text.split()) * 1.33), len(text) // 3)
```

压缩时有两种判断依据。

- **常规压缩**使用累计 token 预算。`locked(rec)` 模式下，计划、每轮动作、压缩摘要分别使用固定的 `160`、`cfg['action_tokens']`、`200` 预算。
- **安全压缩**使用引擎实际 prompt 用量、生成用量和下一步工具输出估算。当指定模型窗口时，安全上限取 `min(ctx_budget, model_max_len - 8192)`。引擎缺失真实用量时，使用客户端估算值检查窗口。

同时考虑了 `--uniform-max-tokens` 可能使实际生成量超过原动作预算的情况。

### 3. ThunderAgent 与 MARS

**ThunderAgent 的全部默认超参数保持原值。**

| 参数 | 修复后默认值 |
|---|---:|
| `check_interval_s` | 5.0 |
| `poll_s` | 0.5 |
| `high_wm` | 0.85 |
| `low_wm` | 0.70 |
| `min_active` | 2 |
| `max_active` | 64 |

暂停时扣除的是该程序当前的有效占用。恢复时按照指定的 `S_restore(P)` 公式排序，并在加入候选前检查容量。等待恢复的调用也会先更新其已经压缩的上下文规模，使恢复决策能够使用新的占用值。

**MARS 的 `QUANTA`、`LEVEL_THRESHOLDS`、`AGING_S` 和 `DEFAULTS` 均保持原值。**

我核对了工作区中已有的 MARS 上游 `run_experiment.py`，采用其中的线性窗口上限计算方式。滞回的等号边界按你的明确要求处理。

| KV 使用率 | 默认窗口上限 | 过载状态行为 |
|---|---:|---|
| 85% | 30 | 保持原过载状态 |
| 87.5% | 17 | 保持原过载状态 |
| 89% | 9 | 保持原过载状态 |
| 90% | 4 | 保持原过载状态 |
| 超过 90% | 4 | 进入过载状态 |
| 低于 85% | 30 | 解除过载，恢复加性增长 |

这里的窗口上限与当前实际窗口是两个概念，实际窗口仍然受原有 AIMD 规则约束。

### 4. ReqGate 与 ALLW

四个 runner 中的 ReqGate 现为严格的单变量消融。

| 配置 | Horizon / v8 | ReqGate |
|---|---|---|
| Scheduler | `PrioGateScheduler` | `PrioGateScheduler` |
| `ORDER` | 1 | 1 |
| `V8` | 1 | 1 |
| `ALLW` | 1 | 1 |
| `V8RULE` | horizon | horizon |
| `V7RESID` | 0 | 0 |
| 客户端 rank mode | v8 | v8 |
| 发送程序 ID | 是 | 否 |

`backoff` 和 `norevive` 原先缺少部分 `v8_point`、`v8_nocensor`、`v8_flatkm` 及敏感性分析分支。为满足 Item 12 对四个脚本的共同要求，已依据另外两个脚本的现有配置补齐这些分支及其参数传递。

`_aw_movable()` 和 `_merge_skipped_waiting()` 的既有实现经源码核查和测试后符合要求，因此保留了这两个方法原文。

已验证以下行为。

- `WAITING_FOR_REMOTE_KVS` 不被合并。
- `WAITING_FOR_STREAMING_REQ` 不被合并。
- 尚未准备好、返回异常或 grammar 为空的结构化请求不被合并。
- 已准备好的结构化请求能够进入统一排序。
- 调度器异常时，被暂缓的请求能按顺序回插，且不会重复入队或泄漏运行槽位。

## 三、单元测试和复测结果

### 3.1 测试文件

| 文件 | 处理情况 |
|---|---|
| [test_v9_baselines_and_workloads.py](D:/cs研究/tests/test_v9_baselines_and_workloads.py) | 更新现有 ThunderAgent 测试断言，保留其他测试 |
| [test_v9_engineering_fixes.py](D:/cs研究/tests/test_v9_engineering_fixes.py) | 新增 92 个参数化及独立回归测试，覆盖全部 10 项修改 |

### 3.2 实际运行结果

已执行你指定的完整测试命令。

```powershell
python -m pytest D:\cs研究\tests
```

该命令在修改前后均遇到 6 个既有测试收集错误。为完整执行测试，我进一步按照各子项目拆分独立 Python 进程运行，避免同名模块污染。

| 测试范围 | 通过 | 失败 | 跳过 |
|---|---:|---:|---:|
| **v9 专项测试，两个测试文件** | **97** | **0** | **0** |
| `branching_workloads_20261210` 既有测试 | 150 | 1 | 3 |
| `cdag_foundations_20261116` | 24 | 0 | 0 |
| `cdag_refinement_20261116` | 22 | 0 | 0 |
| `global_queue_20261117` | 37 | 0 | 0 |
| `scheduling_matrix_20261117` | 20 | 0 | 0 |
| `thunderagent_20261116` | 65 | 0 | 0 |
| **分组复测合计** | **415** | **1** | **3** |

最后一次将 branching 既有测试与两个 v9 测试文件合并运行，结果为 **247 passed、1 failed、3 skipped，耗时 26.19 秒**，与分组结果一致。

### 3.3 Bash 语法检查

本机具有 Git Bash 5.2.37，已实际执行 `bash -n`，共检查两轮。

| 脚本 | 最终结果 |
|---|---|
| `cluster/ab_gate_v9.sh` | ✅ PASS |
| `cluster/ab_gate_v9_backoff.sh` | ✅ PASS |
| `cluster/ab_gate_v9_a800.sh` | ✅ PASS |
| `cluster/ab_gate_v9_norevive.sh` | ✅ PASS |

另外执行了 Bash 参数构造片段，验证了 JSON 参数引号、YaRN 覆写、实验臂选择、ALLW 开关及 ReqGate 的配置一致性。

### 3.4 额外集成自检

| 检查内容 | 结果 |
|---|---|
| 修改过的 Python 文件编译检查 | ✅ 通过 |
| 文件换行及行尾空白检查 | ✅ 通过 |
| `run_workload.py --help` 新参数注册 | ✅ 通过 |
| 本地模拟 OpenAI HTTP 接口，实际发出 24 次请求 | ✅ 通过 |
| SWE 两种负载的 Horizon / ReqGate 请求体对照 | ✅ 去除程序 ID 后完全一致 |
| vLLM 0.30 源码上的 MARS 调度补丁 | ✅ 5 个锚点均唯一匹配，补丁后可编译 |
| 使用 vLLM 0.30 原始 `FCFSRequestQueue` 类运行队列测试 | ✅ 3 项通过 |
| vLLM 原始 grammar promotion 方法 | ✅ 就绪请求合并后正常晋升 |
| vLLM 原始 `AsyncScheduler` 配合模拟基础调度器 | ✅ 输出占位符与调度参数检查通过 |

## 四、复测发现的问题与尚存边界

### 1. 一个既有测试断言与 Item 13 直接冲突

失败位置为 [test_branching_workloads.py:2291](D:/cs研究/tests/branching_workloads_20261210/test_branching_workloads.py:2291)。

测试名为 `TestAllWaiting.test_cached_lost_while_waiting_for_a_structured_call`。

我使用该旧测试本身的请求对象和模拟调度器，逐步复现了以下过程。

| 调度步骤 | HBM 状态 | 实际剩余预填充 | 调度结果 | 累计缓存损失 |
|---|---|---:|---|---:|
| 第 1 步 | 命中 15,008 token | 592 | 短请求 `a` 先获准入 | 0 |
| 第 2 步 | 缓存已全部逐出 | 15,600 | Horizon 暂缓 `swe` | 0 |
| 第 3 步 | 短请求已结束 | 15,600 | `swe` 正常准入 | 15,008 |

旧测试要求第 2 步立即准入。原实现对无 offload 请求使用了客户端的 `600` token 提示，导致缓存被完全逐出后仍然大幅低估重算量，这正是 Item 13 要修复的缺陷。

**当前实现符合 Item 13 的要求，且缓存损失最终正确统计为 15,008 token。**

由于该旧测试文件位于你指定的测试修改范围之外，我保留了它的原始内容。已在允许的新测试文件中补充对应的 [完整三阶段回归测试](D:/cs研究/tests/test_v9_engineering_fixes.py:789)，该测试通过。

### 2. 全仓 pytest 存在既有导入冲突

原始全仓命令最终报告 `381 items / 6 errors`，在收集阶段中止。主要原因包括：

- 不同子项目存在同名的 `test_analysis.py`、`test_gpu.py` 和 `test_replay.py`。
- `scheduling_matrix` 加载到了 `cdag_refinement` 的 `prepare.py`。
- 尝试 `--import-mode=importlib` 后，仍有 `analyze.py` 和 `prepare.py` 的跨项目导入冲突。

这些问题在本次修改前已经复现。未修改范围外的测试组织、模块名称或 pytest 配置。

### 3. 一个旧子项目存在毫秒级时序测试波动

`scheduling_matrix_20261117/test_runner.py:56` 的 `test_four_replica_parallel_join_no_dropped_calls` 在一次复测中出现 1 毫秒的时序断言失败。

随后连续三次独立复跑均为 **20 passed**。本机 Python 的 `time.monotonic()` 使用 `GetTickCount64()`，报告分辨率为 15.625 毫秒，该用例存在平台计时精度风险。未修改这个子项目。

### 4. 真实 GPU 环境仍有待验证的边界

本机未安装完整的 vLLM，因此既有测试中的 3 个 vLLM 环境依赖用例自动跳过。已利用工作区内的 vLLM 0.30 源码补充兼容性验证，但尚未在真实 GPU 上启动模型。

仍需留意以下实验边界。

- **YaRN 与显存容量**：窗口扩展后，实际模型启动能力和可用 KV 容量仍取决于部署环境。
- **SWE 极端长输入**：安全阀能够提前触发标准压缩，但初始仓库提示本身已经超窗，或单次异常巨大的工具返回直接耗尽预留空间时，仍可能发生 HTTP 400。本次没有引入额外的文本截断策略。
- **锁定轨迹与安全阀**：常规压缩轮次使用固定预算。若某实验臂的真实 token 用量率先超过安全上限，仍会提前执行安全压缩，这是保证请求安全所保留的例外。

## 五、严格约束核对

已使用修改前保存的内容逐项比对。

| 保护项 | 结果 |
|---|---|
| 文件名包含 `manonly` 的文件 | ✅ 未读取、创建或修改 |
| `all6_uniform` 六类组成及分层混合逻辑 | ✅ 原文一致 |
| `workloads/sandbox.py` | ✅ 未修改 |
| `AutellixScheduler` 及 `AUTELLIX_DISPLACE=0` | ✅ 未修改 |
| `Pr65283Scheduler`、`CadenceScheduler` | ✅ 未修改 |
| `analysis/estimator_audit.py` | ✅ 未修改 |
| `workloads/dag_record.py` | ✅ 未修改 |
| 各 `queue_v9_*.sh` | ✅ 未修改 |
| runner 跳过、恢复、截止时间及进程管理逻辑 | ✅ 与修改前一致 |
| ThunderAgent 默认超参数 | ✅ 原文一致 |
| MARS 默认超参数、量子及老化常量 | ✅ 原文一致 |
| Git 提交及暂存 | ✅ 未执行 |

**最终结论：10 项指定代码修复已经落实，97 个 v9 专项测试全部通过，4 个脚本语法检查全部通过。** 分组全仓复测共 415 个通过、1 个旧断言冲突、3 个环境依赖跳过。当前没有通过调整基线超参数、修改受保护对象或绕开新逻辑来消除测试失败。