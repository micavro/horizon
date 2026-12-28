# Horizon Experiment Results Archive (`experiment_results/`)

本目录包含 **Horizon** 截至 2026-12-27 的**完整全量真机实验结果**（覆盖 v8 归档表、v9、v10 四模型主实验与到达率扫描、Standalone-6 单类隔离、v11 机制修复与三组件消融、v12/v12.4.1 统一理论及 8×A800 70B 三种子五臂消融、以及 4×8B 多副本 Horizon-MR 客户端与路由原始日志），按波次无损打包（单个压缩包均 < 47 MB，兼容 Overleaf 上传且可直接解压）。

> 完整实验代码库、测试套件、论文源码与解压态原始数据也已同步至 GitHub：`https://github.com/micavro/horizon`

---

## 压缩包清单（共 12 个，合计 ~394 MB 压缩 / ~2.84 GB 原始真机日志）

| 文件名 | 压缩大小 | 包含内容（完整保留，未做主观筛选） |
|---|---:|---|
| **`00_summary_tables_motivation_figures_v8.zip`** | 5.88 MB | 汇总 CSV 表、**动机图专用数据 (`motivation_data/`)**、全部当前论文矢量图与绘图脚本、`paper_metrics.json`、`all_experiments_summary.json`、离线交互看板 `experiment_tracker_offline.html`、`v8_tables`（44 组 v8 真机汇总表）、多副本设计文档与相关工作对比表 |
| **`01a_raw_v10_main_a800_70b_106b.zip`** | 20.56 MB | v10 主实验 8×A800 原始日志：Llama-3.3-70B（`all6_uniform` / `suite_mixed` / `swebench_verified`）+ GLM-4.5-Air 106B（`all6_uniform`）完整 `.jsonl` + `.prom` + `.log` |
| **`01b_raw_v10_main_a6000_30b_8b.zip`** | 46.09 MB | v10 主实验 A6000 原始日志：Qwen3-30B-A3B（TP2）+ Llama-3.1-8B（TP1）全套基线完整 `.jsonl` + `.prom` + `.log` |
| **`02a_raw_v10_extra_sweeps_and_106b.zip`** | 31.62 MB | v10 扩展原始日志：8B & 30B-MoE 到达率扫描（`ab_sweep`）+ GLM-4.5-Air 106B 大规模高载（`glm45air_largen`, `glm45air_r055`） |
| **`02b_raw_v10_extra_ab_diag.zip`** | 20.41 MB | v10 诊断对比原始日志（`ab_diag` 全部 13 组对照会话） |
| **`03_raw_standalone6_12cells_96runs.zip`** | 41.60 MB | Standalone-6 单类隔离原始日志：6 类工作流 × 2 模型（MoE/8B）× 8 调度臂 = 96 次完整真机运行 |
| **`04_raw_v11_fix2_and_3comp_abl.zip`** | 38.62 MB | v11 机制改进（Fix ② 关键路径 max 聚合 + Fix ③）及干净正交三组件消融原始日志 |
| **`05a_raw_v12_70b_main_and_3seed_abl.zip`** | 34.60 MB | **最新 v12 / v12.4.1 8×A800 Llama-3.3-70B 全量原始日志**：含 `v12_4_1_abl_70b_{swe,suite,all6}_s{61,62,63}` 全部 9 组三种子五臂单开关消融（45 次真机运行）及各版本迭代记录 |
| **`05b_raw_v12_moe_and_8b_all.zip`** | 38.90 MB | v12 / v12.4.1 Qwen3-30B-A3B 与 Llama-3.1-8B（含 CPU 卸载与纯 HBM No-Offload、三种子与五臂消融、诊断臂）全量原始日志 |
| **`06a_raw_mr_v11_4x8b_baselines.zip`** | 26.84 MB | 多副本 4×Llama-3.1-8B（8×A800）v11 全基线对比（RR / JSQ / Sticky / CacheAware / Autellix-MR / ThunderAgent-MR / 2×2 因子对照 / Horizon-MR v11），含客户端 `.jsonl`、合并与逐副本 `.prom` 及 `router-*.jsonl` 路由决策明细 |
| **`06b_raw_mr_v12_4x8b_unified.zip`** | 43.60 MB | 多副本 4×Llama-3.1-8B（8×A800）v12 统一理论路由 + 引擎（`horizon_mr_u+v12_unified` / `v8_fix2` / `fcfs`）各版本全量客户端与 `router-*.jsonl` 原始日志 |
| **`07_raw_v9_results.zip`** | 45.09 MB | v9 阶段全量原始真机日志（`.jsonl` + `.prom`） |

---

## 动机图与快速审阅入口（位于 `00_summary_tables_motivation_figures_v8.zip`）

- `summary/motivation_data/01_step_inflation_microbench.csv`：纯 decode vs 混批 8K prefill 单步延迟膨胀（22.4× / 44.3×）
- `summary/motivation_data/02_branching_scheduling_gap.csv`：6 组分支工作流 Queue-Only / Req-Gate / Horizon 对比
- `summary/motivation_data/03_workload_heterogeneity_profiles.csv`：6 类工作流调用数、扇出宽度、Prompt/输出重尾分布与 FCFS JCT
- `summary/motivation_data/04_per_class_interference_and_speedup.csv`：混合负载下各工作流类别的 JCT / TTFT / TPOT / HBM 命中率拆解
- `summary/motivation_data/05_per_call_latency_sample.csv.gz`：逐次 LLM 调用粒度延迟明细（适合画 CDF / 散点图）
- `summary/tables_csv/05b_v12_4_1_70b_3seed_ablation_summary.csv`：8×A800 70B 三种子五臂单开关消融均值±标准差汇总表
- `summary/tables_csv/06_multi_replica_4x8b_a800.csv`：4×8B 多副本全臂汇总表
- `summary/interactive_dashboard/experiment_tracker_offline.html`：浏览器离线交互实验看板

---

## 最新亮点速览：8×A800 Llama-3.3-70B 三种子（s61/s62/s63）五臂单开关消融（v12.4.1）

| Workload (8×A800 70B) | Arm | s61 (s) | s62 (s) | s63 (s) | 3-Seed Mean ± Std (s) | Δ vs Full (%) | Preemptions (3 seeds) |
|---|---|---:|---:|---:|---:|---:|---:|
| swebench_verified | `v12_unified` | 566.98 | 691.61 | 578.76 | **612.45 ± 68.81** | +0.00% | 0 |
| swebench_verified | `v12_unified_e1sum` | 567.38 | 691.58 | 571.52 | **610.16 ± 70.54** | -0.37% | 0 |
| swebench_verified | `v12_unified_noren` | 749.59 | 893.68 | 706.48 | **783.25 ± 98.03** | +27.89% | 0 |
| swebench_verified | `v12_unified_phi0` | 627.0 | 693.03 | 579.63 | **633.22 ± 56.96** | +3.39% | 1 |
| swebench_verified | `v12_unified_noe3` | 558.72 | 673.47 | 579.61 | **603.93 ± 61.12** | -1.39% | 0 |
| suite_mixed | `v12_unified` | 328.46 | 285.77 | 281.05 | **298.43 ± 26.12** | +0.00% | 0 |
| suite_mixed | `v12_unified_e1sum` | 356.39 | 297.33 | 286.68 | **313.47 ± 37.55** | +5.04% | 0 |
| suite_mixed | `v12_unified_noren` | 356.97 | 323.0 | 314.97 | **331.65 ± 22.30** | +11.13% | 0 |
| suite_mixed | `v12_unified_phi0` | 351.32 | 318.77 | 299.92 | **323.34 ± 26.00** | +8.35% | 0 |
| suite_mixed | `v12_unified_noe3` | 319.81 | 283.36 | 290.35 | **297.84 ± 19.34** | -0.20% | 0 |
| all6_uniform | `v12_unified` | 533.78 | 606.31 | 645.16 | **595.08 ± 56.53** | +0.00% | 0 |
| all6_uniform | `v12_unified_e1sum` | 529.88 | 587.95 | 645.91 | **587.91 ± 58.02** | -1.20% | 0 |
| all6_uniform | `v12_unified_noren` | 572.51 | 584.47 | 655.78 | **604.25 ± 45.02** | +1.54% | 0 |
| all6_uniform | `v12_unified_phi0` | 539.63 | 608.73 | 651.97 | **600.11 ± 56.66** | +0.84% | 0 |
| all6_uniform | `v12_unified_noe3` | 519.25 | 585.94 | 622.91 | **576.03 ± 52.54** | -3.20% | 0 |
