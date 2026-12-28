# Horizon Experiment Results Bundle (ATC / IWQoS)

本压缩包汇总了 **Horizon** 截至 2026-12-27 的全部真机实验数据、动机图专用数据表、论文图表与绘图脚本、多副本（Multi-Replica）实验结果以及最新的 **v12.4.1 统一理论（E1/E2 Theorem 1'/E3）+ 8×A800 70B 三种子五臂消融** 结果。

> 完整原始逐程序 `.jsonl` / `.prom` 日志（约 2.5 GB 未压缩）与完整实验代码库已同步上传至 GitHub 仓库：`https://github.com/micavro/horizon`

---

## 目录结构与用途指引

### 1. `motivation_data/` —— 动机图（Motivation Figures）直接绘图数据
可直接用 Python / matplotlib / Origin / Excel 绘制作图：
- **`01_step_inflation_microbench.csv`**：单卡/双卡纯 decode vs 混批一个 8,192-token prefill chunk 的单步延迟膨胀微基准（Qwen3-30B-A3B TP2 **22.4×**，Llama-3.1-8B TP1 **44.3×**）。
- **`02_branching_scheduling_gap.csv`**：6 组分支类工作流（Tree Search / Deep Research / Multi-Wave DR × MoE & 8B）下 FCFS vs Queue-Only vs Req-Level Gate vs Horizon 的归一化 JCT 对比（说明请求级调度在分支汇聚点失效）。
- **`03_workload_heterogeneity_profiles.csv`**：真实 v10 负载下 6 类智能体工作流（`api_agent` / `swe_loop` / `deep_research` / `dr_multiwave` / `tree_search` / `pipeline` / `swebench_verified`）的调用次数、最大扇出宽度、prompt 长度分布、输出长度重尾特征（P50/P90/P99/Max/CV）与 FCFS JCT 分布，适合绘制工作流异构性与输出重尾动机图。
- **`04_per_class_interference_and_speedup.csv`**：混合工作流中各类智能体在 FCFS、Autellix、MARS、CONCUR、ThunderAgent、Horizon 下的分类 JCT、TTFT、TPOT（ms）、HBM 前缀命中率与重算 token 量，适合绘制跨工作流 Prefill–Decode 干扰与短程序长尾拉伸动机图。
- **`05_per_call_latency_sample.csv.gz`**：逐次 LLM 调用粒度的 `(prompt_tok, cached_tok, uncached_tok, out_tok, ttft_s, latency_s, tpot_ms)` 明细表，可直接绘制 CDF / 散点图 / 分箱小提琴图。

### 2. `tables_csv/` —— 全部实验汇总表（可直接审阅或作图）
- **`01_v10_main_4models_e2e.csv`**：v10 主实验（Llama-3.3-70B、GLM-4.5-Air 106B、Qwen3-30B-A3B、Llama-3.1-8B 四个模型族，含全部外部基线 Autellix / MARS / CONCUR / ThunderAgent / Req-SJF / Prog-SJF / Horizon）。
- **`02_v10_arrival_rate_sweeps.csv`**：到达率扫描实验（Llama-8B & Qwen3-30B-A3B 五档负载曲线）。
- **`03_standalone6_single_class.csv`**：12 组单类工作流隔离消融（6 类工作流 × 2 模型 × 8 臂 = 96 次真机运行）。
- **`04_v11_fix2_and_3comp_ablations.csv`**：v11 机制改进（Fix ② 关键路径 max 聚合 + 干净正交三组件消融）。
- **`05_v12_unified_and_5arm_ablations.csv`**：v12 / v12.4.1 统一理论（E1 关键路径 + E2 定理 1' 服务转移加权更新交换 + E3 并发驻留工作集拐点）跨 70B / 30B-MoE / 8B 全量结果。
- **`05b_v12_4_1_70b_3seed_ablation_summary.csv`**：最新完成的 **8×A800 Llama-3.3-70B 三种子（s61/s62/s63）五臂单开关消融均值±标准差汇总**（见下表）。
- **`06_multi_replica_4x8b_a800.csv`**：多副本实验（8×A800 上 4×Llama-3.1-8B 副本，`all6_uniform` & `suite_mixed`，对比 RR / JSQ / Sticky / CacheAware / Autellix-MR / ThunderAgent-MR / 2×2 因子对照 / Horizon-MR v11 & v12，含路由迁移/溢出/开销统计）。
- **`07_per_program_v10_v12_mr.csv.gz`**：全部关键 v10 + v12.4.1 + 多副本实验的逐程序（per-program）JCT 与 token 明细（适合画任意 CDF / bootstrap CI / 分位数对比）。

### 3. `figures_and_scripts/`
- 当前 ATC / IWQoS 论文全套矢量 PDF 与 300-DPI PNG 图表（`fig1_step_inflation`, `fig2_scheduling_gap`, `fig1_motivation`, `fig2_architecture`, `fig3_main_e2e`, `fig4_arrival_scaling`, `fig5_ablation_mechanism`, `fig6_locality_tail`）。
- 指标提取与绘图脚本：`extract_paper_metrics.py`、`generate_paper_figures.py`、`mr_report.py`、`paper_metrics.json`。

### 4. `interactive_dashboard/`
- **`experiment_tracker_offline.html`**：离线自包含交互式实验看板，浏览器直接双击打开即可按模型/负载/版本筛选对比所有实验曲线与指标。

### 5. `design_notes/`
- `multi-replica-horizon-design-20261224.md`：Horizon-MR 多副本统一路由设计文档与文献对比。
- `related-work-comparison-table-en.md`：相关工作对比表。
- `v8-horizon-mechanism-guide.pdf`：Horizon 机制详解文档。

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
| suite_mixed | `v12_unified_noren` | 356.97 | 323.0 | 314.97 | **331.65 ± 22.3** | +11.13% | 0 |
| suite_mixed | `v12_unified_phi0` | 351.32 | 318.77 | 299.92 | **323.34 ± 26.0** | +8.35% | 0 |
| suite_mixed | `v12_unified_noe3` | 319.81 | 283.36 | 290.35 | **297.84 ± 19.34** | -0.20% | 0 |
| all6_uniform | `v12_unified` | 533.78 | 606.31 | 645.16 | **595.08 ± 56.53** | +0.00% | 0 |
| all6_uniform | `v12_unified_e1sum` | 529.88 | 587.95 | 645.91 | **587.91 ± 58.02** | -1.20% | 0 |
| all6_uniform | `v12_unified_noren` | 572.51 | 584.47 | 655.78 | **604.25 ± 45.02** | +1.54% | 0 |
| all6_uniform | `v12_unified_phi0` | 539.63 | 608.73 | 651.97 | **600.11 ± 56.66** | +0.84% | 0 |
| all6_uniform | `v12_unified_noe3` | 519.25 | 585.94 | 622.91 | **576.03 ± 52.54** | -3.20% | 0 |
