# Horizon: Program-Aware Iteration Scheduling & Multi-Replica Routing for Agentic LLM Serving

This repository contains the complete implementation, test suite, real-GPU experiment logs, distilled analysis tables, motivation-figure datasets, and manuscript sources for **Horizon** (single-engine vLLM V1 scheduler + multi-replica cluster router for agentic LLM workflows).

## Repository Structure

```text
horizon/
├── code/                      # Complete Horizon implementation & benchmark harness
│   ├── engine_hook/           # vLLM V1 in-engine scheduler hooks (v8_core.py, prio_gate.py, baselines.py, mars.py)
│   ├── router/                # Multi-replica Horizon-MR router (cost_model.py, policies.py, prefix_index.py, replica_router.py, state.py)
│   ├── workloads/             # 6 agentic workflow generators, SWE-bench Verified prompts, outer-loop baselines (CONCUR/MARS/ThunderAgent)
│   ├── cluster/               # Real-GPU A6000 & 8×A800 deployment, calibration, and matrix launch scripts
│   ├── analysis/              # Report builders, telemetry, multi-replica evaluator (mr_report.py), simulators
│   ├── plans/                 # Multi-replica unified design specification
│   └── README.md              # Detailed round-by-round engineering and mechanism log
├── tests/                     # Unit & differential test suites (single-engine v8/v11/v12 + multi-replica router)
├── paper/
│   ├── atc2027/               # Full USENIX ATC / ACM SIGPLAN LaTeX draft (en/zh), figures, extraction & plotting scripts
│   └── iwqos2027/             # IEEE IWQoS LaTeX draft (en/zh), figures, extraction & plotting scripts
├── results/
│   ├── summary/               # Distilled CSV tables, motivation_data/, all_experiments_summary.json, offline interactive dashboard
│   ├── v8_tables/             # Archival v8 44-config matrix summary tables
│   ├── v10_results/           # Full v10 4-model main baselines (70B, 30B-MoE, 8B, 106B-MoE) raw .jsonl + .prom logs
│   ├── v10_extra_results/     # Arrival-rate sweeps, GLM-4.5-Air 106B large-N, diagnostics
│   ├── standalone6_results/   # 12 single-class standalone ablations (6 classes × 2 models × 8 arms = 96 runs)
│   ├── v11_fix_results/       # v11 Fix② + 3-comp ablations + v12/v12.4.1 unified E1–E3 + 8×A800 70B 3-seed 5-arm ablations
│   └── v11_mr_results/        # Multi-replica 4×Llama-3.1-8B on 8×A800 (client + router-*.jsonl traces)
└── docs/                      # Mechanism guide PDF, related-work comparison table, and v12 technical slide deck
```

## Quick Start

- **Browse all results interactively**: open `results/summary/interactive_dashboard/experiment_tracker_offline.html` in any browser.
- **Plot motivation figures & summary tables**: see `results/summary/README.md`, `results/summary/motivation_data/`, and `results/summary/tables_csv/`.
- **Run unit tests**:
  ```bash
  python -m pytest tests/
  ```
- **Re-generate paper figures**:
  ```bash
  python paper/atc2027/scripts/generate_paper_figures.py
  ```

## Key Experimental Suites Included

1. **v10 Main Evaluation (4 Model Families, 8B–106B)**: Llama-3.3-70B (8×A800 TP8), GLM-4.5-Air 106B-A12B (8×A800 TP8), Qwen3-30B-A3B (2×A6000 TP2), Llama-3.1-8B (1×A6000 TP1) against FCFS, Req-SJF, Prog-SJF, Autellix, MARS, CONCUR, and ThunderAgent.
2. **v10 Arrival-Rate Sweeps & Standalone-6 Single-Class Ablations**: 10 arrival-rate sweep cells + 96 single-class isolation runs.
3. **v11 & v12.4.1 Unified Theory (E1 / E2 Theorem 1' / E3) & 5-Arm Single-Toggle Ablations**: Including complete 3-seed (`s61`, `s62`, `s63`) 5-arm ablations (`v12_unified`, `e1sum`, `noren`, `phi0`, `noe3`) on 8×A800 Llama-3.3-70B across `swebench_verified`, `suite_mixed`, and `all6_uniform`, plus Qwen3-30B-A3B and Llama-3.1-8B (offload & no-offload).
4. **Multi-Replica Horizon-MR (4×Llama-3.1-8B on 8×A800)**: Comparing RR, JSQ, Sticky, CacheAware, Autellix-MR, ThunderAgent-MR, 2×2 factorial controls, and Horizon-MR (v11 & v12) with complete client and router traces.
