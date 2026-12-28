# Pause & Resume Manifest (Updated 2026-12-15T02:58Z)

All `lhy` experiment chains, `ab_gate_v8.sh`, `run_workload.py`, and `vllm serve` processes on `asus01`, `asus03`, and `asus04` were cleanly stopped at **2026-12-15T02:58 UTC** per user instruction (`立刻暂停所有实验`). `asus02` was untouched (occupied by foreign user `sdn`). All completed arms on disk (those with `metrics-<arm>-after.prom`) are preserved intact.

## Exact Breakpoints at Pause Time

| Node / GPU | Interrupted Run (Incomplete Arm) | Already Completed Arms in That Dir | Remaining Queue (On-Disk Scripts Preserved in `/home/lhy/branching/ab/`) |
|---|---|---|---|
| `asus01` (MoE TP2) | `v8h_suite_mixed_s62_nooff` (`fcfs` interrupted) | none | Rest of `chain_wave4_asus01.sh` (from #3 `v8h_suite_mixed_s62_nooff` onward: `r015`, `r045`, `s61`, `s63`, `drlock s33/s55/s33_nooff`) → `chain_wave5_asus01.sh` (`code_v8b`: `v8_budget` Pareto + `cadence_n16`) |
| `asus02` (MoE TP2) | Untouched (foreign user `sdn`) | — | Run `scratch/check_asus02_safe.py` before ever touching `asus02` |
| `asus03` GPU 0 (Dense) | `v8r_llama8b_swe_loop_s61` (`pr65283_n16` interrupted) | `fcfs`, `v8` (`-29.2%`), `v8_ord` (`+0.1%`), `req_gate_ord_resid` (`-21.8%`) | Finish `pr65283_n16`, `autellix_nopreempt` on `v8r_llama8b_swe_loop_s61` → `chain_wave4_asus03_g0.sh` (`dr_multiwave`, `suite_mixed s62/s63`, `tree_lock s62/s63`) → `chain_wave5_asus03_g0.sh` (`code_v8b`: `tree_lock` budget + `swe_loop` ctrl) |
| `asus03` GPU 1 (Dense) | `v8h_llama8b_suite_mixed_s61_nooff` (`v8_ord` interrupted) | `fcfs` (51/80 ok), `v8` horizon (68/80 ok, **-47.2%** paired) | Finish `v8_ord`, `req_gate_ord_resid`, `pr65283_n16`, `mars_engine_only` on `v8h_llama8b_suite_mixed_s61_nooff` → rest of `chain_wave4_asus03_g1.sh` (`drlock s33/s55_nooff`) → `chain_wave5_asus03_g1.sh` (`code_v8b`: `suite_mixed s61` budget + `cadence_n16`) |
| `asus04` GPU 0 (Dense) | `v8r_llama8b_drlock_s33` (`pr65283_n16` interrupted) | `fcfs`, `v8` (`-48.2%`), `v8_ord` (`-42.9%`), `req_gate_ord_resid` (`-18.4%`) | Finish `pr65283_n16` on `v8r_llama8b_drlock_s33` → `v8r_llama8b_drlock_s55` → `chain_wave4_asus04_g0.sh` (`drlock s44/33/55` horizon + `OFFLOAD=20/100` tier curve) |
| `asus04` GPU 1 (Dense) | `v8h_llama8b_suite_mixed_s61_r006` (`pr65283_n16` interrupted) | `fcfs`, `v8` (`-37.6%`), `v8_ord` (`-43.1%`), `req_gate_ord_resid` (`-22.9%`) | Finish `pr65283_n16` on `v8h_llama8b_suite_mixed_s61_r006` → rest of `chain_wave4_asus04_g1.sh` (`r014`, `swe_loop_s62`, `pipeline_s62`) → `chain_wave5_asus04_g1.sh` (`code_v8b`: `pipeline` ctrl) |

## Completed Since Round 12 Local Sync (`outputs/v8_tables/` not yet re-pulled)
- `asus01`: `v8h_dr_multiwave_s61` (`v8 horizon -22.8%`), `v8h_mixed_s33_nooff` (`v8 horizon -26.9%`)
- `asus03`: `v8h_llama8b_suite_mixed_s61_nooff` (`fcfs` + `v8 horizon -47.2%`, 68/80 vs 51/80 ok), `v8r_llama8b_swe_loop_s61` (`v8_ord`, `req_gate_ord_resid`)
- `asus04`: `v8r_llama8b_drlock_s33` (`v8_ord`, `req_gate_ord_resid`), `v8h_llama8b_suite_mixed_s61_r006` (`v8_ord`, `req_gate_ord_resid`)

## Notes for Resumption
- `code_v8` and `code_v8b` are both staged cleanly on `asus01`, `asus03`, `asus04`.
- Retrieval servers (`port 8300`) were left untouched.
- When resuming, overwrite only the interrupted arms listed in column 2; do NOT re-run already-completed arms in column 3.
