| trace | arm | HBM hit share | HBM hits (M tok) | CPU-tier hits (M) | PCIe load TB | PCIe store TB | async stall s | computed (M) | preempt | gated | pause p95 / max s | diag admitted | cached lost while waiting | aw moved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MoE suite_mixed s62 | fcfs (sprint2 run) | 48.9% | 32.41 | 26.85 | 2.64 | 0.69 | 819 | 7.08 | 10 |  |  |  |  |  |
| MoE suite_mixed s62 | v8 sprint2 | 53.1% | 35.17 | 25.85 | 2.55 | 0.51 | 3619 | 5.23 | 8 | 0.47 | 659.02 / 1384.75 |  |  |  |
| MoE suite_mixed s62 | autellix_nopreempt | 46.6% | 30.86 | 30.22 | 2.97 | 0.5 | 879 | 5.16 | 6 |  |  |  |  |  |
| MoE suite_mixed s62 | mars_engine_only | 53.2% | 35.31 | 25.59 | 2.52 | 0.53 | 1059 | 5.5 | 10 |  |  |  |  |  |
| MoE suite_mixed s62 | pr65283_n16 | 81.6% | 54.08 | 6.92 | 0.68 | 0.51 | 809 | 5.27 | 0 |  |  |  |  |  |
| MoE suite_mixed s62 | req_gate_ord_resid | 58.0% | 38.52 | 22.64 | 2.23 | 0.51 | 428 | 5.26 | 7 | 0.55 | None / None |  |  |  |
| MoE suite_mixed s62 | v8_ord | 52.2% | 34.73 | 26.51 | 2.61 | 0.51 | 854 | 5.28 | 12 |  |  |  |  |  |
| MoE suite_mixed s62 | fcfs (horizon run) | 48.7% | 32.32 | 26.82 | 2.64 | 0.7 | 1547 | 7.2 | 8 |  |  |  |  |  |
| MoE suite_mixed s62 | v8 horizon | 77.7% | 51.7 | 9.62 | 0.95 | 0.5 | 338 | 5.18 | 5 | 0.68 | 1388.78 / 1670.87 |  |  |  |
| MoE swe_loop s61 | fcfs (sprint2 run) | 68.1% | 74.31 | 31.47 | 3.1 | 0.32 | 184 | 3.3 | 8 |  |  |  |  |  |
| MoE swe_loop s61 | v8 sprint2 | 72.1% | 80.86 | 27.91 | 2.76 | 0.33 | 167 | 3.44 | 18 | 0.14 | 290.92 / 372.35 |  |  |  |
| MoE swe_loop s61 | pr65283_n16 | 78.3% | 88.02 | 20.57 | 2.02 | 0.38 | 281 | 3.87 | 4 |  |  |  |  |  |
| MoE swe_loop s61 | req_gate_ord_resid | 84.9% | 95.66 | 13.54 | 1.33 | 0.33 | 59 | 3.45 | 0 | 0.44 | None / None |  |  |  |
| MoE swe_loop s61 | v8_ord | 70.2% | 79.08 | 30.14 | 2.97 | 0.34 | 179 | 3.46 | 4 |  |  |  |  |  |
| MoE swe_loop s61 | fcfs (horizon run) | 65.9% | 72.75 | 34.22 | 3.37 | 0.33 | 156 | 3.37 | 12 |  |  |  |  |  |
| MoE swe_loop s61 | v8 horizon | 78.4% | 85.74 | 20.35 | 2.01 | 0.32 | 100 | 3.33 | 13 | 0.32 | 475.94 / 783.59 |  |  |  |
| MoE dr s44 | fcfs (sprint2 run) | 9.8% | 1.65 | 3.03 | 0.3 | 1.18 | 240 | 12.07 | 0 |  |  |  |  |  |
| MoE dr s44 | v8 sprint2 | 27.3% | 4.57 | 1.68 | 0.17 | 1.03 | 1865 | 10.5 | 7 | 0.64 | 400.15 / 613.64 |  |  |  |
| MoE dr s44 | mars_engine_only | 10.9% | 1.83 | 2.44 | 0.34 | 1.22 | 666 | 12.48 | 60 |  |  |  |  |  |
| MoE dr s44 | pr65283_n16 | 32.7% | 5.49 | 1.05 | 0.1 | 1.0 | 17 | 10.23 | 0 |  |  |  |  |  |
| MoE dr s44 | req_gate_ord_resid | 28.9% | 4.83 | 1.52 | 0.15 | 1.02 | 69 | 10.4 | 0 | 0.65 | None / None |  |  |  |
| MoE dr s44 | v8_ord | 16.3% | 2.72 | 3.84 | 0.38 | 1.0 | 1936 | 10.19 | 0 |  |  |  |  |  |
| MoE dr s44 | fcfs (horizon run) | 9.0% | 1.51 | 3.29 | 0.32 | 1.17 | 372 | 11.95 | 1 |  |  |  |  |  |
| MoE dr s44 | v8 horizon | 30.2% | 5.06 | 1.49 | 0.15 | 1.0 | 626 | 10.2 | 0 | 0.73 | 944.01 / 960.39 |  |  |  |
| MoE dr_multiwave s61 | fcfs (sprint2 run) | 18.3% | 7.58 | 9.54 | 0.95 | 2.39 | 706 | 24.37 | 11 |  |  |  |  |  |
| MoE dr_multiwave s61 | v8 sprint2 | 24.4% | 10.13 | 12.29 | 1.22 | 1.87 | 1206 | 19.05 | 11 | 0.46 | 1109.26 / 1140.02 |  |  |  |
| MoE dr_multiwave s61 | pr65283_n16 | 46.6% | 19.34 | 3.52 | 0.35 | 1.83 | 247 | 18.65 | 0 |  |  |  |  |  |
| MoE dr_multiwave s61 | req_gate_ord_resid | 35.1% | 14.59 | 7.91 | 0.78 | 1.87 | 388 | 19.06 | 3 | 0.47 | None / None |  |  |  |
| MoE dr_multiwave s61 | v8_ord | 22.8% | 9.46 | 13.09 | 1.29 | 1.85 | 2311 | 18.86 | 13 |  |  |  |  |  |
| MoE dr_multiwave s61 | fcfs (horizon run) | 16.9% | 7.01 | 9.32 | 0.92 | 2.47 | 758 | 25.15 | 8 |  |  |  |  |  |
| MoE dr_multiwave s61 | v8 horizon | 41.3% | 17.13 | 5.16 | 0.52 | 1.88 | 1734 | 19.2 | 12 | 0.67 | 1682.52 / 1975.6 |  |  |  |
| MoE dr s44 tight-KV | fcfs (sprint2 run) | 9.2% | 1.55 | 0.0 | 0.0 | 0.0 | 0 | 15.2 | 2 |  |  |  |  |  |
| MoE dr s44 tight-KV | v8 sprint2 | 34.3% | 5.74 | 0.0 | 0.0 | 0.0 | 0 | 11.01 | 0 | 0.72 | 893.29 / 973.98 |  |  |  |
| MoE dr s44 tight-KV | mars_engine_only | 10.3% | 1.73 | 0.0 | 0.0 | 0.0 | 0 | 15.02 | 759 |  |  |  |  |  |
| MoE dr s44 tight-KV | pr65283_n16 | 34.4% | 5.77 | 0.0 | 0.0 | 0.0 | 0 | 10.99 | 0 |  |  |  |  |  |
| MoE dr s44 tight-KV | req_gate_ord_resid | 34.5% | 5.77 | 0.0 | 0.0 | 0.0 | 0 | 10.98 | 0 | 0.68 | None / None |  |  |  |
| MoE dr s44 tight-KV | v8_ord | 17.4% | 2.91 | 0.0 | 0.0 | 0.0 | 0 | 13.84 | 4 |  |  |  |  |  |
| MoE dr s44 tight-KV | fcfs (horizon run) | 9.0% | 1.51 | 0.0 | 0.0 | 0.0 | 0 | 15.25 | 4 |  |  |  |  |  |
| MoE dr s44 tight-KV | v8 horizon | 34.1% | 5.71 | 0.0 | 0.0 | 0.0 | 0 | 11.05 | 1 | 0.76 | 816.43 / 991.9 |  |  |  |
| MoE mixed s33 tight-KV | fcfs (sprint2 run) | 7.1% | 0.36 | 0.0 | 0.0 | 0.0 | 0 | 4.77 | 5 |  |  |  |  |  |
| MoE mixed s33 tight-KV | v8 sprint2 | 20.3% | 1.03 | 0.0 | 0.0 | 0.0 | 0 | 4.07 | 1 | 0.45 | 187.83 / 256.54 |  |  |  |
| MoE mixed s33 tight-KV | pr65283_n16 | 21.0% | 1.08 | 0.0 | 0.0 | 0.0 | 0 | 4.05 | 0 |  |  |  |  |  |
| MoE mixed s33 tight-KV | req_gate_ord_resid | 20.8% | 1.06 | 0.0 | 0.0 | 0.0 | 0 | 4.05 | 0 | 0.42 | None / None |  |  |  |
| MoE mixed s33 tight-KV | v8_ord | 7.0% | 0.36 | 0.0 | 0.0 | 0.0 | 0 | 4.75 | 7 |  |  |  |  |  |
| MoE mixed s33 tight-KV | fcfs (horizon run) | 7.4% | 0.38 | 0.0 | 0.0 | 0.0 | 0 | 4.74 | 2 |  |  |  |  |  |
| MoE mixed s33 tight-KV | v8 horizon | 21.4% | 1.1 | 0.0 | 0.0 | 0.0 | 0 | 4.02 | 0 | 0.8 | 332.42 / 528.43 |  |  |  |
| MoE tree s61 | fcfs (sprint2 run) | 26.5% | 2.16 | 0.25 | 0.02 | 0.56 | 81 | 5.74 | 0 |  |  |  |  |  |
| MoE tree s61 | v8 sprint2 | 27.6% | 2.24 | 0.17 | 0.02 | 0.56 | 77 | 5.71 | 0 | 0.2 | 97.11 / 204.69 |  |  |  |
| MoE tree s61 | pr65283_n16 | 28.4% | 2.21 | 0.1 | 0.01 | 0.54 | 23 | 5.47 | 0 |  |  |  |  |  |
| MoE tree s61 | req_gate_ord_resid | 27.8% | 2.23 | 0.16 | 0.02 | 0.55 | 48 | 5.65 | 0 | 0.23 | None / None |  |  |  |
| MoE tree s61 | v8_ord | 27.0% | 2.19 | 0.2 | 0.02 | 0.56 | 233 | 5.7 | 0 |  |  |  |  |  |
| MoE tree s61 | fcfs (horizon run) | 26.1% | 2.14 | 0.29 | 0.03 | 0.56 | 126 | 5.77 | 0 |  |  |  |  |  |
| MoE tree s61 | v8 horizon | 28.0% | 2.21 | 0.1 | 0.01 | 0.55 | 51 | 5.58 | 0 | 0.62 | 372.49 / 650.31 |  |  |  |
| MoE pipeline r012 s61 | fcfs (sprint2 run) | 20.4% | 1.14 | 0.06 | 0.01 | 0.43 | 98 | 4.42 | 2 |  |  |  |  |  |
| MoE pipeline r012 s61 | v8 sprint2 | 20.4% | 1.14 | 0.04 | 0.0 | 0.43 | 80 | 4.41 | 0 | 0.0 | 1.48 / 1.64 |  |  |  |
| MoE pipeline r012 s61 | pr65283_n16 | 19.1% | 1.07 | 0.12 | 0.01 | 0.43 | 145 | 4.43 | 0 |  |  |  |  |  |
| MoE pipeline r012 s61 | req_gate_ord_resid | 20.6% | 1.16 | 0.04 | 0.0 | 0.43 | 19 | 4.41 | 0 | 0.0 | None / None |  |  |  |
| MoE pipeline r012 s61 | v8_ord | 20.5% | 1.15 | 0.05 | 0.01 | 0.43 | 232 | 4.41 | 1 |  |  |  |  |  |
| MoE pipeline r012 s61 | fcfs (horizon run) | 20.5% | 1.15 | 0.04 | 0.0 | 0.43 | 21 | 4.41 | 0 |  |  |  |  |  |
| MoE pipeline r012 s61 | v8 horizon | 20.5% | 1.15 | 0.04 | 0.0 | 0.43 | 110 | 4.41 | 0 | 0.06 | 30.43 / 61.82 |  |  |  |
| Dense suite_mixed s61 | fcfs (sprint2 run) | 42.5% | 25.18 | 28.8 | 3.79 | 0.69 | 1381 | 5.26 | 18 |  |  |  |  |  |
| Dense suite_mixed s61 | v8 sprint2 | 48.0% | 28.53 | 26.24 | 3.46 | 0.62 | 7092 | 4.61 | 22 | 0.43 | 773.68 / 1855.24 |  |  |  |
| Dense suite_mixed s61 | autellix_nopreempt | 38.6% | 22.91 | 14.57 | 1.92 | 2.87 | 966 | 21.8 | 15 |  |  |  |  |  |
| Dense suite_mixed s61 | mars_engine_only | 42.1% | 24.26 | 14.58 | 2.29 | 2.42 | 937 | 18.73 | 262 |  |  |  |  |  |
| Dense suite_mixed s61 | pr65283_n16 | 68.0% | 40.18 | 14.81 | 1.96 | 0.54 | 2450 | 4.07 | 15 |  |  |  |  |  |
| Dense suite_mixed s61 | req_gate_ord_resid | 48.7% | 28.99 | 26.35 | 3.47 | 0.55 | 1195 | 4.13 | 14 | 0.44 | None / None |  |  |  |
| Dense suite_mixed s61 | v8_ord | 48.6% | 28.73 | 26.15 | 3.45 | 0.56 | 2138 | 4.21 | 23 |  |  |  |  |  |
| Dense suite_mixed s61 | fcfs (horizon run) | 42.7% | 25.25 | 28.26 | 3.73 | 0.74 | 1708 | 5.67 | 22 |  |  |  |  |  |
| Dense suite_mixed s61 | v8 horizon | 52.5% | 31.02 | 24.65 | 3.25 | 0.45 | 1580 | 3.44 | 21 | 0.54 | 1290.83 / 1919.7 |  |  |  |
| Dense suite_mixed s61 r006 (low load) | fcfs (horizon run) | 48.3% | 28.76 | 25.57 | 3.36 | 0.69 | 3366 | 5.19 | 12 |  |  |  |  |  |
| Dense suite_mixed s61 r006 (low load) | v8 horizon | 57.6% | 34.19 | 21.72 | 2.86 | 0.45 | 1312 | 3.42 | 28 | 0.45 | 1074.21 / 2148.69 |  |  |  |
| Dense suite_mixed s61 r006 (low load) | pr65283_n16 | 71.1% | 42.09 | 13.01 | 1.71 | 0.54 | 3400 | 4.1 | 11 |  |  |  |  |  |
| Dense suite_mixed s61 r006 (low load) | req_gate_ord_resid | 52.0% | 30.88 | 24.66 | 3.25 | 0.51 | 850 | 3.86 | 21 | 0.57 | None / None |  |  |  |
| Dense suite_mixed s61 r006 (low load) | v8_ord | 52.3% | 30.95 | 24.53 | 3.23 | 0.48 | 3746 | 3.68 | 19 |  |  |  |  |  |
| Dense suite_mixed s61 tight-KV | fcfs (horizon run) | 48.2% | 25.32 | 0.0 | 0.0 | 0.0 | 0 | 27.22 | 21 |  |  |  |  |  |
| Dense suite_mixed s61 tight-KV | v8 horizon | 53.3% | 24.02 | 0.0 | 0.0 | 0.0 | 0 | 21.04 | 13 | 0.46 | 1631.98 / 1984.42 |  |  |  |
| Dense suite_mixed s61 tight-KV | mars_engine_only | 39.4% | 21.63 | 0.0 | 0.0 | 0.0 | 0 | 33.26 | 2549 |  |  |  |  |  |
| Dense suite_mixed s61 tight-KV | pr65283_n16 | 79.8% | 47.02 | 0.0 | 0.0 | 0.0 | 0 | 11.87 | 43 |  |  |  |  |  |
| Dense suite_mixed s61 tight-KV | req_gate_ord_resid | 50.3% | 16.09 | 0.0 | 0.0 | 0.0 | 0 | 15.92 | 12 | 0.52 | None / None |  |  |  |
| Dense suite_mixed s61 tight-KV | v8_ord | 50.4% | 22.07 | 0.0 | 0.0 | 0.0 | 0 | 21.7 | 2 |  |  |  |  |  |
| Dense tree s61 | fcfs (sprint2 run) | 25.7% | 1.75 | 0.41 | 0.05 | 0.61 | 1729 | 4.66 | 0 |  |  |  |  |  |
| Dense tree s61 | v8 sprint2 | 28.6% | 1.91 | 0.22 | 0.03 | 0.6 | 272 | 4.56 | 0 | 0.07 | 187.33 / 260.74 |  |  |  |
| Dense tree s61 | autellix_nopreempt | 25.3% | 1.74 | 0.39 | 0.05 | 0.62 | 438 | 4.72 | 0 |  |  |  |  |  |
| Dense tree s61 | autellix_q16 | 24.5% | 1.68 | 0.44 | 0.08 | 0.63 | 1856 | 4.76 | 154 |  |  |  |  |  |
| Dense tree s61 | pr65283_n16 | 31.3% | 2.03 | 0.05 | 0.01 | 0.58 | 18 | 4.41 | 0 |  |  |  |  |  |
| Dense tree s61 | req_gate_ord_resid | 29.3% | 1.97 | 0.18 | 0.02 | 0.6 | 134 | 4.58 | 0 | 0.14 | None / None |  |  |  |
| Dense tree s61 | v8_ord | 28.0% | 1.91 | 0.19 | 0.03 | 0.62 | 252 | 4.72 | 3 |  |  |  |  |  |
| Dense tree s61 | fcfs (horizon run) | 26.2% | 1.78 | 0.29 | 0.04 | 0.62 | 655 | 4.7 | 1 |  |  |  |  |  |
| Dense tree s61 | v8 horizon | 30.9% | 2.01 | 0.06 | 0.01 | 0.59 | 38 | 4.44 | 0 | 0.46 | 527.68 / 799.76 |  |  |  |
| Dense mixed s22 | fcfs (sprint2 run) | 10.8% | 0.36 | 0.53 | 0.07 | 0.32 | 5 | 2.42 | 2 |  |  |  |  |  |
| Dense mixed s22 | v8 sprint2 | 20.4% | 0.69 | 0.27 | 0.04 | 0.32 | 4 | 2.41 | 2 | 0.12 | 135.23 / 242.01 |  |  |  |
| Dense mixed s22 | pr65283_n16 | 26.9% | 0.9 | 0.04 | 0.0 | 0.32 | 0 | 2.41 | 0 |  |  |  |  |  |
| Dense mixed s22 | req_gate_ord_resid | 24.4% | 0.83 | 0.16 | 0.02 | 0.32 | 0 | 2.42 | 1 | 0.09 | None / None |  |  |  |
| Dense mixed s22 | v8_ord | 11.4% | 0.39 | 0.58 | 0.08 | 0.32 | 2 | 2.43 | 1 |  |  |  |  |  |
| Dense mixed s22 | fcfs (horizon run) | 12.9% | 0.44 | 0.52 | 0.07 | 0.32 | 2 | 2.42 | 2 |  |  |  |  |  |
| Dense mixed s22 | v8 horizon | 26.3% | 0.86 | 0.02 | 0.0 | 0.32 | 0 | 2.41 | 0 | 0.78 | 396.06 / 482.18 |  |  |  |
| Dense mixed s22 tight-KV | fcfs (sprint2 run) | 12.3% | 0.41 | 0.0 | 0.0 | 0.0 | 0 | 2.95 | 6 |  |  |  |  |  |
| Dense mixed s22 tight-KV | v8 sprint2 | 24.5% | 0.8 | 0.0 | 0.0 | 0.0 | 0 | 2.47 | 1 | 0.35 | 213.58 / 247.39 |  |  |  |
| Dense mixed s22 tight-KV | pr65283_n16 | 25.2% | 0.83 | 0.0 | 0.0 | 0.0 | 0 | 2.45 | 0 |  |  |  |  |  |
| Dense mixed s22 tight-KV | req_gate_ord_resid | 24.8% | 0.82 | 0.0 | 0.0 | 0.0 | 0 | 2.49 | 1 | 0.27 | None / None |  |  |  |
| Dense mixed s22 tight-KV | v8_ord | 13.1% | 0.44 | 0.0 | 0.0 | 0.0 | 0 | 2.95 | 6 |  |  |  |  |  |
| Dense mixed s22 tight-KV | fcfs (horizon run) | 12.1% | 0.4 | 0.0 | 0.0 | 0.0 | 0 | 2.93 | 6 |  |  |  |  |  |
| Dense mixed s22 tight-KV | v8 horizon | 25.5% | 0.83 | 0.0 | 0.0 | 0.0 | 0 | 2.42 | 0 | 0.74 | 376.98 / 476.28 |  |  |  |
| Dense dr s44 tight-KV | fcfs (sprint2 run) | 10.5% | 1.19 | 0.0 | 0.0 | 0.0 | 0 | 10.07 | 4 |  |  |  |  |  |
| Dense dr s44 tight-KV | v8 sprint2 | 27.5% | 3.11 | 0.0 | 0.0 | 0.0 | 0 | 8.17 | 3 | 0.52 | 446.95 / 494.44 |  |  |  |
| Dense dr s44 tight-KV | mars_engine_only | 10.8% | 1.22 | 0.0 | 0.0 | 0.0 | 0 | 10.05 | 721 |  |  |  |  |  |
| Dense dr s44 tight-KV | fcfs (horizon run) | 10.5% | 1.18 | 0.0 | 0.0 | 0.0 | 0 | 10.09 | 3 |  |  |  |  |  |
| Dense dr s44 tight-KV | v8 horizon | 32.3% | 3.64 | 0.0 | 0.0 | 0.0 | 0 | 7.63 | 1 | 0.65 | 600.72 / 844.88 |  |  |  |
| Dense dr s33 | fcfs (sprint2 run) | 7.0% | 1.35 | 1.06 | 0.15 | 2.23 | 641 | 17.03 | 11 |  |  |  |  |  |
| Dense dr s33 | v8 sprint2 | 18.1% | 3.51 | 2.67 | 0.36 | 1.74 | 2804 | 13.25 | 10 | 0.67 | 1225.47 / 1397.08 |  |  |  |
| Dense dr s33 | pr65283_n16 | 25.4% | 4.95 | 1.35 | 0.19 | 1.73 | 131 | 13.16 | 8 |  |  |  |  |  |
| Dense dr s33 | req_gate_ord_resid | 19.4% | 3.76 | 2.51 | 0.33 | 1.73 | 259 | 13.1 | 8 | 0.39 | None / None |  |  |  |
| Dense dr s33 | v8_ord | 11.4% | 2.21 | 3.92 | 0.52 | 1.75 | 3992 | 13.32 | 10 |  |  |  |  |  |
| Dense dr s33 | fcfs (horizon run) | 6.7% | 1.3 | 1.07 | 0.15 | 2.24 | 342 | 17.1 | 9 |  |  |  |  |  |
| Dense dr s33 | v8 horizon | 25.4% | 4.95 | 1.6 | 0.22 | 1.7 | 482 | 12.91 | 9 | 0.68 | 1273.11 / 1990.82 |  |  |  |
| Dense dr s33 | pr65283_n16 | 26.9% | 5.24 | 1.24 | 0.16 | 1.71 | 43 | 13.01 | 1 |  |  |  |  |  |
| Dense dr s33 | req_gate_ord_resid | 18.9% | 3.67 | 2.03 | 0.27 | 1.81 | 435 | 13.75 | 7 | 0.58 | None / None |  |  |  |
| Dense pipeline s61 | fcfs (sprint2 run) | 27.0% | 1.38 | 0.1 | 0.02 | 0.48 | 352 | 3.63 | 19 |  |  |  |  |  |
| Dense pipeline s61 | v8 sprint2 | 28.5% | 1.5 | 0.11 | 0.02 | 0.48 | 695 | 3.65 | 36 | 0.01 | 14.45 / 15.91 |  |  |  |
| Dense pipeline s61 | pr65283_n16 | 29.6% | 1.54 | 0.04 | 0.01 | 0.48 | 44 | 3.64 | 6 |  |  |  |  |  |
| Dense pipeline s61 | req_gate_ord_resid | 28.3% | 1.49 | 0.12 | 0.02 | 0.48 | 115 | 3.65 | 23 | 0.01 | None / None |  |  |  |
| Dense pipeline s61 | v8_ord | 29.1% | 1.52 | 0.08 | 0.02 | 0.48 | 273 | 3.63 | 24 |  |  |  |  |  |
| Dense pipeline s61 | fcfs (horizon run) | 30.5% | 1.65 | 0.12 | 0.02 | 0.48 | 277 | 3.65 | 27 |  |  |  |  |  |
| Dense pipeline s61 | v8 horizon | 28.2% | 1.49 | 0.12 | 0.02 | 0.49 | 1119 | 3.67 | 39 | 0.04 | 14.66 / 138.98 |  |  |  |
| Dense swe_loop s61 | fcfs (sprint2 run) | 59.5% | 48.07 | 29.73 | 3.92 | 0.39 | 360 | 2.96 | 19 |  |  |  |  |  |
| Dense swe_loop s61 | v8 sprint2 | 68.7% | 55.64 | 23.4 | 3.08 | 0.27 | 130 | 2.01 | 11 | 0.06 | 78.31 / 168.2 |  |  |  |
| Dense swe_loop s61 | autellix_nopreempt | 50.4% | 41.47 | 21.3 | 2.8 | 2.57 | 961 | 19.52 | 11 |  |  |  |  |  |
| Dense swe_loop s61 | pr65283_n16 | 63.1% | 51.08 | 26.95 | 3.55 | 0.39 | 612 | 2.93 | 6 |  |  |  |  |  |
| Dense swe_loop s61 | req_gate_ord_resid | 65.1% | 52.68 | 26.07 | 3.46 | 0.28 | 114 | 2.11 | 23 | 0.23 | None / None |  |  |  |
| Dense swe_loop s61 | v8_ord | 61.3% | 50.37 | 29.31 | 3.88 | 0.33 | 575 | 2.45 | 26 |  |  |  |  |  |
| Dense swe_loop s61 | fcfs (horizon run) | 57.8% | 47.86 | 31.54 | 4.16 | 0.47 | 272 | 3.44 | 16 |  |  |  |  |  |
| Dense swe_loop s61 | v8 horizon | 62.6% | 50.6 | 28.32 | 3.75 | 0.26 | 149 | 1.97 | 13 | 0.26 | 441.92 / 631.71 |  |  |  |
| Dense longctx s61 | fcfs (sprint2 run) | 62.0% | 17.93 | 7.99 | 1.06 | 0.44 | 1 | 3.0 | 4 |  |  |  |  |  |
| Dense longctx s61 | v8 sprint2 | 63.2% | 18.0 | 7.57 | 0.99 | 0.42 | 23 | 2.9 | 1 | 0.0 | 2.67 / 3.15 |  |  |  |
| Dense longctx s61 | pr65283_n16 | 72.9% | 21.03 | 4.69 | 0.62 | 0.42 | 1 | 3.12 | 1 |  |  |  |  |  |
| Dense longctx s61 | req_gate_ord_resid | 76.3% | 21.91 | 3.83 | 0.5 | 0.41 | 26 | 2.97 | 0 | 0.0 | None / None |  |  |  |
| Dense longctx s61 | v8_ord | 70.3% | 20.67 | 5.63 | 0.75 | 0.45 | 0 | 3.1 | 3 |  |  |  |  |  |
| Dense longctx s61 | fcfs (horizon run) | 41.8% | 12.43 | 13.26 | 1.79 | 0.58 | 0 | 4.06 | 14 |  |  |  |  |  |
| Dense longctx s61 | v8 horizon | 69.8% | 20.15 | 5.83 | 0.77 | 0.41 | 0 | 2.9 | 1 | 0.0 | 6.61 / 7.13 |  |  |  |
| MoE suite_mixed s62 tight-KV | fcfs (horizon run) | 55.0% | 36.52 | 0.0 | 0.0 | 0.0 | 0 | 29.94 | 27 |  |  |  |  |  |
| MoE suite_mixed s62 tight-KV | v8 horizon | 71.4% | 47.57 | 0.0 | 0.0 | 0.0 | 0 | 19.02 | 14 | 0.45 | 2549.38 / 2938.55 |  |  |  |
| MoE suite_mixed s62 tight-KV | mars_engine_only | 47.7% | 30.25 | 0.0 | 0.0 | 0.0 | 0 | 33.23 | 1602 |  |  |  |  |  |
| MoE suite_mixed s62 tight-KV | pr65283_n16 | 87.9% | 58.39 | 0.0 | 0.0 | 0.0 | 0 | 8.01 | 0 |  |  |  |  |  |
| MoE suite_mixed s62 tight-KV | req_gate_ord_resid | 66.4% | 44.01 | 0.0 | 0.0 | 0.0 | 0 | 22.31 | 24 | 0.61 | None / None |  |  |  |
| MoE suite_mixed s62 tight-KV | v8_ord | 58.0% | 37.61 | 0.0 | 0.0 | 0.0 | 0 | 27.23 | 21 |  |  |  |  |  |
| Dense suite_mixed s61 r014 (high load) | fcfs (horizon run) | 39.7% | 23.52 | 28.58 | 3.75 | 0.93 | 3561 | 7.1 | 11 |  |  |  |  |  |
| Dense suite_mixed s61 r014 (high load) | v8 horizon | 57.9% | 34.24 | 21.67 | 2.86 | 0.43 | 692 | 3.2 | 17 | 0.55 | 1292.44 / 2060.0 |  |  |  |
| Dense suite_mixed s61 r014 (high load) | pr65283_n16 | 66.4% | 39.55 | 15.6 | 2.06 | 0.59 | 9268 | 4.42 | 11 |  |  |  |  |  |
| Dense suite_mixed s61 r014 (high load) | req_gate_ord_resid | 46.8% | 27.73 | 27.34 | 3.59 | 0.55 | 931 | 4.15 | 12 | 0.64 | None / None |  |  |  |
| Dense suite_mixed s61 r014 (high load) | v8_ord | 49.0% | 29.03 | 22.81 | 3.01 | 0.94 | 4829 | 7.42 | 21 |  |  |  |  |  |
| Dense dr s44 (offload) | fcfs (horizon run) | 10.3% | 1.17 | 2.0 | 0.27 | 1.06 | 445 | 8.12 | 8 |  |  |  |  |  |
| Dense dr s44 (offload) | v8 horizon | 29.8% | 3.36 | 0.92 | 0.13 | 0.92 | 522 | 7.0 | 6 | 0.62 | 480.73 / 913.43 |  |  |  |
| Dense dr s44 (offload) | pr65283_n16 | 30.0% | 3.39 | 0.89 | 0.12 | 0.92 | 21 | 7.03 | 3 |  |  |  |  |  |
| Dense dr s44 (offload) | req_gate_ord_resid | 26.4% | 2.97 | 1.25 | 0.17 | 0.92 | 54 | 7.04 | 5 | 0.4 | None / None |  |  |  |
| Dense dr_multiwave s61 | fcfs (sprint2 run) | 21.6% | 7.4 | 3.38 | 0.46 | 3.09 | 455 | 23.52 | 27 |  |  |  |  |  |
| Dense dr_multiwave s61 | v8 sprint2 | 27.9% | 9.6 | 8.69 | 1.17 | 2.11 | 2106 | 16.12 | 45 | 0.42 | 1304.7 / 1377.96 |  |  |  |
| Dense dr_multiwave s61 | pr65283_n16 | 44.2% | 15.21 | 3.29 | 0.43 | 2.09 | 43 | 15.89 | 2 |  |  |  |  |  |
| Dense dr_multiwave s61 | req_gate_ord_resid | 33.6% | 11.56 | 6.79 | 0.9 | 2.11 | 296 | 16.04 | 19 | 0.49 | None / None |  |  |  |
| Dense dr_multiwave s61 | v8_ord | 28.0% | 9.64 | 9.28 | 1.24 | 2.03 | 2063 | 15.5 | 35 |  |  |  |  |  |
| Dense dr_multiwave s61 | fcfs (horizon run) | 20.3% | 6.97 | 3.83 | 0.51 | 3.09 | 653 | 23.58 | 29 |  |  |  |  |  |
| Dense dr_multiwave s61 | v8 horizon | 32.5% | 11.17 | 7.16 | 0.95 | 2.1 | 718 | 16.05 | 21 | 0.6 | 2137.69 / 2318.22 |  |  |  |
| MoE suite_mixed s62 r015 (low load) | fcfs (horizon run) | 51.2% | 34.0 | 26.45 | 2.61 | 0.58 | 587 | 6.0 | 11 |  |  |  |  |  |
| MoE suite_mixed s62 r015 (low load) | v8 horizon | 75.4% | 50.16 | 11.21 | 1.1 | 0.5 | 148 | 5.15 | 2 | 0.57 | 1352.23 / 1430.07 |  |  |  |
| MoE suite_mixed s62 r015 (low load) | pr65283_n16 | 88.9% | 59.05 | 2.17 | 0.21 | 0.51 | 132 | 5.2 | 0 |  |  |  |  |  |
| MoE suite_mixed s62 r015 (low load) | req_gate_ord_resid | 65.9% | 43.67 | 17.51 | 1.72 | 0.5 | 392 | 5.13 | 3 | 0.48 | None / None |  |  |  |
| MoE suite_mixed s62 r045 (high load) | fcfs (horizon run) | 49.6% | 32.83 | 26.07 | 2.58 | 0.71 | 993 | 7.25 | 18 |  |  |  |  |  |
| MoE suite_mixed s62 r045 (high load) | v8 horizon | 73.2% | 48.55 | 12.63 | 1.24 | 0.5 | 599 | 5.18 | 4 | 0.68 | 1430.14 / 1649.65 |  |  |  |
| MoE suite_mixed s62 r045 (high load) | pr65283_n16 | 78.3% | 52.14 | 9.13 | 0.9 | 0.52 | 770 | 5.33 | 1 |  |  |  |  |  |
| MoE suite_mixed s62 r045 (high load) | req_gate_ord_resid | 64.7% | 42.91 | 18.26 | 1.8 | 0.51 | 1560 | 5.19 | 9 | 0.64 | None / None |  |  |  |
| Dense suite_mixed s62 | fcfs (horizon run) | 41.5% | 25.82 | 31.26 | 4.12 | 0.67 | 1847 | 5.09 | 27 |  |  |  |  |  |
| Dense suite_mixed s62 | v8 horizon | 53.0% | 32.79 | 25.6 | 3.39 | 0.46 | 1565 | 3.45 | 18 | 0.37 | 1340.93 / 1416.65 |  |  |  |
| Dense suite_mixed s62 | pr65283_n16 | 75.4% | 46.69 | 11.88 | 1.56 | 0.45 | 8684 | 3.35 | 4 |  |  |  |  |  |
| Dense suite_mixed s62 | req_gate_ord_resid | 58.7% | 36.19 | 22.28 | 2.93 | 0.43 | 408 | 3.19 | 11 | 0.53 | None / None |  |  |  |
| Dense suite_mixed s62 | v8_ord | 45.9% | 28.45 | 29.89 | 3.96 | 0.48 | 2792 | 3.63 | 22 |  |  |  |  |  |
| Dense swe_loop s62 | fcfs (horizon run) | 62.3% | 65.38 | 36.0 | 4.73 | 0.47 | 361 | 3.54 | 12 |  |  |  |  |  |
| Dense swe_loop s62 | v8 horizon | 64.3% | 67.47 | 35.19 | 4.63 | 0.31 | 317 | 2.34 | 17 | 0.3 | 1191.44 / 1272.35 |  |  |  |
| Dense swe_loop s62 | pr65283_n16 | 71.3% | 74.99 | 26.73 | 3.51 | 0.45 | 389 | 3.41 | 6 |  |  |  |  |  |
| Dense swe_loop s62 | req_gate_ord_resid | 66.8% | 69.98 | 32.07 | 4.23 | 0.37 | 164 | 2.79 | 19 | 0.42 | None / None |  |  |  |
| Dense pipeline s62 | fcfs (horizon run) | 31.8% | 1.6 | 0.08 | 0.01 | 0.45 | 189 | 3.35 | 15 |  |  |  |  |  |
| Dense pipeline s62 | v8 horizon | 28.4% | 1.37 | 0.11 | 0.02 | 0.44 | 680 | 3.35 | 35 | 0.03 | 45.67 / 48.41 |  |  |  |
| Dense pipeline s62 | pr65283_n16 | 32.3% | 1.64 | 0.06 | 0.01 | 0.45 | 33 | 3.36 | 9 |  |  |  |  |  |
| Dense pipeline s62 | req_gate_ord_resid | 32.2% | 1.62 | 0.07 | 0.02 | 0.45 | 63 | 3.34 | 22 | 0.0 | None / None |  |  |  |
| Dense dr s55 | fcfs (horizon run) | 37.2% | 2.48 | 0.33 | 0.04 | 0.51 | 5 | 3.87 | 0 |  |  |  |  |  |
| Dense dr s55 | v8 horizon | 39.2% | 2.62 | 0.2 | 0.03 | 0.51 | 0 | 3.87 | 0 | 0.16 | 50.41 / 64.38 |  |  |  |
| Dense dr s55 | pr65283_n16 | 38.9% | 2.6 | 0.21 | 0.03 | 0.51 | 0 | 3.86 | 0 |  |  |  |  |  |
| Dense dr s55 | req_gate_ord_resid | 37.8% | 2.52 | 0.28 | 0.04 | 0.51 | 0 | 3.87 | 1 | 0.19 | None / None |  |  |  |
| Dense dr s33 tight-KV | fcfs (horizon run) | 7.1% | 1.38 | 0.0 | 0.0 | 0.0 | 0 | 18.08 | 8 |  |  |  |  |  |
| Dense dr s33 tight-KV | v8 horizon | 25.3% | 4.88 | 0.0 | 0.0 | 0.0 | 0 | 14.4 | 10 | 0.67 | 1679.59 / 2124.62 |  |  |  |
| Dense dr s33 tight-KV | pr65283_n16 | 28.3% | 5.52 | 0.0 | 0.0 | 0.0 | 0 | 13.95 | 5 |  |  |  |  |  |
| Dense dr s33 tight-KV | req_gate_ord_resid | 22.7% | 4.42 | 0.0 | 0.0 | 0.0 | 0 | 15.04 | 4 | 0.53 | None / None |  |  |  |
| Dense dr s55 tight-KV | fcfs (horizon run) | 34.5% | 2.3 | 0.0 | 0.0 | 0.0 | 0 | 4.37 | 2 |  |  |  |  |  |
| Dense dr s55 tight-KV | v8 horizon | 37.7% | 2.52 | 0.0 | 0.0 | 0.0 | 0 | 4.15 | 0 | 0.2 | 54.47 / 92.06 |  |  |  |
| Dense dr s55 tight-KV | pr65283_n16 | 39.8% | 2.65 | 0.0 | 0.0 | 0.0 | 0 | 4.01 | 0 |  |  |  |  |  |
| Dense dr s55 tight-KV | req_gate_ord_resid | 39.1% | 2.6 | 0.0 | 0.0 | 0.0 | 0 | 4.06 | 0 | 0.17 | None / None |  |  |  |
| Dense suite_mixed s61 tight-KV r006 (v8c, v8_kv) | fcfs (horizon run) | 48.9% | 27.7 | 0.0 | 0.0 | 0.0 | 0 | 28.9 | 16 |  |  |  |  |  |
| Dense suite_mixed s61 tight-KV r006 (v8c, v8_kv) | v8 horizon | 56.3% | 25.78 | 0.0 | 0.0 | 0.0 | 0 | 19.98 | 22 | 0.43 | 1876.97 / 2162.07 |  |  |  |
| Dense suite_mixed s61 tight-KV r006 (v8c, v8_kv) | pr65283_n16 | 81.9% | 48.21 | 0.0 | 0.0 | 0.0 | 0 | 10.68 | 43 |  |  |  |  |  |
| Dense suite_mixed s61 tight-KV r006 (v8c, v8_kv) | v8_kv | 56.7% | 28.52 | 0.0 | 0.0 | 0.0 | 0 | 21.8 | 14 | 0.49 | 1934.27 / 3139.82 |  |  |  |
| Dense suite_mixed s61 off20 | fcfs (horizon run) | 45.0% | 23.92 | 6.65 | 0.88 | 3.1 | 577 | 22.65 | 22 |  |  |  |  |  |
| Dense suite_mixed s61 off20 | v8 horizon | 54.1% | 30.55 | 10.15 | 1.34 | 2.13 | 562 | 15.82 | 12 | 0.45 | 2051.23 / 2167.87 |  |  |  |
| Dense suite_mixed s61 off20 | pr65283_n16 | 75.1% | 44.62 | 5.92 | 0.79 | 1.59 | 680 | 8.89 | 18 |  |  |  |  |  |
| Dense suite_mixed s61 off100 | fcfs (horizon run) | 40.6% | 24.01 | 30.59 | 4.02 | 0.59 | 3254 | 4.48 | 16 |  |  |  |  |  |
| Dense suite_mixed s61 off100 | v8 horizon | 55.4% | 32.82 | 23.21 | 3.06 | 0.43 | 1308 | 3.22 | 16 | 0.49 | 1151.17 / 1965.15 |  |  |  |
| Dense suite_mixed s61 off100 | pr65283_n16 | 65.9% | 38.98 | 16.35 | 2.16 | 0.51 | 15311 | 3.81 | 12 |  |  |  |  |  |
| Dense suite_mixed s61 cadence/budget (v8b) | fcfs (horizon run) | 43.3% | 25.63 | 28.38 | 3.73 | 0.68 | 2204 | 5.14 | 14 |  |  |  |  |  |
| Dense suite_mixed s61 cadence/budget (v8b) | v8 horizon | 57.2% | 33.91 | 21.99 | 2.9 | 0.45 | 775 | 3.37 | 18 | 0.56 | 1277.28 / 2068.36 |  |  |  |
| Dense suite_mixed s61 cadence/budget (v8b) | cadence_n16 | 43.5% | 25.68 | 27.81 | 3.66 | 0.72 | 1706 | 5.52 | 20 |  |  |  |  |  |
| Dense suite_mixed s61 cadence/budget (v8b) | v8_budget | 45.9% | 27.23 | 27.74 | 3.65 | 0.57 | 4128 | 4.34 | 11 | 0.03 | 17.04 / 30.71 |  |  |  |
| Dense pipeline s61 control (v8b) | fcfs (horizon run) | 27.9% | 1.46 | 0.12 | 0.02 | 0.48 | 250 | 3.65 | 21 |  |  |  |  |  |
| Dense pipeline s61 control (v8b) | v8 horizon | 28.5% | 1.49 | 0.09 | 0.02 | 0.48 | 420 | 3.64 | 38 | 0.05 | 83.18 / 104.21 |  |  |  |
| Dense pipeline s61 control (v8b) | fcfs_rep | 28.1% | 1.46 | 0.1 | 0.02 | 0.48 | 230 | 3.64 | 28 |  |  |  |  |  |
| Dense pipeline s61 control (v8b) | v8_sprint2 | 28.1% | 1.46 | 0.09 | 0.02 | 0.48 | 361 | 3.65 | 17 | 0.01 | 11.41 / 20.34 |  |  |  |
| Dense suite_mixed s63 | fcfs (horizon run) | 42.3% | 19.44 | 22.12 | 2.91 | 0.58 | 1326 | 4.4 | 17 |  |  |  |  |  |
| Dense suite_mixed s63 | v8 horizon | 52.1% | 24.04 | 18.89 | 2.49 | 0.43 | 486 | 3.22 | 12 | 0.47 | 1034.85 / 1712.85 |  |  |  |
| Dense suite_mixed s63 | pr65283_n16 | 71.1% | 32.39 | 9.66 | 1.28 | 0.47 | 9158 | 3.49 | 11 |  |  |  |  |  |
| Dense suite_mixed s63 | req_gate_ord_resid | 61.8% | 28.13 | 14.37 | 1.9 | 0.4 | 194 | 2.99 | 21 | 0.62 | None / None |  |  |  |
| Dense suite_mixed s63 | v8_ord | 43.4% | 19.77 | 22.37 | 2.96 | 0.45 | 846 | 3.47 | 18 |  |  |  |  |  |
| Dense tree s62 | fcfs (horizon run) | 24.0% | 1.6 | 0.42 | 0.06 | 0.61 | 781 | 4.62 | 0 |  |  |  |  |  |
| Dense tree s62 | v8 horizon | 29.6% | 1.86 | 0.07 | 0.01 | 0.57 | 56 | 4.34 | 0 | 0.67 | 615.73 / 869.73 |  |  |  |
| Dense tree s62 | pr65283_n16 | 30.1% | 1.87 | 0.06 | 0.01 | 0.57 | 31 | 4.27 | 0 |  |  |  |  |  |
| Dense tree s62 | req_gate_ord_resid | 29.5% | 1.91 | 0.13 | 0.02 | 0.59 | 39 | 4.44 | 0 | 0.27 | None / None |  |  |  |
| Dense tree s63 | fcfs (horizon run) | 25.9% | 1.76 | 0.43 | 0.06 | 0.61 | 1089 | 4.62 | 0 |  |  |  |  |  |
| Dense tree s63 | v8 horizon | 31.3% | 2.05 | 0.06 | 0.01 | 0.59 | 62 | 4.46 | 0 | 0.52 | 555.97 / 721.46 |  |  |  |
| Dense tree s63 | pr65283_n16 | 30.1% | 1.92 | 0.13 | 0.02 | 0.57 | 168 | 4.33 | 0 |  |  |  |  |  |
| Dense tree s63 | req_gate_ord_resid | 29.0% | 1.95 | 0.22 | 0.03 | 0.6 | 214 | 4.55 | 1 | 0.14 | None / None |  |  |  |
| MoE suite_mixed s61 | fcfs (horizon run) | 57.1% | 39.37 | 22.24 | 2.19 | 0.72 | 668 | 7.34 | 4 |  |  |  |  |  |
| MoE suite_mixed s61 | v8 horizon | 79.6% | 54.55 | 8.46 | 0.84 | 0.54 | 430 | 5.52 | 2 | 0.47 | 1310.53 / 1810.03 |  |  |  |
| MoE suite_mixed s61 | pr65283_n16 | 83.4% | 57.63 | 5.3 | 0.52 | 0.6 | 451 | 6.17 | 2 |  |  |  |  |  |
| MoE suite_mixed s61 | req_gate_ord_resid | 63.3% | 43.67 | 19.51 | 1.92 | 0.57 | 799 | 5.87 | 10 | 0.54 | None / None |  |  |  |
| MoE suite_mixed s63 | fcfs (horizon run) | 56.9% | 25.19 | 12.69 | 1.25 | 0.62 | 608 | 6.4 | 9 |  |  |  |  |  |
| MoE suite_mixed s63 | v8 horizon | 78.6% | 34.8 | 4.21 | 0.42 | 0.51 | 458 | 5.26 | 5 | 0.49 | 960.49 / 1267.63 |  |  |  |
| MoE suite_mixed s63 | pr65283_n16 | 80.8% | 35.67 | 2.98 | 0.29 | 0.54 | 973 | 5.52 | 0 |  |  |  |  |  |
| MoE suite_mixed s63 | req_gate_ord_resid | 65.0% | 28.81 | 10.21 | 1.01 | 0.52 | 684 | 5.31 | 7 | 0.51 | None / None |  |  |  |
| MoE dr s33 | fcfs (horizon run) | 6.1% | 1.59 | 3.34 | 0.33 | 2.09 | 704 | 21.27 | 3 |  |  |  |  |  |
| MoE dr s33 | v8 horizon | 22.9% | 6.0 | 3.12 | 0.31 | 1.67 | 4810 | 17.03 | 9 | 0.91 | 1313.27 / 1547.38 |  |  |  |
| MoE dr s33 | pr65283_n16 | 28.6% | 7.48 | 1.42 | 0.14 | 1.7 | 116 | 17.29 | 0 |  |  |  |  |  |
| MoE dr s33 | req_gate_ord_resid | 24.0% | 6.29 | 2.92 | 0.29 | 1.67 | 606 | 16.99 | 2 | 0.82 | None / None |  |  |  |
| Dense suite_mixed s61 tight-KV r010 (v8d: v8_diag, v8_kv2) | fcfs (horizon run) | 44.2% | 23.58 | 0.0 | 0.0 | 0.0 | 0 | 29.82 | 15 |  |  |  |  |  |
| Dense suite_mixed s61 tight-KV r010 (v8d: v8_diag, v8_kv2) | v8 horizon | 58.9% | 27.07 | 0.0 | 0.0 | 0.0 | 0 | 18.89 | 24 | 0.27 | 1783.03 / 2164.47 | 579 | 31.7% |  |
| Dense suite_mixed s61 tight-KV r010 (v8d: v8_diag, v8_kv2) | pr65283_n16 | 77.7% | 43.95 | 0.0 | 0.0 | 0.0 | 0 | 12.64 | 45 |  |  |  |  |  |
| Dense suite_mixed s61 tight-KV r010 (v8d: v8_diag, v8_kv2) | v8_kv2 | 53.5% | 21.76 | 0.0 | 0.0 | 0.0 | 0 | 18.88 | 74 | 0.48 | 1834.09 / 2810.93 | 648 | 32.1% |  |
| Dense suite_mixed s61 tight-KV r010 (v8c) | fcfs (horizon run) | 45.3% | 24.18 | 0.0 | 0.0 | 0.0 | 0 | 29.24 | 19 |  |  |  |  |  |
| Dense suite_mixed s61 tight-KV r010 (v8c) | v8 horizon | 61.6% | 25.75 | 0.0 | 0.0 | 0.0 | 0 | 16.04 | 10 | 0.55 | 1927.22 / 2376.23 |  |  |  |
| Dense suite_mixed s61 tight-KV r010 (v8c) | pr65283_n16 | 78.6% | 46.0 | 0.0 | 0.0 | 0.0 | 0 | 12.53 | 60 |  |  |  |  |  |
| Dense suite_mixed s61 tight-KV r010 (v8c) | v8_kv | 59.5% | 25.07 | 0.0 | 0.0 | 0.0 | 0 | 17.08 | 21 | 0.49 | 1846.87 / 2071.07 |  |  |  |
| Dense suite_mixed s62 tight-KV r006 (v8c) | fcfs (horizon run) | 47.1% | 27.4 | 0.0 | 0.0 | 0.0 | 0 | 30.75 | 21 |  |  |  |  |  |
| Dense suite_mixed s62 tight-KV r006 (v8c) | v8 horizon | 55.6% | 26.68 | 0.0 | 0.0 | 0.0 | 0 | 21.3 | 8 | 0.3 | 1287.38 / 1468.01 |  |  |  |
| Dense suite_mixed s62 tight-KV r006 (v8c) | pr65283_n16 | 76.7% | 45.15 | 0.0 | 0.0 | 0.0 | 0 | 13.72 | 53 |  |  |  |  |  |
| Dense suite_mixed s62 tight-KV r006 (v8c) | v8_kv | 71.8% | 36.57 | 0.0 | 0.0 | 0.0 | 0 | 14.39 | 18 | 0.28 | 1134.12 / 1275.96 |  |  |  |
| Dense suite_mixed s61 off20 (v8c) | fcfs (horizon run) | 43.6% | 23.31 | 6.83 | 0.92 | 3.2 | 1667 | 23.3 | 14 |  |  |  |  |  |
| Dense suite_mixed s61 off20 (v8c) | v8 horizon | 56.5% | 26.56 | 8.01 | 1.06 | 1.66 | 835 | 12.46 | 16 | 0.46 | 1892.51 / 2407.36 |  |  |  |
| Dense suite_mixed s61 off20 (v8c) | pr65283_n16 | 75.5% | 44.76 | 6.03 | 0.8 | 1.27 | 1735 | 8.52 | 20 |  |  |  |  |  |
| Dense suite_mixed s61 off20 (v8c) | v8_kv | 58.8% | 33.51 | 9.67 | 1.28 | 1.89 | 553 | 13.82 | 16 | 0.36 | 1688.29 / 2116.58 |  |  |  |
| Dense dr s33 tight-KV (v8c) | fcfs (horizon run) | 7.4% | 1.45 | 0.0 | 0.0 | 0.0 | 0 | 18.03 | 17 |  |  |  |  |  |
| Dense dr s33 tight-KV (v8c) | v8 horizon | 27.1% | 5.27 | 0.0 | 0.0 | 0.0 | 0 | 14.17 | 3 | 0.92 | 1415.52 / 2114.41 |  |  |  |
| Dense dr s33 tight-KV (v8c) | pr65283_n16 | 25.7% | 4.98 | 0.0 | 0.0 | 0.0 | 0 | 14.4 | 4 |  |  |  |  |  |
| Dense dr s33 tight-KV (v8c) | v8_kv | 27.4% | 5.32 | 0.0 | 0.0 | 0.0 | 0 | 14.11 | 5 | 0.9 | 1617.83 / 2168.41 |  |  |  |
| Dense swe_loop s61 tight-KV (v8c) | fcfs (horizon run) | 51.7% | 35.41 | 0.0 | 0.0 | 0.0 | 0 | 33.14 | 12 |  |  |  |  |  |
| Dense swe_loop s61 tight-KV (v8c) | v8 horizon | 59.4% | 28.27 | 0.0 | 0.0 | 0.0 | 0 | 19.3 | 14 | 0.2 | 737.66 / 793.17 |  |  |  |
| Dense swe_loop s61 tight-KV (v8c) | pr65283_n16 | 73.3% | 52.56 | 0.0 | 0.0 | 0.0 | 0 | 19.16 | 110 |  |  |  |  |  |
| Dense swe_loop s61 tight-KV (v8c) | v8_kv | 60.0% | 32.57 | 0.0 | 0.0 | 0.0 | 0 | 21.68 | 9 | 0.33 | 1846.79 / 1916.17 |  |  |  |
| Dense swe_loop s61 control (v8b) | fcfs (horizon run) | 59.7% | 48.26 | 29.4 | 3.87 | 0.41 | 211 | 3.12 | 16 |  |  |  |  |  |
| Dense swe_loop s61 control (v8b) | v8 horizon | 62.3% | 51.27 | 28.86 | 3.82 | 0.29 | 259 | 2.11 | 18 | 0.15 | 305.13 / 400.57 |  |  |  |
| Dense swe_loop s61 control (v8b) | fcfs_rep | 57.0% | 46.1 | 31.79 | 4.19 | 0.4 | 282 | 3.05 | 17 |  |  |  |  |  |
| Dense swe_loop s61 control (v8b) | v8_sprint2 | 64.1% | 51.83 | 26.92 | 3.55 | 0.28 | 170 | 2.06 | 18 | 0.16 | 276.3 / 289.04 |  |  |  |
| Dense tree s61 budget (v8b) | fcfs (horizon run) | 25.9% | 1.75 | 0.36 | 0.05 | 0.61 | 877 | 4.64 | 2 |  |  |  |  |  |
| Dense tree s61 budget (v8b) | v8 horizon | 31.2% | 2.06 | 0.06 | 0.01 | 0.59 | 39 | 4.49 | 0 | 0.28 | 453.43 / 781.09 |  |  |  |
| Dense tree s61 budget (v8b) | v8_budget | 28.1% | 1.93 | 0.22 | 0.03 | 0.62 | 221 | 4.7 | 2 | 0.07 | 21.91 / 26.34 |  |  |  |
| MoE suite_mixed s62 budget/cadence (v8b) | fcfs (horizon run) | 49.9% | 33.1 | 26.17 | 2.58 | 0.7 | 828 | 7.13 | 7 |  |  |  |  |  |
| MoE suite_mixed s62 budget/cadence (v8b) | v8 horizon | 74.8% | 49.59 | 11.52 | 1.14 | 0.5 | 411 | 5.15 | 5 | 0.76 | 1356.19 / 1692.76 |  |  |  |
| MoE suite_mixed s62 budget/cadence (v8b) | cadence_n16 | 49.8% | 33.07 | 26.16 | 2.58 | 0.69 | 843 | 7.12 | 10 |  |  |  |  |  |
| MoE suite_mixed s62 budget/cadence (v8b) | v8_budget | 51.2% | 33.9 | 27.1 | 2.67 | 0.51 | 674 | 5.22 | 13 | 0.06 | 22.7 / 57.03 |  |  |  |
| MoE dr s44 budget (v8b) | fcfs (horizon run) | 9.9% | 1.66 | 3.08 | 0.3 | 1.18 | 258 | 12.02 | 8 |  |  |  |  |  |
| MoE dr s44 budget (v8b) | v8 horizon | 28.7% | 4.81 | 1.59 | 0.16 | 1.02 | 700 | 10.35 | 0 | 0.73 | 667.32 / 912.6 |  |  |  |
| MoE dr s44 budget (v8b) | v8_budget | 16.8% | 2.82 | 3.62 | 0.36 | 1.01 | 693 | 10.31 | 0 | 0.1 | 21.99 / 25.16 |  |  |  |
| MoE tree s61 budget (v8b) | fcfs (horizon run) | 26.5% | 2.15 | 0.25 | 0.03 | 0.56 | 114 | 5.73 | 0 |  |  |  |  |  |
| MoE tree s61 budget (v8b) | v8 horizon | 28.5% | 2.24 | 0.08 | 0.01 | 0.54 | 26 | 5.55 | 0 | 0.58 | 365.51 / 657.15 |  |  |  |
| MoE tree s61 budget (v8b) | v8_budget | 26.7% | 2.18 | 0.24 | 0.02 | 0.56 | 184 | 5.76 | 0 | 0.1 | 14.19 / 16.36 |  |  |  |
| MoE dr s33 tight-KV | fcfs (horizon run) | 7.0% | 1.85 | 0.0 | 0.0 | 0.0 | 0 | 24.36 | 2 |  |  |  |  |  |
| MoE dr s33 tight-KV | v8 horizon | 31.3% | 8.21 | 0.0 | 0.0 | 0.0 | 0 | 17.99 | 2 | 0.92 | 1446.96 / 2092.21 |  |  |  |
| MoE dr s33 tight-KV | pr65283_n16 | 29.5% | 7.7 | 0.0 | 0.0 | 0.0 | 0 | 18.44 | 0 |  |  |  |  |  |
| MoE dr s33 tight-KV | req_gate_ord_resid | 30.9% | 8.09 | 0.0 | 0.0 | 0.0 | 0 | 18.11 | 0 | 0.89 | None / None |  |  |  |
| MoE dr s55 | fcfs (horizon run) | 24.0% | 3.83 | 2.2 | 0.22 | 0.98 | 251 | 9.96 | 1 |  |  |  |  |  |
| MoE dr s55 | v8 horizon | 32.7% | 5.23 | 1.09 | 0.11 | 0.95 | 2202 | 9.65 | 0 | 0.34 | 296.84 / 336.19 |  |  |  |
| MoE dr s55 | pr65283_n16 | 36.6% | 5.84 | 0.51 | 0.05 | 0.94 | 9 | 9.61 | 0 |  |  |  |  |  |
| MoE dr s55 | req_gate_ord_resid | 34.0% | 5.43 | 0.88 | 0.09 | 0.95 | 83 | 9.65 | 0 | 0.31 | None / None |  |  |  |
| MoE suite_mixed s62 tight-KV (v8c: v8, v8_kv) | fcfs (horizon run) | 55.4% | 36.89 | 0.0 | 0.0 | 0.0 | 0 | 29.69 | 22 |  |  |  |  |  |
| MoE suite_mixed s62 tight-KV (v8c: v8, v8_kv) | v8 horizon | 78.1% | 50.72 | 0.0 | 0.0 | 0.0 | 0 | 14.26 | 15 | 0.61 | 2269.99 / 2387.04 |  |  |  |
| MoE suite_mixed s62 tight-KV (v8c: v8, v8_kv) | pr65283_n16 | 86.7% | 57.61 | 0.0 | 0.0 | 0.0 | 0 | 8.85 | 2 |  |  |  |  |  |
| MoE suite_mixed s62 tight-KV (v8c: v8, v8_kv) | v8_kv | 69.5% | 46.07 | 0.0 | 0.0 | 0.0 | 0 | 20.23 | 14 | 0.7 | 2497.92 / 3035.86 |  |  |  |
| Dense suite_mixed s61 off50 check (v8d: v8_diag, v8_kv2) | fcfs (horizon run) | 44.0% | 26.07 | 28.07 | 3.7 | 0.67 | 2687 | 5.11 | 20 |  |  |  |  |  |
| Dense suite_mixed s61 off50 check (v8d: v8_diag, v8_kv2) | v8 horizon | 56.2% | 33.36 | 22.55 | 2.99 | 0.46 | 664 | 3.48 | 24 | 0.56 | 1450.64 / 2242.92 | 692 | 12.7% |  |
| Dense suite_mixed s61 off50 check (v8d: v8_diag, v8_kv2) | v8_kv2 | 50.6% | 29.91 | 25.71 | 3.4 | 0.46 | 1462 | 3.5 | 23 | 0.59 | 1471.43 / 2119.42 | 675 | 15.8% |  |
| Dense suite_mixed s61 all baselines (v8d) | fcfs (horizon run) | 42.7% | 25.33 | 28.67 | 3.77 | 0.7 | 807 | 5.36 | 10 |  |  |  |  |  |
| Dense suite_mixed s61 all baselines (v8d) | v8 horizon | 58.3% | 34.4 | 21.35 | 2.8 | 0.43 | 605 | 3.27 | 10 | 0.41 | 1294.98 / 2068.31 |  |  |  |
| Dense suite_mixed s61 all baselines (v8d) | pr65283_n16 | 65.9% | 39.13 | 15.66 | 2.07 | 0.61 | 4159 | 4.59 | 12 |  |  |  |  |  |
| Dense suite_mixed s61 all baselines (v8d) | req_gate_ord_resid | 51.7% | 30.58 | 24.66 | 3.25 | 0.51 | 697 | 3.88 | 15 | 0.65 | None / None |  |  |  |
| Dense suite_mixed s61 all baselines (v8d) | v8_ord | 47.8% | 28.27 | 26.6 | 3.5 | 0.56 | 2281 | 4.25 | 16 |  |  |  |  |  |
| Dense suite_mixed s61 tight-KV r006 (v8d) | fcfs (horizon run) | 50.2% | 24.9 | 0.0 | 0.0 | 0.0 | 0 | 24.69 | 15 |  |  |  |  |  |
| Dense suite_mixed s61 tight-KV r006 (v8d) | v8 horizon | 55.2% | 28.81 | 0.0 | 0.0 | 0.0 | 0 | 23.35 | 18 | 0.56 | 1977.34 / 2194.53 | 581 | 40.6% |  |
| Dense dr_multiwave s61 (v8d) | fcfs (horizon run) | 20.9% | 7.19 | 3.55 | 0.47 | 3.11 | 459 | 23.74 | 18 |  |  |  |  |  |
| Dense dr_multiwave s61 (v8d) | v8 horizon | 32.0% | 11.01 | 7.57 | 1.01 | 2.07 | 897 | 15.79 | 22 | 0.54 | 2101.79 / 2262.38 |  |  |  |
| Dense dr_multiwave s61 (v8d) | req_gate_ord_resid | 34.2% | 11.74 | 6.76 | 0.9 | 2.07 | 428 | 15.8 | 18 | 0.53 | None / None |  |  |  |
