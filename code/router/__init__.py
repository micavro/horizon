"""Horizon multi-replica router (design: plans/multi-replica-horizon-design-20261224.md).

Modules:
  prefix_index   chained message hashes, per-replica longest match, residency survival rho_r(g), liveness l(g)
  cost_model     calibration, per-replica in-flight accounting, marginal completion time Delta J_r(c)
  state          ClusterState: everything the router knows (pure Python; no aiohttp)
  policies       rr, jsq, sticky, cache_aware, autellix_mr, thunder_mr, horizon_mr
  replica_router aiohttp proxy (python replica_router.py --help)
"""
