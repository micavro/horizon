"""Program-lifecycle eviction policy for vLLM 0.30's native CPU KV tier (OffloadingConnector), zero fork.

Load:  --kv-offloading-size <GiB> --kv-offloading-backend native \
       --kv-transfer-config '{"kv_connector": "OffloadingConnector", "kv_role": "kv_both",
           "kv_connector_extra_config": {"eviction_policy": "ProgLifecyclePolicy",
                                         "cache_policy_module_path": "prog_cpu_policy"}}'   (engine_hook on PYTHONPATH)

Why. The tier is keyed by opaque block hashes and evicts by recency. vLLM writes every computed block through to the
tier, so most of what arrives is context an agent reads ONCE: fetched documents and scratch context that the agent
drops before its next call (offline replay of the recorded runs, analysis/cpu_tier_phase.py: the reusable working
set is ~25-30k tokens while 1.6-1.9 TB per run streams through the tier). Recency cannot tell a dropped document
from a live prefix. Program identity can:
  * a FINISHED program's blocks are never read again;
  * when unit U = (program, branch) issues its next request, any of U's older blocks that are not in that request's
    prefix are context U has moved past (SUPERSEDED) and will not be read again by U.
Eviction order: dead/superseded blocks (oldest first) -> live blocks (LRU). Ranking live programs by remaining work
was tested in the offline replay and is cut: it evicts exactly the long-lived programs that re-read their prefixes
most (dr_mixed hit ratio 0.77 vs LRU 0.90 at 10 GiB): remaining work is a scheduling key, not a reuse distance.

Program state reaches the policy through the only per-request context the tier sees: CachePolicy.touch(keys,
req_context) with req_context.kv_transfer_params (OpenAI body field `kv_transfer_params`, set by the client):
    aiolos_prog_id, aiolos_branch     owner unit
    aiolos_finished_progs             programs that finished recently, piggybacked on every later request (vLLM has no
                                      program-end signal; the CPU manager does not forward request ends to policies)
touch() runs at every lookup (all prefix keys of the request) and after every store (incl. the new keys), so the
owner is known for each chunk before it becomes evictable. Programs idle for > ttl_s count as finished.
AIOLOS_CPU_POLICY_ORDER=dead_lru keeps only the finished-program rule (ablation).
"""
from __future__ import annotations

import json
import os
import time
from collections import OrderedDict
from collections.abc import Iterable

try:
    from vllm.v1.kv_offload.cpu.policies.base import CachePolicy, ChunkStatus
except ImportError:                       # unit tests without vLLM
    class CachePolicy:
        def __init__(self, cache_capacity: int) -> None:
            self.cache_capacity = cache_capacity

    class ChunkStatus:
        def __init__(self, chunk_id: int):
            self.ref_cnt, self.chunk_id = -1, chunk_id

UNATTRIBUTED = '_'


class ProgLifecyclePolicy(CachePolicy):
    def __init__(self, cache_capacity: int, ttl_s: float = 600.0, clock=time.monotonic):
        super().__init__(cache_capacity)
        self.order = os.environ.get('AIOLOS_CPU_POLICY_ORDER', 'superseded')
        assert self.order in ('superseded', 'dead_lru'), self.order
        self.ttl_s = float(os.environ.get('AIOLOS_CPU_POLICY_TTL_S', ttl_s))
        self.print_every = int(os.environ.get('AIOLOS_CPU_POLICY_STATS_EVERY', 5000))
        self.clock = clock
        self.chunks: dict = {}
        self.owner: dict = {}                 # key -> unit "prog|branch" (or UNATTRIBUTED)
        self.keys_of: dict[str, dict] = {}    # unit -> keys (insertion-ordered: junk order is oldest first)
        self.units_of: dict[str, set] = {}    # prog -> units
        self.junk: OrderedDict = OrderedDict()   # evictable dead / superseded keys, oldest first
        self.live: OrderedDict = OrderedDict()   # other evictable keys, LRU
        self.dead_units: set = set()
        self.done_progs: set = set()
        self.last_seen: dict[str, float] = {}
        self.scanned: OrderedDict = OrderedDict()   # req_ids whose lookup touch was processed
        self.stats = {'evicted': 0, 'evicted_junk': 0, 'evicted_live': 0, 'superseded': 0}

    # --- bookkeeping ---
    def _set_owner(self, key, unit) -> None:
        old = self.owner.get(key)
        if old == unit:
            return
        if old is not None:
            self.keys_of.get(old, {}).pop(key, None)
        self.owner[key] = unit
        self.keys_of.setdefault(unit, {})[key] = None

    def _to_junk(self, key) -> None:
        if key in self.live:
            del self.live[key]
            self.junk[key] = None

    def _kill_prog(self, prog: str) -> None:
        if prog in self.done_progs:
            return
        self.done_progs.add(prog)
        self.last_seen.pop(prog, None)
        for u in self.units_of.get(prog, ()):
            self.dead_units.add(u)
            for k in self.keys_of.get(u, ()):
                self._to_junk(k)

    def _expire(self, now: float) -> None:
        for prog, t in list(self.last_seen.items()):
            if now - t > self.ttl_s:
                self._kill_prog(prog)

    # --- CachePolicy interface ---
    def get(self, key):
        return self.chunks.get(key)

    def insert(self, key, chunk) -> None:
        self.chunks[key] = chunk
        if key not in self.owner:
            self._set_owner(key, UNATTRIBUTED)      # touch() right after the store assigns the real owner
        if chunk.ref_cnt == 0:
            self.live[key] = None

    def remove(self, key) -> None:
        self.junk.pop(key, None)
        self.live.pop(key, None)
        self.chunks.pop(key, None)
        u = self.owner.pop(key, None)
        if u is not None:
            self.keys_of.get(u, {}).pop(key, None)

    def touch(self, keys: Iterable, req_context) -> None:
        params = getattr(req_context, 'kv_transfer_params', None) or {}
        now = self.clock()
        for p in params.get('aiolos_finished_progs') or ():
            self._kill_prog(str(p))
        prog = params.get('aiolos_prog_id')
        keys = list(keys)
        touched = set(keys)                         # everything this request contains, resident in the tier or not
        keys = [k for k in keys if k in self.chunks]
        if prog is None:
            unit = UNATTRIBUTED
        else:
            prog = str(prog)
            unit = f"{prog}|{params.get('aiolos_branch') or ''}"
            if prog not in self.done_progs:
                self.last_seen[prog] = now
            self.units_of.setdefault(prog, set()).add(unit)
            self._expire(now)
        rid = getattr(req_context, 'req_id', None)
        first = rid not in self.scanned                 # lookup touch; later touches of rid follow its stores
        if first:
            self.scanned[rid] = None
            if len(self.scanned) > 20000:
                self.scanned.popitem(last=False)
        if first and unit != UNATTRIBUTED and self.order == 'superseded':
            # U's blocks that are not in its latest request: context U has moved past
            for k in [k for k in self.keys_of.get(unit, {}) if k not in touched and k in self.live]:
                self._to_junk(k)
                self.stats['superseded'] += 1
        dead = unit in self.dead_units
        for key in reversed(keys):                  # same recency convention as LRUCachePolicy.touch
            self._set_owner(key, unit)
            if key in self.junk and not dead:       # read again by a live unit: alive
                del self.junk[key]
                self.live[key] = None
            if key in self.live:
                self.live.move_to_end(key)

    def mark_evictable(self, key) -> None:
        u = self.owner.get(key, UNATTRIBUTED)
        (self.junk if u in self.dead_units else self.live)[key] = None

    def mark_non_evictable(self, key) -> None:
        self.junk.pop(key, None)
        self.live.pop(key, None)

    def clear(self) -> None:
        for d in (self.chunks, self.owner, self.keys_of, self.junk, self.live):
            d.clear()

    def evict(self, n: int, protected: set):
        if n == 0:
            return []
        cand = []
        for pool, kind in ((self.junk, 'junk'), (self.live, 'live')):
            for key in pool:
                if key not in protected:
                    cand.append((key, kind))
                    if len(cand) == n:
                        break
            if len(cand) == n:
                break
        if len(cand) < n:
            return None                                       # atomic: no state change
        out = []
        for key, kind in cand:
            (self.junk if kind == 'junk' else self.live).pop(key)
            chunk = self.chunks.pop(key)
            u = self.owner.pop(key, None)
            if u is not None:
                self.keys_of.get(u, {}).pop(key, None)
            out.append((key, chunk))
            self.stats['evicted_' + kind] += 1
        before = self.stats['evicted']
        self.stats['evicted'] += n
        if self.stats['evicted'] // self.print_every != before // self.print_every:
            print('AIOLOS_CPU_POLICY_STATS ' + json.dumps({**self.stats, 'order': self.order,
                                                          'chunks': len(self.chunks), 'junk': len(self.junk),
                                                          'live': len(self.live), 'done': len(self.done_progs)}),
                  flush=True)
        return out
