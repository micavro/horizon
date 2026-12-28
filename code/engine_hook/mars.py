"""MARS (arXiv 2604.26963, repo Afterglow231/MARS_preview) re-implemented zero-fork for vLLM 0.30.

MARS edits vLLM's Scheduler.schedule() (vllm-continuum fork). We take vLLM 0.30's own schedule() source at import,
apply MARS's edits as exact-match patches (import fails loudly if vLLM's text differs), and compile it as a method
of an AsyncScheduler subclass; everything else stays stock. Engine-side policy, constants verbatim from the repo
(`vllm-continuum/vllm/v1/core/sched/scheduler.py`, `request_queue.py`):
  * 4 levels; prefill quanta (2048, 1024, 512, 256) tokens (capped at max_num_scheduled_tokens).
  * remaining level of a call: decoding -> 0; remaining prompt <= 2048 -> 0, <= 8192 -> 1, <= 32768 -> 2, else 3.
  * effective level = max(feedback level, remaining level) - floor((now - last scheduled) / 30 s), >= 0; a call never
    scheduled counts as last scheduled 150 s ago (=> level 0 on first sight).
  * a running prefill's chunk is capped at its level's quantum; scheduling >= quantum with prompt left demotes the
    feedback level by one (max 3); finishing prefill resets it to 0 (decode at Q1).
  * on KV allocation failure a prefill chunk is halved (floor: one block) and retried before preempting.
  * preemption victim: max over running of (level, estimated blocks, arrival time), decoding calls level -1
    (lowest priority first, then most blocks, then latest arrival); recompute; the victim's level resets to 0.
  * a 30-request active window with FIFO overflow, independent of root-workflow admission.
  * waiting queue: KV holders first to avoid allocation stalls, then level by uncached prompt tokens
    with the same thresholds, FIFO within a level; a preempted call is requeued at level 0.
Root admission (window AIMD on KV usage, footprint check, short-first under contention, large-prefix draining) runs
outside the engine, as in MARS's runner: workloads/run_workload.py --mars-admission.
Requires `--scheduling-policy priority` (vLLM's priority queue carries the MARS level).
"""
from __future__ import annotations

import heapq
import inspect
import textwrap
import time
from collections import OrderedDict

QUANTA = (2048, 1024, 512, 256)
LEVEL_THRESHOLDS = (2048, 8192, 32768)
AGING_S = 30.0

PATCHES = [
    # running loop: per-call MARS quantum cap after vLLM's global long-prefill cap
    ("        if 0 < self.scheduler_config.long_prefill_token_threshold < num_new_tokens:\n"
     "            num_new_tokens = self.scheduler_config.long_prefill_token_threshold\n",
     "        if 0 < self.scheduler_config.long_prefill_token_threshold < num_new_tokens:\n"
     "            num_new_tokens = self.scheduler_config.long_prefill_token_threshold\n"
     "        num_new_tokens = self._mars_cap(request, num_new_tokens)\n"),
    # running loop: halve the prefill chunk on allocation failure before preempting
    ("                if new_blocks is not None:\n"
     "                    # The request can be scheduled.\n"
     "                    break\n",
     "                if new_blocks is not None:\n"
     "                    # The request can be scheduled.\n"
     "                    break\n"
     "                if self._mars_can_shrink(request, num_new_tokens):\n"
     "                    num_new_tokens = max(self.block_size, num_new_tokens // 2)\n"
     "                    continue\n"),
    # running loop: MARS victim order
    ("                        key=lambda r: (r.priority, r.arrival_time),\n",
     "                        key=self._mars_preempt_key,\n"),
    # waiting loop: per-call MARS quantum cap
    ("                threshold = self.scheduler_config.long_prefill_token_threshold\n"
     "                if 0 < threshold < num_new_tokens:\n"
     "                    num_new_tokens = threshold\n",
     "                threshold = self.scheduler_config.long_prefill_token_threshold\n"
     "                if 0 < threshold < num_new_tokens:\n"
     "                    num_new_tokens = threshold\n"
     "                num_new_tokens = self._mars_cap(request, num_new_tokens, num_computed_tokens)\n"),
    # waiting loop: halve on allocation failure (not for async KV loads), then give up as stock does
    ("            if new_blocks is None:\n"
     "                # The request cannot be scheduled.\n",
     "            while (new_blocks is None and not load_kv_async\n"
     "                   and self._mars_can_shrink(request, num_new_tokens)):\n"
     "                num_new_tokens = max(self.block_size, num_new_tokens // 2)\n"
     "                new_blocks = self.kv_cache_manager.allocate_slots(\n"
     "                    request,\n"
     "                    num_new_tokens,\n"
     "                    num_new_computed_tokens=num_new_local_computed_tokens,\n"
     "                    new_computed_blocks=new_computed_blocks,\n"
     "                    num_lookahead_tokens=effective_lookahead_tokens,\n"
     "                    num_external_computed_tokens=num_external_computed_tokens,\n"
     "                    delay_cache_blocks=load_kv_async,\n"
     "                    num_encoder_tokens=num_encoder_tokens,\n"
     "                    full_sequence_must_fit=self.scheduler_reserve_full_isl,\n"
     "                    reserved_blocks=reserved_blocks,\n"
     "                    has_scheduled_reqs=bool(self.running),\n"
     "                )\n"
     "            if new_blocks is None:\n"
     "                # The request cannot be scheduled.\n"),
]


def patch_source(src: str) -> str:
    for old, new in PATCHES:
        n = src.count(old)
        if n != 1:
            raise RuntimeError(f'MARS patch anchor found {n} times (vLLM schedule() changed?): {old[:60]!r}')
        src = src.replace(old, new)
    return src.replace('def schedule(', 'def _mars_schedule(', 1)


def remaining_level(remaining_prompt: int, decoding: bool) -> int:
    if decoding:
        return 0
    for i, t in enumerate(LEVEL_THRESHOLDS):
        if remaining_prompt <= t:
            return i
    return len(QUANTA) - 1


def queue_level(num_prompt_tokens: int) -> int:
    return remaining_level(num_prompt_tokens, False)


class MarsMixin:
    def _init_mars(self) -> None:
        self._mars_active_window_size = 30
        self._mars_overflow = OrderedDict()  # FIFO with O(1) removal by id on abort
        self._mars_level: dict = {}         # feedback level per request id
        self._mars_last: dict = {}          # last scheduled time per request id
        self._mars_wait_since: dict = {}    # first time seen waiting (monotonic) for anti-starvation aging
        self._mars_preempts: dict = {}      # preemption count seen per request id
        self._mars_boosted: set = set()    # preempted and still waiting for readmission
        self._mars_step_levels: dict = {}
        self._mars_stats = {'demotions': 0, 'shrinks': 0, 'preemptions': 0}

    def _mars_active_count(self) -> int:
        return len(self.running) + len(self.waiting) + len(getattr(self, 'skipped_waiting', ()))

    def add_request(self, request) -> None:
        # Fill any newly freed slots in FIFO order before admitting a fresh arrival.
        self._mars_admit_overflow()
        # vLLM registers requests, streaming updates, connector state and metrics exactly once.
        super().add_request(request)

    def _enqueue_waiting_request(self, request) -> None:
        # 0.30 calls this before registering a NEW id. A resumed streaming session
        # already owns its slot and must never be moved into overflow.
        if (request.request_id not in self.requests
                and self._mars_active_count() >= self._mars_active_window_size):
            self._mars_overflow[request.request_id] = request
        else:
            super()._enqueue_waiting_request(request)

    def _mars_admit_overflow(self) -> None:
        while self._mars_overflow and self._mars_active_count() < self._mars_active_window_size:
            _, request = self._mars_overflow.popitem(last=False)
            super()._enqueue_waiting_request(request)  # routes blocked statuses to skipped_waiting

    def get_request_counts(self):
        running, waiting = super().get_request_counts()
        return running, waiting + len(self._mars_overflow)

    def get_num_unfinished_requests(self) -> int:
        # Preserve vLLM's PAUSED_NEW / PAUSED_ALL and streaming-input accounting.
        count = super().get_num_unfinished_requests()
        if getattr(getattr(self, '_pause_state', None), 'name', 'UNPAUSED') == 'UNPAUSED':
            count += len(self._mars_overflow)
        return count

    def has_finished_requests(self) -> bool:
        # vLLM identifies delayed connector frees by counting registered ids outside
        # the live queues. Overflow is live, even when the engine is paused.
        if not self._mars_overflow:
            return super().has_finished_requests()
        return bool(self.finished_req_ids) or (
            self.connector is not None and len(self.requests) > self._mars_active_count() + len(self._mars_overflow))

    def make_stats(self, *args, **kwargs):
        stats = super().make_stats(*args, **kwargs)
        if stats is not None:
            stats.num_waiting_reqs += len(self._mars_overflow)
        return stats

    def _mars_holds_waiting_kv(self, req) -> bool:
        rid = req.request_id
        if rid in getattr(self, 'finished_recving_kv_req_ids', ()):
            return True
        if getattr(getattr(req, 'status', None), 'name', None) == 'WAITING_FOR_REMOTE_KVS':
            return False  # still loading
        manager = getattr(self, 'kv_cache_manager', None)
        if hasattr(manager, 'get_blocks'):
            return any(manager.get_blocks(rid).blocks)
        if hasattr(manager, 'get_block_ids'):
            return any(manager.get_block_ids(rid))
        # A speculative prefix hit in _mars_waiting_computed owns no blocks.
        return not req.num_preemptions and req.num_computed_tokens > 0

    def _mars_waiting_computed(self, req) -> int:
        if req.num_computed_tokens:
            return req.num_computed_tokens
        manager = getattr(self, 'kv_cache_manager', None)
        # A speculative queue lookup must not emit duplicate cache events.
        if getattr(manager, 'enable_kv_cache_events', False) and getattr(req, 'kv_cache_report_mode', '') == 'full':
            return 0
        lookup = getattr(manager, 'get_computed_blocks', None)
        return int(lookup(req)[1]) if lookup is not None else 0

    # --- helpers used by the patched schedule() ---
    def _mars_effective_level(self, req, now=None, computed=None) -> int:
        now = time.monotonic() if now is None else now
        computed = req.num_computed_tokens if computed is None else computed
        decoding = computed >= req.num_prompt_tokens
        base = max(self._mars_level.get(req.request_id, 0),
                   remaining_level(req.num_prompt_tokens - computed, decoding))
        last = self._mars_last.get(req.request_id, now - AGING_S * (len(QUANTA) + 1))
        return max(0, base - int((now - last) // AGING_S))

    def _mars_quantum(self, level: int) -> int:
        return min(QUANTA[level], getattr(self, 'max_num_scheduled_tokens', QUANTA[0]))

    def _mars_cap(self, req, n: int, computed=None) -> int:
        if computed is not None:
            # The waiting loop now knows the actual local + external hit. Freeze
            # this level for the quantum and feedback, including allocation retries.
            self._mars_step_levels[req.request_id] = self._mars_effective_level(req, self._mars_now, computed)
        if (req.num_computed_tokens if computed is None else computed) < req.num_prompt_tokens:
            level = self._mars_step_levels.get(req.request_id)
            if level is None:
                level = self._mars_effective_level(req)
            return min(n, self._mars_quantum(level))
        return n

    def _mars_can_shrink(self, req, n: int) -> bool:
        ok = req.num_computed_tokens < req.num_prompt_tokens and n > self.block_size
        if ok:
            self._mars_stats['shrinks'] += 1
        return ok

    def _mars_preempt_key(self, r):
        if r.num_computed_tokens >= r.num_prompt_tokens:
            level = -1
        else:
            level = max(self._mars_level.get(r.request_id, 0),
                        remaining_level(r.num_prompt_tokens - r.num_computed_tokens, False))
        blocks = (min(r.num_computed_tokens, self.max_model_len) + self.block_size - 1) // self.block_size
        return (level, blocks, r.arrival_time)

    # --- per-step wrapper ---
    def schedule(self, throttle_prefills: bool = False):
        self._mars_admit_overflow()
        now = self._mars_now = time.monotonic()
        levels = {}
        for req in list(self.waiting) + list(getattr(self, 'skipped_waiting', [])):
            rid = req.request_id
            if req.num_preemptions != self._mars_preempts.get(rid, 0):
                self._mars_preempts[rid] = req.num_preemptions
                self._mars_level[rid] = 0
                self._mars_last.pop(rid, None)
                self._mars_boosted.add(rid)
                self._mars_stats['preemptions'] += 1
            computed = self._mars_waiting_computed(req)
            ws = self._mars_wait_since.setdefault(rid, now)
            if self._mars_holds_waiting_kv(req):
                req.priority = -1  # queue only: never use -1 to index QUANTA or update feedback
            elif rid in self._mars_boosted:
                req.priority = 0
            else:
                base_q = queue_level(req.num_prompt_tokens - computed)
                req.priority = max(0, base_q - int(max(0.0, now - ws) // AGING_S))
            levels[rid] = self._mars_effective_level(req, now, computed)
        for qname in ('waiting', 'skipped_waiting'):
            q = getattr(self, qname, None)
            if q is not None and hasattr(q, '_heap'):
                heapq.heapify(q._heap)
        for req in self.running:
            if req.num_computed_tokens >= req.num_prompt_tokens:
                self._mars_level[req.request_id] = 0                  # decoding: Q1
            levels[req.request_id] = self._mars_effective_level(req, now)
        self.running.sort(key=lambda r: (levels[r.request_id], self._mars_last.get(r.request_id, r.arrival_time),
                                         r.arrival_time))
        # Freeze the cap and feedback at the same age and pre-schedule remaining length.
        self._mars_step_levels = levels
        try:
            out = self._mars_schedule(throttle_prefills)
        finally:
            self._mars_step_levels = {}
        if self._mars_boosted:
            self._mars_boosted.difference_update(r.request_id for r in self.running)
        for rid, n in (getattr(out, 'num_scheduled_tokens', None) or {}).items():
            if n > 0:
                self._mars_boosted.discard(rid)
            req = self.requests.get(rid) if hasattr(self, 'requests') else None
            if req is None or n <= 0:
                continue
            self._mars_last[rid] = now
            self._mars_wait_since.pop(rid, None)
            lvl = levels.get(rid, self._mars_level.get(rid, 0))
            computed_after = req.num_computed_tokens               # vLLM advances it in _update_after_schedule
            if computed_after >= req.num_prompt_tokens:
                self._mars_level[rid] = 0
            elif n >= self._mars_quantum(lvl):
                fb = self._mars_level.get(rid, 0)
                self._mars_level[rid] = min(fb + 1, len(QUANTA) - 1)
                self._mars_stats['demotions'] += 1
        return out

    def _free_request(self, request, *args, **kwargs):
        # finish_requests (including abort-all) calls this even for delayed KV frees.
        self._mars_overflow.pop(request.request_id, None)
        self._mars_boosted.discard(request.request_id)
        for d in (self._mars_level, self._mars_last, self._mars_wait_since, self._mars_preempts):
            d.pop(request.request_id, None)
        return super()._free_request(request, *args, **kwargs)


def _build():
    from vllm.v1.core.sched import scheduler as sched_mod
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    src = patch_source(textwrap.dedent(inspect.getsource(sched_mod.Scheduler.schedule)))
    ns = dict(vars(sched_mod))
    exec(compile(src, '<mars-patched Scheduler.schedule>', 'exec'), ns)

    class MarsScheduler(MarsMixin, AsyncScheduler):
        _mars_schedule = ns['_mars_schedule']

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._init_mars()
    return MarsScheduler


try:
    MarsScheduler = _build()
except ImportError:
    MarsScheduler = None
