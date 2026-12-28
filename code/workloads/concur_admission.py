"""CONCUR agent-level AIMD concurrency admission controller (ICML 2026, arXiv:2601.22705 Eq. 1).

Runs as a pure client-side control plane between the agent runner and an unmodified vLLM server.
Control law (paper defaults verbatim: alpha=2, beta=0.5, U_low=0.2, U_high=0.5, H_thresh=0.2):
  W_{t+1} = min(W_max, W_t + alpha)                   if U_t < U_low
  W_{t+1} = max(W_min, floor(W_t * beta))             if U_t > U_high and H_t < H_thresh
  W_{t+1} = W_t                                       otherwise
where U_t = vllm:kv_cache_usage_perc and H_t = interval prefix-cache hit rate from Prometheus counters.

Primitives:
  - admit(prog_id): new programs wait until len(active) < W_t (FIFO).
  - before_call(prog_id, ...): pause/resume strictly at generate<->tool boundaries (never interrupting an
    in-flight LLM request). If len(active) > W_t after a multiplicative decrease, newly arriving calls of
    victim programs (most recently admitted active programs beyond W_t) pause cleanly until active <= W_t.
  - release(prog_id): program exits active set and wakes queued/paused programs up to W_t.
"""
from __future__ import annotations

import asyncio
import math
import os
import re
import time

DEFAULTS = dict(
    w_init=32,
    w_min=4,
    w_max=64,
    alpha=2,
    beta=0.5,
    u_low=0.20,
    u_high=0.50,
    h_thresh=0.20,
    control_s=0.5,
)


def parse_kv_and_hits(prom_text: str) -> tuple[float, float, float]:
    """Return (kv_usage, cache_hit_tokens_cum, total_prompt_tokens_cum)."""
    usage = 0.0
    m = re.search(r'^vllm:kv_cache_usage_perc\{[^}]*\}\s+([0-9.eE+-]+)', prom_text, re.M)
    if m:
        usage = float(m.group(1))
    hit = 0.0
    total = 0.0
    for mm in re.finditer(r'^vllm:prompt_tokens_by_source_total\{([^}]*)\}\s+([0-9.eE+-]+)', prom_text, re.M):
        lbl, val = mm.group(1), float(mm.group(2))
        total += val
        if 'source="local_cache_hit"' in lbl or 'source="external_kv_transfer"' in lbl:
            # Note: CONCUR monitors GPU prefix cache hit rate; local_cache_hit captures GPU HBM reuse
            pass
        if 'source="local_cache_hit"' in lbl:
            hit += val
    return usage, hit, total


class ConcurController:
    def __init__(self, session, base_url: str, **kw):
        self.cfg = {**DEFAULTS, **kw}
        if os.environ.get('CONCUR_W_INIT'):
            self.cfg['w_init'] = int(os.environ['CONCUR_W_INIT'])
        self.s = session
        self.url = base_url.rstrip('/')
        self.W: int = int(self.cfg['w_init'])
        self.active: list[str] = []           # ordered oldest -> newest admitted active programs
        self.paused: set[str] = set()         # active programs currently paused at tool boundary
        self.wait_admit: list[tuple[str, asyncio.Future]] = []
        self.wait_resume: dict[str, list[asyncio.Future]] = {}
        self.usage: float = 0.0
        self.hit_rate: float = 1.0
        self._prev_hit: float | None = None
        self._prev_tot: float | None = None
        self._task: asyncio.Task | None = None
        self.stats = {
            'w_min_seen': self.W,
            'w_max_seen': self.W,
            'inc_steps': 0,
            'dec_steps': 0,
            'pauses': 0,
            'admitted': 0,
        }

    def start(self) -> None:
        self._task = asyncio.ensure_future(self._loop())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except BaseException:
                pass

    async def _poll(self) -> None:
        async with self.s.get(self.url + '/metrics') as r:
            text = await r.text()
        u, h_cum, t_cum = parse_kv_and_hits(text)
        self.usage = u
        if self._prev_tot is not None:
            dt = t_cum - self._prev_tot
            dh = h_cum - self._prev_hit
            if dt > 0:
                self.hit_rate = max(0.0, min(1.0, dh / dt))
        self._prev_hit, self._prev_tot = h_cum, t_cum

    def _tick(self) -> None:
        c = self.cfg
        if self.usage < c['u_low']:
            new_w = min(int(c['w_max']), self.W + int(c['alpha']))
            if new_w > self.W:
                self.stats['inc_steps'] += 1
            self.W = new_w
        elif self.usage > c['u_high'] and self.hit_rate < c['h_thresh']:
            new_w = max(int(c['w_min']), int(math.floor(self.W * float(c['beta']))))
            if new_w < self.W:
                self.stats['dec_steps'] += 1
            self.W = new_w
        self.stats['w_min_seen'] = min(self.stats['w_min_seen'], self.W)
        self.stats['w_max_seen'] = max(self.stats['w_max_seen'], self.W)
        self._reconcile()

    def _running_count(self) -> int:
        return sum(1 for p in self.active if p not in self.paused)

    def _reconcile(self) -> None:
        # 1. If running programs exceed W, mark newest active programs as paused (enforced at next tool boundary)
        unpaused = [p for p in self.active if p not in self.paused]
        while len(unpaused) > self.W and len(unpaused) > int(self.cfg['w_min']):
            victim = unpaused.pop()           # pause newest admitted program first
            self.paused.add(victim)
            self.stats['pauses'] += 1
        # 2. If headroom exists, resume paused programs first (oldest paused first), then admit new programs
        while self._running_count() < self.W:
            resumed_one = False
            for p in self.active:
                if p in self.paused:
                    self.paused.remove(p)
                    for fut in self.wait_resume.pop(p, []):
                        if not fut.done():
                            fut.set_result(None)
                    resumed_one = True
                    break
            if resumed_one:
                continue
            if self.wait_admit:
                pid, fut = self.wait_admit.pop(0)
                if not fut.done():
                    self.active.append(pid)
                    self.stats['admitted'] += 1
                    fut.set_result(None)
                    continue
            break

    async def _loop(self) -> None:
        while True:
            try:
                await self._poll()
                self._tick()
            except asyncio.CancelledError:
                return
            except Exception:
                pass
            await asyncio.sleep(float(self.cfg['control_s']))

    async def acquire(self, prog_id: str, prompt_tokens: int = 0) -> None:
        if self._running_count() < self.W and not self.wait_admit and not self.paused:
            self.active.append(prog_id)
            self.stats['admitted'] += 1
            return
        fut = asyncio.get_running_loop().create_future()
        self.wait_admit.append((prog_id, fut))
        self._reconcile()
        await fut

    async def before_call(self, prog_id: str, est_context_tokens: int = 0) -> None:
        while prog_id in self.paused:
            fut = asyncio.get_running_loop().create_future()
            self.wait_resume.setdefault(prog_id, []).append(fut)
            await fut

    def after_call(self, prog_id: str, context_tokens: int = 0) -> None:
        pass

    def release(self, prog_id: str) -> None:
        self.paused.discard(prog_id)
        for fut in self.wait_resume.pop(prog_id, []):
            if not fut.done():
                fut.set_result(None)
        if prog_id in self.active:
            self.active.remove(prog_id)
        self._reconcile()
