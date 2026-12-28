"""MARS root-workflow admission controller (client side, as MARS's experiments/replay/vllm_tool_baseline runner).
Defaults verbatim from MARS_preview run_experiment.py / run_baseline_continuum.sh:
  window W: init 30 (= active pool size), floor 4, +1 below low, x0.7 while overloaded, linear cap from low to high,
  control interval 0.2 s; KV high watermark 0.9, low = high - 0.05; reserve = ceil(num_gpu_blocks * (1 - 0.9));
  budget = free blocks - reserve; footprint b_s = ceil(round-1 prompt tokens / block size);
  selection: FCFS at low pressure, smallest footprint first under contention, skipping roots that do not fit;
  roots with prompts > 50,000 tokens ("long") only when no short root waits (tail draining, one per opportunity);
  anti-deadlock: nothing active and nothing fits -> admit the oldest.
Not ported: MARS's CPU-backlog gate (it caps the window by tool-worker CPU load; our tools are not CPU-bound
sandboxes) -- documented deviation. KV usage is read from vLLM /metrics (vllm:kv_cache_usage_perc,
num_gpu_blocks from vllm:cache_config_info)."""
from __future__ import annotations

import asyncio
import itertools
import math
import re

DEFAULTS = dict(window_init=30, window_min=4, window_inc=1, window_dec=0.7, control_s=0.2, kv_high=0.9,
                long_tokens=50000, block_size=16)


def blocks(tokens: int, block_size: int) -> int:
    return int(math.ceil(tokens / float(block_size))) if tokens > 0 and block_size > 0 else 0


def select(entries, n: int, budget: int, low_pressure: bool, long_tokens: int, block_size: int):
    """Pure selection step. entries: list of (seq, prompt_tokens). Returns seqs to admit, in order."""
    short = [e for e in entries if e[1] <= long_tokens]
    longs = [e for e in entries if e[1] > long_tokens]
    order = sorted(short, key=lambda e: e[0]) if low_pressure else sorted(short, key=lambda e: (e[1], e[0]))
    out = []
    for seq, tok in order:
        if n <= 0:
            break
        b = blocks(tok, block_size)
        if b <= budget:
            out.append(seq); n -= 1; budget -= b
    if not short and longs and n > 0:                       # tail draining: one large prefix per opportunity
        for seq, tok in sorted(longs):
            if blocks(tok, block_size) <= budget:
                out.append(seq)
                break
    return out


class MarsAdmission:
    def __init__(self, session, base_url: str, **kw):
        import os
        self.cfg = {**DEFAULTS, **kw}
        if os.environ.get('MARS_WINDOW_INIT'):          # sensitivity: MARS's active-pool size is a deployment knob
            self.cfg['window_init'] = int(os.environ['MARS_WINDOW_INIT'])
        self.s, self.url = session, base_url.rstrip('/')
        self.W = self.cfg['window_init']
        self.active = 0
        self.queue: dict = {}            # seq -> (prompt_tokens, future)
        self.seq = itertools.count()
        self.num_blocks = None
        self.usage = 0.0
        self.overloaded = False
        self.task = None
        self.stats = {'admitted': 0, 'deadlock_admits': 0, 'window_min_seen': self.W}

    async def _poll(self):
        async with self.s.get(self.url + '/metrics') as r:
            text = await r.text()
        m = re.search(r'^vllm:kv_cache_usage_perc\{[^}]*\} ([0-9.eE+-]+)', text, re.M)
        if m:
            self.usage = float(m.group(1))
        if self.num_blocks is None:
            m = re.search(r'num_gpu_blocks="(\d+)"', text)
            if m:
                self.num_blocks = int(m.group(1))

    def _tick(self):
        c = self.cfg
        high, low = c['kv_high'], max(0.0, min(c['kv_high'] - 0.01, c['kv_high'] - 0.05))
        if self.usage > high:
            self.overloaded = True
        elif self.usage < low:
            self.overloaded = False
        if self.overloaded:
            self.W = max(c['window_min'], int(math.floor(self.W * c['window_dec'])))
        elif self.usage < low:
            self.W = min(c['window_init'], self.W + c['window_inc'])
        fraction = min(1.0, max(0.0, (self.usage - low) / max(high - low, 1e-6)))
        cap = round(c['window_init'] - fraction * (c['window_init'] - c['window_min']))
        self.W = min(self.W, cap)
        self.stats['window_min_seen'] = min(self.stats['window_min_seen'], self.W)
        if not self.queue:
            return
        nb = self.num_blocks or 10 ** 9
        free = int((1.0 - self.usage) * nb)
        budget = max(0, free - int(math.ceil(nb * (1.0 - high))))
        n = max(0, self.W - self.active)
        entries = [(s, tok) for s, (tok, _) in self.queue.items()]
        low_pressure = self.usage < low and len(entries) <= n
        chosen = select(entries, n, budget, low_pressure, c['long_tokens'], c['block_size'])
        if not chosen and self.active == 0:
            chosen = [min(self.queue)]
            self.stats['deadlock_admits'] += 1
        for s in chosen:
            _, fut = self.queue.pop(s)
            if fut.done():                       # waiter was cancelled: nothing to admit, no slot taken
                continue
            self.active += 1
            self.stats['admitted'] += 1
            fut.set_result(True)

    async def run(self):
        while True:
            try:
                await self._poll()
            except Exception:
                self.stats['poll_errors'] = self.stats.get('poll_errors', 0) + 1
            try:
                self._tick()
            except Exception:                    # never let one bad tick stop admission for the rest of the run
                self.stats['tick_errors'] = self.stats.get('tick_errors', 0) + 1
            await asyncio.sleep(self.cfg['control_s'])

    def start(self):
        self.task = asyncio.ensure_future(self.run())

    async def acquire(self, prompt_tokens: int):
        fut = asyncio.get_event_loop().create_future()
        key = next(self.seq)
        self.queue[key] = (prompt_tokens, fut)
        try:
            await fut
        except asyncio.CancelledError:
            self.queue.pop(key, None)
            raise

    def release(self):
        self.active = max(0, self.active - 1)
