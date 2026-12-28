"""ThunderAgent single-node program-aware Pause/Restore scheduler (ICML 2026 Spotlight, arXiv:2602.13692 §4).

Faithful client-side implementation of ThunderAgent's core single-engine scheduling policy over unmodified vLLM:
  - Program state P = <ID, c (context tokens), phase (Reasoning | Acting), state (Active | Paused | Terminated)>.
  - Periodic thrashing check every delta_t = 5.0 s (paper default §5.1) reading vLLM KV utilization & total capacity.
  - High-watermark Pause (kv_usage >= high_wm): pause complete programs at generate<->tool boundaries until
    estimated usage is within high_wm. Victim selection follows §4.3.1:
      1) Acting programs carry exponential cache retention weight w(P) = c_P * 2^(-t_acting) (paper default f(t)=2^-t);
      2) Within each phase, pause the shortest raw context first (Eq. 10).
      Never pauses the last active program (deadlock-free).
  - Low-watermark Restore (kv_usage < low_wm): restore paused/waiting programs from the global waiting queue
    (reasoning or pending calls first, shorter contexts first within each class, then FIFO arrivals) while capacity fits.
"""
from __future__ import annotations

import asyncio
import math
import os
import re
import time
from collections import deque
from dataclasses import dataclass, field

DEFAULTS = dict(
    check_interval_s=5.0,    # paper default delta_t = 5 s
    poll_s=0.5,              # lightweight metrics poll cadence for timely restore when KV drops
    high_wm=0.85,            # high KV watermark triggering pause
    low_wm=0.70,             # low KV watermark allowing restore/admit
    min_active=2,            # anti-deadlock floor
    max_active=64,           # engine max_num_seqs bound
)


@dataclass
class ProgState:
    pid: str
    context_tokens: int = 256
    in_flight_calls: int = 0
    acting_since: float = 0.0
    paused: bool = False
    admitted_at: float = 0.0
    # Includes calls blocked on restore. Shared-prefix branches are charged at least their longest context.
    call_contexts: dict[object, int] = field(default_factory=dict)
    anonymous_calls: deque = field(default_factory=deque)

    def update_context(self, tokens: int = 0) -> None:
        longest = max(self.call_contexts.values(), default=0)
        self.context_tokens = longest or max(0, tokens) or self.context_tokens


def parse_kv_metrics(prom_text: str) -> tuple[float, int]:
    """Return (kv_usage_frac, total_kv_tokens_capacity)."""
    usage = 0.0
    m = re.search(r'^vllm:kv_cache_usage_perc\{[^}]*\}\s+([0-9.eE+-]+)', prom_text, re.M)
    if m:
        usage = float(m.group(1))
    num_blocks = 0
    block_size = 16
    mb = re.search(r'num_gpu_blocks="(\d+)"', prom_text)
    if mb:
        num_blocks = int(mb.group(1))
    ms = re.search(r'block_size="(\d+)"', prom_text)
    if ms:
        block_size = int(ms.group(1))
    return usage, num_blocks * block_size


class ThunderAgentController:
    needs_swe_prompt = True
    tracks_call_ids = True

    def __init__(self, session, base_url: str, **kw):
        self.cfg = {**DEFAULTS, **kw}
        if os.environ.get('THUNDER_CHECK_S'):
            self.cfg['check_interval_s'] = float(os.environ['THUNDER_CHECK_S'])
        if os.environ.get('THUNDER_HIGH_WM'):
            self.cfg['high_wm'] = float(os.environ['THUNDER_HIGH_WM'])
        self.s = session
        self.url = base_url.rstrip('/')
        self.progs: dict[str, ProgState] = {}
        self.wait_admit: list[tuple[str, int, asyncio.Future]] = []
        self.wait_resume: dict[str, list[asyncio.Future]] = {}
        self.kv_usage: float = 0.0
        self.kv_cap_tokens: int = 0
        self._last_pause_check: float = 0.0
        self._task: asyncio.Task | None = None
        self.stats = {
            'pause_checks': 0,
            'pauses': 0,
            'restores': 0,
            'admitted': 0,
            'max_active_seen': 0,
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

    def _active_unpaused(self) -> list[ProgState]:
        return [p for p in self.progs.values() if not p.paused]

    @staticmethod
    def _effective_tokens(p: ProgState, now: float) -> float:
        if p.in_flight_calls > 0 or p.call_contexts:
            return float(p.context_tokens)
        return p.context_tokens * 2.0 ** -min(max(0.0, now - p.acting_since), 30.0)

    def _active_context_tokens(self, now: float) -> float:
        return sum(self._effective_tokens(p, now) for p in self.progs.values() if not p.paused)

    def _occupied(self, now: float) -> float:
        return max(self.kv_usage * self.kv_cap_tokens, self._active_context_tokens(now))

    async def _poll(self) -> None:
        async with self.s.get(self.url + '/metrics') as r:
            text = await r.text()
        u, cap = parse_kv_metrics(text)
        self.kv_usage = u
        if cap > 0:
            self.kv_cap_tokens = cap

    @staticmethod
    def _pause_key(p: ProgState) -> float:
        """Eq. (10), highest first. Decay applies only to capacity accounting."""
        return 1.0 / max(1, p.context_tokens) + float(p.in_flight_calls == 0)

    def _restore_score(self, p: ProgState) -> float:
        reasoning = p.in_flight_calls > 0 or bool(self.wait_resume.get(p.pid))
        return 1.0 / max(1, p.context_tokens) + (1.0 if reasoning else 0.0)

    def _tick(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        c = self.cfg
        high_wm = float(c['high_wm'])
        # Effective utilization: max of engine KV usage and logical active-program footprint / capacity
        cur_tokens = self._active_context_tokens(now)
        target_tokens = int(high_wm * self.kv_cap_tokens)
        high = self.kv_usage >= high_wm or (self.kv_cap_tokens > 0 and cur_tokens > target_tokens)

        # Periodic high-watermark thrashing check (every delta_t = 5s)
        if high and (now - self._last_pause_check) >= float(c['check_interval_s']):
            self._last_pause_check = now
            self.stats['pause_checks'] += 1
            active = self._active_unpaused()
            active.sort(key=self._pause_key, reverse=True)
            # At least one victim under measured KV pressure, then stop within the high watermark.
            paused_this_round = 0
            for v in active:
                if len(active) - paused_this_round <= int(c['min_active']):
                    break
                if paused_this_round > 0 and (target_tokens == 0 or cur_tokens <= target_tokens):
                    break
                v.paused = True
                paused_this_round += 1
                cur_tokens = max(0, cur_tokens - self._effective_tokens(v, now))
                self.stats['pauses'] += 1

        # Restore paused or admit queued programs when below low watermark (or below min_active)
        self._try_restore_and_admit(now)

    def _try_restore_and_admit(self, now: float) -> None:
        c = self.cfg
        low_wm = float(c['low_wm'])
        cap = self.kv_cap_tokens
        limit = int(float(c['high_wm']) * cap)
        occupied = self._occupied(now)
        while True:
            n_act = len(self._active_unpaused())
            self.stats['max_active_seen'] = max(self.stats['max_active_seen'], n_act)
            if n_act >= int(c['max_active']):
                break
            must_admit = n_act < int(c['min_active'])
            eff_usage = occupied / cap if cap > 0 else self.kv_usage
            if not must_admit and eff_usage >= low_wm:
                break
            # A restored program starts at full weight. Reserve each admission against this poll's estimate.
            # Only an empty active set may bypass the capacity check to break a deadlock.
            paused = (p for p in self.progs.values() if p.paused and
                      (n_act == 0 or cap <= 0 or occupied + p.context_tokens <= limit))
            p = max(paused, key=self._restore_score, default=None)
            if p is not None:
                p.paused = False
                p.acting_since = now
                occupied += p.context_tokens
                self.stats['restores'] += 1
                for fut in self.wait_resume.pop(p.pid, []):
                    if not fut.done():
                        fut.set_result(None)
                continue
            # Otherwise admit next waiting program from global FIFO queue
            if self.wait_admit:
                pid, init_tok, fut = self.wait_admit[0]
                if fut.done():
                    self.wait_admit.pop(0)
                    continue
                if not must_admit and cap > 0 and occupied + init_tok > limit:
                    break
                self.wait_admit.pop(0)
                self.progs[pid] = ProgState(pid, context_tokens=init_tok, acting_since=now, admitted_at=now)
                occupied += init_tok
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
            await asyncio.sleep(float(self.cfg['poll_s']))

    async def acquire(self, prog_id: str, prompt_tokens: int = 256) -> None:
        now = time.monotonic()
        n_act = len(self._active_unpaused())
        cap = self.kv_cap_tokens
        high = float(self.cfg['high_wm'])
        init_tok = max(256, prompt_tokens)
        fits = self._occupied(now) + init_tok <= int(high * cap) if cap > 0 else self.kv_usage < high
        # Hysteresis: when nothing is paused, admit freely below high_wm; when draining paused queue, wait for low_wm
        has_paused = any(p.paused for p in self.progs.values())
        can_admit = (
            not self.wait_admit
            and not has_paused
            and n_act < int(self.cfg['max_active'])
            and (n_act < int(self.cfg['min_active']) or fits)
        )
        if can_admit:
            self.progs[prog_id] = ProgState(
                pid=prog_id, context_tokens=init_tok,
                in_flight_calls=0, acting_since=now, paused=False, admitted_at=now
            )
            self.stats['admitted'] += 1
            self.stats['max_active_seen'] = max(self.stats['max_active_seen'], n_act + 1)
            return
        fut = asyncio.get_running_loop().create_future()
        self.wait_admit.append((prog_id, init_tok, fut))
        self._try_restore_and_admit(now)
        await fut

    async def before_call(self, prog_id: str, est_context_tokens: int = 0, call_id: str | None = None) -> None:
        p = self.progs.get(prog_id)
        if p is None:
            return
        key = call_id if call_id is not None else object()
        p.call_contexts[key] = max(0, est_context_tokens)
        p.update_context()
        while self.progs.get(prog_id) is p and p.paused:
            fut = asyncio.get_running_loop().create_future()
            self.wait_resume.setdefault(prog_id, []).append(fut)
            try:
                await fut
            except asyncio.CancelledError:
                p.call_contexts.pop(key, None)
                p.update_context()
                pending = self.wait_resume.get(prog_id)
                if pending and fut in pending:
                    pending.remove(fut)
                    if not pending:
                        del self.wait_resume[prog_id]
                raise
        if self.progs.get(prog_id) is p:
            if call_id is None:
                p.anonymous_calls.append(key)
            p.in_flight_calls += 1

    def after_call(self, prog_id: str, context_tokens: int = 0, call_id: str | None = None) -> None:
        p = self.progs.get(prog_id)
        if p is not None:
            key = p.anonymous_calls.popleft() if call_id is None and p.anonymous_calls else call_id
            p.call_contexts.pop(key, None)
            p.in_flight_calls = max(0, p.in_flight_calls - 1)
            p.update_context(context_tokens)
            if p.in_flight_calls == 0:
                p.acting_since = time.monotonic()

    def release(self, prog_id: str) -> None:
        self.progs.pop(prog_id, None)
        for fut in self.wait_resume.pop(prog_id, []):
            if not fut.done():
                fut.set_result(None)
        self._try_restore_and_admit(time.monotonic())
