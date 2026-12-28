"""Zero-prior online predictor for program-aware prefill gating (replaces hardcoded PRIOR_CALLS / PRIOR_NEW and
pred_out = 0.6 * max_tokens).

Only features a serving proxy can observe at submit time are used; no workload / application labels:
  structured  the call requests structured output (response_format / JSON mode)
  new_tokens  tokens appended since the program's previous call (tool observation size)
  depth       number of the program's completed calls
  cum_new     cumulative new tokens of the program so far
  last_out    the program's previous output length
Two online models, both starting empty and learning from the live stream:
  out-length   E[log output tokens | key] with backoff (structured, new_tok bucket, depth bucket, last_out bucket)
               -> (structured, new_tok bucket) -> (structured) -> global; prediction = exp(mean log) * 1.25
  remaining    E[remaining program GPU work | state] learned when a program ends (every state it passed through
               gets its true remaining work); backoff (depth, cum_new, new_tok, structured) -> (depth, cum_new)
               -> (depth) -> global; cold start: attained work (LAS-like), so young programs go first.
GPU work of a call = new_tokens * s_per_tok + output_tokens * decode_s (calibrated constants of the engine).
"""
from __future__ import annotations

import math
from collections import defaultdict


def b2(x: float) -> int:
    return int(math.log2(max(1.0, x)))


def depth_bucket(d: int) -> int:
    return d if d < 3 else (3 if d < 6 else (4 if d < 12 else 5))


class _Stat:
    __slots__ = ('n', 's')

    def __init__(self):
        self.n, self.s = 0, 0.0

    def add(self, x):
        self.n += 1
        self.s += x

    @property
    def mean(self):
        return self.s / self.n


class OnlinePredictor:
    def __init__(self, s_per_tok: float = 1 / 12000, decode_s: float = 0.02, min_n: int = 5,
                 default_out: float = 64.0):
        self.spt, self.dec, self.min_n, self.default_out = s_per_tok, decode_s, min_n, default_out
        self.out_stats = [defaultdict(_Stat) for _ in range(4)]
        self.rem_stats = [defaultdict(_Stat) for _ in range(4)]
        self.prog = {}                           # program_id -> state
        self.n_out_obs = self.n_prog_obs = 0

    # ---- keys -------------------------------------------------------------------------------------------------
    @staticmethod
    def _out_keys(structured, new_tokens, depth, last_out):
        s = int(bool(structured))
        return [(s, b2(new_tokens), depth_bucket(depth), b2(last_out)), (s, b2(new_tokens)), (s,), ()]

    @staticmethod
    def _rem_keys(structured, new_tokens, depth, cum_new):
        db = depth_bucket(depth)
        return [(db, b2(cum_new), b2(new_tokens), int(bool(structured))), (db, b2(cum_new)), (db,), ()]

    def _lookup(self, tables, keys):
        for t, k in zip(tables, keys):
            st = t.get(k)
            if st is not None and st.n >= self.min_n:
                return st.mean
        return None

    # ---- API --------------------------------------------------------------------------------------------------
    def attained(self, program_id: str) -> float:
        """GPU work (s) of the program's calls that have completed so far."""
        st = self.prog.get(program_id)
        return st['work'] if st is not None else 0.0

    def predict(self, program_id: str, structured: bool, new_tokens: int, call_id=None) -> tuple[float, float]:
        """Returns (rank = predicted remaining GPU work in seconds, predicted output tokens) for the call about to
        be submitted, and remembers the state for learning."""
        st = self.prog.setdefault(program_id, {'depth': 0, 'cum_new': 0, 'last_out': 0, 'work': 0.0, 'states': []})
        m = self._lookup(self.out_stats, self._out_keys(structured, new_tokens, st['depth'], st['last_out']))
        pred_out = math.exp(m) * 1.25 if m is not None else self.default_out
        cum = st['cum_new'] + new_tokens
        rem = self._lookup(self.rem_stats, self._rem_keys(structured, new_tokens, st['depth'], cum))
        own = new_tokens * self.spt + pred_out * self.dec
        rank = rem if rem is not None else st['work'] + own      # cold start: attained work (young first)
        st['states'].append((self._rem_keys(structured, new_tokens, st['depth'], cum), st['work']))
        # pending state per CALL: fork-join programs have up to 8 calls in flight; one slot per program (the old
        # code) let parallel branches overwrite each other, so only one call per fork wave was ever observed
        # snapshot the exact keys used at prediction time: a sibling finishing first changes depth / last_out
        st.setdefault('_pending', {})[call_id] = (structured, new_tokens,
                                                  self._out_keys(structured, new_tokens, st['depth'], st['last_out']))
        return rank, pred_out

    def observe_call(self, program_id: str, output_tokens: int, call_id=None) -> None:
        st = self.prog.get(program_id)
        if st is None or call_id not in st.get('_pending', {}):
            return
        structured, new_tokens, keys = st['_pending'].pop(call_id)
        for t, k in zip(self.out_stats, keys):
            t[k].add(math.log(max(1, output_tokens)))
        self.n_out_obs += 1
        st['work'] += new_tokens * self.spt + output_tokens * self.dec
        st['depth'] += 1
        st['cum_new'] += new_tokens
        st['last_out'] = output_tokens

    def observe_program_end(self, program_id: str) -> None:
        st = self.prog.pop(program_id, None)
        if st is None:
            return
        total = st['work']
        for keys, work_before in st['states']:
            for t, k in zip(self.rem_stats, keys):
                t[k].add(total - work_before)
        self.n_prog_obs += 1


class RequestPredictor:
    """Program-BLIND baseline (req_gate): no program id, no depth / cumulative tokens / previous outputs.
    Learns E[log output | structured, new_tok bucket] online from the call stream and ranks every call by its own
    predicted GPU work (new_tokens * s_per_tok + pred_out * decode_s): classic request-level SJF information."""

    def __init__(self, s_per_tok: float = 1 / 12000, decode_s: float = 0.02, min_n: int = 5, default_out: float = 64.0):
        self.spt, self.dec, self.min_n, self.default_out = s_per_tok, decode_s, min_n, default_out
        self.stats = [defaultdict(_Stat) for _ in range(3)]

    @staticmethod
    def _keys(structured, new_tokens):
        s = int(bool(structured))
        return [(s, b2(new_tokens)), (s,), ()]

    def predict(self, structured: bool, new_tokens: int) -> tuple[float, float]:
        m = None
        for t, k in zip(self.stats, self._keys(structured, new_tokens)):
            st = t.get(k)
            if st is not None and st.n >= self.min_n:
                m = st.mean
                break
        pred_out = math.exp(m) * 1.25 if m is not None else self.default_out
        return new_tokens * self.spt + pred_out * self.dec, pred_out

    def observe(self, structured: bool, new_tokens: int, output_tokens: int) -> None:
        for t, k in zip(self.stats, self._keys(structured, new_tokens)):
            t[k].add(math.log(max(1, output_tokens)))
