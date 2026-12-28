"""Per-replica prefix index and the two online learners that turn a prefix match into an expected cache hit.

Prefix identity. Agents build every prompt by appending to the parent's message list, so prefix-cache reuse happens at
message boundaries. A chained hash h_i = blake2b-64(h_{i-1} | role | content | other fields) identifies the first i
messages; the reply of a call extends its prompt chain by one assistant message, which is exactly the prefix the next
turn of the same branch starts with. Fork siblings share the parent's chain, joins share the trunk's.

Learned quantities (zero prior, no tuned constants):
  rho_r(g)  expected fraction of a matched prefix still cached on replica r after it was last used g seconds ago.
            Observations: (g, cached_tokens / matched_tokens) from every response. Fit: non-increasing isotonic
            regression (pool-adjacent-violators) over a sliding window; per replica, pooled fallback below n_min
            observations, 1.0 before any evidence. It absorbs LRU eviction, CPU-tier hits and chat-template rewrites
            (Qwen3 strips the previous assistant turn), none of which the router can see directly.
  l(g)      probability that a (program, branch) chain idle for g seconds will be continued:
            #continuations with gap > g / (#continuations with gap > g + #chains idle now for longer than g).
            Chains of finished programs keep ageing and fade out of the warm set without a 'done' signal.
"""
from __future__ import annotations

import bisect
import hashlib
import json
from collections import OrderedDict, deque


def _content_bytes(content) -> bytes:
    if content is None:
        return b''
    if isinstance(content, str):
        return content.encode('utf-8', 'surrogatepass')
    return json.dumps(content, sort_keys=True, ensure_ascii=False).encode('utf-8', 'surrogatepass')


def message_chars(m: dict) -> int:
    c = m.get('content')
    if c is None:
        return 0
    return len(c) if isinstance(c, str) else len(json.dumps(c, ensure_ascii=False))


def extend_hash(prev: bytes, m: dict) -> bytes:
    h = hashlib.blake2b(digest_size=8)
    h.update(prev)
    h.update(str(m.get('role', '')).encode())
    h.update(b'\x00')
    h.update(_content_bytes(m.get('content')))
    extra = {k: v for k, v in m.items() if k not in ('role', 'content')}
    if extra:                                    # tool_calls, name, ...: part of the rendered prompt
        h.update(b'\x01' + json.dumps(extra, sort_keys=True, ensure_ascii=False).encode('utf-8', 'surrogatepass'))
    return h.digest()


def chain_hashes(messages: list) -> tuple[list[bytes], list[int]]:
    """(hash of the first i+1 messages, cumulative characters up to message i) for i = 0..n-1."""
    hs, cum = [], []
    prev, tot = b'', 0
    for m in messages:
        prev = extend_hash(prev, m)
        tot += message_chars(m)
        hs.append(prev)
        cum.append(tot)
    return hs, cum


class PrefixIndex:
    """Replica -> OrderedDict(hash -> [tokens, last_use_s, exact]). Bounded LRU per replica (a memory bound only;
    the value of an entry is priced by rho, not by its presence)."""

    def __init__(self, n_replicas: int, max_entries: int = 1 << 18):
        self.maps = [OrderedDict() for _ in range(n_replicas)]
        self.max_entries = int(max_entries)

    def match(self, r: int, hashes: list) -> tuple[int, int, float | None]:
        """(messages matched, tokens of the matched prefix, last use time) of the longest prefix known on r."""
        m = self.maps[r]
        for i in range(len(hashes) - 1, -1, -1):
            e = m.get(hashes[i])
            if e is not None:
                return i + 1, int(e[0]), e[1]
        return 0, 0, None

    def insert(self, r: int, hashes: list, tokens: list, now: float, exact: list | None = None) -> None:
        """Record (or touch) every prefix of a prompt sent to / served by replica r. An exact token count (from the
        engine's usage) is never overwritten by an estimate."""
        m = self.maps[r]
        for i, (h, tok) in enumerate(zip(hashes, tokens)):
            ex = bool(exact[i]) if exact is not None else False
            e = m.get(h)
            if e is None:
                m[h] = [int(tok), now, ex]
            else:
                e[1] = now
                if ex or not e[2]:
                    e[0], e[2] = int(tok), e[2] or ex
                m.move_to_end(h)
        while len(m) > self.max_entries:
            m.popitem(last=False)

    def size(self, r: int) -> int:
        return len(self.maps[r])


def _pava_nonincreasing(xs: list, ys: list) -> tuple[list, list]:
    """Isotonic (non-increasing) least-squares fit of y on sorted x; returns step function (x starts, values)."""
    blocks: list[list] = []       # [sum_y, n, x_start]
    for x, y in zip(xs, ys):
        blocks.append([y, 1, x])
        while len(blocks) >= 2 and blocks[-2][0] / blocks[-2][1] < blocks[-1][0] / blocks[-1][1]:
            s, n, _ = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += n
    return [b[2] for b in blocks], [b[0] / b[1] for b in blocks]


class ResidencyCurve:
    def __init__(self, window: int = 4096):
        self.obs: deque = deque(maxlen=window)
        self._x: list = []
        self._v: list = []
        self._dirty = False

    def add(self, gap_s: float, frac: float) -> None:
        self.obs.append((max(0.0, float(gap_s)), min(1.0, max(0.0, float(frac)))))
        self._dirty = True

    @property
    def n(self) -> int:
        return len(self.obs)

    def fit(self) -> None:
        if not self._dirty:
            return
        pts = sorted(self.obs)
        self._x, self._v = _pava_nonincreasing([p[0] for p in pts], [p[1] for p in pts])
        self._dirty = False

    def __call__(self, gap_s: float) -> float:
        self.fit()
        if not self._x:
            return 1.0
        j = bisect.bisect_right(self._x, gap_s) - 1
        return self._v[max(0, j)]


class ResidencyModel:
    """rho_r(g): per-replica curve once it has n_min observations, else the pooled curve, else 1.0 (no evidence)."""

    def __init__(self, n_replicas: int, n_min: int = 5, window: int = 4096):
        self.per = [ResidencyCurve(window) for _ in range(n_replicas)]
        self.pooled = ResidencyCurve(window)
        self.n_min = n_min

    def observe(self, r: int, gap_s: float, frac: float) -> None:
        self.per[r].add(gap_s, frac)
        self.pooled.add(gap_s, frac)

    def rho(self, r: int, gap_s: float) -> float:
        c = self.per[r]
        if c.n >= self.n_min:
            return c(gap_s)
        if self.pooled.n > 0:
            return self.pooled(gap_s)
        return 1.0


class Liveness:
    """l(g) = P(a chain idle for g is continued). Continuations are events; currently idle chains are censored."""

    def __init__(self, window: int = 4096):
        self.gaps: deque = deque(maxlen=window)
        self._sorted: list = []
        self._dirty = False

    def add_gap(self, gap_s: float) -> None:
        self.gaps.append(max(0.0, float(gap_s)))
        self._dirty = True

    def prob(self, g: float, idle_ages_sorted: list) -> float:
        if self._dirty:
            self._sorted = sorted(self.gaps)
            self._dirty = False
        if not self._sorted:
            return 1.0
        ret = len(self._sorted) - bisect.bisect_right(self._sorted, g)
        idle = len(idle_ages_sorted) - bisect.bisect_right(idle_ages_sorted, g)
        # the chain asking is itself one of the idle chains older than g' < g; counting it keeps l < 1 beyond data
        return ret / (ret + idle) if ret + idle > 0 else 0.0
