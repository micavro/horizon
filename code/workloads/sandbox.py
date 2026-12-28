"""Local, deterministic non-LLM tools for the 6-class workload suite (no network, no docker).

CodeSandbox  real read-only commands over a frozen source corpus (default: a snapshot of the Python 3.10 standard
             library, `data/code_corpus/`, identical on every node): grep, read (sed -n), ls, and `test`
             (py_compile of the package's files in a subprocess = real CPU work). Observation text is the real
             command output; the tool's latency is max(real runtime, a seeded draw from a bimodal distribution):
             interactive commands mostly < 2 s, test runs 10-60 s with probability p_heavy (agentic coding traces).
ApiSandbox   in-process stateful service (customers, orders, products, flights) generated from the program seed;
             calls mutate state and return short JSON; latency 5-50 ms (seeded).
seeded(...)  every random choice (latency, action, argument) is a pure function of (program id, key), so
             --lock-trajectory runs replay identical tool behaviour whatever the LLM writes.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import random
import sys
import time
from pathlib import Path


LATENCY_SCALE = float(os.environ.get('AIOLOS_TOOL_LATENCY_SCALE', 1.0))   # 0 in unit tests


def seeded(program_id: str, key: str) -> random.Random:
    return random.Random(f'{program_id}|{key}')


def bimodal_latency(r: random.Random, heavy: bool, p_heavy: float = 0.7) -> float:
    """Interactive command: lognormal, median 0.4 s, capped at 2 s. Test run: 10-60 s with probability p_heavy."""
    if heavy and r.random() < p_heavy:
        return r.uniform(10.0, 60.0)
    return min(2.0, math.exp(r.gauss(math.log(0.4), 0.8)))


def truncate(text: str, max_words: int) -> str:
    w = text.split()
    return text if len(w) <= max_words else ' '.join(w[:max_words]) + ' ...[truncated]'


class CodeSandbox:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.packages = sorted(p.name for p in self.root.iterdir() if p.is_dir() and any(p.rglob('*.py')))
        if not self.packages:
            raise ValueError(f'no Python packages under {self.root}')

    def repo(self, r: random.Random) -> Path:
        return self.root / r.choice(self.packages)

    @staticmethod
    def files(repo: Path) -> list[Path]:
        return sorted(repo.rglob('*.py'))

    def repo_context(self, repo: Path, max_words: int) -> str:
        """Initial task context: the repo's files concatenated (largest first) up to max_words."""
        out, n = [], 0
        for f in sorted(self.files(repo), key=lambda p: -p.stat().st_size):
            txt = f.read_text(errors='replace')
            w = len(txt.split())
            if n + w > max_words:
                txt = truncate(txt, max_words - n)
                w = max_words - n
            out.append(f'### {f.relative_to(self.root)}\n{txt}')
            n += w
            if n >= max_words:
                break
        return '\n\n'.join(out)

    def identifiers(self, repo: Path, limit: int = 200) -> list[str]:
        ids = []
        for f in self.files(repo):
            for line in f.read_text(errors='replace').splitlines():
                s = line.strip()
                if s.startswith(('def ', 'class ')):
                    ids.append(s.split()[1].split('(')[0].split(':')[0])
                    if len(ids) >= limit:
                        return ids
        return ids or ['import']

    async def _run(self, args: list[str], timeout: float = 120.0) -> str:
        proc = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE,
                                                    stderr=asyncio.subprocess.STDOUT, cwd=str(self.root))
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout)
        except asyncio.TimeoutError:
            proc.kill()
            return 'command timed out'
        return out.decode(errors='replace')

    async def execute(self, action: dict, repo: Path, max_words: int) -> str:
        cmd = action['cmd']
        rel = repo.relative_to(self.root)
        if cmd == 'grep':
            out = await self._run(['grep', '-rn', '-m', '30', '--include=*.py', action['arg'], str(rel)])
        elif cmd == 'read':
            f = Path(action['arg'])
            lines = (self.root / f).read_text(errors='replace').splitlines()
            a = action.get('start', 1)
            out = '\n'.join(f'{i}: {l}' for i, l in enumerate(lines[a - 1:a - 1 + action.get('n', 80)], a))
        elif cmd == 'ls':
            out = '\n'.join(str(p.relative_to(self.root)) for p in sorted((self.root / rel).iterdir())[:200])
        elif cmd == 'test':
            files = [str(p.relative_to(self.root)) for p in self.files(repo)][:60]
            res = await self._run([sys.executable, '-m', 'py_compile', *files])
            out = f'compiled {len(files)} files\n' + (res or 'OK: no errors')
        else:
            out = f'unknown command {cmd}'
        return truncate(out or '(no output)', max_words)

    def locked_action(self, r: random.Random, repo: Path, p_test: float = 0.15) -> dict:
        """Seeded action for --lock-trajectory: grep / read / ls / test."""
        u = r.random()
        files = self.files(repo)
        if u < p_test:
            return {'cmd': 'test'}
        if u < p_test + 0.40:
            return {'cmd': 'grep', 'arg': r.choice(self.identifiers(repo))}
        if u < p_test + 0.85:
            f = r.choice(files)
            n_lines = max(1, len(f.read_text(errors='replace').splitlines()))
            return {'cmd': 'read', 'arg': str(f.relative_to(self.root)), 'start': r.randint(1, n_lines), 'n': 80}
        return {'cmd': 'ls'}


class ApiSandbox:
    """Deterministic stateful API (retail + airline flavour), state generated from the program seed."""

    def __init__(self, program_id: str):
        r = seeded(program_id, 'db')
        self.users = {f'u{i}': {'name': f'user{i}', 'address': f'{r.randint(1, 999)} Main St', 'tier': r.choice(
            ['basic', 'gold', 'platinum'])} for i in range(5)}
        self.products = {f'p{i}': {'name': f'item{i}', 'price': round(r.uniform(5, 500), 2), 'stock': r.randint(0, 20)}
                         for i in range(20)}
        self.orders = {f'o{i}': {'user': f'u{r.randrange(5)}', 'items': [f'p{r.randrange(20)}' for _ in range(r.randint(1, 4))],
                                 'status': r.choice(['pending', 'shipped', 'delivered'])} for i in range(12)}
        self.flights = {f'F{i}': {'from': r.choice('ABCDE'), 'to': r.choice('VWXYZ'), 'seats': r.randint(0, 9),
                                  'price': r.randint(80, 900)} for i in range(15)}

    CALLS = ['get_user', 'list_orders', 'get_order', 'search_products', 'update_address', 'cancel_order', 'refund',
             'check_flight', 'book_flight']

    def call(self, name: str, arg: str) -> str:
        if name == 'get_user':
            res = self.users.get(arg, {'error': 'no such user'})
        elif name == 'list_orders':
            res = {k: v['status'] for k, v in self.orders.items() if v['user'] == arg}
        elif name == 'get_order':
            o = self.orders.get(arg)
            res = o and {**o, 'total': round(sum(self.products[p]['price'] for p in o['items']), 2)} or {'error': 'no such order'}
        elif name == 'search_products':
            res = {k: v for k, v in self.products.items() if arg in v['name'] or arg in k}
        elif name == 'update_address':
            u = self.users.get(arg)
            if u:
                u['address'] = 'updated ' + u['address']
            res = u or {'error': 'no such user'}
        elif name == 'cancel_order':
            o = self.orders.get(arg)
            ok = bool(o) and o['status'] == 'pending'
            if ok:
                o['status'] = 'cancelled'
            res = {'cancelled': ok}
        elif name == 'refund':
            o = self.orders.get(arg)
            res = {'refunded': bool(o) and o['status'] in ('delivered', 'cancelled')}
        elif name == 'check_flight':
            res = self.flights.get(arg, {'error': 'no such flight'})
        elif name == 'book_flight':
            f = self.flights.get(arg)
            ok = bool(f) and f['seats'] > 0
            if ok:
                f['seats'] -= 1
            res = {'booked': ok}
        else:
            res = {'error': f'unknown call {name}'}
        return json.dumps(res, sort_keys=True)

    def locked_action(self, r: random.Random) -> tuple[str, str]:
        name = r.choice(self.CALLS)
        pool = {'get_user': self.users, 'list_orders': self.users, 'update_address': self.users,
                'get_order': self.orders, 'cancel_order': self.orders, 'refund': self.orders,
                'check_flight': self.flights, 'book_flight': self.flights}.get(name)
        arg = r.choice(sorted(pool)) if pool else r.choice(['item1', 'item2', 'p3', 'item1'])
        return name, arg


async def tool_node(rec, tool: str, parents, branch, group, latency: float, run):
    """Record a tool node, run `run()` (real execution), and wait until max(real runtime, latency) has passed."""
    node = rec.add_node(node_id=rec.new_id('T'), kind='tool', tool=tool, parents=parents, branch=branch, group=group,
                        start_s=rec.now())
    t0 = time.monotonic()
    out = await run()
    real = time.monotonic() - t0
    latency *= LATENCY_SCALE
    if latency > real:
        await asyncio.sleep(latency - real)
    node.update(end_s=rec.now(), injected_s=max(0.0, latency - real), real_s=real, obs_words=len(out.split()))
    return out, node


def corpus_root() -> Path:
    return Path(os.environ.get('AIOLOS_CODE_CORPUS', Path(__file__).resolve().parents[1] / 'data' / 'code_corpus'))
