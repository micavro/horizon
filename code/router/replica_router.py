"""Multi-replica router: an OpenAI-compatible proxy in front of R local vLLM replicas.

  python replica_router.py --port 8100 --backends http://127.0.0.1:8000,...,http://127.0.0.1:8003 \
      --policy horizon_mr --engine-discipline srpt --decisions router.jsonl --stats-out router-stats.json

Contract (tests/branching_workloads_20261210/test_replica_router.py):
  - POST /v1/chat/completions: the client sees the backend's status, body bytes and headers unchanged (hop-by-hop
    headers excepted); the request body is forwarded byte-identically unless the router must edit vllm_xargs:
      * aiolos_new_tokens is DROPPED when the call goes to a replica that does not hold its longest known prefix
        (the hint means 'tokens since this chain's previous call' and is only valid where that prefix lives;
        engine_hook/prio_gate.py takes min(rem, hint) with a CPU tier, so a stale hint would undercount prefill);
      * autellix_mr sets aiolos_attained (cluster-wide attained service).
    X-Aiolos-Program / X-Aiolos-Branch (workloads/run_workload.py --router-headers) are consumed and stripped.
  - Client disconnects cancel the upstream request (handler_cancellation), as a direct client->vLLM call would.
  - GET /health: 200 iff every replica's /health is 200. GET /v1/models: proxied. GET /router/stats: JSON.
  - GET /metrics: 404 on purpose -- scrape replicas directly (an aggregated scrape would silently corrupt the
    single-backend KV parsers of the Thunder / CONCUR / MARS client controllers).
  - Every completed or failed call appends one JSON line to --decisions.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from cost_model import Calib, fit_prefill  # noqa: E402
from policies import make_policy  # noqa: E402
from state import ClusterState, parse_metrics  # noqa: E402

HOP = {'connection', 'keep-alive', 'proxy-authenticate', 'proxy-authorization', 'te', 'trailers',
       'transfer-encoding', 'upgrade', 'content-length', 'host'}
STRIP_REQ = HOP | {'x-aiolos-program', 'x-aiolos-branch'}
STRIP_RESP = HOP | {'date', 'server'}


class Router:
    def __init__(self, backends: list[str], policy: str, discipline: str, calib: Calib, decisions: str | None = None,
                 stats_out: str | None = None, poll_s: float = 1.0, refit_s: float = 1.0,
                 max_index_entries: int = 1 << 18, policy_kw: dict | None = None):
        self.backends = [b.rstrip('/') for b in backends]
        self.policy = make_policy(policy, len(self.backends), **(policy_kw or {}))
        self.cl = ClusterState(len(self.backends), calib, discipline, max_index_entries,
                               unified=bool(getattr(self.policy, 'unified', False)))
        self.poll_s, self.refit_s = poll_s, refit_s
        self.decisions_path, self.stats_out = decisions, stats_out
        self._log = open(decisions, 'a', encoding='utf-8') if decisions else None
        self.session = None
        self._tasks: list = []
        self.metrics_ok = [0] * len(self.backends)
        self.metrics_fail = [0] * len(self.backends)

    # --- lifecycle -------------------------------------------------------------------------------------------
    async def start(self, app=None):
        import aiohttp
        self.session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=0, force_close=True, enable_cleanup_closed=True),
            auto_decompress=False,
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=None))
        self._tasks = [asyncio.ensure_future(self._poll_loop()), asyncio.ensure_future(self._refit_loop())]
        if self.policy.tick_s:
            self._tasks.append(asyncio.ensure_future(self._tick_loop()))
        if self.stats_out:
            self._tasks.append(asyncio.ensure_future(self._stats_loop()))

    async def stop(self, app=None):
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            try:
                await t
            except BaseException:
                pass
        self.write_stats()
        if self.session is not None:
            await self.session.close()
        if self._log is not None:
            self._log.close()
            self._log = None

    async def _poll_loop(self):
        import aiohttp
        while True:
            async def one(r, url):
                try:
                    async with self.session.get(
                        url + '/metrics', timeout=aiohttp.ClientTimeout(total=5), auto_decompress=True
                    ) as resp:
                        resp.raise_for_status()
                        text = await resp.text()
                    metrics = parse_metrics(text)
                    if 'kv_usage' not in metrics or not metrics.get('capacity_tokens'):
                        raise ValueError('incomplete replica metrics')
                    self.cl.apply_metrics(r, metrics)
                    self.metrics_ok[r] += 1
                except asyncio.CancelledError:
                    raise
                except Exception:
                    self.metrics_fail[r] += 1
            await asyncio.gather(*(one(r, u) for r, u in enumerate(self.backends)))
            await asyncio.sleep(self.poll_s)

    async def _refit_loop(self):
        while True:
            await asyncio.sleep(self.refit_s)
            try:
                self.cl.refit()
            except Exception as exc:     # never let a learner error take the proxy down
                print(f'[router] refit error: {exc!r}', file=sys.stderr, flush=True)

    async def _tick_loop(self):
        while True:
            await asyncio.sleep(self.policy.tick_s)
            try:
                self.policy.tick(self.cl, self.cl.clock())
            except Exception as exc:
                print(f'[router] policy tick error: {exc!r}', file=sys.stderr, flush=True)

    async def _stats_loop(self):
        while True:
            await asyncio.sleep(10.0)
            self.write_stats()

    def stats(self) -> dict:
        return {**self.cl.stats(), 'policy': self.policy.manifest(), 'backends': self.backends,
                'metrics_polls_ok': self.metrics_ok, 'metrics_polls_failed': self.metrics_fail,
                'calib': vars(self.cl.calib)}

    def write_stats(self):
        if self.stats_out:
            tmp = self.stats_out + '.tmp'
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(self.stats(), f, indent=1)
            Path(tmp).replace(self.stats_out)

    # --- request path ----------------------------------------------------------------------------------------
    def _log_line(self, rec: dict):
        if self._log is not None:
            self._log.write(json.dumps(rec, separators=(',', ':')) + '\n')
            self._log.flush()

    async def handle_chat(self, request):
        import aiohttp
        from aiohttp import web
        t_in = time.monotonic()
        raw = await request.read()
        try:
            body = json.loads(raw)
            if not isinstance(body, dict):
                raise ValueError('body is not a JSON object')
        except ValueError:
            body = None
        prog = request.headers.get('X-Aiolos-Program') or None
        branch = request.headers.get('X-Aiolos-Branch') or ''
        cl = self.cl
        call = cl.new_call(body or {}, prog, branch)
        if body is None:                              # not ours to interpret: least loaded, untouched
            r, info = self.policy.least_loaded(cl), {'mode': 'unparsed'}
        else:
            r, info = await self.policy.route(call, cl)
        data = raw
        if body is not None:
            changed = False
            xargs = body.get('vllm_xargs')
            if isinstance(xargs, dict) and 'aiolos_new_tokens' in xargs and not cl.keep_new_tokens_hint(call, r):
                xargs.pop('aiolos_new_tokens')
                cl.counters['new_tokens_dropped'] += 1
                changed = True
            x2 = xargs if isinstance(xargs, dict) else {}
            if self.policy.adjust_xargs(call, r, x2):
                body['vllm_xargs'] = x2
                changed = True
            if changed:
                data = json.dumps(body).encode('utf-8')
        headers = {k: v for k, v in request.headers.items() if k.lower() not in STRIP_REQ}
        cl.dispatch(call, r)
        call.info = info
        cl.overhead_ms.append((time.monotonic() - t_in) * 1000.0)
        url = self.backends[r] + '/v1/chat/completions'
        status, payload, rheaders, err = None, b'', {}, None
        for attempt in range(2):
            t_post = time.monotonic()
            req_headers = headers if attempt == 0 else {**headers, 'Connection': 'close'}
            err = None
            try:
                async with self.session.post(url, data=data, headers=req_headers) as resp:
                    status = resp.status
                    rheaders = {k: v for k, v in resp.headers.items() if k.lower() not in STRIP_RESP}
                    if body is not None and body.get('stream'):
                        out = web.StreamResponse(status=status, headers=rheaders)
                        await out.prepare(request)
                        async for chunk in resp.content.iter_any():
                            await out.write(chunk)
                        await out.write_eof()
                        cl.complete(call, None, None)
                        self.policy.on_complete(call, None, cl.clock())
                        self._log_line(self._rec(call, status, None, t_in))
                        return out
                    payload = await resp.read()
                break
            except asyncio.CancelledError:
                cl.abort(call)
                self.policy.on_abort(call, cl.clock())
                self._log_line(self._rec(call, 'cancelled', None, t_in))
                raise
            except (aiohttp.ClientOSError, aiohttp.ServerDisconnectedError) as exc:
                if attempt == 0 and status is None and (time.monotonic() - t_post) < 2.0:
                    cl.counters['stale_conn_retries'] = cl.counters.get('stale_conn_retries', 0) + 1
                    continue
                err = repr(exc)
                break
            except aiohttp.ClientError as exc:
                err = repr(exc)
                break
        if err is not None:
            cl.abort(call, error=True)
            self.policy.on_abort(call, cl.clock())
            self._log_line(self._rec(call, 'upstream_error', None, t_in, err))
            return web.Response(status=502, text=f'router: upstream replica {r} failed: {err}')
        usage = None
        if status == 200 and 'content-encoding' not in {k.lower() for k in rheaders}:
            try:
                d = json.loads(payload)
                usage = d.get('usage') or {}
                ch = (d.get('choices') or [{}])[0]
                reply = (ch.get('message') or {}).get('content')
                cl.complete(call, usage, reply if reply is not None else '')
            except (ValueError, AttributeError, IndexError, TypeError):
                cl.complete(call, None, None)
            self.policy.on_complete(call, usage, cl.clock())
        elif status == 200:
            cl.complete(call, None, None)
            self.policy.on_complete(call, None, cl.clock())
        else:
            cl.abort(call, error=True)
            self.policy.on_abort(call, cl.clock())
        self._log_line(self._rec(call, status, usage, t_in))
        return web.Response(body=payload, status=status, headers=rheaders)

    def _rec(self, c, status, usage, t_in, err=None) -> dict:
        u = usage or {}
        rec = {'t': round(time.time(), 3), 'cid': c.cid, 'prog': c.prog, 'branch': c.branch, 'r': c.replica,
               'kind': c.kind, 'best': c.best, 'L': round(c.L), 'u': round(c.u), 'pf': round(c.pf, 4),
               'hhat': [round(h) for h in c.hhat], 'match': c.match_tok, 'status': status,
               'prompt_tokens': u.get('prompt_tokens'), 'cached': (u.get('prompt_tokens_details') or {}).get(
                   'cached_tokens'), 'out': u.get('completion_tokens'),
               'latency_s': round(time.monotonic() - t_in, 4), 'info': c.info}
        if err:
            rec['error'] = err[:300]
        return rec

    async def handle_health(self, request):
        import aiohttp
        from aiohttp import web

        async def one(u):
            try:
                async with self.session.get(u + '/health', timeout=aiohttp.ClientTimeout(total=5)) as r:
                    return r.status == 200
            except Exception:
                return False
        ok = await asyncio.gather(*(one(u) for u in self.backends))
        for r, good in enumerate(ok):
            self.cl.replicas[r].healthy = bool(good)
        if all(ok):
            return web.Response(text='ok')
        return web.Response(status=503, text=json.dumps({'healthy': ok}))

    async def handle_models(self, request):
        import aiohttp
        from aiohttp import web
        last = None
        for u in self.backends:
            try:
                async with self.session.get(u + '/v1/models', timeout=aiohttp.ClientTimeout(total=10)) as r:
                    body = await r.read()
                    hdr = {k: v for k, v in r.headers.items() if k.lower() not in STRIP_RESP}
                    return web.Response(body=body, status=r.status, headers=hdr)
            except Exception as exc:
                last = exc
        return web.Response(status=502, text=f'router: no replica answered /v1/models: {last!r}')

    async def handle_stats(self, request):
        from aiohttp import web
        return web.json_response(self.stats())

    async def handle_metrics(self, request):
        from aiohttp import web
        return web.Response(status=404, text='router does not aggregate /metrics: scrape each replica directly\n')

    def app(self):
        from aiohttp import web
        app = web.Application(client_max_size=64 * 1024 * 1024)
        app.router.add_post('/v1/chat/completions', self.handle_chat)
        app.router.add_get('/health', self.handle_health)
        app.router.add_get('/v1/models', self.handle_models)
        app.router.add_get('/router/stats', self.handle_stats)
        app.router.add_get('/metrics', self.handle_metrics)
        app.on_startup.append(self.start)
        app.on_cleanup.append(self.stop)
        return app


def make_runner(app):
    from aiohttp import web
    try:
        return web.AppRunner(app, handler_cancellation=True, access_log=None)
    except TypeError:                                 # aiohttp < 3.9: handlers were always cancelled
        return web.AppRunner(app, access_log=None)


async def serve(router: Router, host: str, port: int):
    from aiohttp import web
    runner = make_runner(router.app())
    await runner.setup()
    site = web.TCPSite(runner, host, port)
    await site.start()
    print(f'[router] listening on http://{host}:{port} policy={router.policy.name} '
          f'discipline={router.cl.model.discipline} backends={router.backends}', flush=True)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError):
            pass
    await stop.wait()
    await runner.cleanup()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8100)
    ap.add_argument('--backends', help='comma-separated replica base URLs')
    ap.add_argument('--base-port', type=int, help='alternative to --backends: 127.0.0.1:base..base+R-1')
    ap.add_argument('--replicas', type=int, default=0)
    ap.add_argument('--policy', required=True, help='rr | jsq | sticky | cache_aware | autellix_mr | thunder_mr | horizon_mr | horizon_mr_u')
    ap.add_argument('--engine-discipline', choices=['srpt', 'fcfs'], default='fcfs',
                    help='the replicas\' scheduling discipline (srpt = Horizon engine); used by horizon_mr')
    ap.add_argument('--probe', help='qwen_probe.py JSON: fit prefill cost a*u + b*u*(L-u/2)')
    ap.add_argument('--restore-s-per-tok', type=float, help='cost to restore an evicted warm token (default: recompute)')
    ap.add_argument('--decisions', help='JSONL decision log')
    ap.add_argument('--stats-out', help='router-stats.json, rewritten every 10 s and at shutdown')
    ap.add_argument('--poll-s', type=float, default=1.0, help='/metrics poll period per replica')
    ap.add_argument('--max-index-entries', type=int, default=1 << 18)
    ap.add_argument('--no-uvloop', action='store_true')
    a = ap.parse_args(argv)
    if a.backends:
        backends = [b.strip() for b in a.backends.split(',') if b.strip()]
    elif a.base_port and a.replicas:
        backends = [f'http://127.0.0.1:{a.base_port + i}' for i in range(a.replicas)]
    else:
        ap.error('give --backends or --base-port with --replicas')
    calib = Calib.from_env(s_restore=a.restore_s_per_tok)
    if a.probe:
        calib.a, calib.b = fit_prefill(json.load(open(a.probe)))
    router = Router(backends, a.policy, a.engine_discipline, calib, a.decisions, a.stats_out, a.poll_s,
                    max_index_entries=a.max_index_entries)
    if not a.no_uvloop:
        try:
            import uvloop
            uvloop.install()
        except ImportError:
            pass
    asyncio.run(serve(router, a.host, a.port))


if __name__ == '__main__':
    main()
