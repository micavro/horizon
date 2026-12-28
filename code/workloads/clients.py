"""Async clients used by the live runners: an OpenAI-compatible chat client for vLLM (records usage per call into
the program's DAG record) and a retrieval client for retrieval_server.py. Both can be replaced by fakes in tests.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
import zlib

try:
    import aiohttp
except ImportError:  # local unit tests use fakes
    aiohttp = None



NATIVE_PRIORITY_SCALE = 1.0   # rank units -> integer vLLM priority (run_workload --native-priority-scale)

class LLMClient:
    def __init__(self, base_url: str, model: str, session, xargs_fn=None, native_priority: bool = False,
                 max_tokens_override: int | None = None, done_fn=None, kvp_fn=None, stable_keys: bool = False,
                 call_gate=None, router_headers: bool = False):
        """xargs_fn(rec, node, messages, max_tokens) -> dict of aiolos_rank / aiolos_pred_out / aiolos_new_tokens,
        sent as vllm_xargs (read by engine_hook/prio_gate.py). native_priority additionally sends vLLM's own
        `priority` field (requires --scheduling-policy priority): the engine-side analogue of proxy priority admission."""
        self.base, self.model, self.s = base_url.rstrip('/'), model, session
        self.xargs_fn, self.native_priority = xargs_fn, native_priority
        self.max_tokens_override, self.done_fn = max_tokens_override, done_fn   # e.g. uniform max_tokens=4096
        self.kvp_fn = kvp_fn            # kvp_fn(rec, node, xargs) -> kv_transfer_params dict (CPU-tier policy hints)
        # stable_keys (--lock-trajectory): the sampling seed is keyed by (branch, call index within the branch), not
        # by node_id, whose allocation order depends on which of the concurrent branches finishes first
        self.stable_keys = stable_keys
        self.call_gate = call_gate      # optional CONCUR / ThunderAgent generate<->tool boundary controller
        self.router_headers = router_headers    # multi-replica router (router/replica_router.py): program / branch ids

    async def chat(self, rec, messages, max_tokens, parents, prefix_of=None, branch=None, group=None,
                   kind='llm', node_id=None, json_mode=False, extra=None, seed_key_override: str | None = None):
        node = rec.add_node(node_id=node_id or rec.new_id('L'), kind=kind, parents=parents,
                            join='and' if len(parents) > 1 else None, branch=branch, group=group,
                            prefix_of=prefix_of, max_tokens=max_tokens, structured=bool(json_mode), start_s=rec.now())
        sent_max = self.max_tokens_override or max_tokens
        node['sent_max_tokens'] = sent_max
        key = seed_key_override
        if key is None:
            key = stable_key(rec, branch, 'llm') if self.stable_keys else node['node_id']
        node['seed_key'] = key
        body = {'model': self.model, 'messages': messages, 'max_tokens': sent_max, 'temperature': 0.7,
                'seed': zlib.crc32(f"{rec.program_id}|{key}".encode()) % (2 ** 31),
                'chat_template_kwargs': {'enable_thinking': False}}
        if json_mode:
            body['response_format'] = {'type': 'json_object'}
        if self.xargs_fn is not None:
            x = self.xargs_fn(rec, node, messages, max_tokens)
            body['vllm_xargs'] = x
            node['xargs'] = x
            if self.native_priority and 'aiolos_rank' in x:
                body['priority'] = int(round(x['aiolos_rank'] * NATIVE_PRIORITY_SCALE))
        if self.kvp_fn is not None:                 # CPU-tier policy hints (kv_transfer_params -> CachePolicy.touch)
            body['kv_transfer_params'] = self.kvp_fn(rec, node, body.get('vllm_xargs') or {})
        if extra:
            body.update(extra)
        if self.call_gate is not None:
            gate_args = {}
            if getattr(self.call_gate, 'tracks_call_ids', False):
                gate_args['call_id'] = node['node_id']
                # Keep the same character floor as SWE admission for dense code.
                texts = (m.get('content', '') for m in messages)
                est_ctx = sum(max(int(1.33 * len(text.split())), len(text) // 3) for text in texts)
            else:
                est_ctx = int(1.33 * sum(len(m.get('content', '').split()) for m in messages))
            await self.call_gate.before_call(rec.program_id, est_ctx, **gate_args)
        t0 = time.monotonic()
        clamps = 0
        post_kw = {}
        if self.router_headers:         # off by default: single-replica runs send exactly the same request as before
            post_kw['headers'] = {'X-Aiolos-Program': str(rec.program_id),
                                  'X-Aiolos-Branch': f'{group}/{branch}' if group is not None else str(branch or '')}
        try:
            for attempt in range(16):
                try:
                    async with self.s.post(self.base + '/v1/chat/completions', json=body, **post_kw) as r:
                        if r.status == 400:
                            err_text = await r.text()
                            if clamps < 9:
                                new_max = clamp_max_tokens(err_text, body['max_tokens'])
                                if new_max is not None:     # prompt + max_tokens > max_model_len: shrink output budget
                                    body['max_tokens'] = node['sent_max_tokens'] = new_max
                                    node['clamped'] = clamps = clamps + 1
                                    continue
                            node['http_error'] = err_text[:300]
                            if aiohttp is not None and hasattr(r, 'request_info'):
                                raise aiohttp.ClientResponseError(
                                    r.request_info, getattr(r, 'history', ()), status=r.status,
                                    message=f"{getattr(r, 'reason', 'Bad Request')}: {err_text[:240]}",
                                    headers=getattr(r, 'headers', None))
                            raise RuntimeError(f"HTTP 400: {err_text[:240]}")
                        r.raise_for_status()
                        d = await r.json()
                    break
                except Exception as exc:   # transient keep-alive drop ("Server disconnected"): retry with backoff
                    retries = node.get('retries', 0)
                    if aiohttp is not None and isinstance(exc, (aiohttp.ServerDisconnectedError, aiohttp.ClientOSError,
                                                                getattr(aiohttp, 'ClientPayloadError', ()))) \
                            and retries < 5:
                        node['retries'] = retries + 1
                        await asyncio.sleep(min(2.0, 0.1 * (2 ** retries)))
                        continue
                    node.update(status='cancelled', end_s=rec.now())
                    raise
                except BaseException:
                    node.update(status='cancelled', end_s=rec.now())
                    raise
            u = d.get('usage', {})
            node.update(end_s=rec.now(), prompt_tokens=u.get('prompt_tokens', 0), output_tokens=u.get('completion_tokens', 0),
                        cached_tokens=(u.get('prompt_tokens_details') or {}).get('cached_tokens', 0),
                        latency_s=time.monotonic() - t0)
        finally:
            if self.call_gate is not None:
                tot_ctx = int(node.get('prompt_tokens', 0)) + int(node.get('output_tokens', 0))
                self.call_gate.after_call(rec.program_id, tot_ctx, **gate_args)
        if self.done_fn is not None:
            self.done_fn(rec, node)
        return d['choices'][0]['message']['content'] or '', node


def clamp_max_tokens(err_text: str, sent_max: int, min_out: int = 16) -> int | None:
    """vLLM context-length rejection -> a max_tokens that fits, or None if the error is something else / the prompt
    alone does not fit. Formats (vllm/renderers/params.py): '... maximum context length is C tokens ... your prompt
    contains [at least ]N input tokens ...' and a character-based pre-check without a token count."""
    m = re.search(r'maximum context length is (\d+)', err_text)
    if not m:
        return None
    ctx = int(m.group(1))
    n = re.search(r'contains (at least )?(\d+) input tokens', err_text)
    if n and not n.group(1):
        new = ctx - int(n.group(2)) - 1
    elif n or 'characters' in err_text:   # 'at least N': N is a truncation bound, true length unknown -> halve
        new = sent_max // 2
    else:
        return None
    new = min(new, sent_max - 1)
    return new if new >= min_out else None


def stable_key(rec, branch, kind: str) -> str:
    """Run-invariant key: (branch, kind, n-th such call in this branch). Calls inside one branch are serial, so the
    n-th call of a branch is the same call in every run; global node ids are not (concurrent branches)."""
    seq = rec.__dict__.setdefault('_stable_seq', {})
    k = (branch or 'trunk', kind)
    seq[k] = seq.get(k, 0) + 1
    return f'{k[0]}.{kind}{seq[k]}'


class SearchClient:
    def __init__(self, base_url: str, session, inject: bool = True, stable_keys: bool = False):
        self.base, self.s, self.inject = base_url.rstrip('/'), session, inject
        self.stable_keys = stable_keys      # latency injection keyed by stable_key instead of node_id

    async def _post(self, path, body):
        for attempt in range(6):
            try:
                async with self.s.post(self.base + path, json=body) as r:
                    r.raise_for_status()
                    return await r.json()
            except Exception as exc:   # transient connection drops seen under load (A/B 2026-12-10)
                if aiohttp is not None and isinstance(exc, (aiohttp.ServerDisconnectedError, aiohttp.ClientOSError,
                                                            getattr(aiohttp, 'ClientPayloadError', ()))) \
                        and attempt < 5:
                    await asyncio.sleep(min(2.0, 0.1 * (2 ** attempt)))
                    continue
                raise

    async def search(self, rec, query, parents, k=5, branch=None, group=None):
        node = rec.add_node(node_id=rec.new_id('T'), kind='tool', tool='search', parents=parents, branch=branch,
                            group=group, start_s=rec.now())
        lk = stable_key(rec, branch, 'search') if self.stable_keys else node['node_id']
        node['lat_key'] = lk
        d = await self._post('/search', {'query': query, 'k': k, 'program_id': rec.program_id,
                                         'node_id': lk, 'inject': self.inject})
        text = '\n'.join(f"[{x['doc_id']}] {x['title']}: {x['snippet']}" for x in d['results'])
        node.update(end_s=rec.now(), injected_s=d['injected_s'], obs_words=len(text.split()))
        return d['results'], text, node

    async def fetch(self, rec, doc_ids, parents, max_words, branch=None, group=None):
        node = rec.add_node(node_id=rec.new_id('T'), kind='tool', tool='fetch', parents=parents, branch=branch,
                            group=group, start_s=rec.now())
        lk = stable_key(rec, branch, 'fetch') if self.stable_keys else node['node_id']
        node['lat_key'] = lk
        d = await self._post('/fetch', {'doc_ids': doc_ids, 'max_words': max_words, 'program_id': rec.program_id,
                                        'node_id': lk, 'inject': self.inject})
        node.update(end_s=rec.now(), injected_s=d['injected_s'], obs_words=d['words'])
        return d['text'], node


def parse_json(text: str, default):
    m = re.search(r'\{.*\}|\[.*\]', text, re.S)
    if not m:
        return default
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return default
