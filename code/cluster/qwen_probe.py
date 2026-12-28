"""Measure prefill throughput and decode step time of a running vLLM OpenAI endpoint (idle engine).

Prefill: unique random token-id prompts (no prefix-cache hits) of 2k/8k/16k/32k tokens, max_tokens=1 -> latency.
Decode: 512-token prompt, 256 output tokens (ignore_eos) at batch 1, 8 and 16 -> per-step time.
Usage: python qwen_probe.py --base-url http://127.0.0.1:8000 --model qwen3-30b-a3b [--out probe.json]
"""
import argparse
import asyncio
import json
import random
import time

import aiohttp


async def complete(s, base, model, n_prompt, max_tokens, rng):
    body = {'model': model, 'prompt': [rng.randint(1000, 100000) for _ in range(n_prompt)], 'max_tokens': max_tokens,
            'temperature': 0.0, 'ignore_eos': True}
    t0 = time.perf_counter()
    async with s.post(base + '/v1/completions', json=body) as r:
        r.raise_for_status()
        d = await r.json()
    return time.perf_counter() - t0, d['usage']


async def main(a):
    rng = random.Random(7)
    out = {'prefill': [], 'decode': []}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as s:
        await complete(s, a.base_url, a.model, 256, 8, rng)                    # warm-up
        for n in (2048, 8192, 16384, 32768):
            for _ in range(2):
                t, u = await complete(s, a.base_url, a.model, n, 1, rng)
                out['prefill'].append({'tokens': n, 'seconds': round(t, 4), 'tok_per_s': round(n / t)})
        t1, _ = await complete(s, a.base_url, a.model, 512, 1, rng)
        for batch in (1, 8, 16):
            res = await asyncio.gather(*(complete(s, a.base_url, a.model, 512, 256, rng) for _ in range(batch)))
            t = max(x[0] for x in res)
            out['decode'].append({'batch': batch, 'seconds': round(t, 3), 'step_ms': round(1000 * (t - t1) / 255, 2)})
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-url', default='http://127.0.0.1:8000')
    ap.add_argument('--model', default='qwen3-30b-a3b')
    ap.add_argument('--out', default='')
    asyncio.run(main(ap.parse_args()))
