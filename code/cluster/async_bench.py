"""Microbenchmark: does the scheduler base class change engine speed? Streams requests (no aiolos_* metadata, so the
gate never fires) and reports wall time, output tok/s, TTFT and ITL percentiles.
Phases: decode  = 48 concurrent unique 1.5k-token prompts x 512 output tokens (ignore_eos)
        mixed   = same 48 decoders + 12 unique 8k-token prompts x 16 tokens arriving every 1 s
Usage: python async_bench.py <base_url> <label> <out.json>"""
import asyncio, json, random, sys, time
import aiohttp

URL, LABEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
WORDS = 'alpha beta gamma delta river stone cloud light forest ocean metal paper glass tower'.split()


def prompt(seed, words):
    r = random.Random(seed)
    return f'[{seed}] ' + ' '.join(r.choice(WORDS) for _ in range(words)) + ' Continue the list.'


async def one(s, seed, words, max_tokens, rec):
    body = {'model': 'qwen3-30b-a3b', 'messages': [{'role': 'user', 'content': prompt(seed, words)}],
            'max_tokens': max_tokens, 'temperature': 0.0, 'ignore_eos': True, 'stream': True,
            'chat_template_kwargs': {'enable_thinking': False}}
    t0 = time.monotonic(); times = []
    async with s.post(URL + '/v1/chat/completions', json=body) as r:
        async for line in r.content:
            if line.startswith(b'data: ') and b'[DONE]' not in line:
                d = json.loads(line[6:])
                if d['choices'] and d['choices'][0]['delta'].get('content'):
                    times.append(time.monotonic())
    rec.append({'seed': seed, 'ttft': times[0] - t0 if times else None,
                'itl': [b - a for a, b in zip(times, times[1:])], 'n': len(times), 'lat': time.monotonic() - t0})


def q(xs, p):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


async def phase(s, name, seed0, with_prefills):
    rec, pre = [], []
    t0 = time.monotonic()
    tasks = [asyncio.create_task(one(s, seed0 + i, 1100, 512, rec)) for i in range(48)]
    if with_prefills:
        await asyncio.sleep(3)
        for j in range(12):
            tasks.append(asyncio.create_task(one(s, seed0 + 1000 + j, 6000, 16, pre)))
            await asyncio.sleep(1.0)
    await asyncio.gather(*tasks)
    wall = time.monotonic() - t0
    itl = [x for r in rec for x in r['itl']]
    out = sum(r['n'] for r in rec)
    return {'phase': name, 'wall_s': round(wall, 2), 'decode_tok_s': round(out / wall, 1),
            'itl_p50_ms': round(1000 * q(itl, .5), 2), 'itl_p95_ms': round(1000 * q(itl, .95), 2),
            'itl_mean_ms': round(1000 * sum(itl) / len(itl), 2),
            'ttft_p50_s': round(q([r['ttft'] for r in rec], .5), 3),
            'prefill_lat_p50_s': round(q([r['lat'] for r in pre], .5), 3) if pre else None}


async def main():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as s:
        await phase(s, 'warmup', 90000, False)
        res = [await phase(s, 'decode', 10000, False), await phase(s, 'mixed', 20000, True),
               await phase(s, 'decode_rep', 30000, False)]
    for r in res:
        print(LABEL, json.dumps(r), flush=True)
    json.dump({'label': LABEL, 'results': res}, open(OUT, 'w'), indent=1)

asyncio.run(main())
