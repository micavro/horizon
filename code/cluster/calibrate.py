"""Turn a qwen_probe.py JSON (any model) into the gate calibration env file.
AIOLOS_PREFILL_S_PER_TOK = 1 / mean prefill throughput at 2k-8k tokens (the chunk sizes the engine schedules);
step model 'base + per_seq x batch' = least-squares line through the decode step times at batch 1 / 8 / 16.
Usage: python calibrate.py probe.json out.env"""
import json
import sys

d = json.load(open(sys.argv[1]))
tps = [p['tok_per_s'] for p in d['prefill'] if p['tokens'] <= 8192]
spt = 1.0 / (sum(tps) / len(tps))
xs = [p['batch'] for p in d['decode']]
ys = [p['step_ms'] / 1000.0 for p in d['decode']]
n = len(xs); mx, my = sum(xs) / n, sum(ys) / n
slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
base = my - slope * mx
env = {'AIOLOS_PREFILL_S_PER_TOK': f'{spt:.9f}', 'AIOLOS_DECODE_STEP_S': f'{base + slope * 8:.4f}',
       'AIOLOS_STEP_CAP_S': '0.2', 'AIOLOS_STEP_BASE_S': f'{max(base, 0.0):.5f}', 'AIOLOS_STEP_PER_SEQ_S': f'{max(slope, 0.0):.6f}'}
open(sys.argv[2], 'w').write(''.join(f'export {k}={v}\n' for k, v in env.items()))
print(json.dumps(env))
