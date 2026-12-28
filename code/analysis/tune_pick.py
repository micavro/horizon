"""Pick the tuned value of a baseline knob: the arm with the lowest mean JCT on programs common to all candidates.
Usage: python tune_pick.py <dir> <prefix> <value> [<value> ...]   (arms <prefix><value>); prints the best value."""
import json
import sys
from pathlib import Path

d, prefix, values = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
data = {v: {p['program_id']: p for p in map(json.loads, open(d / f'{prefix}{v}.jsonl'))} for v in values}
common = set.intersection(*({k for k, p in x.items() if p['status'] == 'ok'} for x in data.values()))
means = {v: sum(x[k]['end_s'] - x[k]['arrival_s'] for k in common) / len(common) for v, x in data.items()}
print(' '.join(f'{prefix}{v}={m:.1f}s' for v, m in means.items()), file=sys.stderr)
print(min(means, key=means.get))
